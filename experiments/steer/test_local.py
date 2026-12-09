"""CPU tests of the batched engine and the S2 patching semantics on a small hybrid Qwen 3.5 model.

    python test_local.py [model]      (default Qwen/Qwen3.5-0.8B, cached locally)
"""
import sys, time, copy
import torch
from steer_core import Engine, Iv, system_rows_matched

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B"
torch.manual_seed(0)
eng = Engine(MODEL, device="cpu", dtype=torch.float32, seed=0)
N = eng.n_layers
print(f"model {MODEL}: {N} layers, hidden {eng.hidden}, think={eng.think}, pad={eng.pad_id}")
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, extra)


# 1. template matches apply_chat_template (system + user, thinking off)
ids, info = eng.chat(system="You are a pirate.", user="Who are you?")
ref = eng.tok.apply_chat_template([{"role": "system", "content": "You are a pirate."}, {"role": "user", "content": "Who are you?"}],
                                  add_generation_prompt=True, tokenize=True, enable_thinking=False)
ref = ref["input_ids"] if hasattr(ref, "keys") else ref
check("template == apply_chat_template", list(ref) == ids)

# 2. left-padded batch == single rows (hidden states at the last layer, last position)
rows = [eng.chat(system="You are a pirate.", user="Who are you?")[0],
        eng.chat(user="What makes bread rise?")[0],
        eng.chat(system="You are a very old ghost who haunts a lighthouse on a cold northern coast.", user="Hi.")[0]]
hb = eng.states(rows, [N - 1], mode="full")["h"][N - 1]
offs, T = eng.layout(rows)
for i, r in enumerate(rows):
    hs = eng.states([r], [N - 1], mode="full")["h"][N - 1]
    d = float((hb[i, offs[i]:] - hs[0]).abs().max())
    check(f"padded row {i} == single", d < 2e-3, f"max|diff|={d:.2e}")

# 3. batched greedy generation == single greedy == Pilot's own sampler
gb = eng.generate(rows, T=0, max_new=12)
for i, r in enumerate(rows):
    gs = eng.generate([r], T=0, max_new=12)[0]
    check(f"greedy batch row {i} == single", gb[i] == gs, repr(eng.decode(gs)))
c = eng._empty_cache()
gp = eng._sample(c, rows[1], 0, 12, 0.0, None)
check("greedy single == Pilot._sample", gp == gb[1])

# 4. S2 semantics on matched donor/receiver
donor, recv, info = system_rows_matched(eng, "You are a pirate captain who sails the Caribbean in 1720.", "Who are you?")
a, b = info["sys"]
check("donor/receiver equal length, same tail", len(donor) == len(recv) and donor[b:] == recv[b:] and donor[:a] == recv[:a])
D = eng.states([donor], range(N), mode="full")["h"]           # {L: [1,T,H]}
Tn = len(donor)


def run_patch(layers, positions):
    iv = Iv()
    m = torch.zeros((1, Tn), dtype=torch.bool)
    m[0, positions] = True
    for L in layers:
        iv.patch[L] = (m, D[L])
    return eng.states([recv], [N - 1], iv=iv, mode="full")["h"][N - 1][0, -1]


h_donor, h_recv = D[N - 1][0, -1], eng.states([recv], [N - 1], mode="full")["h"][N - 1][0, -1]
gap = float((h_donor - h_recv).norm())
h0all = run_patch([0], list(range(Tn)))
check("patch layer 0 at all positions reproduces donor", float((h0all - h_donor).abs().max()) < 2e-3)
span = list(range(a, b))
h_all = run_patch(range(N), span)
h_from0 = run_patch([0], span)
check("span: band 0..N-1 == layer 0 only (from-a-upward semantics)", float((h_all - h_from0).abs().max()) < 2e-3)
late = 2 * N // 3
h_late_band = run_patch(range(late, N), span)
h_late_one = run_patch([late], span)
check("span: band late..N-1 == layer late only", float((h_late_band - h_late_one).abs().max()) < 2e-3)
print(f"   distance to donor at last token: receiver {gap:.2f}, span/all {float((h_all - h_donor).norm()):.2f}, "
      f"span/late {float((h_late_band - h_donor).norm()):.2f}")
h_last = run_patch(range(N), [Tn - 1])
check("last token, all layers: final state == donor's", float((h_last - h_donor).abs().max()) < 2e-3)

# 5. zero interventions are no-ops; clamp with rows=0 is a no-op
iv = Iv()
iv.add_gen = {L: torch.zeros(1, eng.hidden) for L in range(N)}
U = torch.linalg.qr(torch.randn(eng.hidden, 4))[0]
iv.clamp = {N // 2: (U, torch.zeros(eng.hidden), torch.zeros(1, 4), torch.zeros(1))}
g0 = eng.generate([rows[0]], T=0, max_new=10)[0]
g1 = eng.generate([rows[0]], iv=iv, T=0, max_new=10)[0]
check("zero add_gen + clamp(rows=0) leaves generation unchanged", g0 == g1)
# clamp with rows=1 sets the coordinates exactly at that layer
z = torch.randn(1, 4)
iv = Iv()
iv.clamp = {N // 2: (U, torch.zeros(eng.hidden), z, torch.ones(1))}
hc = eng.states([rows[0]], [N // 2], iv=iv, mode="full")["h"][N // 2][0]
check("clamp sets subspace coordinates", float(((hc @ U) - z).abs().max()) < 1e-3)

# 6. soft tokens equal to the real embeddings reproduce the text prompt
txt = eng.sys_text_ids("You are a pirate.")
srow, sinfo = eng.chat(soft_n=len(txt), user="Who are you?")
sv = eng.emb(torch.tensor(txt)).detach()
hs = eng.states([srow], [N - 1], soft_vals=sv, mode="full")["h"][N - 1][0, -1]
ht = eng.states([rows[0]], [N - 1], mode="full")["h"][N - 1][0, -1]
check("soft tokens = text embeddings reproduce the prompt", float((hs - ht).abs().max()) < 2e-3)

# 7. fluency (batched standalone NLL) == Pilot.standalone_nll
rep = gb[0]
f_b = eng.fluency([rep, gb[1]])
check("batched fluency == Pilot.standalone_nll", abs(f_b[0] - eng.standalone_nll(rep)) < 1e-3, f"{f_b[0]:.3f}")

# 8. speed
t = time.time()
out = eng.generate(rows * 4, T=0.7, max_new=24)
dt = time.time() - t
print(f"speed: batch {len(rows) * 4}, {sum(map(len, out))} tokens in {dt:.1f} s")
print("ALL PASS" if ok else "SOME FAILED")
