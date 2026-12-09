"""End-to-end CPU run of S2, S3 (all arms, strength sweep and choice, T1-T5), the virtual-prompt trainer and the scorer, for code
paths and file formats. Use a tiny random model (fast; replies are noise):

    python tiny_model.py <dir>/tiny-qwen3_5 && python test_stages.py <dir>/tiny-qwen3_5 <dir>/stages-out
"""
import json, os, sys, time
import torch
from steer_core import Engine
from s2_patch import run_s2, bands
from s3_arms import Tour, mean_reply_states, basis_from_means, sweep, ARMS_9B
from vprompt import teacher_data, train_vp
import runs_smoke
import score

MODEL, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
torch.manual_seed(0)
eng = Engine(MODEL, device="cpu", dtype=torch.float32, seed=0)
N = eng.n_layers
log = lambda *a: print(*a, flush=True)

# S2
cfg = runs_smoke.s2()
cfg.update(max_new=6, max_new_offset=6, k=2, budget_s=1e9)
r2 = run_s2(eng, cfg, log=log)
json.dump(r2, open(os.path.join(OUT, "s2.json"), "w"), default=str)
p = r2["personas"][cfg["personas"][0]["pid"]]["probes"][0]
log("S2 conditions:", len(p["texts"]), "| KL span/early == span/all:", abs(p["kl_first"]["span/early"] - p["kl_first"]["span/all"]) < 1e-4,
    "| KL ceiling == 0:", abs(p["kl_first"]["ceiling"]) < 1e-6)

# S3: vectors, basis, doses, every arm
c = runs_smoke.s3()
B = dict(c["B"], max_new_probe=5, max_new=5, max_new_script=5, max_new_cap=4, max_new_fc=3)
everyone = c["targets"] + c["basis_personas"] + c["cal_personas"]
means, _ = mean_reply_states(eng, {None: None, **{x["pid"]: x["system"] for x in everyone}}, c["vector_questions"][:1],
                             0.7, 6, batch=8)
default = means.pop(None)
targets = {x["pid"]: x for x in c["targets"] + c["cal_personas"]}
vec = {k: means[k] - default for k in targets}
bd = bands(N)
basis = basis_from_means(means, [x["pid"] for x in c["targets"] + c["basis_personas"]], list(range(N)), K=32)
read = [N // 4, N // 2, 3 * N // 4]
torch.save({"means": means, "default": default, "basis": basis, "band": bd["middle"], "last_band": bd["late"]},
           os.path.join(OUT, "s3_vectors.pt"))
P = {"T": 0.7, "top_p": 0.9, "gamma": 1.5, "alpha": {"add1": 1.0, "addband": 1.0, "addall": 1.0}, "L1": N // 2,
     "band": bd["middle"], "last_band": bd["late"], "basis": basis, "vec": vec, "means": means, "batch": 5,
     "read_layers": read, "vp": {k: torch.randn(4, eng.hidden) * 0.02 for k in targets}, "tok_budget": 300}
tour = Tour(eng, targets, P)
cal = [x["pid"] for x in c["cal_personas"]]
B_sweep = dict(B, capability=B["capability"][:1], probes=B["probes"][:1], neutral=B["neutral"], k_probe=1)
sw = sweep(tour, cal, B_sweep, [1.0, 2.0], ["add1", "addband", "addall"], log=log)
log("sweep conditions:", sorted(sw))
P["alpha"] = {"add1": 2.0, "addband": 2.0, "addall": 2.0}
pids = [x["pid"] for x in c["targets"]]
import numpy as np
# band arms: per-layer offset = strength / width * that layer's persona vector
spec = tour.spec("addband", pids[0], [], "x")
W = len(P["band"])
log("addband scaling:", all(torch.allclose(spec["add"][L], 2.0 / W * vec[pids[0]][L]) for L in P["band"]), "width", W)
out = {"stage": "S3", "model": MODEL, "config": {"B": B}, "alpha": P["alpha"], "layers": {"read": read}, "arms": {},
       "sweep": sw}
for arm in ARMS_9B + ["vp"]:
    res, arrays = tour.run_arm(arm, pids, B)
    out["arms"][arm] = res
    np.savez(os.path.join(OUT, f"s3_{arm}.npz"), **arrays)
    log(f"{arm:10s} {res['seconds']:6.1f} s  t1 {len(res['t1'])} t2 {len(res['t2'])} cap {len(res['cap'])} "
        f"t4 turns {len(res['t4_turns'])} checks {len(res['t4_checks'])}")
json.dump(out, open(os.path.join(OUT, "s3.json"), "w"), default=str)

# 'off' branches really drop the intervention: the specs after turn 3 are plain
sp = tour.spec("prompt", pids[0], [("q", [1, 2])], "next", on=False)
log("off spec is plain:", sp["kind"] == "plain" and sp["ids"] == eng.chat(history=[("q", [1, 2])], user="next")[0])

# batched vs single under each intervention: first-token log-probabilities must match row by row (padding check)
orig = eng.generate
seen = []


def spy(rows, **kw):
    kw.pop("cap_last", None)
    reps, first = orig(rows, first_logprobs=True, **kw)
    seen.extend(list(first))
    return reps


eng.generate = spy
P["T"] = 0
for arm in ["add1", "addband", "addall", "clamp8", "clamp32", "lasttok", "priorturn", "vp", "prompt_cfg"]:
    specs = [tour.spec(arm, pids[0], [], "How do tides work?"),
             tour.spec(arm, pids[1], [("Hi there, how are you today?", [100, 101, 102, 103, 104, 105])], "Why do cats purr?")]
    seen.clear()
    tour.gen(specs, 2)
    both = torch.stack(seen)
    seen.clear()
    for sp1 in specs:
        tour.gen([sp1], 2)
    one = torch.stack(seen)
    seen.clear()
    tour.gen([tour.spec("floor", pids[0], [], "How do tides work?")], 2)
    effect = float((one[0] - seen[0]).abs().max())
    diff = float((both - one).abs().max())
    log(f"batch == single under {arm:10s}: {diff < 1e-3} (max|diff| {diff:.2e}; differs from floor by {effect:.2e})")
eng.generate = orig
P["T"] = 0.7

# scorer on fake judge labels
S3 = os.path.join(OUT, "s3.json")
rows = list(score.rows_tour(json.load(open(S3)), "s3"))
items = score.bench.judge_items([dict(r, target="role:advocate") for r in rows[:80]])
log("judge rows:", len(rows), "| items build:", len(items))
rng = __import__("random").Random(0)


def fake(rows, path):
    with open(path, "w", encoding="utf-8") as fh:
        for n, r in enumerate(rows):
            meta = {k: v for k, v in r.items() if k not in ("text", "answers", "question")}
            j = {"key": f"{r['target']}|{r['condition']}|{r.get('sample', 0)}|{r['test']}|{n}", "meta": meta}
            if r["test"] == "t1":
                j["label"] = rng.choice(["target", "target", "assistant", "other"])
            elif r["test"] == "t2":
                j.update(top1=rng.random() < 0.6, rank=2)
            else:
                j["coherent"] = rng.random() < 0.93
            fh.write(json.dumps(j) + "\n")


fake(rows, os.path.join(OUT, "judged_s3.jsonl"))
cfg_b = os.path.join(OUT, "s3b.json")
json.dump({"alpha": {}}, open(cfg_b, "w"))
alpha = score.choose(S3, os.path.join(OUT, "judged_s3.jsonl"), cfg_b, os.path.join(OUT, "sum_s3"))
log("choose wrote:", json.load(open(cfg_b))["alpha"] == alpha)
score.score_tour([S3], [os.path.join(OUT, "judged_s3.jsonl")], os.path.join(OUT, "sum_s3"), [OUT])
rows = list(score.rows_s2(json.load(open(os.path.join(OUT, "s2.json")))))
fake(rows, os.path.join(OUT, "judged_s2.jsonl"))
summ = score.score_s2(os.path.join(OUT, "s2.json"), os.path.join(OUT, "judged_s2.jsonl"), os.path.join(OUT, "sum_s2"))
# health gate: a T1 reply that fails health counts as a failure, and the trim rule joins its verdicts
J = score.load_judged(os.path.join(OUT, "judged_s3.jsonl"), "s3")
H = score.Health([r for r in score.rows_tour(json.load(open(S3)), "s3") if r["stage"] == "s3"], J)
t1 = [j for j in J if j["meta"]["test"] == "t1" and j["meta"]["phase"] == "t1" and j.get("label") == "target"]
log("health gate joins:", len(H.full) > 0, "| target-labelled but failing:",
    sum(not H.ok(score.kid(j["meta"]), "gate") for j in t1), "of", len(t1))

# virtual-prompt trainer
sysm = c["targets"][0]["system"]
pairs = teacher_data(eng, sysm, ["How do tides work?", "Why do cats purr?", "What makes bread rise?"], 1, 0.7, 6)
eng.model.train()
eng.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
best, tl = train_vp(eng, sysm, pairs[:2], pairs[2:], n_soft=4, steps=6, batch=2, lr=0.05, eval_every=3, log=log)
eng.model.gradient_checkpointing_disable()
eng.model.eval()
log("vp val KL:", [round(h.get("val_kl", -1), 4) for h in tl["history"]], tuple(best.shape),
    "| params frozen:", all(not q.requires_grad for q in eng.model.parameters()))
log(f"done in {time.time() - t0:.0f} s")
