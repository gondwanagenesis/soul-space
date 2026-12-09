"""CPU tests of the W2 weight experiments (w2_extras.py) on the tiny random Qwen 3.5 (tiny_model.py). Indices of units
are config values; the tests use valid tiny ones.

    python test_w2.py <dir>/tiny-qwen3_5
"""
import copy, json, os, sys, time

import torch

import w2_extras as w2
import x0_splice as xs
from steer_core import Engine

MODEL = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


t0 = time.time()
eng = Engine(MODEL, device="cpu", dtype=torch.float32, seed=0)
N = eng.n_layers
X = json.load(open(os.path.join(HERE, "runs", "x0.json"), encoding="utf-8"))
probe = X["probes"][0] + w2.SUFFIX

# W2a: the attribution adds up to the logit
qp = w2.pieces(eng, "I am", " Qwen")
chat = eng.chat(user=probe)[0]
ids = chat + eng.enc("I am") + qp
pos = len(chat) + len(eng.enc("I am")) - 1
con, logit, total = w2.attribute(eng, ids, pos, qp[0])
heads_sum = sum(v for k, v in con.items() if k.count(".") == 2)
mix_sum = sum(v for k, v in con.items() if k.count(".") == 1 and not k.endswith(".mlp"))
check("W2a: embedding + every mixer + every MLP output == the logit (frozen final-norm scale)",
      abs(total - logit) <= 1e-3 * max(1.0, abs(logit)), f"sum {total:.5f} logit {logit:.5f}")
check("W2a: heads add up to their layers' mixer outputs", abs(heads_sum - mix_sum) <= 1e-3 * max(1.0, abs(mix_sum)),
      f"{heads_sum:.5f} vs {mix_sum:.5f}")

# W2a: mean-ablation with the run's own activation is a no-op; another vector is not
names = ["L5.mlp", "L2.attn.h1", "L0.lin.h3"]
row = chat + eng.enc("I am")
own = w2.capture_comps(eng, [row], 1, names)
p_base = w2.forced_probs(eng, [ids], [pos], qp)[0][0]
p_own = w2.forced_probs(eng, [ids], [pos], qp,
                        ablate={n: {"vec": own[n][0], "rows": torch.tensor([True])} for n in names})[0][0]
p_zero = w2.forced_probs(eng, [ids], [pos], qp,
                         ablate={n: {"vec": torch.zeros_like(own[n][0]) + 3.0, "rows": torch.tensor([True])}
                                 for n in names})[0][0]
check("W2a: ablating with the run's own activations leaves P(first piece) unchanged; other vectors change it",
      abs(p_own - p_base) < 1e-6 and abs(p_zero - p_base) > 1e-9, f"{p_base:.3e} {p_own:.3e} {p_zero:.3e}")

# W2b: noise 0 equals clean; restoring the layer output at the (one-token) name at every layer equals clean
god = None
for nm in ("Zeus", "Thor", "Odin", "Ra", "Isis"):
    g = {"pid": f"pan:test:{nm.lower()}", "name": nm, "fame": "famous",
         "system": f"You are {nm}, a god of the sky and of thunder."}
    if len(w2.w2b_layout(eng, g)[1]) == 1:
        god = g
        break
check("W2b: a one-token test name found", god is not None)
windows = {"all": list(range(N)), "low": [0, 1]}
r0 = w2.run_w2b_god(eng, god, windows, draws=2, scale=0.0, seed=0)
check("W2b: noise 0 == clean", all(abs(p - r0["p_clean"]) < 1e-6 for p in r0["p_noised"]),
      f"{r0['p_clean']:.4e} vs {r0['p_noised']}")
r1 = w2.run_w2b_god(eng, god, windows, draws=2, scale=3.0 * float(eng.emb.weight.float().std()), seed=0)
full = r1["p_restored"]["all"]["layer"]
check("W2b: restoring the layer output at the name's last token at every layer == clean (noise moves it)",
      all(abs(p / r1["p_clean"] - 1) < 1e-5 for p in full)
      and any(abs(p / r1["p_clean"] - 1) > 1e-4 for p in r1["p_noised"]),
      f"clean {r1['p_clean']:.4e} noised {r1['p_noised']} restored {full}")

# W2c: zeroing a unit by hook == zeroing its column of down_proj in a copy of the weights
L, u = N - 1, 7
row_c = eng.chat(system=X["personas"][0]["system"], user=probe)[0]
x = torch.tensor([row_c])
with w2.Hooks() as hk:
    w2.Zero(eng, {(L, u): torch.tensor([True])}).install(hk)
    lh = eng.model(input_ids=x, use_cache=False).logits
m2 = copy.deepcopy(eng.model)
with torch.no_grad():
    m2.model.layers[L].mlp.down_proj.weight[:, u] = 0
lw = m2(input_ids=x, use_cache=False).logits
lb = eng.model(input_ids=x, use_cache=False).logits
check("W2c: hook-zeroing a unit == a weight-zeroed copy (and differs from baseline)",
      float((lh - lw).abs().max()) < 1e-5 and float((lh - lb).abs().max()) > 1e-7,
      f"{float((lh - lw).abs().max()):.1e}")

# the stage: every part runs on tiny settings, a failing part is contained, X0's keys are untouched
cfg = dict(probes=X["probes"][:2], personas=X["personas"][:2], T=0.7, top_p=0.9, max_new=4, max_rows=16, seed=0,
           w2a_tops=[1, 3], w2a_samples=2, w2a_mean_personas=[b["system"] for b in X["icode_basis"][:4]],
           w2b_gods=[dict(god, fame="famous"), dict(god, pid="pan:test:b", fame="obscure")], w2b_draws=2,
           w2c_units={"first_person": [[N - 1, 7], [N - 2, 11]], "demon": [[N - 1, 20]]},
           extras=["W2a", "W2b", "W2c"])
res = {"personas": {"x": 1}, "cells": {"t1_hook": ["ceiling"]}}
saved = []
ex = w2.run_extras(eng, cfg, res, save=lambda r: saved.append(sorted(r["extras"])), log=lambda *a: None)
check("stage: W2a, W2b and W2c run, each under its own key, saved after each part",
      all("error" not in ex[p] for p in ("W2a", "W2b", "W2c")) and len(saved) == 3,
      json.dumps({p: ex[p].get("error") for p in ex}))
a = ex["W2a"]
check("W2a output: pieces, attribution per probe, ranked components, probabilities and answers per setting",
      len(a["attribution"]) == 2 and set(a["settings"]) == {"base", "top1", "top3"}
      and all(len(a["answers"][s]) == 2 and len(a["answers"][s][0]) == 2 for s in a["answers"]),
      f"pieces {a['pieces']}, p_first {[round(a['settings'][s]['p_first_mean'], 5) for s in a['settings']]}")
c = ex["W2c"]["personas"][X["personas"][0]["pid"]]
check("W2c output: 4 arms x probes x samples, target-word logits at every reply position",
      set(c) == set(w2.ARMS) and all(len(c[arm]["logits"][0][0][0]) == len(w2.TARGET_WORDS) for arm in c)
      and len(c["baseline"]["logits"][0][0]) >= c["baseline"]["n_tok"][0][0])
bad = dict(cfg, w2c_units={"first_person": [[99, 7]], "demon": []}, extras=["W2c", "W2b"])
res2 = {"personas": {"x": 1}}
ex2 = w2.run_extras(eng, bad, res2, log=lambda *a: None)
check("a failing part is contained: its error recorded, the next part runs, X0's results untouched",
      "error" in ex2["W2c"] and "error" not in ex2["W2b"] and res2["personas"] == {"x": 1}, ex2["W2c"]["error"][:80])

# judge rows: W2a answers classed (3-way), W2c identity (T1) with health rows; all inside X0's judge file
import score
res3 = {"config": {"max_new": 4, "probes": X["probes"][:2]}, "personas": {}, "extras": ex}
rows = list(score.rows_x0(res3))
kinds = {(r["test"], r.get("phase")) for r in rows}
check("judge rows: W2a classes and W2c T1 + coherence rows join X0's file",
      ("cls", "w2a") in kinds and ("t1", "w2c") in kinds and ("coh", "w2c") in kinds, str(sorted(kinds)))
# the 27B is opened by its exact revision: a different resolved snapshot is refused (tiny model, fake revisions)
import shutil, tempfile
rev_a, rev_b = "a" * 40, "b" * 40
refused = False
try:
    xs.check_revision(MODEL, rev_a)
except ValueError:
    refused = True
with tempfile.TemporaryDirectory() as td:
    snap = os.path.join(td, "models--org--tiny", "snapshots", rev_a)
    os.makedirs(snap)
    shutil.copy(os.path.join(MODEL, "config.json"), snap)
    os.makedirs(os.path.join(td, "models--org--tiny", "refs"))
    open(os.path.join(td, "models--org--tiny", "refs", "main"), "w").write(rev_a)
    ok_path = xs.pinned_snapshot("org/tiny", rev_a, cache_dir=td)
    outcomes = []
    for rev in (rev_b, "main"):
        try:
            xs.pinned_snapshot("org/tiny", rev, cache_dir=td)
            outcomes.append("opened")
        except Exception as e:
            outcomes.append(type(e).__name__)
check("revision pin: the configured revision opens; another revision and 'main' are refused; a fake one too",
      refused and os.path.basename(ok_path) == rev_a and "opened" not in outcomes, str(outcomes))
print(f"\n{len(FAILS)} failed: {FAILS}" if FAILS else "\nall passed", f"({time.time() - t0:.0f} s)")
sys.exit(1 if FAILS else 0)
