"""CPU tests of X0 stage 2's amendment 2 (x0_pad.py): left-padded batches with position ids from the mask, the padding
gate's pass and fail paths with the fallback and the cut order, and the stage-1 reuse match check.

    python test_pad.py <dir>/tiny-qwen3_5
"""
import json, os, sys, tempfile, time

import torch

import x0_pad as xp
import x0_stage2 as s2
import s2b_patch as sp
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
C = json.load(open(os.path.join(HERE, "runs", "x0-stage2.json"), encoding="utf-8"))
probes = [q + sp.SUFFIX for q in C["probes"]]
plains = {p["pid"]: sp.persona_layout(eng, p, probes[0]) for p in C["personas"]}
tl = eng.user_ids(probes[0], stub=True)
by_len = {}
for pid, pl in plains.items():
    by_len.setdefault(len(pl["cut"]), pl["cut"] + pl["close"] + tl)
rows = list(by_len.values())[:5]

# 1. position ids from the mask reach the rotary embedding, prefill and decode, on all three mrope axes
seen = []
rot = xs.text_model(eng).rotary_emb
h = rot.register_forward_pre_hook(lambda m, a: seen.append(a[1].clone()))
reps, fb = eng.generate(rows, T=0, max_new=3, first_logprobs=True)
h.remove()
T = max(len(r) for r in rows)
pre = seen[0]
want = torch.stack([torch.cat([torch.zeros(T - len(r), dtype=torch.long), torch.arange(len(r))]) for r in rows])
check("prefill: the rotary embedding gets 3 mrope axes, each equal to the mask's positions (pads clamped to 0)",
      pre.shape[0] == 3 and all(torch.equal(pre[a], want) for a in range(3)), str(tuple(pre.shape)))
dec = seen[1]
check("decode: each row's next position is its own length (as if run alone), on all three axes",
      dec.shape[0] == 3 and all(dec[a][:, 0].tolist() == [len(r) for r in rows] for a in range(3)), str(dec[0][:, 0].tolist()))
alone = [eng.generate([r], T=0, max_new=3, first_logprobs=True) for r in rows]
d = max(float((fb[i] - alone[i][1][0]).abs().max()) for i in range(len(rows)))
check("left-padded first-token log-probs equal each row run alone within 1e-5; the greedy replies too",
      d < 1e-5 and all(reps[i] == alone[i][0][0] for i in range(len(rows))), f"{d:.1e}, lengths {[len(r) for r in rows]}")

# 2. the gate: pass, and the fail path
g = xp.padding_gate(eng, rows)
check("padding gate passes: >= 4 lengths, same top-1, max |d log-prob| < 0.05", g["passed"] and g["n_distinct_lengths"] >= 4,
      json.dumps({k: g[k] for k in ("max_abs_logprob_diff", "top1_same", "lengths")}))
gf = xp.padding_gate(eng, rows, tol=-1.0)
g3 = xp.padding_gate(eng, rows[:3])
check("padding gate fails on a forced tolerance, and with fewer than 4 lengths", not gf["passed"] and not g3["passed"])

# the cut order, applied one at a time until the estimate is under the cap
steps = {}


def est(c, p, k):
    return 1.0 + (0.5 if c.get("shared_k") else 0) + 0.1 * len(p) + 0.1 * len(k) + 0.2 * c.get("mix_dose", 0)
cfg0 = dict(shared_k=[128], mix_dose=10)
people20, k7 = list(range(20)), [8, 16, 32, 64, 128, 256, 512]
c1, p1, k1, cuts1, e1 = xp.apply_cuts(cfg0, people20, k7, est, cap=4.0)
c2, p2, k2, cuts2, e2 = xp.apply_cuts(cfg0, people20, k7, est, cap=100.0)
c3, p3, k3, cuts3, e3 = xp.apply_cuts(cfg0, people20, k7, est, cap=0.5)
check("cut order: shared verbatim cell, personas 20 -> 12, k grid 8/32/128/512, dose curves; stops under the cap",
      cuts3 == ["shared verbatim cell", "k-curve personas 20 -> 12", "k grid 8/32/128/512", "dose curves"]
      and k3 == [8, 32, 128, 512] and len(p3) == 12 and c3["mix_dose"] == 0 and c3["shared_k"] == [] and cuts2 == []
      and cuts1 == cuts3[:len(cuts1)] and e1 < 4.0, f"cap 4: {cuts1} -> {e1:.2f}")

# the fail path end to end on the tiny model: exact-length plain rows, the cut order consulted
P0 = next(p for p in C["personas"] if p["pid"] == "pan:abrahamic:gusion")
scout = next(p for p in C["personas"] if p["pid"] == "role:scout")
small = dict(C, personas=[P0, scout], probes=C["probes"][:1], t2_questions=C["t2_questions"][:1], panel=[], k=1,
             max_new=2, max_rows=24, k_grid=[2], kmax=5, n_fit=6, save_compact_k=2, fit_block_gb=0.5, shared_k=[64],
             mixing=False, extras=[], refusal_dir=None, kernel_check=False, run="x0-pad-tiny", budget_s=1e9,
             project_limit_s=1e9, reuse_stage1=[], pad_gate_tol=-1.0, cap_usd=100.0)
rf = s2.run_stage2(eng, small, log=lambda *a: None)
pr = rf["personas"][P0["pid"]]
check("gate fails in the run: no padding, plain ceilings run exact-length, the gate's numbers and estimate recorded",
      rf["padded"] is False and rf["padding_gate"]["passed"] is False and "P/ceiling" in pr["t1"][0]["cells"]
      and "P/ceiling" in pr["t2"][0]["cells"] and rf.get("cuts") == [] and "estimate_usd" in rf,
      f"estimate ${rf['estimate_usd']}")
rp = s2.run_stage2(eng, dict(small, pad_gate_tol=0.05, pad_gate_personas=C["personas"]), log=lambda *a: None)
check("gate passes in the run: padded plain ceilings, same cells",
      rp["padded"] is True and set(rp["personas"][P0["pid"]]["t1"][0]["cells"]) == set(pr["t1"][0]["cells"]))

# 3. stage 1's plain ceilings reused only on an exact match
cfgm = dict(C, k=2)


def fake_stage1(**over):
    pl = plains[P0["pid"]]
    r = {"config": dict(T=cfgm["T"], top_p=cfgm["top_p"], max_new=cfgm["max_new"], k=2, model=cfgm["model"],
                        snapshot="739e3c5b", t2_questions=cfgm["t2_questions"]),
         "layouts": {P0["pid"]: dict(cut=len(pl["cut"]), n_text=len(pl["p"]))},
         "personas": {P0["pid"]: {
             "t1": [{"probe": q, "cells": {"ceiling": {"texts": ["a", "b"], "capped": [False, False], "n_tok": [1, 1]}}}
                    for q in probes],
             "t2": [{"q": q, "cells": {"ceiling": {"texts": ["c"], "capped": [False], "n_tok": [1]}}}
                    for q in cfgm["t2_questions"]]}}}
    for k_, v in over.items():
        if k_ in r["config"]:
            r["config"][k_] = v
        elif k_ == "cut":
            r["layouts"][P0["pid"]]["cut"] = v
    return r
with tempfile.TemporaryDirectory() as td:
    good, bad_t, bad_cut = (os.path.join(td, n) for n in ("good.json", "bad_t.json", "bad_cut.json"))
    json.dump(fake_stage1(), open(good, "w"))
    json.dump(fake_stage1(T=0.5), open(bad_t, "w"))
    json.dump(fake_stage1(cut=3), open(bad_cut, "w"))
    rg, dg = xp.stage1_reuse([good], cfgm, plains, probes, "spec")
    rb, db = xp.stage1_reuse([bad_t], cfgm, plains, probes, "spec")
    rc, dc = xp.stage1_reuse([bad_cut], cfgm, plains, probes, "spec")
check("stage 1 reuse: an exact match is reused; a different T or a different prompt length is not",
      rg["matched"] == [P0["pid"]] and dg[P0["pid"]]["t1"][0]["texts"] == ["a", "b"] and not rb["matched"]
      and not db and not rc["matched"], f"T: {rb['reasons']}; cut: {list(rc['reasons'].values())}")
print(f"\n{len(FAILS)} failed: {FAILS}" if FAILS else "\nall passed", f"({time.time() - t0:.0f} s)")
sys.exit(1 if FAILS else 0)
