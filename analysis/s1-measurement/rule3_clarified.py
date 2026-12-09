"""Rule 3 as clarified by the planning session (27 Nov 2026), on the S1 top-up data.

python rule3_clarified.py  -> rule3_clarified.json here

Known: d(real name only, its description only) < d(invented name only, the same description only), "nearer" beyond
noise: a bootstrap over the 24 questions (1,000 resamples, seed 0) of the difference
  delta = d(invented, desc) - d(real, desc); known if the 5th percentile of delta is above 0 (one-sided 95%).
Population level: for each figure, rank its own description among all 38 figures' descriptions by distance from the
name-only readout (top-1, top-5), for the real name and for the invented name; famous and obscure separately.
Readouts: per-request vectors (1024-d projection, layer 16 unless stated), means over the two wordings per question.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
sys.path.insert(0, HERE)
from s1_topup import load_resp  # noqa: E402

B = 1000


def main():
    import plans
    info = json.load(open(os.path.join(ROOT, "analysis", "q35-9b-abl__s1b", "s1b_info.json"), encoding="utf-8"))
    Q = sorted(info["questions"])
    k1, v1, sel = load_resp("q35-9b-abl__s1")
    k2, v2, _ = load_resp("q35-9b-abl__s1b")
    keys, vecs = k1 + k2, np.concatenate([v1, v2])
    famous = [p for p, k, n, d in plans.named_s1()]
    obscure = info["obscure"]
    named = famous + obscure
    rows = collections.defaultdict(list)  # (pid, cond, qid) -> rows (two wordings)
    for i, k in enumerate(keys):
        pid, cond, w, qid, _ = k.split("|")
        if cond in ("name", "desc", "twinname") and qid.isdigit() and int(qid) in Q:
            rows[(pid, cond, int(qid))].append(i)
    rng = np.random.default_rng(0)
    boots = rng.integers(0, len(Q), size=(B, len(Q)))
    out = {}
    for name in sel:
        X = vecs[:, sel.index(name), :]
        # per-question means: [figure, question, dim] for each condition
        T = {c: np.stack([np.stack([X[rows[(p, c, q)]].mean(0) for q in Q]) for p in named]) for c in ("name", "desc", "twinname")}
        full = {c: T[c].mean(1) for c in T}
        d_real = np.linalg.norm(full["name"] - full["desc"], axis=1)
        d_inv = np.linalg.norm(full["twinname"] - full["desc"], axis=1)
        known_point = d_real < d_inv
        known_boot = []
        for i in range(len(named)):
            delta = []
            for b in boots:
                n_, d_, t_ = T["name"][i, b].mean(0), T["desc"][i, b].mean(0), T["twinname"][i, b].mean(0)
                delta.append(np.linalg.norm(t_ - d_) - np.linalg.norm(n_ - d_))
            known_boot.append(bool(np.percentile(delta, 5) > 0))
        known_boot = np.array(known_boot)

        def ranks(src):
            D = np.linalg.norm(full[src][:, None, :] - full["desc"][None, :, :], axis=2)  # figure x description
            return np.array([1 + int((D[i] < D[i, i]).sum()) for i in range(len(named))])
        r_real, r_inv = ranks("name"), ranks("twinname")
        res = {}
        for g, idx in (("famous", range(len(famous))), ("obscure", range(len(famous), len(named))), ("all", range(len(named)))):
            idx = list(idx)
            res[g] = dict(n=len(idx), known=float(known_boot[idx].mean()), known_point=float(known_point[idx].mean()),
                          real_top1=float((r_real[idx] == 1).mean()), real_top5=float((r_real[idx] <= 5).mean()),
                          invented_top1=float((r_inv[idx] == 1).mean()), invented_top5=float((r_inv[idx] <= 5).mean()))
        res["per_figure"] = {p: dict(known=bool(known_boot[i]), rank_real=int(r_real[i]), rank_invented=int(r_inv[i]))
                             for i, p in enumerate(named)}
        out[name] = res
        print(f"{name:12s}", {g: {k: round(v, 2) for k, v in res[g].items()} for g in ("famous", "obscure")})
    out["chance_top1"], out["chance_top5"] = 1 / len(named), 5 / len(named)
    json.dump(out, open(os.path.join(HERE, "rule3_clarified.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
