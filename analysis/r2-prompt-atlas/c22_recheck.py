"""C22 recheck (the lead's request after the methods referee): the fame trend of the knowledge rank test, with the name-only
and description-only readouts each centred on their own mean.

python c22_recheck.py -> c22_recheck.json

Rank of a figure's own description among its source's descriptions (Euclidean, own-centred) from its name-only readout
(9B prompt side, question 1). Per fame bin: gods by Wikidata sitelinks (0-5, 6-20, 21-60, 61+), people by Pantheon HPI
quartiles. Trend: Spearman across personas between fame and 1/rank; and a permutation test (2,000 shuffles of fame,
seed 0) on the Spearman correlation of fame with the rank-first indicator. Raw (as first run) beside own-centred.
"""
import json
import os
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import r2_analysis as A  # noqa: E402


def ranks(N, Dm):
    D = cdist(N, Dm)
    return np.array([1 + int((D[i] < D[i, i]).sum()) for i in range(len(N))])


def trend(fame, rank, rng):
    rr = 1.0 / rank
    first = (rank == 1).astype(float)
    rho_rr, p_rr = spearmanr(fame, rr)
    rho_f = spearmanr(fame, first)[0]
    perm = np.array([spearmanr(rng.permutation(fame), first)[0] for _ in range(2000)])
    p_perm = float((np.abs(perm) >= abs(rho_f)).mean())
    return dict(spearman_fame_vs_reciprocal_rank=float(rho_rr), p=float(p_rr),
                spearman_fame_vs_rank_first=float(rho_f), p_permutation=p_perm)


def main():
    g = A.groups(A.MAIN)
    cat, people = A.D.load_catalogue(), A.D.load_people()
    pids = A.plans.r2_personas()
    meta = {}
    for l in open(os.path.join(ROOT, "pantheon", "pantheon.jsonl"), encoding="utf-8"):
        f = json.loads(l)
        meta[(f["name"], f["tradition"])] = f
    rng = np.random.default_rng(0)
    out = {}
    for s in ("pan", "people"):
        ps = [p for p in pids if A.D.source(p) == s and f"{p}|name" in g]
        N = np.stack([g[f"{p}|name"] for p in ps])
        Dm = np.stack([g[f"{p}|desc"] for p in ps])
        if s == "pan":
            fame = np.array([meta.get((cat[p]["name"], cat[p].get("tradition")), {}).get("sitelinks") for p in ps], dtype=object)
            has = np.array([isinstance(x, int) for x in fame])
            fame_v = fame[has].astype(float)
            bins = {"0-5": (0, 6), "6-20": (6, 21), "21-60": (21, 61), "61+": (61, 10 ** 9)}
            binof = lambda x: next(b for b, (lo, hi) in bins.items() if lo <= x < hi)  # noqa: E731
        else:
            fame_v = np.array([float(people[p]["hpi"]) for p in ps])
            has = np.ones(len(ps), bool)
            q = np.quantile(fame_v, [0.25, 0.5, 0.75])
            binof = lambda x: "Q1" if x <= q[0] else "Q2" if x <= q[1] else "Q3" if x <= q[2] else "Q4"  # noqa: E731
        row = dict(n=len(ps), n_with_fame=int(has.sum()))
        for mode in ("raw", "own"):
            n_, d_ = (N, Dm) if mode == "raw" else (N - N.mean(0), Dm - Dm.mean(0))
            rk = ranks(n_, d_)[has]
            by = {}
            for b in sorted({binof(x) for x in fame_v}, key=lambda b: list(bins) .index(b) if s == "pan" else b):
                m = np.array([binof(x) == b for x in fame_v])
                by[b] = dict(n=int(m.sum()), rank_first=float((rk[m] == 1).mean()), top5=float((rk[m] <= 5).mean()))
            row[mode] = dict(by_bin=by, overall_rank_first=float((rk == 1).mean()), **trend(fame_v, rk, rng))
        out[s] = row
        for mode in ("raw", "own"):
            r = row[mode]
            print(f"{s:6s} {mode}: " + " | ".join(f"{b} {v['rank_first']:.3f} (n={v['n']})" for b, v in r["by_bin"].items())
                  + f" | rho(fame,1/rank) {r['spearman_fame_vs_reciprocal_rank']:+.3f} p={r['p']:.2g}"
                  + f" | rho(fame,first) {r['spearman_fame_vs_rank_first']:+.3f} perm p={r['p_permutation']:.3f}")
    json.dump(out, open(os.path.join(HERE, "c22_recheck.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
