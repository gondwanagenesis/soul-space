"""Knowledge rank tests rechecked with each condition centred on its own mean (the same joint-offset flaw as C20/C25).
R2 (9B prompt side, one question: gods, people) and S4 core (300 gods, reply average, 16 questions).
The rank of a figure's own description among all descriptions by Euclidean distance from its name-only readout, for the
real name and the invented name; and the floor test d(real, desc) < d(invented, desc). Raw (as originally run) and own-
centred (name, description and invented-name sets each centred on their own mean).
python knowledge_recheck.py -> knowledge_recheck.json"""
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial.distance import cdist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import r2_analysis as A  # noqa: E402


def ranks(Q, Dm):
    D = cdist(Q, Dm)
    return np.array([1 + int((D[i] < D[i, i]).sum()) for i in range(len(Q))])


def summary(N, Dm, T):
    out = {}
    for mode in ("raw", "own"):
        if mode == "own":
            n, d, t = N - N.mean(0), Dm - Dm.mean(0), T - T.mean(0)
        else:
            n, d, t = N, Dm, T
        rr, ri = ranks(n, d), ranks(t, d)
        floor = np.linalg.norm(n - d, axis=1) < np.linalg.norm(t - d, axis=1)
        out[mode] = dict(real_top1=float((rr == 1).mean()), real_top5=float((rr <= 5).mean()),
                         invented_top1=float((ri == 1).mean()), invented_top5=float((ri <= 5).mean()),
                         floor_known=float(floor.mean()))
    return out


def main():
    res = {"chance": {}}
    g = A.groups(A.MAIN)
    for s in ("pan", "people"):
        ps = [p for p in A.plans.r2_personas() if A.D.source(p) == s and f"{p}|twinname" in g]
        N, Dm, T = (np.stack([g[f"{p}|{c}"] for p in ps]) for c in ("name", "desc", "twinname"))
        res[f"r2_9b_{s}"] = dict(n=len(ps), **summary(N, Dm, T))
        res["chance"][f"r2_9b_{s}"] = 1 / len(ps)
    X = {}
    for run in ("q35-9b-abl__s4core", "q35-9b-abl__s4core_twinname"):
        for f in sorted(glob.glob(os.path.join(ROOT, "analysis", run, "vectors", "vectors", "s[0-9][0-9]_resp.npz"))):
            z = np.load(f)
            k = list(z["sel"]).index("reply@16")
            for key, v in zip(z["keys"], z["vecs"][:, k, :]):
                pid, cond, _, qid, _ = str(key).split("|")
                if cond in ("name", "desc", "twinname"):
                    X.setdefault((pid, cond), []).append(v.astype(np.float64))
    ps = sorted({p for (p, c) in X if c == "twinname"})
    N, Dm, T = (np.stack([np.mean(X[(p, c)], 0) for p in ps]) for c in ("name", "desc", "twinname"))
    res["s4_core_gods"] = dict(n=len(ps), **summary(N, Dm, T))
    res["chance"]["s4_core_gods"] = 1 / len(ps)
    json.dump(res, open(os.path.join(HERE, "knowledge_recheck.json"), "w"), indent=1)
    for k, v in res.items():
        if k != "chance":
            print(k, v["n"], "| raw", {a: round(b, 3) for a, b in v["raw"].items()}, "| own", {a: round(b, 3) for a, b in v["own"].items()})


if __name__ == "__main__":
    main()
