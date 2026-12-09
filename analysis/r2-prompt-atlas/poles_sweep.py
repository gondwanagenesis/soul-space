"""Pilot ICA poles across n = 4..20 (the lead's request: the count must not depend on one setting).
Same data as archetype_census.py (9B prompt side, deduplicated, one god per figure, source means removed, PCA 50).
Per n: FastICA on all data, stability = mean best-match |cos| over 10 subsamples of 80% (seed 0), number of poles at
>= 0.9, and how many of those are cross-source (top-200 by skew-signed score: >= 4 sources at >= 5%, none > 60%).
python poles_sweep.py -> poles_sweep.json
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_analysis as A  # noqa: E402
import r2_dedup  # noqa: E402


def main():
    from scipy.stats import skew
    from sklearn.decomposition import FastICA
    g = A.groups(A.MAIN)
    sets = json.load(open(os.path.join(A.ROOT, "catalogue", "sets.json")))
    pan_unique = set(sets.get("pan_unique", sets["pan"]))
    _, keep, _ = r2_dedup.dedup_pids()
    pids = [p for p in keep if A.D.source(p) != "pan" or p in pan_unique]
    src = np.array([A.D.source(p) for p in pids])
    X = np.stack([g[f"{p}|canon"] for p in pids])
    for s in set(src):
        X[src == s] -= X[src == s].mean(0)
    _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    Z = (X - X.mean(0)) @ Vt[:50].T
    rng = np.random.default_rng(0)
    subs = [np.sort(rng.choice(len(Z), int(0.8 * len(Z)), replace=False)) for _ in range(10)]
    out = {}
    for n in range(4, 21):
        C = FastICA(n, random_state=0, max_iter=2000).fit(Z).components_
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        st = []
        for i, s in enumerate(subs):
            c = FastICA(n, random_state=i + 1, max_iter=2000).fit(Z[s]).components_
            c /= np.linalg.norm(c, axis=1, keepdims=True)
            st.append(np.abs(C @ c.T).max(1))
        st = np.mean(st, 0)
        S_ = Z @ C.T
        cross = []
        for j in range(n):
            sc = S_[:, j] * np.sign(skew(S_[:, j]))
            mix = collections.Counter(src[np.argsort(-sc)[:200]])
            sh = [v / 200 for v in mix.values()]
            cross.append(sum(x >= 0.05 for x in sh) >= 4 and max(sh) <= 0.6)
        stable = st >= 0.9
        out[n] = dict(median_stability=float(np.median(st)), n_stable=int(stable.sum()),
                      n_stable_cross=int((stable & np.array(cross)).sum()), stability=[round(float(x), 3) for x in st])
        print(n, out[n]["median_stability"].__round__(3), out[n]["n_stable"], out[n]["n_stable_cross"], flush=True)
    main_n = max([n for n in out if out[n]["median_stability"] >= 0.9], default=None)
    json.dump(dict(sweep=out, main_n=main_n), open(os.path.join(HERE, "poles_sweep.json"), "w"), indent=1)
    print("main n", main_n)


if __name__ == "__main__":
    main()
