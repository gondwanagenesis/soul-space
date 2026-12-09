"""Nulls for the 9B pilot's recurring poles (the review board's chair synthesis; X2 PREREG step 7 applied to the pilot).

python pole_nulls.py -> pole_nulls.json

The same procedure on every dataset: the 12,466 census personas (census_pids.json), each source's mean removed, PCA 50;
FastICA at n = 4..20 (random_state 0), stability = mean best-match |cos| over 10 subsamples of 80% (seed 0); a pole is
a stable (>= 0.9) component whose 200 top members (skew-signed) are cross-source (>= 4 sources at >= 5%, none > 60%);
poles are matched across n at |cos| >= 0.8 and recur if present at >= 6 of the 17 settings.
Datasets: the 9B prompt-side map (real); a Gaussian with the real map's mean and covariance in the 50 PCs, carrying the
real source labels; text embeddings of the same prompts (mpnet, Qwen3-Embedding-0.6B); mpnet embeddings of W6-shuffled
prompts (amendment-2 rule, one draw).
Text-borne: a real recurring pole whose 200 top members have Jaccard >= 0.3 with the 200 top members of any stable
cross-source pole of a text-embedding sweep.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "r2-prompt-atlas"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))


def prep(X, src):
    X = X.astype(np.float64).copy()
    for s in set(src):
        X[src == s] -= X[src == s].mean(0)
    X -= X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:50].T


def sweep(Z, src):
    from scipy.stats import skew
    from sklearn.decomposition import FastICA
    rng = np.random.default_rng(0)
    subs = [np.sort(rng.choice(len(Z), int(0.8 * len(Z)), replace=False)) for _ in range(10)]
    poles = []
    per_n = {}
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
        k = 0
        for j in range(n):
            sg = np.sign(skew(S_[:, j])) or 1.0
            top = np.argsort(-(S_[:, j] * sg))[:200]
            mix = collections.Counter(src[top])
            sh = [v / 200 for v in mix.values()]
            if st[j] >= 0.9 and sum(x >= 0.05 for x in sh) >= 4 and max(sh) <= 0.6:
                poles.append(dict(n=n, v=C[j] * sg, top=set(top.tolist())))
                k += 1
        per_n[n] = dict(median_stability=float(np.median(st)), stable_cross=k)
    groups = []
    for p in poles:
        for gr in groups:
            if abs(float(gr["v"] @ p["v"])) >= 0.8 and p["n"] not in gr["ns"]:
                gr["ns"].append(p["n"])
                gr["vs"].append(p["v"] * np.sign(float(gr["v"] @ p["v"])))
                break
        else:
            groups.append(dict(v=p["v"], ns=[p["n"]], vs=[p["v"]]))
    rec = [g for g in groups if len(g["ns"]) >= 6]
    for g in rec:
        sc = np.mean([Z @ v for v in g["vs"]], 0)
        g["top"] = set(np.argsort(-sc)[:200].tolist())
    return dict(per_n=per_n, n_stable_cross_total=len(poles), n_distinct=len(groups), recurring=rec, all_poles=poles)


def main():
    import r2_analysis as A
    import describe as D
    pids = json.load(open(os.path.join(HERE, "census_pids.json")))
    src = np.array([D.source(p) for p in pids])
    g = A.groups(A.MAIN)
    data = {"real_9b": np.stack([g[f"{p}|canon"] for p in pids])}
    data["text_mpnet"] = np.load(os.path.join(HERE, "canon_emb_mpnet.npz"))["sentence-transformers__all-mpnet-base-v2"]
    q3 = os.path.join(HERE, "canon_emb_q3.npz")  # Qwen3-Embedding on an A10G (it timed out on CPU)
    if os.path.exists(q3):
        data["text_qwen3emb"] = np.load(q3)["Qwen__Qwen3-Embedding-0.6B"]
    data["shuffled_text_mpnet"] = np.load(os.path.join(HERE, "shuffled0_emb.npz"))["sentence-transformers__all-mpnet-base-v2"]
    Zs = {k: prep(v, src) for k, v in data.items()}
    cov = np.cov(Zs["real_9b"].T)
    Zs["gaussian_matched"] = np.random.default_rng(0).multivariate_normal(np.zeros(50), cov, size=len(pids))
    res = {k: sweep(Z, src) for k, Z in Zs.items()}
    real = res["real_9b"]["recurring"]
    text_poles = [p for k in ("text_mpnet", "text_qwen3emb") if k in res for p in res[k]["all_poles"]]
    borne = []
    for i, gr in enumerate(real):
        best = max((len(gr["top"] & p["top"]) / len(gr["top"] | p["top"]) for p in text_poles), default=0.0)
        borne.append(dict(pole=i, n_settings=len(gr["ns"]), best_jaccard_with_text_pole=round(best, 3), text_borne=bool(best >= 0.3)))
    out = {k: dict(recurring=len(v["recurring"]), recurring_settings=[len(g["ns"]) for g in v["recurring"]],
                   n_stable_cross_total=v["n_stable_cross_total"], n_distinct=v["n_distinct"], per_n=v["per_n"])
           for k, v in res.items()}
    out["real_poles_text_borne"] = borne
    json.dump(out, open(os.path.join(HERE, "pole_nulls.json"), "w"), indent=1)
    for k, v in out.items():
        if k != "real_poles_text_borne":
            print(f"{k:20s} recurring {v['recurring']} {v['recurring_settings']} | stable cross-source over all n {v['n_stable_cross_total']}, distinct {v['n_distinct']}")
    print("real poles text-borne:", borne)


if __name__ == "__main__":
    main()
