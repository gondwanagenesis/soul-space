"""Exploratory follow-up to the pilot census (not pre-registered): the census rule found no K at which two methods agree,
so the source-centred 9B map reads as smooth. Two looks at what arises anyway:
1. the k-means partition at its most stable K in 5..15 (k-means only; labelled a partition of a continuum, not archetypes);
2. stable directions: FastICA with 11 components, stability across 10 subsamples, and each stable component's top
   members per source at its far end (skew-signed).
python archetype_explore.py -> archetype_explore.json, archetype_explore_summary.txt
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
    from sklearn.cluster import KMeans
    from sklearn.decomposition import FastICA
    g = A.groups(A.MAIN)
    cat, people = A.D.load_catalogue(), A.D.load_people()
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
    curve = json.load(open(os.path.join(HERE, "archetype_census.json")))["curve"]
    K = max(range(5, 16), key=lambda k: curve[str(k)]["stab_kmeans"])

    def name(p):
        nm = people[p]["name"] if A.D.source(p) == "people" else cat[p]["name"]
        return nm.replace("_", " ")[:30]
    lab = KMeans(K, n_init=10, random_state=0).fit_predict(Z)
    lines = [f"k-means partition at K={K} (stability {curve[str(K)]['stab_kmeans']:.3f}; Ward does not reproduce it)"]
    parts = []
    for c in range(K):
        idx = np.where(lab == c)[0]
        mix = collections.Counter(src[idx])
        sh = {s: mix[s] / len(idx) for s in mix}
        cross = sum(v >= 0.05 for v in sh.values()) >= 4 and max(sh.values()) <= 0.6
        cen = Z[idx].mean(0)
        mem = {}
        for s in ("role", "pan", "fic", "people", "ph", "occ", "trait", "self", "agent"):
            js = idx[src[idx] == s]
            if len(js):
                mem[s] = [name(pids[j]) for j in js[np.argsort(np.linalg.norm(Z[js] - cen, axis=1))[:4]]]
        parts.append(dict(cluster=c, size=int(len(idx)), cross_source=bool(cross), shares={s: round(v, 3) for s, v in sh.items()}, members=mem))
    parts.sort(key=lambda r: -r["size"])
    for r in parts:
        lines.append(f"[c{r['cluster']}] n={r['size']} cross={r['cross_source']} top mix: "
                     + ", ".join(f"{s} {v:.2f}" for s, v in sorted(r["shares"].items(), key=lambda x: -x[1])[:4]))
        for s in ("role", "pan", "fic", "people", "self"):
            if s in r["members"]:
                lines.append(f"     {s:6s}: {' / '.join(r['members'][s])}")
    # stable directions (ICA)
    nc = 11
    full = FastICA(nc, random_state=0, max_iter=2000).fit(Z)
    Cf = full.components_ / np.linalg.norm(full.components_, axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    stab = []
    for i in range(10):
        s_ = np.sort(rng.choice(len(Z), int(0.8 * len(Z)), replace=False))
        c = FastICA(nc, random_state=i + 1, max_iter=2000).fit(Z[s_]).components_
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        stab.append(np.abs(Cf @ c.T).max(1))
    stab = np.mean(stab, 0)
    S_ = Z @ Cf.T
    comps = []
    lines.append(f"ICA, {nc} components: stability per component " + ", ".join(f"{x:.2f}" for x in stab))
    for j in np.argsort(-stab):
        sc = S_[:, j] * np.sign(skew(S_[:, j]))  # the long tail points to the high end
        mix = collections.Counter(src[np.argsort(-sc)[:200]])
        mem = {}
        for s in ("role", "pan", "fic", "people", "ph", "self"):
            js = np.where(src == s)[0]
            mem[s] = [name(pids[k]) for k in js[np.argsort(-sc[js])[:4]]]
        comps.append(dict(component=int(j), stability=float(stab[j]), skew=float(abs(skew(S_[:, j]))),
                          top200_mix=dict(mix.most_common(4)), members=mem))
        if stab[j] >= 0.8:
            lines.append(f"[ica{j}] stability {stab[j]:.2f} |skew| {abs(skew(S_[:, j])):.2f} top-200 mix {dict(mix.most_common(3))}")
            for s in ("role", "pan", "fic", "people", "self"):
                lines.append(f"     {s:6s}: {' / '.join(mem[s])}")
    json.dump(dict(K=K, partition=parts, ica=comps), open(os.path.join(HERE, "archetype_explore.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    open(os.path.join(HERE, "archetype_explore_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
