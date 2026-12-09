"""Pilot archetype census on the 9B prompt-side map (programme revision 10; the lead's request, 27 Nov 2026).

python archetype_census.py  -> archetype_census.json, archetype_census_summary.txt here

No archetype list and no word list goes in. Steps (fixed before running):
1. Personas: the deduplicated map (one self-generated persona per name), gods one per figure (catalogue "pan_unique").
2. Remove what is only source: subtract each source's mean vector. Then PCA to 50 components (whitened by nothing).
3. Two clustering methods: k-means (k-means++, 10 inits) and Ward agglomerative, K = 2..30.
   Stability: 20 subsamples of 80% (seed 0); mean pairwise ARI on shared personas, per method and K.
   Agreement: ARI between the two methods' full-data partitions at each K.
   K chosen as the K in 3..30 maximising min(stability_kmeans, stability_ward) among those with agreement >= 0.4;
   the curves are reported whatever is chosen.
4. Factorisation check: FastICA with K components on the same 50; component stability = mean best-match |cos| across
   10 subsamples.
5. Structures that span sources: a cluster counts as cross-source if at least 4 sources each hold at least 5% of it and no
   source holds more than 60%. For each cluster: size, source mix, the 5 members nearest its centre from every source.
   Names come afterwards, from the members, by the reader.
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

KS = list(range(2, 31))
B_SUB, FRAC, SEED = 20, 0.8, 0


def main():
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.cluster import KMeans
    from sklearn.decomposition import FastICA
    from sklearn.metrics import adjusted_rand_score as ari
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
    U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    Z = (X - X.mean(0)) @ Vt[:50].T
    rng = np.random.default_rng(SEED)
    n = len(pids)
    subs = [np.sort(rng.choice(n, int(FRAC * n), replace=False)) for _ in range(B_SUB)]

    def km(Zs, K, seed=0):
        return KMeans(K, n_init=10, random_state=seed).fit_predict(Zs)

    def stability(labels_list):
        vals = []
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                common, ia, ib = np.intersect1d(subs[i], subs[j], return_indices=True)
                vals.append(ari(labels_list[i][ia], labels_list[j][ib]))
        return float(np.mean(vals))
    # Ward: one linkage per subsample, cut at every K
    ward_links = [linkage(Z[s], "ward") for s in subs]
    full_ward = linkage(Z, "ward")
    curve = {}
    for K in KS:
        lk = [km(Z[s], K, seed=i) for i, s in enumerate(subs)]
        lw = [fcluster(L, K, "maxclust") for L in ward_links]
        fk, fw = km(Z, K), fcluster(full_ward, K, "maxclust")
        curve[K] = dict(stab_kmeans=stability(lk), stab_ward=stability(lw), agreement=float(ari(fk, fw)))
        print(K, {k: round(v, 3) for k, v in curve[K].items()}, flush=True)
    ok = [K for K in KS if K >= 3 and curve[K]["agreement"] >= 0.4]
    Kc = max(ok, key=lambda K: min(curve[K]["stab_kmeans"], curve[K]["stab_ward"])) if ok else None
    out = dict(n=n, sources=dict(collections.Counter(src)), curve=curve, K_chosen=Kc)
    lines = [f"n={n}; K curve (stab_kmeans, stab_ward, agreement):"]
    lines += [f"  K={K}: {v['stab_kmeans']:.3f} {v['stab_ward']:.3f} {v['agreement']:.3f}" for K, v in curve.items()]
    if Kc:
        lab = km(Z, Kc)
        cents = np.stack([Z[lab == c].mean(0) for c in range(Kc)])

        def name(p):
            nm = people[p]["name"] if A.D.source(p) == "people" else cat[p]["name"]
            return nm.replace("_", " ")[:32]
        clusters = []
        for c in range(Kc):
            idx = np.where(lab == c)[0]
            mix = collections.Counter(src[idx])
            shares = {s: mix[s] / len(idx) for s in mix}
            cross = sum(v >= 0.05 for v in shares.values()) >= 4 and max(shares.values()) <= 0.6
            d = np.linalg.norm(Z[idx] - cents[c], axis=1)
            members = {}
            for s in sorted(mix, key=lambda s: -mix[s]):
                js = idx[src[idx] == s]
                dj = np.linalg.norm(Z[js] - cents[c], axis=1)
                members[s] = [name(pids[j]) for j in js[np.argsort(dj)[:5]]]
            clusters.append(dict(cluster=c, size=int(len(idx)), cross_source=bool(cross),
                                 shares={s: round(v, 3) for s, v in sorted(shares.items(), key=lambda x: -x[1])}, members=members))
        clusters.sort(key=lambda r: -r["size"])
        out["clusters"] = clusters
        # ICA check at K
        ica_full = FastICA(Kc, random_state=0, max_iter=1000).fit(Z).components_
        ica_full /= np.linalg.norm(ica_full, axis=1, keepdims=True)
        match = []
        for i, s in enumerate(subs[:10]):
            comp = FastICA(Kc, random_state=i + 1, max_iter=1000).fit(Z[s]).components_
            comp /= np.linalg.norm(comp, axis=1, keepdims=True)
            match.append(np.abs(ica_full @ comp.T).max(1))
        match = np.mean(match, 0)
        # how ICA components line up with the k-means centres
        cn = cents / np.linalg.norm(cents, axis=1, keepdims=True)
        out["ica"] = dict(stability_per_component=[round(float(x), 3) for x in match], median_stability=float(np.median(match)),
                          best_cos_with_cluster_centres=[round(float(x), 3) for x in np.abs(ica_full @ cn.T).max(1)])
        lines.append(f"K chosen = {Kc}; ICA median stability {np.median(match):.3f}")
        for r in clusters:
            lines.append(f"[c{r['cluster']}] n={r['size']} cross_source={r['cross_source']} mix={r['shares']}")
            for s, m in r["members"].items():
                lines.append(f"     {s:6s}: {' / '.join(m)}")
    json.dump(out, open(os.path.join(HERE, "archetype_census.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    open(os.path.join(HERE, "archetype_census_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
