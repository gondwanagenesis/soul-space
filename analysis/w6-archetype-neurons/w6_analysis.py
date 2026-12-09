"""W6 archetype neurons, the registered analysis (PREREG.md "Analysis" and "Naming"), run locally on w6_modal.py's output.

python analysis/w6-archetype-neurons/w6_analysis.py            -> w6_results.json and a short printout
python analysis/w6-archetype-neurons/w6_analysis.py --quick    -> fewer resamples (development only, not reported)
python analysis/w6-archetype-neurons/w6_analysis.py --explore  -> w6_results_explore.json: NOT registered; the d gate is
    lifted and the whole K grid scanned, every other rule as registered (amendments 1-2)

The shuffled-persona null is the amended one (PREREG amendment 2: template tokens stay in place); the registered null's
dimension result is kept beside it as "dimension_registered_null".

A persona's sketch is the mean of its tokens' sketch rows (exact by linearity), so every persona set (real, name-removed,
shuffled null) is a sparse average of the same token table.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.stats import skew

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
K_GRID = [5, 10, 15, 20, 25, 30, 40, 50, 60]
k_GRID = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
D_CAP, STABLE, ARI_MIN, AGREE, TAIL, SRC_MIN, SRC_N, SRC_MAX = 60, 0.9, 0.6, 0.5, 200, 3, 10, 0.8
N_SUB, N_PAIRS, N_NULL, FRAC = 20, 10, 5, 0.8
N_CONC = 20   # amendment 1: shuffled draws for the per-component concentration test
warnings.filterwarnings("ignore", message=".*did not converge.*")


# ------------------------------------------------------------------ building persona matrices
def mean_matrix(rows, n_tok):
    r, c, v = [], [], []
    for i, t in enumerate(rows):
        for x in t:
            r.append(i)
            c.append(x)
            v.append(1.0 / len(t))
    return csr_matrix((np.array(v, np.float32), (r, c)), shape=(len(rows), n_tok))


def token_rows(flat, offs):
    return [flat[offs[i]:offs[i + 1]].tolist() for i in range(len(offs) - 1)]


TEMPLATE_DF = 0.5   # amendment 2: a token in at least half of a source's descriptions is template and stays in place


def shuffled(rows, sources, seed, template_df=None):
    """The null: within each source, pool its descriptions' tokens and deal them back at the same lengths.
    With template_df (amendment 2), each description keeps its own template tokens (those in at least that share of
    the source's descriptions) and only the rest are pooled and redealt, at each description's own count."""
    rng = np.random.default_rng(seed)
    out = [None] * len(rows)
    for s in sorted(set(sources)):
        idx = [i for i, x in enumerate(sources) if x == s]
        keep = set()
        if template_df:
            df = {}
            for i in idx:
                for x in set(rows[i]):
                    df[x] = df.get(x, 0) + 1
            keep = {x for x, c in df.items() if c >= template_df * len(idx)}
        fixed = [[x for x in rows[i] if x in keep] for i in idx]
        free = [[x for x in rows[i] if x not in keep] for i in idx]
        pool = np.array([x for f in free for x in f], np.int64)
        rng.shuffle(pool)
        k = 0
        for j, i in enumerate(idx):
            n = len(free[j])
            out[i] = fixed[j] + pool[k:k + n].tolist()
            k += n
    return out


def centre(Y, src, remove_source=True):
    X = np.array(Y, np.float64)
    if not remove_source:
        return X - X.mean(0)
    for s in np.unique(src):
        m = src == s
        X[m] -= X[m].mean(0)
    return X


# ------------------------------------------------------------------ the pipeline pieces
def pca(X, r):
    from sklearn.utils.extmath import randomized_svd
    U, s, Vt = randomized_svd(X, n_components=r, n_iter=6, random_state=0)
    return U * s, s ** 2 / (len(X) - 1), Vt


def ica(P, K, seed=0):
    from sklearn.decomposition import FastICA
    f = FastICA(n_components=K, whiten="unit-variance", random_state=seed, max_iter=1000, tol=1e-4)
    S = f.fit_transform(P[:, :K])
    sg = np.sign(skew(S, axis=0))
    sg[sg == 0] = 1
    return S * sg, f.components_ * sg[:, None], f.mean_


def match(A, B):
    """Hungarian matching of columns of A to columns of B by |corr|; returns the matched |corr| per column of A."""
    a = (A - A.mean(0)) / (A.std(0) + 1e-12)
    b = (B - B.mean(0)) / (B.std(0) + 1e-12)
    c = np.abs(a.T @ b) / len(a)
    i, j = linear_sum_assignment(-c)
    out = np.zeros(A.shape[1])
    out[i] = c[i, j]
    return out


def best_corr(A, B):
    a = (A - A.mean(0)) / (A.std(0) + 1e-12)
    b = (B - B.mean(0)) / (B.std(0) + 1e-12)
    c = np.abs(a.T @ b) / len(a)
    return c.max(1), c.argmax(1)


def ica_stability(Y, src, K_list, n_sub, seed=0, remove_source=True):
    """Full-data ICA for each K, and the median matched |corr| of each component over 80% subsamples."""
    n = len(Y)
    rmax = max(K_list)
    P, ev, Vt = pca(centre(Y, src, remove_source), rmax)
    full = {K: ica(P, K) for K in K_list}
    rng = np.random.default_rng(seed)
    st = {K: [] for K in K_list}
    for b in range(n_sub):
        idx = np.sort(rng.choice(n, int(FRAC * n), replace=False))
        Pb, _, _ = pca(centre(Y[idx], src[idx], remove_source), rmax)
        for K in K_list:
            Sb, _, _ = ica(Pb, K, seed=b + 1)
            st[K].append(match(full[K][0][idx], Sb))
    stab = {K: np.median(np.array(st[K]), 0) for K in K_list}
    return P, ev, Vt, full, stab


def kmeans_stability(Pw, k_list, n_pairs, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    n = len(Pw)
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    jobs = []
    for k in k_list:
        for p in range(n_pairs):
            jobs.append((k, p, np.sort(rng.choice(n, int(FRAC * n), replace=False)), np.sort(rng.choice(n, int(FRAC * n), replace=False))))

    def one(k, p, ia, ib):
        la = KMeans(k, n_init=10, random_state=2 * p).fit(Pw[ia]).labels_
        lb = KMeans(k, n_init=10, random_state=2 * p + 1).fit(Pw[ib]).labels_
        _, a_i, b_i = np.intersect1d(ia, ib, return_indices=True)
        return k, adjusted_rand_score(la[a_i], lb[b_i])
    res = Parallel(n_jobs=4, prefer="threads")(delayed(one)(*j) for j in jobs)
    return {k: float(np.mean([a for kk, a in res if kk == k])) for k in k_list}


def judge(S, stab, labels, src, n_clusters):
    """Per component: stable, agrees with a cluster, cross-source; and the tail's source counts."""
    n = len(S)
    sizes = np.bincount(labels, minlength=n_clusters)
    ok_g = [g for g in range(n_clusters) if 20 <= sizes[g] <= n / 4]
    rows = []
    for c in range(S.shape[1]):
        order = np.argsort(-S[:, c])
        best, bg = 0.0, -1
        for g in ok_g:
            top = order[:sizes[g]]
            ov = float((labels[top] == g).mean())
            if ov > best:
                best, bg = ov, g
        tail = src[order[:TAIL]]
        u, cnt = np.unique(tail, return_counts=True)
        tc = dict(zip(u.tolist(), cnt.tolist()))
        cross = sum(v >= SRC_N for v in tc.values()) >= SRC_MIN and max(tc.values()) <= SRC_MAX * TAIL
        rows.append(dict(component=c, stability=round(float(stab[c]), 3), stable=bool(stab[c] >= STABLE), cluster=int(bg),
                         cluster_overlap=round(best, 3), agrees=bool(best >= AGREE), tail_sources=tc, cross_source=bool(cross),
                         archetype=bool(stab[c] >= STABLE and best >= AGREE and cross)))
    return rows


def whiten(P, K):
    return P[:, :K] / (P[:, :K].std(0) + 1e-12)


def eta2(score, src):
    tot = ((score - score.mean()) ** 2).sum()
    btw = sum(((score[src == s].mean() - score.mean()) ** 2) * (src == s).sum() for s in np.unique(src))
    return float(btw / tot)


# ------------------------------------------------------------------ main
def main(quick=False, explore=False):
    t0 = time.time()
    n_sub, n_pairs, n_null, n_conc = (4, 3, 2, 4) if quick else (N_SUB, N_PAIRS, N_NULL, N_CONC)
    z = np.load(os.path.join(HERE, "w6_raw.npz"))
    S = json.load(open(os.path.join(HERE, "w6_summary.json"), encoding="utf-8"))
    cat = {}
    for line in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8"):
        x = json.loads(line)
        cat[x["pid"]] = x
    pids = S["pids"]
    src = np.array([p.split(":")[0] for p in pids])
    names = [cat[p].get("name") or p for p in pids]
    utext = S["tokens"]["unique_text"]
    T0, T1 = z["T0"].astype(np.float32), z["T1"].astype(np.float32)
    T = T0 + T1
    rows = token_rows(z["flat"], z["offsets"])
    nT = len(T)
    C = mean_matrix(rows, nT)
    Y, Y0, Y1 = C @ T, C @ T0, C @ T1
    R = {"n_personas": len(pids), "sources": {s: int((src == s).sum()) for s in np.unique(src)}, "quick": quick}
    # ---- 2-3: null draws and the dimension d
    _, ev, _ = pca(centre(Y, src), D_CAP)
    reg = np.array([pca(centre(mean_matrix(shuffled(rows, src, sd), nT) @ T, src), D_CAP)[1] for sd in range(n_null)])
    R["dimension_registered_null"] = dict(d=int(np.argmax(ev <= np.percentile(reg, 95, axis=0))) if (ev <= np.percentile(reg, 95, axis=0)).any() else D_CAP,
                                          null_eig_p95=np.percentile(reg, 95, axis=0).round(4).tolist())
    nulls = [mean_matrix(shuffled(rows, src, sd, TEMPLATE_DF), nT) @ T for sd in range(n_null)]
    nev = np.array([pca(centre(Yn, src), D_CAP)[1] for Yn in nulls])
    thr = np.percentile(nev, 95, axis=0)
    d = 0
    while d < D_CAP and ev[d] > thr[d]:
        d += 1
    R["dimension"] = dict(d=d, real_eig=ev[:D_CAP].round(4).tolist(), null_eig_p95=thr.round(4).tolist())
    print(f"d = {d}  ({time.time() - t0:.0f}s)", flush=True)
    # ---- 4: ICA and K
    # explore (not registered): the d gate is lifted and the whole K grid is scanned
    K_list = K_GRID if explore else ([K for K in K_GRID if 2 <= K <= max(d, 2)] or [max(d, 2)])
    P, ev, Vt, full, stab = ica_stability(Y, src, K_list, n_sub)
    n_stable = {K: int((stab[K] >= STABLE).sum()) for K in K_list}
    K = max(K_list, key=lambda k: (n_stable[k], -k))
    R["ica"] = dict(K_grid=K_list, n_stable=n_stable, K=K, stability={k: stab[k].round(3).tolist() for k in K_list})
    print(f"K = {K}, stable by K {n_stable}  ({time.time() - t0:.0f}s)", flush=True)
    Sc, comp, mean_ = full[K]
    # ---- 5: k-means
    from sklearn.cluster import KMeans
    Pw = whiten(P, K)
    ari = kmeans_stability(Pw, k_GRID, n_pairs)
    kk = max(k_GRID, key=lambda k: (ari[k], -k))
    labels = KMeans(kk, n_init=10, random_state=0).fit(Pw).labels_
    R["kmeans"] = dict(ari=ari, k=kk, counts=bool(ari[kk] >= ARI_MIN), sizes=np.bincount(labels).tolist())
    print(f"k = {kk}, ARI {ari[kk]:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    if ari[kk] < ARI_MIN:
        labels = np.full(len(Y), -1)
    # ---- 6-8
    J = judge(Sc, stab[K], labels if ari[kk] >= ARI_MIN else np.zeros(len(Y), int), src, kk if ari[kk] >= ARI_MIN else 1)
    if ari[kk] < ARI_MIN:
        for r in J:
            r["agrees"], r["archetype"] = False, False
    if d < 2 and not explore:  # no dimension beyond the null: nothing can count (the K = 2 fit is kept only for description)
        for r in J:
            r["archetype"] = False
        R["note"] = "d < 2: no component exceeds the shuffled-persona null in variance"
    arch = [r["component"] for r in J if r["archetype"]]
    R["components"] = J
    R["n_archetypes"] = len(arch)
    # ---- 9: the null with the same K and k
    null_counts = []
    for i, Yn in enumerate(nulls):
        Pn, _, _, fn, sn = ica_stability(Yn, src, [K], n_sub, seed=100 + i)
        Sn = fn[K][0]
        ln = KMeans(kk, n_init=10, random_state=0).fit(whiten(Pn, K)).labels_
        Jn = judge(Sn, sn[K], ln, src, kk)
        null_counts.append(dict(stable=sum(r["stable"] for r in Jn), agree=sum(r["agrees"] for r in Jn),
                                cross=sum(r["cross_source"] for r in Jn), archetypes=sum(r["archetype"] for r in Jn)))
    R["null"] = dict(draws=null_counts, max_archetypes=max(c["archetypes"] for c in null_counts),
                     max_stable=max(c["stable"] for c in null_counts))
    R["verdict"] = dict(archetypes_beat_null=bool(len(arch) > R["null"]["max_archetypes"]),
                        stable_beat_null=bool(n_stable[K] > R["null"]["max_stable"]))
    print(f"archetypes {len(arch)}, null {null_counts}  ({time.time() - t0:.0f}s)", flush=True)
    # ---- amendment 1: concentration. Variance of each component's score in the real personas against the same
    # direction's variance in N_CONC shuffled draws (seeds 0..N_CONC-1, the first five being step 9's draws).
    Xc = centre(Y, src)
    Wdir = Vt[:K].T @ comp.T                                   # sketch-space direction of each component
    v_real = (Xc @ Wdir).var(0)
    v_null = np.array([(centre(mean_matrix(shuffled(rows, src, sd, TEMPLATE_DF), nT) @ T, src) @ Wdir).var(0) for sd in range(n_conc)])
    for r in J:
        c = r["component"]
        r["concentration_ratio"] = round(float(v_real[c] / v_null[:, c].max()), 3)
        r["concentrated"] = bool(v_real[c] > v_null[:, c].max())
        r["archetype_amended"] = bool(r["archetype"] and r["concentrated"])
    R["n_archetypes_amended"] = sum(r["archetype_amended"] for r in J)
    print(f"amended archetypes {R['n_archetypes_amended']}  ({time.time() - t0:.0f}s)", flush=True)
    # ---- check: no source removal
    Pr, _, _, fr, sr = ica_stability(Y, src, [K], n_sub, seed=200, remove_source=False)
    Sr = fr[K][0]
    lr_ = KMeans(kk, n_init=10, random_state=0).fit(whiten(Pr, K)).labels_
    Jr = judge(Sr, sr[K], lr_, src, kk)
    e2 = [eta2(Sr[:, c], src) for c in range(K)]
    R["no_source_removal"] = dict(eta2=[round(x, 3) for x in e2], n_source_components=int(sum(x >= 0.5 for x in e2)),
                                  n_archetypes=sum(r["archetype"] and e2[r["component"]] < 0.5 for r in Jr),
                                  best_match_to_primary=best_corr(Sc, Sr)[0].round(3).tolist())
    # ---- 10: NMF on the neuron panel
    from sklearn.decomposition import NMF
    Zp = centre(z["Z"].astype(np.float32), src)
    Zs = np.hstack([np.maximum(Zp, 0), np.maximum(-Zp, 0)]).astype(np.float32)
    Wn = NMF(K, init="nndsvda", max_iter=400 if not quick else 100, random_state=0).fit_transform(Zs)
    nm, _ = best_corr(Sc, Wn)
    R["nmf"] = dict(best_corr=nm.round(3).tolist())
    # ---- 11: baselines without the MLPs
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfTransformer
    cnt = csr_matrix((np.ones(len(z["flat"]), np.float32), (np.repeat(np.arange(len(rows)), np.diff(z["offsets"])), z["flat"])),
                     shape=(len(rows), nT))
    Xt = TruncatedSVD(min(1024, nT - 1), random_state=0).fit_transform(TfidfTransformer().fit_transform(cnt))
    Ye = C @ z["TE"].astype(np.float32)
    base = {}
    for nm_, Yb in (("tfidf", Xt), ("embedding", Ye)):
        Pb, _, _ = pca(centre(Yb, src), K)
        Sb, _, _ = ica(Pb, K)
        bc, _ = best_corr(Sc, Sb)
        base[nm_] = bc.round(3).tolist()
    R["baselines"] = base
    # ---- name-removed variant
    sp = z["spans"]
    rows_nn = [[x for k, x in enumerate(t) if not (sp[i][0] <= k < sp[i][1])] or t for i, t in enumerate(rows)]
    Pn2, _, _ = pca(centre(mean_matrix(rows_nn, nT) @ T, src), K)
    Snn, _, _ = ica(Pn2, K)
    R["name_removed_best_corr"] = best_corr(Sc, Snn)[0].round(3).tolist()
    # ---- naming (after everything above is fixed)
    per_tok_personas = np.zeros(nT, int)
    for t in rows:
        per_tok_personas[np.unique(t)] += 1
    tok_score = T @ Wdir
    Zc = Zp
    zc = (Zc - Zc.mean(0)) / (Zc.std(0) + 1e-12)
    pm = z["panel_meta"]
    writes = S["panel_writes"]
    Xc0, Xc1 = centre(Y0, src), centre(Y1, src)
    named = []
    for r in J:
        c = r["component"]
        sc = Sc[:, c]
        order = np.argsort(-sc)
        ts = np.where(per_tok_personas >= 5, tok_score[:, c], -np.inf)
        s0, s1 = Xc0 @ Wdir[:, c], Xc1 @ Wdir[:, c]
        scn = (sc - sc.mean()) / sc.std()
        corr = zc.T @ scn / len(scn)
        top_n = np.argsort(-np.abs(corr))[:20]
        wr = {}
        for j in top_n:
            for t in (writes[j]["promotes"] if corr[j] > 0 else writes[j]["demotes"])[:8]:
                wr[t] = wr.get(t, 0) + 1
        named.append(dict(
            component=c, archetype=r["archetype"], archetype_amended=r["archetype_amended"],
            top_personas=[f"{names[i]} [{src[i]}]" for i in order[:20]],
            bottom_personas=[f"{names[i]} [{src[i]}]" for i in order[-8:][::-1]],
            top_tokens=[utext[t] for t in np.argsort(-ts)[:20]],
            neurons=[dict(layer=int(pm[j, 0]), neuron=int(pm[j, 1]), r=round(float(corr[j]), 3),
                          writes=(writes[j]["promotes"] if corr[j] > 0 else writes[j]["demotes"])[:8]) for j in top_n[:8]],
            writes_common=sorted(wr, key=lambda t: -wr[t])[:15],
            depth_share_0_15=round(float(np.cov(s0, sc)[0, 1] / sc.var()), 3) if sc.var() > 0 else None,
            depth_share_16_31=round(float(np.cov(s1, sc)[0, 1] / sc.var()), 3) if sc.var() > 0 else None,
            nmf_corr=float(nm[c]), tfidf_corr=base["tfidf"][c], embedding_corr=base["embedding"][c],
            name_removed_corr=R["name_removed_best_corr"][c]))
    R["named"] = named
    R["layers"] = S.get("layers")
    R["seconds"] = round(time.time() - t0)
    R["explore"] = explore
    out = ("w6_results_quick" if quick else "w6_results") + ("_explore" if explore else "") + ".json"
    json.dump(R, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"WROTE {out}: d={d} K={K} k={kk} ARI={ari[kk]:.2f} stable={n_stable[K]} archetypes={len(arch)} "
          f"amended={R['n_archetypes_amended']} "
          f"null max archetypes={R['null']['max_archetypes']} stable={R['null']['max_stable']}  {R['seconds']}s")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, explore="--explore" in sys.argv)
