"""R2 prompt-side atlas: the measures in PREREG.md.

python r2_analysis.py  -> r2_results.json, coords_r2_9b.csv here (runs whatever model runs exist)

Readout: last prompt token at the middle layer. Persona means are full width (vectors/s00.npz, "last"); per-question
vectors are 1,024-d random projections (s00_resp.npz).
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "s4-atlas"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
import s4_analysis as S  # noqa: E402
import plans  # noqa: E402
import describe as D  # noqa: E402

MODELS = ["q35-2b-abl", "q35-4b-abl", "q35-9b-abl", "q35-27b-abl"]
MAIN = "q35-9b-abl"
EMB = ["sentence-transformers/all-mpnet-base-v2", "Qwen/Qwen3-Embedding-0.6B"]


def run_dir(m):
    return os.path.join(ROOT, "analysis", f"{m}__r2", "vectors", "vectors")


def runs(m):
    """The main run and any top-up (e.g. {m}__r2_top for sources added to the catalogue after the main run)."""
    return [os.path.basename(d) for d in sorted(glob.glob(os.path.join(ROOT, "analysis", f"{m}__r2*")))
            if glob.glob(os.path.join(d, "vectors", "vectors", "s00.npz"))]


def groups(m):
    out = {}
    for r in runs(m):
        out.update({k: v[0].astype(np.float64) for k, v in S.load_groups(r)["last"].items()})
    return out


def per_request(m):
    out = {}
    for r in runs(m):
        z = np.load(glob.glob(os.path.join(ROOT, "analysis", r, "vectors", "vectors", "s[0-9][0-9]_resp.npz"))[0])
        out.update({str(k): v[0].astype(np.float64) for k, v in zip(z["keys"], z["vecs"])})
    return out


def ccos(Q, T):
    mu = np.concatenate([Q, T]).mean(0)
    Q, T = Q - mu, T - mu
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    return Q @ T.T


def ident(sim, labels_q=None, labels_t=None):
    """top-1 / top-5 of the true match (row i <-> column i); with labels, a hit is any column with the same label."""
    n = len(sim)
    order = np.argsort(-sim, 1)
    if labels_q is None:
        rank = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(n)])
        return dict(top1=float((rank == 1).mean()), top5=float((rank <= 5).mean()), n=n)
    lt = np.array(labels_t)
    hit1 = np.array([lt[order[i, 0]] == labels_q[i] for i in range(n)])
    hit5 = np.array([labels_q[i] in set(lt[order[i, :5]]) for i in range(n)])
    return dict(top1=float(hit1.mean()), top5=float(hit5.mean()), n=n, scored="by work")


def twonn_curve(X, rng, ns=(100, 300, 1000, 3000)):
    Xc = X - X.mean(0)
    U, Sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:256].T
    out = {}
    for n in list(ns) + [len(X)]:
        if n > len(X):
            continue
        draws = 5 if n < 3000 else 1
        vals, base = [], []
        for _ in range(draws):
            idx = rng.choice(len(X), n, replace=False)
            vals.append(S.twonn(Z[idx]))
            G = rng.standard_normal((n, len(X))) @ Z / np.sqrt(len(X))  # Gaussian with the data's covariance
            base.append(S.twonn(G))
        out[str(n)] = dict(twonn=float(np.mean(vals)), gaussian_same_cov=float(np.mean(base)))
    lam = Sv ** 2
    return out, float(lam.sum() ** 2 / (lam ** 2).sum()), (lam / lam.sum())[:20].round(4).tolist()


def ident_curve(R, pids, qids, ks=(1, 2, 3, 5, 8, 12, 20, 30, 50)):
    A = np.stack([R[f"{p}|canon|0|{qids[0]}|0"] for p in pids])
    B = np.stack([R[f"{p}|canon|0|{qids[1]}|0"] for p in pids])
    A, B = A - A.mean(0), B - B.mean(0)  # each question centred on its own mean (the question offset is not persona)
    M = (A + B) / 2
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    out = {}
    for k in ks:
        a, b = A @ Vt[:k].T, B @ Vt[:k].T
        d = cdist(a, b, "sqeuclidean")
        rank = (d < d[np.arange(len(pids)), np.arange(len(pids))][:, None]).sum(1) + 1
        out[str(k)] = dict(top1=float((rank == 1).mean()), bits=float(np.log2(len(pids)) - np.log2(rank).mean()))
    return out


def source_r2(X, src):
    mu = X.mean(0)
    tot = ((X - mu) ** 2).sum()
    btw = sum((src == s).sum() * ((X[src == s].mean(0) - mu) ** 2).sum() for s in set(src))
    return float(btw / tot)


def cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def main():
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    from sklearn.metrics import adjusted_rand_score
    have = [m for m in MODELS if glob.glob(os.path.join(run_dir(m), "s00.npz"))]
    pids = plans.r2_personas()
    src = np.array([D.source(p) for p in pids])
    roles = [p for p in pids if D.source(p) == "role"]
    rng = np.random.default_rng(0)
    sub = sorted(rng.choice(len(pids), 2000, replace=False).tolist())
    res = dict(models=have, n_personas=len(pids), per_model={})
    Xs, role_lab = {}, {}
    for m in have:
        g = groups(m)
        X = np.stack([g[f"{p}|canon"] for p in pids])
        Xs[m] = X
        r = {}
        r["twonn"], r["participation_ratio"], r["explained_first20"] = twonn_curve(X, np.random.default_rng(0))
        R = per_request(m)
        r["identification_same_prompt"] = dict(
            note="question 1 against question 213; both share the system prompt, so this is not evidence of persona encoding",
            all=ident_curve(R, pids, plans.R2_QIDS),
            core576=ident_curve(R, [p for p in json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))["core"] if p != "default"],
                                plans.R2_QIDS))
        r["source_r2"] = source_r2(X, src)
        Xr = np.stack([g[f"{p}|canon"] for p in roles])
        role_lab[m] = fcluster(linkage(Xr - Xr.mean(0), "ward"), 8, "maxclust")
        res["per_model"][m] = r
        print(m, "PR", round(r["participation_ratio"], 2), "twonn", {k: round(v["twonn"], 1) for k, v in r["twonn"].items()},
              "source R2", round(r["source_r2"], 3))
    res["between_models"] = {}
    for i, a in enumerate(have):
        for b in have[i + 1:]:
            res["between_models"][f"{a}~{b}"] = dict(
                rsa=float(spearmanr(pdist(Xs[a][sub]), pdist(Xs[b][sub]))[0]), cka=cka(Xs[a][sub], Xs[b][sub]),
                role_regions_ari=float(adjusted_rand_score(role_lab[a], role_lab[b])))
    if MAIN in have:
        res["main"] = main_model(groups(MAIN), pids)
    json.dump(res, open(os.path.join(HERE, "r2_results.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_model"}, indent=1)[:5000])


def main_model(g, pids):
    from scipy.spatial.distance import pdist
    cat, people = D.load_catalogue(), D.load_people()
    out = {}
    # (b) cross-description identification against text embeddings
    z = np.load(os.path.join(HERE, "baseline_embeddings.npz"))
    tix = {str(t): i for i, t in enumerate(z["texts"])}
    E = {e: z[e.replace("/", "__")].astype(np.float64) for e in EMB}
    cd = {}
    for s in ("pan", "people", "fic"):
        ps = [p for p in pids if D.source(p) == s and f"{p}|name" in g]
        nd = {p: D.name_desc(p, cat, people) for p in ps}
        labels = [cat[p]["meta"]["work"] for p in ps] if s == "fic" else None
        N = np.stack([g[f"{p}|name"] for p in ps])
        Dm = np.stack([g[f"{p}|desc"] for p in ps])
        row = {"model": dict(name_to_desc=ident(ccos(N, Dm), labels, labels), desc_to_name=ident(ccos(Dm, N), labels, labels))}
        for e in EMB:
            En = np.stack([E[e][tix[plans.FRAME.format(x=nd[p][0])]] for p in ps])
            Ed = np.stack([E[e][tix[plans.FRAME.format(x=nd[p][1])]] for p in ps])
            row[e] = dict(name_to_desc=ident(ccos(En, Ed), labels, labels), desc_to_name=ident(ccos(Ed, En), labels, labels))
        best = max(row[e]["name_to_desc"]["top1"] for e in EMB)
        row["passes"] = bool(row["model"]["name_to_desc"]["top1"] > best) if s != "fic" else None
        cd[s] = row
    out["cross_description"] = cd
    # (c) mentioned, not played
    d = g["default|canon"]
    rows = []
    for p in plans.stratified_2000():
        c, m = g[f"{p}|canon"], g[f"{p}|mention"]
        t = float((m - d) @ (c - d) / ((c - d) @ (c - d)))
        rows.append((D.source(p), t, bool(np.linalg.norm(m - d) < np.linalg.norm(m - c))))
    by = {}
    for s in sorted({r[0] for r in rows}):
        rs = [r for r in rows if r[0] == s]
        by[s] = dict(n=len(rs), nearer_default=float(np.mean([r[2] for r in rs])), median_position=float(np.median([r[1] for r in rs])))
    out["mention"] = dict(n=len(rows), nearer_default=float(np.mean([r[2] for r in rows])),
                          median_position=float(np.median([r[1] for r in rows])), passes=bool(np.mean([r[2] for r in rows]) > 0.5),
                          by_source=by)
    # knowledge at scale, one question
    meta = {}
    for l in open(os.path.join(ROOT, "pantheon", "pantheon.jsonl"), encoding="utf-8"):
        f = json.loads(l)
        meta[(f["name"], f["tradition"])] = f
    kn = {}
    for s in ("pan", "people", "fic"):
        ps = [p for p in pids if D.source(p) == s and f"{p}|twinname" in g]
        N, Dm, T = (np.stack([g[f"{p}|{c}"] for p in ps]) for c in ("name", "desc", "twinname"))
        dr, di = np.linalg.norm(N - Dm, axis=1), np.linalg.norm(T - Dm, axis=1)
        known, score = dr < di, (di - dr) / di
        DD = lambda Q: cdist(Q, Dm)  # noqa: E731
        if s == "fic":
            work = np.array([cat[p]["meta"]["work"] for p in ps])
            def first(Dist):
                return np.array([work[np.argmin(Dist[i])] == work[i] for i in range(len(ps))])
            r1, i1 = first(DD(N)), first(DD(T))
            row = dict(n=len(ps), known=float(known.mean()), real_first_by_work=float(r1.mean()), invented_first_by_work=float(i1.mean()),
                       chance_by_work=float(np.mean([(work == w).mean() for w in work])))
        else:
            def ranks(Dist):
                return np.array([1 + int((Dist[i] < Dist[i, i]).sum()) for i in range(len(ps))])
            rr, ri = ranks(DD(N)), ranks(DD(T))
            row = dict(n=len(ps), known=float(known.mean()), real_top1=float((rr == 1).mean()), real_top5=float((rr <= 5).mean()),
                       invented_top1=float((ri == 1).mean()), invented_top5=float((ri <= 5).mean()), chance_top1=1 / len(ps))
            if s == "pan":
                sl = np.array([meta.get((cat[p]["name"], cat[p].get("tradition")), {}).get("sitelinks") for p in ps], dtype=object)
                has = np.array([isinstance(x, int) for x in sl])
                row["spearman_score_sitelinks"] = float(spearmanr(score[has], sl[has].astype(float))[0])
                row["by_sitelinks"] = {}
                for b, (lo, hi) in {"0-5": (0, 6), "6-20": (6, 21), "21-60": (21, 61), "61+": (61, 10 ** 6)}.items():
                    mm = np.array([isinstance(x, int) and lo <= x < hi for x in sl])
                    row["by_sitelinks"][b] = dict(n=int(mm.sum()), known=float(known[mm].mean()), real_top1=float((rr[mm] == 1).mean()),
                                                  real_top5=float((rr[mm] <= 5).mean()), invented_top5=float((ri[mm] <= 5).mean()))
            else:
                hpi = np.array([float(people[p]["hpi"]) for p in ps])
                row["spearman_score_hpi"] = float(spearmanr(score, hpi)[0])
                qs = np.quantile(hpi, [0.25, 0.5, 0.75])
                row["by_hpi_quartile"] = {}
                for qi in range(4):
                    lo = -np.inf if qi == 0 else qs[qi - 1]
                    hi = np.inf if qi == 3 else qs[qi]
                    mm = (hpi > lo) & (hpi <= hi)
                    row["by_hpi_quartile"][f"Q{qi + 1}"] = dict(n=int(mm.sum()), known=float(known[mm].mean()),
                                                                real_top1=float((rr[mm] == 1).mean()), real_top5=float((rr[mm] <= 5).mean()),
                                                                invented_top5=float((ri[mm] <= 5).mean()))
                json.dump([dict(pid=p, known=bool(known[i]), score=round(float(score[i]), 4), rank_real=int(rr[i]), rank_invented=int(ri[i]))
                           for i, p in enumerate(ps)], open(os.path.join(HERE, "knowledge_people_r2.json"), "w"), indent=0)
        kn[s] = row
    out["knowledge"] = kn
    # against S4's long-reply map (core 576)
    G4 = S.load_groups(S.ABL)
    core = [p for p in json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))["core"] if p != "default"]
    A = np.stack([G4["reply"][f"{p}|frame"][S.LAYER] for p in core])
    Bm = np.stack([g[f"{p}|canon"] for p in core])
    gods = [i for i, p in enumerate(core) if D.source(p) == "pan"]
    out["vs_s4_long_reply"] = dict(all576=float(spearmanr(pdist(A), pdist(Bm))[0]),
                                   gods300=float(spearmanr(pdist(A[gods]), pdist(Bm[gods]))[0]))
    # coordinates for the page (first 3 PCs of the 9B prompt-side map)
    X = np.stack([g[f"{p}|canon"] for p in pids])
    C, _, _ = S.pca(X, 3)
    with open(os.path.join(HERE, "coords_r2_9b.csv"), "w", encoding="utf-8") as fh:
        fh.write("pid,source,pc1,pc2,pc3\n")
        for p, c in zip(pids, C):
            fh.write(f"{p},{D.source(p)},{c[0]:.4f},{c[1]:.4f},{c[2]:.4f}\n")
    return out


if __name__ == "__main__":
    main()
