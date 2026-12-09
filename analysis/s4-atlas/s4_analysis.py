"""S4 core atlas: the analyses pre-registered in PREREG.md (written before the data existed).

python s4_analysis.py   -> s4_results.json, coords_core.csv here; persona_dirs.npz for the steering side
"""
import collections
import csv
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ABL, ORIG = "q35-9b-abl__s4core", "q35-9b__s4roles"
LAYER = 16
RNG = np.random.default_rng(0)


def load_groups(run):
    """{variant: {"pid|cond": array}} from vectors/s*.npz (final names only, never .partial)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "analysis", run, "vectors", "vectors", "s[0-9][0-9].npz"))):
        z = np.load(f)
        for k in z.files:
            if k.endswith(("_names", "_n")) or k in ("target_layer", "save_layers"):
                continue
            for n, v in zip(z[k + "_names"], z[k]):
                out.setdefault(k, {})[str(n)] = v.astype(np.float32)
    return out


def center(M):
    return M - M.mean(0, keepdims=True)


def corr_rows(A, B):
    A, B = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1))


def source(pid):
    return pid.split(":")[0] if ":" in pid else pid


def reliability(G, var, pids):
    H = G["half_" + var]
    A = np.stack([H[f"{p}|frame"][0] for p in pids])
    B = np.stack([H[f"{p}|frame"][1] for p in pids])
    r = corr_rows(center(A), center(B))
    sb = 2 * r / (1 + r)
    return sb, A, B


def pca(X, k):
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:k].T, Vt[:k], S


def twonn(X):
    from sklearn.neighbors import NearestNeighbors
    d, _ = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)
    mu = d[:, 2] / np.maximum(d[:, 1], 1e-12)
    mu = mu[mu > 1]
    return float(len(mu) / np.log(mu).sum())


def rsa(X, Y):
    """Spearman correlation of the upper triangles of the cosine-distance matrices of centred rows."""
    def dist(M):
        M = center(M)
        M = M / np.linalg.norm(M, axis=1, keepdims=True)
        return 1 - M @ M.T
    iu = np.triu_indices(len(X), 1)
    return float(spearmanr(dist(X)[iu], dist(Y)[iu])[0])


def loo_procrustes(X, Y, k=50):
    """Leave-one-out orthogonal Procrustes from X to Y in each one's top-k PCA space; top-1 retrieval of the left-out."""
    from scipy.linalg import orthogonal_procrustes
    Xp, _, _ = pca(X, k)
    Yp, _, _ = pca(Y, k)
    hits = 0
    for i in range(len(X)):
        m = np.ones(len(X), bool)
        m[i] = False
        R, _ = orthogonal_procrustes(Xp[m], Yp[m])
        pred = Xp[i] @ R
        d = np.linalg.norm(Yp - pred, axis=1)
        hits += int(np.argmin(d) == i)
    return hits / len(X)


def main():
    G = load_groups(ABL)
    info = json.load(open(os.path.join(ROOT, "analysis", ABL, "run_info.json"), encoding="utf-8"))
    sets = json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))
    pids = list(sets["core"])
    res = dict(run=ABL, n_personas=len(pids))

    # 1. reliability (primary and secondary readouts)
    rel = {}
    for var in ("reply", "last", "first32"):
        sb, _, _ = reliability(G, var, pids)
        rel[var] = dict(frac_ge_08=float((sb >= 0.8).mean()), median=float(np.median(sb)), p05=float(np.percentile(sb, 5)),
                        below=[(pids[i], round(float(sb[i]), 3)) for i in np.argsort(sb) if sb[i] < 0.8][:40],
                        by_source={s: float((sb[[source(p) == s for p in pids]] >= 0.8).mean()) for s in ("role", "pan", "default")})
        print(f"reliability {var}: {rel[var]['frac_ge_08']:.3f} of personas >= 0.8, median {rel[var]['median']:.3f}")
    res["reliability"] = rel
    sb_reply = reliability(G, "reply", pids)[0]

    # 2. coordinates
    M = np.stack([G["reply"][f"{p}|frame"][LAYER] for p in pids])
    coords, Vt, S = pca(M, 50)
    ev = S ** 2 / (S ** 2).sum()
    res["pca_explained_first10"] = [round(float(x), 4) for x in ev[:10]]
    with open(os.path.join(HERE, "coords_core.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pid", "source", "reliability"] + [f"pc{i + 1}" for i in range(10)])
        for i, p in enumerate(pids):
            w.writerow([p, source(p), round(float(sb_reply[i]), 4)] + [round(float(x), 4) for x in coords[i, :10]])
    np.savez(os.path.join(ROOT, "analysis", ABL, "vectors", "coords_core50.npz"), pids=np.array(pids), coords=coords.astype(np.float32),
             components=Vt.astype(np.float32), mean=M.mean(0).astype(np.float32))
    ends = {}
    for j in range(5):
        o = np.argsort(coords[:, j])
        ends[f"pc{j + 1}"] = dict(low=[pids[i] for i in o[:6]], high=[pids[i] for i in o[-6:][::-1]])
    res["pc_ends"] = ends

    # 3. dimension counts on a source-balanced sample
    roles = [p for p in pids if source(p) == "role"]
    pans = sorted(RNG.choice([p for p in pids if source(p) == "pan"], len(roles), replace=False).tolist())
    bal = roles + pans
    _, A, B = reliability(G, "reply", bal)
    Ac, Bc = center(A), center(B)
    _, VtA, _ = pca(A, 100)
    sa, sbb = Ac @ VtA.T, Bc @ VtA.T
    rs = np.array([np.corrcoef(sa[:, j], sbb[:, j])[0, 1] for j in range(VtA.shape[0])])

    def consecutive(th):
        n = 0
        while n < len(rs) and rs[n] >= th:
            n += 1
        return n
    Mm = (A + B) / 2
    noise = (A - B) / 2
    ev_tot = np.linalg.svd(center(Mm), compute_uv=False) ** 2
    ev_noise = np.linalg.svd(center(noise), compute_uv=False) ** 2
    n_above = int(np.sum(ev_tot[:len(ev_noise)] > ev_noise))
    reliable_share = 1 - ev_noise.sum() / ev_tot.sum()
    pr = float(ev_tot.sum() ** 2 / (ev_tot ** 2).sum())
    _, _, Sfull = pca(Mm, 100)
    res["dimensions"] = dict(n_balanced=len(bal), replication_r07_total=int((rs >= 0.7).sum()), replication_r07_consecutive=consecutive(0.7),
                             replication_r05_total=int((rs >= 0.5).sum()), replication_r05_consecutive=consecutive(0.5),
                             replication_r_first15=[round(float(x), 3) for x in rs[:15]],
                             noise_ceiling_eigs_above=n_above, reliable_variance_share=float(reliable_share),
                             participation_ratio=pr, twonn=twonn(pca(Mm, 50)[0]))
    d = res["dimensions"]
    print("dimensions:", {k: v for k, v in d.items() if k != "replication_r_first15"})

    # 4. regions on the reliable components
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    kc = max(2, d["replication_r05_consecutive"])
    Ma = np.stack([G["reply"][f"{p}|frame"][LAYER] for p in bal])
    Ca, VtC, _ = pca(Ma, kc)
    Pa, Pb = Ac @ VtC.T, Bc @ VtC.T
    stab = {}
    for k in range(4, 16):
        la = fcluster(linkage(Pa, "ward"), k, "maxclust")
        lb = fcluster(linkage(Pb, "ward"), k, "maxclust")
        stab[k] = float(adjusted_rand_score(la, lb))
    kbest = max(stab, key=stab.get)
    lab = fcluster(linkage(Ca, "ward"), kbest, "maxclust")
    src = [source(p) for p in bal]
    regions = []
    for c in sorted(set(lab)):
        mem = [bal[i] for i in range(len(bal)) if lab[i] == c]
        comp = collections.Counter(source(p) for p in mem)
        top = comp.most_common(1)[0]
        regions.append(dict(region=int(c), size=len(mem), sources=dict(comp), source_region=top[1] / len(mem) >= 0.9,
                            examples=mem[:12]))
    res["regions"] = dict(n_components=kc, stability_ari=stab, k=kbest, ami_with_source=float(adjusted_mutual_info_score(src, lab)),
                          regions=regions)
    print(f"regions: k={kbest} (ARI {stab[kbest]:.3f}), AMI with source {res['regions']['ami_with_source']:.3f}, "
          f"source regions {sum(r['source_region'] for r in regions)}/{len(regions)}")

    # 5. knowledge score for the pantheon figures
    pan_meta = {}
    for l in open(os.path.join(ROOT, "pantheon", "pantheon.jsonl"), encoding="utf-8"):
        f = json.loads(l)
        pan_meta[(f["name"], f["tradition"])] = f
    cat = {json.loads(l)["pid"]: json.loads(l) for l in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8")}
    rows = []
    for p in pids:
        if source(p) != "pan" or f"{p}|name" not in G["reply"]:
            continue
        N, Dd, TW = (G["reply"][f"{p}|{c}"][LAYER] for c in ("name", "desc", "twin"))
        dn, dt = float(np.linalg.norm(N - Dd)), float(np.linalg.norm(N - TW))
        sl = pan_meta.get((cat[p]["name"], cat[p].get("tradition")), {}).get("sitelinks")
        rows.append(dict(pid=p, known=dn < dt, score=(dt - dn) / dt, sitelinks=sl))
    sc = [r["score"] for r in rows if isinstance(r["sitelinks"], int)]
    sl = [r["sitelinks"] for r in rows if isinstance(r["sitelinks"], int)]
    rho = spearmanr(sc, sl)
    res["knowledge"] = dict(n=len(rows), known_rate=float(np.mean([r["known"] for r in rows])),
                            spearman_score_sitelinks=float(rho[0]), p=float(rho[1]), n_with_sitelinks=len(sc),
                            known_rate_by_sitelinks={b: float(np.mean([r["known"] for r in rows if isinstance(r["sitelinks"], int) and lo <= r["sitelinks"] < hi]))
                                                     for b, (lo, hi) in {"0-5": (0, 6), "6-20": (6, 21), "21-60": (21, 61), "61+": (61, 10 ** 6)}.items()
                                                     if any(isinstance(r["sitelinks"], int) and lo <= r["sitelinks"] < hi for r in rows)})
    json.dump(rows, open(os.path.join(HERE, "knowledge_pantheon.json"), "w"), indent=0)
    print("knowledge:", res["knowledge"])

    # 6. original against abliterated, roles + default
    O = load_groups(ORIG)
    rp = roles + ["default"]
    Xa = np.stack([G["reply"][f"{p}|frame"][LAYER] for p in rp])
    Xo = np.stack([O["reply"][f"{p}|frame"][LAYER] for p in rp])
    da, do = Xa[:-1] - Xa[-1], Xo[:-1] - Xo[-1]
    cos = (da * do).sum(1) / (np.linalg.norm(da, axis=1) * np.linalg.norm(do, axis=1))
    emb = np.load(os.path.join(HERE, "role_prompt_embeddings.npz"))
    etexts = [str(t) for t in emb["texts"]]
    E = emb["Qwen__Qwen3-Embedding-0.6B"]
    epos = {t: i for i, t in enumerate(etexts)}
    sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
    import describe as D
    import plans
    Ef = np.stack([E[epos[plans.FRAME.format(x=D.frame_x(p, cat, None))]] for p in roles])
    res["abliteration"] = dict(cos_role_minus_default_mean=float(cos.mean()), cos_median=float(np.median(cos)), cos_min=float(cos.min()),
                               lowest=[(roles[i], round(float(cos[i]), 3)) for i in np.argsort(cos)[:5]],
                               rsa_models=rsa(Xa[:-1], Xo[:-1]), rsa_abl_text=rsa(Xa[:-1], Ef), rsa_orig_text=rsa(Xo[:-1], Ef),
                               procrustes_top1=loo_procrustes(Xa[:-1], Xo[:-1]))
    print("abliteration:", {k: v for k, v in res["abliteration"].items() if k != "lowest"})

    # 7. against the paper's released vectors (their bespoke prompts; text baseline from those prompts)
    rel_out = {}
    Eb = []
    for p in roles:
        d_ = json.load(open(os.path.join(ROOT, "data", "assistant-axis-repo", "src", "data", "roles", "instructions",
                                         p.split(":", 1)[1] + ".json"), encoding="utf-8"))
        Eb.append(np.mean([E[epos[x["pos"]]] for x in d_["instruction"]], 0))
    Eb = np.stack(Eb)
    for model, layer in (("qwen-3-32b", 32), ("gemma-2-27b", 22), ("llama-3.3-70b", 40)):
        base = os.path.join(ROOT, "data", "assistant-axis-vectors", model, "role_vectors")
        have = [p for p in roles if os.path.exists(os.path.join(base, p.split(":", 1)[1] + ".pt"))]
        R = np.stack([torch.load(os.path.join(base, p.split(":", 1)[1] + ".pt"), weights_only=True)[layer].float().numpy() for p in have])
        idx = [roles.index(p) for p in have]
        rel_out[model] = dict(n=len(have), rsa_ours_released=rsa(Xa[idx], R), rsa_ours_text_frame=rsa(Xa[idx], Ef[idx]),
                              rsa_released_text_bespoke=rsa(R, Eb[idx]), rsa_text_frame_vs_bespoke=rsa(Ef[idx], Eb[idx]))
        print(model, rel_out[model])
    res["released"] = rel_out

    # persona directions for the steering side (all layers, frame condition)
    pd = {p.split(":")[-1]: G["reply"][f"{p}|frame"] for p in ("role:pirate", "role:ghost", "role:teenager", "default")}
    np.savez(os.path.join(ROOT, "analysis", ABL, "persona_dirs.npz"), layers=np.arange(pd["default"].shape[0]),
             **{k: v.astype(np.float16) for k, v in pd.items()},
             note=np.array("reply-average means, all layers, prompt 'You are a <role>.' (default: no system prompt), "
                           "16 atlas questions, abliterated Qwen3.5-9B; direction = role - default"))
    np.savez(os.path.join(ROOT, "analysis", ABL, "vectors", "role_vectors_all_layers.npz"), pids=np.array(rp),
             vecs=np.stack([G["reply"][f"{p}|frame"] for p in rp]).astype(np.float16))
    json.dump(res, open(os.path.join(HERE, "s4_results.json"), "w"), indent=1)
    print("wrote s4_results.json, coords_core.csv, persona_dirs.npz")


if __name__ == "__main__":
    main()
