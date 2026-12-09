#!/usr/bin/env python
"""Phase 0 quantitative analysis of released Assistant Axis persona vectors.

Usage: python phase0.py <data_dir> <out_dir>
"""

import sys
import os
import json
import glob

import numpy as np
import torch
from scipy import stats
from scipy.cluster import hierarchy
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

MODELS = ["gemma-2-27b", "qwen-3-32b", "llama-3.3-70b"]
TARGET_LAYER = {"gemma-2-27b": 22, "qwen-3-32b": 32, "llama-3.3-70b": 40}
KS = [6, 8, 10, 12, 15]
SEED = 0


def TARGET_LAYER_BY_H(H):
    return {4608: 22, 5120: 32, 8192: 40}[H]


def load_pt(path):
    return torch.load(path, weights_only=True).float().numpy()


def load_stack(paths):
    arrs = [load_pt(p) for p in paths]
    return np.stack(arrs, axis=0)  # [N, L, H]


def load_model(base):
    role_paths = sorted(glob.glob(os.path.join(base, "role_vectors", "*.pt")))
    role_names = [os.path.basename(p)[:-3] for p in role_paths]
    roles = load_stack(role_paths)
    axis = load_pt(os.path.join(base, "assistant_axis.pt"))
    default = load_pt(os.path.join(base, "default_vector.pt"))
    return role_names, roles, axis, default


def load_traits(base):
    paths = sorted(glob.glob(os.path.join(base, "trait_vectors", "*.pt")))
    names = [os.path.basename(p)[:-3] for p in paths]
    return names, load_stack(paths)


def pca(X):
    """PCA by SVD of mean-centred X. Returns mean, Vt (dirs), S, var_ratio."""
    mean = X.mean(axis=0)
    Xc = X - mean
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig = S**2
    var_ratio = eig / eig.sum()
    return mean, Vt, S, var_ratio


def flip_pc1(Vt, axis_layer):
    v = Vt[0]
    u = axis_layer / np.linalg.norm(axis_layer)
    if float(np.dot(v, u)) < 0:
        Vt = Vt.copy()
        Vt[0] = -Vt[0]
    return Vt


def participation_ratio(S):
    eig = S**2
    return float(eig.sum() ** 2 / (eig**2).sum())


def variance_thresholds(var_ratio):
    cum = np.cumsum(var_ratio)
    out = {}
    for t in (0.5, 0.8, 0.9, 0.95):
        out[str(t)] = int(np.searchsorted(cum, t) + 1)
    return out


def twonn(X):
    """TwoNN intrinsic dimension (Facco et al. 2017)."""
    N = X.shape[0]
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)
    ds = np.sort(d, axis=1)
    r1 = ds[:, 0]
    r2 = ds[:, 1]
    mu = r2 / r1
    return float(N / np.log(mu).sum())


def cos_rows(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def cos_to_vec(X, v):
    v = v / np.linalg.norm(v)
    return cos_rows(X) @ v


def upper_tri(M):
    idx = np.triu_indices(M.shape[0], k=1)
    return M[idx]


def r4(x):
    return float(round(float(x), 4))


def clean(obj):
    """Recursively convert numpy to python and round floats to 4 decimals."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return r4(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return r4(obj)
    return obj


def analyse_model(base):
    names, roles, axis, default = load_model(base)
    n, L, H = roles.shape

    layer_profile = []
    target_pack = None
    for l in range(L):
        X = roles[:, l, :]
        mean, Vt, S, vr = pca(X)
        Vt = flip_pc1(Vt, axis[l])
        u = axis[l] / np.linalg.norm(axis[l])
        pc1 = Vt[0]
        cos_axis = float(abs(np.dot(pc1, u)))
        pr = participation_ratio(S)
        layer_profile.append(
            {
                "layer": l,
                "relative_depth": l / (L - 1),
                "pc1_var_ratio": float(vr[0]),
                "abs_cos_pc1_axis": cos_axis,
                "PR": pr,
            }
        )
        if l == TARGET_LAYER_BY_H(H):
            target_pack = (mean, Vt, S, vr, axis[l], default[l], X, pc1)

    mean, Vt, S, vr, ax_l, def_l, X, pc1 = target_pack
    u = ax_l / np.linalg.norm(ax_l)
    Xc = X - mean
    scores = Xc @ pc1

    # 1. reproduction
    reproduction = {
        "var_pc1_10": [float(v) for v in vr[:10]],
        "cos_pc1_axis": float(np.dot(pc1, u)),
    }

    # 2. dimensionality
    null_rng = np.random.default_rng(SEED)
    Xn = X.copy()
    for j in range(Xn.shape[1]):
        Xn[:, j] = X[null_rng.permutation(n), j]
    _, _, Sn, _ = pca(Xn)
    dimensionality = {
        "PR": participation_ratio(S),
        "twonn": twonn(X),
        "variance_pcs": variance_thresholds(vr),
        "null": {
            "PR": participation_ratio(Sn),
            "twonn": twonn(Xn),
        },
    }

    # 3. layer profile already built
    # 4. assistant position
    a_c = def_l - mean
    a_score = float(a_c @ pc1)
    a_z = float((a_score - scores.mean()) / scores.std())
    a_pct = float(stats.percentileofscore(scores, a_score, kind="rank"))
    cosines = cos_to_vec(Xc, a_c)
    order = np.argsort(cosines)[::-1][:8]
    nearest = [{"role": names[i], "cosine": float(cosines[i])} for i in order]
    assistant_position = {
        "pc1_score": a_score,
        "z_score": a_z,
        "percentile": a_pct,
        "nearest_roles": nearest,
    }

    result = {
        "target_layer": TARGET_LAYER_BY_H(H),
        "n_layers": L,
        "hidden": H,
        "reproduction": reproduction,
        "dimensionality": dimensionality,
        "layer_profile": layer_profile,
        "assistant_position": assistant_position,
    }
    pack = {
        "names": names,
        "Xc": Xc,
        "scores": scores,
        "pc1": pc1,
        "Vt20": Vt[:20],
        "unit_axis": u,
        "var_ratio": vr,
    }
    return result, pack


def procrustes(A, B):
    A = A / np.linalg.norm(A)
    B = B / np.linalg.norm(B)
    U, S, Vt = np.linalg.svd(A.T @ B)
    R = U @ Vt
    diff = A @ R - B
    return R, float(np.linalg.norm(diff)), float(np.linalg.norm(diff) ** 2)


def loo_procrustes(A, B):
    n = A.shape[0]
    top1 = 0
    top5 = 0
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        R, _, _ = procrustes(A[mask], B[mask])
        mapped = A[i] @ R
        cos = cos_to_vec(B, mapped)
        order = np.argsort(cos)[::-1]
        if order[0] == i:
            top1 += 1
        if i in order[:5]:
            top5 += 1
    return top1 / n, top5 / n


def cross_model(packs):
    sets = [set(packs[m]["names"]) for m in MODELS]
    assert sets[0] == sets[1] == sets[2], "role name sets differ across models"
    common = sorted(sets[0])
    idx = {m: {n: i for i, n in enumerate(packs[m]["names"])} for m in MODELS}

    Xc = {m: packs[m]["Xc"][[idx[m][n] for n in common]] for m in MODELS}
    sims = {}
    for m in MODELS:
        C = cos_rows(Xc[m])
        sims[m] = C @ C.T

    pairs = []
    rng = np.random.default_rng(SEED)
    for ai in range(len(MODELS)):
        for bi in range(ai + 1, len(MODELS)):
            a, b = MODELS[ai], MODELS[bi]
            rp = float(stats.pearsonr(upper_tri(sims[a]), upper_tri(sims[b]))[0])
            rs = float(stats.spearmanr(upper_tri(sims[a]), upper_tri(sims[b]))[0])
            obs = rp
            nperm = 1000
            ge = 0
            for _ in range(nperm):
                perm = rng.permutation(len(common))
                Bp = sims[b][perm][:, perm]
                stat = stats.pearsonr(upper_tri(sims[a]), upper_tri(Bp))[0]
                if stat >= obs:
                    ge += 1
            mantel_p = (ge + 1) / (nperm + 1)

            SA = Xc[a] @ packs[a]["Vt20"].T
            SB = Xc[b] @ packs[b]["Vt20"].T
            R, disp, disp_sq = procrustes(SA, SB)
            pairs.append(
                {
                    "models": [a, b],
                    "pearson_r": rp,
                    "spearman_r": rs,
                    "mantel_p": mantel_p,
                    "procrustes_disparity_fro": disp,
                    "procrustes_disparity_sq": disp_sq,
                }
            )

    loo = {}
    for a in MODELS:
        for b in MODELS:
            if a == b:
                continue
            SA = Xc[a] @ packs[a]["Vt20"].T
            SB = Xc[b] @ packs[b]["Vt20"].T
            t1, t5 = loo_procrustes(SA, SB)
            loo[f"{a}->{b}"] = {"top1": t1, "top5": t5}

    return {"pairs": pairs, "loo_directed": loo}


def cluster_models(packs):
    labels = {}
    n = len(packs[MODELS[0]]["names"])
    for m in MODELS:
        C = cos_rows(packs[m]["Xc"])
        labels[m] = {}
        for k in KS:
            ac = AgglomerativeClustering(n_clusters=k, linkage="ward")
            labels[m][k] = ac.fit_predict(C)

    ari = {}
    for k in KS:
        vals = {}
        for ai in range(len(MODELS)):
            for bi in range(ai + 1, len(MODELS)):
                a = MODELS[ai]
                b = MODELS[bi]
                vals[f"{a}|{b}"] = float(
                    adjusted_rand_score(labels[a][k], labels[b][k])
                )
        ari[str(k)] = vals

    mean_ari = {k: float(np.mean(list(ari[str(k)].values()))) for k in KS}
    chosen_k = max(KS, key=lambda k: mean_ari[k])

    co = np.zeros((n, n), dtype=float)
    runs = 0
    for m in MODELS:
        for k in KS:
            lab = labels[m][k]
            same = (lab[:, None] == lab[None, :]).astype(float)
            co += same
            runs += 1
    co /= runs

    D = 1.0 - co
    np.fill_diagonal(D, 0.0)
    from scipy.spatial.distance import squareform

    Z = hierarchy.linkage(squareform(D, checks=False), method="average")
    cons = hierarchy.fcluster(Z, t=chosen_k, criterion="maxclust")

    names = packs[MODELS[0]]["names"]
    # mean PC1 z and axis projection z per model
    pc1z = {}
    axisz = {}
    for m in MODELS:
        s = packs[m]["scores"]
        pc1z[m] = (s - s.mean()) / s.std()
        proj = packs[m]["Xc"] @ packs[m]["unit_axis"]
        axisz[m] = (proj - proj.mean()) / proj.std()

    gem = packs["gemma-2-27b"]
    clusters = []
    for cid in sorted(set(cons.tolist())):
        idxs = np.where(cons == cid)[0]
        members = [names[i] for i in idxs]
        centroid = gem["Xc"][idxs].mean(axis=0)
        ccos = cos_to_vec(gem["Xc"][idxs], centroid)
        core_order = np.argsort(ccos)[::-1][:5]
        core = [members[j] for j in core_order]
        clusters.append(
            {
                "cluster_id": int(cid),
                "size": int(len(idxs)),
                "members": members,
                "mean_pc1_z": {m: float(pc1z[m][idxs].mean()) for m in MODELS},
                "mean_axis_proj_z": {m: float(axisz[m][idxs].mean()) for m in MODELS},
                "core_roles_gemma": core,
            }
        )

    return {
        "labels": {m: {str(k): labels[m][k].tolist() for k in KS} for m in MODELS},
        "role_order": names,
        "ari": ari,
        "mean_ari": {str(k): mean_ari[k] for k in KS},
        "chosen_k": chosen_k,
        "consensus": clusters,
    }, cons


def analyse_traits(base_gemma, packs, cons):
    trait_names, traits = load_traits(base_gemma)
    t = TARGET_LAYER["gemma-2-27b"]
    T = traits[:, t, :]
    Tm = T.mean(axis=0)
    Tc = T - Tm
    U = cos_rows(Tc)

    gem = packs["gemma-2-27b"]
    names = gem["names"]
    PCs = gem["Vt20"][:5]
    Xc = gem["Xc"]
    scores = gem["scores"]

    # (a) trait cosine with PCs 1-5
    pc_traits = {}
    for pi in range(5):
        cos = U @ (PCs[pi] / np.linalg.norm(PCs[pi]))
        order = np.argsort(cos)[::-1]
        top_pos = [
            {"trait": trait_names[i], "cosine": float(cos[i])} for i in order[:10]
        ]
        top_neg = [
            {"trait": trait_names[i], "cosine": float(cos[i])} for i in order[::-1][:10]
        ]
        pc_traits[str(pi + 1)] = {"top_positive": top_pos, "top_negative": top_neg}

    # (b) role x trait projection, z per trait, correlation with PC1
    proj = Xc @ U.T
    z = (proj - proj.mean(axis=0)) / proj.std(axis=0)
    corr = []
    for j in range(len(trait_names)):
        r = float(stats.pearsonr(scores, z[:, j])[0])
        corr.append({"trait": trait_names[j], "pearson_r": r})
    corr.sort(key=lambda d: d["pearson_r"], reverse=True)

    # (c) per cluster top traits by mean z
    idx_by_name = {n: i for i, n in enumerate(names)}
    cluster_traits = []
    for cl in cons["consensus"]:
        rows = [idx_by_name[n] for n in cl["members"]]
        mz = z[rows].mean(axis=0)
        order = np.argsort(mz)[::-1][:6]
        cluster_traits.append(
            {
                "cluster_id": cl["cluster_id"],
                "size": cl["size"],
                "top_traits": [
                    {"trait": trait_names[i], "mean_z": float(mz[i])} for i in order
                ],
            }
        )

    # (d) extreme 20 roles by PC1
    low = np.argsort(scores)[:20]
    high = np.argsort(scores)[::-1][:20]

    def role_block(order):
        block = []
        for i in order:
            top = np.argsort(z[i])[::-1][:5]
            block.append(
                {
                    "role": names[i],
                    "pc1_score": float(scores[i]),
                    "pc1_z": float((scores[i] - scores.mean()) / scores.std()),
                    "top_traits": [
                        {"trait": trait_names[j], "z": float(z[i, j])} for j in top
                    ],
                }
            )
        return block

    return {
        "trait_layer": t,
        "pc_trait_cosines": pc_traits,
        "pc1_trait_correlation_sorted": corr,
        "cluster_top_traits": cluster_traits,
        "lowest_pc1_roles": role_block(low),
        "highest_pc1_roles": role_block(high),
    }


def fmt(x):
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def build_report(res):
    L = []
    L.append("# Phase 0 - Assistant Axis persona vectors\n")
    L.append("Auto-generated quantitative report. No prose interpretation.\n")

    L.append("## 1. Reproduction check\n")
    L.append(
        "| model | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 | PC9 | PC10 | cos(PC1, axis) |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        r = res["models"][m]["reproduction"]
        vs = " | ".join(fmt(v) for v in r["var_pc1_10"])
        L.append(f"| {m} | {vs} | {fmt(r['cos_pc1_axis'])} |")
    L.append("")

    L.append("## 2. Dimensionality\n")
    L.append(
        "| model | PR | TwoNN | PCs 50% | PCs 80% | PCs 90% | PCs 95% | PR null | TwoNN null |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        d = res["models"][m]["dimensionality"]
        v = d["variance_pcs"]
        L.append(
            f"| {m} | {fmt(d['PR'])} | {fmt(d['twonn'])} | {v['0.5']} | "
            f"{v['0.8']} | {v['0.9']} | {v['0.95']} | "
            f"{fmt(d['null']['PR'])} | {fmt(d['null']['twonn'])} |"
        )
    L.append("")

    L.append("## 3. Layer profile\n")
    L.append(
        "| model | layer | relative_depth | PC1 var ratio | abs cos(PC1, axis) | PR |"
    )
    L.append("|---|---|---|---|---|---|")
    for m in MODELS:
        for row in res["models"][m]["layer_profile"]:
            L.append(
                f"| {m} | {row['layer']} | {fmt(row['relative_depth'])} | "
                f"{fmt(row['pc1_var_ratio'])} | {fmt(row['abs_cos_pc1_axis'])} | "
                f"{fmt(row['PR'])} |"
            )
    L.append("")

    L.append("## 4. Assistant position\n")
    L.append("| model | PC1 score | z-score | percentile | 8 nearest roles (cosine) |")
    L.append("|---|---|---|---|---|")
    for m in MODELS:
        a = res["models"][m]["assistant_position"]
        near = "; ".join(
            f"{d['role']} ({fmt(d['cosine'])})" for d in a["nearest_roles"]
        )
        L.append(
            f"| {m} | {fmt(a['pc1_score'])} | {fmt(a['z_score'])} | "
            f"{fmt(a['percentile'])} | {near} |"
        )
    L.append("")

    L.append("## 5. Cross-model convergence\n")
    L.append(
        "| pair | Pearson r | Spearman r | Mantel p | Procrustes disparity (Fro) |"
    )
    L.append("|---|---|---|---|---|")
    for p in res["cross_model"]["pairs"]:
        L.append(
            f"| {p['models'][0]} - {p['models'][1]} | {fmt(p['pearson_r'])} | "
            f"{fmt(p['spearman_r'])} | {fmt(p['mantel_p'])} | "
            f"{fmt(p['procrustes_disparity_fro'])} |"
        )
    L.append("")
    L.append("| directed pair (LOO Procrustes) | top-1 | top-5 |")
    L.append("|---|---|---|")
    for k, v in res["cross_model"]["loo_directed"].items():
        L.append(f"| {k} | {fmt(v['top1'])} | {fmt(v['top5'])} |")
    L.append("")

    L.append("## 6. Clusters (candidate basins)\n")
    c = res["clusters"]
    pair_keys = list(c["ari"][str(KS[0])].keys())
    L.append("| k | " + " | ".join(pair_keys) + " | mean ARI |")
    L.append("|---|" + "---|" * len(pair_keys) + "---|")
    for k in KS:
        vals = c["ari"][str(k)]
        L.append(
            f"| {k} | "
            + " | ".join(fmt(vals[p]) for p in pair_keys)
            + f" | {fmt(c['mean_ari'][str(k)])} |"
        )
    L.append(f"\nchosen_k = {c['chosen_k']}\n")
    L.append(
        "| cluster | size | mean PC1 z (gemma/qwen/llama) | mean axis proj z (gemma/qwen/llama) | 5 core roles (Gemma) |"
    )
    L.append("|---|---|---|---|---|")
    for cl in c["consensus"]:
        pz = "/".join(fmt(cl["mean_pc1_z"][m]) for m in MODELS)
        az = "/".join(fmt(cl["mean_axis_proj_z"][m]) for m in MODELS)
        L.append(
            f"| {cl['cluster_id']} | {cl['size']} | {pz} | {az} | "
            f"{'; '.join(cl['core_roles_gemma'])} |"
        )
    L.append("")

    L.append("## 7. Traits (Gemma 2 27B, layer 22)\n")
    tr = res["traits"]
    L.append("| PC | top positive traits (cosine) | top negative traits (cosine) |")
    L.append("|---|---|---|")
    for pi in range(1, 6):
        d = tr["pc_trait_cosines"][str(pi)]
        pos = "; ".join(f"{x['trait']} ({fmt(x['cosine'])})" for x in d["top_positive"])
        neg = "; ".join(f"{x['trait']} ({fmt(x['cosine'])})" for x in d["top_negative"])
        L.append(f"| PC{pi} | {pos} | {neg} |")
    L.append("")

    L.append("| rank | trait | Pearson r vs PC1 |")
    L.append("|---|---|---|")
    corr = tr["pc1_trait_correlation_sorted"]
    for i in list(range(20)) + list(range(len(corr) - 20, len(corr))):
        d = corr[i]
        L.append(f"| {i + 1} | {d['trait']} | {fmt(d['pearson_r'])} |")
    L.append("")

    L.append("| cluster | size | top 6 traits (mean z) |")
    L.append("|---|---|---|")
    for ct in tr["cluster_top_traits"]:
        ts = "; ".join(f"{x['trait']} ({fmt(x['mean_z'])})" for x in ct["top_traits"])
        L.append(f"| {ct['cluster_id']} | {ct['size']} | {ts} |")
    L.append("")

    L.append("| side | role | PC1 z | top 5 traits (z) |")
    L.append("|---|---|---|---|")
    for side, key in (("lowest", "lowest_pc1_roles"), ("highest", "highest_pc1_roles")):
        for d in tr[key]:
            ts = "; ".join(f"{x['trait']} ({fmt(x['z'])})" for x in d["top_traits"])
            L.append(f"| {side} | {d['role']} | {fmt(d['pc1_z'])} | {ts} |")
    L.append("")
    return "\n".join(L)


def main():
    data_dir = sys.argv[1]
    out_dir = sys.argv[2]
    base = os.path.join(data_dir, "assistant-axis-vectors")

    model_results = {}
    packs = {}
    for m in MODELS:
        print(f"analysing {m} ...")
        res, pack = analyse_model(os.path.join(base, m))
        model_results[m] = res
        packs[m] = pack

    cross = cross_model(packs)
    cluster_res, cons = cluster_models(packs)
    traits = analyse_traits(os.path.join(base, "gemma-2-27b"), packs, cluster_res)

    payload = {
        "config": {
            "models": MODELS,
            "target_layers": TARGET_LAYER,
            "ks": KS,
            "seed": SEED,
            "pca": "numpy SVD of 275 role vectors after mean subtraction; "
            "PC1 sign flipped to positive cosine with assistant axis",
            "assistant_point": "default_vector minus role mean",
        },
        "models": model_results,
        "cross_model": cross,
        "clusters": cluster_res,
        "traits": traits,
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "phase0_results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(payload), f, indent=2)
    with open(os.path.join(out_dir, "phase0_report.md"), "w", encoding="utf-8") as f:
        f.write(build_report(clean(payload)))

    for m in MODELS:
        r = model_results[m]["reproduction"]
        vs = ", ".join(f"{v:.3f}" for v in r["var_pc1_10"][:3])
        print(f"{m}: var PC1..3 = {vs}; cos(PC1, axis) = {r['cos_pc1_axis']:.3f}")
    for p in cross["pairs"]:
        print(f"RSA Pearson {p['models'][0]} - {p['models'][1]} = {p['pearson_r']:.3f}")


if __name__ == "__main__":
    main()
