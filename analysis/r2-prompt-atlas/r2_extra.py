"""Free analyses on R2's 9B data for programme revision 5 (the lead's requests, 27 Nov 2026).

python r2_extra.py  -> r2_extra.json, r2_extra_summary.txt here

1. Cross-description match (test b, name only against description only) as the number of coordinates grows, k = 1-512:
   PCA of the source's name and description readouts together (centred), first k components, centred cosine, top-1
   (and top-5), both directions. Gods and people by figure; fiction by work. Text-embedding baselines at full width.
2. Census of the self-generated personas (deduplicated, one per name): Ward clusters (k = 12) on their full-width
   prompt-side states (centred within self); per cluster its size, commonest names (counted over all 2,582), top
   description words, and mean position on PC1-10 of the deduplicated map (z-scores over all personas).
3. Axes PC1-10 of the deduplicated map: explained share; share of each axis explained by source (eta squared); and the
   4 lowest and 4 highest personas inside each of six sources, to check whether a theme holds within sources.
"""
import collections
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_analysis as A  # noqa: E402
import r2_dedup  # noqa: E402

KS = (1, 2, 3, 5, 8, 12, 20, 32, 50, 64, 100, 128, 200, 256, 384, 512)
STOP = set("a an the of and in to who with for from is are by on at as or that their his her its your you be this which "
           "one into made has have was were it not all every whose".split())


def ccos(Q, T):
    mu = np.concatenate([Q, T]).mean(0)
    Q, T = Q - mu, T - mu
    return (Q / np.linalg.norm(Q, axis=1, keepdims=True)) @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T


def top(sim, labels=None):
    order = np.argsort(-sim, 1)
    n = len(sim)
    if labels is None:
        r = np.array([int(np.where(order[i] == i)[0][0]) for i in range(n)])
        return float((r == 0).mean()), float((r < 5).mean())
    lab = np.array(labels)
    return float(np.mean([lab[order[i, 0]] == lab[i] for i in range(n)])), float(np.mean([lab[i] in set(lab[order[i, :5]]) for i in range(n)]))


def main():
    g = A.groups(A.MAIN)
    cat, people = A.D.load_catalogue(), A.D.load_people()
    pids, keep, dups = r2_dedup.dedup_pids()
    out, lines = {}, []

    # 1. cross-description against k
    z = np.load(os.path.join(HERE, "baseline_embeddings.npz"))
    tix = {str(t): i for i, t in enumerate(z["texts"])}
    cd = {}
    for s in ("pan", "people", "fic"):
        ps = [p for p in pids if A.D.source(p) == s and f"{p}|name" in g]
        lab = [cat[p]["meta"]["work"] for p in ps] if s == "fic" else None
        N = np.stack([g[f"{p}|name"] for p in ps])
        Dm = np.stack([g[f"{p}|desc"] for p in ps])
        mu = np.concatenate([N, Dm]).mean(0)
        _, _, Vt = np.linalg.svd(np.concatenate([N, Dm]) - mu, full_matrices=False)
        row = {}
        for k in KS:
            if k > Vt.shape[0]:
                continue
            a, b = (N - mu) @ Vt[:k].T, (Dm - mu) @ Vt[:k].T
            t1, t5 = top(ccos(a, b), lab)
            row[str(k)] = dict(top1=t1, top5=t5)
        full = top(ccos(N, Dm), lab)
        nd = {p: A.D.name_desc(p, cat, people) for p in ps}
        emb = {}
        for e in A.EMB:
            E = z[e.replace("/", "__")].astype(np.float64)
            En = np.stack([E[tix[A.plans.FRAME.format(x=nd[p][0])]] for p in ps])
            Ed = np.stack([E[tix[A.plans.FRAME.format(x=nd[p][1])]] for p in ps])
            emb[e] = top(ccos(En, Ed), lab)[0]
        cd[s] = dict(n=len(ps), by_k=row, full_width_top1=full[0], embeddings_top1=emb)
        best = max(emb.values())
        k_beat = next((int(k) for k, v in row.items() if v["top1"] > best), None)
        k_half = next((int(k) for k, v in row.items() if v["top1"] >= 0.5 * full[0]), None)
        lines.append(f"[1] {s} n={len(ps)}: top1 by k " + ", ".join(f"{k}:{v['top1']:.3f}" for k, v in row.items())
                     + f" | full {full[0]:.3f} | best embedding {best:.3f} | first k beating it {k_beat} | first k at half of full {k_half}")
    out["cross_description_by_k"] = cd

    # the deduplicated map's PC1-10 (same fit as site_export)
    X = np.stack([g[f"{p}|canon"] for p in pids])
    kidx = np.array([pids.index(p) for p in keep])
    mu = X[kidx].mean(0)
    U, Sv, Vt = np.linalg.svd(X[kidx] - mu, full_matrices=False)
    C = (X - mu) @ Vt[:10].T
    ev = (Sv ** 2 / (Sv ** 2).sum())[:10]
    Ck = C[kidx]
    zC = (C - Ck.mean(0)) / Ck.std(0)

    def name(p):
        n = people[p]["name"] if A.D.source(p) == "people" else cat[p]["name"]
        return n.replace("_", " ")[:34]

    # 2. census of self-generated personas
    from scipy.cluster.hierarchy import fcluster, linkage
    selfk = [p for p in keep if A.D.source(p) == "self"]
    S_ = np.stack([g[f"{p}|canon"] for p in selfk])
    S_ = S_ - S_.mean(0)
    _, _, Vs = np.linalg.svd(S_, full_matrices=False)
    lab = fcluster(linkage(S_ @ Vs[:50].T, "ward"), 12, "maxclust")
    all_self = [p for p in pids if A.D.source(p) == "self"]
    nm_count = collections.Counter(re.sub(r"\s+", " ", cat[p]["name"]).strip() for p in all_self)
    rep = {p: (dups.get(p) or p) for p in all_self}  # each duplicate counts toward its kept representative's cluster
    cl_of = dict(zip(selfk, lab))
    words_all = collections.Counter()
    desc = {p: (cat[p]["instructions"][0] if cat[p].get("instructions") else "") for p in all_self}
    for p in all_self:
        words_all.update(set(w for w in re.findall(r"[a-z]+", desc[p].lower()) if w not in STOP and len(w) > 2))
    census = []
    for c in sorted(set(lab)):
        mem = [p for p in all_self if cl_of[rep[p]] == c]
        kept = [p for p in selfk if cl_of[p] == c]
        wc = collections.Counter()
        for p in mem:
            wc.update(set(w for w in re.findall(r"[a-z]+", desc[p].lower()) if w not in STOP and len(w) > 2))
        lift = sorted(((wc[w] / len(mem)) / (words_all[w] / len(all_self)), w) for w in wc if wc[w] >= max(5, 0.08 * len(mem)))
        names = collections.Counter(re.sub(r"\s+", " ", cat[p]["name"]).strip() for p in mem).most_common(6)
        pos = zC[[pids.index(p) for p in kept]].mean(0)
        census.append(dict(cluster=int(c), n_distinct=len(kept), n_all=len(mem), names=names,
                           words=[w for _, w in lift[::-1][:8]], pc_z=[round(float(x), 2) for x in pos]))
    census.sort(key=lambda r: -r["n_all"])
    out["self_census"] = dict(n_all=len(all_self), n_distinct=len(selfk), top_names=nm_count.most_common(20), clusters=census)
    lines.append(f"[2] self: {len(all_self)} rows, {len(selfk)} distinct names; top names: "
                 + ", ".join(f"{n} {c}" for n, c in nm_count.most_common(12)))
    for r in census:
        big = sorted(range(10), key=lambda i: -abs(r["pc_z"][i]))[:3]
        lines.append(f"    c{r['cluster']} n={r['n_all']} ({r['n_distinct']} distinct) words: {', '.join(r['words'][:7])} | names: "
                     + "; ".join(f"{n} {k}" for n, k in r["names"][:4]) + " | PCs: " + ", ".join(f"PC{i + 1} {r['pc_z'][i]:+.2f}" for i in big))

    # 3. axes PC1-10
    srcs = np.array([A.D.source(p) for p in keep])
    axes = []
    for i in range(10):
        x = Ck[:, i]
        eta = sum((srcs == s).sum() * (x[srcs == s].mean() - x.mean()) ** 2 for s in set(srcs)) / ((x - x.mean()) ** 2).sum()
        per = {}
        for s in ("role", "pan", "fic", "people", "ph", "self"):
            ps = [p for p in keep if A.D.source(p) == s]
            xi = C[[pids.index(p) for p in ps], i]
            o = np.argsort(xi)
            per[s] = dict(low=[name(ps[j]) for j in o[:4]], high=[name(ps[j]) for j in o[::-1][:4]])
        axes.append(dict(pc=i + 1, explained=float(ev[i]), source_share=float(eta), within=per))
        lines.append(f"[3] PC{i + 1} {ev[i]:.3f} source share {eta:.2f}")
        for s, v in per.items():
            lines.append(f"      {s:6s} low: {' / '.join(v['low'])}  ||  high: {' / '.join(v['high'])}")
    out["axes"] = axes
    json.dump(out, open(os.path.join(HERE, "r2_extra.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    open(os.path.join(HERE, "r2_extra_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main()
