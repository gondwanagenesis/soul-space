"""S1 measurement validity: reliability, identification, variance shares, baselines.

python s1_analysis.py [run]          (default run q35-9b-abl__s1; reads analysis/<run>/vectors/, writes s1_results.json here)

Readouts are the per-request vectors saved by atlas_modal.extract (random projection to 1024 dims, seed 1234) at the
(readout, layer) pairs in plans.S1_RESP_SEL, plus a bag-of-words baseline from the reply texts.

Definitions
  group          (pid, cond); one point per persona and prompt condition
  halves         question-index parity (half a = even); each half mean uses n replies drawn without replacement
  reliability    per persona: Pearson r between its centred half-a and half-b means (centred by the mean over personas
                 of each half), Spearman-Brown corrected, r_sb = 2r / (1 + r); "n" is replies per half, so the
                 corrected value is the reliability of a 2n-reply mean
  identification top-1 nearest neighbour (cosine of centred means) of each half-a mean among all half-b means, both
                 directions averaged; chance = 1 / number of groups
  cross-condition the same, with half a from one prompt condition and half b from another (all replies)
  variance       per (persona, condition, wording) cell means; persona share = between-persona variance, wording share
                 = variance of cells around their persona mean; both corrected for sampling noise with split halves
"""
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RUN = sys.argv[1] if len(sys.argv) > 1 else "q35-9b-abl__s1"
BASE = os.path.join(ROOT, "analysis", RUN, "vectors")
RNG = np.random.default_rng(0)
NS = [1, 2, 5, 10, 20, 40, 60, 120, 240]
REPS = 20
PRIMARY = {"role": "bespoke", "pan": "namedesc", "fic": "namedesc", "people": "namedesc", "ph": "cat", "occ": "cat",
           "trait": "cat"}


def kind_of(pid):
    return pid.split(":")[0] if ":" in pid else pid


def load():
    keys, vecs, sel = [], [], None
    for f in sorted(glob.glob(os.path.join(BASE, "vectors", "s*_resp.npz"))):
        z = np.load(f)
        keys += list(z["keys"])
        vecs.append(z["vecs"].astype(np.float32))
        sel = list(z["sel"])
    vecs = np.concatenate(vecs)
    scores = {}
    for f in glob.glob(os.path.join(BASE, "scores", "*.json")):
        scores.update(json.load(open(f)))
    texts = {}
    for f in glob.glob(os.path.join(BASE, "responses", "*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("kind", "x") == "x":
                texts[r["key"]] = r["text"]
    meta = []
    for k in keys:
        pid, cond, w, qid, s = k.split("|")
        meta.append(dict(key=k, pid=pid, cond=cond, w=int(w), qid=int(qid), kind=kind_of(pid)))
    qids = sorted({m["qid"] for m in meta})
    qpos = {q: i for i, q in enumerate(qids)}
    for m in meta:
        m["half"] = "a" if qpos[m["qid"]] % 2 == 0 else "b"
        sc = scores.get(m["key"])
        m["score"] = sc
        m["s3"] = m["pid"] == "default" or sc == 3
    return keys, vecs, sel, meta, texts


def bow_matrix(keys, texts):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    docs = [texts.get(k, "") for k in keys]
    X = CountVectorizer(max_features=5000, lowercase=True, token_pattern=r"(?u)\b[a-zA-Z']+\b").fit_transform(docs)
    return normalize(X.astype(np.float32), norm="l2", axis=1).tocsr()


def rowmean(X, idx):
    if hasattr(X, "tocsr"):
        return np.asarray(X[idx].mean(0)).ravel()
    return X[idx].mean(0)


def center(M):
    return M - M.mean(0, keepdims=True)


def corr_rows(A, B):
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1) + 1e-30)


def ident(A, B):
    """Top-1 identification of rows of A among rows of B (cosine of centred means), both directions."""
    A, B = center(A), center(B)
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    S = An @ Bn.T
    n = len(S)
    return 0.5 * ((S.argmax(1) == np.arange(n)).mean() + (S.argmax(0) == np.arange(n)).mean())


def pc_reliability(A, B, k=8):
    """Per-PC split-half reliability across groups (Spearman-Brown), PCs fitted on all half means."""
    X = np.concatenate([center(A), center(B)])
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    out = []
    for j in range(min(k, len(Vt))):
        a, b = center(A) @ Vt[j], center(B) @ Vt[j]
        r = np.corrcoef(a, b)[0, 1]
        out.append(float(2 * r / (1 + r)) if r > -1 else float("nan"))
    return out


def groups_for(meta, mask, by):
    g = collections.defaultdict(lambda: {"a": [], "b": []})
    for i, m in enumerate(meta):
        if mask[i]:
            g[by(m)][m["half"]].append(i)
    return {k: v for k, v in g.items() if v["a"] and v["b"]}


def rel_curve(X, groups, ns=NS, reps=REPS):
    names = sorted(groups)
    out = []
    for n in ns:
        rs, ids = [], []
        for _ in range(reps):
            A = np.stack([rowmean(X, RNG.choice(groups[g]["a"], min(n, len(groups[g]["a"])), replace=False)) for g in names])
            B = np.stack([rowmean(X, RNG.choice(groups[g]["b"], min(n, len(groups[g]["b"])), replace=False)) for g in names])
            r = corr_rows(center(A), center(B))
            rs.append(2 * r / (1 + r))
            ids.append(ident(A, B))
        rs = np.array(rs)  # reps x groups
        per_group = rs.mean(0)
        out.append(dict(n=n, sb_median=float(np.median(per_group)), sb_p10=float(np.percentile(per_group, 10)),
                        frac_ge_08=float((per_group >= 0.8).mean()), ident=float(np.mean(ids)),
                        worst=[(names[i], round(float(per_group[i]), 3)) for i in np.argsort(per_group)[:3]]))
    return out


def full_means(X, groups):
    names = sorted(groups)
    A = np.stack([rowmean(X, groups[g]["a"]) for g in names])
    B = np.stack([rowmean(X, groups[g]["b"]) for g in names])
    return names, A, B


def cross_condition(X, meta, mask, kinds, c1, c2):
    """Identify personas across prompt conditions: all replies under c1 vs all replies under c2."""
    by = collections.defaultdict(list)
    for i, m in enumerate(meta):
        if mask[i] and m["kind"] in kinds and m["cond"] in (c1, c2):
            by[(m["pid"], m["cond"])].append(i)
    pids = sorted({p for (p, c) in by if (p, c1) in by and (p, c2) in by})
    if len(pids) < 3:
        return None
    A = np.stack([rowmean(X, by[(p, c1)]) for p in pids])
    B = np.stack([rowmean(X, by[(p, c2)]) for p in pids])
    r = corr_rows(center(A), center(B))
    return dict(n_personas=len(pids), ident=float(ident(A, B)), chance=1 / len(pids), r_median=float(np.median(r)))


def variance_shares(X, meta, mask, kinds):
    """Persona vs prompt-wording (condition x wording) variance, noise-corrected, trace over dimensions."""
    cells = collections.defaultdict(lambda: {"a": [], "b": []})
    for i, m in enumerate(meta):
        if mask[i] and m["kind"] in kinds:
            cells[(m["pid"], m["cond"], m["w"])][m["half"]].append(i)
    cells = {k: v for k, v in cells.items() if v["a"] and v["b"]}
    keys = sorted(cells)
    M = np.stack([rowmean(X, cells[k]["a"] + cells[k]["b"]) for k in keys])
    Ha = np.stack([rowmean(X, cells[k]["a"]) for k in keys])
    Hb = np.stack([rowmean(X, cells[k]["b"]) for k in keys])
    noise_cell = float(((Ha - Hb) ** 2).sum(1).mean() / 4)  # E||cell mean noise||^2 (two halves of equal size)
    pids = sorted({k[0] for k in keys})
    pidx = {p: [i for i, k in enumerate(keys) if k[0] == p] for p in pids}
    P = np.stack([M[pidx[p]].mean(0) for p in pids])
    grand = P.mean(0)
    n_cells = np.array([len(pidx[p]) for p in pids])
    v_between = float(((P - grand) ** 2).sum(1).mean()) - noise_cell * float(np.mean(1 / n_cells))
    within = np.concatenate([((M[pidx[p]] - P[i]) ** 2).sum(1) for i, p in enumerate(pids)])
    v_within = float(within.mean()) - noise_cell * float(np.mean(1 - 1 / n_cells))
    return dict(n_personas=len(pids), n_cells=len(keys), persona=v_between, wording=v_within, noise_cell=noise_cell,
                wording_over_persona=v_within / v_between if v_between > 0 else float("inf"),
                persona_share=v_between / (v_between + v_within) if (v_between + v_within) > 0 else float("nan"))


def load_group_arrays():
    """All-layer group means and full-width target-layer halves from vectors/s*.npz, merged over shards."""
    out = {}
    for f in sorted(glob.glob(os.path.join(BASE, "vectors", "s*.npz"))):
        if f.endswith("_resp.npz"):
            continue
        z = np.load(f)
        for k in z.files:
            if k.endswith(("_names", "_n")) or k == "target_layer":
                continue
            for n, v in zip(z[k + "_names"], z[k]):
                out.setdefault(k, {})[str(n)] = v.astype(np.float32)
    return out


def layer_profile(groups, var):
    """Cross-condition identification at every layer, from all-layer group means (all replies)."""
    d = groups.get(var)
    if not d:
        return None
    L = next(iter(d.values())).shape[0]
    res = {}
    for c1, c2, kinds in (("name", "desc", ("pan", "fic", "people")), ("namedesc", "desc", ("pan", "fic", "people")),
                          ("name", "namedesc", ("pan", "fic", "people")), ("bespoke", "uniform", ("role",))):
        pids = sorted({g.split("|")[0] for g in d if kind_of(g.split("|")[0]) in kinds})
        pids = [p for p in pids if f"{p}|{c1}" in d and f"{p}|{c2}" in d]
        if len(pids) < 3:
            continue
        res[f"{c1}~{c2}"] = [round(float(ident(np.stack([d[f"{p}|{c1}"][l] for p in pids]),
                                              np.stack([d[f"{p}|{c2}"][l] for p in pids]))), 3) for l in range(L)]
    # all personas, primary condition, vs default distance per layer is not needed; separability across personas:
    return res


def exact_halves(groups, var):
    """Per-persona split-half reliability with all replies, full width at the target layer (primary condition)."""
    d = groups.get("half_" + var)
    if not d:
        return None
    names = sorted(g for g in d if g.split("|")[1] == PRIMARY.get(kind_of(g.split("|")[0]), "default"))
    A = np.stack([d[g][0] for g in names])
    B = np.stack([d[g][1] for g in names])
    r = corr_rows(center(A), center(B))
    sb = 2 * r / (1 + r)
    return dict(n_groups=len(names), sb_median=float(np.median(sb)), sb_min=float(sb.min()),
                frac_ge_08=float((sb >= 0.8).mean()), ident=float(ident(A, B)))


def main():
    keys, vecs, sel, meta, texts = load()
    print(f"{len(keys)} requests, readouts {sel}, vecs {vecs.shape}")
    X_bow = bow_matrix(keys, texts)
    readouts = {s: vecs[:, k, :] for k, s in enumerate(sel)}
    readouts["bow"] = X_bow
    has_reply = np.array([k in texts for k in keys])
    finite = {s: np.isfinite(v).all(1) if not hasattr(v, "tocsr") else has_reply for s, v in readouts.items()}
    s3 = np.array([m["s3"] for m in meta])
    prim = np.array([m["cond"] == PRIMARY.get(m["kind"], "default") for m in meta])
    res = dict(run=RUN, n=len(keys), sel=sel, ns=NS)
    res["judge"] = dict(n_scored=int(sum(m["score"] is not None for m in meta)),
                        score_hist=collections.Counter(str(m["score"]) for m in meta if m["pid"] != "default"),
                        s3_rate_by_cond={c: float(np.mean([m["s3"] for m in meta if m["cond"] == c and m["pid"] != "default"]))
                                         for c in sorted({m["cond"] for m in meta}) if c != "default"})
    for name, X in readouts.items():
        base_mask = finite[name] & prim
        r = {}
        g_all = groups_for(meta, base_mask, lambda m: m["pid"])
        r["primary_all"] = rel_curve(X, g_all)
        if name.split("@")[0] in ("reply", "first32") or name == "bow":
            g_s3 = groups_for(meta, base_mask & s3, lambda m: m["pid"])
            r["primary_s3"] = rel_curve(X, g_s3, ns=[n for n in NS if n <= 120])
        names, A, B = full_means(X, g_all)
        r["pc_reliability_full"] = pc_reliability(A, B)
        cc = {}
        for c1, c2 in (("name", "desc"), ("name", "namedesc"), ("namedesc", "desc")):
            cc[f"{c1}~{c2}"] = cross_condition(X, meta, finite[name], ("pan", "fic", "people"), c1, c2)
            for k in ("pan", "fic", "people"):
                cc[f"{c1}~{c2}:{k}"] = cross_condition(X, meta, finite[name], (k,), c1, c2)
        cc["bespoke~uniform"] = cross_condition(X, meta, finite[name], ("role",), "bespoke", "uniform")
        r["cross_condition"] = cc
        r["variance_named"] = variance_shares(X, meta, finite[name], ("pan", "fic", "people"))
        r["variance_roles"] = variance_shares(X, meta, finite[name], ("role",))
        r["variance_all"] = variance_shares(X, meta, finite[name], ("role", "pan", "fic", "people", "ph", "occ", "trait"))
        for cond in ("name", "desc"):
            g = groups_for(meta, finite[name] & np.array([m["cond"] == cond for m in meta]), lambda m: m["pid"])
            r[f"named_{cond}"] = rel_curve(X, g, ns=[5, 20, 60, 120])
        res[name] = r
        p = {x["n"]: x for x in r["primary_all"]}
        print(f"\n== {name}: SB median n=5 {p[5]['sb_median']:.3f}, n=20 {p[20]['sb_median']:.3f}, n=120 {p[120]['sb_median']:.3f}; "
              f"ident n=1 {p[1]['ident']:.2f} n=5 {p[5]['ident']:.2f}; frac>=0.8 at 20 {p[20]['frac_ge_08']:.2f}")
        print("   cross:", {k: (round(v["ident"], 2) if v else None) for k, v in cc.items() if ":" not in k})
        print("   variance named:", {k: round(v, 3) for k, v in r["variance_named"].items() if isinstance(v, float)})
    groups = load_group_arrays()
    res["layer_profile"] = {v: layer_profile(groups, v) for v in ("reply", "reply_s3", "first32", "last", "probe")}
    res["exact_halves_target"] = {v: exact_halves(groups, v) for v in ("reply", "reply_s3", "first32", "last", "probe")}
    for v, x in res["exact_halves_target"].items():
        print("exact halves", v, x)
    for v, x in res["layer_profile"].items():
        if x:
            print("layer profile", v, {k: (max(vals), int(np.argmax(vals))) for k, vals in x.items()})
    json.dump(res, open(os.path.join(HERE, "s1_results.json"), "w"), indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print("\nwrote", os.path.join(HERE, "s1_results.json"))


if __name__ == "__main__":
    main()
