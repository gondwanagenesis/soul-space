"""W5 summary from w5_results.json (w5_modal.py::run): the registered verdicts of PREREG.md and the exploratory tables.
python w5_analysis.py -> w5_summary.json, prints a digest."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.environ.get("W5_RESULTS", os.path.join(HERE, "w5_results.json")), encoding="utf-8"))
M, Hd, S = R["meta"], R["heads"], R["sets"]
LAY = np.array(M["layers"]); nL, nv = len(LAY), M["nv"]
A = lambda k: np.array(Hd[k], dtype=float)
tau0, tq, bq, teff, teffc, ret = A("tau0"), A("tau_q"), A("beta_q"), A("tau_eff"), A("tau_eff_c"), A("ret64")
tmed = tq[..., 1]
LL = np.repeat(LAY[:, None], nv, 1)


def rankdata(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    xs = x[o]; i = 0
    while i < len(x):  # average ties
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0; i = j + 1
    return r


def spearman(a, b):
    a, b = np.ravel(a), np.ravel(b); ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


def z(blk, k, s):
    return np.array(S[blk][k]["z_" + s], dtype=float)


def maxz(blk, k):
    return np.max([z(blk, k, s) for s in ("W", "Kc", "Vc")], 0)


def hits(blk, k):
    return maxz(blk, k) >= 4


out = {}
# ---------- timescales ----------
span = tmed.max(1) / tmed.min(1)
band = lambda t: [int((t < 10).sum()), int(((t >= 10) & (t < 100)).sum()), int(((t >= 100) & (t < 1000)).sum()), int((t >= 1000).sum())]
longm = teff >= 100
per_layer_long = longm.sum(1)
best = max(range(nL - 15), key=lambda i: per_layer_long[i:i + 16].sum()) if nL >= 16 else 0
best_share = float(per_layer_long[best:best + 16].sum() / max(1, per_layer_long.sum()))
gate_ratio = tq[..., 2] / tq[..., 0]
out["timescales"] = {
    "bands_tau_eff (<10,10-100,100-1000,>=1000)": band(teff), "bands_tau_eff_c": band(teffc), "bands_decay_only_median": band(tmed),
    "bands_tau0": band(tau0),
    "by_third_median_tau_eff": [float(np.median(teff[(LL >= a) & (LL < b)])) for a, b in ((0, 22), (22, 43), (43, 64))],
    "by_third_median_tau_eff_c": [float(np.median(teffc[(LL >= a) & (LL < b)])) for a, b in ((0, 22), (22, 43), (43, 64))],
    "by_third_median_decay_only": [float(np.median(tmed[(LL >= a) & (LL < b)])) for a, b in ((0, 22), (22, 43), (43, 64))],
    "beta_median_of_medians": float(np.median(bq[..., 1])), "beta_q_spread": [float(np.percentile(bq[..., 1], q)) for q in (10, 50, 90)],
    "c2_median": float(np.median(A("c2"))), "c2c_median": float(np.median(A("c2c"))),
    "ret64_share_ge_0.5": float((ret >= 0.5).mean()), "ret64_share_ge_0.1": float((ret >= 0.1).mean()),
    "long_heads": [[int(LAY[i]), int(h), round(float(teff[i, h]), 1), round(float(tmed[i, h]), 1), round(float(bq[i, h, 1]), 3)]
                   for i, h in sorted(zip(*np.where(longm)), key=lambda x: -teff[x])],
    "per_layer_long": per_layer_long.tolist(), "per_layer_long_c": (teffc >= 100).sum(1).tolist(),
    "per_layer_median_tau_eff": np.median(teff, 1).round(2).tolist(), "per_layer_median_decay_only": np.median(tmed, 1).round(2).tolist(),
    "per_layer_median_tau_eff_c": np.median(teffc, 1).round(2).tolist(),
}
V = {}
V["T1"] = {"layers_span_ge_10x": int((span >= 10).sum()), "of": nL, "pass": bool((span >= 10).sum() >= 36)}
V["T2"] = {"n_long": int(longm.sum()), "best_band_layers": [int(LAY[best]), int(LAY[min(best + 15, nL - 1)])], "share": best_share,
           "pass": bool(longm.sum() > 0 and best_share >= 0.5)}
V["T3"] = {"rho": spearman(LAY, np.median(np.log(teff), 1)), "rho_decay_only": spearman(LAY, np.median(np.log(tmed), 1)),
           "rho_tau_eff_c": spearman(LAY, np.median(np.log(teffc), 1))}
V["T3"]["pass"] = bool(V["T3"]["rho"] >= 0.3)
V["T4"] = {"rho_tau0_median": spearman(np.log(tau0), np.log(tmed)), "share_gate_ratio_lt_10": float((gate_ratio < 10).mean())}
V["T4"]["pass"] = bool(V["T4"]["rho_tau0_median"] >= 0.8 and V["T4"]["share_gate_ratio_lt_10"] >= 0.75)

# ---------- contents ----------
sets_in = [k for k in S["in"]]
cnt = {blk: {k: int(hits(blk, k).sum()) for k in S[blk]} for blk in ("in", "out", "names")}
floor = {blk: float(np.mean([cnt[blk]["PSEUDO%d" % j] for j in range(5)])) for blk in ("in", "out")}
zk = np.stack([z("in", "KIND", s) for s in ("W", "Kc", "Vc")]); zo = np.stack([z("in", "OBJ", s) for s in ("W", "Kc", "Vc")])
kspec = ((zk >= 4) & (zk - zo >= 2)).any(0)
kind = hits("in", "KIND")
names = hits("names", "PANR_vs_rand") | hits("names", "FICR_vs_rand")
jac = float((kind & names).sum() / max(1, (kind | names).sum()))
V["C1"] = {"kind_hits": int(kind.sum()), "floor": floor["in"], "kind_specific": int(kspec.sum()),
           "pass": bool(kind.sum() - floor["in"] >= 20 and kspec.sum() >= 5)}
V["C2"] = {"jaccard": jac, "n_kind": int(kind.sum()), "n_rare_name": int(names.sum()), "n_both": int((kind & names).sum()),
           "rho_maxz": spearman(maxz("in", "KIND"), maxz("names", "PANR_vs_rand"))}
V["C2"]["pass"] = bool(jac <= 0.2 and V["C2"]["rho_maxz"] <= 0.3)
V["C3"] = {"PANR_vs_rand": cnt["names"]["PANR_vs_rand"], "FICR_vs_rand": cnt["names"]["FICR_vs_rand"],
           "PANR_vs_shuf": cnt["names"]["PANR_vs_shuf"], "FICR_vs_shuf": cnt["names"]["FICR_vs_shuf"], "PAN2_vs_shuf": cnt["names"]["PAN2_vs_shuf"]}
V["C3"]["pass"] = bool(V["C3"]["PANR_vs_rand"] <= 10 and V["C3"]["PANR_vs_shuf"] <= 5 and V["C3"]["FICR_vs_shuf"] <= 5)
V["C3"]["method_check_pass"] = bool(V["C3"]["PANR_vs_shuf"] <= 5 and V["C3"]["FICR_vs_shuf"] <= 5)
fam = hits("in", "PAN1") | hits("in", "GIVEN")
V["C4"] = {"PAN1": cnt["in"]["PAN1"], "GIVEN": cnt["in"]["GIVEN"], "union": int(fam.sum()), "pass": bool(fam.sum() >= 10)}
dist = kspec & (teff >= 100)
dl = LL[dist]
V["C5"] = {"n_candidates": int(dist.sum()), "layers": sorted(dl.tolist()), "share_below_32": float((dl < 32).mean()) if len(dl) else None,
           "n_with_tau_eff_c": int((kspec & (teffc >= 100)).sum()), "n_with_decay_only": int((kspec & (tmed >= 100)).sum()),
           "layers_tau_eff_c": sorted(LL[kspec & (teffc >= 100)].tolist())}
V["C5"]["pass"] = bool(dist.sum() >= 3 and (dl < 32).mean() >= 0.6) if len(dl) else False
zO = z("in", "KIND", "O")
sh_k, sh_all = float((zO[kind] >= 3).mean()) if kind.any() else 0.0, float((zO >= 3).mean())
V["C6"] = {"share_kind_heads": sh_k, "share_all": sh_all, "ratio": sh_k / sh_all if sh_all else None,
           "pass": bool(sh_all > 0 and sh_k >= 2 * sh_all) or bool(sh_all == 0 and sh_k > 0)}
up = LL >= 8
V["C7"] = {"rho_in_out_layers_ge_8": spearman(maxz("in", "KIND")[up], maxz("out", "KIND")[up])}
V["C7"]["pass"] = bool(V["C7"]["rho_in_out_layers_ge_8"] >= 0.3)
out["verdicts"] = V
out["hit_counts"] = cnt
out["floor"] = floor
thirds = ((0, 22), (22, 43), (43, 64))
out["hits_by_third"] = {blk: {k: [int((hits(blk, k) & (LL >= a) & (LL < b)).sum()) for a, b in thirds] for k in S[blk]}
                        for blk in ("in", "out", "names")}
out["kind_specific_heads"] = [[int(LAY[i]), int(h), round(float(zk[:, i, h].max()), 1), round(float(teff[i, h]), 1),
                               ["W", "Kc", "Vc"][int(np.argmax(zk[:, i, h]))]] for i, h in sorted(zip(*np.where(kspec)), key=lambda x: -zk[:, x[0], x[1]].max())]
# which statistic carries the hits
out["kind_hits_by_stat"] = {s: int((z("in", "KIND", s) >= 4).sum()) for s in ("W", "Kc", "Vc")}
out["obj_hits_by_stat"] = {s: int((z("in", "OBJ", s) >= 4).sum()) for s in ("W", "Kc", "Vc")}
out["super_vs_human"] = {"KIND_SUPER": cnt["in"]["KIND_SUPER"], "KIND_HUMAN": cnt["in"]["KIND_HUMAN"],
                         "both": int((hits("in", "KIND_SUPER") & hits("in", "KIND_HUMAN")).sum())}
# name heads' readback of kind words (district written back for names)
out["names_Ok_ge3"] = {k: int((z("names", k, "Ok") >= 3).sum()) for k in S["names"]}
out["names_Ok_ge3_and_long"] = {k: int(((z("names", k, "Ok") >= 3) & (teff >= 100)).sum()) for k in S["names"]}
# exploratory: reset and lookup
out["reset_top"] = {k: [[int(LAY[i]), int(h), round(float(z("in", k, "reset")[i, h]), 1)] for i, h in
                        zip(*np.unravel_index(np.argsort(z("in", k, "reset"), None)[:5], (nL, nv)))] for k in ("KIND", "PRON", "FUNC", "GIVEN")}
out["lookup_top"] = {k: [[int(LAY[i]), int(h), round(float(z("in", k, "look")[i, h]), 1)] for i, h in
                         zip(*np.unravel_index(np.argsort(-z("in", k, "look"), None)[:5], (nL, nv)))] for k in ("KIND", "OBJ", "GIVEN", "PAN1")}
out["lookup_hits_ge4"] = {k: int((z("in", k, "look") >= 4).sum()) for k in ("KIND", "OBJ", "GIVEN", "PAN1", "PRON", "FUNC")}

# ---------- clusters (exploratory, k-means k=6, seed 0) ----------
feat_sets = [("in", k) for k in ("KIND_SUPER", "KIND_HUMAN", "OBJ", "PRON", "FUNC", "GIVEN", "PAN1")] + \
            [("names", k) for k in ("PAN2_vs_rand", "PANR_vs_rand", "FICR_vs_rand")]
F, names_f = [], []
for blk, k in feat_sets:
    for s in ("W", "Vc"):
        F.append(np.clip(z(blk, k, s), -15, 15).ravel()); names_f.append("%s:%s" % (k, s))
F = np.array(F).T
F = (F - F.mean(0)) / (F.std(0) + 1e-9)
rng = np.random.default_rng(0)
best_lab, best_in = None, np.inf
for rep in range(10):
    C = F[rng.choice(len(F), 6, replace=False)]
    for _ in range(100):
        lab = np.argmin(((F[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.array([F[lab == c].mean(0) if (lab == c).any() else C[c] for c in range(6)])
    inertia = ((F - C[lab]) ** 2).sum()
    if inertia < best_in:
        best_in, best_lab, best_C = inertia, lab, C
lab = best_lab.reshape(nL, nv)
cl = []
for c in np.argsort(-np.bincount(best_lab, minlength=6)):
    m = lab == c
    order = np.argsort(-best_C[c])
    cl.append({"size": int(m.sum()), "median_layer": float(np.median(LL[m])), "layer_q": [float(np.percentile(LL[m], q)) for q in (10, 90)],
               "median_tau_eff": float(np.median(teff[m])), "median_decay_only": float(np.median(tmed[m])),
               "high": [[names_f[j], round(float(best_C[c][j]), 2)] for j in order[:4]],
               "low": [[names_f[j], round(float(best_C[c][j]), 2)] for j in order[-3:]],
               "n_kind_specific": int((kspec & m).sum()), "n_long": int((longm & m).sum())})
out["clusters"] = cl
out["top_heads"] = [{k: v for k, v in t.items() if k != "readback"} for t in R["top_heads"]]  # full-vocabulary lists stay local
slim = {"meta": M, "heads": {k: v for k, v in Hd.items() if k not in ("out_top", "out_bot")}, "sets": S, "top_heads": out["top_heads"]}
json.dump(slim, open(os.path.join(HERE, "w5_results_slim.json"), "w", encoding="utf-8"), ensure_ascii=False)
out["meta"] = {k: M[k] for k in ("layers", "set_sizes", "name_sizes", "final_norm_w", "secs", "n_null", "pools")}
out["meta"]["used"] = M["used"]
json.dump(out, open(os.environ.get("W5_SUMMARY", os.path.join(HERE, "w5_summary.json")), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

for k, v in V.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "layers"})
print("bands tau_eff", out["timescales"]["bands_tau_eff (<10,10-100,100-1000,>=1000)"], "tau_eff_c", out["timescales"]["bands_tau_eff_c"],
      "decay-only", out["timescales"]["bands_decay_only_median"])
print("thirds median tau_eff", np.round(out["timescales"]["by_third_median_tau_eff"], 1), "decay-only",
      np.round(out["timescales"]["by_third_median_decay_only"], 1), "c2", round(out["timescales"]["c2_median"], 3), "c2c", round(out["timescales"]["c2c_median"], 4))
print("hits in", cnt["in"]); print("hits out", cnt["out"]); print("hits names", cnt["names"])
print("by third in", {k: v for k, v in out["hits_by_third"]["in"].items() if not k.startswith("PSEUDO")})
print("kind stat", out["kind_hits_by_stat"], "obj stat", out["obj_hits_by_stat"], "super/human", out["super_vs_human"])
print("kind-specific", out["kind_specific_heads"][:15])
print("names Ok>=3", out["names_Ok_ge3"], "and long", out["names_Ok_ge3_and_long"])
for c in cl:
    print("cluster", c["size"], c["median_layer"], round(c["median_tau_eff"], 1), c["high"][:3], "spec", c["n_kind_specific"], "long", c["n_long"])
