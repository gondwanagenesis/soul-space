"""W5 revision 2: unlabelled factorisation of the persona x head responses (w5_personas.npz, from w5_modal.py::personas).
See PREREG.md, "Revision 2". No labels enter the fit or the choice of k; sources and pantheon kinds are read only afterwards.

  python w5_factor.py [--npz w5_personas.npz] [--splits 20] [--kmax 30]
  -> w5_factor.json (verdicts D1-D4, components, carriers, sanity checks) and w5_name_vecs.npz (for w5_modal.py::name)
"""
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA

HERE = os.path.dirname(os.path.abspath(__file__))
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
NPZ = arg("--npz", os.path.join(HERE, "w5_personas.npz"))
SPLITS, KMAX = int(arg("--splits", 20)), int(arg("--kmax", 30))
OUT = arg("--out", os.path.join(HERE, "w5_factor.json"))
t0 = time.time()
warnings.filterwarnings("ignore", message="Ignoring n_components")

z = np.load(NPZ, allow_pickle=False)
raw = z["scores"].astype(np.float32)                 # [N, L, nv, 2 sides (V, K), 3 PCs]
dirs, var, LAY = z["dirs"], z["var"], z["layers"]
items = json.loads(str(z["items"]))                   # [pid, source, name, text, kind, tradition]
ntok = z["n_tok"]
N, nL, nv = raw.shape[:3]
src = np.array([it[1] for it in items])
SRC = sorted(set(src.tolist()))

# one vote per head-side: each block of 3 PC scores scaled to unit total variance
X = raw / np.sqrt(raw.var(0).sum(-1, keepdims=True) + 1e-12)
X = X.reshape(N, -1).astype(np.float64)
X -= X.mean(0)
F = X.shape[1]


def pca_basis(Xf, kmax):
    mu = Xf.mean(0); Xc = Xf - mu
    G = Xc @ Xc.T                                    # n x n Gram: cheaper than an SVD of n x F
    ev, U = np.linalg.eigh(G)
    ev, U = ev[::-1][:kmax], U[:, ::-1][:, :kmax]
    s = np.sqrt(np.maximum(ev, 1e-12))
    P = (Xc.T @ U / s).T                             # [kmax, F] right singular vectors
    return mu, P, s, len(Xf)


def ica(basis, k, seed=0):
    mu, P, s, n = basis
    Zw = lambda Xa: (Xa - mu) @ P[:k].T / s[:k] * np.sqrt(n)
    m = FastICA(n_components=k, whiten=False, random_state=seed, max_iter=3000, tol=1e-5)
    m.fit(Zw(X[idx_of[id(basis)]]))
    W = m.components_
    return lambda Xa: Zw(Xa) @ W.T


def match(Sa, Sb):
    k = Sa.shape[1]
    C = np.abs(np.corrcoef(Sa.T, Sb.T)[:k, k:])
    r, c = linear_sum_assignment(-C)
    out = np.zeros(k); out[r] = C[r, c]
    return out


rng = np.random.default_rng(0)
idx_of = {}
ks = list(range(2, KMAX + 1))
full = pca_basis(X, KMAX); idx_of[id(full)] = np.arange(N)
halves = []
for sp in range(SPLITS):
    A, B = [], []
    for s_ in SRC:
        ii = rng.permutation(np.where(src == s_)[0]); A += ii[: len(ii) // 2].tolist(); B += ii[len(ii) // 2:].tolist()
    pa, pb = pca_basis(X[A], KMAX), pca_basis(X[B], KMAX)
    idx_of[id(pa)], idx_of[id(pb)] = np.array(A), np.array(B)
    halves.append((pa, pb))
print("bases", round(time.time() - t0))

stab = {}
for k in ks:
    counts, final_r = [], []
    Sf = ica(full, k)(X)
    for pa, pb in halves:
        Sa, Sb = ica(pa, k)(X), ica(pb, k)(X)
        counts.append(int((match(Sa, Sb) >= 0.8).sum()))
        final_r += [match(Sf, Sa), match(Sf, Sb)]
    stab[k] = {"median_stable_count": float(np.median(counts)), "counts": counts,
               "final_comp_stability": np.median(np.array(final_r), 0).tolist()}
    print("k", k, "stable", stab[k]["median_stable_count"], "final>=0.8", int((np.array(stab[k]["final_comp_stability"]) >= 0.8).sum()),
          round(time.time() - t0))
kstar = max(ks, key=lambda k: (stab[k]["median_stable_count"], -k))
S = ica(full, kstar)(X)
S = (S - S.mean(0)) / S.std(0)
fstab = np.array(stab[kstar]["final_comp_stability"])

# ---- reading the components (labels used only from here on) ----
heads = json.load(open(os.path.join(HERE, "w5_results.json"), encoding="utf-8"))["heads"]
tmed = np.array(heads["tau_q"])[..., 1]; teff = np.array(heads["tau_eff"])
LL = np.repeat(np.array(LAY)[:, None], nv, 1)
Xr = raw.reshape(N, -1).astype(np.float64); Xr -= Xr.mean(0)
Xs = X / (X.std(0) + 1e-12)
pan = np.array([it[1] == "pan" for it in items])
kinds = np.array([str(it[4]) for it in items])
comps = []
for c in range(kstar):
    sc = S[:, c]
    if np.abs(np.percentile(sc, 95)) < np.abs(np.percentile(sc, 5)):  # orient: the longer tail is "+"
        sc = -sc; S[:, c] = sc
    o = np.argsort(-sc); n5 = max(1, int(round(0.05 * N)))
    ends = {}
    for nm, ii in (("pos", o[:n5]), ("neg", o[::-1][:n5])):
        share = {s_: float((src[ii] == s_).mean()) for s_ in SRC}
        spans = sum(v >= 0.10 for v in share.values()) >= 3
        pk = {}
        for j in ii:
            if pan[j]:
                pk[kinds[j]] = pk.get(kinds[j], 0) + 1
        ends[nm] = {"spans": bool(spans), "source_share": {k_: round(v, 3) for k_, v in share.items() if v > 0},
                    "top": [[items[j][2], items[j][1], round(float(sc[j]), 2)] for j in ii[:12]],
                    "pantheon_kinds": dict(sorted(pk.items(), key=lambda x: -x[1])),
                    "pantheon_traditions": {}}
        tr = {}
        for j in ii:
            if pan[j]:
                tr[str(items[j][5])] = tr.get(str(items[j][5]), 0) + 1
        ends[nm]["pantheon_traditions"] = dict(sorted(tr.items(), key=lambda x: -x[1])[:6])
    r = (Xs * ((sc - sc.mean()) / sc.std())[:, None]).mean(0)          # correlation with every feature
    en = (r.reshape(nL, nv, 2, 3) ** 2).sum(-1)                           # energy per head-side
    # value-space direction per head: regression of the head's content PCs on the component, mapped back to 128-d
    slope = (Xr * sc[:, None]).mean(0).reshape(nL, nv, 2, 3)
    dV = np.einsum("lhr,lhrd->lhd", slope[:, :, 0], dirs[:, :, 0])
    # sanity: pantheon kinds along the component (eta^2 against 1,000 label shuffles)
    kk, ss = kinds[pan], sc[pan]
    def eta2(lab):
        tot = ((ss - ss.mean()) ** 2).sum()
        return sum(((ss[lab == u].mean() - ss.mean()) ** 2) * (lab == u).sum() for u in np.unique(lab)) / tot
    e0 = eta2(kk); null = [eta2(rng.permutation(kk)) for _ in range(1000)]
    comps.append({"id": c, "stability": round(float(fstab[c]), 3), "stable": bool(fstab[c] >= 0.8),
                  "spans_any_end": bool(ends["pos"]["spans"] or ends["neg"]["spans"]), "ends": ends,
                  "r_with_length": round(float(np.corrcoef(sc, ntok)[0, 1]), 3),
                  "energy_by_layer": en.sum((1, 2)).round(4).tolist(), "energy_V_K": [round(float(en[..., 0].sum()), 3), round(float(en[..., 1].sum()), 3)],
                  "share_energy_below_32": round(float(en[LL < 32].sum() / en.sum()), 3),
                  "top_heads": [[int(LAY[l]), int(h), ["V", "K"][sd], round(float(en[l, h, sd]), 3), round(float(teff[l, h]), 1), round(float(tmed[l, h]), 1)]
                                for l, h, sd in zip(*np.unravel_index(np.argsort(-en, None)[:10], en.shape))],
                  "pantheon_kind_eta2": round(float(e0), 4), "pantheon_kind_p": float((np.array(null) >= e0).mean()),
                  "_en": en, "_dV": dV})
    comps[-1]["kept"] = comps[-1]["stable"] and comps[-1]["spans_any_end"]

kept = [c for c in comps if c["kept"]]
stable = [c for c in comps if c["stable"]]
V = {}
V["D1"] = {"n_stable": len(stable), "n_source_bound": sum(not c["spans_any_end"] for c in stable)}
V["D1"]["pass"] = bool(len(stable) > 0 and V["D1"]["n_source_bound"] >= len(stable) / 2)
V["D2"] = {"n_kept": len(kept), "pass": len(kept) >= 2}
if kept:
    E = np.sum([c["_en"] for c in kept], 0)                                # [L, nv, 2]
    top = np.argsort(-E, None)[:50]
    l_, h_, _ = np.unravel_index(top, E.shape)
    V["D3"] = {"median_decay_only_top50": float(np.median(tmed[l_, h_])), "median_decay_only_all": float(np.median(tmed)),
               "median_tau_eff_top50": float(np.median(teff[l_, h_])), "median_tau_eff_all": float(np.median(teff)),
               "top50_layers": sorted(np.array(LAY)[l_].tolist())}
    V["D3"]["pass"] = bool(V["D3"]["median_decay_only_top50"] > V["D3"]["median_decay_only_all"] and
                           V["D3"]["median_tau_eff_top50"] > V["D3"]["median_tau_eff_all"])
    V["D4"] = {"share_below_32": float(E[LL < 32].sum() / E.sum()), "share_layers_below_32_of_all": float((LL < 32).mean())}
    V["D4"]["pass"] = bool(V["D4"]["share_below_32"] >= 0.5)
names_allow = sorted({it[2] for it in items if it[1] == "pan" and len(it[2].split()) == 1})
np.savez(os.path.join(HERE, "w5_name_vecs.npz"), D=np.array([c["_dV"] for c in comps], np.float32),
         labels=np.array(json.dumps([c["id"] for c in comps])), allow=np.array(json.dumps(names_allow)))
for c in comps:
    del c["_en"], c["_dV"]
out = {"kstar": kstar, "N": N, "F": F, "sources": {s_: int((src == s_).sum()) for s_ in SRC},
       "stability_by_k": {k: {"median_stable_count": stab[k]["median_stable_count"],
                              "n_final_ge_0.8": int((np.array(stab[k]["final_comp_stability"]) >= 0.8).sum())} for k in ks},
       "verdicts": V, "components": comps, "secs": round(time.time() - t0)}
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("k*", kstar, "verdicts", json.dumps(V)[:900])
for c in comps:
    print(c["id"], "stab", c["stability"], "kept", c["kept"], "len r", c["r_with_length"], "below32", c["share_energy_below_32"],
          "pos", c["ends"]["pos"]["source_share"], c["ends"]["pos"]["spans"], "neg", c["ends"]["neg"]["source_share"], c["ends"]["neg"]["spans"])
