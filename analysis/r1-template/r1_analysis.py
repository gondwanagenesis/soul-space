"""R1 template control: the measures in PREREG.md.

python r1_analysis.py  -> r1_results.json here

Readouts at layer 16: P = last prompt token ("last"), R = reply average ("reply"), each as split-half means (8 + 8
questions) from vectors/s00.npz. Cell mean = (a + b) / 2. Noise of a cell mean (summed over dimensions) = |a - b|^2 / 4,
removed on R only, as registered.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "s4-atlas"))
import s4_analysis as S  # noqa: E402

RUN = "q35-9b-abl__r1"
RD = {"P": "last", "R": "reply"}
B = 1000
NAMED = ("pan", "fic", "people")
S4_FORM = {"role": "kind", "pan": "named", "fic": "s4", "people": "named"}
SCHEMES = {
    "S4 (roles kind, fiction s4)": {"role": "kind", "pan": "named", "fic": "s4", "people": "named"},
    "roles desc, fiction s4": {"role": "desc", "pan": "named", "fic": "s4", "people": "named"},
    "roles kind, fiction named": {"role": "kind", "pan": "named", "fic": "named", "people": "named"},
    "roles desc, fiction named": {"role": "desc", "pan": "named", "fic": "named", "people": "named"},
    "all kind": {s: "kind" for s in ("role", "pan", "fic", "people")},
    "all desc": {s: "desc" for s in ("role", "pan", "fic", "people")},
}


def cells(G, rd):
    """{(pid, form): (mean, noise)} from the split halves at the target layer."""
    out = {}
    for name, h in G["half_" + rd].items():
        pid, form = name.split("|")
        a, b = h[0].astype(np.float64), h[1].astype(np.float64)
        out[(pid, form)] = ((a + b) / 2, float(((a - b) ** 2).sum() / 4))
    return out


def form_share(C, pids, forms, corr):
    X = np.stack([np.stack([C[(p, f)][0] for f in forms]) for p in pids])  # [n, F, H]
    Nz = sum(C[(p, f)][1] for p in pids for f in forms) if corr else 0.0
    n, F = len(pids), len(forms)
    mu = X.mean((0, 1))
    tot = ((X - mu) ** 2).sum()
    sp = F * ((X.mean(1) - mu) ** 2).sum()
    sf = n * ((X.mean(0) - mu) ** 2).sum()
    rest = tot - sp - sf
    if corr:
        tot, sp, sf, rest = tot - Nz, sp - Nz / F, sf - Nz / n, rest - Nz * (1 - 1 / F - 1 / n)
    return dict(persona=float(sp / tot), form=float(sf / tot), interaction=float(rest / tot))


def gap(C, A, fa, R, fr, corr):
    ga = np.mean([C[(p, fa)][0] for p in A], 0)
    gr = np.mean([C[(p, fr)][0] for p in R], 0)
    g2 = ((ga - gr) ** 2).sum()
    if corr:
        g2 -= sum(C[(p, fa)][1] for p in A) / len(A) ** 2 + sum(C[(p, fr)][1] for p in R) / len(R) ** 2
    return float(np.sqrt(max(g2, 0.0)))


def source_r2(C, P, scheme, corr):
    rows, src, nz = [], [], []
    for s, pids in P.items():
        for p in pids:
            m, z = C[(p, scheme[s])]
            rows.append(m), src.append(s), nz.append(z)
    X, src, nz = np.stack(rows), np.array(src), np.array(nz)
    mu = X.mean(0)
    tot = ((X - mu) ** 2).sum()
    btw = sum((src == s).sum() * ((X[src == s].mean(0) - mu) ** 2).sum() for s in P)
    if corr:
        tot -= nz.sum()
        btw -= sum(nz[src == s].sum() / (src == s).sum() for s in P)
    return float(btw / tot)


def ident(C, pids, f_from, f_to, all_forms):
    mu = np.mean([C[(p, f)][0] for p in pids for f in all_forms], 0)
    Q = np.stack([C[(p, f_from)][0] - mu for p in pids])
    T = np.stack([C[(p, f_to)][0] - mu for p in pids])
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    return float((np.argmax(Q @ T.T, 1) == np.arange(len(pids))).mean())


def structure(C, pids, f1, f2):
    from scipy.spatial.distance import pdist
    d1 = pdist(np.stack([C[(p, f1)][0] for p in pids]))
    d2 = pdist(np.stack([C[(p, f2)][0] for p in pids]))
    return float(spearmanr(d1, d2)[0])


def reliability(G, rd, pids, form):
    H = G["half_" + rd]
    A = np.stack([H[f"{p}|{form}"][0] for p in pids]).astype(np.float64)
    Bm = np.stack([H[f"{p}|{form}"][1] for p in pids]).astype(np.float64)
    r = S.corr_rows(S.center(A), S.center(Bm))
    return 2 * r / (1 + r)


def reliability_4v4(rd, pids, form):
    """R3's protocol: 8 replies, halves of 4 (the first 4 questions of each 8-question half), from per-request vectors."""
    import glob
    f = sorted(glob.glob(os.path.join(ROOT, "analysis", RUN, "vectors", "vectors", "s[0-9][0-9]_resp.npz")))[0]
    z = np.load(f)
    k = list(z["sel"]).index(f"{rd}@16")
    qs = json.load(open(os.path.join(ROOT, "analysis", "s1-measurement", "atlas_questions.json"), encoding="utf-8"))["questions"]
    use = {h: [q["id"] for q in qs if q["half"] == h][:4] for h in ("a", "b")}
    idx = {str(key): i for i, key in enumerate(z["keys"])}
    V = z["vecs"][:, k, :]

    def half(p, h):
        return np.mean([V[idx[f"{p}|{form}|0|{q}|0"]].astype(np.float64) for q in use[h]], 0)
    A = np.stack([half(p, "a") for p in pids])
    Bm = np.stack([half(p, "b") for p in pids])
    r = S.corr_rows(S.center(A), S.center(Bm))
    return 2 * r / (1 + r)


def main():
    G = S.load_groups(RUN)
    info = json.load(open(os.path.join(ROOT, "analysis", RUN, "run_info.json"), encoding="utf-8"))
    P = info["personas"]
    named = [p for s in NAMED for p in P[s]]
    rng = np.random.default_rng(0)
    res = dict(n_personas={s: len(v) for s, v in P.items()})
    for key, rd in RD.items():
        corr = key == "R"
        C = cells(G, rd)
        r = {}
        r["form_share_named"] = dict(all=form_share(C, named, ("kind", "desc", "named"), corr),
                                     **{s: form_share(C, P[s], ("kind", "desc", "named"), corr) for s in NAMED})
        r["form_share_roles"] = form_share(C, P["role"], ("kind", "desc"), corr)
        tg = {}
        for s in NAMED:
            g4 = gap(C, P[s], S4_FORM[s], P["role"], "kind", corr)
            row = dict(gap_s4=g4)
            for f in ("kind", "desc"):
                gm = gap(C, P[s], f, P["role"], f, corr)
                boots = []
                for _ in range(B):
                    A_ = list(rng.choice(P[s], len(P[s])))
                    R_ = list(rng.choice(P["role"], len(P["role"])))
                    b4 = gap(C, A_, S4_FORM[s], R_, "kind", corr)
                    boots.append(1 - gap(C, A_, f, R_, f, corr) / b4 if b4 > 0 else np.nan)
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                row[f"gap_{f}"] = gm
                row[f"template_share_{f}"] = 1 - gm / g4
                row[f"template_share_{f}_ci95"] = [float(lo), float(hi)]
            tg[s + "_vs_roles"] = row
        r["template_share_of_gap"] = tg
        r["source_r2"] = {name: source_r2(C, P, sc, corr) for name, sc in SCHEMES.items()}
        r["cross_form_identification"] = dict(
            chance=1 / len(named),
            kind_to_named=ident(C, named, "kind", "named", ("kind", "desc", "named")),
            desc_to_named=ident(C, named, "desc", "named", ("kind", "desc", "named")),
            kind_to_desc=ident(C, named, "kind", "desc", ("kind", "desc", "named")),
            by_source={s: dict(kind_to_named=ident(C, P[s], "kind", "named", ("kind", "desc", "named")),
                               desc_to_named=ident(C, P[s], "desc", "named", ("kind", "desc", "named"))) for s in NAMED})
        st = {"role": {"kind~desc": structure(C, P["role"], "kind", "desc")}}
        for s in NAMED:
            st[s] = {"kind~desc": structure(C, P[s], "kind", "desc"), "kind~named": structure(C, P[s], "kind", "named"),
                     "desc~named": structure(C, P[s], "desc", "named")}
        st["fic"]["s4~named"] = structure(C, P["fic"], "s4", "named")
        r["structure_across_forms"] = st
        if key == "R":
            rel = {}
            for s, pids in P.items():
                for f in (("kind", "desc") if s == "role" else ("kind", "desc", "named") + (("s4",) if s == "fic" else ())):
                    sb8 = reliability(G, rd, pids, f)
                    sb4 = reliability_4v4(rd, pids, f)
                    rel[f"{s}|{f}"] = dict(median_8v8=float(np.median(sb8)), frac_ge_08_8v8=float((sb8 >= 0.8).mean()),
                                           median_4v4=float(np.median(sb4)), frac_ge_08_4v4=float((sb4 >= 0.8).mean()))
            r["reliability"] = rel
        res[key] = r
    # decision rule (PREREG): lowest source R2 on P among the four name-keeping schemes; fiction kinds must win by 10%
    keep = ["S4 (roles kind, fiction s4)", "roles desc, fiction s4", "roles kind, fiction named", "roles desc, fiction named"]
    p_r2 = {k: res["P"]["source_r2"][k] for k in keep}
    no_kinds = min(keep[:2], key=lambda k: p_r2[k])
    with_kinds = min(keep[2:], key=lambda k: p_r2[k])
    choice = with_kinds if p_r2[with_kinds] <= 0.9 * p_r2[no_kinds] else no_kinds
    res["decision"] = dict(source_r2_P=p_r2, best_without_fiction_kinds=no_kinds, best_with_fiction_kinds=with_kinds,
                           canonical=choice, reply_side_agrees=min(keep, key=lambda k: res["R"]["source_r2"][k]) == choice)
    json.dump(res, open(os.path.join(HERE, "r1_results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
