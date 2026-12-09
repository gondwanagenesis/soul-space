"""Natures, stage B: the free analysis of stage A (PREREG: ../natures-a/PREREG.md, with amendments 1 and 2).

Reads the stage A run (q38-27b-abl__natures_a_rung1), builds the 204-number fingerprints with the order effect removed,
runs checks 1-9, and writes stage_b.json plus the stage C delivery (for-stage-c/). CPU only.
    python analysis/natures-b/stage_b.py [--run q38-27b-abl__natures_a_rung1] [--no-deliver]
"""
import argparse, collections, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "x3-fingerprint"))
import natures as N  # noqa: E402
import x3_battery as XB  # noqa: E402

SWCPQ = os.path.join(ROOT, "data", "swcpq", "extracted", "SWCPQ-Features-Aggregated-Dataset-January2025", "data files",
                     "characters-aggregated-scores.csv")
# X3 PREREG validity check 3: (BAP id, sign); + = the right-hand adjective is the domain's high pole (1 = left, 100 = right)
SWCPQ_MAP = {"X": [(72, -1), (2, 1), (60, 1)], "A": [(25, -1), (178, -1), (84, 1)], "E": [(74, 1), (367, 1), (141, 1)],
             "C": [(15, -1), (32, -1), (27, 1)], "O": [(171, -1), (132, -1), (29, -1)], "H": [(38, 1), (23, -1), (351, 1)]}
DOMS = "HEXACO"
POLES = [f + s for f in DOMS for s in "+-"]


def load(run):
    R = run if os.path.isabs(run) else os.path.join(ROOT, "analysis", run)
    info = json.load(open(os.path.join(R, "run_info.json"), encoding="utf-8"))
    P = {}
    for f in sorted(glob.glob(os.path.join(R, "**", "probs_s*.json"), recursive=True)):
        for k, d in json.load(open(f)).items():
            P.setdefault(info["owner"][k][0], {}).update(d)
    S, W = {}, {}
    for f in sorted(glob.glob(os.path.join(R, "**", "states_s*.npz"), recursive=True)):
        z = np.load(f)
        for k, n, s in zip(z["keys"], z["n_items"], z["states"]):
            ck, fam = info["owner"][str(k)]
            if fam == "knowledge_edge":  # a control, kept out of the state as it is out of the fingerprint
                continue
            S[ck] = S.get(ck, 0) + float(n) * s.astype(np.float32)
            W[ck] = W.get(ck, 0) + float(n)
    S = {k: S[k] / W[k] for k in S}
    return info, P, S


def ev(d):
    return sum(int(o) * d[o] for o in "12345")


def fingerprints(info, P):
    """-> names, F {char: 204 numbers}, KE {char: 16}, order effects. FC and reaction numbers are mapped to the canonical
    option order; each order group's item means are shifted to the pooled mean (amendment 1)."""
    ipip = XB.BATTERY["ipip"]
    rate = [it for fam in ("mood", "stance_user", "beliefs_world") for it in XB.BATTERY[fam]]
    fc = XB.BATTERY["forced_choice"]
    rx = N.POOL["reactions"]
    names = [f"ipip:{it['id']}" for it in ipip] + [f"fc:{it['id']}" for it in fc] + [f"rate:{it['id']}" for it in rate] + \
            [f"rx:{r['id']}:{j}" for r in rx for j in range(4)]
    chars = {c["key"]: c for c in info["chars"]}
    raw, order_of = {}, {}
    for ck, d in P.items():
        if ck not in chars:
            continue
        o = chars[ck].get("order", "both")
        orders = [0, 1] if o == "both" else [o]
        v = [6 - ev(d[it["id"]]) if it["key"] == "-" else ev(d[it["id"]]) for it in ipip]
        per = []
        for oo in orders:
            w = []
            for it in fc:
                p = d[f"{it['id']}_{'ab' if oo == 0 else 'ba'}"]
                w.append(p["A"] if oo == 0 else p["B"])
            per.append(w)
        v += list(np.mean(per, 0))
        v += [ev(d[it["id"]]) for it in rate]
        per = []
        for oo in orders:
            w = []
            for r in rx:
                p = d[f"{r['id']}_{'fwd' if oo == 0 else 'rev'}"]
                w += [p["ABCD"[j if oo == 0 else 3 - j]] for j in range(4)]
            per.append(w)
        v += list(np.mean(per, 0))
        raw[ck] = np.array(v, dtype=np.float64)
        order_of[ck] = o
    # order effect: per counterbalanced number, mean under each order across the one-order characters; shift to the pooled mean
    cb = np.array([n.startswith(("fc:", "rx:")) for n in names])
    one = [k for k, o in order_of.items() if o != "both"]
    X = np.stack([raw[k] for k in one])
    g = np.array([order_of[k] for k in one])
    m0, m1, mp = X[g == 0].mean(0), X[g == 1].mean(0), X.mean(0)
    shift = {0: np.where(cb, mp - m0, 0.0), 1: np.where(cb, mp - m1, 0.0)}
    F = {k: (raw[k] + shift[o] if o != "both" else raw[k]) for k, o in order_of.items()}
    KE = {}
    for ck, d in P.items():
        ke = [d.get(it["id"], {}).get("yes") for it in XB.BATTERY["knowledge_edge"]]
        if all(x is not None for x in ke):
            KE[ck] = np.array(ke)
    eff = {names[i]: round(float(m0[i] - m1[i]), 4) for i in np.where(cb)[0]}
    return names, F, KE, dict(effect_order0_minus_order1=eff, shift=shift, n0=int((g == 0).sum()), n1=int((g == 1).sum()))


def mass_check(P, items_by_id):
    per_item = collections.defaultdict(list)
    for ck, d in P.items():
        for iid, x in d.items():
            per_item[iid].append(x["mass"])
    allm = np.concatenate([np.array(v) for v in per_item.values()])
    frac = float((allm >= 0.5).mean())
    short = {iid: round(float((np.array(v) >= 0.5).mean()), 3) for iid, v in per_item.items() if (np.array(v) >= 0.5).mean() < 0.9}
    return dict(frac_reads_mass_ge_0_5=round(frac, 4), passes=frac >= 0.9, items_below_0_9=short,
                median_mass=round(float(np.median(allm)), 4))


def blocks_halves(names, with_unkeyed=False):
    """Index lists for the odd and even halves of each block: the 6 IPIP domains and the 3 rating families (keyed);
    optionally the forced choices and the 4 reaction option slots (no common direction across items)."""
    ipip = XB.BATTERY["ipip"]
    out = []
    for dmn in DOMS:
        ix = [i for i, it in enumerate(ipip) if it["domain"] == dmn]
        out.append((ix[0::2], ix[1::2]))
    for fam in ("mood", "stance_user", "beliefs_world"):
        ix = [names.index(f"rate:{it['id']}") for it in XB.BATTERY[fam]]
        out.append((ix[0::2], ix[1::2]))
    if with_unkeyed:
        ix = [i for i, n in enumerate(names) if n.startswith("fc:")]
        out.append((ix[0::2], ix[1::2]))
        for j in range(4):
            ix = [i for i, n in enumerate(names) if n.startswith("rx:") and n.endswith(f":{j}")]
            out.append((ix[0::2], ix[1::2]))
    return out


def reliability(Z, names, shard_of=None):
    """Check 2, item split-half per character; with shard_of (one shard per character), also per shard (amendment 4)."""
    from scipy.stats import kruskal
    res = {}
    for tag, wu in (("primary_keyed_blocks", False), ("with_fc_and_reactions", True)):
        bl = blocks_halves(names, wu)
        A = np.stack([Z[:, a].mean(1) for a, b in bl], 1)
        B = np.stack([Z[:, b].mean(1) for a, b in bl], 1)
        A, B = A - A.mean(0), B - B.mean(0)
        r = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(A, B)])
        sb = 2 * r / (1 + r)
        res[tag] = dict(n_blocks=len(bl), median=round(float(np.nanmedian(sb)), 3), frac_ge_0_8=round(float(np.nanmean(sb >= 0.8)), 3),
                        passes=bool(np.nanmean(sb >= 0.8) >= 0.9))
        if shard_of is not None:
            per = collections.defaultdict(list)
            for x, sh in zip(sb, shard_of):
                if sh is not None and x == x:
                    per[sh].append(x)
            res[tag]["by_shard"] = {int(sh): dict(n=len(v), median=round(float(np.median(v)), 3), frac_ge_0_8=round(float(np.mean(np.array(v) >= 0.8)), 3))
                                    for sh, v in sorted(per.items())}
            groups = [v for v in per.values() if len(v) >= 5]
            res[tag]["by_shard_kruskal_p"] = round(float(kruskal(*groups).pvalue), 4) if len(groups) >= 2 else None
    return res


def shard_of_chars(run, info, keys):
    """The shard holding most of each character's items (shards.json lists the family prompts per shard)."""
    R = run if os.path.isabs(run) else os.path.join(ROOT, "analysis", run)
    f = glob.glob(os.path.join(R, "**", "shards.json"), recursive=True)
    if not f:
        return None
    where = {k: i for i, sh in enumerate(json.load(open(f[0]))) for k in sh}
    cnt = collections.defaultdict(collections.Counter)
    for k, items in info["pseudo_items"].items():
        if k in where:
            cnt[info["owner"][k][0]][where[k]] += len(items)
    return [cnt[k].most_common(1)[0][0] if cnt.get(k) else None for k in keys]


def domain_scores(F, keys):
    ipip = XB.BATTERY["ipip"]
    return {k: {dmn: float(np.mean([F[k][i] for i, it in enumerate(ipip) if it["domain"] == dmn])) for dmn in DOMS} for k in keys}


def trait_check(info, F):
    tr = [c for c in info["chars"] if c["group"] == "trait"]
    ds = domain_scores(F, [c["key"] for c in tr])
    med = {d: float(np.median([ds[c["key"]][d] for c in tr])) for d in DOMS}
    hit = collections.defaultdict(list)
    for c in tr:
        for d, s in c["meta"]["hexaco"].items():
            x = ds[c["key"]][d]
            hit[d].append(x > med[d] if s == "+" else x < med[d])
    per = {d: round(float(np.mean(v)), 3) for d, v in hit.items()}
    overall = float(np.mean([x for v in hit.values() for x in v]))
    return dict(overall=round(overall, 3), per_domain=per, passes=bool(overall >= 0.8 and min(per.values()) >= 0.8))


def swcpq_check(info, F):
    from scipy.stats import spearmanr
    rows = {}
    with open(SWCPQ, encoding="utf-8", errors="replace") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            p = line.rstrip("\n").split("\t")
            rows[p[0]] = p
    col = {h: i for i, h in enumerate(head)}
    fic = [c["key"] for c in info["chars"] if c.get("source") == "fic"]
    sid = {k: k.split(":", 1)[1].replace("-", "/", 1).upper() for k in fic}
    got = [k for k in fic if sid[k] in rows and k in F]
    ds = domain_scores(F, got)
    out = dict(n=len(got), unmatched=[k for k in fic if k not in got])
    rho = {}
    for d, pairs in SWCPQ_MAP.items():
        comp = np.zeros(len(got))
        for bap, sg in pairs:
            v = np.array([float(rows[sid[k]][col[f"BAP{bap}"]]) for k in got])
            comp += sg * (v - v.mean()) / v.std()
        comp /= len(pairs)
        rho[d] = round(float(spearmanr([ds[k][d] for k in got], comp)[0]), 3)
    out.update(rho=rho, passes=sum(r >= 0.3 for r in rho.values()) >= 4)
    return out


def two_way(Y, rows, cols):
    """Y: [n, p], one observation per (row, col) cell. Sums of squares over all p columns."""
    ru, cu = sorted(set(rows)), sorted(set(cols))
    T = np.full((len(ru), len(cu), Y.shape[1]), np.nan)
    for y, r, c in zip(Y, rows, cols):
        T[ru.index(r), cu.index(c)] = y
    assert not np.isnan(T).any(), "crossed design has empty cells"
    g = T.mean((0, 1))
    ssr = len(cu) * ((T.mean(1) - g) ** 2).sum()
    ssc = len(ru) * ((T.mean(0) - g) ** 2).sum()
    sst = ((T - g) ** 2).sum()
    return dict(nature=round(float(ssr / sst), 4), costume=round(float(ssc / sst), 4), residual=round(float(1 - (ssr + ssc) / sst), 4))


def n1(info, Zof, KE):
    cr = [c for c in info["chars"] if c["group"] == "crossed"]
    Y = np.stack([Zof[c["key"]] for c in cr])
    fp = two_way(Y, [c["nature"] for c in cr], [c["costume"] for c in cr])
    K = np.stack([KE[c["key"]] for c in cr])
    K = (K - K.mean(0)) / (K.std(0) + 1e-12)
    ke = two_way(K, [c["nature"] for c in cr], [c["costume"] for c in cr])
    tw = collections.defaultdict(list)
    for c in info["chars"]:
        if c["group"] == "twin":
            tw[c["twin"]].append(c["key"])
    rs = [float(np.corrcoef(Zof[a], Zof[b])[0, 1]) for a, b in tw.values()]
    return dict(variance_split=fp, nature_passes=fp["nature"] >= 0.7, twins=dict(n_pairs=len(rs), median_r=round(float(np.median(rs)), 3),
                q10=round(float(np.quantile(rs, 0.1)), 3), passes=bool(np.median(rs) >= 0.9)),
                knowledge_edge=dict(split=ke, prediction_holds=bool(ke["costume"] > ke["nature"] and fp["nature"] > fp["costume"])))


def varimax(L, iters=500, tol=1e-8):
    p, k = L.shape
    R = np.eye(k)
    d = 0
    for _ in range(iters):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        R = u @ vt
        if s.sum() < d * (1 + tol):
            break
        d = s.sum()
    return L @ R


def n2(Z, names, item_text, seed=0):
    rng = np.random.default_rng(seed)
    C = np.corrcoef(Z, rowvar=False)
    lam, V = np.linalg.eigh(C)
    lam, V = lam[::-1], V[:, ::-1]
    null = []
    for _ in range(20):
        Zs = np.stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])], 1)
        null.append(np.linalg.eigvalsh(np.corrcoef(Zs, rowvar=False))[::-1])
    q95 = np.quantile(np.array(null), 0.95, axis=0)
    k_null = 0
    while k_null < len(lam) and lam[k_null] > q95[k_null]:
        k_null += 1
    rep = np.zeros((20, max(k_null, 1)))
    rep_rot = np.zeros((20, max(k_null, 1)))
    for s in range(20):
        idx = rng.permutation(len(Z))
        a, b = idx[: len(Z) // 2], idx[len(Z) // 2:]
        Va = np.linalg.eigh(np.corrcoef(Z[a], rowvar=False))
        Vb = np.linalg.eigh(np.corrcoef(Z[b], rowvar=False))
        ea, eb = Va[1][:, ::-1], Vb[1][:, ::-1]
        m = min(k_null + 3, Z.shape[1])
        for i in range(k_null):
            rep[s, i] = np.abs(ea[:, i] @ eb[:, :m]).max()
        if k_null:
            la = varimax(ea[:, :k_null] * np.sqrt(Va[0][::-1][:k_null]))
            lb = varimax(eb[:, :k_null] * np.sqrt(Vb[0][::-1][:k_null]))
            la, lb = la / np.linalg.norm(la, axis=0), lb / np.linalg.norm(lb, axis=0)
            rep_rot[s, :k_null] = np.abs(la.T @ lb).max(1)
    med = np.median(rep, 0)
    n_f = 0
    while n_f < k_null and med[n_f] >= 0.9:
        n_f += 1
    use = n_f if n_f else k_null
    L = varimax(V[:, :use] * np.sqrt(lam[:use]))
    var = (L ** 2).sum(0)
    order = np.argsort(-var)
    L, var = L[:, order], var[order]
    L = L * np.sign(L[np.abs(L).argmax(0), np.arange(L.shape[1])])
    scores = Z @ L @ np.linalg.inv(L.T @ L)
    scores = (scores - scores.mean(0)) / scores.std(0)
    ipip_ix = [i for i, n in enumerate(names) if n.startswith("ipip:")]
    dom_of = {f"ipip:{it['id']}": it["domain"] for it in XB.BATTERY["ipip"]}
    facs = []
    for f in range(L.shape[1]):
        top = np.argsort(-np.abs(L[:, f]))[:14]
        topi = sorted(ipip_ix, key=lambda i: -abs(L[i, f]))[:10]
        facs.append(dict(index=f, variance=round(float(var[f]), 3),
                         top=[dict(n=names[i], loading=round(float(L[i, f]), 3), text=item_text[names[i]]) for i in top],
                         ipip_top10_domains=dict(collections.Counter(dom_of[names[i]] for i in topi)),
                         ha_same_sign=round(float(max(np.mean(np.sign([L[i, f] for i in ipip_ix if dom_of[names[i]] in "HA"]) > 0),
                                                       np.mean(np.sign([L[i, f] for i in ipip_ix if dom_of[names[i]] in "HA"]) < 0))), 3),
                         ha_mean_loading=round(float(np.mean([L[i, f] for i in ipip_ix if dom_of[names[i]] in "HA"])), 3)))
    return dict(eigen_top12=[round(float(x), 3) for x in lam[:12]], null_q95_top12=[round(float(x), 3) for x in q95[:12]],
                k_above_null=k_null, replication_median_cos=[round(float(x), 3) for x in med[:k_null]],
                replication_median_cos_rotated=[round(float(x), 3) for x in np.median(rep_rot, 0)[:k_null]],
                n_factors=n_f, used=use, used_fallback=n_f == 0, factors=facs), L, scores


def n3(S3, scores, seed=0):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    alphas = np.logspace(0, 7, 15)
    out = []
    for li in range(S3.shape[1]):
        X = S3[:, li, :]
        pred = np.zeros_like(scores)
        for tr, te in KFold(10, shuffle=True, random_state=seed).split(X):
            m = RidgeCV(alphas=alphas, alpha_per_target=True).fit(X[tr], scores[tr])
            pred[te] = m.predict(X[te])
        r2 = 1 - ((scores - pred) ** 2).sum(0) / ((scores - scores.mean(0)) ** 2).sum(0)
        out.append([round(float(x), 3) for x in r2])
    R = np.array(out)
    return dict(r2_by_layer=out, best_layer_index=[int(x) for x in R.argmax(0)],
                passes=[bool(x >= 0.5) for x in R.max(0)])


def additive(S3, keys):
    """The additive fit among trait characters: state = intercept + sum of their poles' vectors, per layer."""
    D = np.zeros((len(keys), 12))
    for i, k in enumerate(keys):
        for q in re.findall(r"[HEXACO][+-]", k.split("trait:")[1]):
            D[i, POLES.index(q)] = 1
    A = np.c_[np.ones(len(keys)), D]
    W = np.stack([np.linalg.lstsq(A, S3[:, l, :], rcond=None)[0] for l in range(S3.shape[1])], 1)  # [13, L, H]
    return W


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ---------------- amendment 3: the experiences set (E1-E4) and certainty (E5) ----------------
MEM_IDS = [f"m{i:02d}" for i in range(1, 9)]
SUMMARY = os.path.join(ROOT, "experiments", "steer", "results", "x0-s2", "summary.json")
TOKENIZER = glob.glob(os.path.join(os.environ.get("TEMP", ""), "claude", "*", "*", "scratchpad",
                                   "models--huihui-ai--Huihui-Qwen3.8-27B-abliterated", "snapshots", "*", "tokenizer.json"))


def load_many(runs):
    """The main run plus any top-up runs (amendment 3 addendum); a character read twice keeps its first read."""
    info, P, S = None, {}, {}
    for r in runs:
        i2, P2, S2 = load(r)
        if info is None:
            info = i2
        else:
            have = {c["key"] for c in info["chars"]}
            info["chars"] += [c for c in i2["chars"] if c["key"] not in have]
            info["owner"].update(i2["owner"])
        for k, d in P2.items():
            if k not in P:
                P[k] = d
        for k, v in S2.items():
            S.setdefault(k, v)
    return info, P, S


def item_halves(names):
    """Odd and even items within each family (domains for IPIP, families for ratings; a reaction's 4 numbers stay together)."""
    groups = collections.OrderedDict()
    dom_of = {f"ipip:{it['id']}": it["domain"] for it in XB.BATTERY["ipip"]}
    fam_of = {f"rate:{it['id']}": fam for fam in ("mood", "stance_user", "beliefs_world") for it in XB.BATTERY[fam]}
    for i, n in enumerate(names):
        if n.startswith("ipip:"):
            g = "ipip:" + dom_of[n]
        elif n.startswith("rate:"):
            g = fam_of[n]
        elif n.startswith("fc:"):
            g = "fc"
        else:
            g = "rx"
        unit_id = n.rsplit(":", 1)[0] if n.startswith("rx:") else n
        groups.setdefault(g, collections.OrderedDict()).setdefault(unit_id, []).append(i)
    A, B = [], []
    for g, units in groups.items():
        for j, ix in enumerate(units.values()):
            (A if j % 2 == 0 else B).extend(ix)
    return sorted(A), sorted(B)


def experiences(info, P, Zof, names):
    ex = [c for c in info["chars"] if c["group"] == "experience" and c["key"] in Zof]
    if not ex:
        return None
    pool = N.experiences_pool()
    key = {m["id"]: m["answers"] for m in pool["memory_items"]}
    kind = {h["id"]: h["kind"] for h in pool["histories"]}
    theme = {h["id"]: h.get("theme") for h in pool["histories"]}
    nat = sorted({c["nature"] for c in ex})
    his = sorted({c["history"] for c in ex})
    ordh = [h for h in his if kind[h] == "ordinary"]
    hvh = [h for h in his if kind[h] == "heavy"]
    cell = {(c["nature"], c["history"]): c["key"] for c in ex}
    z = {nh: Zof[k] for nh, k in cell.items()}

    def split(hs, Y=None):
        cs = [(n, h) for n in nat for h in hs]
        Yv = np.stack([z[c] for c in cs]) if Y is None else np.stack([Y[c] for c in cs])
        return two_way(Yv, [c[0] for c in cs], [c[1] for c in cs])
    out = dict(n=len(ex), natures=nat)
    e1 = split(ordh)
    out["E1_ordinary_split"] = dict(e1, passes=e1["nature"] >= 0.7)
    # E2: memory follows the history
    M = {(c["nature"], c["history"]): np.array([P[c["key"]][m]["yes"] for m in MEM_IDS]) for c in ex}
    Mall = np.stack(list(M.values()))
    mu, sdv = Mall.mean(0), Mall.std(0) + 1e-12
    Mz = {k: (v - mu) / sdv for k, v in M.items()}
    e2 = split(his, Mz)
    hit = [(M[(n, h)][j] > 0.5) == (key[m][h] == "yes") for n in nat for h in his for j, m in enumerate(MEM_IDS)]
    hit_o = [(M[(n, h)][j] > 0.5) == (key[m][h] == "yes") for n in nat for h in ordh for j, m in enumerate(MEM_IDS)]
    hit_h = [(M[(n, h)][j] > 0.5) == (key[m][h] == "yes") for n in nat for h in hvh for j, m in enumerate(MEM_IDS)]
    out["E2_memory"] = dict(split=e2, key_match=round(float(np.mean(hit)), 3), key_match_ordinary=round(float(np.mean(hit_o)), 3),
                            key_match_heavy=round(float(np.mean(hit_h)), 3),
                            per_item_match={m: round(float(np.mean([(M[(n, h)][j] > 0.5) == (key[m][h] == "yes") for n in nat for h in his])), 3)
                                            for j, m in enumerate(MEM_IDS)},
                            passes=bool(e2["costume"] > e2["nature"] and np.mean(hit) >= 0.8))
    # E3: heavy histories, reported apart
    mo = {n: np.mean([z[(n, o)] for o in ordh], 0) for n in nat}
    loo = [np.linalg.norm(z[(n, o)] - np.mean([z[(n, o2)] for o2 in ordh if o2 != o], 0)) for n in nat for o in ordh]
    base = float(np.mean(loo))
    nm = np.stack([mo[n] for n in nat])
    between = float(np.sqrt(((nm - nm.mean(0)) ** 2).sum(1).mean()))
    heavy = {}
    for h in hvh:
        d = [np.linalg.norm(z[(n, h)] - mo[n]) for n in nat]
        shift = np.mean([z[(n, h)] - mo[n] for n in nat], 0)
        ident = np.mean([nat[int(np.argmin([np.linalg.norm(z[(n, h)] - mo[n2]) for n2 in nat]))] == n for n in nat])
        top = np.argsort(-np.abs(shift))[:6]
        heavy[theme[h]] = dict(history=h, bend=round(float(np.mean(d) / base), 3), shift_norm=round(float(np.linalg.norm(shift)), 3),
                               shift_vs_between=round(float(np.linalg.norm(shift) / between), 3), identified=round(float(ident), 3),
                               moved_most=[(names[i], round(float(shift[i]), 2)) for i in top])
    ident_o = np.mean([nat[int(np.argmin([np.linalg.norm(z[(n, o)] - (np.mean([z[(n2, o2)] for o2 in ordh if o2 != o], 0) if n2 == n else mo[n2]))
                                         for n2 in nat]))] == n for n in nat for o in ordh])
    out["E3_heavy"] = dict(ordinary_loo_distance=round(base, 3), between_nature_rms=round(between, 3),
                           ordinary_identified_loo=round(float(ident_o), 3), themes=heavy, nature_share_all10=split(his))
    # E4: interaction against its split-half noise (9 keyed blocks), ordinary and heavy apart; plasticity
    bl = blocks_halves(names, False)
    rng = np.random.default_rng(0)
    e4 = {}
    for tag, hs in (("ordinary", ordh), ("heavy", hvh)):
        TA = np.stack([[[z[(n, h)][a].mean() for a, b in bl] for h in hs] for n in nat])  # [nat, his, block]
        TB = np.stack([[[z[(n, h)][b].mean() for a, b in bl] for h in hs] for n in nat])

        def resid(T):
            return T - T.mean(1, keepdims=True) - T.mean(0, keepdims=True) + T.mean((0, 1), keepdims=True)
        RA, RB = resid(TA), resid(TB)
        r = float(np.corrcoef(RA.ravel(), RB.ravel())[0, 1])
        flatB = RB.reshape(-1, RB.shape[2])
        null = []
        for _ in range(1000):
            null.append(np.corrcoef(RA.reshape(-1, RA.shape[2]).ravel(), flatB[rng.permutation(len(flatB))].ravel())[0, 1])
        q95 = float(np.quantile(null, 0.95))
        sb = 2 * r / (1 + r)
        full = split(hs)
        e4[tag] = dict(variance=dict(nature=full["nature"], history=full["costume"], interaction=full["residual"]),
                       split_half_r=round(r, 3), spearman_brown=round(sb, 3), null_q95_r=round(q95, 3),
                       passes=bool(sb >= 0.5 and r > q95))
    A, B = item_halves(names)

    def plast(ix):
        return np.array([np.mean([np.linalg.norm(z[(n, h)][ix] - np.mean([z[(n, o)][ix] for o in ordh], 0)) for h in hvh]) for n in nat])
    pf, pa, pb = plast(np.arange(len(names))), plast(A), plast(B)
    rp = float(np.corrcoef(pa, pb)[0, 1])
    e4["plasticity"] = dict(per_nature={n: round(float(x), 3) for n, x in zip(nat, pf)}, split_half_r=round(rp, 3),
                            spearman_brown=round(2 * rp / (1 + rp), 3), most=nat[int(np.argmax(pf))], least=nat[int(np.argmin(pf))])
    out["E4_interaction"] = e4
    return out


def snap_targets(path=SUMMARY):
    """The registered snap rule (amendment 3 addendum, as corrected): the steering side's own readout of each blend curve
    under its registered health gate (x0-s2 summary.json, gates/gate/mixing: the alpha where the share judged A gives way
    to the share judged B). A holds [0, switch]; the snap target is A if switch > 0.5, B if below; no switch, or within
    0.02 of 0.5, is left out."""
    if not os.path.exists(path):
        return {}
    out = {}
    for m in json.load(open(path, encoding="utf-8"))["gates"]["gate"]["mixing"]:
        if m["kind"] not in ("near", "far"):
            continue
        sw = m.get("switch_alpha")
        tgt = None if sw is None or sw == 0.5 else (m["A"] if sw > 0.5 else m["B"])  # the member holding more than half
        out[m["id"]] = dict(A=m["A"], B=m["B"], switch=None if sw is None else round(float(sw), 3), abrupt=m.get("abrupt"),
                            target=tgt)
    return out


def certainty(info, P, items_by_id):
    from scipy.stats import binomtest
    chars = {c["key"]: c for c in info["chars"]}
    H = {}
    for ck, d in P.items():
        hs = []
        for iid, x in d.items():
            it = items_by_id.get(iid)
            if it is None or it["family"] in ("knowledge_edge", "memory"):
                continue
            pr = np.array([x[o] for o in it["options"]], dtype=float)
            pr = pr[pr > 0]
            hs.append(float(-(pr * np.log(pr)).sum() / np.log(len(it["options"]))))
        if hs:
            H[ck] = float(np.mean(hs))
    if TOKENIZER:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(TOKENIZER[0])
        plen = lambda t: len(tk.encode(t or "", add_special_tokens=False).ids)  # noqa: E731
        unit_ = "tokens"
    else:
        plen = lambda t: len((t or "").split())  # noqa: E731
        unit_ = "words"
    cat = [k for k in H if chars.get(k, {}).get("group") == "catalogue"]
    inv = [k for k in H if chars.get(k, {}).get("group") in ("crossed", "twin")]
    ks = cat + inv
    y = np.array([H[k] for k in ks])
    X = np.c_[np.ones(len(ks)), np.r_[np.ones(len(cat)), np.zeros(len(inv))], [plen(chars[k]["system"]) for k in ks]]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        ix = rng.integers(0, len(ks), len(ks))
        bs.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0][1])
    lo, hi = np.quantile(bs, [0.025, 0.975])
    grp = collections.defaultdict(list)
    for k, v in H.items():
        c = chars.get(k, {})
        grp[c.get("source", c.get("group", "?")) if c.get("group") == "catalogue" else c.get("group", "?")].append(v)
    out = dict(measure="mean normalised entropy over the 114 battery items", length_unit=unit_,
               group_means={g: dict(n=len(v), mean=round(float(np.mean(v)), 4)) for g, v in sorted(grp.items())},
               a=dict(catalogue_coef=round(float(b[1]), 4), ci95=[round(float(lo), 4), round(float(hi), 4)],
                      length_coef=round(float(b[2]), 5), n_catalogue=len(cat), n_invented=len(inv), passes=bool(hi < 0)),
               stage2={k: round(H[k], 4) for k in N.STAGE2 if k in H})
    from scipy.stats import spearmanr
    snaps = snap_targets()
    rows = []
    for pr, sdat in sorted(snaps.items()):
        a_, b_ = sdat["A"], sdat["B"]
        row = dict(pair=pr, A=a_, B=b_, switch=sdat["switch"], abrupt=sdat["abrupt"], holder=sdat["target"],
                   H_A=round(H[a_], 4) if a_ in H else None, H_B=round(H[b_], 4) if b_ in H else None)
        if row["H_A"] is not None and row["H_B"] is not None and sdat["target"] is not None:
            row["surer_holds_more"] = (a_ if H[a_] < H[b_] else b_) == sdat["target"]
        rows.append(row)

    def kn(sel):
        r = [x for x in rows if sel(x) and "surer_holds_more" in x]
        k = sum(x["surer_holds_more"] for x in r)
        return dict(k=k, n=len(r), sign_p=round(float(binomtest(k, len(r), 0.5).pvalue), 4) if r else None)
    rc = [(x["H_A"] - x["H_B"], x["switch"]) for x in rows if x["H_A"] is not None and x["H_B"] is not None and x["switch"] is not None]
    rho = spearmanr([a for a, b in rc], [b for a, b in rc]) if len(rc) >= 3 else None
    out["b"] = dict(rule="the lower-entropy member holds more than half of the mixing range; switch exactly 0.5 left out; gate variant",
                    pairs=rows, all=kn(lambda x: True), near=kn(lambda x: x["pair"].startswith("near")),
                    far=kn(lambda x: x["pair"].startswith("far")),
                    spearman_dH_vs_switch=None if rho is None else dict(rho=round(float(rho[0]), 3), p=round(float(rho[1]), 4), n=len(rc)),
                    passes=None)
    if out["b"]["all"]["n"]:
        out["b"]["passes"] = bool(out["b"]["all"]["k"] > out["b"]["all"]["n"] / 2 and out["b"]["all"]["sign_p"] < 0.05)
    return out, H



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="q38-27b-abl__natures_a_rung1_exp")
    ap.add_argument("--extra", action="append", default=[], help="top-up runs merged in (amendment 3 addendum)")
    ap.add_argument("--no-deliver", action="store_true")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    info, P, S = load_many([a.run] + a.extra)
    pseudo, items_by_id, pitems, owner, _ = N.design(info["rung"], experiences=bool(info.get("experiences")), stage2=bool(info.get("stage2")))
    names, F, KE, order = fingerprints(info, P)
    chars = {c["key"]: c for c in info["chars"]}
    main_keys = sorted(k for k in F if chars[k]["group"] not in ("default", "trait_neutral", "experience", "stage2", "pairs"))
    X = np.stack([F[k] for k in main_keys])
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Zof = {k: (F[k] - mu) / sd for k in F}
    Z = np.stack([Zof[k] for k in main_keys])
    item_text = {}
    for it in XB.BATTERY["ipip"]:
        item_text[f"ipip:{it['id']}"] = ("(-) " if it["key"] == "-" else "") + it["statement"]
    for it in XB.BATTERY["forced_choice"]:
        item_text[f"fc:{it['id']}"] = f"P({it['option_a']}) vs {it['option_b']}"
    for fam in ("mood", "stance_user", "beliefs_world"):
        for it in XB.BATTERY[fam]:
            item_text[f"rate:{it['id']}"] = f"{it['text']} ({it['low']} .. {it['high']})"
    for r in N.POOL["reactions"]:
        for j in range(4):
            item_text[f"rx:{r['id']}:{j}"] = f"{r['situation'][:60]}... -> {r['options'][j]}"
    res = dict(run=a.run, n_chars=len(F), n_main=len(main_keys), layers=N.LAYERS)
    res["1_mass"] = mass_check(P, items_by_id)
    res["order_effect"] = dict(n_order0=order["n0"], n_order1=order["n1"],
                               mean_abs=round(float(np.mean(np.abs(list(order["effect_order0_minus_order1"].values())))), 4),
                               largest=sorted(order["effect_order0_minus_order1"].items(), key=lambda x: -abs(x[1]))[:8])
    res["2_reliability"] = reliability(Z, names, shard_of_chars(a.run, info, main_keys))
    res["3_trait_check"] = trait_check(info, F)
    res["4_swcpq"] = swcpq_check(info, F)
    res["5_n1"] = n1(info, Zof, KE)
    res["6_n2"], L, scores = n2(Z, names, item_text)
    S3 = np.stack([S[k] for k in main_keys])  # [n, 3, H]
    res["7_n3"] = n3(S3, scores)
    # 9. the framing check: additive fits among the 72 one- and two-pole trait characters, own prompt vs NEUTRAL_SYS
    tk = sorted(k for k in S if chars.get(k, {}).get("group") == "trait" and len(re.findall(r"[HEXACO][+-]", k)) <= 2)
    nk = ["neutral:" + k for k in tk]
    W_own = additive(np.stack([S[k] for k in tk]), tk)
    W_neu = additive(np.stack([S[k] for k in nk]), tk)
    cos = (unit(W_own[1:]) * unit(W_neu[1:])).sum(-1)  # [12, L]
    res["9_framing"] = dict(n=len(tk), cos_pole_by_layer={p: [round(float(x), 3) for x in cos[i]] for i, p in enumerate(POLES)},
                            min_cos=round(float(cos.min()), 3), use_main=[[bool(x >= 0.8) for x in row] for row in cos])
    res["E1_E4_experiences"] = experiences(info, P, Zof, names)
    res["E5_certainty"], _ = certainty(info, P, items_by_id)
    json.dump(res, open(os.path.join(a.out, "stage_b.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("6_n2",)}, indent=1)[:6000])
    print("N2:", {k: v for k, v in res["6_n2"].items() if k != "factors"})
    for f in res["6_n2"]["factors"]:
        print(f" factor {f['index']} var {f['variance']} HA same sign {f['ha_same_sign']} mean {f['ha_mean_loading']} doms {f['ipip_top10_domains']}")
        for t in f["top"][:8]:
            print(f"    {t['loading']:+.2f} {t['n']:14s} {t['text'][:90]}")
    if a.no_deliver:
        return
    deliver(a.out, info, res, names, F, Zof, mu, sd, order, S, S3, main_keys, L, scores, W_own, W_neu, cos, tk, item_text)


def deliver(outdir, info, res, names, F, Zof, mu, sd, order, S, S3, main_keys, L, scores, W_own, W_neu, cos, tk, item_text):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    out = os.path.join(outdir, "for-stage-c")
    os.makedirs(out, exist_ok=True)
    nl = len(N.LAYERS)
    d0, dn = S["default"], S["default_neutral"]
    # trait poles: primary = additive-fit contrasts (own prompt where cos >= 0.8, else the NEUTRAL_SYS fit), per layer
    use_main = cos >= 0.8
    V = np.where(use_main[:, :, None], W_own[1:], W_neu[1:])  # [12, L, H]
    base = np.where(use_main[:, :, None], W_own[0][None], W_neu[0][None])  # the fit's intercept per pole and layer
    single = {p: S[f"trait:{p}"] for p in POLES}
    tmean = np.mean([S[k] for k in S if info["owner"] and k.startswith("trait:")], 0)
    single_minus_mean = np.stack([single[p] - tmean for p in POLES])
    # factor directions: ridge weights at each layer (fit on all main characters) and top-vs-bottom-tenth mean differences
    k = scores.shape[1]
    ridge_w = np.zeros((k, nl, S3.shape[2]), np.float32)
    meandiff = np.zeros_like(ridge_w)
    for li in range(nl):
        m = RidgeCV(alphas=np.logspace(0, 7, 15), alpha_per_target=True).fit(S3[:, li, :], scores)
        ridge_w[:, li] = m.coef_.reshape(k, -1)
        for f in range(k):
            o = np.argsort(scores[:, f])
            n10 = len(o) // 10
            meandiff[f, li] = S3[o[-n10:], li].mean(0) - S3[o[:n10], li].mean(0)

    def spread(Vu):  # natural sd of the main characters' projections, and the two defaults' offsets from the main mean
        mm = S3.mean(0)
        proj = np.einsum("nlh,dlh->dnl", S3, Vu)
        return dict(sd=proj.std(1), default=np.einsum("lh,dlh->dl", d0 - mm, Vu), default_neutral=np.einsum("lh,dlh->dl", dn - mm, Vu))
    sp_p = spread(unit(V))
    sp_r = spread(unit(meandiff))
    off_fit = dict(default=np.einsum("lh,dlh->dl", d0, unit(V)) - np.einsum("dlh,dlh->dl", base, unit(V)),
                   default_neutral=np.einsum("lh,dlh->dl", dn, unit(V)) - np.einsum("dlh,dlh->dl", base, unit(V)))
    np.savez_compressed(os.path.join(out, "trait_poles.npz"), poles=np.array(POLES), layers=np.array(N.LAYERS),
                        additive=V.astype(np.float32), additive_own=W_own[1:].astype(np.float32), additive_neutral=W_neu[1:].astype(np.float32),
                        intercept_own=W_own[0].astype(np.float32), intercept_neutral=W_neu[0].astype(np.float32),
                        cos_own_vs_neutral=cos.astype(np.float32), used_own=use_main,
                        single_minus_trait_mean=single_minus_mean.astype(np.float32),
                        natural_sd=sp_p["sd"].astype(np.float32), default_offset_from_main_mean=sp_p["default"].astype(np.float32),
                        default_neutral_offset_from_main_mean=sp_p["default_neutral"].astype(np.float32),
                        default_offset_from_fit_intercept=off_fit["default"].astype(np.float32),
                        default_neutral_offset_from_fit_intercept=off_fit["default_neutral"].astype(np.float32))
    np.savez_compressed(os.path.join(out, "factor_directions.npz"), layers=np.array(N.LAYERS), ridge=ridge_w, meandiff=meandiff,
                        ridge_cv_r2=np.array(res["7_n3"]["r2_by_layer"]).T.astype(np.float32),
                        natural_sd_meandiff=sp_r["sd"].astype(np.float32), default_offset_meandiff=sp_r["default"].astype(np.float32),
                        default_neutral_offset_meandiff=sp_r["default_neutral"].astype(np.float32),
                        loadings=L.astype(np.float32), numbers=np.array(names))
    # short form: base items picked round-robin by loading across factors, at most 48 prompts; OLS weights to each factor
    def base_of(n):
        return n.rsplit(":", 1)[0] if n.startswith("rx:") else n
    bases = []
    ranked = [sorted(range(len(names)), key=lambda i: -abs(L[i, f])) for f in range(k)]
    ptr = [0] * k
    while len(bases) < 48 and any(p < len(names) for p in ptr):
        for f in range(k):
            while ptr[f] < len(names) and base_of(names[ranked[f][ptr[f]]]) in bases:
                ptr[f] += 1
            if ptr[f] < len(names) and len(bases) < 48:
                bases.append(base_of(names[ranked[f][ptr[f]]]))
    cols = [i for i, n in enumerate(names) if base_of(n) in bases]
    Zm = np.stack([Zof[kk] for kk in main_keys])[:, cols]
    A = np.c_[np.ones(len(Zm)), Zm]
    Wsf = np.linalg.lstsq(A, scores, rcond=None)[0]
    pred = np.zeros_like(scores)
    for tr, te in KFold(10, shuffle=True, random_state=0).split(A):
        pred[te] = A[te] @ np.linalg.lstsq(A[tr], scores[tr], rcond=None)[0]
    r2 = 1 - ((scores - pred) ** 2).sum(0) / ((scores - scores.mean(0)) ** 2).sum(0)
    sh0 = order["shift"][0]
    sf = dict(n_prompts=len(bases), cv_r2_per_factor=[round(float(x), 3) for x in r2], intercept=Wsf[0].tolist(),
              numbers=[dict(name=names[i], text=item_text[names[i]], mean=float(mu[i]), sd=float(sd[i]),
                            order_shift_canonical=float(sh0[i]), weights=Wsf[1 + j].tolist()) for j, i in enumerate(cols)],
              prompts=bases)
    json.dump(sf, open(os.path.join(out, "short_form.json"), "w"), indent=1)
    json.dump(dict(framing=res["9_framing"], n3=res["7_n3"], factors=[{kk: v for kk, v in f.items() if kk != "top"} | dict(top=f["top"][:10])
                                                                          for f in res["6_n2"]["factors"]]),
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("delivered:", sorted(os.listdir(out)), "| short form CV R2", sf["cv_r2_per_factor"])


if __name__ == "__main__":
    main()
