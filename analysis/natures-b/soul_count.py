"""The first count of souls (pre-registered in soul-count-PREREG.md, commit 577c9a9). CPU only, from stage A's run.

    python analysis/natures-b/soul_count.py  -> soul_count.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage_b as B  # noqa: E402

RUN = "q38-27b-abl__natures_a_rung1_exp"


def fano_bits(acc, K):
    pe = 1 - acc
    if pe <= 0:
        return float(np.log2(K))
    hb = -pe * np.log2(pe) - (1 - pe) * np.log2(1 - pe) if pe < 1 else 0.0
    return float(max(0.0, np.log2(K) - hb - pe * np.log2(K - 1)))


def plugin_mi(conf):
    p = conf / conf.sum()
    pr, pc = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    m = p > 0
    return float((p[m] * np.log2(p[m] / (pr @ pc)[m])).sum())


def identify(Y, cols=None):
    """Y: [K natures, C conditions, d]. Leave one condition out: nearest centroid of the other conditions."""
    if cols is not None:
        Y = Y[:, :, cols]
    K, C, _ = Y.shape
    conf = np.zeros((K, K))
    for c in range(C):
        cent = (Y.sum(1) - Y[:, c]) / (C - 1)
        d = ((Y[:, c][:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        for n, pred in enumerate(d.argmin(1)):
            conf[n, pred] += 1
    acc = float(np.trace(conf) / conf.sum())
    return dict(accuracy=round(acc, 4), fano_bits=round(fano_bits(acc, K), 3), plugin_bits=round(plugin_mi(conf), 3), ceiling_bits=round(float(np.log2(K)), 3))


def capacity(Y):
    """Y: [K natures, C costumes, d dims]. Per-dimension sum of 1/2 log2(1 + S/N), and the joint 1/2 log2 det(I + N^-1 S)."""
    K, C, d = Y.shape
    mean_n = Y.mean(1)
    within = Y - mean_n[:, None, :]
    Wc = np.einsum("kcd,kce->de", within, within) / (K * (C - 1))
    Sc = np.cov(mean_n, rowvar=False).reshape(d, d) - Wc / C
    s_diag, n_diag = np.diag(Sc), np.diag(Wc)
    per = 0.5 * np.log2(1 + np.clip(s_diag, 0, None) / n_diag)
    w, V = np.linalg.eigh(Wc)
    Wih = V @ np.diag(1 / np.sqrt(np.clip(w, 1e-12, None))) @ V.T
    ev = np.linalg.eigvalsh(Wih @ Sc @ Wih)
    joint = 0.5 * np.log2(1 + np.clip(ev, 0, None)).sum()
    return float(per.sum()), float(joint), per


def boot(Y, draws=1000, seed=0):
    rng = np.random.default_rng(seed)
    K, C, _ = Y.shape
    out = []
    for _ in range(draws):
        a, b = capacity(Y[rng.integers(0, K, K)][:, rng.integers(0, C, C)])[:2]
        out.append((a, b))
    out = np.array(out)
    return [[round(float(x), 2) for x in np.quantile(out[:, j], [0.025, 0.975])] for j in (0, 1)]


def main():
    info, P, S = B.load_many([RUN])
    names, F, KE, order = B.fingerprints(info, P)
    chars = {c["key"]: c for c in info["chars"]}
    main_keys = sorted(k for k in F if chars[k]["group"] not in ("default", "trait_neutral", "experience", "stage2", "pairs"))
    X = np.stack([F[k] for k in main_keys])
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Zof = {k: (F[k] - mu) / sd for k in F}
    Zm = np.stack([Zof[k] for k in main_keys])
    # crossed set as [nature, costume, 204]
    cr = [c for c in info["chars"] if c["group"] == "crossed"]
    nats, coss = sorted({c["nature"] for c in cr}), sorted({c["costume"] for c in cr})
    Yc = np.zeros((len(nats), len(coss), len(names)))
    for c in cr:
        Yc[nats.index(c["nature"]), coss.index(c["costume"])] = Zof[c["key"]]
    ex = [c for c in info["chars"] if c["group"] == "experience"]
    en, eh = sorted({c["nature"] for c in ex}), sorted({c["history"] for c in ex})
    Ye = np.zeros((len(en), len(eh), len(names)))
    for c in ex:
        Ye[en.index(c["nature"]), eh.index(c["history"])] = Zof[c["key"]]
    kind = {c["history"]: c["kind"] for c in ex}
    ordi = [i for i, h in enumerate(eh) if kind[h] == "ordinary"]
    hvi = [i for i, h in enumerate(eh) if kind[h] == "heavy"]
    res = dict(run=RUN, prereg="soul-count-PREREG.md (577c9a9)")
    # 1. identification
    hits = 0
    for i in hvi:
        cent = Ye[:, ordi].mean(1)
        d = ((Ye[:, i][:, None, :] - cent[None]) ** 2).sum(-1)
        hits += int((d.argmin(1) == np.arange(len(en))).sum())
    acc_h = hits / (len(en) * len(hvi))
    res["1_identification"] = dict(crossed_40x15=identify(Yc), experiences_20x10=identify(Ye),
                                   experiences_heavy_vs_ordinary_centroids=dict(accuracy=round(acc_h, 4), fano_bits=round(fano_bits(acc_h, 20), 3)))
    # 2. capacity: the 5 replicated factors and the 20 components above the null (both fitted on the main set)
    item_text = {n: n for n in names}
    n2, L, _ = B.n2(Zm, names, item_text)
    proj_f = L @ np.linalg.inv(L.T @ L)
    lam, V = np.linalg.eigh(np.corrcoef(Zm, rowvar=False))
    V = V[:, ::-1]
    k_null = n2["k_above_null"]
    cap = {}
    for tag, W in (("factors_5", proj_f), (f"components_{k_null}", V[:, :k_null])):
        Y = Yc @ W
        per_sum, joint, per = capacity(Y)
        ci = boot(Y)
        cap[tag] = dict(per_dimension_sum_bits=round(per_sum, 2), per_dimension_ci95=ci[0], joint_bits=round(joint, 2), joint_ci95=ci[1],
                        per_dimension=[round(float(x), 3) for x in per], souls_per_dimension_sum=round(2 ** per_sum),
                        souls_joint=round(2 ** joint))
    res["2_capacity"] = cap
    # 3. growth with items: random base-item subsets (20 draws), the short form, all 114
    base = []
    for n in names:
        b = n.rsplit(":", 1)[0] if n.startswith("rx:") else n
        if b not in base:
            base.append(b)
    cols_of = {b: [i for i, n in enumerate(names) if (n.rsplit(":", 1)[0] if n.startswith("rx:") else n) == b] for b in base}
    rng = np.random.default_rng(0)
    grow = {}

    def cap_subset(cols):
        Zs = Zm[:, cols]
        lam_s, V_s = np.linalg.eigh(np.corrcoef(Zs, rowvar=False))
        k = min(20, len(cols))
        return capacity(Yc[:, :, cols] @ V_s[:, ::-1][:, :k])[1]
    for size in (12, 24, 48):
        acc, fb, cj = [], [], []
        for _ in range(20):
            pick = rng.choice(len(base), size, replace=False)
            cols = sorted(i for j in pick for i in cols_of[base[j]])
            r = identify(Yc, cols)
            acc.append(r["accuracy"])
            fb.append(r["fano_bits"])
            cj.append(cap_subset(cols))
        grow[f"random_{size}"] = dict(accuracy_mean=round(float(np.mean(acc)), 4), accuracy_range=[round(min(acc), 3), round(max(acc), 3)],
                                      fano_bits_mean=round(float(np.mean(fb)), 3), joint_capacity_bits_mean=round(float(np.mean(cj)), 2))
    sf = json.load(open(os.path.join(HERE, "for-stage-c", "short_form.json")))["prompts"]
    cols = sorted(i for b in sf for i in cols_of[b])
    r = identify(Yc, cols)
    grow["short_form_48"] = dict(r, joint_capacity_bits=round(cap_subset(cols), 2))
    r = identify(Yc)
    grow["all_114"] = dict(r, joint_capacity_bits=round(cap_subset(list(range(len(names)))), 2))
    res["3_growth_with_items"] = grow
    json.dump(res, open(os.path.join(HERE, "soul_count.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
