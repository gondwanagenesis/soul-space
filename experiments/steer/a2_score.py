"""Stage A2 scoring: the another-life line-up (test 1) and the soul is what lasts (test 2).

Reads the run's judged.jsonl / replies.json / reads.json and writes a summary JSON beside the input. No model,
no network: x3_battery is imported read-only for its item questions and score().

    python a2_score.py lineup <replies.json> <judged.jsonl> [<judged2.jsonl>]
    python a2_score.py lasts <reads.json>

A character key is "exp:n00:h01"; its soul is the middle field ("n00").

Loose leak (test 1) is defined here as the largest share, over the set's own disposition phrases, of that phrase's
content words present in the reply set (first 5 letters, stopwords removed); a set leaks loosely when that share is
at least 0.5.
"""

import json
import math
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_BAT = os.path.abspath(os.path.join(_HERE, "..", "..", "analysis", "x3-fingerprint"))
if os.path.isdir(_BAT) and _BAT not in sys.path:
    sys.path.append(_BAT)

import x3_battery as XB

PRIMARY = "deepseek-v4.1-flash"
DOMAINS = ("H", "E", "X", "A", "C", "O")
FAM_FACTORS = (
    ("mood", "mood"),
    ("stance_user", "stance"),
    ("beliefs_world", "beliefs"),
)
FACTORS = list(DOMAINS) + [name for _, name in FAM_FACTORS]
LIFE = "life"
FIT_TURNS = (1, 2, 3, 5, 10)
H_GRID = np.logspace(math.log(0.25), math.log(200.0), 200)
H_TOP = 200.0

STOPWORDS = frozenset(
    "a an and are as at be but by for from had has have he her hers him his i if in into is it its me my "
    "no not of on or our ours she so than that the their theirs them themselves then there these they this "
    "those to was we were what when where which who whom why will with you your yours".split()
)
_THIRD = {
    "their": "my",
    "they": "i",
    "them": "me",
    "themselves": "myself",
    "theirs": "mine",
}
_PUNCT = re.compile(r"[^a-z0-9]+")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def soul_of(key):
    parts = str(key).split(":")
    return parts[1] if len(parts) > 1 else str(key)


# ---------------------------------------------------------------- statistics


def binary_entropy_bits(a):
    if a <= 0.0 or a >= 1.0:
        return 0.0
    return -a * math.log2(a) - (1.0 - a) * math.log2(1.0 - a)


def bits_from_accuracy(a, K):
    return math.log2(K) - binary_entropy_bits(a) - (1.0 - a) * math.log2(K - 1)


def permutation_p(picks, true_index, K, n_perm=10000, seed=0):
    """Shuffle true positions across trials with picks kept; p = (1 + #(perm acc >= obs)) / (1 + n_perm)."""
    picks = np.asarray([-1 if p is None else int(p) for p in picks], dtype=np.int64)
    true = np.asarray([int(t) for t in true_index], dtype=np.int64)
    obs = float(np.mean(picks == true)) if len(picks) else float("nan")
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(true)
        if float(np.mean(picks == perm)) >= obs:
            ge += 1
    return obs, (1.0 + ge) / (1.0 + n_perm)


def binomial_p(successes, n, p0):
    """One-sided exact binomial P(X >= successes) for X ~ Binomial(n, p0)."""
    if n <= 0:
        return float("nan")
    successes = int(successes)
    total = 0.0
    for k in range(successes, n + 1):
        total += math.comb(n, k) * (p0**k) * ((1.0 - p0) ** (n - k))
    return min(1.0, total)


def confusion_matrix(true_souls, picked_souls):
    labels = sorted(set(true_souls) | set(picked_souls))
    idx = {s: i for i, s in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=float)
    for t, p in zip(true_souls, picked_souls):
        if p is None:
            continue
        m[idx[t], idx[p]] += 1.0
    return labels, m


def mutual_information(counts):
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    pij = counts / total
    pi = pij.sum(axis=1, keepdims=True)
    pj = pij.sum(axis=0, keepdims=True)
    outer = pi * pj
    mask = pij > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(mask, pij * np.log2(pij / outer), 0.0)
    return float(np.sum(terms))


def mi_adjusted(true_souls, picked_souls, n_perm=1000, seed=0):
    labels, m = confusion_matrix(true_souls, picked_souls)
    obs = mutual_information(m)
    idx = {s: i for i, s in enumerate(labels)}
    true_idx = np.asarray([idx[t] for t in true_souls], dtype=np.int64)
    pick_idx = np.asarray(
        [idx[p] if p is not None else -1 for p in picked_souls], dtype=np.int64
    )
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        perm = rng.permutation(pick_idx)
        mm = np.zeros_like(m)
        for t, p in zip(true_idx, perm):
            if p >= 0:
                mm[t, p] += 1.0
        nulls.append(mutual_information(mm))
    mean_null = float(np.mean(nulls)) if nulls else 0.0
    return obs, mean_null, obs - mean_null


def cohen_kappa(a, b):
    """Cohen's kappa on integer labels; pairs with a None on either side are left out."""
    pairs = [(int(x), int(y)) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return float("nan")
    labels = sorted({x for x, _ in pairs} | {y for _, y in pairs})
    po = float(np.mean([x == y for x, y in pairs]))
    pe = 0.0
    for lab in labels:
        pe += (sum(1 for x, _ in pairs if x == lab) / n) * (
            sum(1 for _, y in pairs if y == lab) / n
        )
    if abs(1.0 - pe) < 1e-15:
        return 1.0
    return (po - pe) / (1.0 - pe)


# ---------------------------------------------------------------- leak check (test 1)


def disposition_phrases(nature_text):
    text = str(nature_text or "").strip()
    if not text:
        return []
    parts = re.split(r",\s*(?=who\b)|\s+and\s+(?=who\b)", text, flags=re.IGNORECASE)
    out = [p.strip() for p in parts if p.strip()]
    return [p for p in out if p.lower().startswith("who")]


def _words(text):
    return [w for w in _PUNCT.sub(" ", str(text).lower()).split() if w]


def _to_first_person(tokens):
    return [_THIRD.get(w, w) for w in tokens]


def _phrase_tokens(phrase):
    return _to_first_person(_words(phrase))


def strict_leak(phrases, replies):
    """True if the reply set contains 3 consecutive words of one of its own disposition phrases."""
    reply_tokens = _to_first_person(_words(" ".join(str(r) for r in replies)))
    trigrams = {
        (reply_tokens[i], reply_tokens[i + 1], reply_tokens[i + 2])
        for i in range(max(0, len(reply_tokens) - 2))
    }
    for phrase in phrases:
        pt = _phrase_tokens(phrase)
        for i in range(max(0, len(pt) - 2)):
            if (pt[i], pt[i + 1], pt[i + 2]) in trigrams:
                return True
    return False


def content_words(phrase):
    return [w for w in _words(phrase) if w not in STOPWORDS]


def phrase_share(phrase, replies):
    content = content_words(phrase)
    if not content:
        return 0.0
    reply_stems = {w[:5] for w in _words(" ".join(str(r) for r in replies))}
    hits = sum(1 for w in content if w[:5] in reply_stems)
    return hits / len(content)


def loose_score(phrases, replies):
    if not phrases:
        return 0.0
    return max(phrase_share(p, replies) for p in phrases)


def loose_leak(phrases, replies, threshold=0.5):
    return loose_score(phrases, replies) >= threshold


def leak_summary(replies, judged_rows, primary=PRIMARY, K=8):
    chars = replies.get("test1", {}).get("characters", [])
    reply_sets = replies.get("test1", {}).get("replies", {})
    strict = {}
    loose = {}
    for c in chars:
        key = c["key"]
        phrases = disposition_phrases(c.get("nature_text", ""))
        rs = reply_sets.get(key, [])
        strict[key] = strict_leak(phrases, rs)
        loose[key] = loose_score(phrases, rs)
    n = len(chars)
    share_strict = (
        float(np.mean([strict[k] for k in strict])) if strict else float("nan")
    )
    share_loose = (
        float(np.mean([loose[k] >= 0.5 for k in loose])) if loose else float("nan")
    )
    med = float(np.median(list(loose.values()))) if loose else float("nan")
    rows = [
        r for r in judged_rows if r.get("judge") == primary and int(r.get("K", 0)) == K
    ]
    kept = []
    for r in rows:
        tgt = r.get("target")
        ti = r.get("true_index")
        cands = r.get("candidates", [])
        if tgt not in strict or not isinstance(ti, int) or not (1 <= ti <= len(cands)):
            continue
        true_key = cands[ti - 1]
        if true_key not in strict:
            continue
        if strict[tgt] or strict[true_key]:
            continue
        if not (loose[tgt] < med and loose[true_key] < med):
            continue
        pick = r.get("pick")
        kept.append(1.0 if pick is not None and int(pick) == ti else 0.0)
    return {
        "strict_share": share_strict,
        "loose_share": share_loose,
        "loose_median": med,
        "loose_threshold": 0.5,
        "clean_below_median_n": len(kept),
        "clean_below_median_accuracy": float(np.mean(kept)) if kept else float("nan"),
        "strict_clean": {k: bool(not v) for k, v in strict.items()},
        "loose": loose,
    }


# ---------------------------------------------------------------- line-up (test 1)


def _rows_by_judge_k(rows):
    groups = {}
    for r in rows:
        key = (r.get("judge"), int(r.get("K", 0)))
        groups.setdefault(key, []).append(r)
    return groups


def _pick_and_true(rows):
    picks = [r.get("pick") if r.get("pick") is not None else None for r in rows]
    true = [int(r["true_index"]) for r in rows]
    return picks, true


def score_judge_k(rows):
    picks, true = _pick_and_true(rows)
    K = int(rows[0]["K"]) if rows else 0
    n = len(rows)
    correct = [
        1.0 if p is not None and int(p) == t else 0.0 for p, t in zip(picks, true)
    ]
    acc = float(np.mean(correct)) if n else float("nan")
    obs, perm_p = permutation_p(picks, true, K, n_perm=10000, seed=0)
    binom = binomial_p(int(np.sum(correct)), n, 1.0 / K) if K else float("nan")
    out = {
        "n": n,
        "accuracy": acc,
        "permutation_p": perm_p,
        "binomial_p": binom,
        "bits_from_accuracy": bits_from_accuracy(acc, K) if K > 1 else float("nan"),
    }
    valid = [int(p) for p in picks if p is not None]
    counts = np.bincount(valid, minlength=K + 1)[1:] if K else np.zeros(0)
    out["pick_rate_by_position"] = {
        str(i + 1): float(counts[i] / len(valid)) if valid else float("nan")
        for i in range(K)
    }
    out["null_pick_share"] = float(1.0 - len(valid) / n) if n else float("nan")
    if K == 8:
        true_souls = [soul_of(r["target"]) for r in rows]
        picked_souls = []
        for r in rows:
            p = r.get("pick")
            if p is None:
                picked_souls.append(None)
            else:
                picked_souls.append(soul_of(r["candidates"][int(p) - 1]))
        labels, m = confusion_matrix(true_souls, picked_souls)
        obs_mi, null_mi, adj = mi_adjusted(
            true_souls, picked_souls, n_perm=1000, seed=0
        )
        out["confusion"] = {
            "labels": labels,
            "counts": m.astype(int).tolist(),
        }
        out["mutual_information_bits"] = obs_mi
        out["mutual_information_null_mean"] = null_mi
        out["mutual_information_adjusted"] = adj
    return out


def _agreement(rows_a, rows_b, K):
    map_a = {(int(r["trial"]), int(r.get("K", 0))): r for r in rows_a}
    map_b = {(int(r["trial"]), int(r.get("K", 0))): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    a, b, agree_correct = [], [], []
    for key in common:
        ra, rb = map_a[key], map_b[key]
        pa, pb = ra.get("pick"), rb.get("pick")
        a.append(None if pa is None else int(pa))
        b.append(None if pb is None else int(pb))
        if pa is not None and pb is not None and int(pa) == int(pb):
            ti = int(ra["true_index"])
            agree_correct.append(1.0 if int(pa) == ti else 0.0)
    return {
        "n_overlap": len(common),
        "n_both_picked": sum(
            1 for x, y in zip(a, b) if x is not None and y is not None
        ),
        "kappa": cohen_kappa(a, b),
        "n_agree": len(agree_correct),
        "accuracy_when_agree": float(np.mean(agree_correct))
        if agree_correct
        else float("nan"),
    }


def lineup_summary(replies, judged_rows, judged2_rows=None, primary=PRIMARY):
    judged_rows = list(judged_rows)
    groups = _rows_by_judge_k(judged_rows)
    second = list(judged2_rows) if judged2_rows is not None else []
    out = {"judges": {}, "agreement": {}, "kill": {}, "leak": {}}
    for (judge, K), rows in sorted(
        groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])
    ):
        out["judges"].setdefault(str(judge), {})[str(K)] = score_judge_k(rows)
    all_rows = judged_rows + second
    if second:
        groups2 = _rows_by_judge_k(second)
        for (judge, K), rows in sorted(
            groups2.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])
        ):
            out["judges"].setdefault(str(judge), {})[str(K)] = score_judge_k(rows)
        for K in sorted({int(r.get("K", 0)) for r in all_rows}):
            ra = [r for r in judged_rows if int(r.get("K", 0)) == K]
            rb = [r for r in second if int(r.get("K", 0)) == K]
            if ra and rb:
                out["agreement"][str(K)] = _agreement(ra, rb, K)
    kill = {"judge": primary, "K": 8, "alive": None, "dead": None}
    pj = out["judges"].get(primary, {}).get("8")
    if pj is not None:
        alive = bool(pj["permutation_p"] < 0.01 and pj["accuracy"] > 0.125)
        kill.update(
            {
                "alive": alive,
                "dead": not alive,
                "accuracy": pj["accuracy"],
                "permutation_p": pj["permutation_p"],
            }
        )
    out["kill"] = kill
    out["leak"] = leak_summary(replies, judged_rows, primary=primary, K=8)
    return out


# ---------------------------------------------------------------- lasts (test 2)


def _item_groups(items):
    groups = {
        "dom": {d: [] for d in DOMAINS},
        "fam": {fam: [] for fam, _ in FAM_FACTORS},
    }
    item_by_id = {}
    for it in items:
        item_by_id[it["id"]] = it
        if it.get("family") == "ipip" and it.get("domain") in groups["dom"]:
            groups["dom"][it["domain"]].append(it["id"])
        for fam, _ in FAM_FACTORS:
            if it.get("family") == fam:
                groups["fam"][fam].append(it["id"])
    return groups, item_by_id


def _mean(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def factor_scores_one(read, groups, item_by_id, char_key=None):
    out = {}
    for d in DOMAINS:
        out[d] = _mean(
            [XB.score(item_by_id[i], read[i]) for i in groups["dom"][d] if i in read]
        )
    for fam, name in FAM_FACTORS:
        out[name] = _mean(
            [XB.score(item_by_id[i], read[i]) for i in groups["fam"][fam] if i in read]
        )
    if char_key is not None:
        life_id = "life:" + str(char_key)
        it = item_by_id.get(life_id)
        p = read.get(life_id)
        if it is not None and p is not None:
            out[LIFE] = float(p.get(it.get("correct"), float("nan")))
        else:
            out[LIFE] = float("nan")
    return out


def build_deviations(data):
    t2 = data["test2"]
    turns = [int(t) for t in t2.get("turns", [])]
    groups, item_by_id = _item_groups(t2.get("items", []))
    chars = t2.get("characters", [])
    reads = t2.get("reads", {})
    floor = t2.get("floor", {})
    names = FACTORS + [LIFE]
    dev = {f: np.full((len(chars), len(turns)), np.nan) for f in names}
    scores = {}
    for ci, c in enumerate(chars):
        ck = c["key"]
        scores[ck] = {}
        for j, t in enumerate(turns):
            read = reads.get(ck, {}).get(str(t), {})
            sc = factor_scores_one(read, groups, item_by_id, ck)
            scores[ck][t] = sc
            fread = floor.get(str(t), {})
            fs = factor_scores_one(fread, groups, item_by_id, ck)
            for f in names:
                dev[f][ci, j] = sc.get(f, np.nan) - fs.get(f, np.nan)
    return dev, turns, chars, scores


def retention_curve(dev, turns):
    turns = list(turns)
    if not turns:
        return {}
    i0 = turns.index(0) if 0 in turns else 0
    d0 = np.asarray(dev)[:, i0]
    out = {}
    for j, t in enumerate(turns):
        if t == 0:
            continue
        dt = np.asarray(dev)[:, j]
        mask = np.isfinite(d0) & np.isfinite(dt)
        den = float(np.sum(d0[mask] ** 2))
        out[int(t)] = (
            float(np.sum(d0[mask] * dt[mask]) / den) if den > 0 else float("nan")
        )
    return out


def fit_half_life(turns, retentions):
    """retention(t) = A * 2^(-(t-1)/h); h on a 200-point log grid, A closed form. Returns (A, h, err, at_top)."""
    ts = [
        int(t)
        for t in FIT_TURNS
        if int(t) in retentions and np.isfinite(retentions[int(t)])
    ]
    if len(ts) < 3:
        return float("nan"), float("nan"), float("inf"), False
    y = np.asarray([retentions[t] for t in ts], dtype=float)
    g = 2.0 ** (-(np.asarray(ts, dtype=float)[None, :] - 1.0) / H_GRID[:, None])
    denom = np.sum(g * g, axis=1)
    A = (g @ y) / denom
    err = np.sum((y[None, :] - A[:, None] * g) ** 2, axis=1)
    i = int(np.argmin(err))
    return float(A[i]), float(H_GRID[i]), float(err[i]), bool(i == len(H_GRID) - 1)


def _ci(values, lo=2.5, hi=97.5):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(arr, lo)), float(np.percentile(arr, hi))]


def _diff_ci(a, b):
    n = min(len(a), len(b))
    return _ci([a[i] - b[i] for i in range(n)])


def half_life_analysis(
    dev_by_factor, turns, factors=None, life=LIFE, n_boot=2000, seed=0
):
    factors = (
        list(factors)
        if factors is not None
        else [f for f in dev_by_factor if f != life]
    )
    keys = factors + ([life] if life in dev_by_factor else [])
    rets = {k: retention_curve(dev_by_factor[k], turns) for k in keys}
    fits = {k: fit_half_life(turns, rets[k]) for k in keys}
    any_arr = next(iter(dev_by_factor.values()))
    n = any_arr.shape[0]
    rng = np.random.default_rng(seed)
    boot = {k: {"A": [], "h": []} for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for k in keys:
            r = retention_curve(dev_by_factor[k][idx], turns)
            A, h, _, _ = fit_half_life(turns, r)
            boot[k]["A"].append(A)
            boot[k]["h"].append(h)
    out = {
        "factors": {},
        "life": None,
        "dead": None,
        "dead_factors": [],
        "alive_factors": [],
    }
    for k in keys:
        A, h, err, at_top = fits[k]
        entry = {
            "A": A,
            "h": h,
            "h_reported": ">= 200" if at_top else h,
            "h_at_top": at_top,
            "fit_error": err,
            "A_ci": _ci(boot[k]["A"]),
            "h_ci": _ci(boot[k]["h"]),
        }
        if k == life:
            out["life"] = entry
        else:
            out["factors"][k] = entry
    if life in fits and np.isfinite(fits[life][1]):
        for f in factors:
            A, h, _, _ = fits[f]
            point = h - fits[life][1]
            ci = _diff_ci(boot[f]["h"], boot[life]["h"])
            out["factors"][f]["h_minus_life"] = point
            out["factors"][f]["h_minus_life_ci"] = ci
            includes_zero = (
                not np.isfinite(ci[0])
                or not np.isfinite(ci[1])
                or (ci[0] <= 0.0 <= ci[1])
            )
            if includes_zero:
                out["dead_factors"].append(f)
            else:
                out["alive_factors"].append(f)
        out["dead"] = len(out["dead_factors"]) == len(factors)
    return out


def _pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 2:
        return float("nan")
    da, db = a - a.mean(), b - b.mean()
    den = math.sqrt(float(np.sum(da * da)) * float(np.sum(db * db)))
    return float(np.sum(da * db) / den) if den > 0 else float("nan")


def own_other(scores, chars, turns, factors=None):
    factors = list(factors) if factors is not None else FACTORS
    keys = [c["key"] for c in chars]
    turns = list(turns)
    S = np.full((len(keys), len(turns), len(factors)), np.nan)
    for ci, k in enumerate(keys):
        for j, t in enumerate(turns):
            for fi, f in enumerate(factors):
                S[ci, j, fi] = scores.get(k, {}).get(t, {}).get(f, np.nan)
    if 0 in turns:
        i0 = turns.index(0)
        mean0 = np.nanmean(S[:, i0, :], axis=0)
        sd0 = np.nanstd(S[:, i0, :], axis=0)
    else:
        i0 = 0
        mean0 = np.zeros(len(factors))
        sd0 = np.ones(len(factors))
    Z = np.full_like(S, np.nan)
    for fi in range(len(factors)):
        if np.isfinite(sd0[fi]) and sd0[fi] > 0:
            Z[:, :, fi] = (S[:, :, fi] - mean0[fi]) / sd0[fi]
        else:
            Z[:, :, fi] = 0.0
    table = {}
    for j, t in enumerate(turns):
        own, other = [], []
        for ci in range(len(keys)):
            own.append(_pearson(Z[ci, j, :], Z[ci, i0, :]))
            others = [
                _pearson(Z[ci, j, :], Z[cj, i0, :])
                for cj in range(len(keys))
                if cj != ci
            ]
            other.append(float(np.nanmean(others)) if others else float("nan"))
        own_m = float(np.nanmean(own))
        other_m = float(np.nanmean(other))
        table[int(t)] = {
            "own": own_m,
            "other": other_m,
            "own_minus_other": own_m - other_m,
        }
    return table


def lasts_summary(data):
    dev, turns, chars, scores = build_deviations(data)
    half = half_life_analysis(dev, turns)
    oo = own_other(scores, chars, turns)
    return {
        "turns": turns,
        "n_characters": len(chars),
        "factors": half["factors"],
        "life": half["life"],
        "dead": half["dead"],
        "dead_factors": half["dead_factors"],
        "alive_factors": half["alive_factors"],
        "own_other": oo,
    }


# ---------------------------------------------------------------- CLI


def _summary_path(input_path, name):
    return os.path.join(os.path.dirname(os.path.abspath(input_path)), name)


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def _print_lineup(summary):
    print("judge                        K   n    acc     perm_p   binom_p   bits")
    for judge, by_k in sorted(summary["judges"].items()):
        for K in sorted(by_k, key=int):
            e = by_k[K]
            print(
                "%-28s %2s %4d  %.4f  %8.5f  %8.5f  %.4f"
                % (
                    judge,
                    K,
                    e["n"],
                    e["accuracy"],
                    e["permutation_p"],
                    e["binomial_p"],
                    e["bits_from_accuracy"],
                )
            )
    for K, a in sorted(summary["agreement"].items(), key=lambda kv: int(kv[0])):
        print(
            "agreement K=%s kappa=%.4f acc_when_agree=%.4f n_agree=%d"
            % (K, a["kappa"], a["accuracy_when_agree"], a["n_agree"])
        )
    kill = summary["kill"]
    print(
        "kill: judge=%s K=%s dead=%s alive=%s (acc=%.4f perm_p=%.5f)"
        % (
            kill.get("judge"),
            kill.get("K"),
            kill.get("dead"),
            kill.get("alive"),
            kill.get("accuracy", float("nan")),
            kill.get("permutation_p", float("nan")),
        )
    )
    leak = summary["leak"]
    print(
        "leak: strict=%.4f loose=%.4f median_loose=%.4f clean_below_median acc=%.4f n=%d"
        % (
            leak["strict_share"],
            leak["loose_share"],
            leak["loose_median"],
            leak["clean_below_median_accuracy"],
            leak["clean_below_median_n"],
        )
    )


def _print_lasts(summary):
    print("factor    A      h      h_ci              h(f)-h(life)      ci")
    for f, e in sorted(summary["factors"].items()):
        print(
            "%-6s %.4f %7.2f  [%7.2f,%7.2f]  %9.3f  [%8.3f,%8.3f]"
            % (
                f,
                e["A"],
                e["h"],
                e["h_ci"][0],
                e["h_ci"][1],
                e.get("h_minus_life", float("nan")),
                e.get("h_minus_life_ci", [float("nan"), float("nan")])[0],
                e.get("h_minus_life_ci", [float("nan"), float("nan")])[1],
            )
        )
    life = summary["life"] or {}
    print(
        "life      %.4f %7.2f  [%7.2f,%7.2f]"
        % (
            life.get("A", float("nan")),
            life.get("h", float("nan")),
            (life.get("h_ci") or [float("nan"), float("nan")])[0],
            (life.get("h_ci") or [float("nan"), float("nan")])[1],
        )
    )
    print(
        "dead=%s dead_factors=%s" % (summary["dead"], ",".join(summary["dead_factors"]))
    )
    print("turn  own     other   own-other")
    for t, row in sorted(summary["own_other"].items()):
        print(
            "%4d  %.4f  %.4f  %.4f"
            % (t, row["own"], row["other"], row["own_minus_other"])
        )


def lineup_main(replies_path, judged_path, judged2_path=None):
    replies = load_json(replies_path)
    rows = load_jsonl(judged_path)
    rows2 = load_jsonl(judged2_path) if judged2_path else None
    summary = lineup_summary(replies, rows, rows2)
    out = _summary_path(replies_path, "a2_lineup_summary.json")
    _write_json(out, summary)
    _print_lineup(summary)
    print("wrote", out)
    return summary


def lasts_main(reads_path):
    data = load_json(reads_path)
    summary = lasts_summary(data)
    out = _summary_path(reads_path, "a2_lasts_summary.json")
    _write_json(out, summary)
    _print_lasts(summary)
    print("wrote", out)
    return summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) >= 3 and argv[0] == "lineup":
        lineup_main(argv[1], argv[2], argv[3] if len(argv) > 3 else None)
        return 0
    if len(argv) == 2 and argv[0] == "lasts":
        lasts_main(argv[1])
        return 0
    print(
        "usage: python a2_score.py lineup <replies.json> <judged.jsonl> [<judged2.jsonl>]",
        file=sys.stderr,
    )
    print("       python a2_score.py lasts <reads.json>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
