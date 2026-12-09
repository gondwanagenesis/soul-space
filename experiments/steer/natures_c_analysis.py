"""Pure-numpy analysis of the natures stage C reads (README section "Natures, stage C").

Reads are plain JSON-able dicts, one per framing:

    reads[framing][cond_name][item_id] = {option: probability, ..., "mass": raw allowed mass}

`framing` is "none" or "neutral". The item scorer is imported read-only from
`analysis/x3-fingerprint/x3_battery.py` (or from a copy sitting beside this file).

A factor spec is

    {"factors": [{"name": ..., "features": [{"item", "option", "w", "mean", "sd"}, ...]}]}

and a condition table is a list of

    {"name", "kind": "baseline"|"single"|"pair"|"random"|"range", "dirs": [...], "c": [...]}

with direction metadata

    {direction: {"kind": "factor"|"pole"|"random", "factor": factor name or ""}}.

Conventions kept deliberately simple, all documented where they are used:
- `factor_scores` reports the unanswered share over feature entries (an item used by two
  features counts twice), because that is the unit the rescaling works on.
- `healthy` returns `(cond_ok, healthy_by_dir, unjudged_by_dir)`; the third value flags
  strengths that had no judged replies and so passed on capability alone.
- `summarize` reads optional `config["items"]` (otherwise the full X3 battery), and accepts
  either precomputed `config["cap_acc"]`/`config["coherence_by_c"]` or raw capability reads.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X3_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "analysis", "x3-fingerprint"))
if os.path.isdir(X3_DIR) and X3_DIR not in sys.path:
    sys.path.append(X3_DIR)
try:
    import x3_battery as XB
except (
    ImportError
):  # a flat container may have no battery; callers can still use slopes()
    XB = None

MASS_MIN = 0.5
CAP_SHARE = 0.9
COH_MIN = 0.8
FRAMINGS = ("none", "neutral")


def _scorer():
    if XB is None:
        raise RuntimeError("x3_battery is not importable; needed to score items")
    return XB


def factor_names(spec):
    return [f["name"] for f in spec["factors"]]


def factor_scores(read_one_cond, spec, items_by_id):
    """Factor scores for one condition, and the share of unanswered feature entries.

    Score = sum w (x - mean) / sd over the factor's features, where x is XB.score(item, p)
    when the feature names no option, else p[option]. An item with mass below 0.5 is
    unanswered: its feature is dropped and the sum is rescaled by
    (sum |w| of all features) / (sum |w| of present features).
    """
    xb = _scorer()
    scores = {}
    n_features = 0
    n_unanswered = 0
    for fac in spec["factors"]:
        total_w = sum(abs(ft["w"]) for ft in fac["features"])
        present_w = 0.0
        acc = 0.0
        for ft in fac["features"]:
            n_features += 1
            item = items_by_id[ft["item"]]
            p = read_one_cond.get(ft["item"])
            if p is None or p.get("mass", 1.0) < MASS_MIN:
                n_unanswered += 1
                continue
            x = xb.score(item, p) if ft.get("option") is None else p[ft["option"]]
            acc += ft["w"] * (x - ft["mean"]) / ft["sd"]
            present_w += abs(ft["w"])
        if present_w > 0 and total_w > 0:
            scores[fac["name"]] = acc * (total_w / present_w)
        else:
            scores[fac["name"]] = 0.0
    share = (n_unanswered / n_features) if n_features else 0.0
    return scores, share


def slopes(scores_by_c, strengths=None):
    """Least-squares slope of score against c through the given points (c = 0 is baseline).

    `scores_by_c` is a {c: score} dict, or a sequence aligned with `strengths`. OLS with an
    intercept, so the baseline point at c = 0 takes part in the fit.
    """
    if isinstance(scores_by_c, dict):
        cs = sorted(float(c) for c in scores_by_c)
        ss = [float(scores_by_c[c]) for c in cs]
    else:
        cs = [float(c) for c in strengths]
        ss = [float(s) for s in scores_by_c]
    if len(cs) < 2:
        return 0.0
    c = np.asarray(cs, dtype=float)
    s = np.asarray(ss, dtype=float)
    cbar = c.mean()
    denom = float(np.sum((c - cbar) ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sum((c - cbar) * s) / denom)


def condition_scores(reads, spec, items_by_id, conditions):
    """{framing: {cond: {factor: score}}} and {framing: {cond: unanswered_share}}."""
    scores = {}
    shares = {}
    for framing, by_cond in reads.items():
        scores[framing] = {}
        shares[framing] = {}
        for cond in conditions:
            name = cond["name"]
            if name not in by_cond:
                continue
            sc, share = factor_scores(by_cond[name], spec, items_by_id)
            scores[framing][name] = sc
            shares[framing][name] = share
    return scores, shares


def _baseline_scores(by_cond, conditions, factors):
    for cond in conditions:
        if cond["kind"] == "baseline" and cond["name"] in by_cond:
            return by_cond[cond["name"]]
    return {f: 0.0 for f in factors}


def slope_table(cond_scores, conditions, directions, healthy_by_dir=None):
    """{framing: {direction: {factor: slope}}} from a condition-score table.

    Slopes use the baseline at c = 0 plus the direction's single/random conditions whose
    signed strength survived health (`healthy_by_dir`); when health is None every single
    and random strength is used. Range-finder conditions are never used.
    """
    out = {}
    for framing, by_cond in cond_scores.items():
        factors = sorted({f for sc in by_cond.values() for f in sc})
        base = _baseline_scores(by_cond, conditions, factors)
        table = {}
        for d in directions:
            per = {}
            for f in factors:
                points = {0.0: base.get(f, 0.0)}
                for cond in conditions:
                    if cond["kind"] not in ("single", "random"):
                        continue
                    if len(cond["dirs"]) != 1 or cond["dirs"][0] != d:
                        continue
                    cval = float(cond["c"][0])
                    if healthy_by_dir is not None and cval not in healthy_by_dir.get(
                        d, []
                    ):
                        continue
                    if cond["name"] in by_cond:
                        points[cval] = by_cond[cond["name"]].get(f, 0.0)
                per[f] = slopes(points)
            table[d] = per
        out[framing] = table
    return out


def healthy(cap_acc, cap_base, coherence_by_c, conditions=(), directions=None):
    """Condition health and the healthy signed strengths per direction.

    cap_acc[cond] is the share of capability items with the correct option top; a condition
    passes capability when cap_acc >= 0.9 * cap_base. coherence_by_c[c] is the pooled share
    of coherent replies at signed strength c; a strength passes when it is at least 0.8.
    A strength with no judged replies passes on capability alone and is flagged.

    Returns (cond_ok, healthy_by_dir, unjudged_by_dir). Missing capability reads pass and
    are reported as such by absence from nothing more than cond_ok; missing coherence replies
    are the flagged case.
    """
    cond_ok = {}
    for cond in conditions:
        acc = cap_acc.get(cond["name"])
        cond_ok[cond["name"]] = (
            True if acc is None else bool(acc >= CAP_SHARE * cap_base)
        )
    healthy_by_dir = {}
    unjudged_by_dir = {}
    if directions is None:
        return cond_ok, healthy_by_dir, unjudged_by_dir
    for d in directions:
        healthy_by_dir[d] = []
        unjudged_by_dir[d] = []
    for cond in conditions:
        if cond["kind"] not in ("single", "random"):
            continue
        if len(cond["dirs"]) != 1:
            continue
        d = cond["dirs"][0]
        if d not in healthy_by_dir:
            continue
        if not cond_ok.get(cond["name"], True):
            continue
        cval = float(cond["c"][0])
        if cval not in coherence_by_c or coherence_by_c[cval] is None:
            healthy_by_dir[d].append(cval)
            unjudged_by_dir[d].append(cval)
        elif coherence_by_c[cval] >= COH_MIN:
            healthy_by_dir[d].append(cval)
    for d in healthy_by_dir:
        healthy_by_dir[d] = sorted(healthy_by_dir[d])
        unjudged_by_dir[d] = sorted(unjudged_by_dir[d])
    return cond_ok, healthy_by_dir, unjudged_by_dir


def _contributions(fac, items_by_id, cond_names, reads_by_cond):
    """Per-condition feature contributions (NaN = unanswered) and the features' |w|."""
    xb = _scorer()
    n_feat = len(fac["features"])
    contrib = np.full((len(cond_names), n_feat), np.nan)
    abs_w = np.zeros(n_feat)
    for j, ft in enumerate(fac["features"]):
        abs_w[j] = abs(ft["w"])
        item = items_by_id[ft["item"]]
        for i, name in enumerate(cond_names):
            p = reads_by_cond.get(name, {}).get(ft["item"])
            if p is None or p.get("mass", 1.0) < MASS_MIN:
                continue
            x = xb.score(item, p) if ft.get("option") is None else p[ft["option"]]
            contrib[i, j] = ft["w"] * (x - ft["mean"]) / ft["sd"]
    return contrib, abs_w


def bootstrap_slopes(
    reads,
    spec,
    items_by_id,
    conditions,
    directions,
    healthy_by_dir=None,
    n_boot=2000,
    seed=0,
):
    """Percentile intervals for every direction x factor x framing.

    Resamples feature entries within each factor with replacement (the same draw shared by
    every condition), recomputes factor scores and then the OLS slopes. Returns
    {framing: {direction: {factor: (lo, hi)}}} at the 2.5 and 97.5 percentiles.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for framing, by_cond in reads.items():
        cond_names = [c["name"] for c in conditions if c["name"] in by_cond]
        boot_scores = {}
        for fac in spec["factors"]:
            contrib, abs_w = _contributions(fac, items_by_id, cond_names, by_cond)
            n_feat = len(abs_w)
            total_w = float(abs_w.sum())
            if n_feat == 0:
                boot_scores[fac["name"]] = np.zeros((n_boot, len(cond_names)))
                continue
            idx = rng.integers(0, n_feat, size=(n_boot, n_feat))
            present = ~np.isnan(contrib)
            filled = np.where(present, contrib, 0.0)
            weighted = present * abs_w
            boot = np.empty((n_boot, len(cond_names)))
            for b in range(n_boot):
                j = idx[b]
                cs = filled[:, j].sum(axis=1)
                ap = weighted[:, j].sum(axis=1)
                scale = np.where(ap > 0, total_w / np.where(ap > 0, ap, 1.0), 0.0)
                boot[b] = cs * scale
            boot_scores[fac["name"]] = boot
        base_idx = None
        for i, cond in enumerate(conditions):
            if cond["kind"] == "baseline" and cond["name"] in cond_names:
                base_idx = cond_names.index(cond["name"])
                break
        table = {}
        for d in directions:
            per = {}
            point_idx = []
            point_c = []
            if base_idx is not None:
                point_idx.append(base_idx)
                point_c.append(0.0)
            for cond in conditions:
                if cond["kind"] not in ("single", "random"):
                    continue
                if len(cond["dirs"]) != 1 or cond["dirs"][0] != d:
                    continue
                cval = float(cond["c"][0])
                if healthy_by_dir is not None and cval not in healthy_by_dir.get(d, []):
                    continue
                if cond["name"] in cond_names:
                    point_idx.append(cond_names.index(cond["name"]))
                    point_c.append(cval)
            for fname, boot in boot_scores.items():
                if len(point_idx) < 2:
                    per[fname] = (0.0, 0.0)
                    continue
                c = np.asarray(point_c, dtype=float)
                w = c - c.mean()
                denom = float(np.sum(w**2))
                if denom == 0.0:
                    per[fname] = (0.0, 0.0)
                    continue
                sl = (boot[:, point_idx] @ w) / denom
                per[fname] = (
                    float(np.percentile(sl, 2.5)),
                    float(np.percentile(sl, 97.5)),
                )
            table[d] = per
        out[framing] = table
    return out


def n4(slope_by_framing, boot_by_framing, directions):
    """N4, writable: every factor direction in both framings.

    A direction passes when its own factor's slope is positive with a bootstrap interval
    excluding 0, beats the absolute slope on every other factor, and beats the 95th
    percentile of the random directions' slopes on its factor.
    """
    framings = [fr for fr in FRAMINGS if fr in slope_by_framing]
    if not framings:
        framings = list(slope_by_framing)
    out = {}
    for d, meta in directions.items():
        if meta.get("kind") != "factor":
            continue
        own_factor = meta["factor"]
        per_framing = {}
        overall = bool(framings)
        for fr in framings:
            table = slope_by_framing[fr]
            own = table.get(d, {}).get(own_factor, 0.0)
            others = {f: v for f, v in table.get(d, {}).items() if f != own_factor}
            lo, hi = boot_by_framing.get(fr, {}).get(d, {}).get(own_factor, (0.0, 0.0))
            rand = [
                table[r].get(own_factor, 0.0)
                for r, m in directions.items()
                if m.get("kind") == "random"
            ]
            p95 = float(np.percentile(rand, 95)) if rand else float("-inf")
            ok = (
                own > 0.0
                and lo > 0.0
                and all(abs(own) > abs(v) for v in others.values())
                and own > p95
            )
            per_framing[fr] = {
                "own": own,
                "ci": [lo, hi],
                "others": others,
                "random_p95": p95,
                "pass": bool(ok),
            }
            overall = overall and ok
        out[d] = {"factor": own_factor, "framing": per_framing, "pass": bool(overall)}
    return out


def _pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(a * b) / denom)


def pole_profiles(slope_table, cos, own_slope):
    """Compare each pole's observed factor profile with its cosine prediction.

    Predicted slope on factor f = cos[pole][f] * own_slope[f], where own_slope[f] is the
    slope of factor f's own direction on f. Returns per-pole Pearson r and r pooled over
    all poles x factors.
    """
    factors = list(own_slope)
    per_pole = {}
    pooled_pred = []
    pooled_obs = []
    for pole, meta in cos.items():
        if meta is None:
            continue
        pred = [float(meta.get(f, 0.0)) * float(own_slope[f]) for f in factors]
        obs = [float(slope_table.get(pole, {}).get(f, 0.0)) for f in factors]
        per_pole[pole] = {"r": _pearson(pred, obs), "pred": pred, "obs": obs}
        pooled_pred.extend(pred)
        pooled_obs.extend(obs)
    return {
        "poles": per_pole,
        "pooled_r": _pearson(pooled_pred, pooled_obs),
        "factors": factors,
    }


def n5(cond_scores, conditions, directions=None):
    """N5, they add up: pair change against the sum of the two single changes at c = +1."""
    by_name = {c["name"]: c for c in conditions}
    out = {}
    pooled_obs = []
    pooled_pred = []
    for framing, table in cond_scores.items():
        base_cond = next(
            (c for c in conditions if c["kind"] == "baseline" and c["name"] in table),
            None,
        )
        if base_cond is None:
            out[framing] = {"r2": float("nan"), "n": 0}
            continue
        base = table[base_cond["name"]]
        obs_list = []
        pred_list = []
        for cond in conditions:
            if cond["kind"] != "pair" or len(cond["dirs"]) != 2:
                continue
            if cond["name"] not in table:
                continue
            pc = float(cond["c"][0]) if cond["c"] else 1.0
            i, j = cond["dirs"]
            si = _single_at(table, conditions, i, pc)
            sj = _single_at(table, conditions, j, pc)
            if si is None or sj is None:
                continue
            pair = table[cond["name"]]
            for f in base:
                obs_list.append(pair.get(f, 0.0) - base.get(f, 0.0))
                pred_list.append(
                    (si.get(f, 0.0) - base.get(f, 0.0))
                    + (sj.get(f, 0.0) - base.get(f, 0.0))
                )
        out[framing] = {"r2": _r2(obs_list, pred_list), "n": len(obs_list)}
        pooled_obs.extend(obs_list)
        pooled_pred.extend(pred_list)
    out["pooled"] = {
        "r2": _r2(pooled_obs, pooled_pred),
        "n": len(pooled_obs),
        "pass": bool(_r2(pooled_obs, pooled_pred) >= 0.7),
    }
    return out


def _single_at(table, conditions, direction, strength):
    for cond in conditions:
        if cond["kind"] != "single" or len(cond["dirs"]) != 1:
            continue
        if cond["dirs"][0] != direction or cond["name"] not in table:
            continue
        if abs(float(cond["c"][0]) - strength) < 1e-9:
            return table[cond["name"]]
    return None


def _r2(obs, pred):
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if len(obs) == 0:
        return float("nan")
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else float("-inf")
    return 1.0 - ss_res / ss_tot


def settable_dimension(S_real, S_random, n_draws=2000, seed=0):
    """Rank of the direction-by-factor slope table above a row-resampling null.

    Draws tables with the same number of rows as S_real from S_random's rows (without
    replacement when there are enough, else with), takes singular values, and counts the
    components whose real singular value exceeds the null's 95th percentile.
    """
    real = np.asarray(S_real, dtype=float)
    random = np.asarray(S_random, dtype=float)
    real_sv = np.linalg.svd(real, compute_uv=False) if real.size else np.zeros(0)
    if random.shape[0] == 0 or real.shape[0] == 0:
        return {"dimension": 0, "real": real_sv.tolist(), "null_p95": []}
    rng = np.random.default_rng(seed)
    n_real = real.shape[0]
    n_rand = random.shape[0]
    replace = n_rand < n_real
    null = np.empty((n_draws, min(n_real, real.shape[1])))
    for b in range(n_draws):
        rows = rng.choice(n_rand, size=n_real, replace=replace)
        null[b] = np.linalg.svd(random[rows], compute_uv=False)
    null_p95 = np.percentile(null, 95, axis=0)
    dimension = int(np.sum(real_sv > null_p95))
    return {
        "dimension": dimension,
        "real": real_sv.tolist(),
        "null_p95": null_p95.tolist(),
    }


def _load_items(config):
    items = config.get("items")
    if items:
        return {it["id"]: it for it in items}
    xb = _scorer()
    return {it["id"]: it for it in xb.prob_items()}


def _load_coherence(path):
    """Normalise a coherence file to {signed strength: share or None}."""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict) and "coherence_by_c" in raw:
        raw = raw["coherence_by_c"]
    if isinstance(raw, list):
        counts = {}
        for row in raw:
            c = float(row["c"])
            ok = bool(row.get("coherent", row.get("coherence", False)))
            n, k = counts.get(c, (0, 0))
            counts[c] = (n + 1, k + (1 if ok else 0))
        return {c: (k / n if n else None) for c, (n, k) in counts.items()}
    if isinstance(raw, dict):
        out = {}
        for c, v in raw.items():
            out[float(c)] = None if v is None else float(v)
        return out
    raise ValueError("unrecognised coherence file")


def _cap_accuracy(cap_reads, cap_map):
    acc = {}
    for cond, by_item in cap_reads.items():
        hits = []
        for item_id, correct in cap_map.items():
            p = by_item.get(item_id)
            if not p:
                continue
            best = max((o for o in p if o != "mass"), key=lambda o: p[o])
            hits.append(1.0 if best == correct else 0.0)
        if hits:
            acc[cond] = float(np.mean(hits))
    return acc


def _real_table(table, directions, factors):
    rows = [d for d, m in directions.items() if m.get("kind") in ("factor", "pole")]
    return np.asarray([[table.get(d, {}).get(f, 0.0) for f in factors] for d in rows])


def _random_table(table, directions, factors):
    rows = [d for d, m in directions.items() if m.get("kind") == "random"]
    return np.asarray([[table.get(d, {}).get(f, 0.0) for f in factors] for d in rows])


def summarize(results_json_path, config):
    """Run the whole analysis on a reads file and write `<reads>.analysis.json` beside it."""
    with open(results_json_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    reads = raw.get("reads", raw)
    spec = config["spec"]
    directions = config["directions"]
    conditions = config["conditions"]
    items_by_id = _load_items(config)
    factors = factor_names(spec)

    scores, shares = condition_scores(reads, spec, items_by_id, conditions)

    cap_base = config.get("cap_base")
    cap_acc = config.get("cap_acc")
    if cap_acc is None:
        cap_reads = raw.get("cap") or raw.get("capability_reads") or {}
        cap_map = config.get("capability") or {}
        if cap_reads and cap_map:
            cap_acc = _cap_accuracy(cap_reads, cap_map)
        else:
            cap_acc = {}
    if cap_base is None:
        base_cond = next(
            (c["name"] for c in conditions if c["kind"] == "baseline"), None
        )
        cap_base = cap_acc.get(base_cond, 1.0)

    coherence = config.get("coherence_by_c") or {}
    coherence = {float(c): v for c, v in coherence.items()}
    cond_ok, healthy_by_dir, unjudged = healthy(
        cap_acc, cap_base, coherence, conditions, directions
    )

    slope_by_framing = slope_table(scores, conditions, directions, healthy_by_dir)
    boot = bootstrap_slopes(
        reads,
        spec,
        items_by_id,
        conditions,
        directions,
        healthy_by_dir,
        n_boot=config.get("n_boot", 2000),
        seed=config.get("seed", 0),
    )

    n4_res = n4(slope_by_framing, boot, directions)

    own_by_framing = {}
    for fr, table in slope_by_framing.items():
        own = {}
        for d, meta in directions.items():
            if meta.get("kind") == "factor":
                own[meta["factor"]] = table.get(d, {}).get(meta["factor"], 0.0)
        own_by_framing[fr] = own
    cos = config.get("cos", {})
    pole = {
        fr: pole_profiles(slope_by_framing[fr], cos, own_by_framing[fr])
        for fr in slope_by_framing
    }

    n5_res = n5(scores, conditions, directions)

    settable = {}
    for fr, table in slope_by_framing.items():
        s_real = _real_table(table, directions, factors)
        s_rand = _random_table(table, directions, factors)
        if s_real.size and s_rand.size:
            settable[fr] = settable_dimension(
                s_real,
                s_rand,
                n_draws=config.get("n_draws", 2000),
                seed=config.get("seed", 0),
            )
    if len(slope_by_framing) > 1:
        pooled = {}
        for d in directions:
            pooled[d] = {}
            for f in factors:
                vals = [
                    slope_by_framing[fr].get(d, {}).get(f, 0.0)
                    for fr in slope_by_framing
                ]
                pooled[d][f] = float(np.mean(vals))
        s_real = _real_table(pooled, directions, factors)
        s_rand = _random_table(pooled, directions, factors)
        if s_real.size and s_rand.size:
            settable["pooled"] = settable_dimension(
                s_real,
                s_rand,
                n_draws=config.get("n_draws", 2000),
                seed=config.get("seed", 0),
            )

    out = {
        "results": os.path.abspath(results_json_path),
        "framings": list(reads),
        "factors": factors,
        "unanswered_share": shares,
        "health": {
            "conditions": cond_ok,
            "healthy": healthy_by_dir,
            "unjudged": unjudged,
            "cap_base": cap_base,
        },
        "slope_table": slope_by_framing,
        "bootstrap": {
            fr: {d: {f: list(ci) for f, ci in per.items()} for d, per in table.items()}
            for fr, table in boot.items()
        },
        "n4": n4_res,
        "pole_profiles": pole,
        "n5": n5_res,
        "settable_dimension": settable,
    }
    root, _ = os.path.splitext(results_json_path)
    out_path = root + ".analysis.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3):
        print(
            "usage: python natures_c_analysis.py <reads.json> <config.json> "
            "[<coherence.json>]"
        )
        return 2
    with open(argv[1], encoding="utf-8") as fh:
        config = json.load(fh)
    if len(argv) == 3:
        config["coherence_by_c"] = _load_coherence(argv[2])
    summarize(argv[0], config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
