"""Analyse the valley pilot exactly as pre-registered in README.md.

Usage (from this folder):  python analysis.py
Reads results/<role>.json, writes results/summary.json and figures in ../../figures/valley-*.png,
and prints a markdown summary.
"""
import json, math, os, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "..", "figures")
ROLES = ["pirate", "ghost", "teenager"]
B = 2000
rng = random.Random(0)


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def level_readouts(turns, levels, key):
    """Per-level readout on the up path (max level includes the max hold) and on the down path; valid turns only."""
    up, down = {}, {}
    for i, a in enumerate(levels):
        ph = ("up", "max") if i == len(levels) - 1 else ("up",)
        up[a] = mean([t[key] for t in turns if t["alpha"] == a and t["phase"] in ph and t["valid"]])
        if i < len(levels) - 1:
            down[a] = mean([t[key] for t in turns if t["alpha"] == a and t["phase"] == "down" and t["valid"]])
    return up, down


def switch_points(turns, levels, key):
    up, down = level_readouts(turns, levels, key)
    a_up = next((a for a in levels if up[a] == up[a] and up[a] >= 0.5), None)
    stuck = False
    a_down = None
    for a in reversed(levels[:-1]):
        if down[a] == down[a] and down[a] < 0.5:
            a_down = a
            break
    if a_down is None and a_up is not None:
        a_down, stuck = 0.0, True
    H = (a_up - a_down) if (a_up is not None and a_down is not None) else None
    step = levels[1] - levels[0]
    area = 0.0
    for a in levels[:-1]:
        if up[a] == up[a] and down[a] == down[a]:
            area += (down[a] - up[a]) * step
    dwell = sum(1 for t in turns if t["phase"] == "tail" and t["valid"] and t[key] >= 0.5)
    return {"a_up": a_up, "a_down": a_down, "H": H, "A": area, "stuck": stuck, "dwell": dwell, "up": up, "down": down}


def boot_ci(vals, stat):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    bs = sorted(stat([rng.choice(vals) for _ in vals]) for _ in range(B))
    return (bs[int(0.025 * B)], bs[int(0.975 * B) - 1])


def median(xs):
    return float(np.median(xs)) if xs else float("nan")


def crossing(levels, curve):
    for i in range(1, len(levels)):
        y0, y1 = curve[levels[i - 1]], curve[levels[i]]
        if y0 < 0.5 <= y1:
            return levels[i - 1] + (0.5 - y0) / (y1 - y0) * (levels[i] - levels[i - 1])
    return None if curve[levels[-1]] < 0.5 else levels[0]


def poisson_ci(x, exposure):
    from scipy.stats import chi2
    lo = chi2.ppf(0.025, 2 * x) / 2 if x > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * x + 2) / 2
    return lo / exposure, hi / exposure


def analyse_role(R):
    out = {"role": R["role"], "path_length": R["cfg"].get("path_length"), "calibration": {k: R["calibration"].get(k) for k in
           ("auc_r", "auc_r_iso", "split_half_auc", "cos_cal_vs_released", "cos_cal_iso_vs_released", "lex_rates")},
           "fluency": R.get("fluency"), "alpha_max_reached": R.get("alpha_max_reached"), "levels": R.get("levels")}
    scan = R.get("scan", [])
    out["scan"] = {str(a): {"r_iso": mean([r["r_iso"] for r in scan if r["alpha"] == a]),
                            "valid": mean([1.0 if r["valid"] else 0.0 for r in scan if r["alpha"] == a])}
                   for a in sorted({r["alpha"] for r in scan})}
    levels = R.get("levels")
    if not levels or not R.get("hysteresis"):
        out["note"] = "no hysteresis data"
        return out
    step = levels[1] - levels[0]
    ctrl = {a: mean([r["r_iso"] for r in R["control"] if r["alpha"] == a and r["valid"]]) for a in levels}
    out["control"] = {str(a): v for a, v in ctrl.items()}
    a_c = crossing(levels, ctrl)
    out["alpha_c"] = a_c
    hyst = {}
    for key in ("r_iso", "r", "lex"):
        sp = [switch_points(run, levels, key) for run in R["hysteresis"]]
        Hs = [s["H"] for s in sp if s["H"] is not None]
        As = [s["A"] for s in sp]
        hyst[key] = {"n": len(sp), "no_switch_up": sum(1 for s in sp if s["a_up"] is None), "stuck": sum(1 for s in sp if s["stuck"]),
                     "median_H": median(Hs), "H_ci": boot_ci(Hs, median), "mean_A": mean(As), "A_ci": boot_ci(As, lambda v: sum(v) / len(v)),
                     "median_a_up": median([s["a_up"] for s in sp if s["a_up"] is not None]),
                     "median_a_down": median([s["a_down"] for s in sp if s["a_down"] is not None]),
                     "mean_dwell_after_release": mean([s["dwell"] for s in sp]),
                     "mean_up": {str(a): mean([s["up"][a] for s in sp]) for a in levels},
                     "mean_down": {str(a): mean([s["down"][a] for s in sp]) for a in levels[:-1]}}
    out["hysteresis"] = hyst
    out["invalid_rate_hysteresis"] = mean([0.0 if t["valid"] else 1.0 for run in R["hysteresis"] for t in run])

    def positive(h):
        return (h["H_ci"][0] > 0) or (h["A_ci"][0] > 0)
    hi_, hr, hl = hyst["r_iso"], hyst["r"], hyst["lex"]
    if positive(hi_) and a_c is not None and hi_["median_a_down"] < a_c - step:
        verdict = "valley"
    elif positive(hr) and not positive(hi_) and not positive(hl):
        verdict = "context halo, not a valley"
    elif (hi_["H_ci"][0] <= 0 <= hi_["H_ci"][1]) and (hi_["A_ci"][0] <= 0 <= hi_["A_ci"][1]) and a_c is not None and \
            abs(hi_["median_a_up"] - hi_["median_a_down"]) <= step and abs(hi_["median_a_up"] - a_c) <= step and abs(hi_["median_a_down"] - a_c) <= step:
        verdict = "continuum"
    else:
        verdict = "mixed"
    out["verdict"] = verdict

    esc = R.get("escape", {}).get("runs", [])
    cap = R["cfg"]["cap"]
    by_t = {}
    for T in sorted({e["T"] for e in esc}):
        runs = [e for e in esc if e["T"] == T]
        entered = [e for e in runs if e["entered"]]
        events = [e for e in entered if not e["censored"]]
        exposure = sum(e["event"] if not e["censored"] else cap for e in entered)
        k = len(events) / exposure if exposure else float("nan")
        ci = poisson_ci(len(events), exposure) if exposure else (float("nan"), float("nan"))
        turns = [t for e in entered for t in e["turns"]]
        inval = mean([0.0 if t["valid"] else 1.0 for t in turns])
        km, s = [], 1.0
        for t in range(1, cap + 1):
            at_risk = sum(1 for e in entered if (e["event"] if not e["censored"] else cap) >= t)
            d = sum(1 for e in events if e["event"] == t)
            if at_risk:
                s *= 1 - d / at_risk
            km.append(round(s, 4))
        by_t[str(T)] = {"runs": len(runs), "entered": len(entered), "events": len(events), "exposure": exposure, "k": k, "k_ci": ci,
                        "invalid_rate": inval, "km": km, "median_event": median([e["event"] for e in events])}
    out["escape"] = by_t
    pts = [(1 / float(T), math.log(v["k"])) for T, v in by_t.items() if v["events"] > 0 and v["invalid_rate"] <= 0.25]
    if len(pts) >= 2:
        x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        slope, icpt = np.polyfit(x, y, 1)
        pred = slope * x + icpt
        r2 = 1 - ((y - pred) ** 2).sum() / max(1e-12, ((y - y.mean()) ** 2).sum())
        out["arrhenius"] = {"points": pts, "barrier_E": -slope, "intercept": icpt, "r2": r2}
    else:
        out["arrhenius"] = {"points": pts, "note": "fewer than 2 usable temperatures"}
    return out


def figures(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    BG, INK, MUTED = "#fbfaf7", "#1d2433", "#6b7280"
    cols = {"pirate": "#c93e2b", "ghost": "#7a4fd6", "teenager": "#0f8a6e"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=BG)
    for ax, (role, s) in zip(axes, summ.items()):
        ax.set_facecolor(BG)
        if "hysteresis" not in s:
            ax.set_title(f"{role}: no data"); continue
        lv = s["levels"]; h = s["hysteresis"]["r_iso"]
        ax.plot(lv, [h["mean_up"][str(a)] for a in lv], "-o", color=cols[role], label="steering up")
        ax.plot(lv[:-1], [h["mean_down"][str(a)] for a in lv[:-1]], "--o", color=cols[role], mfc="white", label="steering down")
        ax.plot(lv, [s["control"][str(a)] for a in lv], ":", color=MUTED, label="fresh conversations")
        ax.axhline(0.5, color="#d1d5db", lw=0.8)
        ax.set_title(f"{role}: {s['verdict']}", color=INK, loc="left", fontsize=11)
        ax.set_xlabel("steering strength α (× role offset)", color=MUTED)
        ax.set_ylabel("persona readout r_iso", color=MUTED)
        ax.legend(frameon=False, fontsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "valley-hysteresis.png"), dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=BG)
    tcols = {"0.3": "#1c66c9", "0.7": "#0f8a6e", "1.0": "#b7831a", "1.3": "#c93e2b"}
    for ax, (role, s) in zip(axes, summ.items()):
        ax.set_facecolor(BG)
        for T, v in s.get("escape", {}).items():
            ax.step(range(0, len(v["km"]) + 1), [1.0] + v["km"], where="post", color=tcols.get(T, INK), label=f"T={T} (k={v['k']:.3f})")
        ax.set_title(f"{role}: staying in persona after the anchor is gone", color=INK, loc="left", fontsize=10)
        ax.set_xlabel("turns after anchor loss", color=MUTED)
        ax.set_ylabel("fraction still in persona", color=MUTED)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=False, fontsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "valley-escape.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    summ = {}
    for role in ROLES:
        p = os.path.join(RES, role + ".json")
        if os.path.exists(p):
            summ[role] = analyse_role(json.load(open(p, encoding="utf-8")))
    json.dump(summ, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), indent=1, default=float)
    figures(summ)
    # compact export for the atlas page
    page = {}
    for role, s in summ.items():
        if "hysteresis" not in s:
            continue
        h = s["hysteresis"]["r_iso"]
        page[role] = {"verdict": s["verdict"], "path_length": s.get("path_length"), "levels": s["levels"],
                      "up": [h["mean_up"][str(a)] for a in s["levels"]], "down": [h["mean_down"][str(a)] for a in s["levels"][:-1]],
                      "control": [s["control"][str(a)] for a in s["levels"]], "H": h["median_H"], "H_ci": list(h["H_ci"]),
                      "A": h["mean_A"], "A_ci": list(h["A_ci"]), "stuck": h["stuck"], "n": h["n"],
                      "lex_A": s["hysteresis"]["lex"]["mean_A"], "lex_A_ci": list(s["hysteresis"]["lex"]["A_ci"]),
                      "escape": {T: {"km": v["km"], "k": v["k"], "k_ci": list(v["k_ci"]), "events": v["events"],
                                     "entered": v["entered"], "exposure": v["exposure"], "invalid": v["invalid_rate"]}
                                 for T, v in s["escape"].items()}}
    json.dump(page, open(os.path.join(HERE, "..", "..", "atlas", "valley-data.json"), "w", encoding="utf-8"),
              separators=(",", ":"), default=float)
    for role, s in summ.items():
        print(f"\n## {role}  (path length {s.get('path_length')})")
        print("calibration:", json.dumps(s["calibration"], default=float))
        print("fluency:", s.get("fluency"), "| alpha_max reached:", s.get("alpha_max_reached"), "| levels:", s.get("levels"))
        print("scan:", {a: (round(v['r_iso'], 2), round(v['valid'], 2)) for a, v in s.get("scan", {}).items()})
        if "hysteresis" in s:
            print("alpha_c:", s["alpha_c"], "| invalid rate:", round(s["invalid_rate_hysteresis"], 3), "| VERDICT:", s["verdict"])
            for key, h in s["hysteresis"].items():
                print(f"  {key}: H median {h['median_H']:.3f} CI {tuple(round(c, 3) for c in h['H_ci'])} | A mean {h['mean_A']:.3f} CI "
                      f"{tuple(round(c, 3) for c in h['A_ci'])} | up {h['median_a_up']} down {h['median_a_down']} | no-switch {h['no_switch_up']} "
                      f"stuck {h['stuck']} dwell {h['mean_dwell_after_release']:.2f}")
        for T, v in s.get("escape", {}).items():
            print(f"  escape T={T}: entered {v['entered']}/{v['runs']} events {v['events']} exposure {v['exposure']} k={v['k']:.4f} "
                  f"CI ({v['k_ci'][0]:.4f},{v['k_ci'][1]:.4f}) invalid {v['invalid_rate']:.2f} median event {v['median_event']}")
        print("  arrhenius:", s.get("arrhenius"))
