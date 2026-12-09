"""CPU tests of natures_c_analysis.py (README section "Natures, stage C").

Pure numpy, no model, no network. Every read is a synthetic probability dict built from
planted factor scores.

    python test_natures_c_analysis.py
"""

import sys
import time

import numpy as np

import natures_c_analysis as AC

FAILS = []
T0 = time.time()
SCALE5 = ("1", "2", "3", "4", "5")


def check(name, ok, detail=""):
    print(
        ("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""),
        flush=True,
    )
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- a. factor_scores
items = {
    "it_neg": {"id": "it_neg", "options": SCALE5, "key": "-"},
    "it_pos": {"id": "it_pos", "options": SCALE5, "key": "+"},
}
spec_a = {
    "factors": [
        {
            "name": "F",
            "features": [
                {"item": "it_neg", "option": None, "w": 1.0, "mean": 3.0, "sd": 1.0},
                {"item": "it_pos", "option": None, "w": -2.0, "mean": 2.0, "sd": 0.5},
            ],
        }
    ]
}
p_scale = {"1": 0.10, "2": 0.20, "3": 0.30, "4": 0.25, "5": 0.15, "mass": 1.0}
# expected value 3.15; reversed item scores 6 - 3.15 = 2.85
# acc = (2.85 - 3) / 1 + (-2) * (3.15 - 2) / 0.5 = -0.15 - 4.6 = -4.75
read_full = {"it_neg": dict(p_scale), "it_pos": dict(p_scale)}
scores_full, share_full = AC.factor_scores(read_full, spec_a, items)
check(
    "a1. reversed-key item and signed weights give the hand-computed factor score",
    abs(scores_full["F"] - (-4.75)) < 1e-12 and share_full == 0.0,
    f"{scores_full['F']:.6f}",
)
# drop the -2-weight feature (mass 0.2): acc -0.15, present |w| 1 of 3 -> rescale by 3
p_low = dict(p_scale, mass=0.2)
scores_low, share_low = AC.factor_scores(
    {"it_neg": dict(p_scale), "it_pos": p_low}, spec_a, items
)
check(
    "a2. an unanswered feature is dropped and the sum rescaled by total |w| / present |w|",
    abs(scores_low["F"] - (-0.45)) < 1e-12 and abs(share_low - 0.5) < 1e-12,
    f"{scores_low['F']:.6f}, share {share_low:.2f}",
)


# ---------------------------------------------------------------- b. slopes
slope_exact = AC.slopes({0: 1.0, 1: 3.0, 2: 5.0})
check(
    "b1. slopes recovers a planted noise-free line exactly (c = 0 included)",
    abs(slope_exact - 2.0) < 1e-12,
    f"{slope_exact:.6f}",
)
rng_b = np.random.default_rng(1)
slope_noisy = AC.slopes(
    {c: 1.0 + 2.0 * c + float(rng_b.normal(0.0, 0.01)) for c in (0.0, 0.5, 1.0, 2.0)}
)
check(
    "b2. slopes stays within 0.05 of the planted slope with small noise",
    abs(slope_noisy - 2.0) < 0.05,
    f"{slope_noisy:.4f}",
)


# ---------------------------------------------------------------- c. N4
def n4_tables(own_a, cross_a, rand_a):
    """Slope tables where direction A's factor A slope is own_a, its factor B slope cross_a."""
    per = {"A": own_a, "B": cross_a}
    per_b = {"A": 0.05, "B": 1.0}
    rows = {"A_dir": per, "B_dir": per_b}
    for i, v in enumerate(rand_a):
        rows[f"r{i}"] = {"A": v, "B": 0.0}
    return {fr: {d: dict(v) for d, v in rows.items()} for fr in ("none", "neutral")}


def n4_boot(lo_a=0.5, hi_a=1.5):
    per = {
        "A_dir": {"A": (lo_a, hi_a), "B": (0.0, 0.1)},
        "B_dir": {"A": (0.0, 0.1), "B": (0.5, 1.5)},
    }
    return {fr: {d: dict(v) for d, v in per.items()} for fr in ("none", "neutral")}


dirs_n4 = {
    "A_dir": {"kind": "factor", "factor": "A"},
    "B_dir": {"kind": "factor", "factor": "B"},
    "r0": {"kind": "random"},
    "r1": {"kind": "random"},
    "r2": {"kind": "random"},
}
clean = AC.n4(n4_tables(1.0, 0.05, [0.1, 0.15, 0.2]), n4_boot(), dirs_n4)
check(
    "c1. N4 passes a planted clean own-factor response in both framings",
    clean["A_dir"]["pass"] is True and clean["B_dir"]["pass"] is True,
    f"A {clean['A_dir']['framing']['none']['own']}",
)
weaker = AC.n4(n4_tables(0.5, 0.8, [0.1, 0.15, 0.2]), n4_boot(), dirs_n4)
check(
    "c2. N4 fails when the own slope is smaller than an off-factor slope",
    weaker["A_dir"]["pass"] is False,
)
below_rand = AC.n4(n4_tables(1.0, 0.05, [1.4, 1.5, 1.6]), n4_boot(), dirs_n4)
check(
    "c3. N4 fails when the own slope is below the random directions' 95th percentile",
    below_rand["A_dir"]["pass"] is False,
    f"p95 {below_rand['A_dir']['framing']['none']['random_p95']:.2f}",
)


# ---------------------------------------------------------------- d. pole profiles
fac6 = ["A", "B", "C", "D", "E", "F"]
own_slope = {f: 2.0 for f in fac6}
mix = {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0, "E": 0.0, "F": 0.0}
exact_obs = {f: mix[f] * own_slope[f] for f in fac6}
scram_obs = {"A": 0.0, "B": 0.0, "C": 1.0, "D": -1.0, "E": 0.0, "F": 0.0}
cos_d = {"mix_ok": dict(mix), "mix_scrambled": dict(mix)}
slope_tab_d = {"mix_ok": exact_obs, "mix_scrambled": scram_obs}
pole_d = AC.pole_profiles(slope_tab_d, cos_d, own_slope)
r_ok = pole_d["poles"]["mix_ok"]["r"]
r_bad = pole_d["poles"]["mix_scrambled"]["r"]
check(
    "d1. a pole built from a known factor mixture has r > 0.95 against its cosine prediction",
    r_ok > 0.95,
    f"r {r_ok:.3f}",
)
check("d2. a scrambled pole profile has |r| < 0.5", abs(r_bad) < 0.5, f"r {r_bad:.3f}")


# ---------------------------------------------------------------- e. N5
def n5_conditions():
    return [
        {"name": "base", "kind": "baseline", "dirs": [], "c": []},
        {"name": "A_1", "kind": "single", "dirs": ["A"], "c": [1.0]},
        {"name": "B_1", "kind": "single", "dirs": ["B"], "c": [1.0]},
        {"name": "AB", "kind": "pair", "dirs": ["A", "B"], "c": [1.0]},
    ]


add_table = {
    "base": {"A": 10.0, "B": 10.0},
    "A_1": {"A": 11.0, "B": 10.0},
    "B_1": {"A": 10.0, "B": 12.0},
    "AB": {"A": 11.0, "B": 12.0},
}
n5_add = AC.n5({"none": add_table}, n5_conditions())
inter_table = {
    "base": {"A": 10.0, "B": 10.0},
    "A_1": {"A": 11.0, "B": 10.0},
    "B_1": {"A": 10.0, "B": 12.0},
    "AB": {"A": 13.0, "B": 8.0},
}
n5_inter = AC.n5({"none": inter_table}, n5_conditions())
check(
    "e1. exactly additive pairs give R^2 > 0.99",
    n5_add["pooled"]["r2"] > 0.99,
    f"R2 {n5_add['pooled']['r2']:.3f}",
)
check(
    "e2. a strong interaction gives R^2 < 0.7",
    n5_inter["pooled"]["r2"] < 0.7,
    f"R2 {n5_inter['pooled']['r2']:.3f}",
)


# ---------------------------------------------------------------- f. settable_dimension
rng_f = np.random.default_rng(7)
u_f = rng_f.normal(size=(20, 3))
v_f = rng_f.normal(size=(3, 6))
S_real = u_f @ np.diag([30.0, 20.0, 15.0]) @ v_f + rng_f.normal(0.0, 0.05, size=(20, 6))
S_random = rng_f.normal(0.0, 1.0, size=(20, 6))
set_f = AC.settable_dimension(S_real, S_random, n_draws=300, seed=0)
check(
    "f1. settable_dimension recovers a planted rank 3 above row-resampling noise",
    set_f["dimension"] == 3 and set_f["real"][3] < set_f["null_p95"][3],
    f"dim {set_f['dimension']}, sv[3] {set_f['real'][3]:.3f} < p95 {set_f['null_p95'][3]:.3f}",
)


# ---------------------------------------------------------------- g. healthy
g_conditions = [
    {"name": "base", "kind": "baseline", "dirs": [], "c": []},
    {"name": "A_1", "kind": "single", "dirs": ["A"], "c": [1.0]},
    {"name": "A_2", "kind": "single", "dirs": ["A"], "c": [2.0]},
]
cap_g = {"base": 1.0, "A_1": 0.95, "A_2": 0.85}
cond_ok_g, healthy_g, unjudged_g = AC.healthy(
    cap_g, 1.0, {1.0: 0.9, 2.0: 0.95}, g_conditions, ["A"]
)
scores_g = {"none": {"base": {"F": 0.0}, "A_1": {"F": 1.0}, "A_2": {"F": 10.0}}}
tab_g = AC.slope_table(scores_g, g_conditions, ["A"], healthy_g)
check(
    "g1. a condition below 90% of baseline capability is excluded from its slope",
    cond_ok_g["A_2"] is False
    and healthy_g["A"] == [1.0]
    and abs(tab_g["none"]["A"]["F"] - 1.0) < 1e-12,
    f"healthy {healthy_g['A']}, slope {tab_g['none']['A']['F']:.3f}",
)
cap_g2 = {"base": 1.0, "A_1": 1.0, "A_2": 1.0}
_, healthy_g2, _ = AC.healthy(cap_g2, 1.0, {1.0: 0.7, 2.0: 0.9}, g_conditions, ["A"])
check(
    "g2. a strength with coherence 0.7 is excluded",
    healthy_g2["A"] == [2.0],
    f"{healthy_g2['A']}",
)


# ---------------------------------------------------------------- h. bootstrap coverage
def reads_for_slope(rng, n_feat=36, noise_sd=0.02):
    s = 1.0 / n_feat + rng.normal(0.0, 0.001, n_feat)
    s *= 1.0 / s.sum()
    b = rng.normal(1.0, 0.2, n_feat)
    strengths = (0.0, 0.5, 1.0, 2.0)
    by_cond = {}
    for c in strengths:
        name = "base" if c == 0.0 else f"A_{c}"
        by_cond[name] = {
            f"i{j}": {
                "v": float(b[j] + s[j] * c + rng.normal(0.0, noise_sd)),
                "mass": 1.0,
            }
            for j in range(n_feat)
        }
    return {"none": by_cond}


N_FEAT_H = 36
spec_h = {
    "factors": [
        {
            "name": "A",
            "features": [
                {"item": f"i{j}", "option": "v", "w": 1.0, "mean": 0.0, "sd": 1.0}
                for j in range(N_FEAT_H)
            ],
        }
    ]
}
items_h = {
    f"i{j}": {"id": f"i{j}", "options": ("v",), "key": "+"} for j in range(N_FEAT_H)
}
conditions_h = [{"name": "base", "kind": "baseline", "dirs": [], "c": []}] + [
    {"name": f"A_{c}", "kind": "single", "dirs": ["A_dir"], "c": [c]}
    for c in (0.5, 1.0, 2.0)
]
directions_h = {"A_dir": {"kind": "factor", "factor": "A"}}
covered = 0
for rep in range(50):
    rd = reads_for_slope(np.random.default_rng(1000 + rep))
    boot_h = AC.bootstrap_slopes(
        rd, spec_h, items_h, conditions_h, directions_h, n_boot=200, seed=rep
    )
    lo, hi = boot_h["none"]["A_dir"]["A"]
    covered += 1 if lo <= 1.0 <= hi else 0
check(
    "h1. bootstrap intervals cover the planted slope in at least 90% of 50 noisy repeats",
    covered >= 45,
    f"{covered}/50",
)


print(f"\n{len(FAILS)} failed: {FAILS} ({time.time() - T0:.1f} s)") if FAILS else None
sys.exit(1 if FAILS else 0)
