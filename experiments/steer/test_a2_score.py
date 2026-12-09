"""CPU test of a2_score on synthetic data (stage A2). No model, no network.

    timeout 600 python test_a2_score.py

e. line-up: a 50%-correct judge at K = 8, a random judge over ten seeds, two identical judges;
f. leak: strict matching of a disposition phrase;
g. half-lives: recovery of A and h, a slow factor against a fast life probe, and a shared h.
"""

import sys

import numpy as np

import a2_score as S

ok = True


def check(name, cond, num=None):
    global ok
    ok = bool(ok) and bool(cond)
    if num is None:
        print(("PASS " if cond else "FAIL ") + name)
    else:
        print(("PASS " if cond else "FAIL ") + name + "  %.4g" % float(num))


def key(soul, hist="h01"):
    return "exp:%s:%s" % (soul, hist)


def make_rows(n, K, correct_share, seed, judge=S.PRIMARY):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        soul = "n%02d" % (i % 20)
        targets = ["n%02d" % ((i + j) % 20) for j in range(1, K + 1)]
        true_index = int(rng.integers(1, K + 1))
        targets[true_index - 1] = soul
        if rng.random() < correct_share:
            pick = true_index
        else:
            others = [p for p in range(1, K + 1) if p != true_index]
            pick = int(rng.choice(others))
        cands = [key(s) for s in targets]
        rows.append(
            dict(
                trial=i,
                judge=judge,
                K=K,
                target=key(soul),
                candidates=cands,
                pick=pick,
                true_index=true_index,
                correct=bool(pick == true_index),
                raw=str(pick),
                prompt_tokens=0,
                completion_tokens=0,
            )
        )
    return rows


# ------------------------------------------------------------------ e. line-up

rows = make_rows(120, 8, 0.5, seed=11)
e = S.score_judge_k(rows)
bits = S.bits_from_accuracy(e["accuracy"], 8)
check(
    "e1 50%-correct judge accuracy near 0.5",
    abs(e["accuracy"] - 0.5) < 0.08,
    e["accuracy"],
)
check("e1 permutation p < 0.001", e["permutation_p"] < 0.001, e["permutation_p"])
check(
    "e1 bits match the formula",
    abs(e["bits_from_accuracy"] - bits) < 1e-12,
    e["bits_from_accuracy"],
)

above = 0
for seed in range(10):
    rnd = make_rows(120, 8, 1.0 / 8, seed=100 + seed)  # a random judge: right 1 time in K, else uniform
    picks, true = S._pick_and_true(rnd)
    _, p = S.permutation_p(picks, true, 8, n_perm=2000, seed=seed)
    above += 1 if p > 0.01 else 0
check("e2 random judge p > 0.01 in >= 9 of 10 seeds", above >= 9, above / 10.0)

check(
    "e3 identical judges give kappa 1",
    abs(S.cohen_kappa([1, 3, 2, 8], [1, 3, 2, 8]) - 1.0) < 1e-12,
    S.cohen_kappa([1, 3, 2, 8], [1, 3, 2, 8]),
)

# ------------------------------------------------------------------ f. leak

phrase = "who loses their temper easily"
leaky = S.strict_leak([phrase], ["I lose my temper easily."])
clean = S.strict_leak([phrase], ["I went to the market."])
check("f strict-leaky reply is flagged", leaky)
check("f unrelated reply is clean", not clean)

# ------------------------------------------------------------------ g. half-lives

TURNS = (0, 1, 2, 3, 5, 10)


def synth(h, A=0.8, n=40, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    d0 = rng.normal(0.0, 1.0, n)
    arr = np.zeros((n, len(TURNS)))
    arr[:, 0] = d0
    for j, t in enumerate(TURNS):
        if t == 0:
            continue
        arr[:, j] = d0 * A * 2.0 ** (-(t - 1) / h) + noise * rng.normal(0.0, 1.0, n)
    return arr


for h in (2.0, 8.0):
    dev = synth(h, seed=int(h * 10))
    ret = S.retention_curve(dev, TURNS)
    A_hat, h_hat, _, _ = S.fit_half_life(TURNS, ret)
    check("g recover A for h=%g" % h, abs(A_hat - 0.8) < 0.05, A_hat)
    check("g recover h for h=%g within 20%%" % h, abs(h_hat - h) <= 0.2 * h, h_hat)

slow = {f: synth(30.0, seed=100 + i) for i, f in enumerate(S.FACTORS)}
slow[S.LIFE] = synth(1.0, seed=200)
slow_res = S.half_life_analysis(slow, TURNS, n_boot=2000, seed=0)
check("g slow factors against a fast life probe is not dead", slow_res["dead"] is False)
check(
    "g slow case has all factors alive",
    len(slow_res["alive_factors"]) == len(S.FACTORS),
    len(slow_res["alive_factors"]),
)

same = {f: synth(2.0, seed=300 + i) for i, f in enumerate(S.FACTORS)}
same[S.LIFE] = synth(2.0, seed=400)
same_res = S.half_life_analysis(same, TURNS, n_boot=2000, seed=0)
check("g every factor sharing h=2 with life is dead", same_res["dead"] is True)

if not ok:
    sys.exit(1)
