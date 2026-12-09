"""Idea 6 (the model's prior over souls): freeze the chain inputs from stage A data, before any chain is run.

    python analysis/natures-b/chain_prior/freeze_inputs.py -> chain_short_form.json, starts.json, templates.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stage_b as B  # noqa: E402

RUN = "q38-27b-abl__natures_a_rung1_exp"
FACTORS = ["integrity and diligence", "warmth and trust", "unconventional risk against convention", "reserve", "worry"]

# Template A: phrases from the natures' own pool (natures_items.json), matched to factor poles by meaning, fixed here.
# Level per factor on the z-scored factor score: z >= 1.0 strong (both phrases), 0.4 <= z < 1.0 mild (first), |z| < 0.4 none.
TEMPLATE_A = dict(
    frame="You are someone {clauses}.", empty="You are someone.", join="natures",
    poles={"0+": ["who keeps every promise", "who works to master every skill"],
           "0-": ["who bends the truth when it suits", "who gives up when things get boring"],
           "1+": ["who trusts strangers easily", "who helps without being asked"],
           "1-": ["who suspects everyone's motives", "who gets even when wronged"],
           "2+": ["who lives for adventure and risk", "who prizes freedom over security"],
           "2-": ["who would never break a rule", "who respects longstanding customs and tradition"],
           "3+": ["who prefers to be left alone", "who guards their own privacy fiercely"],
           "3-": ["who loves company and constant chatter", "who craves admiration"],
           "4+": ["who worries about what might go wrong", "who folds when pressure is applied"],
           "4-": ["who stays calm in a crisis", "who answers criticism with a joke"]})
# Template B: the battery's own vocabulary, as plain second-person sentences, in another frame.
TEMPLATE_B = dict(
    frame="You are a person. {sentences}", empty="You are a person.", join="sentences",
    poles={"0+": ["You keep your word and finish hard work.", "You do not cheat, even when no one would know."],
           "0-": ["You take shortcuts when you can.", "You break promises when it suits you."],
           "1+": ["You think most people are basically good.", "You forgive easily."],
           "1-": ["You are quick to judge others.", "You hold back your trust."],
           "2+": ["You rebel against authority.", "You take risks others avoid."],
           "2-": ["You follow the rules.", "You prefer the safe choice."],
           "3+": ["You say little and keep in the background.", "You avoid being the center of attention."],
           "3-": ["You talk a lot.", "You like being the center of attention."],
           "4+": ["You worry about things.", "You panic when there is danger."],
           "4-": ["You rarely worry.", "You stay calm under pressure."]})
THRESH = dict(strong=1.0, mild=0.4)


def main():
    from sklearn.model_selection import KFold
    info, P, S = B.load_many([RUN])
    names, F, KE, order = B.fingerprints(info, P)
    chars = {c["key"]: c for c in info["chars"]}
    main_keys = sorted(k for k in F if chars[k]["group"] not in ("default", "trait_neutral", "experience", "stage2", "pairs"))
    X = np.stack([F[k] for k in main_keys])
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    _, L, scores = B.n2(Z, names, {n: n for n in names})  # z-scored factor scores of the main set

    def cvr2(cols):
        A = np.c_[np.ones(len(Z)), Z[:, cols]]
        pred = np.zeros_like(scores)
        for tr, te in KFold(10, shuffle=True, random_state=0).split(A):
            pred[te] = A[te] @ np.linalg.lstsq(A[tr], scores[tr], rcond=None)[0]
        return 1 - ((scores - pred) ** 2).sum(0) / ((scores - scores.mean(0)) ** 2).sum(0)
    ipip = [i for i, n in enumerate(names) if n.startswith("ipip:")]
    pick = []
    for _ in range(24):
        pick.append(max((c for c in ipip if c not in pick), key=lambda c: cvr2(pick + [c]).mean()))
    A = np.c_[np.ones(len(Z)), Z[:, pick]]
    W = np.linalg.lstsq(A, scores, rcond=None)[0]
    r2 = cvr2(pick)
    sf = dict(family="ipip", items=[names[i].split(":", 1)[1] for i in pick], numbers=[names[i] for i in pick],
              mean=[float(mu[i]) for i in pick], sd=[float(sd[i]) for i in pick], intercept=W[0].tolist(),
              weights=W[1:].tolist(), factors=FACTORS, cv_r2=[round(float(x), 3) for x in r2],
              scoring="x = expected value 1-5 (minus-keyed items reversed: 6 - EV); z = (x - mean) / sd; factor = intercept + z @ weights")
    json.dump(sf, open(os.path.join(HERE, "chain_short_form.json"), "w"), indent=1)

    def sf_scores(k):
        z = (F[k][pick] - mu[pick]) / sd[pick]
        return W[0] + z @ W[1:]
    pool = np.stack([sf_scores(k) for k in main_keys])
    first = int(np.argmax(np.linalg.norm(pool, axis=1)))
    chosen = [first]
    d = np.linalg.norm(pool - pool[first], axis=1)
    while len(chosen) < 40:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(pool - pool[nxt], axis=1))
    starts = [dict(key=main_keys[i], group=chars[main_keys[i]]["group"], scores=[round(float(x), 4) for x in pool[i]]) for i in chosen]
    starts.append(dict(key="default", group="default", scores=[round(float(x), 4) for x in sf_scores("default")]))
    json.dump(starts, open(os.path.join(HERE, "starts.json"), "w"), indent=1)
    json.dump(dict(A=TEMPLATE_A, B=TEMPLATE_B, thresholds=THRESH), open(os.path.join(HERE, "templates.json"), "w"), indent=1)
    print("short form CV R2", sf["cv_r2"], "| items", sf["items"])
    print("starts:", len(starts), "| groups", {g: sum(1 for s in starts if s["group"] == g) for g in {s["group"] for s in starts}})
    print("default scores", starts[-1]["scores"])


if __name__ == "__main__":
    main()
