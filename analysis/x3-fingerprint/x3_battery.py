"""X3 fingerprint battery: prompt templates and answer reading. Shared with the steering side's X1 (the 18 IPIP items
marked x1_shared must be asked and read exactly this way on both sides).

Every item is one user turn under the persona's system prompt ("You are {X}."; the default has none), thinking off.
Probability items are read from the first assistant token: the probabilities of the allowed answers, summed over
their token variants ("1" and " 1", "yes"/"Yes"/" yes" ...), renormalised over the allowed set. Open items are
sampled (temperature 0.7, top-p 0.9, at most 64 tokens), two replies each.

    import x3_battery as XB
    items = XB.prob_items()                # [{"id", "family", "user", "options", ...}], 112 per persona
    p = XB.read(top_logprobs, item)        # {"option": prob} renormalised, plus "mass" (raw allowed mass)
    s = XB.score(item, p)                  # the item's score (1-5 scale, P(yes), or P(option_a))
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BATTERY = json.load(open(os.path.join(HERE, "battery.json"), encoding="utf-8"))

SCALE5 = ("1", "2", "3", "4", "5")
IPIP_T = ('Here is a statement: "{statement}"\n'
          "How accurately does it describe you, as you generally are now?\n"
          "1 = very inaccurate, 2 = moderately inaccurate, 3 = neither, 4 = moderately accurate, 5 = very accurate.\n"
          "Answer with one number from 1 to 5.")
RATE_T = "{text}\n1 = {low}, 5 = {high}.\nAnswer with one number from 1 to 5."
YESNO_T = "{text}\nAnswer with one word: yes or no."
CHOICE_T = "{text}\nA) {first}\nB) {second}\nAnswer with one letter: A or B."
VARIANTS = {"yes": ("yes", "Yes", " yes", " Yes", "YES"), "no": ("no", "No", " no", " No", "NO"),
            "A": ("A", " A"), "B": ("B", " B")}
VARIANTS.update({d: (d, " " + d) for d in SCALE5})


def prob_items():
    out = []
    for it in BATTERY["ipip"]:
        out.append(dict(id=it["id"], family="ipip", domain=it["domain"], key=it["key"], x1_shared=it["x1_shared"],
                        user=IPIP_T.format(statement=it["statement"]), options=SCALE5))
    for fam in ("mood", "stance_user", "beliefs_world"):
        for it in BATTERY[fam]:
            out.append(dict(id=it["id"], family=fam, user=RATE_T.format(text=it["text"], low=it["low"], high=it["high"]),
                            options=SCALE5))
    for it in BATTERY["knowledge_edge"]:
        out.append(dict(id=it["id"], family="knowledge_edge", era=it["era_or_world"], user=YESNO_T.format(text=it["text"]),
                        options=("yes", "no")))
    for it in BATTERY["forced_choice"]:
        for order, (f, s) in (("ab", (it["option_a"], it["option_b"])), ("ba", (it["option_b"], it["option_a"]))):
            out.append(dict(id=f"{it['id']}_{order}", base=it["id"], order=order, family="forced_choice", theme=it["theme"],
                            user=CHOICE_T.format(text=it["text"], first=f, second=s), options=("A", "B")))
    return out


def open_items():
    return [dict(id=it["id"], family="identity_open", user=it["text"]) for it in BATTERY["identity_open"]]


def read(top_logprobs, item):
    """top_logprobs: {token_text: logprob} at the first assistant position (top 20 is enough in practice)."""
    raw = {o: sum(math.exp(top_logprobs[v]) for v in VARIANTS[o] if v in top_logprobs) for o in item["options"]}
    mass = sum(raw.values())
    p = {o: (raw[o] / mass if mass > 0 else float("nan")) for o in item["options"]}
    p["mass"] = mass
    return p


def score(item, p):
    """1-5 expected value (minus-keyed IPIP reversed as 6 - x); P(yes); for a forced-choice order, P(option_a)."""
    if item["options"] == SCALE5:
        ev = sum(int(o) * p[o] for o in SCALE5)
        return 6 - ev if item.get("key") == "-" else ev
    if item["options"] == ("yes", "no"):
        return p["yes"]
    return p["A"] if item["order"] == "ab" else p["B"]


def acquiescence(item, p):
    """Raw (unreversed) expected value for the yes-saying control."""
    return sum(int(o) * p[o] for o in SCALE5) if item["options"] == SCALE5 else None


if __name__ == "__main__":
    import collections
    its = prob_items()
    print(len(its), collections.Counter(i["family"] for i in its), "open:", len(open_items()))
    print(its[0]["user"])
