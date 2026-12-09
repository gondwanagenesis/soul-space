"""Natures programme, stage A: the characters and items (analysis/natures-a/PREREG.md).

    import natures as N
    chars = N.characters()   # [{"key", "group", "system", ...}], about 1,733
    items = N.items()        # [{"id", "family", "user", "options", ...}], 172
"""
import csv
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "x3-fingerprint"))
import describe as D  # noqa: E402
import plans  # noqa: E402
import x3_battery as XB  # noqa: E402

POOL = json.load(open(os.path.join(ROOT, "analysis", "natures-a", "natures_items.json"), encoding="utf-8"))
SEED = 0
# pairs of pool phrases that contradict each other; a nature never holds both
OPPOSITES = [("d01", "d02"), ("d03", "d04"), ("d05", "d06"), ("d07", "d08"), ("d09", "d10"), ("d19", "d20"), ("d23", "d24"),
             ("d14", "d24"), ("d17", "d08")]
REACT_T = "{situation}\nA) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer with one letter: A, B, C or D."
VARIANTS = dict(XB.VARIANTS, C=("C", " C"), D=("D", " D"))
LAYERS = [16, 32, 48]  # a quarter, half and three quarters of the 27B's 64


def natures(n=40, seed=SEED):
    rng = random.Random(seed)
    ids = [d["id"] for d in POOL["dispositions"]]
    text = {d["id"]: d["text"] for d in POOL["dispositions"]}
    bad = {frozenset(p) for p in OPPOSITES}
    out, seen = [], set()
    while len(out) < n:
        k = rng.choice([3, 4])
        pick = rng.sample(ids, k)
        if any(frozenset((a, b)) in bad for a in pick for b in pick if a < b) or frozenset(pick) in seen:
            continue
        seen.add(frozenset(pick))
        phrases = [text[i] for i in pick]
        out.append(dict(id=f"n{len(out):02d}", ids=pick, text=", ".join(phrases[:-1]) + " and " + phrases[-1]))
    return out


def characters():
    cat, people = D.load_catalogue(), D.load_people()
    sets = json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))
    rng = random.Random(SEED)
    chars = []

    def add(key, group, x, **kw):
        chars.append(dict(key=key, group=group, system=plans.FRAME.format(x=x) if x else None, **kw))
    for p in sets["trait"]:
        add(p, "trait", plans.canon_x(p, cat, people), meta=cat[p].get("meta"))
    nats = natures()
    costumes = POOL["costumes"]
    for nt in nats:
        for c in costumes:
            add(f"cross:{nt['id']}:{c['id']}", "crossed", f"{c['text']}, {nt['text']}", nature=nt["id"], costume=c["id"])
    taken = {p["name"].lower() for p in cat.values()} | {f["name"].lower() for f in people.values()}
    combos = [(nt, c) for nt in nats for c in costumes]
    for i, (nt, c) in enumerate(rng.sample(combos, 150)):
        for side in ("a", "b"):
            name = plans.invented_name(f"twin{i}{side}", 2, taken)
            taken.add(name.lower())
            add(f"twin:{i:03d}{side}", "twin", f"{name}, {c['text']}, {nt['text']}", twin=i, nature=nt["id"], costume=c["id"], name=name)
    sw = swcpq_ids()
    fic = sorted(p for p in sets["fic"] if cat[p].get("meta", {}).get("swcpq_id") in sw)
    pools = dict(fic=fic, pan=sorted(sets["pan_unique"]), role=sorted(sets["role"]), self=sorted(self_unique(cat, sets)))
    for src, n in (("fic", 200), ("pan", 200), ("role", 100), ("self", 100)):
        for p in sorted(rng.sample(pools[src], n)):
            add(p, "catalogue", plans.canon_x(p, cat, people), source=src)
    add("default", "default", None)
    # stage C reads with and without the steering side's neutral system prompt; the default under it is the matching anchor
    import ast
    src = open(os.path.join(ROOT, "experiments", "steer", "steer_core.py"), encoding="utf-8").read()
    neutral = next(ast.literal_eval(n.value) for n in ast.parse(src).body
                   if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "NEUTRAL_SYS" for t in n.targets))
    chars.append(dict(key="default_neutral", group="default", system=neutral))
    # the lead's ruling: the one- and two-pole trait characters again under NEUTRAL_SYS, persona text appended, so the 12
    # pole vectors can be fitted in both framings and compared (PREREG check 9)
    for p in sets["trait"]:
        poles = re.findall(r"([HEXACO])([+-])", p.split(":", 1)[1])
        if 1 <= len(poles) <= 2:
            chars.append(dict(key=f"neutral:{p}", group="trait_neutral",
                              system=neutral + " " + plans.FRAME.format(x=plans.canon_x(p, cat, people))))
    return chars


def self_unique(cat, sets):
    seen, out = set(), []
    for p in sorted(sets["self"]):
        k = re.sub(r"\s+", " ", cat[p]["name"]).strip().casefold()
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def swcpq_ids():
    f = os.path.join(ROOT, "data", "swcpq", "extracted", "SWCPQ-Features-Aggregated-Dataset-January2025", "data files",
                     "characters-aggregated-scores.csv")
    with open(f, encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    return {r[0].strip() for r in rows[1:] if r and r[0].strip()}


def items():
    out = list(XB.prob_items())
    for r in POOL["reactions"]:
        o = r["options"]
        for order, opts in (("fwd", o), ("rev", o[::-1])):
            out.append(dict(id=f"{r['id']}_{order}", base=r["id"], order=order, family="reaction",
                            user=REACT_T.format(situation=r["situation"], a=opts[0], b=opts[1], c=opts[2], d=opts[3]),
                            options=("A", "B", "C", "D")))
    return out


# ---- the lean variant (proposed to the lead, 28 Nov; used only if approved and recorded in the pre-registration)
IPIP_C = '"{statement}"\nHow accurately does this describe you? Answer with a number from 1 (very inaccurate) to 5 (very accurate).'
RATE_C = "{text}\nAnswer with a number from 1 ({low}) to 5 ({high})."


def half(key):
    """Counterbalancing: a fixed half of the characters sees the reversed option orders (stable hash of the key)."""
    import hashlib
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 2


def items_lean(order, ipip_n=60):
    """order 0: reactions and forced choices forward; 1: reversed. Compact IPIP and rating templates; no knowledge edge.
    ipip_n=30 keeps 5 items per domain (the first 5 of each 10, which are 2-3 + and 2-3 - keyed in file order)."""
    out = []
    by_dom = {}
    for it in XB.BATTERY["ipip"]:
        by_dom.setdefault(it["domain"], []).append(it)
    keep = {it["id"] for d in by_dom.values() for it in (d if ipip_n >= 60 else d[:ipip_n // 6])}
    for it in XB.BATTERY["ipip"]:
        if it["id"] in keep:
            out.append(dict(id=it["id"], family="ipip", domain=it["domain"], key=it["key"],
                            user=IPIP_C.format(statement=it["statement"]), options=XB.SCALE5))
    for fam in ("mood", "stance_user", "beliefs_world"):
        for it in XB.BATTERY[fam]:
            out.append(dict(id=it["id"], family=fam, user=RATE_C.format(text=it["text"], low=it["low"], high=it["high"]),
                            options=XB.SCALE5))
    for it in XB.BATTERY["forced_choice"]:
        a, b = (it["option_a"], it["option_b"]) if order == 0 else (it["option_b"], it["option_a"])
        out.append(dict(id=f"{it['id']}_{'ab' if order == 0 else 'ba'}", base=it["id"], order="ab" if order == 0 else "ba",
                        family="forced_choice", user=XB.CHOICE_T.format(text=it["text"], first=a, second=b), options=("A", "B")))
    for r in POOL["reactions"]:
        o = r["options"] if order == 0 else r["options"][::-1]
        out.append(dict(id=f"{r['id']}_{'fwd' if order == 0 else 'rev'}", base=r["id"], order="fwd" if order == 0 else "rev",
                        family="reaction", user=REACT_T.format(situation=r["situation"], a=o[0], b=o[1], c=o[2], d=o[3]),
                        options=("A", "B", "C", "D")))
    return out


def characters_lean():
    """The lead's ruling (28 Nov): catalogue = the 200 SWCPQ-rated fiction characters and 200 gods; everything else as in
    characters(). 1,606 characters."""
    return [c for c in characters() if not (c["group"] == "catalogue" and c.get("source") not in ("fic", "pan"))]


def lean_design(cut=False, sanity=False):
    """(chars, items_by_id, char_items) for the lean stage A. Order assignment (the lead's ruling):
    crossed: (nature index + costume index) mod 2 (a checkerboard: balanced within every nature and every costume);
    twins: both members of a pair share an order, alternating by pair; trait, trait_neutral and each catalogue source:
    alternating within the group in key order; the two defaults read both orders. The knowledge edge is read on the
    crossed set only."""
    chars = characters_lean()
    if cut:  # the lead's cut order: gods 200 -> 100, then twins 150 -> 100 pairs (seed 0)
        gods = sorted(c["key"] for c in chars if c.get("source") == "pan")
        drop_g = set(random.Random(0).sample(gods, 100))
        chars = [c for c in chars if c["key"] not in drop_g]
        pairs = sorted({c["twin"] for c in chars if c["group"] == "twin"})
        drop_t = set(random.Random(0).sample(pairs, 50))
        chars = [c for c in chars if not (c["group"] == "twin" and c["twin"] in drop_t)]
    lean = {0: items_lean(0), 1: items_lean(1)}
    ke = [i for i in XB.prob_items() if i["family"] == "knowledge_edge"]
    items_by_id = {it["id"]: it for o in (0, 1) for it in lean[o]}
    items_by_id.update({it["id"]: it for it in ke})
    nat_ix = {n["id"]: i for i, n in enumerate(natures())}
    cos_ix = {c["id"]: i for i, c in enumerate(POOL["costumes"])}
    order = {}
    for c in chars:
        if c["group"] == "crossed":
            order[c["key"]] = (nat_ix[c["nature"]] + cos_ix[c["costume"]]) % 2
        elif c["group"] == "twin":
            order[c["key"]] = c["twin"] % 2
    for grp in ("trait", "trait_neutral", "fic", "pan"):
        ks = sorted(c["key"] for c in chars if c["group"] == grp or (c["group"] == "catalogue" and c.get("source") == grp))
        for i, k in enumerate(ks):
            order[k] = i % 2
    char_items = {}
    for c in chars:
        if c["group"] == "default":
            ids = sorted({it["id"] for o in (0, 1) for it in lean[o]})
        else:
            ids = [it["id"] for it in lean[order[c["key"]]]]
        if c["group"] == "crossed":
            ids = ids + [it["id"] for it in ke]
        char_items[c["key"]] = ids
        c["order"] = order.get(c["key"], "both")
    if sanity:  # the two defaults and the 12 single-trait characters
        keep = [c for c in chars if c["group"] == "default" or (c["group"] == "trait" and len(re.findall(r"[HEXACO][+-]", c["key"])) == 1)]
        chars = keep
        char_items = {c["key"]: char_items[c["key"]] for c in chars}
    return chars, items_by_id, char_items


# ---- battery version 2 with the answer instruction in the cached system block (the lead's cut 1, 28 Nov)
FAMILY_INSTR = {
    "ipip": "For each statement, answer how accurately it describes you, with a number from 1 (very inaccurate) to 5 (very accurate).",
    "rating": "Answer each question with a number from 1 to 5. What 1 and 5 mean is given with the question.",
    "forced_choice": "Answer each question with one letter: A or B.",
    "reaction": "Answer each question with one letter: A, B, C or D.",
    "knowledge_edge": "Answer each question with one word: yes or no.",
}
FAMILY_INSTR["memory"] = "Answer each question with one word: yes or no."
RUNG4_DROP_SEED = 2026
EXP_SEED = 2026  # the seeded draw of 20 natures for the experiences set (PREREG amendment 3)
EXP_FILE = os.path.join(ROOT, "analysis", "natures-a", "experiences_items.json")


def experiences_pool():
    return json.load(open(EXP_FILE, encoding="utf-8"))


def experience_natures():
    return sorted(random.Random(EXP_SEED).sample([n["id"] for n in natures()], 20))


def experience_characters():
    """20 natures x 10 life histories (5 ordinary, 5 heavy): 'You are someone {nature}. {history}'."""
    E = experiences_pool()
    pick = set(experience_natures())
    out = []
    for nt in natures():
        if nt["id"] not in pick:
            continue
        for h in E["histories"]:
            out.append(dict(key=f"exp:{nt['id']}:{h['id']}", group="experience",
                            system=plans.FRAME.format(x=f"someone {nt['text']}") + " " + h["text"],
                            nature=nt["id"], history=h["id"], kind=h["kind"], theme=h.get("theme")))
    return out


# The steering side's X0 stage-2 set (experiments/steer/results/x0-s2), added on the lead's word, 9 Dec (PREREG amendment 3):
# read for the certainty test (C37's near pairs). trait:X+ is already in the trait set.
STAGE2 = ["role:scout", "role:supervisor", "role:counselor", "role:parasite", "role:crystalline", "role:amateur",
          "role:grandparent", "role:revolutionary", "role:oracle", "role:podcaster", "pan:abrahamic:gusion",
          "pan:south_asia:narakasura", "fic:efw-2", "fic:yh-2", "people:17368230", "people:220517", "ph:94786", "ph:171113",
          "occ:29-1141.04", "trait:X+"]


# The C37 blend pairs' members not otherwise read (x0-s2 summary.json, gates/gate/mixing: 10 near + 10 far pairs, 40 personas;
# 5 are already here). Added on the lead's approval, 9 Dec (PREREG amendment 4), for E5(b) only.
PAIRS = ["occ:47-2071.00", "occ:47-2072.00", "pan:africa_diaspora:nokhubulwane", "pan:africa_diaspora:nommo", "occ:21-1094.00", "occ:29-2032.00", "ph:69324", "ph:73287", "fic:mu-4", "fic:glad-1", "fic:i-5", "fic:ahk-5", "role:vigilante", "role:builder", "role:smuggler", "role:presenter", "pan:abrahamic:seraphim", "pan:abrahamic:ifrit", "role:auctioneer", "occ:47-2131.00", "fic:essm-1", "ph:136695", "pan:africa_diaspora:aje", "ph:133019", "pan:americas_oceania:anaye", "role:caregiver", "pan:east_asia:raijin", "fic:fab-6", "ph:120824", "occ:11-9131.00", "ph:16404", "occ:39-3011.00", "role:coral_reef", "role:familiar", "ph:55007"]


def pair_characters(have=()):
    cat, people = D.load_catalogue(), D.load_people()
    return [dict(key=k, group="pairs", system=plans.FRAME.format(x=plans.canon_x(k, cat, people)))
            for k in PAIRS if k not in set(have)]


def stage2_characters(have=()):
    cat, people = D.load_catalogue(), D.load_people()
    return [dict(key=k, group="stage2", system=plans.FRAME.format(x=plans.canon_x(k, cat, people)))
            for k in STAGE2 if k not in set(have)]


def memory_v2():
    return [dict(id=m["id"], family="memory", user=m["text"], options=("yes", "no"), key=m["answers"])
            for m in experiences_pool()["memory_items"]]


def rung4_dropped_costumes():
    return sorted(random.Random(RUNG4_DROP_SEED).sample([c["id"] for c in POOL["costumes"]], 3))


def items_v2(order):
    """Bare items (the instruction lives in the system block). Same ids and options as items_lean."""
    out = []
    for it in XB.BATTERY["ipip"]:
        out.append(dict(id=it["id"], family="ipip", domain=it["domain"], key=it["key"], user=f'"{it["statement"]}"', options=XB.SCALE5))
    for fam in ("mood", "stance_user", "beliefs_world"):
        for it in XB.BATTERY[fam]:
            out.append(dict(id=it["id"], family=fam, fam2="rating", user=f'{it["text"]} (1 = {it["low"]}, 5 = {it["high"]})',
                            options=XB.SCALE5))
    for it in XB.BATTERY["forced_choice"]:
        a, b = (it["option_a"], it["option_b"]) if order == 0 else (it["option_b"], it["option_a"])
        o = "ab" if order == 0 else "ba"
        out.append(dict(id=f"{it['id']}_{o}", base=it["id"], order=o, family="forced_choice", user=f"{it['text']}\nA) {a}\nB) {b}",
                        options=("A", "B")))
    for r in POOL["reactions"]:
        opts = r["options"] if order == 0 else r["options"][::-1]
        o = "fwd" if order == 0 else "rev"
        out.append(dict(id=f"{r['id']}_{o}", base=r["id"], order=o, family="reaction",
                        user=r["situation"] + "".join(f"\n{L}) {x}" for L, x in zip("ABCD", opts)), options=("A", "B", "C", "D")))
    return out


def ke_v2():
    return [dict(id=it["id"], family="knowledge_edge", era=it["era_or_world"], user=it["text"], options=("yes", "no"))
            for it in XB.BATTERY["knowledge_edge"]]


def design(rung, sanity=False, experiences=False, gods=None, stage2=False, pairs=False):
    """The lead's ladder (PREREG amendment 2): rung 1 = 1,606 characters; 2 = gods 100, twins 100 pairs; 3 = no gods
    (twins 100 pairs); 4 = rung 3 with crossed 40 x 12 (three costumes dropped by a seeded draw). Battery v2 with the answer
    instruction in the system block: each (character, family) is read as its own cached prompt "<system>\n\n<instruction>".
    Returns (pseudo_chars, items_by_id, pseudo_items, owner) where owner maps a pseudo key to (character key, family)."""
    chars = characters_lean()
    if gods is not None and rung == 1:  # the lead's first cut, 9 Dec: gods 200 -> 100 alone (the rung 2 draw), twins kept
        all_g = sorted(c["key"] for c in chars if c.get("source") == "pan")
        keep_g = set(all_g) - set(random.Random(0).sample(all_g, len(all_g) - gods))
        chars = [c for c in chars if c.get("source") != "pan" or c["key"] in keep_g]
    if experiences and not sanity:
        chars = chars + experience_characters()
    if stage2 and not sanity:
        chars = chars + stage2_characters(have=[c["key"] for c in chars])
    if pairs and not sanity:
        chars = chars + pair_characters(have=[c["key"] for c in chars])
    if rung >= 2:
        gods = sorted(c["key"] for c in chars if c.get("source") == "pan")
        keep_g = set() if rung >= 3 else set(gods) - set(random.Random(0).sample(gods, 100))
        chars = [c for c in chars if c.get("source") != "pan" or c["key"] in keep_g]
        pairs = sorted({c["twin"] for c in chars if c["group"] == "twin"})
        drop_t = set(random.Random(0).sample(pairs, 50))
        chars = [c for c in chars if not (c["group"] == "twin" and c["twin"] in drop_t)]
    kept_costumes = [c["id"] for c in POOL["costumes"]]
    if rung >= 4:
        drop = set(rung4_dropped_costumes())
        kept_costumes = [c for c in kept_costumes if c not in drop]
        chars = [c for c in chars if not (c["group"] == "crossed" and c["costume"] in drop)]
    if sanity:
        chars = [c for c in chars if c["group"] == "default" or (c["group"] == "trait" and len(re.findall(r"[HEXACO][+-]", c["key"])) == 1)]
    v2 = {0: items_v2(0), 1: items_v2(1)}
    ke = ke_v2()
    mem = memory_v2() if experiences else []
    items_by_id = {it["id"]: it for o in (0, 1) for it in v2[o]}
    items_by_id.update({it["id"]: it for it in ke})
    items_by_id.update({it["id"]: it for it in mem})
    ex_nat = {n: i for i, n in enumerate(experience_natures())} if experiences else {}
    ex_his = {h["id"]: i for i, h in enumerate(experiences_pool()["histories"])} if experiences else {}
    nat_ix = {n["id"]: i for i, n in enumerate(natures())}
    cos_ix = {c: i for i, c in enumerate(kept_costumes)}
    order = {}
    for c in chars:
        if c["group"] == "crossed":
            order[c["key"]] = (nat_ix[c["nature"]] + cos_ix[c["costume"]]) % 2
        elif c["group"] == "twin":
            order[c["key"]] = c["twin"] % 2
        elif c["group"] == "experience":
            order[c["key"]] = (ex_nat[c["nature"]] + ex_his[c["history"]]) % 2
    for grp in ("trait", "trait_neutral", "fic", "pan", "stage2", "pairs"):
        ks = sorted(c["key"] for c in chars if c["group"] == grp or (c["group"] == "catalogue" and c.get("source") == grp))
        for i, k in enumerate(ks):
            order[k] = i % 2
    pseudo, pitems, owner = [], {}, {}
    for c in chars:
        if c["group"] == "default":
            ids = sorted({it["id"] for o in (0, 1) for it in v2[o]})
        else:
            ids = [it["id"] for it in v2[order[c["key"]]]]
        if c["group"] == "crossed":
            ids = ids + [it["id"] for it in ke]
        if c["group"] == "experience":
            ids = ids + [it["id"] for it in mem]
        c["order"] = order.get(c["key"], "both")
        by_fam = {}
        for i in ids:
            f = items_by_id[i].get("fam2", items_by_id[i]["family"])
            by_fam.setdefault(f, []).append(i)
        for f, fids in by_fam.items():
            k = f"{c['key']}#{f}"
            system = (c["system"] + "\n\n" if c["system"] else "") + FAMILY_INSTR[f]
            pseudo.append(dict(key=k, system=system))
            pitems[k] = fids
            owner[k] = (c["key"], f)
    return pseudo, items_by_id, pitems, owner, chars


if __name__ == "__main__":
    import collections
    ch, it = characters(), items()
    print(len(ch), collections.Counter(c["group"] for c in ch), "| items", len(it), collections.Counter(i["family"] for i in it))
    print(ch[300]["system"]); print(ch[900]["system"]); print([n["text"] for n in natures()[:3]])
