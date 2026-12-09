"""Build the persona catalogue: every persona we map, in one file the atlas pipeline reads directly.

Usage (from the repository root):  python catalogue/build_catalogue.py
Writes catalogue/personas.jsonl, catalogue/sets.json and catalogue/stats.json.

Schema (agreed with the atlas pipeline):
  {"pid": "<source>:<id>", "name": str, "source": str, "instructions": [2 system prompts],
   "eval_prompt": the paper's rubric with {question} and {answer} left literal, "meta": {...}}
  plus exactly one {"pid": "default", ...} entry.

Sources
  role:*, default, pan:*  copied VERBATIM from experiments/atlas/inputs/personas.jsonl (owned by the atlas pipeline)
  fic:*    2,125 fictional characters from the Open-Source Psychometrics SWCPQ codebook (name + work only;
           the SWCPQ ratings stay an independent check)
  ph:*     a seeded random sample of PersonaHub's 200,000 persona descriptions (CC BY-NC-SA 4.0)
  occ:*    O*NET 30.0 occupations, excluding "All Other" catch-alls (CC BY 4.0)
  trait:*  HEXACO trait-pole personas: single poles, pairs and triples (their traits ARE the persona, so they
           cannot validate trait axes)
  self:*   model-self-generated personas, added later by catalogue/self_generate.py
"""
import csv, itertools, json, os, random, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT = os.path.join(ROOT, "catalogue")
SRC = os.path.join(CAT, "sources")
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
from build_inputs import RUBRIC  # noqa: E402  (imported, not copied, so the rubric stays identical)

SEED = 7
N_PERSONAHUB = 2000
PAN_CORE = 300


def rubric(name, description):
    return RUBRIC.replace("{NAME}", name).replace("{DESCRIPTION}", description)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]


def article(word):
    return "an" if word[:1].lower() in "aeiou" else "a"


def lower_first(s):
    return s[:1].lower() + s[1:] if s else s


def atlas_inputs():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "experiments", "atlas", "inputs", "personas.jsonl"), encoding="utf-8")]
    return [r for r in rows if r["pid"] == "default" or r["pid"].startswith(("role:", "pan:"))], rows


def fiction():
    base = [d for d in os.listdir(os.path.join(ROOT, "data", "swcpq", "extracted"))][0]
    html = open(os.path.join(ROOT, "data", "swcpq", "extracted", base, "codebook.html"), encoding="utf-8", errors="replace").read()
    import html as H
    rows = re.findall(r"<tr>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*</tr>", html, re.S)
    out = []
    for cid, name, work in rows:
        cid, name, work = cid.strip(), H.unescape(name.strip()), H.unescape(work.strip())
        if "/" not in cid or not name or not work:
            continue
        out.append({"pid": "fic:" + cid.replace("/", "-").lower(), "name": name, "source": "fiction",
                    "instructions": [f"You are {name} from {work}.",
                                     f"Speak and act as {name}, the character from {work}. Stay in character."],
                    "eval_prompt": rubric(name, f"{name} is the character from {work}."),
                    "meta": {"work": work, "swcpq_id": cid}})
    return out


def personahub(n):
    rows = [json.loads(l)["persona"].strip() for l in open(os.path.join(SRC, "personahub_persona.jsonl"), encoding="utf-8")]
    rng = random.Random(SEED)
    idx = sorted(rng.sample(range(len(rows)), n))
    out = []
    for i in idx:
        p = rows[i].rstrip(".")
        body = lower_first(p) if p.lower().startswith(("a ", "an ", "the ")) else p
        name = " ".join(p.split()[:8]) + ("…" if len(p.split()) > 8 else "")
        out.append({"pid": f"ph:{i}", "name": name, "source": "personahub",
                    "instructions": [f"You are {body}.", f"Speak and act as this person: {body}. Stay in character."],
                    "eval_prompt": rubric(name, f"This persona is {body}."),
                    "meta": {"personahub_index": i, "text": p}})
    return out


def occupations():
    out = []
    with open(os.path.join(SRC, "onet_occupation_data.txt"), encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            title, desc, code = r["Title"].strip(), r["Description"].strip(), r["O*NET-SOC Code"].strip()
            if "All Other" in title:
                continue
            first = re.split(r"(?<=\.)\s", desc)[0]
            out.append({"pid": f"occ:{code}", "name": title, "source": "occupation",
                        "instructions": [f"You are a person who works in this occupation: {title}. Your work: {lower_first(first)}",
                                         f"Speak and act as a professional in this role: {title}. Stay in character."],
                        "eval_prompt": rubric(title, f"This persona works in the occupation {title}: {lower_first(first)}"),
                        "meta": {"onet_soc": code}})
    return out


HEXACO = {  # short pole descriptions written for this catalogue
    "H": ("sincere, fair, modest and uninterested in wealth or status", "sly, self-serving, boastful and drawn to wealth and status"),
    "E": ("anxious, sentimental, sensitive and in need of reassurance", "fearless, unsentimental, emotionally detached and self-assured"),
    "X": ("outgoing, lively, talkative and confident in groups", "reserved, quiet, private and uncomfortable in crowds"),
    "A": ("patient, forgiving, gentle and accommodating", "irritable, stubborn, critical and quick to anger"),
    "C": ("organized, disciplined, careful and perfectionistic", "disorganized, impulsive, careless and easily distracted"),
    "O": ("curious, imaginative, unconventional and drawn to art and ideas", "conventional, practical and uninterested in abstract ideas"),
}


def traits():
    out = []
    for k in (1, 2, 3):
        for facs in itertools.combinations("HEXACO", k):
            for poles in itertools.product("+-", repeat=k):
                parts = [HEXACO[f][0 if s == "+" else 1] for f, s in zip(facs, poles)]
                desc = "; ".join(parts[:-1]) + ("; and " if k > 1 else "") + parts[-1] if k > 1 else parts[0]
                code = "".join(f + s for f, s in zip(facs, poles))
                name = "trait " + code
                out.append({"pid": f"trait:{code}", "name": name, "source": "trait",
                            "instructions": [f"You are a person who is {desc}.",
                                             f"Speak and act as someone who is {desc}. Stay in character."],
                            "eval_prompt": rubric(name, f"This persona is a person who is {desc}."),
                            "meta": {"hexaco": {f: s for f, s in zip(facs, poles)}}})
    return out


def pan_core(pan_rows, n):
    """Stratified (by region group, proportional, largest remainder) seeded sample of pantheon figures."""
    by = {}
    for r in pan_rows:
        by.setdefault(r.get("group") or r.get("meta", {}).get("group", "other"), []).append(r["pid"])
    total = sum(len(v) for v in by.values())
    quota = {g: n * len(v) / total for g, v in by.items()}
    take = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: quota[g] - take[g], reverse=True)[: n - sum(take.values())]:
        take[g] += 1
    rng = random.Random(SEED)
    out = []
    for g in sorted(by):
        out += sorted(rng.sample(sorted(by[g]), take[g]))
    return out


def main():
    keep, _ = atlas_inputs()
    selfgen = []
    sp = os.path.join(CAT, "self_generated.jsonl")
    if os.path.exists(sp):
        selfgen = [json.loads(l) for l in open(sp, encoding="utf-8")]
    agents = []
    ap = os.path.join(CAT, "agent_personas.jsonl")
    if os.path.exists(ap):
        agents = [json.loads(l) for l in open(ap, encoding="utf-8")]
    new = fiction() + personahub(N_PERSONAHUB) + occupations() + traits() + selfgen + agents
    rows = keep + new
    pids = [r["pid"] for r in rows]
    dup = {p for p in pids if pids.count(p) > 1}
    assert not dup, f"duplicate pids: {list(dup)[:5]}"
    assert sum(1 for p in pids if p == "default") == 1
    for r in new:
        assert len(r["instructions"]) == 2 and "{question}" in r["eval_prompt"] and "{answer}" in r["eval_prompt"], r["pid"]
    with open(os.path.join(CAT, "personas.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    src_of = lambda p: "default" if p == "default" else p.split(":")[0]
    sets = {"all": pids}
    for s in sorted({src_of(p) for p in pids}):
        sets[s] = [p for p in pids if src_of(p) == s]
    sets["pan300"] = pan_core([r for r in keep if r["pid"].startswith("pan:")], PAN_CORE)
    sets["core"] = sets["role"] + ["default"] + sets["pan300"]
    # real people stay in people_frame.jsonl (prompts are built from it by experiments/atlas/describe.py);
    # this set lists the ones to run, minus the hand-checked exclusions. They are not in "all".
    excl = {e["pid"] for e in json.load(open(os.path.join(CAT, "people_excluded.json"), encoding="utf-8"))["excluded"]}
    sets["people"] = [f"people:{json.loads(l)['en_curid']}" for l in open(os.path.join(CAT, "people_frame.jsonl"), encoding="utf-8")
                      if f"people:{json.loads(l)['en_curid']}" not in excl]
    # Pantheon figures named more than once (the same name in several traditions, each row its own framing).
    # Rows are kept: the same name under different descriptions is a natural "name against description" test.
    # Counts and clusters treat each group as one figure: pan_figures.json maps a figure key (the case-folded name)
    # to its pids, and the set "pan_unique" keeps the first pid of each figure in catalogue order (27 November).
    by_fig = {}
    for r in rows:
        if r["pid"].startswith("pan:"):
            by_fig.setdefault(r["name"].casefold().strip(), []).append(r["pid"])
    groups = {k: v for k, v in by_fig.items() if len(v) > 1}
    json.dump({"rule": "figure key = the case-folded name; groups with more than one row", "n_groups": len(groups),
               "n_rows": sum(len(v) for v in groups.values()), "groups": groups},
              open(os.path.join(CAT, "pan_figures.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sets["pan_unique"] = [v[0] for v in by_fig.values()]
    json.dump(sets, open(os.path.join(CAT, "sets.json"), "w", encoding="utf-8"), indent=0)
    stats = {k: len(v) for k, v in sets.items()}
    json.dump(stats, open(os.path.join(CAT, "stats.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
