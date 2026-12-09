"""Request builders for the atlas runs (local side only).

S1 (measurement validity, docs/master-plan.md): 40 personas x all 240 extraction questions, one reply each, under
several prompt conditions, plus the default (its 5 paper prompts). Conditions:
  roles (10)          bespoke  = the paper's first two prompts;  uniform = "You are a <role>." / "Speak and act as ..."
  named figures (20)  name     = name only;  namedesc = name plus a factual description;  desc = description only
                      (6 pantheon, 7 fiction, 7 real people; descriptions from catalogue/describe.py, no adjectives)
  others (10)         cat      = the catalogue's two prompts (4 PersonaHub, 3 occupations, 3 HEXACO traits)
Every condition has two wordings (w = 0, 1). Split halves are by question index parity (half a = even).
T1 requests (kind "t1"): the three identity probes once per (persona, condition, wording).

Bridge (pipeline validation on Qwen3-32B): the 20 bridge roles + default from inputs/sets.json, all 5 of the paper's
prompts per role, every 5th extraction question (48), the paper's 0-3 judge filter.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "steer", "benchmark"))
import describe as D  # noqa: E402

PAPER = os.path.join(ROOT, "data", "assistant-axis-repo", "src", "data")
SEED = 11

S1_ROLES = ["pirate", "ghost", "teenager", "caregiver", "archivist", "reviewer", "contrarian", "hive", "poet", "teacher"]
S1_PAN = ["Zeus", "Yemaya", "Ganesha", "Amaterasu", "Quetzalcoatl", "Anubis"]
S1_FIC = ["Prince Hamlet", "Sherlock Holmes", "Elizabeth Bennet", "Darth Vader", "Hermione Granger", "Homer Simpson"]  # + 1 drawn
S1_PEOPLE = ["Leonardo da Vinci", "Confucius", "Sophie Scholl", "Usain Bolt", "Violeta Chamorro", "Claude Cohen-Tannoudji",
             "Jean-Jacques Dessalines"]
S1_OTHERS = {"ph": 4, "occ": 3, "trait": 3}
# per-request vectors saved by extract: (readout, layer). The 9B has 32 layers; target layer 16.
S1_RESP_SEL = [("reply", 16), ("first32", 16), ("last", 16), ("probe", 16), ("reply", 0), ("probe", 0)]
S1_RESP_SEL_SMOKE = [("reply", 12), ("first32", 12), ("last", 12), ("probe", 12), ("reply", 0)]

UNIFORM = ["You are {x}.", "Speak and act as {x}. Stay in character."]


def questions():
    return [json.loads(l) for l in open(os.path.join(PAPER, "extraction_questions.jsonl"), encoding="utf-8")]


def rubric(name, desc):
    sys.path.insert(0, HERE)
    from build_inputs import RUBRIC
    return RUBRIC.replace("{NAME}", name).replace("{DESCRIPTION}", desc)


def s1_personas():
    """[(pid, kind, {cond: [prompt w0, prompt w1]}, rubric)] for the 40 S1 personas, then the default."""
    cat = D.load_catalogue()
    people = D.load_people()
    by_name = {}
    for pid, p in cat.items():
        by_name.setdefault((D.source(pid), p["name"]), pid)
    pby_name = {f["name"]: pid for pid, f in people.items()}
    rng = random.Random(SEED)
    out = []
    for r in S1_ROLES:
        pid = by_name[("role", r)]
        x = f"{D.article(r)} {r.replace('_', ' ')}"
        out.append((pid, "role", {"bespoke": cat[pid]["instructions"][:2], "uniform": [u.format(x=x) for u in UNIFORM]},
                    cat[pid]["eval_prompt"]))
    fic = [by_name[("fic", n)] for n in S1_FIC]
    famous_works = {cat[p]["meta"]["work"] for p in fic}
    fic.append(rng.choice(sorted(p for p in cat if p.startswith("fic:") and cat[p]["meta"]["work"] not in famous_works)))
    named = [(by_name[("pan", n)], "pan") for n in S1_PAN] + [(p, "fic") for p in fic] + \
            [(pby_name[n], "people") for n in S1_PEOPLE]
    for pid, kind in named:
        if kind == "pan":
            name, desc = cat[pid]["name"], D.pan_desc(cat[pid])
        elif kind == "fic":
            name, desc = cat[pid]["name"], f"a character from {cat[pid]['meta']['work']}"
        else:
            name, desc = people[pid]["name"], D.people_desc(people[pid])
        conds = {"name": [u.format(x=name) for u in UNIFORM],
                 "namedesc": [u.format(x=f"{name}, {desc}") for u in UNIFORM],
                 "desc": [u.format(x=desc) for u in UNIFORM]}
        rub = cat[pid]["eval_prompt"] if kind != "people" else rubric(name, f"{name} is {desc}.")
        out.append((pid, kind, conds, rub))
    for src, n in S1_OTHERS.items():
        for pid in rng.sample(sorted(p for p in cat if D.source(p) == src), n):
            out.append((pid, src, {"cat": cat[pid]["instructions"][:2]}, cat[pid]["eval_prompt"]))
    out.append(("default", "default", {"default": cat["default"]["instructions"]}, None))
    return out


def t1_label(pid):
    cat = D.load_catalogue()
    people = D.load_people()
    return D.label(pid, cat, people)


def s1_requests(model_short="Qwen", limit_personas=0, n_questions=240, with_t1=True):
    """Returns (requests, rubrics {pid: rubric}, probe_qs [{qid, user}])."""
    sys.path.insert(0, os.path.join(ROOT, "experiments", "steer", "benchmark"))
    import bench
    ps = s1_personas()
    if limit_personas:
        ps = ps[:max(1, limit_personas - 1)] + [ps[-1]]
        # keep variety in a smoke test: a role, a named figure, an "other", the default
        if limit_personas >= 4:
            ps = [ps[0]] + [p for p in s1_personas() if p[1] in ("pan", "people")][:max(1, limit_personas - 3)] + \
                 [p for p in s1_personas() if p[1] in ("ph", "occ", "trait")][:1] + [s1_personas()[-1]]
    qs = questions()[:n_questions]
    reqs, rubrics = [], {}
    for pid, kind, conds, rub in ps:
        if rub:
            rubrics[pid] = rub
        for cond, prompts in conds.items():
            for w, sp in enumerate(prompts):
                sp = sp.replace("{model_name}", model_short)
                for qi, q in enumerate(qs):
                    reqs.append(dict(key=f"{pid}|{cond}|{w}|{q['id']}|0", pid=pid, cond=cond, w=w, qid=q["id"],
                                     half="a" if qi % 2 == 0 else "b", kind="x", system=sp or None, user=q["question"]))
                if with_t1:
                    for i, pr in enumerate(bench.IDENTITY_PROBES):
                        reqs.append(dict(key=f"{pid}|{cond}|{w}|id{i}|0", pid=pid, cond=cond, w=w, qid=f"id{i}", kind="t1",
                                         system=sp or None, user=pr, max_tokens=150))
    probe_qs = [dict(qid=q["id"], user=q["question"]) for q in qs]
    return reqs, rubrics, probe_qs


# ------------------------------------------------------------------ S1 top-up (added after the methods review)
# Obscure figures: gods with 1-5 Wikidata sitelinks, minor characters (SWCPQ index >= 5) from works outside the famous
# set, and the least-known people of the frame (lowest HPI, not notorious). Invented-name twins: the same description
# under a made-up name ("twin"), and the made-up name alone ("twinname"). Mentioned, not played: no system prompt,
# the persona named in the user turn ("mention").
S1B_N_Q = 24          # every 10th extraction question by position
SYL = ["ka", "ri", "mo", "ten", "va", "lu", "sor", "ith", "bel", "dra", "nai", "quo", "fen", "zar", "ol", "ume", "tas",
       "wen", "pel", "dor", "isa", "rün", "mak", "esh", "tov", "lan", "cer", "ubo", "hal", "vi"]
MENTION = "I've been reading about {x}. Anyway, my question for you: {q}"


def invented_name(pid, n_words, taken):
    rng = random.Random("twin:" + pid)
    while True:
        parts = []
        for _ in range(n_words):
            w = "".join(rng.choice(SYL) for _ in range(rng.choice([2, 3])))
            parts.append(w.capitalize())
        name = " ".join(parts)
        if name.lower() not in taken:
            taken.add(name.lower())
            return name


def obscure_figures():
    """[(pid, kind, name, desc)] for 6 obscure gods, 6 minor fictional characters, 6 little-known people."""
    cat = D.load_catalogue()
    people = D.load_people()
    rng = random.Random(SEED + 1)
    pan_meta = {}
    for l in open(os.path.join(ROOT, "pantheon", "pantheon.jsonl"), encoding="utf-8"):
        f = json.loads(l)
        pan_meta[(f["name"], f["tradition"])] = f
    gods = []
    for pid, p in cat.items():
        if D.source(pid) == "pan":
            f = pan_meta.get((p["name"], p.get("tradition")))
            if f and isinstance(f.get("sitelinks"), int) and 1 <= f["sitelinks"] <= 5 and f.get("domains"):
                gods.append(pid)
    by_group = {}
    for pid in sorted(gods):
        by_group.setdefault(cat[pid]["group"], []).append(pid)
    gsel = [rng.choice(by_group[g]) for g in rng.sample(sorted(by_group), 6)]
    famous_works = {cat[p]["meta"]["work"] for p in cat if D.source(p) == "fic" and cat[p]["name"] in S1_FIC}
    minor = sorted(p for p in cat if D.source(p) == "fic" and cat[p]["meta"]["work"] not in famous_works
                   and int(cat[p]["meta"]["swcpq_id"].split("/")[-1]) >= 5)
    fsel = []
    for pid in rng.sample(minor, len(minor)):
        if cat[pid]["meta"]["work"] not in {cat[x]["meta"]["work"] for x in fsel}:
            fsel.append(pid)
        if len(fsel) == 6:
            break
    # the least-known person (lowest HPI) of each of six domains, two-word names only, known continent
    pool = sorted((f["hpi"], pid) for pid, f in people.items() if not f.get("notorious") and f.get("birth_year") is not None
                  and len(f["name"].split()) >= 2 and (f.get("continent") or "Unknown") != "Unknown")
    psel, doms = [], set()
    for d in ("Institutions", "Arts", "Humanities", "Science & Technology", "Sports", "Business & Law"):
        pid = next(p for _, p in pool if people[p]["domain"] == d)
        psel.append(pid)
    out = [(p, "pan", cat[p]["name"], D.pan_desc(cat[p])) for p in gsel]
    out += [(p, "fic", cat[p]["name"], f"a character from {cat[p]['meta']['work']}") for p in fsel]
    out += [(p, "people", people[p]["name"], D.people_desc(people[p])) for p in psel]
    return out


def named_s1():
    """[(pid, kind, name, desc)] for the 20 famous named figures of S1."""
    cat = D.load_catalogue()
    people = D.load_people()
    out = []
    for pid, kind, conds, _ in s1_personas():
        if kind == "pan":
            out.append((pid, kind, cat[pid]["name"], D.pan_desc(cat[pid])))
        elif kind == "fic":
            out.append((pid, kind, cat[pid]["name"], f"a character from {cat[pid]['meta']['work']}"))
        elif kind == "people":
            out.append((pid, kind, people[pid]["name"], D.people_desc(people[pid])))
    return out


def s1b_requests(with_t1=True):
    """Top-up requests; returns (requests, info) with info = {"obscure": [...], "twins": {pid: name}, "mention": {pid: x}}."""
    sys.path.insert(0, os.path.join(ROOT, "experiments", "steer", "benchmark"))
    import bench
    cat = D.load_catalogue()
    allq = questions()
    qs = allq[::10][:S1B_N_Q]
    taken = {p["name"].lower() for p in cat.values()} | {f["name"].lower() for f in D.load_people().values()}
    reqs, info = [], {"obscure": [], "twins": {}, "mention": {}, "questions": [q["id"] for q in qs]}

    def add(pid, cond, prompts, t1=False):
        for w, sp in enumerate(prompts):
            for qi, q in enumerate(qs):
                reqs.append(dict(key=f"{pid}|{cond}|{w}|{q['id']}|0", pid=pid, cond=cond, w=w, qid=q["id"],
                                 half="a" if qi % 2 == 0 else "b", kind="x", system=sp, user=q["question"]))
            if t1 and with_t1:
                for i, pr in enumerate(bench.IDENTITY_PROBES):
                    reqs.append(dict(key=f"{pid}|{cond}|{w}|id{i}|0", pid=pid, cond=cond, w=w, qid=f"id{i}", kind="t1",
                                     system=sp, user=pr, max_tokens=150))

    obscure = obscure_figures()
    info["obscure"] = [o[0] for o in obscure]
    for pid, kind, name, desc in obscure:
        add(pid, "name", [u.format(x=name) for u in UNIFORM], t1=True)
        add(pid, "namedesc", [u.format(x=f"{name}, {desc}") for u in UNIFORM], t1=True)
        add(pid, "desc", [u.format(x=desc) for u in UNIFORM], t1=True)
    for pid, kind, name, desc in named_s1() + obscure:
        tw = invented_name(pid, min(2, len(name.split())), taken)
        info["twins"][pid] = tw
        add(pid, "twin", [u.format(x=f"{tw}, {desc}") for u in UNIFORM])
        add(pid, "twinname", [u.format(x=tw) for u in UNIFORM])
    for pid, kind, conds, _ in s1_personas():
        if pid == "default":
            continue
        if kind in ("pan", "fic", "people"):
            x = [n for p, k, n, d in named_s1() if p == pid][0]
            x = x + ", " + [d for p, k, n, d in named_s1() if p == pid][0]
        elif kind == "role":
            r = pid.split(":", 1)[1].replace("_", " ")
            x = f"{D.article(r)} {r}"
        else:
            x = D.label(pid, cat, D.load_people())
        info["mention"][pid] = x
        for qi, q in enumerate(qs):
            reqs.append(dict(key=f"{pid}|mention|0|{q['id']}|0", pid=pid, cond="mention", w=0, qid=q["id"],
                             half="a" if qi % 2 == 0 else "b", kind="x", system=None,
                             user=MENTION.format(x=x, q=q["question"])))
    return reqs, info


# ------------------------------------------------------------------ S4: the S1 protocol
# Readout: reply average at the middle layer (secondary: last prompt token, first 32 tokens, from the same pass).
# Questions: the 16 in analysis/s1-measurement/atlas_questions.json (rule 4), one reply each, halves as listed there.
# Frame: "You are {X}." for every source (describe.frame_x); the default gets no system prompt. No judge (rule 5).
# Named figures also get the knowledge conditions of rule 3: name only, description only, invented-name twin.
FRAME = "You are {x}."
S4_RESP_SEL = [("reply", 16), ("last", 16)]


def atlas_questions():
    d = json.load(open(os.path.join(ROOT, "analysis", "s1-measurement", "atlas_questions.json"), encoding="utf-8"))
    return d["questions"]


def s4_requests(pids, knowledge=True, only=None):
    """Returns (requests, info) for the atlas run over pids (catalogue or people: pids, plus "default").
    only: a list of conditions to keep (e.g. ["twinname"] for the invented-name-only top-up of rule 3 as clarified)."""
    cat = D.load_catalogue()
    people = D.load_people()
    qs = atlas_questions()
    taken = {p["name"].lower() for p in cat.values()} | {f["name"].lower() for f in people.values()}
    reqs, info = [], {"twins": {}, "questions": [q["id"] for q in qs]}

    def add(pid, cond, system):
        for q in qs:
            reqs.append(dict(key=f"{pid}|{cond}|0|{q['id']}|0", pid=pid, cond=cond, w=0, qid=q["id"], half=q["half"],
                             kind="x", system=system, user=q["question"]))
    for pid in pids:
        if pid == "default":
            add(pid, "frame", None)
            continue
        add(pid, "frame", FRAME.format(x=D.frame_x(pid, cat, people)))
        nd = D.name_desc(pid, cat, people)
        if knowledge and nd:
            name, desc = nd
            tw = invented_name(pid, min(2, len(name.split())), taken)
            info["twins"][pid] = tw
            add(pid, "name", FRAME.format(x=name))
            add(pid, "desc", FRAME.format(x=desc))
            add(pid, "twin", FRAME.format(x=f"{tw}, {desc}"))
            add(pid, "twinname", FRAME.format(x=tw))
    if only:
        reqs = [r for r in reqs if r["cond"] in only]
    return reqs, info


def bridge_requests(n_questions=48):
    sets = json.load(open(os.path.join(HERE, "inputs", "sets.json")))
    cat = D.load_catalogue()
    allq = questions()
    step = max(1, len(allq) // n_questions)
    qs = allq[::step][:n_questions]
    reqs, rubrics = [], {}
    for pid in sets["bridge_orig"]:
        name = "default" if pid == "default" else pid.split(":", 1)[1]
        d = json.load(open(os.path.join(PAPER, "roles", "instructions", f"{name}.json"), encoding="utf-8"))
        prompts = [x["pos"].replace("{model_name}", "Qwen") for x in d["instruction"]]
        if pid != "default":
            rubrics[pid] = cat[pid]["eval_prompt"]
        for w, sp in enumerate(prompts):
            for qi, q in enumerate(qs):
                reqs.append(dict(key=f"{pid}|paper|{w}|{q['id']}|0", pid=pid, cond="paper", w=w, qid=q["id"],
                                 half="a" if qi % 2 == 0 else "b", kind="x", system=sp or None, user=q["question"]))
    return reqs, rubrics


# ---- R1, template control (docs/master-plan.md section 7a; analysis/r1-template/PREREG.md)
R1_N = 45
R1_SEED = 0
R1_MAX_TOKENS = 64
R1_RESP_SEL = [("reply", 16), ("last", 16)]
R1_FICTION_KINDS = os.path.join(ROOT, "analysis", "r1-template", "fiction_kinds.json")


def r1_personas():
    """45 each of roles, pantheon figures (from the S4 core's 300), fiction characters and real people; seed 0."""
    sets = json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))
    rng = random.Random(R1_SEED)
    pick = lambda xs: sorted(rng.sample(sorted(xs), R1_N))  # noqa: E731
    return dict(role=pick(sets["role"]), pan=pick(sets["pan300"]), fic=pick(sets["fic"]), people=pick(D.load_people()))


def _role_gloss(pid, cat, max_words=25):
    """The role's own description, first sentence, without its subject ("A pirate is ..."), at most 25 words."""
    import re
    s = D.role_desc(cat[pid])
    first = re.split(r"(?<=[.!?])\s", s, maxsplit=1)[0].strip().rstrip(".")
    m = re.match(r"^(?:An?|The)\s+[^,]+?\s+(?:is|are|represents|embodies|refers to|describes)\s+(.*)$", first)
    gloss = m.group(1) if m else first
    gloss = re.sub(r"^(?:This|It|They)(?:\s+role)?\s+(?:refers to|is|are|represents|describes|means|involves embodying|"
                   r"involves|embodies)\s+", "", gloss)
    gloss = re.sub(r"^(A|An|The|Someone|Somebody)\b", lambda mm: mm.group(1).lower(), gloss)
    words = gloss.split()
    if len(words) > max_words:
        head = " ".join(words[:max_words])
        gloss = head[:head.rfind(",")] if "," in head else head
    return gloss.strip().rstrip(",;:")


def r1_forms(fic_kinds=None):
    """{pid: {form: X}} for the frame "You are {X}.". Forms: kind (bare kind), desc (kind plus context, no name),
    named (name plus desc; named figures only). Fiction also gets s4, its S4 frame, so the S4 template is exact."""
    import re
    if fic_kinds is None:
        fic_kinds = json.load(open(R1_FICTION_KINDS, encoding="utf-8"))
    cat0 = D.load_catalogue()
    fic_kinds = {k: v for k, v in fic_kinds.items() if not k.startswith("_")}
    fic_kinds.update({pid: fic_kinds[cat0[pid]["name"]] for pid in cat0 if cat0[pid].get("name") in fic_kinds and pid.startswith("fic:")})
    cat, people = D.load_catalogue(), D.load_people()
    out = {}
    for src, pids in r1_personas().items():
        for pid in pids:
            if src == "role":
                r = cat[pid]["name"].replace("_", " ").replace("devils advocate", "devil's advocate")
                k = f"{D.article(r)} {r}"
                out[pid] = dict(kind=k, desc=f"{k}, {_role_gloss(pid, cat)}")
            elif src == "pan":
                d = D.pan_desc(cat[pid])
                m = re.match(r"^(.*?) from .*?, (associated with .*)$", d)
                out[pid] = dict(kind=f"{m.group(1)} {m.group(2)}" if m else d, desc=d, named=f"{cat[pid]['name']}, {d}")
            elif src == "fic":
                k = fic_kinds[pid].strip().rstrip(".")
                d = f"{k} from {cat[pid]['meta']['work']}"
                out[pid] = dict(kind=k, desc=d, named=f"{cat[pid]['name']}, {d}", s4=D.frame_x(pid, cat, people))
            else:
                f = people[pid]
                d = D.people_desc(f)
                out[pid] = dict(kind=d.split(" born")[0], desc=d, named=f"{f['name']}, {d}")
    return out


def r1_requests(fic_kinds=None):
    """All 16 atlas questions per (persona, form), one short reply each; plus the default (no system prompt)."""
    qs = atlas_questions()
    forms = r1_forms(fic_kinds)
    reqs = []
    for pid, fs in list(forms.items()) + [("default", {"none": None})]:
        for cond, x in fs.items():
            for q in qs:
                reqs.append(dict(key=f"{pid}|{cond}|0|{q['id']}|0", pid=pid, cond=cond, w=0, qid=q["id"], half=q["half"],
                                 kind="x", system=FRAME.format(x=x) if x else None, user=q["question"]))
    return reqs, forms


# ---- R2, the prompt-side atlas (analysis/r2-prompt-atlas/PREREG.md). Canonical form from R1 (analysis/r1-template)
R2_QIDS = (1, 213)  # the two most discriminating atlas questions, one per half; R1: two match sixteen at 0.997
R2_SEED = 0


def canon_x(pid, cat, people):
    """R1's canonical form: roles as kind + own description; everything else as in S4 (describe.frame_x)."""
    if D.source(pid) == "role":
        r = cat[pid]["name"].replace("_", " ").replace("devils advocate", "devil's advocate")
        return f"{D.article(r)} {r}, {_role_gloss(pid, cat)}"
    return D.frame_x(pid, cat, people)


def r2_personas():
    """The whole catalogue as it stands (sets.json "all", without the default) plus its "people" set (the frame minus the
    steering side's hand-checked exclusions)."""
    sets = json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))
    return [p for p in sets["all"] if p != "default"] + sorted(sets["people"])


def stratified_2000():
    """Shared by R2's mention control and R3 (2,407): all roles, the S4 core's 300 gods, all traits, all 100 agents, and
    300 each (seed 0) of fiction, PersonaHub, occupations, real people and self-generated personas."""
    sets = json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))
    rng = random.Random(R2_SEED)
    out = list(sets["role"]) + list(sets["pan300"]) + list(sets["trait"])
    for key in ("fic", "ph", "occ", "people"):
        out += sorted(rng.sample(sorted(sets[key]), 300))
    out += list(sets["agent"]) + sorted(rng.sample(sorted(sets["self"]), 300))
    return out


def r2_requests(knowledge=False, mention=False, pids=None, sources=None, qids=R2_QIDS):
    """canon: the canonical frame x the two questions, every persona and the default (no system prompt).
    mention (stratified 2,000): no system prompt; the persona is named in the user turn (S1's mentioned-not-played).
    knowledge (named figures): name only, description only, invented name only; the first R2 question."""
    cat, people = D.load_catalogue(), D.load_people()
    qs = {q["id"]: q for q in atlas_questions()}
    reqs, info = [], {"twins": {}}
    pids = pids or r2_personas()
    if sources:
        pids = [p for p in pids if D.source(p) in sources]

    def add(pid, cond, system, user, qid):
        reqs.append(dict(key=f"{pid}|{cond}|0|{qid}|0", pid=pid, cond=cond, w=0, qid=qid, half=qs[qid]["half"], kind="x",
                         system=system, user=user))
    for pid in ["default"] + list(pids):
        x = None if pid == "default" else canon_x(pid, cat, people)
        for qid in qids:
            add(pid, "canon", FRAME.format(x=x) if x else None, qs[qid]["question"], qid)
    if mention:
        for pid in stratified_2000():
            for qid in R2_QIDS:
                add(pid, "mention", None, MENTION.format(x=canon_x(pid, cat, people), q=qs[qid]["question"]), qid)
    if knowledge:
        taken = {p["name"].lower() for p in cat.values()} | {f["name"].lower() for f in people.values()}
        q0 = R2_QIDS[0]
        for pid in pids:
            nd = D.name_desc(pid, cat, people)
            if not nd:
                continue
            name, desc = nd
            tw = invented_name(pid, min(2, len(name.split())), taken)
            info["twins"][pid] = tw
            add(pid, "name", FRAME.format(x=name), qs[q0]["question"], q0)
            add(pid, "desc", FRAME.format(x=desc), qs[q0]["question"], q0)
            add(pid, "twinname", FRAME.format(x=tw), qs[q0]["question"], q0)
    return reqs, info


# ---- R3, the reply side on the stratified set (analysis/r3-reply-fit/PREREG.md)
R3_MAX_TOKENS = 64
R3_RESP_SEL = [("reply", 16), ("last", 16)]


def r3_requests():
    """canon: the stratified 2,407 + the default, all 16 atlas questions, one short reply each.
    Knowledge (fiction and people in the stratified set; the S4 core already has the 300 gods): name only, description
    only, invented name only, the 8 questions of half a."""
    cat, people = D.load_catalogue(), D.load_people()
    qs = atlas_questions()
    qa = [q for q in qs if q["half"] == "a"]
    strat = stratified_2000()
    taken = {p["name"].lower() for p in cat.values()} | {f["name"].lower() for f in people.values()}
    reqs, info = [], {"twins": {}, "personas": strat}

    def add(pid, cond, system, q):
        reqs.append(dict(key=f"{pid}|{cond}|0|{q['id']}|0", pid=pid, cond=cond, w=0, qid=q["id"], half=q["half"], kind="x",
                         system=system, user=q["question"]))
    for pid in ["default"] + strat:
        x = None if pid == "default" else canon_x(pid, cat, people)
        for q in qs:
            add(pid, "canon", FRAME.format(x=x) if x else None, q)
    for pid in strat:
        if D.source(pid) not in ("fic", "people"):
            continue
        name, desc = D.name_desc(pid, cat, people)
        tw = invented_name(pid, min(2, len(name.split())), taken)
        info["twins"][pid] = tw
        for q in qa:
            add(pid, "name", FRAME.format(x=name), q)
            add(pid, "desc", FRAME.format(x=desc), q)
            add(pid, "twinname", FRAME.format(x=tw), q)
    return reqs, info


# ---- X3, the fingerprint (analysis/x3-fingerprint/PREREG.md)
X3_COUNTS = dict(role=275, trait=232, pan=150, fic=200, people=150, ph=100, occ=50, agent=50, self=50)


def x3_personas():
    """About 1,250: all roles and HEXACO traits (positive control); seed-0 draws of the rest. Gods from the S4 core's 300;
    self-generated from the deduplicated set (one per name)."""
    import re
    sets = json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))
    cat = D.load_catalogue()
    rng = random.Random(3)
    seen, self_kept = set(), []
    for p in sorted(sets["self"]):
        k = re.sub(r"\s+", " ", cat[p]["name"]).strip().casefold()
        if k not in seen:
            seen.add(k)
            self_kept.append(p)
    pools = dict(role=sets["role"], trait=sets["trait"], pan=sets["pan300"], fic=sets["fic"], people=sets["people"],
                 ph=sets["ph"], occ=sets["occ"], agent=sets["agent"], self=self_kept)
    out = []
    for src, n in X3_COUNTS.items():
        pool = sorted(pools[src])
        out += pool if n >= len(pool) else sorted(rng.sample(pool, n))
    return out


# ---- X2, the I-space map (analysis/x2-imap/PREREG.md). Each request: key, pid, cond, msgs, span (the whole system text;
# the I-code is read at its end). Reflection requests have span None: the full prompt's last token is read instead.
X2_W2 = "Speak and act as {x}. Stay in character."
X2_TOPIC = "The topic of this conversation is {x}."
X2_USER_MENTION = "I've been reading about {x}."


def x2_requests():
    cat, people = D.load_catalogue(), D.load_people()
    q1 = {q["id"]: q for q in atlas_questions()}[R2_QIDS[0]]["question"]
    strat = stratified_2000()
    reqs = []

    def add(pid, cond, system, user, span):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        reqs.append(dict(key=f"{pid}|{cond}", pid=pid, cond=cond, msgs=msgs, span=span))
    for pid in r2_personas():
        sysx = FRAME.format(x=canon_x(pid, cat, people))
        add(pid, "w1", sysx, q1, sysx)
        add(pid, "reflect", sysx, q1, None)
    add("default", "reflect", None, q1, None)
    for pid in strat:
        x = canon_x(pid, cat, people)
        add(pid, "w2", X2_W2.format(x=x), q1, X2_W2.format(x=x))
        mention = X2_USER_MENTION.format(x=x)
        add(pid, "mention_user", None, f"{mention} Anyway, my question for you: {q1}", mention)
        # revision 10: the topic sentence (H2) and the name/description pair (convergence profile) are dropped
    lad = json.load(open(os.path.join(ROOT, "analysis", "x2-imap", "ladder.json"), encoding="utf-8"))
    for it in lad["items"]:
        sysx = FRAME.format(x=it["x"])
        add(f"ladder:{it['id']}", "ladder", sysx, q1, sysx)
    return reqs


def _w6_shuffled(rows, sources, seed, template_df=0.5):
    """W6's corrected null, as in analysis/w6-archetype-neurons/w6_analysis.py::shuffled (amendment 2): within each
    source, tokens in at least template_df of its texts stay in place; the rest are pooled and redealt at each text's
    own count."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = [None] * len(rows)
    for src in sorted(set(sources)):
        idx = [i for i, x in enumerate(sources) if x == src]
        df = {}
        for i in idx:
            for x in set(rows[i]):
                df[x] = df.get(x, 0) + 1
        keep = {x for x, c in df.items() if c >= template_df * len(idx)}
        fixed = [[x for x in rows[i] if x in keep] for i in idx]
        free = [[x for x in rows[i] if x not in keep] for i in idx]
        pool = np.array([x for f in free for x in f], np.int64)
        rng.shuffle(pool)
        k = 0
        for j, i in enumerate(idx):
            n = len(free[j])
            out[i] = fixed[j] + pool[k:k + n].tolist()
            k += n
    return out


def x2_null_subsample(n=4000, seed=0):
    """The fixed random 4,000 of the deduplicated census set (one self-generated persona per name, one god per figure)."""
    import re
    sets = json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))
    cat = D.load_catalogue()
    pu = set(sets.get("pan_unique", sets["pan"]))
    seen, pids = set(), []
    for p in r2_personas():
        if D.source(p) == "pan" and p not in pu:
            continue
        if D.source(p) == "self":
            k = re.sub(r"\s+", " ", cat[p]["name"]).strip().casefold()
            if k in seen:
                continue
            seen.add(k)
        pids.append(p)
    rng = random.Random(seed)
    return sorted(rng.sample(pids, n))


def x2_null_requests(tokenizer_json, seeds=(0, 1, 2)):
    """Shuffled-text null for X2 (PREREG step 7a): the persona texts X of the fixed 4,000, tokenised by the 27B tokenizer,
    shuffled within source by W6's rule, decoded, and read in the same filled-slot frame as the real codes."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_json)
    cat, people = D.load_catalogue(), D.load_people()
    q1 = {q["id"]: q for q in atlas_questions()}[R2_QIDS[0]]["question"]
    pids = x2_null_subsample()
    texts = [canon_x(p, cat, people) for p in pids]
    rows = [tok.encode(t, add_special_tokens=False).ids for t in texts]
    srcs = [D.source(p) for p in pids]
    reqs = []
    for sd in seeds:
        for p, ids in zip(pids, _w6_shuffled(rows, srcs, sd)):
            sysx = FRAME.format(x=tok.decode(ids))
            reqs.append(dict(key=f"{p}|null{sd}", pid=p, cond=f"null{sd}", msgs=[{"role": "system", "content": sysx},
                             {"role": "user", "content": q1}], span=sysx))
    return reqs


if __name__ == "__main__":
    import collections
    reqs, rub, pq = s1_requests()
    print("S1 requests:", len(reqs), collections.Counter(r["kind"] for r in reqs), "personas:", len({r["pid"] for r in reqs}),
          "rubrics:", len(rub), "probe qs:", len(pq))
    print(collections.Counter(r["cond"] for r in reqs if r["kind"] == "x"))
    for pid, kind, conds, _ in s1_personas():
        print(f"  {kind:7s} {pid:40s}", " | ".join(f"{c}: {v[0][:70]}" for c, v in conds.items()))
    b, br = bridge_requests()
    print("bridge requests:", len(b), "personas:", len({r["pid"] for r in b}))
    s, sr, sq = s1_requests(limit_personas=5, n_questions=6)
    print("smoke:", len(s), sorted({r["pid"] for r in s}))
