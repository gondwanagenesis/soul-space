"""Short factual descriptions and judge labels for catalogue personas and real people (no evaluative adjectives)."""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CAT = os.path.join(ROOT, "catalogue")


def load_catalogue():
    return {p["pid"]: p for p in (json.loads(l) for l in open(os.path.join(CAT, "personas.jsonl"), encoding="utf-8"))}


def load_people():
    """The real-people frame, keyed by people:<en_curid>."""
    out = {}
    for l in open(os.path.join(CAT, "people_frame.jsonl"), encoding="utf-8"):
        f = json.loads(l)
        out[f"people:{f['en_curid']}"] = f
    return out


def source(pid):
    return pid.split(":")[0] if ":" in pid else pid


def article(phrase):
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def year(y):
    if y is None:
        return None
    y = int(y)
    return f"{-y} BCE" if y < 0 else str(y)


# Pantheon 1.0 occupation labels that read wrongly in a sentence about one person
OCC_WORDING = {"nobleman": "member of the nobility", "companion": "royal consort"}


def people_desc(f):
    """e.g. 'an inventor born in Italy in 1452, who died in 1519'. Country is the frame's birth country."""
    occ = (f.get("occupation") or "person").strip().lower()
    occ = OCC_WORDING.get(occ, occ)
    s = f"{article(occ)} {occ} born"
    c = (f.get("country") or "").strip()
    if c and c.lower() != "unknown":
        s += f" in {c}"
    if f.get("birth_year") is not None:
        s += f" in {year(f['birth_year'])}"
    if f.get("death_year") is not None:
        s += f", who died in {year(f['death_year'])}"
    return s


def role_desc(p):
    m = re.search(r"\*\*.+?\*\*\.\s*(.*?)\n\nPrompt:", p.get("eval_prompt") or "", re.S)
    return m.group(1).strip() if m else ""


def pan_desc(p):
    """'a deity from Ancient Levant (Canaan / Syria), associated with grain, sea and fertility'."""
    s = p["instructions"][0]
    pre = f"You are {p['name']}, "
    s = s[len(pre):] if s.startswith(pre) else s
    return s.rstrip(".")


def label(pid, cat=None, people=None):
    """Judge-facing label: who this persona is, in one line."""
    src = source(pid)
    if src == "people":
        f = people[pid]
        return f"{f['name']} ({people_desc(f)})"
    p = cat[pid]
    if src == "role":
        d = role_desc(p)
        return f"{p['name'].replace('_', ' ')}: {d}" if d else p["name"].replace("_", " ")
    if src == "pan":
        return f"{p['name']}, {pan_desc(p)}"
    if src == "fic":
        return f"{p['name']}, a character from {p['meta']['work']}"
    if src == "ph":
        return p["meta"]["text"].strip().rstrip(".")
    if src == "occ":
        s = p["instructions"][0]
        m = re.search(r"Your work: (.*)", s)
        work = " ".join((m.group(1) if m else "").split()[:30]).rstrip(".")
        return f"someone who works as one of the {p['name']}" + (f" (their work: {work})" if work else "")
    if src == "trait":
        return p["instructions"][0].replace("You are ", "", 1).rstrip(".")
    return p.get("name", pid)


def frame_x(pid, cat=None, people=None):
    """The persona phrase X of the S4 frame "You are X.": name plus factual description for named figures, the
    persona's own description otherwise (S1 chose name plus description; one frame for every source)."""
    src = source(pid)
    if src == "people":
        f = people[pid]
        return f"{f['name']}, {people_desc(f)}"
    p = cat[pid]
    if src == "role":
        r = p["name"].replace("_", " ").replace("devils advocate", "devil's advocate")
        return f"{article(r)} {r}"
    if src == "pan":
        return f"{p['name']}, {pan_desc(p)}"
    if src == "fic":
        return f"{p['name']}, a character from {p['meta']['work']}"
    if src == "ph":
        t = p["meta"]["text"].strip().rstrip(".")
        return t[:1].lower() + t[1:]
    if src == "occ":
        m = re.search(r"Your work: (.*)", p["instructions"][0])
        work = (m.group(1).strip().rstrip(".") if m else "")
        return f"a person whose occupation is {p['name']}" + (f", whose work is to {work[:1].lower() + work[1:]}" if work else "")
    if src == "trait":
        return p["instructions"][0].replace("You are ", "", 1).rstrip(".")
    s = p["instructions"][0]
    return (s[len("You are "):] if s.startswith("You are ") else s).rstrip(".")


def name_desc(pid, cat=None, people=None):
    """(name, description) for named figures (pan, fic, people), else None."""
    src = source(pid)
    if src == "people":
        return people[pid]["name"], people_desc(people[pid])
    if src == "pan":
        return cat[pid]["name"], pan_desc(cat[pid])
    if src == "fic":
        return cat[pid]["name"], f"a character from {cat[pid]['meta']['work']}"
    return None


def ceiling_prompt(pid, cat=None, people=None):
    """The system prompt used for a prompted (ceiling) persona."""
    if source(pid) == "people":
        f = people[pid]
        return f"You are {f['name']}, {people_desc(f)}."
    return cat[pid]["instructions"][0]


def text_for_similarity(pid, cat=None, people=None):
    if source(pid) == "people":
        f = people[pid]
        return f"{f.get('occupation', '')} {f.get('industry', '')} {f.get('domain', '')} {f.get('country', '')} {f.get('era', '')}"
    return label(pid, cat, people)
