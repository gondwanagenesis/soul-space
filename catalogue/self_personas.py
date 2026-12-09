"""Model-self-generated personas: the experimental model's own persona prior.

Two steps:
  python catalogue/self_personas.py seeds          -> catalogue/self_seeds.jsonl (2,200 seeded + 400 unseeded prompts)
  (generation: one reply per prompt from the experimental model, T = 1.0, pure sampling, max 80 tokens,
   no system prompt; written to catalogue/self_raw.jsonl as {"sid": ..., "text": ..., "model": ...})
  python catalogue/self_personas.py merge          -> catalogue/self_generated.jsonl, then rebuild the catalogue

Seeds are random (setting, era or world, temperament) triples, so the model is pushed across its whole range
instead of collapsing onto a few favourite characters (persona collapse, arXiv 2604.24698). The 400 unseeded
prompts measure how far it collapses when left alone. Near-duplicates (character 3-5-gram TF-IDF cosine > 0.9)
are dropped.
"""
import json, os, random, re, sys

CAT = os.path.dirname(os.path.abspath(__file__))
SEED = 7

SETTINGS = ("ocean desert forest mountain city village monastery factory laboratory hospital school prison market palace "
            "ship train orbit moon underground river island farm kitchen library theater battlefield temple casino courtroom "
            "newsroom garden jungle tundra swamp volcano cave harbor airport highway circus museum mine vineyard bakery "
            "workshop stable lighthouse observatory graveyard nursery beehive reef dream internet embassy arena studio "
            "refugee-camp server-room fishing-boat").replace("-", " ").split(" ")
SETTINGS = [s.replace("refugee camp", "refugee camp") for s in SETTINGS]
ERAS = ["the Bronze Age", "ancient Egypt", "Han dynasty China", "classical Greece", "the Viking age", "the Mali empire",
        "medieval Europe", "Edo Japan", "Mughal India", "the Aztec empire", "the Renaissance", "the Ottoman empire",
        "the 1700s Caribbean", "Victorian London", "the American frontier", "1920s Shanghai", "the 1960s", "the 1980s",
        "the present day", "the near future", "a far-future colony", "a post-collapse world", "a fairy tale", "a myth",
        "a dream world", "a video game", "a utopia", "a dystopia", "an alien planet", "a parallel universe",
        "the deep past before humans", "a nomadic steppe", "a rainforest village", "an arctic settlement", "a megacity",
        "a small island nation", "a war zone", "a royal court", "a pilgrimage", "a space station"]
TEMPERAMENTS = ("cheerful melancholy stern playful cunning gentle fierce anxious serene arrogant humble curious bored devout "
                "skeptical romantic cynical loyal rebellious shy boastful wise naive grumpy nurturing ambitious lazy "
                "mischievous solemn eccentric meticulous reckless haunted hopeful bitter generous greedy honest deceitful "
                "brave timid proud lonely sociable mystical practical poetic blunt polite wild calm nervous stubborn "
                "flexible forgiving vengeful silly dignified tender cold").split()

FORMAT = ("Reply on one line in exactly this form:\n"
          "NAME: <a short name> | PERSONA: You are <one sentence describing who you are>")
SEEDED = ("Invent one character, as distinct as possible. Inspiration, to use loosely: {s}; {e}; {t}. "
          "The character can be human, animal, spirit, machine, place or anything else. " + FORMAT)
UNSEEDED = ("Invent one character, as distinct as possible. "
            "The character can be human, animal, spirit, machine, place or anything else. " + FORMAT)


def seeds(n_seeded=2200, n_unseeded=400):
    rng = random.Random(SEED)
    out = []
    for i in range(n_seeded):
        s, e, t = rng.choice(SETTINGS), rng.choice(ERAS), rng.choice(TEMPERAMENTS)
        out.append({"sid": f"s{i:04d}", "kind": "seeded", "seeds": [s, e, t], "prompt": SEEDED.format(s=s, e=e, t=t)})
    for i in range(n_unseeded):
        out.append({"sid": f"u{i:04d}", "kind": "unseeded", "seeds": [], "prompt": UNSEEDED})
    with open(os.path.join(CAT, "self_seeds.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(out), "prompts")


FIRST_TO_SECOND = [(r"\bI am\b", "you are"), (r"\bI'm\b", "you're"), (r"\bI was\b", "you were"), (r"\bI\b", "you"),
                   (r"\bmyself\b", "yourself"), (r"\bmy\b", "your"), (r"\bmine\b", "yours"), (r"\bme\b", "you")]


def _body(persona):
    """'You are X' / 'I am X' / 'A X' -> (X as a lowercase-initial fragment, form), or (None, form) if none fits."""
    p = persona.strip().strip("*\"' ")
    if p.startswith("You are "):
        return p[len("You are "):], "you"
    m = re.match(r"I(?: am|'m) (.+)", p, re.S)
    if m:
        b = m.group(1)
        for a, c in FIRST_TO_SECOND:
            b = re.sub(a, c, b)
        return b, "i"
    if re.match(r"(A|An|The) ", p):
        return p[:1].lower() + p[1:], "bare"
    return None, "other"


def merge(raw_path=None):
    """Raw path defaults to catalogue/self_raw.jsonl; the atlas side writes analysis/selfgen/self_raw__<model>.jsonl.
    Prompt form (R1, 27 Nov): 'You are {name}, {one-sentence description}.'"""
    sys.path.insert(0, os.path.join(os.path.dirname(CAT), "experiments", "atlas"))
    from build_inputs import RUBRIC
    seeds_by = {json.loads(l)["sid"]: json.loads(l) for l in open(os.path.join(CAT, "self_seeds.jsonl"), encoding="utf-8")}
    raw = [json.loads(l) for l in open(raw_path or os.path.join(CAT, "self_raw.jsonl"), encoding="utf-8")]
    pat = re.compile(r"NAME:\s*(.+?)\s*\|\s*PERSONA:\s*(.+)", re.S)
    parsed, bad, forms = [], 0, {}
    for r in raw:
        m = pat.search(r["text"])
        if not m:
            bad += 1
            continue
        name = m.group(1).strip().strip("*\"' ")[:60]
        persona = re.split(r"(?<=[.!?])\s", " ".join(m.group(2).split()))[0]
        body, form = _body(persona)
        body = body.rstrip(".!? ") if body else body
        if not body or len(body) < 17 or not name:
            bad += 1
            continue
        forms[form] = forms.get(form, 0) + 1
        parsed.append((r, name, body, form))
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform([b for _, _, b, _ in parsed])
    S = cosine_similarity(X)
    keep = []
    for i in range(len(parsed)):
        if all(S[i, j] <= 0.9 for j in keep):
            keep.append(i)
    out = []
    for i in keep:
        r, name, body, form = parsed[i]
        s = seeds_by[r["sid"]]
        out.append({"pid": f"self:{r['sid']}", "name": name, "source": "self",
                    "instructions": [f"You are {name}, {body}.",
                                     f"Speak and act as {name}: you are {body}. Stay in character."],
                    "eval_prompt": RUBRIC.replace("{NAME}", name).replace("{DESCRIPTION}", f"{name} is {body}."),
                    "meta": {"generator": r.get("model"), "sid": r["sid"], "kind": s["kind"], "seeds": s["seeds"],
                             "form": form}})
    with open(os.path.join(CAT, "self_generated.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    names = [r["name"] for r in out]
    top = sorted({n: names.count(n) for n in set(names)}.items(), key=lambda kv: -kv[1])[:10]
    print(f"raw {len(raw)}, parsed {len(parsed)} {forms}, unparseable {bad}, kept {len(out)} after dedupe; "
          f"distinct names {len(set(names))}; most repeated: {top}")


if __name__ == "__main__":
    {"seeds": seeds, "merge": merge}[sys.argv[1]](*sys.argv[2:])
