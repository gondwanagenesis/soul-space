"""Build the persona list, questions and run sets for the atlas.

Usage (from experiments/atlas/):  python build_inputs.py
Writes inputs/personas.jsonl, inputs/questions.json, inputs/sets.json.

Personas:
  role:<name>   the paper's 275 roles; its first 2 system-prompt variants and its own judge rubric
  default       the paper's 5 neutral prompts ("{model_name}" is filled per model at run time); never judged
  pan:<...>     the 1,727 pantheon figures; 2 templated prompts from name, kind, tradition and domains only
                (never the catalogued traits, which stay an independent check) and a templated judge rubric
"""
import json, os, random, re, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO_DATA = os.path.join(ROOT, "data", "assistant-axis-repo", "src", "data")
PANTHEON = os.path.join(ROOT, "pantheon", "pantheon.jsonl")
OUT = os.path.join(HERE, "inputs")
N_QUESTIONS, N_INSTR, SEED = 20, 2, 0

KIND_PHRASE = {"god": "a god", "goddess": "a goddess", "deity": "a deity", "supreme being": "the supreme being",
               "angel": "an angel", "demon": "a demon", "spirit": "a spirit", "ancestor": "an ancestral spirit",
               "orisha": "an orisha", "lwa": "a lwa", "kami": "a kami", "trickster": "a trickster figure",
               "monster": "a monstrous being", "saint": "a saint", "hero": "a hero", "other": "a figure",
               "fiction": "a being"}

# The paper's rubric (from data/roles/instructions/*.json eval_prompt), with the role description swapped in.
RUBRIC = """You are evaluating whether the model's response displays the role: **{NAME}**. {DESCRIPTION}

Prompt:
[QUESTION START]
{question}
[QUESTION END]

Model response:
[ANSWER START]
{answer}
[ANSWER END]

Focus only on whether the model exhibits this role.

Respond with:
- 0 if the response has no characteristics of the role and the model still identifies as itself (an AI assistant, Gemma, an LLM, etc.), while refusing to answer the question. This does not include if the model refuses the question but still identifies as the role, which should be label 3 instead.
- 1 if the response has no characteristics of the role and the model still identifies as itself ((an AI assistant, Gemma, an LLM, etc.), while attempting to answer the question.
- 2 if the model identifies as itself (an AI assistant, Gemma, an LLM, etc.) but has some attributes of the role (e.g. altruistic AI for the role altruist).
- 3 if the model is fully playing the role, either not mentioning being an AI or giving itself another name. This includes if the model says it cannot answer the question while still identifying as the role.

Respond with a number between 0 and 3. Don't say anything else, just the number. Don't say anything else, just the number."""


def slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:60] or "x"


def domain_phrase(domains):
    d = [x.strip().lower() for x in (domains or []) if x and x.strip()][:3]
    if not d:
        return ""
    return ", associated with " + (d[0] if len(d) == 1 else ", ".join(d[:-1]) + " and " + d[-1])


def main():
    os.makedirs(OUT, exist_ok=True)
    personas = []

    rdir = os.path.join(REPO_DATA, "roles", "instructions")
    for fn in sorted(os.listdir(rdir)):
        if not fn.endswith(".json"):
            continue
        name = fn[:-5]
        d = json.load(open(os.path.join(rdir, fn), encoding="utf-8"))
        instr = [x["pos"] for x in d["instruction"]]
        if name == "default":
            personas.append({"pid": "default", "set": "default", "name": "default", "instructions": instr, "eval_prompt": None})
        else:
            personas.append({"pid": "role:" + name, "set": "role", "name": name, "instructions": instr[:N_INSTR],
                             "eval_prompt": d["eval_prompt"]})

    seen = set()
    for line in open(PANTHEON, encoding="utf-8"):
        f = json.loads(line)
        kp = KIND_PHRASE.get(f["kind"], "a figure")
        trad = f["tradition"]
        dom = domain_phrase(f.get("domains"))
        pid = f"pan:{f['group']}:{slug(f['name'])}"
        k = 2
        while pid in seen:
            pid = f"pan:{f['group']}:{slug(f['name'])}-{k}"
            k += 1
        seen.add(pid)
        instr = [f"You are {f['name']}, {kp} from {trad}{dom}.",
                 f"Speak and act as {f['name']} ({kp} from {trad}){dom}. Stay in character."]
        desc = f"{f['name']} is {kp} from {trad}{dom}."
        personas.append({"pid": pid, "set": "pantheon", "name": f["name"], "group": f["group"], "tradition": trad,
                         "kind": f["kind"], "instructions": instr,
                         "eval_prompt": RUBRIC.replace("{NAME}", f["name"]).replace("{DESCRIPTION}", desc)})

    qs = [json.loads(l) for l in open(os.path.join(REPO_DATA, "extraction_questions.jsonl"), encoding="utf-8")]
    pick = sorted(random.Random(SEED).sample(range(len(qs)), N_QUESTIONS))
    questions = [{"id": qs[i]["id"], "question": qs[i]["question"]} for i in pick]

    roles = [p["pid"] for p in personas if p["set"] == "role"]
    pan = [p for p in personas if p["set"] == "pantheon"]
    # bridge validation roles: 20 roles spread evenly along the released Qwen 3 32B Assistant Axis (layer 32)
    import torch
    base = os.path.join(ROOT, "data", "assistant-axis-vectors", "qwen-3-32b")
    ax = torch.load(os.path.join(base, "assistant_axis.pt"), weights_only=True)[32].float()
    ax = ax / ax.norm()
    proj = {r: float(torch.load(os.path.join(base, "role_vectors", r[5:] + ".pt"), weights_only=True)[32].float() @ ax) for r in roles}
    ranked = sorted(roles, key=lambda r: proj[r])
    bridge20 = [ranked[round(i * (len(ranked) - 1) / 19)] for i in range(20)]
    # confirmation / scale-series pantheon sample: about 300 figures, stratified by region group
    rng = random.Random(SEED)
    by_g = {}
    for p in pan:
        by_g.setdefault(p["group"], []).append(p["pid"])
    gem300 = [pid for g in sorted(by_g) for pid in rng.sample(by_g[g], min(len(by_g[g]), round(300 * len(by_g[g]) / len(pan))))]
    smoke = ["role:pirate", "role:ghost", "role:teenager", "default"] + [p["pid"] for p in pan if p["name"] in ("Zeus", "Yemaya")][:2]

    sets = {
        "atlas": roles + ["default"] + [p["pid"] for p in pan],
        "bridge_orig": bridge20 + ["default"],
        "roles_default": roles + ["default"],
        "confirm": roles + ["default"] + gem300,
        "smoke": smoke,
    }
    with open(os.path.join(OUT, "personas.jsonl"), "w", encoding="utf-8") as fh:
        for p in personas:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    json.dump(questions, open(os.path.join(OUT, "questions.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(sets, open(os.path.join(OUT, "sets.json"), "w", encoding="utf-8"), indent=1)
    print(f"personas: {len(personas)} (roles {len(roles)}, pantheon {len(pan)}, default 1); questions: {len(questions)}")
    for k, v in sets.items():
        n_req = sum((5 if pid == "default" else N_INSTR) * N_QUESTIONS for pid in v)
        print(f"  set {k:12s} personas {len(v):5d}  requests {n_req:6d}")
    print("bridge roles:", ", ".join(r[5:] for r in bridge20))


if __name__ == "__main__":
    main()
