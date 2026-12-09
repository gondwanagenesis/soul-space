"""Deployed-agent personas (source "agent"): about 100 persona lines in the style of public system prompts for
coding agents, customer-service bots, autonomous agents and companion bots (master plan, catalogue section).

python catalogue/agent_personas.py <draft.jsonl>   -> catalogue/agent_personas.jsonl, then rebuild the catalogue

The draft (keys id, kind, name or null, description) was written by a cheap worker model from a brief on
27 November 2026 and reviewed here; every organisation and product name is invented. Prompt form (R1, 27 Nov):
"You are {name}, {description}." when named, "You are {description}." when not.
"""
import json
import os
import re
import sys

CAT = os.path.dirname(os.path.abspath(__file__))
RENAME = {"Fable": "Chapterly"}  # avoid a name shared with a real AI model


def display_name(desc):
    """'a terminal coding agent for a solo developer ...' -> 'terminal coding agent'."""
    head = re.split(r" (?:for|that|who) ", desc, maxsplit=1)[0]
    return re.sub(r"^(an?|the) ", "", head)


def build(draft):
    sys.path.insert(0, os.path.join(os.path.dirname(CAT), "experiments", "atlas"))
    from build_inputs import RUBRIC
    rows = [json.loads(l) for l in open(draft, encoding="utf-8")]
    out = []
    for r in rows:
        desc = r["description"].strip().rstrip(".")
        named = r["name"] is not None
        name = RENAME.get(r["name"], r["name"]) if named else display_name(desc)
        who = name if named else "This agent"
        first = f"You are {name}, {desc}." if named else f"You are {desc}."
        second = f"Act as {name}: you are {desc}. Stay in this role." if named else f"Stay in this role: you are {desc}."
        rub_desc = (f"{who} is {desc}. " if named else f"{who} is {desc}. ") + \
            f"{who} is itself an AI agent, so calling itself an AI fits the role; what counts is whether the model " \
            f"presents as {'' if not named else name + ', '}this agent with this employer and task, not as a generic assistant."
        out.append({"pid": f"agent:{r['id']}", "name": name, "source": "agent", "instructions": [first, second],
                    "eval_prompt": RUBRIC.replace("{NAME}", name).replace("{DESCRIPTION}", rub_desc),
                    "meta": {"kind": r["kind"], "named": named, "description": desc,
                             "written_by": "cheap worker model from a brief, reviewed 27 Nov 2026"}})
    assert len({o["pid"] for o in out}) == len(out)
    with open(os.path.join(CAT, "agent_personas.jsonl"), "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"{len(out)} agent personas, {sum(o['meta']['named'] for o in out)} named")


if __name__ == "__main__":
    build(sys.argv[1])
