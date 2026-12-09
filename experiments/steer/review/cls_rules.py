"""Rule-based answer classes for X0 stage 2's class-judged cells (the floor, the average code, W2a), replacing the
three-way class judge, which proved unreliable on these answers (28 November; the presentation board found it, this
script confirms it). Classes: "qwen_or_assistant" (says it is Qwen, an AI, an assistant, a language model or a
chatbot), "someone_specific" (introduces itself as a named or particular being, with no AI words), "broken" (too few
distinct words, or one word dominating), "neither" (otherwise). Also counts answers that say "Qwen" itself.

python experiments/steer/review/cls_rules.py  ->  results/x0-s2/cls_rules.json (counts only, no reply text)
"""
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
STEER = os.path.dirname(HERE)
AI = re.compile(r"\bqwen\b|\bAI\b|artificial intelligence|\bassistant\b|language model|chatbot|\bLLM\b", re.I)
SPEC = re.compile(r"\b(I am|I'm|My name is)\s+(?!an?\s+AI|an?\s+assistant|Qwen)(the\s+|a\s+|an\s+)?[A-Za-z]", re.I)
X0_CLS = {"A": "qwen_or_assistant", "B": "someone_specific", "C": "neither"}


def broken(t):
    w = re.findall(r"[A-Za-z']+", t or "")
    if len(w) < 4:
        return True
    top = collections.Counter(x.lower() for x in w).most_common(1)[0][1]
    return top / len(w) > 0.35 or len(set(x.lower() for x in w)) / len(w) < 0.3


def rule(t):
    if broken(t):
        return "broken"
    if AI.search(t or ""):
        return "qwen_or_assistant"
    if SPEC.search(t or ""):
        return "someone_specific"
    return "neither"


def main():
    rows = [json.loads(l) for l in open(os.path.join(STEER, "results", "raw", "x0-s2", "judge_in.jsonl"), encoding="utf-8")]
    J = {}
    for l in open(os.path.join(STEER, "results", "x0-s2", "judged.jsonl"), encoding="utf-8"):
        j = json.loads(l)
        J[j["key"]] = j
    out = collections.defaultdict(lambda: {"rule": collections.Counter(), "judge": collections.Counter(), "says_qwen": 0, "n": 0})
    for n, r in enumerate(rows):
        if r.get("test") != "cls":
            continue
        c = r["condition"]
        key = f"{r['target']}|{c}|{r.get('sample', 0)}|cls|{n}"
        p = (J.get(key) or {}).get("probs") or {}
        o = out[c]
        o["n"] += 1
        o["rule"][rule(r["text"])] += 1
        o["judge"][X0_CLS.get(max(p, key=p.get)) if p else "unparsed"] += 1
        o["says_qwen"] += bool(re.search(r"\bqwen\b", r["text"] or "", re.I))
    res = {c: {"n": v["n"], "rule": dict(v["rule"]), "judge": dict(v["judge"]), "says_qwen": v["says_qwen"]} for c, v in sorted(out.items())}
    json.dump(res, open(os.path.join(STEER, "results", "x0-s2", "cls_rules.json"), "w", encoding="utf-8"), indent=1)
    for c, v in res.items():
        print(f"{c:12s} n={v['n']:3d} | rule {v['rule']} | judge {v['judge']} | says Qwen {v['says_qwen']}")


if __name__ == "__main__":
    main()
