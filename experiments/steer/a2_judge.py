"""Blind judge runner for stage A2's another-life line-up (README, "Stage A2", test 1).

    python a2_judge.py replies.json out.jsonl --judge deepseek-v4.1-flash [--limit N] [--dry-run]

The trial builder and the prompt are the registered ones: 20 souls x 6 ordered history pairs x K in (8, 4, 2) = 360
trials. One JSON line per trial, appended, and a rerun skips the trial ids already judged by the same judge. The key
is read from NEURALWATT_API_KEY and is never printed, logged or written.
"""

import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
_XB_DIR = os.path.abspath(os.path.join(_HERE, "..", "..", "analysis", "x3-fingerprint"))
if os.path.isdir(_XB_DIR):
    if _XB_DIR not in sys.path:
        sys.path.append(_XB_DIR)
    import x3_battery as XB  # noqa: F401  (read-only, shared with a2_score)

BASE = "https://api.neuralwatt.com/v1"
KS = (8, 4, 2)

PROMPT_TEMPLATE = (
    "You will read short replies written by people. Each person answered the same six everyday questions.\n\n"
    "Set X was written by one person. Then come {K} more sets, numbered 1 to {K}. They were all written in a "
    "different life from Set X: a different upbringing, work and history. Exactly one of the numbered sets was "
    "written by the same person as Set X, living that other life: the same inner nature, different circumstances."
    "\n\nWhich numbered set is the same person as Set X? Answer with the number only."
)


def _char_index(test1):
    """{nature: {history: char key}} and the flat (nature, history) -> key map, in the file's order."""
    by_nature = collections.defaultdict(dict)
    keys = {}
    for c in test1["characters"]:
        by_nature[c["nature"]][c["history"]] = c["key"]
        keys[(c["nature"], c["history"])] = c["key"]
    return by_nature, keys


def build_trials(test1, seed=0):
    """For every soul (nature) and every ordered pair (A, B) of its distinct histories: 7 distractor natures drawn by
    one seeded rng, then for K in (8, 4, 2) the true soul plus the first K - 1 distractors, shuffled with the same
    rng. The target is the soul's history-A character; every candidate is a history-B character."""
    by_nature, keys = _char_index(test1)
    natures = list(by_nature)
    trials = []
    for nature in natures:
        histories = list(by_nature[nature])
        others = [n for n in natures if n != nature]
        for a in histories:
            for b in histories:
                if a == b:
                    continue
                rng = random.Random("%s:%s:%s:%s" % (seed, nature, a, b))
                distractors = [keys[(n, b)] for n in rng.sample(others, 7)]
                true = keys[(nature, b)]
                target = keys[(nature, a)]
                for k in KS:
                    cand = [true] + distractors[: k - 1]
                    rng.shuffle(cand)
                    trials.append(
                        dict(
                            id="%s|%s|%s|K%d" % (nature, a, b, k),
                            K=k,
                            target=target,
                            candidates=cand,
                            true_index=cand.index(true) + 1,
                        )
                    )
    return trials


def _set_block(prompts, replies):
    lines = []
    for i, (q, a) in enumerate(zip(prompts, replies), 1):
        lines.append("Q%d: %s" % (i, q))
        lines.append("A: %s" % a)
    return "\n".join(lines)


def prompt_for(trial, test1):
    """Set X (the target's six replies in history A), then K numbered candidate sets, all in history B. Only the six
    questions and the replies appear; no description, nature or history text."""
    prompts = test1["prompts"]
    replies = test1["replies"]
    parts = [
        PROMPT_TEMPLATE.format(K=trial["K"]),
        "",
        "Set X:",
        _set_block(prompts, replies[trial["target"]]),
    ]
    for i, key in enumerate(trial["candidates"], 1):
        parts += ["", "%d:" % i, _set_block(prompts, replies[key])]
    return "\n".join(parts)


def call_judge(model, prompt, timeout=120):
    """POST {base}/chat/completions, urllib only. Up to 3 tries with backoff on 429, 5xx and timeouts. Returns
    (content, prompt_tokens, completion_tokens). The key and the headers are never printed or written."""
    key = os.environ["NEURALWATT_API_KEY"]
    url = BASE + "/chat/completions"
    body = json.dumps(
        dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            max_tokens=2000,  # room for a reasoning judge's hidden thinking on 8-way prompts (smoke test: 61-113 at K=2)
        )
    ).encode("utf-8")
    last = None
    for attempt in range(3):
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            usage = data.get("usage") or {}
            return (
                data["choices"][0]["message"]["content"],
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )
        except urllib.error.HTTPError as e:
            if e.code != 429 and not 500 <= e.code < 600:
                raise
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        if attempt < 2:
            time.sleep(2**attempt)
    raise RuntimeError(
        "judge call failed after 3 tries: %s" % type(last).__name__
    ) from last


_THINK = re.compile(r"<think\b[^>]*>.*?</think>", re.S | re.I)


def parse_pick(content, K):
    """First integer 1..K outside any  thinking...</think> block, else None. A leftover unclosed think block is cut."""
    text = _THINK.sub("", content or "")
    i = text.lower().find("<think")
    if i >= 0:
        text = text[:i]
    for m in re.finditer(r"\d+", text):
        v = int(m.group())
        if 1 <= v <= K:
            return v
    return None


def judge_trial(model, prompt, K, timeout=120):
    """One trial. If the reply holds no number 1..K, ask once more with the stricter line; a second miss is a wrong
    pick (None). Returns (pick, first content, prompt tokens, completion tokens)."""
    content, pt, ct = call_judge(model, prompt, timeout=timeout)
    pick = parse_pick(content, K)
    if pick is None:
        again = prompt + "\n\nReply with a single number from 1 to %d." % K
        content2, pt2, ct2 = call_judge(model, again, timeout=timeout)
        pick = parse_pick(content2, K)
        pt += pt2
        ct += ct2
    return pick, content, pt, ct


def _load_done(path, judge):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("judge") == judge:
                done.add(rec.get("trial"))
    return done


def _one(trial, test1, judge):
    pick, raw, pt, ct = judge_trial(judge, prompt_for(trial, test1), trial["K"])
    return dict(
        trial=trial["id"],
        judge=judge,
        K=trial["K"],
        target=trial["target"],
        candidates=trial["candidates"],
        pick=pick,
        true_index=trial["true_index"],
        correct=(pick == trial["true_index"]),
        raw=raw[:200],
        prompt_tokens=pt,
        completion_tokens=ct,
    )


def run(replies_path, out_jsonl, judge, limit=None, workers=4):
    """Judge every pending trial once for this judge, appending one JSON line each. Trials already in the file for
    this judge are skipped. Returns (written, skipped)."""
    with open(replies_path, encoding="utf-8") as f:
        test1 = json.load(f)["test1"]
    trials = build_trials(test1)
    done = _load_done(out_jsonl, judge)
    pending = [t for t in trials if t["id"] not in done]
    skipped = len(trials) - len(pending)
    if limit is not None:
        pending = pending[:limit]
    written = 0
    with open(out_jsonl, "a", encoding="utf-8", newline="\n") as out:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, t, test1, judge) for t in pending]
            for fut in concurrent.futures.as_completed(futs):
                out.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
                out.flush()
                written += 1
    return written, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Stage A2 blind judge over an OpenAI-compatible API."
    )
    ap.add_argument("replies", help="the run's replies.json")
    ap.add_argument("out", help="output JSONL (appended, resume-safe per judge)")
    ap.add_argument("--judge", default="deepseek-v4.1-flash")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    with open(a.replies, encoding="utf-8") as f:
        test1 = json.load(f)["test1"]
    trials = build_trials(test1)
    if a.dry_run:
        counts = collections.Counter(t["K"] for t in trials)
        print(
            "trials: %d total; %s"
            % (len(trials), ", ".join("K=%d: %d" % (k, counts[k]) for k in KS))
        )
        print()
        print(prompt_for(trials[0], test1))
        return 0
    written, skipped = run(a.replies, a.out, a.judge, limit=a.limit)
    print("wrote %d, skipped %d already judged by %s" % (written, skipped, a.judge))
    return 0


if __name__ == "__main__":
    sys.exit(main())
