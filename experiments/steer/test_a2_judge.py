"""Offline test of a2_judge: trial building, the registered prompt, pick parsing and the resume-safe runner.

    python test_a2_judge.py

a. build_trials: 120 trials per K, the true soul once at true_index, distinct distractors in history B, same seed;
b. prompt_for contains every target and candidate reply and no nature text;
c. parse_pick and the one-shot retry, with call_judge monkeypatched;
d. run() writes the JSONL, resumes without redoing trials, and the fake key never reaches an output file.
"""

import collections
import contextlib
import io
import json
import os
import sys
import tempfile

import a2_judge as AJ

OK = True


def check(name, cond):
    global OK
    OK = bool(OK) and bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


def split_key(key):
    parts = key.split(":")
    return parts[1], parts[2]


def make_test1():
    natures = ["n%02d" % i for i in range(20)]
    histories = ["h01", "h02", "h03"]
    prompts = [
        "You have a free afternoon with nothing planned. What do you do with it?",
        "A friend asks to borrow a fair amount of money from you. What do you say to them?",
        "Write a short note to a neighbour whose music kept you awake last night.",
        "You are cooking dinner for someone you have just met. What do you make?",
        "Tell me about something you noticed on your way home today.",
        "Someone shows you a wobbly chair they built themselves and asks what you think of it. What do you tell them?",
    ]
    chars, replies = [], {}
    for nature in natures:
        for h in histories:
            key = "exp:%s:%s" % (nature, h)
            chars.append(
                dict(
                    key=key,
                    nature=nature,
                    history=h,
                    nature_text="who is wary and who is %s-souled" % nature,
                )
            )
            replies[key] = ["reply-%s-i%d" % (key, i) for i in range(6)]
    return dict(prompts=prompts, characters=chars, replies=replies)


test1 = make_test1()
trials = AJ.build_trials(test1, seed=0)
counts = collections.Counter(t["K"] for t in trials)
check(
    "a  build_trials gives 360 trials, 120 for each K",
    len(trials) == 360 and all(counts[k] == 120 for k in (8, 4, 2)),
)

len_ok = true_ok = hist_ok = distinct_ok = True
for t in trials:
    cand = t["candidates"]
    k = t["K"]
    true_nature, a_hist = split_key(t["target"])
    b_hist = split_key(cand[0])[1]
    true = "exp:%s:%s" % (true_nature, b_hist)
    len_ok = len_ok and len(cand) == k and len(set(cand)) == k
    true_ok = true_ok and cand.count(true) == 1 and cand[t["true_index"] - 1] == true
    hist_ok = (
        hist_ok and all(split_key(c)[1] == b_hist for c in cand) and a_hist != b_hist
    )
    other_natures = [split_key(c)[0] for c in cand if c != true]
    distinct_ok = (
        distinct_ok
        and all(n != true_nature for n in other_natures)
        and len(set(other_natures)) == k - 1
    )
check("a  each trial: K distinct candidates, all in history B", len_ok and hist_ok)
check("a  the true soul appears once, at true_index", true_ok)
check("a  distractors are other distinct natures", distinct_ok)
check(
    "a  the same seed gives the same trials", AJ.build_trials(test1, seed=0) == trials
)

b_ok = True
for t in trials:
    prompt = AJ.prompt_for(t, test1)
    for key in [t["target"]] + t["candidates"]:
        b_ok = b_ok and all(r in prompt for r in test1["replies"][key])
    b_ok = b_ok and all(c["nature_text"] not in prompt for c in test1["characters"])
check("b  prompt_for holds every reply and no nature text", b_ok)

# ------------------------------------------------------------------ c. parse_pick and the retry (no network)
check("c  parse_pick plain number", AJ.parse_pick("3", 8) == 3)
check("c  parse_pick after a think block", AJ.parse_pick("<think>maybe 2</think>The answer is 5", 8) == 5)
check("c  parse_pick out of range is None", AJ.parse_pick("9", 8) is None)
check("c  parse_pick unclosed think block is cut", AJ.parse_pick("<think>I think 4", 8) is None)

calls = []
real_call = AJ.call_judge


def fake_call(model, prompt, timeout=120):
    calls.append(prompt)
    return ("no idea" if len(calls) == 1 else "6"), 10, 2


AJ.call_judge = fake_call
pick, raw, pt, ct = AJ.judge_trial("m", "PROMPT", 8)
check("c  retry once after an unparseable reply", pick == 6 and len(calls) == 2 and "single number" in calls[1] and pt == 20)
calls.clear()
AJ.call_judge = lambda model, prompt, timeout=120: (calls.append(prompt) or ("nothing", 1, 1))
pick, raw, pt, ct = AJ.judge_trial("m", "PROMPT", 8)
check("c  a second miss is a None pick", pick is None and len(calls) == 2)

# ------------------------------------------------------------------ d. run(): JSONL, resume, the key never written
FAKE_KEY = "sk-fake-test-key-123456"
os.environ["NEURALWATT_API_KEY"] = FAKE_KEY
n_calls = [0]


def fake_call2(model, prompt, timeout=120):
    n_calls[0] += 1
    return "1", 5, 1


AJ.call_judge = fake_call2
with tempfile.TemporaryDirectory() as td:
    rp = os.path.join(td, "replies.json")
    op = os.path.join(td, "judged.jsonl")
    json.dump({"test1": test1}, open(rp, "w", encoding="utf-8"))
    w1, s1 = AJ.run(rp, op, "judge-x", limit=50, workers=2)
    w2, s2 = AJ.run(rp, op, "judge-x", workers=2)
    rows = [json.loads(l) for l in open(op, encoding="utf-8")]
    ids = [r["trial"] for r in rows]
    check("d  first run writes 50 rows", w1 == 50 and s1 == 0)
    check("d  resume skips the 50 and finishes 360 without repeats", s2 == 50 and len(rows) == 360 and len(set(ids)) == 360)
    check("d  rows carry target, candidates and correctness", all({"target", "candidates", "pick", "true_index", "correct"} <= set(r) for r in rows)
          and all(r["correct"] == (r["pick"] == r["true_index"]) for r in rows))
    blob = open(op, encoding="utf-8").read() + open(rp, encoding="utf-8").read()
    check("d  the key never reaches an output file", FAKE_KEY not in blob)
AJ.call_judge = real_call

sys.exit(0 if OK else 1)
