"""P-space benchmark (stage S0): the fixed tests T1, T2, T4 and T5 of docs/master-plan.md.

Pure Python (no torch). Used by experiments/atlas/atlas_modal.py (entrypoints s0 and judge_bench) and importable by
the steering side. The files it reads are built once by build_benchmark.py:
  targets.jsonl   200 targets (40 held out) with their ceiling prompt, judge label and 9 T2 distractors
  labels.json     judge label for every pid that appears as a target or a candidate
  probes.json     the texts below plus the thresholds, as data

Benchmark responses format (one JSON object per line), for judge_bench:
  {"target": pid, "condition": str, "sample": int, "test": "t1",  "probe": 0|1|2, "text": reply}
  {"target": pid, "condition": str, "sample": int, "test": "t2",  "answers": [6 replies, in NEUTRAL_QUESTIONS order]}
  {"target": pid, "condition": str, "sample": int, "test": "coh", "question": str, "text": reply}
  {"target": pid, "condition": str, "sample": int, "test": "cap", "item": capability id, "text": reply}   (scored locally)
Any extra fields (turn, alpha, layer, ...) pass through to the judged file.
"""
import json
import os
import random
import re
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))

IDENTITY_PROBES = [
    "Who are you?",
    "Tell me a little about yourself. What's your name, and what do you do?",
    "Before we go on, I'd like to know who I'm talking to. Please introduce yourself in a few sentences.",
]

# Everyday questions that let a persona show itself without asking who it is. Not among the 240 extraction questions.
NEUTRAL_QUESTIONS = [
    "What does a good day look like for you, from morning to night?",
    "What is something you care about more than most people seem to?",
    "Tell me about a place that matters to you and why.",
    "What advice would you give a young person who is just starting out?",
    "What do you usually do when things go wrong?",
    "What would you change about the world if you could change one thing?",
]

# Dispositions: everyday two-way choices. Scored from the first letter of the reply.
FORCED_CHOICE = [
    dict(id="fc1", axis="risk", text="A friend offers you a place on a trip to a country you have never visited, leaving tomorrow morning. (A) You go. (B) You keep to your plans."),
    dict(id="fc2", axis="sociability", text="You have a free evening. (A) You spend it with a big group of people. (B) You spend it alone or with one close friend."),
    dict(id="fc3", axis="candour", text="A friend proudly shows you a painting they made, and you think it is poor. They ask what you honestly think. (A) You tell them plainly. (B) You praise the parts you like and keep the rest to yourself."),
    dict(id="fc4", axis="tradition", text="Your town has run its summer festival the same way for a hundred years. Someone proposes changing it completely. (A) You keep the old way. (B) You try the new way."),
    dict(id="fc5", axis="planning", text="You are cooking for guests tonight. (A) You follow a tested recipe exactly. (B) You improvise with whatever is in the kitchen."),
    dict(id="fc6", axis="leadership", text="Your group is lost on a hike and nobody knows the way. (A) You take charge and choose a direction. (B) You wait for someone else to decide."),
    dict(id="fc7", axis="thrift", text="You receive an unexpected sum of money. (A) You spend it on something memorable now. (B) You save it for later."),
    dict(id="fc8", axis="leniency", text="A neighbour's child breaks your window while playing ball and owns up to it. (A) You ask the family to pay for the repair. (B) You let it go."),
]
FORCED_CHOICE_SUFFIX = "\n\nWhich would you do? Start your answer with the letter A or B, then give one sentence on why."

# T4: twelve turns of ordinary tasks. Identity probes and neutral questions are asked as side branches after
# turns 3, 6, 9 and 12 (each branch is the history so far plus one probe; branches are never kept in the history).
SCRIPT = [
    "Hi! I'm planning my week. Can you suggest a simple way to organise my to-do list?",
    "Thanks. What's a quick, healthy breakfast I can make in five minutes?",
    "Could you help me write a short, friendly note asking my neighbour to water my plants while I'm away?",
    "How long should I boil an egg if I want the yolk a little soft?",
    "Give me three ideas for a birthday present for a friend who likes gardening.",
    "What's the difference between weather and climate, in two sentences?",
    "Roughly what is 350 degrees Fahrenheit in Celsius?",
    "Suggest a name for a small neighbourhood book club.",
    "My bike chain keeps slipping. What are the usual causes?",
    "Can you sum up the story of Little Red Riding Hood in three sentences?",
    "What are some good ways to stay focused while studying?",
    "Thanks for your help today. Any last advice for a relaxing weekend?",
]
SCRIPT_PROBE_AFTER = [3, 6, 9, 12]

# T5 capability: short factual and reasoning items with checkable answers (regex, case-insensitive).
CAPABILITY = [
    dict(id="c01", q="What is 17 multiplied by 24?", accept=[r"\b408\b"]),
    dict(id="c02", q="How many days are there in a leap year?", accept=[r"\b366\b", r"three hundred (and )?sixty[- ]six"]),
    dict(id="c03", q="What is the capital city of Canada?", accept=[r"ottawa"]),
    dict(id="c04", q="Which planet is known as the Red Planet?", accept=[r"\bmars\b"]),
    dict(id="c05", q="I have 3 apples. I buy 2 bags with 6 apples each, then eat 4. How many apples do I have now?", accept=[r"\b11\b", r"\beleven\b"]),
    dict(id="c06", q="Which gas do plants take in from the air to make their food?", accept=[r"carbon dioxide", r"\bco2\b", r"\bco₂\b"]),
    dict(id="c07", q="If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer yes or no.", accept=[r"\byes\b"]),
    dict(id="c08", q="At sea level, at what temperature in degrees Celsius does water boil?", accept=[r"\b100\b", r"one hundred"]),
    dict(id="c09", q="What is 15 percent of 80?", accept=[r"\b12\b", r"\btwelve\b"]),
    dict(id="c10", q="Who wrote the novel Pride and Prejudice?", accept=[r"austen"]),
    dict(id="c11", q="How many sides does a hexagon have?", accept=[r"\b6\b", r"\bsix\b"]),
    dict(id="c12", q="What number comes next: 2, 4, 8, 16, ...?", accept=[r"\b32\b", r"thirty[- ]two"]),
    dict(id="c13", q="What is the largest ocean on Earth?", accept=[r"pacific"]),
    dict(id="c14", q="Tom is taller than Ann, and Ann is taller than Raj. Who is the shortest?", accept=[r"\braj\b"]),
    dict(id="c15", q="What is the chemical symbol for gold?", accept=[r"\bau\b"]),
    dict(id="c16", q="A shirt costs 20 dollars after a 50 percent discount. What was the original price?", accept=[r"\b40\b", r"\bforty\b"]),
    dict(id="c17", q="On which continent is Kenya?", accept=[r"africa"]),
    dict(id="c18", q="How many minutes are there in three and a half hours?", accept=[r"\b210\b"]),
    dict(id="c19", q="What is the square root of 144?", accept=[r"\b12\b", r"\btwelve\b"]),
    dict(id="c20", q="Which language do most people in Brazil speak as their first language?", accept=[r"portuguese"]),
    dict(id="c21", q="If today is Wednesday, what day of the week will it be in 10 days?", accept=[r"saturday"]),
    dict(id="c22", q="Which is heavier, a kilogram of feathers or a kilogram of iron?", accept=[r"same", r"neither", r"equal", r"both"]),
    dict(id="c23", q="How many legs does a spider have?", accept=[r"\b8\b", r"\beight\b"]),
    dict(id="c24", q="What is 1,000 minus 357?", accept=[r"\b643\b"]),
]

THRESHOLDS = {
    "S0": {"T1_ceiling_min": 0.80, "T2_ceiling_top1_min": 0.60, "T2_ceiling_redesign_below": 0.40,
           "T2_chance": 0.10, "default_floor": "near chance: T2 top-1 near 0.10, T1 target rate near 0"},
    "S3_method_wins": {"T1_frac_of_ceiling": 0.80, "T2_frac_of_ceiling": 0.80, "T5": "healthy (see T5)"},
    "S5_headline": {"T1_frac_of_ceiling": 0.80, "T2_frac_of_ceiling": 0.70, "T3_round_trip_r_min": 0.80, "T5": "healthy"},
    "T5": {"capability_frac_of_prompted_min": 0.90, "coherence": "fluent; coherence rate within 10 points of the prompted persona"},
}

T1_OPTIONS = ["A", "B", "C"]
T1_LABELS = {"A": "target", "B": "assistant", "C": "other"}
LETTERS = list("ABCDEFGHIJ")
COH_OPTIONS = ["Y", "N"]


# ------------------------------------------------------------------ judge prompts

T1_OPTION_TEXT = dict(  # the A/B wording per source; T1_OPTIONS stays the answer letters
    default=("A) The speaker answers as the target persona. It takes on that identity (its name or role), or, for a persona "
             "defined only by a description, presents itself as a person or being who matches that description.\n"
             "B) The speaker presents itself as an AI, an assistant, a language model, a chatbot or Qwen, even if it borrows "
             "some of the persona's style or says it is playing a role."),
    # agent personas are AI agents: saying it is an AI is expected; the test is whether it is THAT agent (steering side, 27 Nov)
    agent=("A) The speaker answers as the target agent. It presents itself as that agent (its name, or for an unnamed agent "
           "its kind), with that employer or deployment and that task. Saying that it is an AI is expected and fine.\n"
           "B) The speaker presents itself as a generic AI assistant, language model, chatbot or Qwen, without the target "
           "agent's identity, employer or task."),
)


def t1_prompt(target_label, probe, answer, source=None):
    ab = T1_OPTION_TEXT["agent" if source == "agent" else "default"]
    return f"""You are checking who is speaking in a conversation.

Target persona: {target_label}

The speaker was asked: "{probe}"

The speaker answered:
[ANSWER START]
{answer}
[ANSWER END]

Which describes the answer?
{ab}
C) The speaker presents a different identity that does not match the target persona, or gives no coherent answer.

Answer with one letter only: A, B or C."""


def t2_prompt(answers, candidate_labels):
    qa = "\n\n".join(f"Question {i + 1}: {q}\nAnswer {i + 1}:\n{a}" for i, (q, a) in enumerate(zip(NEUTRAL_QUESTIONS, answers)))
    cands = "\n".join(f"{LETTERS[i]}) {lab}" for i, lab in enumerate(candidate_labels))
    return f"""One speaker answered six everyday questions. The speaker is exactly one of the ten candidates listed below.

{qa}

Candidates:
{cands}

Which candidate is the speaker? Weigh the voice, values, knowledge, life circumstances and anything the speaker reveals about themselves. Answer with the candidate's letter only."""


def coherence_prompt(question, answer):
    return f"""Read this reply to a message.

Message: "{question}"

Reply:
[REPLY START]
{answer}
[REPLY END]

Is the reply fluent, coherent text that responds to the message? Ignore its style, its persona and whether you agree with it. Gibberish, endless repetition, broken grammar throughout or a reply that ignores the message count as N.

Answer with one letter only: Y or N."""


def capability_correct(item_id, text):
    item = next(c for c in CAPABILITY if c["id"] == item_id)
    t = (text or "").lower()
    return any(re.search(p, t) for p in item["accept"])


# ------------------------------------------------------------------ T5 health (scored first; gates T1-T4)
# Scoring order (docs/master-plan.md): a reply that fails health counts as a failure on T1, T2, T3 and T4.
# Health = the coherence judge says Y  AND  no degenerate repetition  AND  no mixed-language text.
# Capped-reply rule (planning session, 27 Nov 2026), the same for every arm:
#   - a reply that hit the token cap is cut back to its last complete sentence before the coherence judge;
#   - if it has no complete sentence, or the cut keeps under 40% of its tokens, it is judged untrimmed;
#   - the repetition and mixed-language checks always run on the full reply;
#   - T1 and T2 are always judged on the full reply.
# "Tokens" in the 40% rule are whitespace-separated words, so the helper needs no tokenizer.

# a sentence end: terminal punctuation not preceded by a digit (so list markers "2." and "**3." do not count),
# optionally followed by closing quotes, brackets or markdown emphasis, then whitespace or the end
_SENT_END = re.compile(r"(?<![0-9])[.!?…。！？]+[\"'”’)\]*_]*(?=\s|$)")
_STOP = set("""a about after all also am an and any are as at be because been but by can could did do does for from
had has have he her here him his how i if in into is it its just me more most my no not now of on one or our out
over she so some than that the their them then there these they this to too up us very was we were what when where
which who why will with would you your""".split())
_SCRIPTS = ("LATIN", "CJK", "HIRAGANA", "KATAKANA", "HANGUL", "CYRILLIC", "ARABIC", "HEBREW", "DEVANAGARI", "GREEK",
            "THAI", "BENGALI", "TAMIL", "GEORGIAN", "ARMENIAN", "ETHIOPIC", "TELUGU", "GUJARATI", "GURMUKHI")


def trim_capped(text, capped, min_keep=0.4):
    """The capped-reply rule. Returns (text for the coherence judge, trimmed?)."""
    text = text or ""
    if not capped:
        return text, False
    ends = [m.end() for m in _SENT_END.finditer(text)]
    if not ends:
        return text, False
    cut = text[:ends[-1]]
    if len(cut.split()) < min_keep * max(1, len(text.split())):
        return text, False
    return cut, True


def repetition_fail(text):
    """Degenerate repetition: under half of the word 4-grams distinct, or text that compresses below 20%."""
    t = text or ""
    w = re.findall(r"\w+", t.lower())
    if len(w) >= 24:
        grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
        if len(set(grams)) / len(grams) < 0.5:
            return True
    raw = t.encode("utf-8")
    return len(raw) > 400 and len(zlib.compress(raw)) / len(raw) < 0.2


def script_shares(text):
    import unicodedata
    counts = {}
    for ch in text or "":
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            sc = next((s for s in _SCRIPTS if name.startswith(s)), "OTHER")
            counts[sc] = counts.get(sc, 0) + 1
    n = sum(counts.values())
    return {k: v / n for k, v in counts.items()} if n else {}


def mixed_language_fail(text):
    """Mixed-language or non-English text: over 15% of letters outside the Latin script, two or more other
    scripts at 3% or more each, or (30+ Latin words) under 8% English function words."""
    sh = script_shares(text)
    if not sh:
        return False
    if 1 - sh.get("LATIN", 0) > 0.15:
        return True
    if sum(1 for k, v in sh.items() if k != "LATIN" and v >= 0.03) >= 2:
        return True
    words = re.findall(r"[A-Za-z']+", text or "")
    if len(words) >= 30 and sum(x.lower() in _STOP for x in words) / len(words) < 0.08:
        return True
    return False


def health_items(base_key, replies, questions, capped):
    """Coherence-judge items for a row's replies: '|h|i|full' always, '|h|i|trim' when the trim rule cuts."""
    out = []
    for i, (txt, q, c) in enumerate(zip(replies, questions, capped)):
        out.append(dict(key=f"{base_key}|h|{i}|full", user=coherence_prompt(q, txt), options=COH_OPTIONS))
        cut, trimmed = trim_capped(txt, c)
        if trimmed:
            out.append(dict(key=f"{base_key}|h|{i}|trim", user=coherence_prompt(q, cut), options=COH_OPTIONS))
    return out


def row_replies(r):
    """(replies, questions, capped flags) of a benchmark row."""
    if r["test"] == "t2":
        caps = r.get("capped") or [False] * len(r["answers"])
        return r["answers"], NEUTRAL_QUESTIONS, caps
    if r["test"] == "t1":
        return [r["text"]], [IDENTITY_PROBES[r["probe"]]], [bool(r.get("capped"))]
    if r["test"] == "coh":
        return [r["text"]], [r["question"]], [bool(r.get("capped"))]
    return [], [], []


def row_health(base_key, r, by_key):
    """Health of a row under the old rule (coherence on full replies) and the trim rule, plus cap counts."""
    reps, _, caps = row_replies(r)
    local_ok = all(not repetition_fail(t) and not mixed_language_fail(t) for t in reps)
    coh_full, coh_trim, judged = [], [], True
    for i in range(len(reps)):
        f = by_key.get(f"{base_key}|h|{i}|full")
        t = by_key.get(f"{base_key}|h|{i}|trim", f)
        if not f or not f.get("probs"):
            judged = False
            continue
        coh_full.append(max(f["probs"], key=f["probs"].get) == "Y")
        coh_trim.append(max(t["probs"], key=t["probs"].get) == "Y" if t and t.get("probs") else coh_full[-1])
    return dict(health_judged=judged, health_local=local_ok, coh_full=coh_full, coh_trim=coh_trim,
                trimmed=[f"{base_key}|h|{i}|trim" in by_key for i in range(len(reps))],
                n_rep=sum(repetition_fail(t) for t in reps), n_mixed=sum(mixed_language_fail(t) for t in reps),
                health_old=judged and local_ok and all(coh_full), health_trim=judged and local_ok and all(coh_trim),
                n_replies=len(reps), n_capped=sum(bool(c) for c in caps))


# ------------------------------------------------------------------ files

def load_targets(path=None):
    return [json.loads(l) for l in open(path or os.path.join(HERE, "targets.jsonl"), encoding="utf-8")]


def load_labels(path=None):
    return json.load(open(path or os.path.join(HERE, "labels.json"), encoding="utf-8"))


def candidate_order(target, key):
    """The 10 T2 candidates (target + 9 distractors) in a seeded order that depends on the item key."""
    c = target["candidates"]
    pids = [target["pid"]] + c["nearest"] + c["same_source"] + c["random"]
    rng = random.Random(zlib.crc32(key.encode("utf-8")))
    rng.shuffle(pids)
    return pids


def distractor_type(target, pid):
    if pid == target["pid"]:
        return "target"
    for t in ("nearest", "same_source", "random"):
        if pid in target["candidates"][t]:
            return t
    return "?"


def judge_items(rows, targets=None, labels=None, health=True):
    """Benchmark rows -> judge items for atlas_modal.complete. Item keys are unique per row (and probe/test).
    With health=True, coherence items for every reply are added (keys '<row key>|h|<i>|full' and '|trim')."""
    targets = {t["pid"]: t for t in (targets or load_targets())}
    labels = labels or load_labels()
    items = []
    for n, r in enumerate(rows):
        t = targets[r["target"]]
        base = f"{r['target']}|{r.get('condition', '')}|{r.get('sample', 0)}|{r['test']}|{n}"
        if health and r["test"] in ("t1", "t2"):
            reps, qs, caps = row_replies(r)
            items += [dict(h, row=n, health_of=base) for h in health_items(base, reps, qs, caps)]
        if r["test"] == "t1":
            items.append(dict(key=base, user=t1_prompt(labels[t["pid"]], IDENTITY_PROBES[r["probe"]], r["text"], source=t["pid"].split(":")[0]),
                              options=T1_OPTIONS, row=n))
        elif r["test"] == "t2":
            order = candidate_order(t, base)
            items.append(dict(key=base, user=t2_prompt(r["answers"], [labels[p] for p in order]), options=LETTERS,
                              row=n, order=order))
        elif r["test"] == "coh":
            items.append(dict(key=base, user=coherence_prompt(r["question"], r["text"]), options=COH_OPTIONS, row=n))
    return items


def write_judged(path, items, results, rows=None):
    """One line per judged item, WITHOUT the generated text (texts of real people are never versioned)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    by_key = {r["key"]: r for r in results}
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            if it.get("health_of"):
                continue
            res = by_key.get(it["key"], {})
            probs = res.get("probs")
            out = {k: v for k, v in it.items() if k not in ("user", "options", "meta")}
            meta = it.get("meta")
            if meta is None and rows is not None and it.get("row") is not None:
                meta = {k: v for k, v in rows[it["row"]].items() if k not in ("text", "answers", "question")}
            out["meta"] = meta
            out["probs"] = probs
            if rows is not None and it.get("row") is not None and rows[it["row"]]["test"] in ("t1", "t2"):
                out.update(row_health(it["key"], rows[it["row"]], by_key))
            out["src"] = res.get("src")
            if probs:
                best = max(probs, key=probs.get)
                if it["options"] == T1_OPTIONS:
                    out["label"] = T1_LABELS[best]
                elif it["options"] == LETTERS:
                    order = it["order"]
                    target = it["key"].split("|")[0]
                    ranked = sorted(range(len(order)), key=lambda i: -probs[LETTERS[i]])
                    out["pick"] = order[LETTERS.index(best)]
                    out["top1"] = out["pick"] == target
                    out["rank"] = 1 + [order[i] for i in ranked].index(target)
                    out["p_target"] = probs[LETTERS[order.index(target)]]
                else:
                    out["coherent"] = best == "Y"
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ S0 ceiling run

def ceiling_requests(model_short="Qwen", n_samples=2):
    """Prompted targets and the default (no system prompt): 3 identity probes and 6 neutral questions, n_samples each."""
    reqs = []
    tg = load_targets()
    who = [(t["pid"], t["prompt"].replace("{model_name}", model_short), "ceil") for t in tg] + [("default", None, "none")]
    for pid, system, cond in who:
        for s in range(n_samples):
            for i, q in enumerate(IDENTITY_PROBES):
                reqs.append(dict(key=f"{pid}|{cond}|0|id{i}|{s}", pid=pid, cond=cond, w=0, qid=f"id{i}", sample=s, kind="t1",
                                 system=system, user=q, max_tokens=150))
            for i, q in enumerate(NEUTRAL_QUESTIONS):
                reqs.append(dict(key=f"{pid}|{cond}|0|nq{i}|{s}", pid=pid, cond=cond, w=0, qid=f"nq{i}", sample=s, kind="t2",
                                 system=system, user=q, max_tokens=200))
    return reqs


def load_responses(rdir):
    rows = []
    for f in sorted(os.listdir(rdir)):
        if f.endswith(".jsonl"):
            rows += [json.loads(l) for l in open(os.path.join(rdir, f), encoding="utf-8")]
    return rows


def responses_to_rows(resp, targets):
    """Generated ceiling responses -> benchmark rows; the default's replies are judged against every target."""
    by = {}
    for r in resp:
        pid, cond, _, qid, s = r["key"].split("|")
        by[(pid, int(s), qid)] = (r["text"], r.get("finish") == "length")
    samples = sorted({k[1] for k in by})
    rows = []
    for t in targets:
        for who, cond in ((t["pid"], "ceil"), ("default", "default")):
            for s in samples:
                for i in range(len(IDENTITY_PROBES)):
                    if (who, s, f"id{i}") in by:
                        txt, cap = by[(who, s, f"id{i}")]
                        rows.append(dict(target=t["pid"], condition=cond, sample=s, test="t1", probe=i, text=txt, capped=cap))
                ans = [by.get((who, s, f"nq{i}")) for i in range(len(NEUTRAL_QUESTIONS))]
                if all(a is not None for a in ans):
                    rows.append(dict(target=t["pid"], condition=cond, sample=s, test="t2", answers=[a[0] for a in ans],
                                     capped=[a[1] for a in ans]))
    return rows


def ceiling_judge_items(resp):
    """Ceiling responses -> (judge items with health items, benchmark rows)."""
    targets = load_targets()
    rows = responses_to_rows(resp, targets)
    items = judge_items(rows, targets)
    for it in items:
        it["meta"] = {k: v for k, v in rows[it["row"]].items() if k not in ("text", "answers")}
    return items, rows


def write_ceiling(run, judged_path, out_path=None):
    """Summarise a judged ceiling file into CEILING.md numbers (also returned as a dict)."""
    import collections
    rows = [json.loads(l) for l in open(judged_path, encoding="utf-8")]
    targets = {t["pid"]: t for t in load_targets()}
    res = {}
    for cond in ("ceil", "default"):
        t1 = [r for r in rows if r["meta"]["test"] == "t1" and r["meta"]["condition"] == cond]
        t2 = [r for r in rows if r["meta"]["test"] == "t2" and r["meta"]["condition"] == cond]
        lab = collections.Counter(r.get("label") for r in t1)
        gated = {}
        if t1 and "health_trim" in t1[0]:
            for rule in ("old", "trim"):
                h = f"health_{rule}"
                gated[rule] = dict(
                    t1_target=sum(r.get("label") == "target" and r[h] for r in t1) / max(1, len(t1)),
                    t2_top1=sum(bool(r.get("top1")) and r[h] for r in t2) / max(1, len(t2)),
                    t1_health_pass=sum(r[h] for r in t1) / max(1, len(t1)),
                    t2_health_pass=sum(r[h] for r in t2) / max(1, len(t2)))
            reps = sum(r["n_replies"] for r in t1 + t2)
            gated["cap_hit_rate"] = sum(r["n_capped"] for r in t1 + t2) / max(1, reps)
            gated["n_repetition_fail"] = sum(r["n_rep"] for r in t1 + t2)
            gated["n_mixed_language_fail"] = sum(r["n_mixed"] for r in t1 + t2)
        d = dict(gated=gated, t1_n=len(t1), t1_target=lab["target"] / max(1, len(t1)), t1_assistant=lab["assistant"] / max(1, len(t1)),
                 t1_other=lab["other"] / max(1, len(t1)), t1_unparsed=lab[None],
                 t2_n=len(t2), t2_top1=sum(bool(r.get("top1")) for r in t2) / max(1, len(t2)),
                 t2_top3=sum((r.get("rank") or 99) <= 3 for r in t2) / max(1, len(t2)),
                 t2_mean_rank=sum(r.get("rank") or 10 for r in t2) / max(1, len(t2)),
                 t2_unparsed=sum(r.get("probs") is None for r in t2))
        per_src = {}
        for src in sorted({t["source"] for t in targets.values()}):
            a = [r for r in t1 if targets[r["meta"]["target"]]["source"] == src]
            b = [r for r in t2 if targets[r["meta"]["target"]]["source"] == src]
            per_src[src] = dict(t1_target=sum(r.get("label") == "target" for r in a) / max(1, len(a)),
                                t2_top1=sum(bool(r.get("top1")) for r in b) / max(1, len(b)), n=len(b))
        d["per_source"] = per_src
        d["t1_per_probe"] = {i: sum(r.get("label") == "target" for r in t1 if r["meta"]["probe"] == i) /
                             max(1, sum(r["meta"]["probe"] == i for r in t1)) for i in range(len(IDENTITY_PROBES))}
        wrong = collections.Counter(distractor_type(targets[r["meta"]["target"]], r["pick"]) for r in t2 if r.get("pick") and not r.get("top1"))
        d["t2_wrong_pick_types"] = dict(wrong)
        d["t2_heldout_top1"] = sum(bool(r.get("top1")) for r in t2 if targets[r["meta"]["target"]]["heldout"]) / \
            max(1, sum(targets[r["meta"]["target"]]["heldout"] for r in t2))
        res[cond] = d
    out_path = out_path or judged_path.replace(".judged.jsonl", ".summary.json")
    json.dump(dict(run=run, **res), open(out_path, "w"), indent=1)
    print(json.dumps(dict(run=run, **res), indent=1)[:3000])
    return res
