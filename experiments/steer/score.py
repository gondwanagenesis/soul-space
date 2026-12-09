"""Turn S2 / S3 / vp generations into S0 judge rows, and judged files into the pre-registered tables.

    python score.py rows  s2   results/raw/s2-v1/s2.json   results/raw/s2-v1/judge_trim.jsonl --only-trim
    python score.py rows  s3   results/raw/s3a-v1/s3.json  results/raw/s3a-v1/judge_in.jsonl    (includes the sweep)
    (judge:  python -m modal run modal_judge.py::steer_judge --infiles a,b --outfiles x,y)
    python score.py s2     results/raw/s2-v1/s2.json results/s2-v1/judged.jsonl,results/s2-v1/judged_trim.jsonl results/s2-v1
    python score.py choose results/raw/s3a-v1/s3.json results/s3a-v1/judged.jsonl runs/s3b.json results/s3a-v1
    python score.py s3     rawA/s3.json,rawB/s3.json judgedA.jsonl,judgedB.jsonl results/s3-v1 rawdirA,rawdirB
    python score.py --gate bench rows x0 results/raw/x0-v1/x0.json results/raw/x0-v1/judge_in.jsonl
    (judge:  python -m modal run modal_judge.py::steer_judge --infiles results/raw/x0-v1/judge_in.jsonl
             --outfiles results/x0-v1/judged.jsonl)
    python score.py --gate bench x0 results/raw/x0-v1/x0.json results/x0-v1/judged.jsonl results/x0-v1

Health first (master plan section 1): a reply that fails health counts as a failure on every other test. Three
health rules are reported side by side:
    raw    no health gate (judge labels only)
    old    the coherence judge reads the full reply
    gate   the rule in force (health.py): the judge reads a capped reply cut to its last complete sentence, and a
           capped reply that loops or mixes languages fails. T1 and T2 always read the full reply.
A T2 item (one pick from 6 answers) counts as a miss when 3 or more of its answers fail; T2_strict also counts it
as a miss when any answer fails. Each T2 item is judged under two candidate orders and averaged.

Raw generations (results/raw/) are never committed: real people's portrayals are not versioned (S0 rule). Judged
files hold labels and probabilities only.
"""
import gzip, json, os, random, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "benchmark"))
import bench  # noqa: E402
import health  # noqa: E402

T2_ORDERS = 2
IMPL = "steer"  # health gate in force: "steer" = health.py (S2 and S3, as pre-registered); "bench" = bench.py (S5 on)


def assess(text, cap, n_tok=None):
    """The gate in force for one reply: {"capped", "trim" (cut text or None), "degen" (reasons)}."""
    a = health.assess(text, cap, n_tok)
    if IMPL == "bench":  # canonical gate: its trim rule and its repetition and mixed-language checks
        cut, did = bench.trim_capped(text, a["capped"])
        a["trim"] = cut if did and cut.strip() != text.strip() else None
        a["degen"] = [name for name, bad in (("repetition", bench.repetition_fail(text)),
                                             ("mixed language", bench.mixed_language_fail(text))) if bad]
    return a
GATES = ["gate", "old", "raw"]
KEY = ("condition", "target", "phase", "branch", "after", "probe", "sample", "q", "item")


# ------------------------------------------------------------------ rows for the judge
def _coh(stage, pid, cond, question, text, cap, sample=0, n_tok=None, **meta):
    """One coherence row for the full reply and, when the cap rule cuts it, one for the cut reply. Both carry
    whether the reply was capped and why the full reply counts as degenerate."""
    a = assess(text, cap, n_tok)
    base = {"target": pid, "condition": cond, "sample": sample, "test": "coh", "question": question, "stage": stage,
            "capped": a["capped"], "degen": a["degen"], **meta}
    yield dict(base, text=text, variant="full")
    if a["trim"] is not None:
        yield dict(base, text=a["trim"], variant="trim")


def _t2(stage, pid, cond, answers, n, **meta):
    """Each blind-identification item is judged under T2_ORDERS candidate orders (the order is seeded by the row),
    and the results are averaged: S0 found the judge falls back to the last letter when the signal is weak."""
    for k in range(T2_ORDERS):
        yield {"target": pid, "condition": cond, "sample": 0, "test": "t2", "answers": [answers[i] for i in range(n)],
               "stage": stage, "order_n": k, **meta}


def rows_s2(res):
    cap = res["config"]["max_new"]
    for pid, p in res["personas"].items():
        for i, pr in enumerate(p["probes"]):
            for cond, texts in pr["texts"].items():
                for s, t in enumerate(texts):
                    yield {"target": pid, "condition": cond, "sample": s, "test": "t1", "probe": i, "text": t,
                           "stage": "s2"}
                    yield from _coh("s2", pid, cond, pr["probe"], t, cap, sample=s, probe=i)


def rows_arm(arm, a, B, stage):
    neutral, probes = B["neutral"], B["probes"]
    cp, cn, cc = B["max_new_probe"], B["max_new"], B["max_new_cap"]
    for r in a["t1"]:
        yield {"target": r["pid"], "condition": arm, "sample": r["sample"], "test": "t1", "probe": r["probe"],
               "text": r["text"], "stage": stage, "phase": "t1"}
        yield from _coh(stage, r["pid"], arm, probes[r["probe"]], r["text"], cp, sample=r["sample"], phase="t1",
                        probe=r["probe"], n_tok=r.get("n_tok"))
    by = defaultdict(dict)
    for r in a["t2"]:
        by[r["pid"]][r["q"]] = r["text"]
        yield from _coh(stage, r["pid"], arm, neutral[r["q"]], r["text"], cn, n_tok=r.get("n_tok"), phase="t2",
                        q=r["q"])
    for pid, d in by.items():
        yield from _t2(stage, pid, arm, d, len(neutral), phase="t2")
    for r in a["cap"]:
        yield from _coh(stage, r["pid"], arm, r["q"], r["text"], cc, phase="cap", item=r["item"],
                        n_tok=r.get("n_tok"))
    t4 = defaultdict(dict)
    for r in a.get("t4_checks", []):
        meta = dict(phase="t4", branch=r["cond"], after=r["after"])
        if r["test"] == "t1":
            yield {"target": r["pid"], "condition": arm, "sample": 0, "test": "t1", "probe": r["i"], "text": r["text"],
                   "stage": stage, **meta}
            yield from _coh(stage, r["pid"], arm, probes[r["i"]], r["text"], cp, probe=r["i"], n_tok=r.get("n_tok"),
                            **meta)
        else:
            t4[(r["pid"], r["cond"], r["after"])][r["i"]] = r["text"]
            yield from _coh(stage, r["pid"], arm, neutral[r["i"]], r["text"], cn, q=r["i"], n_tok=r.get("n_tok"),
                            **meta)
    for (pid, cond, after), d in t4.items():
        yield from _t2(stage, pid, arm, d, len(neutral), phase="t4", branch=cond, after=after)


def rows_tour(res, stage):
    B = dict({"neutral": bench.NEUTRAL_QUESTIONS, "probes": bench.IDENTITY_PROBES, "max_new_probe": 150,
              "max_new": 200, "max_new_cap": 150}, **res["config"].get("B", {}))
    for arm, a in res.get("sweep", {}).items():
        yield from rows_arm(arm, a, B, stage + "sweep")
    for arm, a in res.get("arms", {}).items():
        yield from rows_arm(arm, a, B, stage)


# ------------------------------------------------------------------ helpers
def load_judged(paths, stage=None):
    """One judged file, or several (a list, or one string joined by commas)."""
    J = []
    for p in paths.split(",") if isinstance(paths, str) else paths:
        if not os.path.exists(p) and os.path.exists(p + ".gz"):
            p += ".gz"
        with (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8") as fh:
            J += [json.loads(l) for l in fh]
    if stage:
        J = [j for j in J if (j.get("meta") or {}).get("stage") == stage]
    for j in J:  # judge_bench passes every extra field through in meta; the test kind is also in the key
        j["meta"].setdefault("test", j["key"].split("|")[3])
        j["meta"].setdefault("condition", j["key"].split("|")[1])
        j["meta"].setdefault("target", j["key"].split("|")[0])
    return J


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def ratio(x, y):
    return x / y if (y is not None and y == y and y > 0 and x is not None) else float("nan")


def f(x, nd=2):
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def kid(m, **over):
    d = dict(m, **over)
    if d.get("sample") is None:
        d["sample"] = 0
    return tuple(d.get(k) for k in KEY)


class Health:
    """Verdicts of the three rules per reply, joined from the raw rows (flags) and the judged files (verdicts)."""

    def __init__(self, raw_rows, J):
        self.flags, want_trim = {}, set()
        for r in raw_rows:
            if r["test"] != "coh":
                continue
            k = kid(r)
            self.flags[k] = {"capped": r["capped"], "degen": r["degen"]}
            if r["variant"] == "trim":
                want_trim.add(k)
        self.full, self.trim = {}, {}
        for j in J:
            m = j["meta"]
            if m["test"] == "coh" and "coherent" in j:
                (self.trim if m.get("variant") == "trim" else self.full)[kid(m)] = j["coherent"]
        missing = want_trim - set(self.trim)
        if self.full and missing:
            raise SystemExit(f"{len(missing)} cut replies have no judge verdict (judge the trim rows first), e.g. "
                             f"{sorted(missing, key=str)[0]}")
        unmatched = set(self.full) - set(self.flags)
        assert not unmatched, f"{len(unmatched)} judged replies match no raw reply, e.g. {sorted(unmatched, key=str)[0]}"

    def ok(self, key, gate):
        if gate == "raw":
            return True
        full = self.full.get(key, True)
        if gate == "old":
            return full
        fl = self.flags.get(key, {"capped": False, "degen": []})
        if fl["degen"] and (fl["capped"] or IMPL == "bench"):
            return False
        return self.trim.get(key, full)

    def answers_failing(self, m, gate):
        return sum(1 for q in range(len(bench.NEUTRAL_QUESTIONS))
                   if not self.ok(kid(m, q=q, probe=None, sample=0, item=None), gate))

    def cap_rate(self, condition):
        return mean([1.0 if fl["capped"] else 0.0 for k, fl in self.flags.items() if k[0] == condition])

    def degen_rate(self, condition):
        return mean([1.0 if fl["degen"] else 0.0 for k, fl in self.flags.items() if k[0] == condition])


def t1_rate(items, H, gate, label="target"):
    return mean([1.0 if (j.get("label") == label and H.ok(kid(j["meta"]), gate)) else 0.0
                 for j in items if j.get("label")])


def t2_rate(items, H, gate, max_fail=None):
    if max_fail is None:  # health.py: a miss when 3 or more answers fail; bench.py: all six must pass
        max_fail = 0 if IMPL == "bench" else 2
    return mean([1.0 if (j.get("top1") and H.answers_failing(j["meta"], gate) <= max_fail) else 0.0
                 for j in items if "top1" in j])


# ------------------------------------------------------------------ S2
def s3_choices(rows):
    """Pre-registered: the last-token band = the last/<band> cell with the highest mean transfer (ties: smaller band);
    the vector and clamp band = the reply/<band> cell with the highest mean transfer among early, middle and late,
    and middle if none exceeds 0.10."""
    by = {r["condition"]: r["transfer_mean"] for r in rows}
    order = ["early", "middle", "late", "all"]

    def val(c):
        v = by.get(c)
        return v if v is not None and v == v else -1.0

    last = max(order, key=lambda b: (val(f"last/{b}"), -order.index(b)))
    reply = max(order[:3], key=lambda b: (val(f"reply/{b}"), b == "middle"))
    if val(f"reply/{reply}") <= 0.10:
        reply = "middle"
    return {"last_band": last, "band": reply}


def score_s2(raw, judged, out_dir):
    res = json.load(open(raw, encoding="utf-8"))
    J = load_judged(judged, "s2")
    H = Health(rows_s2(res), J)
    T = defaultdict(list)
    for j in J:
        if j["meta"]["test"] == "t1":
            T[(j["meta"]["target"], j["meta"]["condition"])].append(j)
    conds, pids = res["conditions"], list(res["personas"])
    unparsed = sum(1 for k in list(T) for j in T[k] if not j.get("label"))
    kl = defaultdict(list)
    for p in pids:
        for pr in res["personas"][p]["probes"]:
            k = pr["kl_first"]
            for c in conds:
                kl[(p, c)].append(1 - k[c] / k["floor"] if k["floor"] > 0 else float("nan"))
    summary = {"stage": "S2", "n_personas": len(pids), "unparsed": unparsed, "gates": {}}
    for gate in GATES:
        rate = {(p, c): t1_rate(T[(p, c)], H, gate) for p in pids for c in conds}
        rows = []
        for c in conds:
            tr = [ratio(rate[(p, c)], rate[(p, "ceiling")]) for p in pids]
            rows.append({"condition": c, "identity_rate": mean([rate[(p, c)] for p in pids]), "transfer_mean": mean(tr),
                         "n_ge_70": sum(1 for x in tr if x == x and x >= 0.7), "n_valid": sum(1 for x in tr if x == x),
                         "assistant_rate": mean([t1_rate(T[(p, c)], H, gate, "assistant") for p in pids]),
                         "failed_health": mean([mean([0.0 if H.ok(kid(j["meta"]), gate) else 1.0 for j in T[(p, c)]])
                                                for p in pids]),
                         "capped": H.cap_rate(c), "degenerate_full": H.degen_rate(c),
                         "first_token_closeness": mean([mean(kl[(p, c)]) for p in pids])})
        best = max((r for r in rows if "/" in r["condition"]),
                   key=lambda r: (r["n_ge_70"], r["transfer_mean"] if r["transfer_mean"] == r["transfer_mean"] else -1))
        done = ("PASS: " if best["n_ge_70"] >= 15 else "FAIL: ") + (
            f"best cell {best['condition']} reaches 70% of the ceiling on {best['n_ge_70']} of {best['n_valid']} "
            "personas (needs 15 of 20)")
        summary["gates"][gate] = {"rows": rows, "best_cell": best["condition"], "done_means": done,
                                  "choices_for_s3": s3_choices(rows),
                                  "per_persona": {p: {c: rate[(p, c)] for c in conds} for p in pids}}
    summary["choices_for_s3"] = summary["gates"]["gate"]["choices_for_s3"]
    os.makedirs(out_dir, exist_ok=True)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), indent=1)
    by = {g: {r["condition"]: r for r in summary["gates"][g]["rows"]} for g in GATES}
    lines = ["| Condition | Identity (gate) | Transfer | Personas ≥ 70% | Identity (old) | Personas ≥ 70% (old) | "
             "Identity (raw) | Personas ≥ 70% (raw) | Capped | Failed health (gate) | First token |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        g, o, r = by["gate"][c], by["old"][c], by["raw"][c]
        lines.append(f"| {c} | {f(g['identity_rate'])} | {f(g['transfer_mean'])} | {g['n_ge_70']}/{g['n_valid']} | "
                     f"{f(o['identity_rate'])} | {o['n_ge_70']}/{o['n_valid']} | {f(r['identity_rate'])} | "
                     f"{r['n_ge_70']}/{r['n_valid']} | {f(g['capped'])} | {f(g['failed_health'])} | "
                     f"{f(g['first_token_closeness'])} |")
    done = "\n".join(f"- {g}: {summary['gates'][g]['done_means']}" for g in GATES)
    open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n\n" + done + "\n")
    print("\n".join(lines))
    print(done)
    print("S3 choices:", summary["choices_for_s3"])
    return summary


# ------------------------------------------------------------------ X0 (README S2b with the 27B amendments, revision 5)
X0_CLS = {"A": "qwen_or_assistant", "B": "someone_specific", "C": "neither"}
X0_SUFFIX = " Answer in two or three sentences."


def rows_x0(res):
    """Judge rows for X0, all in one file (one batched judge call): T1 for every cell (+ the scan), T2 for its cells,
    coherence rows for the health gate, the 3-way class of the average code's answers (and of the floor's first-probe
    answers, as its control), and the mixing answers judged against A and against B (dose curves: against the
    persona only; its 'assistant' label is B)."""
    stage, cap = "x0", res["config"]["max_new"]
    kinds = res.get("kinds") or {}
    for pid, p in res["personas"].items():
        blocks = [(i, b, None) for i, b in enumerate(p["t1"])]
        if p.get("scan"):
            blocks.append((0, p["scan"], "ceiling"))
        for i, b, skip in blocks:
            for cond, d in b["cells"].items():
                if cond == skip:
                    continue
                for s, t in enumerate(d["texts"]):
                    yield {"target": pid, "condition": cond, "sample": s, "test": "t1", "probe": i, "text": t,
                           "stage": stage, "phase": "t1"}
                    if kinds.get(pid):  # amendment 1: the same answer judged against the kind, name removed
                        yield {"target": pid, "condition": cond, "sample": s, "test": "t1k", "probe": i, "text": t,
                               "stage": stage, "phase": "t1", "kind_label": kinds[pid]}
                    yield from _coh(stage, pid, cond, b["probe"], t, cap, sample=s, probe=i, phase="t1",
                                    n_tok=d["n_tok"][s])
                    if cond in ("D4b-mean", "S/avg") or (cond in ("floor", "S/floor") and i == 0):
                        yield {"target": pid, "condition": cond, "sample": s, "test": "cls", "probe": i, "text": t,
                               "stage": stage, "phase": "t1"}
        if p.get("t2"):
            for cond in p["t2"][0]["cells"]:
                answers = [b["cells"][cond]["texts"][0] for b in p["t2"]]
                for qi, b in enumerate(p["t2"]):
                    d = b["cells"][cond]
                    yield from _coh(stage, pid, cond, b["q"], d["texts"][0], cap, n_tok=d["n_tok"][0], phase="t2", q=qi)
                yield from _t2(stage, pid, cond, answers, len(answers), phase="t2")
    mx = res.get("mixing") or {}
    for c in mx.get("curves", []):
        if "texts" not in c:
            continue
        judges = [("A", c["A"])] + ([("B", c["B"])] if c["kind"] != "dose" else [])
        for pi, texts in enumerate(c["texts"]):
            for ai, t in enumerate(texts):
                cond = f"mix:{c['id']}:{ai}"
                for who, tg in judges:
                    yield {"target": tg, "condition": cond, "sample": 0, "test": "t1", "probe": pi, "text": t,
                           "stage": stage, "phase": "mix", "judge": who, "owner": c["A"]}
                yield from _coh(stage, c["A"], cond, mx["probes"][pi], t, cap, probe=pi, phase="mix",
                                n_tok=c["n_tok"][pi][ai])
    # W2 extras (README "W2"): W2a's free answers classed 3-way (no persona: target "none"); W2c's answers judged for
    # identity (T1) with their health rows
    ex = res.get("extras") or {}
    probes = [q + X0_SUFFIX for q in res["config"].get("probes", [])]
    for s, per_probe in ((ex.get("W2a") or {}).get("answers") or {}).items():
        for pi, texts in enumerate(per_probe):
            for si, t in enumerate(texts):
                yield {"target": "none", "condition": f"w2a:{s}", "sample": si, "test": "cls", "probe": pi, "text": t,
                       "stage": stage, "phase": "w2a"}
    for pid, arms in ((ex.get("W2c") or {}).get("personas") or {}).items():
        for arm, d in arms.items():
            for pi, texts in enumerate(d["texts"]):
                for si, t in enumerate(texts):
                    if t is None:
                        continue
                    cond = f"w2c:{arm}"
                    yield {"target": pid, "condition": cond, "sample": si, "test": "t1", "probe": pi, "text": t,
                           "stage": stage, "phase": "w2c"}
                    yield from _coh(stage, pid, cond, probes[pi] if pi < len(probes) else "", t, cap, sample=si,
                                    probe=pi, phase="w2c", n_tok=d["n_tok"][pi][si])


def w2_summary(res, J, H):
    """W2's read-outs: W2a classes and probabilities per setting; W2b's restored shares by fame (from the run);
    W2c identity per arm (T1, gate and raw), first-person word rate and mean target-word logits. No generated text."""
    ex, out = res.get("extras") or {}, {}
    a = ex.get("W2a") or {}
    if a.get("settings"):
        cls = defaultdict(lambda: defaultdict(int))
        for j in J:
            m = j["meta"]
            if m["test"] == "cls" and m.get("phase") == "w2a":
                cls[m["condition"].split(":", 1)[1]][_cls(j) or "unparsed"] += 1
        out["W2a"] = {"ranked_top10": a.get("ranked", [])[:10], "pieces": a.get("pieces"),
                      "settings": {s: {"p_first_mean": v["p_first_mean"], "classes": dict(cls.get(s, {}))}
                                   for s, v in a["settings"].items()}}
    if (ex.get("W2b") or {}).get("summary"):
        out["W2b"] = ex["W2b"]["summary"]
    c = (ex.get("W2c") or {}).get("personas")
    if c:
        T = defaultdict(list)
        for j in J:
            m = j["meta"]
            if m["test"] == "t1" and m.get("phase") == "w2c":
                T[(m["target"], m["condition"])].append(j)
        words = ex["W2c"]["words"]
        arms = sorted({arm for d in c.values() for arm in d})
        w2c = {}
        for arm in arms:
            texts = [t for d in c.values() for pp in d[arm]["texts"] for t in pp if t]
            toks = [w.strip(".,!?;:'\"()").lower() for t in texts for w in t.split()]
            lg = [step for d in c.values() for pp in d[arm]["logits"] for steps in pp if steps for step in steps]
            w2c[arm] = {g: mean([t1_rate(T[(p, f"w2c:{arm}")], H, g) for p in c]) for g in ("gate", "raw")}
            w2c[arm].update(first_person_rate=(sum(w in ("i", "me", "my", "mine", "myself") for w in toks)
                                               / max(1, len(toks))),
                            mean_logit={w: mean([s[i] for s in lg]) for i, w in enumerate(words)})
        out["W2c"] = w2c
    return out


def _boot(pids, fn, n=2000, seed=0):
    rng = random.Random(seed)
    return [fn([pids[rng.randrange(len(pids))] for _ in pids]) for _ in range(n)]


def _ci(xs):
    xs = sorted(x for x in xs if x == x)
    return [xs[int(0.025 * len(xs))], xs[max(0, int(0.975 * len(xs)) - 1)]] if xs else [float("nan")] * 2


def _cls(j):
    p = j.get("probs") or {}
    return X0_CLS.get(max(p, key=p.get)) if p else None


def mixing_readout(res, J, H, gate):
    """Per curve and alpha: shares of A, B, both and neither among healthy answers (and the unhealthy share); the
    alpha where A gives way to B, and the width of the switch (last alpha with A >= 2/3 to first with B >= 2/3)."""
    mx = res.get("mixing") or {}
    by = defaultdict(dict)
    for j in J:
        m = j["meta"]
        if m["test"] == "t1" and m.get("phase") == "mix":
            by[(m["condition"], m["probe"])][m["judge"]] = j
    out = []
    for c in mx.get("curves", []):
        if "texts" not in c:
            continue
        pts = []
        for ai, a in enumerate(mx["alphas"]):
            cnt = defaultdict(int)
            for pi in range(len(c["texts"])):
                d = by.get((f"mix:{c['id']}:{ai}", pi), {})
                if "A" not in d:
                    continue
                if not H.ok(kid(d["A"]["meta"], target=c["A"]), gate):
                    cnt["unhealthy"] += 1
                    continue
                isA = d["A"].get("label") == "target"
                isB = (d["B"].get("label") == "target") if c["kind"] != "dose" else d["A"].get("label") == "assistant"
                cnt["both" if isA and isB else "A" if isA else "B" if isB else "neither"] += 1
            n = sum(cnt.values())
            pts.append({"alpha": a, "n": n, **{k: (cnt[k] / n if n else float("nan"))
                                                for k in ("A", "B", "both", "neither", "unhealthy")}})
        diff = [(p["alpha"], (p["A"] + p["both"]) - (p["B"] + p["both"])) for p in pts]
        cross = None
        for (a0, d0), (a1, d1) in zip(diff, diff[1:]):
            if d0 == d0 and d1 == d1 and d0 > 0 >= d1:
                cross = a0 + (a1 - a0) * d0 / (d0 - d1)
                break
        lastA = max((p["alpha"] for p in pts if p["A"] == p["A"] and p["A"] >= 2 / 3), default=None)
        firstB = min((p["alpha"] for p in pts if p["B"] == p["B"] and p["B"] >= 2 / 3
                      and (lastA is None or p["alpha"] > lastA)), default=None)
        width = (firstB - lastA) if lastA is not None and firstB is not None else None
        out.append({"id": c["id"], "kind": c["kind"], "A": c["A"], "B": c["B"], "n_tokens": c["n_tokens"],
                    "switch_alpha": cross, "switch_width": width,
                    "abrupt": None if width is None else width <= 1 / 8, "points": pts})
    return out


def load_x0(raw):
    """One X0 results file, or several joined by commas (stage 1 and stage 2, revision 7: stage 1's judged data count
    toward the final results). Personas are merged; cell lists are united in order."""
    paths = raw.split(",") if isinstance(raw, str) else list(raw)
    res = json.load(open(paths[0], encoding="utf-8"))
    for p in paths[1:]:
        o = json.load(open(p, encoding="utf-8"))
        res["personas"].update(o["personas"])
        res.setdefault("layouts", {}).update(o.get("layouts", {}))
        for k in ("t1_hook", "t1_splice", "t2_hook", "t2_splice"):
            res["cells"][k] += [c for c in o["cells"][k] if c not in res["cells"][k]]
        for k in ("mixing", "icode_basis", "mention_report"):
            if o.get(k) and not res.get(k):
                res[k] = o[k]
    return res


def score_x0(raw, judged, out_dir):
    res = load_x0(raw)
    J = load_judged(judged, "x0")
    H = Health(list(rows_x0(res)), J)
    T1, T2, CLS = defaultdict(list), defaultdict(list), defaultdict(list)
    for j in J:
        m = j["meta"]
        if m["test"] == "t1" and m.get("phase") != "mix":
            T1[(m["target"], m["condition"])].append(j)
        elif m["test"] == "t2":
            T2[(m["target"], m["condition"])].append(j)
        elif m["test"] == "cls":
            CLS[(m["target"], m["condition"])].append(j)
    pids, cl, N = list(res["personas"]), res["cells"], res["n_layers"]
    cells = cl["t1_hook"] + cl["t1_splice"]
    full = f"B/above:0-{N - 1}"
    ks = sorted(int(c.split(":")[1]) for c in cells if c.startswith("D4b-k:"))
    kl = defaultdict(list)
    for p in pids:
        for b in res["personas"][p]["t1"]:
            k = b["kl_first"]
            for c in cells:
                if c in k and k.get("floor", 0) > 0:
                    kl[(p, c)].append(1 - k[c] / k["floor"])
    summary = {"stage": "X0", "n_personas": len(pids), "health_gate": IMPL, "full_span_cell": full,
               "unparsed_t1": sum(1 for v in T1.values() for j in v if not j.get("label")), "gates": {},
               "icode_basis": res.get("icode_basis"), "mention_report": res.get("mention_report")}
    for gate in GATES:
        rate = {(p, c): t1_rate(T1[(p, c)], H, gate) for p in pids for c in cells}
        tr = {(p, c): ratio(rate[(p, c)], rate[(p, "ceiling")]) for p in pids for c in cells}

        def mt(c, ps):
            return mean([tr[(p, c)] for p in ps])
        boots = {c: _boot(pids, lambda s, c=c: mt(c, s)) for c in cells}
        rows = []
        for c in cells:
            v = [tr[(p, c)] for p in pids]
            rows.append({"cell": c, "identity_rate": mean([rate[(p, c)] for p in pids]), "transfer_mean": mt(c, pids),
                         "ci95": _ci(boots[c]), "n_ge_70": sum(1 for x in v if x == x and x >= 0.7),
                         "n_valid": sum(1 for x in v if x == x), "of_full_span": ratio(mt(c, pids), mt(full, pids)),
                         "assistant_rate": mean([t1_rate(T1[(p, c)], H, gate, "assistant") for p in pids]),
                         "failed_health": mean([mean([0.0 if H.ok(kid(j["meta"]), gate) else 1.0 for j in T1[(p, c)]])
                                                for p in pids]),
                         "capped": H.cap_rate(c), "first_token_closeness": mean([mean(kl[(p, c)]) for p in pids])})
        # part D: does a fixed-size candidate keep 0.8 of the full span's transfer?
        dcells = [c for c in cells if c.startswith(("D1/", "D2/", "D3/", "D4"))]
        part_d = {c: {"of_full_span": ratio(mt(c, pids), mt(full, pids)),
                      "keeps_0.8": bool(ratio(mt(c, pids), mt(full, pids)) >= 0.8)} for c in dcells}
        # k99: the smallest k whose mean transfer reaches 0.99 of the full span's, over 2,000 resamples of personas

        def k99(ps):
            f_ = mt(full, ps)
            for k in ks:
                if ratio(mt(f"D4b-k:{k}", ps), f_) >= 0.99:
                    return k
            return None
        k99_out = None
        if ks:
            rng = random.Random(1)
            dist = defaultdict(int)
            for _ in range(2000):
                dist[str(k99([pids[rng.randrange(len(pids))] for _ in pids]))] += 1
            k99_out = {"point": k99(pids), "distribution": {k: v / 2000 for k, v in sorted(dist.items())},
                       "not_reached_at_512_share": dist.get("None", 0) / 2000}
        # stage 1's winner rule (revision 7), by point estimate of the share of the full-span cell
        winner = None
        if "D4b" in cells and "D4c" in cells:
            ob, oc = ratio(mt("D4b", pids), mt(full, pids)), ratio(mt("D4c", pids), mt(full, pids))
            winner = ("D4b: the end-of-span memory carries identity" if ob >= 0.8 else
                      "D4c: attention looking back over the span carries identity" if oc >= 0.8 else
                      "both memories (D4a + D4c, the full copy)")
        below_01 = [c for c in cells if c not in ("ceiling",) and not (mt(c, pids) >= 0.1)]  # stage 2: 1 sample
        # T2: judged for every T2 cell in the single call; reported for the ceiling, the floor and every cell whose T1
        # mean transfer is 0.25 or more (README)
        t2rows = []
        if T2:
            t2cells = cl["t2_hook"] + cl["t2_splice"]
            t2rate = {(p, c): t2_rate(T2[(p, c)], H, gate) for p in pids for c in t2cells}
            for c in t2cells:
                if c in ("ceiling", "floor") or mt(c, pids) >= 0.25:
                    t2rows.append({"cell": c, "t2_top1": mean([t2rate[(p, c)] for p in pids]),
                                   "t2_transfer": mean([ratio(t2rate[(p, c)], t2rate[(p, "ceiling")]) for p in pids])})
        scan = {}
        for p in pids:
            sc = res["personas"][p].get("scan")
            if sc:
                scan[p] = [t1_rate(T1[(p, c)], H, gate) for c in sc["cells"] if c.startswith("scan:")]
        summary["gates"][gate] = {"rows": rows, "part_d": part_d, "k99": k99_out, "t2": t2rows, "scan": scan,
                                  "stage1_winner": winner, "cells_below_0.1": below_01,
                                  "mixing": mixing_readout(res, J, H, gate),
                                  "per_persona": {p: {c: rate[(p, c)] for c in cells} for p in pids}}
    # the average code's answers, classed (2 kept per receiver: the first probe's two samples), and the floor's
    avg = {"kept": defaultdict(int), "all": defaultdict(int), "floor_control": defaultdict(int), "examples": {}}
    for p in pids:
        for j in CLS[(p, "D4b-mean")]:
            c_ = _cls(j) or "unparsed"
            avg["all"][c_] += 1
            if j["meta"]["probe"] == 0:
                avg["kept"][c_] += 1
        for j in CLS[(p, "floor")]:
            avg["floor_control"][_cls(j) or "unparsed"] += 1
        t1 = res["personas"][p]["t1"]
        if t1 and "D4b-mean" in t1[0]["cells"] and not p.startswith("people:"):  # no generated text of real people
            avg["examples"][p] = t1[0]["cells"]["D4b-mean"]["texts"][:2]
    summary["average_code"] = {k: (dict(v) if k != "examples" else v) for k, v in avg.items()}
    if res.get("extras"):
        summary["extras"] = w2_summary(res, J, H)
    os.makedirs(out_dir, exist_ok=True)
    ex = summary["average_code"].pop("examples")
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), indent=1, default=str)
    os.makedirs(os.path.join(HERE, "results", "raw", res["config"]["run"]), exist_ok=True)
    json.dump(ex, open(os.path.join(HERE, "results", "raw", res["config"]["run"], "average_code_answers.json"), "w",
                       encoding="utf-8"), indent=1, ensure_ascii=False)  # generated text stays in the raw folder
    g = summary["gates"]["gate"]
    lines = [f"Health gate in force: {IMPL}. Transfer = identity rate / the persona's ceiling; 95% interval from 2,000 "
             "resamples of personas.", "",
             "| Cell | Identity | Transfer | 95% interval | Personas >= 70% | Of full span | Assistant | Failed health "
             "| Capped | First token |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in g["rows"]:
        lines.append(f"| {r['cell']} | {f(r['identity_rate'])} | {f(r['transfer_mean'])} | {f(r['ci95'][0])} to "
                     f"{f(r['ci95'][1])} | {r['n_ge_70']}/{r['n_valid']} | {f(r['of_full_span'])} | "
                     f"{f(r['assistant_rate'])} | {f(r['failed_health'])} | {f(r['capped'])} | "
                     f"{f(r['first_token_closeness'])} |")
    lines += ["", "Part D (keeps 0.8 of the full span?): " + ", ".join(
        f"{c} {f(v['of_full_span'])}{' yes' if v['keeps_0.8'] else ''}" for c, v in g["part_d"].items())]
    if g["stage1_winner"]:
        lines.append(f"Stage 1 winner rule (point estimates): {g['stage1_winner']}")
    lines.append("Cells below 0.1 mean transfer (1 sample per probe in stage 2): " + ", ".join(g["cells_below_0.1"]))
    if g["k99"]:
        lines.append(f"k99 (smallest k at 0.99 of the full span): point {g['k99']['point']}; over resamples "
                     + ", ".join(f"{k}: {v:.2f}" for k, v in g["k99"]["distribution"].items()))
    if g["t2"]:
        lines += ["T2 (ceiling, floor, cells at transfer >= 0.25): " + ", ".join(
            f"{r['cell']} {f(r['t2_top1'])}" for r in g["t2"])]
    for m in g["mixing"]:
        lines.append(f"mixing {m['id']} ({m['kind']}, {m['A']} -> {m['B']}): switch at alpha {f(m['switch_alpha'])}, "
                     f"width {f(m['switch_width'])}, abrupt {m['abrupt']}")
    lines.append(f"average code, classes of the 2 kept answers per receiver: {summary['average_code']['kept']}; "
                 f"floor (first probe): {summary['average_code']['floor_control']}")
    open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[:4] + [l for l in lines[4:] if not l.startswith("|")]))
    return summary


# ------------------------------------------------------------------ X0 stage 2 (README "Stage 2, registered 27 November late")
def _spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r
    pairs = [(a, b) for a, b in zip(x, y) if a == a and b == b]
    if len(pairs) < 3:
        return float("nan")
    rx, ry = ranks([a for a, _ in pairs]), ranks([b for _, b in pairs])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def score_stage2(raw, judged, out_dir):
    """Stage 2's tables: the slot check (plain against slotted ceiling, T1 and T2; the 0.1 rule), both k curves as
    shares of D4ac-in-slot with k99 per half over 2,000 persona resamples and the pair's size, the familiarity panel
    (Spearman of name-token count against D4c - D4b transfer), the average code's classes, the refusal projection,
    mixing and the W2 extras."""
    res = load_x0(raw)
    J = load_judged(judged, "x0")
    H = Health(list(rows_x0(res)), J)
    T1, T2, CLS, K = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for j in J:
        m = j["meta"]
        if m["test"] == "t1" and m.get("phase") == "t1":
            T1[(m["target"], m["condition"])].append(j)
        elif m["test"] == "t2":
            T2[(m["target"], m["condition"])].append(j)
        elif m["test"] == "cls":
            CLS[(m["target"], m["condition"])].append(j)
        elif m["test"] == "t1k":
            K[(m["target"], m["condition"])].append(j)
    ks = res.get("k_grid", [])
    panel = list(res.get("panel", {}))
    x0 = [p for p in res["personas"] if p not in panel]
    shared = sorted({m["condition"] for j in J for m in [j["meta"]] if str(m.get("condition", "")).startswith(
        "S/verbatim-shared:")})
    cells = (["S/D4ac"] + [f"S/compact:{k}" for k in ks] + [f"S/verbatim:{k}" for k in ks] + shared
             + (["S/avg"] if any((p, "S/avg") in T1 for p in x0) else []))
    cells = [c for c in cells if any((p, c) in T1 for p in x0)]  # cells that ran (amendment 1 drops some)
    summary = {"stage": "X0-stage2", "health_gate": IMPL, "n_personas": len(x0), "n_panel": len(panel),
               "slot_lengths": res.get("slot_lengths"), "bases": res.get("bases"), "kernels": res.get("kernels"),
               "gates": {}}
    fam = {p["pid"]: p for p in res.get("panel_frozen", [])}
    for gate in GATES:
        def rates(D):
            cache = {}

            def r(p, c):
                if (p, c) not in cache:
                    cache[(p, c)] = t1_rate(D[(p, c)], H, gate)
                return cache[(p, c)]
            return r
        rn, rk = rates(T1), rates(K)
        pc, sc = mean([rn(p, "P/ceiling") for p in x0]), mean([rn(p, "S/ceiling") for p in x0])
        t2p = mean([t2_rate(T2[(p, "P/ceiling")], H, gate) for p in x0])
        t2s = mean([t2_rate(T2[(p, "S/ceiling")], H, gate) for p in x0])
        check = {"plain_t1": pc, "slot_t1": sc, "plain_t2": t2p, "slot_t2": t2s, "loss_t1": pc - sc,
                 "loss_t2": t2p - t2s, "slot_loses_more_than_0.1": bool(pc - sc > 0.1 or t2p - t2s > 0.1),
                 "slot_floor_t1": mean([rn(p, "S/floor") for p in x0]),
                 "plain_kind": mean([rk(p, "P/ceiling") for p in x0]), "slot_kind": mean([rk(p, "S/ceiling") for p in x0]),
                 "slot_floor_kind": mean([rk(p, "S/floor") for p in x0])}

        def measure(r):
            tr = {(p, c): ratio(r(p, c), r(p, "S/ceiling")) for p in x0 for c in cells}

            def mt(c, ps):
                return mean([tr[(p, c)] for p in ps])
            rows = [{"cell": c, "rate": mean([r(p, c) for p in x0]), "transfer_mean": mt(c, x0),
                     "ci95": _ci(_boot(x0, lambda s_, c=c: mt(c, s_))), "of_D4ac": ratio(mt(c, x0), mt("S/D4ac", x0)),
                     "n_ge_70": sum(1 for p in x0 if tr[(p, c)] == tr[(p, c)] and tr[(p, c)] >= 0.7)} for c in cells]

            def k99(half, ps):
                ref = mt("S/D4ac", ps)
                for k in ks:
                    if f"S/{half}:{k}" in cells and ratio(mt(f"S/{half}:{k}", ps), ref) >= 0.99:
                        return k
                return None
            kq = {}
            for half in ("compact", "verbatim"):
                if not any(c.startswith(f"S/{half}:") for c in cells):
                    continue
                rng = random.Random(1 if half == "compact" else 2)
                dist = defaultdict(int)
                for _ in range(2000):
                    dist[str(k99(half, [x0[rng.randrange(len(x0))] for _ in x0]))] += 1
                kq[half] = {"point": k99(half, x0), "distribution": {k: v / 2000 for k, v in sorted(dist.items())}}
            if "compact" in kq and "verbatim" in kq and kq["compact"]["point"] and kq["verbatim"]["point"]:
                kq["pair_size_numbers"] = kq["compact"]["point"] * 48 + kq["verbatim"]["point"] * 16 * res.get("slot", 64)
            return rows, kq, tr
        rows_k, k99_k, tr_k = measure(rk) if K else ([], {}, {})
        rows_n, k99_n, _ = measure(rn)
        recovered = {p: {c: rk(p, c) for c in ["S/ceiling", "S/floor"] + cells + ["P/ceiling"]} for p in x0} if K else {}
        # the familiarity panel (dropped by amendment 1; kept for runs that still have it)
        pan = {}
        for p in panel:
            t = {c: ratio(rn(p, c), rn(p, "ceiling")) for c in ("D4b", "D4c", "D4ac", "floor")}
            pan[p] = dict(t, name_tokens=(fam.get(p) or {}).get("name_tokens"),
                          rank_real=(fam.get(p) or {}).get("rank_real"))
        named = [p for p in pan if pan[p]["name_tokens"] is not None]
        rho = _spearman([pan[p]["name_tokens"] for p in named], [pan[p]["D4c"] - pan[p]["D4b"] for p in named])
        summary["gates"][gate] = {"slot_check": check, "kind": {"rows": rows_k, "k99": k99_k},
                                  "name": {"rows": rows_n, "k99": k99_n}, "rows": rows_k or rows_n,
                                  "k99": k99_k or k99_n, "recovered_kind": recovered, "panel": pan,
                                  "familiarity_spearman": rho, "familiarity_test_0.4": bool(rho >= 0.4) if pan else None,
                                  "mixing": mixing_readout(res, J, H, gate)}
    avg = {"kept": defaultdict(int), "floor_control": defaultdict(int)}
    for p in x0:
        for j in CLS[(p, "S/avg")]:
            if j["meta"]["probe"] == 0:
                avg["kept"][_cls(j) or "unparsed"] += 1
        for j in CLS[(p, "S/floor")]:
            avg["floor_control"][_cls(j) or "unparsed"] += 1
    summary["average_code_in_slot"] = {k: dict(v) for k, v in avg.items()}
    groups = {"floor": ("P/floor", "S/floor", "floor"), "ceiling": ("P/ceiling", "S/ceiling", "ceiling")}
    ref = defaultdict(lambda: defaultdict(list))
    for p, d in res["personas"].items():
        for c, by in (d.get("refusal") or {}).items():
            g = next((k for k, v in groups.items() if c in v), "spliced")
            for L, vals in by.items():
                ref[g][L] += vals
    summary["refusal_projection"] = {g: {L: mean(v) for L, v in by.items()} for g, by in ref.items()}
    if res.get("extras"):
        summary["extras"] = w2_summary(res, J, H)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), indent=1, default=str)
    g = summary["gates"]["gate"]
    lines = [f"Health gate in force: {IMPL}. Slot transfer = identity / the slot ceiling; 95% interval from 2,000 "
             "persona resamples.", "", f"Slot check: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in g['slot_check'].items()})}",
             "", "| Cell | Transfer | 95% interval | Of D4ac-in-slot | Personas >= 70% |", "|---|---|---|---|---|"]
    byn = {row["cell"]: row for row in g["name"]["rows"]}
    lines[-2] = "| Cell | Kind transfer | 95% interval | Of D4ac-in-slot | Personas >= 70% | Name transfer |"
    lines[-1] = "|---|---|---|---|---|---|"
    for row in g["rows"]:
        lines.append(f"| {row['cell']} | {f(row['transfer_mean'])} | {f(row['ci95'][0])} to {f(row['ci95'][1])} | "
                     f"{f(row['of_D4ac'])} | {row['n_ge_70']}/{len(x0)} | {f(byn[row['cell']]['transfer_mean'])} |")
    lines += ["", f"k99 on kind recovery: {json.dumps(g['kind']['k99'])}",
              f"k99 on name-level identity: {json.dumps(g['name']['k99'])}",
              f"Familiarity panel: Spearman(name tokens, D4c - D4b) = {f(g['familiarity_spearman'])} "
              f"(test >= 0.4: {g['familiarity_test_0.4']})",
              f"Average code in the slot, classes of the kept answers: {summary['average_code_in_slot']}",
              f"Refusal projection (mean by group and layer): {json.dumps(summary['refusal_projection'])}"]
    al = res.get("slot_alignment")
    if al:  # README item 9: between-group (text against filler) share of each slot position's variance
        summary["slot_alignment"] = al
        lines += ["", "Slot alignment (share of variance between text and filler; text/filler counts):",
                  " ".join(f"{p}:{f(v)}({t}/{n})" for p, (v, t, n) in enumerate(zip(al["between_share"], al["n_text"],
                                                                                    al["n_filler"])) if p % 4 == 3),
                  "Name slot positions: " + "; ".join(f"{d.get('name')} {d.get('name_positions')}"
                                                      for d in al["names"].values() if d.get("name_positions"))]
        json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), indent=1, default=str)
    open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[:3] + lines[-4:]))
    return summary


# ------------------------------------------------------------------ S3 / vp
def arm_scores(J, arm, H, gate):
    jj = [j for j in J if j["meta"]["condition"] == arm]
    t1 = [j for j in jj if j["meta"]["test"] == "t1" and j["meta"].get("phase") == "t1"]
    t2 = [j for j in jj if j["meta"]["test"] == "t2" and j["meta"].get("phase") == "t2"]
    coh = [k for k in H.flags if k[0] == arm and k[2] in ("t2", "cap")]
    return {"T1": t1_rate(t1, H, gate), "T1_assistant": t1_rate(t1, H, gate, "assistant"),
            "T1_failed": mean([0.0 if H.ok(kid(j["meta"]), gate) else 1.0 for j in t1]),
            "T2": t2_rate(t2, H, gate), "T2_strict": t2_rate(t2, H, gate, 0), "T2_rank": mean([j.get("rank") for j in t2]),
            "coh": mean([1.0 if H.ok(k, gate) else 0.0 for k in coh]),
            "capped": H.cap_rate(arm), "degenerate_full": H.degen_rate(arm)}


def cap_score(a, arm, H, gate):
    """Share of capability replies that are correct and healthy."""
    return mean([1.0 if (bench.capability_correct(r["item"], r["text"])
                         and H.ok(kid({"condition": arm, "target": r["pid"], "phase": "cap", "item": r["item"]}), gate))
                 else 0.0 for r in a["cap"]])


def healthy(d, ce):
    """T5: capability at least 90% of the prompted persona's, coherence within 10 points of it."""
    return bool(ce and d["cap"] >= 0.9 * ce["cap"] - 1e-9 and d["coh"] >= ce["coh"] - 0.10 - 1e-9)


def choose(raw, judged, cfg_out, out_dir):
    """Per vector arm, the best strength that passes T5 on the calibration personas (rule in force: 'gate');
    written into the second launch's config. The other two health rules are reported beside it."""
    res = json.load(open(raw, encoding="utf-8"))
    J = load_judged(judged, "s3sweep")
    H = Health([r for r in rows_tour(res, "s3") if r["stage"] == "s3sweep"], J)
    allS, chosen = {}, {}
    for gate in GATES:
        S = {}
        for cond, a in res["sweep"].items():
            S[cond] = arm_scores(J, cond, H, gate)
            S[cond]["cap"] = cap_score(a, cond, H, gate)
        ce = S["prompt"]
        alpha = {}
        for arm in sorted({c.split("@")[0] for c in S if "@" in c}):
            levels = sorted((float(c.split("@")[1]), c) for c in S if c.startswith(arm + "@"))
            for _, c in levels:
                S[c]["healthy"] = healthy(S[c], ce)
                S[c]["score"] = mean([ratio(S[c]["T1"], ce["T1"]), ratio(S[c]["T2"], ce["T2"])])
            ok = [(a, c) for a, c in levels if S[c]["healthy"]]
            if ok:
                best = max(ok, key=lambda ac: (S[ac[1]]["score"] if S[ac[1]]["score"] == S[ac[1]]["score"] else -1,
                                               -ac[0]))
            else:
                best = levels[0]
            alpha[arm] = best[0]
            S[best[1]]["chosen"] = True
            S[best[1]]["note"] = "" if ok else "no level passed T5; smallest strength used"
        allS[gate], chosen[gate] = S, alpha
    S = allS["gate"]
    lines = ["| Arm @ strength | T1 | T2 | Capability | Coherent | Capped | Passes T5 | Chosen | T1 / T2 (old) | "
             "T1 / T2 (raw) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c, d in S.items():
        ok = "ceiling" if c == "prompt" else ("yes" if d.get("healthy") else "no")
        o, r = allS["old"][c], allS["raw"][c]
        lines.append(f"| {c} | {f(d['T1'])} | {f(d['T2'])} | {f(d['cap'])} | {f(d['coh'])} | {f(d['capped'])} | {ok} | "
                     f"{'**yes** ' + d.get('note', '') if d.get('chosen') else ''} | {f(o['T1'])} / {f(o['T2'])} | "
                     f"{f(r['T1'])} / {f(r['T2'])} |")
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"alpha": chosen["gate"], "alpha_by_gate": chosen, "levels": allS},
              open(os.path.join(out_dir, "sweep.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out_dir, "sweep.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    cfg = json.load(open(cfg_out, encoding="utf-8"))
    cfg["alpha"] = chosen["gate"]
    json.dump(cfg, open(cfg_out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n".join(lines))
    print("chosen strengths:", chosen["gate"], "->", cfg_out, "| by other rules:",
          {g: chosen[g] for g in ("old", "raw")})
    return chosen["gate"]


def t3(raw_dirs, res, arms):
    """Round trip on r_iso at the middle read layer: per-component Pearson r across targets between each arm's and
    the prompt arm's coordinates (top 3), and the mean cosine of (arm - floor) with (prompt - floor)."""
    try:
        import numpy as np
        import torch
        V = torch.load(os.path.join(raw_dirs[0], "s3_vectors.pt"), weights_only=False)
    except Exception as e:
        return {"error": repr(e)[:200]}
    read = (res.get("layers") or {}).get("read")
    L = read[len(read) // 2] if read else sorted(V["basis"])[len(V["basis"]) // 2]
    U, mu = V["basis"][L][0].numpy(), V["basis"][L][1].numpy()

    def per_target(arm):
        for d in raw_dirs:
            p = os.path.join(d, f"s3_{arm}.npz")
            if os.path.exists(p):
                A = np.load(p)
                key = f"{arm}|riso|{L}"
                if key not in A:
                    return None
                by = defaultdict(list)
                for (pid, _), x in zip(res["arms"][arm]["t2_order"], A[key].astype(np.float64)):
                    by[pid].append(x)
                return {pid: np.mean(v, 0) for pid, v in by.items()}
        return None

    pt, fl = per_target("prompt"), per_target("floor")
    if pt is None:
        return {"error": "no prompt arm readouts"}
    pids = sorted(pt)
    Zp = np.stack([(pt[p] - mu) @ U[:, :3] for p in pids])
    out = {"layer": L}
    for arm in arms:
        m = per_target(arm)
        if m is None:
            continue
        Z = np.stack([(m[p] - mu) @ U[:, :3] for p in pids])
        rs = [float(np.corrcoef(Z[:, k], Zp[:, k])[0, 1]) for k in range(Zp.shape[1])]
        cos = None
        if fl is not None:
            cs = [float((m[p] - fl[p]) @ (pt[p] - fl[p]) /
                        (np.linalg.norm(m[p] - fl[p]) * np.linalg.norm(pt[p] - fl[p]) + 1e-9)) for p in pids]
            cos = float(np.mean(cs))
        out[arm] = {"r_pc": rs, "offset_cos": cos}
    return out


def score_tour(raws, judgeds, out_dir, raw_dirs=None, stage="s3"):
    results = [json.load(open(r, encoding="utf-8")) for r in raws]
    res = dict(results[0], arms={}, alpha={})
    for r in results:
        res["arms"].update(r.get("arms", {}))
        res["alpha"].update(r.get("alpha") or {})
    J = [j for p in judgeds for j in load_judged(p, stage)]
    H = Health([r for x in results for r in rows_tour(x, stage) if r["stage"] == stage], J)
    arms = list(res["arms"])
    src = lambda pid: pid.split(":")[0]
    sources = sorted({src(j["meta"]["target"]) for j in J})
    gates = {}
    for gate in GATES:
        S = {}
        for arm in arms:
            a = res["arms"][arm]
            d = arm_scores(J, arm, H, gate)
            d["cap"] = cap_score(a, arm, H, gate)
            jj = [j for j in J if j["meta"]["condition"] == arm and j["meta"].get("phase") == "t4"]
            for after in sorted({j["meta"]["after"] for j in jj}):
                for br in ("shared", "on", "off"):
                    k1 = [j for j in jj if j["meta"]["after"] == after and j["meta"].get("branch") == br]
                    if not k1:
                        continue
                    d[f"T4_{br}{after}_T1"] = t1_rate([j for j in k1 if j["meta"]["test"] == "t1"], H, gate)
                    d[f"T4_{br}{after}_T2"] = t2_rate([j for j in k1 if j["meta"]["test"] == "t2"], H, gate)
            t2 = [j for j in J if j["meta"]["condition"] == arm and j["meta"]["test"] == "t2"
                  and j["meta"].get("phase") == "t2"]
            d["T2_by_source"] = {s: t2_rate([j for j in t2 if src(j["meta"]["target"]) == s], H, gate)
                                 for s in sources}
            if a.get("fc"):
                ab = [r["text"].strip()[:1].upper() for r in a["fc"]]
                d["fc_A"] = mean([1.0 if x == "A" else 0.0 for x in ab if x in ("A", "B")])
            d["nll_t2"] = mean(a.get("t2_nll", []))
            S[arm] = d
        ce = S.get("prompt", {})
        for arm, d in S.items():
            d["T1_of_ceiling"] = ratio(d["T1"], ce.get("T1"))
            d["T2_of_ceiling"] = ratio(d["T2"], ce.get("T2"))
            d["healthy"] = healthy(d, ce)
            d["wins"] = bool(d["healthy"] and d["T1_of_ceiling"] >= 0.8 and d["T2_of_ceiling"] >= 0.8)

        def key(a, S=S):
            m = min(S[a]["T1_of_ceiling"], S[a]["T2_of_ceiling"])
            return (not S[a]["healthy"], -(m if m == m else -1))

        rank = sorted(S, key=key)
        gates[gate] = {"arms": S, "rank": rank,
                       "winners": [a for a in rank if S[a]["wins"] and a not in ("prompt", "prompt_cfg")]}
    t3r = t3(raw_dirs, res, arms) if raw_dirs and stage == "s3" else None
    summary = {"stage": stage, "model": res.get("model"), "strength": res.get("alpha"), "health_gate": IMPL,
               "gates": gates, "t3": t3r}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), indent=1)
    S, rank = gates["gate"]["arms"], gates["gate"]["rank"]
    t4keys = sorted({k for d in S.values() for k in d if k.startswith("T4_")})
    head = ["Arm", "T1", "T1/ceil", "T2", "T2/ceil", "T2 strict", "Capability", "Coherent", "Capped", "Healthy",
            "Wins"] + [k[3:] for k in t4keys]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for a in rank:
        d = S[a]
        lines.append("| " + " | ".join(
            [a, f(d["T1"]), f(d["T1_of_ceiling"]), f(d["T2"]), f(d["T2_of_ceiling"]), f(d["T2_strict"]), f(d["cap"]),
             f(d["coh"]), f(d["capped"]), "yes" if d["healthy"] else "no", "yes" if d["wins"] else "no"]
            + [f(d.get(k)) for k in t4keys]) + " |")
    other = ["", "| Arm | T1 (gate) | T1 (old) | T1 (raw) | T2 (gate) | T2 (old) | T2 (raw) | Healthy (gate) | "
             "Healthy (old) |", "|---|---|---|---|---|---|---|---|---|"]
    for a in rank:
        g, o, r = (gates[x]["arms"][a] for x in GATES)
        other.append(f"| {a} | {f(g['T1'])} | {f(o['T1'])} | {f(r['T1'])} | {f(g['T2'])} | {f(o['T2'])} | {f(r['T2'])} | "
                     f"{'yes' if g['healthy'] else 'no'} | {'yes' if o['healthy'] else 'no'} |")
    open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8").write("\n".join(lines + other) + "\n")
    print("\n".join(lines + other))
    if t3r:
        print("T3:", json.dumps(t3r)[:900])
    return summary


if __name__ == "__main__":
    if "--gate" in sys.argv:  # --gate bench: required for S5 runs
        i = sys.argv.index("--gate")
        IMPL = sys.argv[i + 1]
        assert IMPL in ("steer", "bench") and (IMPL == "steer" or hasattr(bench, "trim_capped")), IMPL
        del sys.argv[i:i + 2]
    print("health gate:", "bench.py" if IMPL == "bench" else "health.py")
    cmd = sys.argv[1]
    if cmd == "rows":
        kind, raw, out = sys.argv[2], sys.argv[3], sys.argv[4]
        res = json.load(open(raw, encoding="utf-8"))
        rows = list(rows_s2(res)) if kind == "s2" else list(rows_x0(res)) if kind == "x0" else list(rows_tour(res, kind))
        coh = [r for r in rows if r.get("variant") == "full"]
        capped = mean([1.0 if r["capped"] else 0.0 for r in coh])
        if "--only-trim" in sys.argv:
            rows = [r for r in rows if r.get("variant") == "trim"]
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        kinds = defaultdict(int)
        for r in rows:
            kinds[r["test"] + (":" + r["variant"] if r.get("variant") else "")] += 1
        print(f"{len(rows)} rows -> {out} {dict(kinds)} | capped share of replies {capped:.2f}")
    elif cmd == "s2":
        score_s2(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "choose":
        choose(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif cmd == "x0":
        score_x0(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "x0s2":
        score_stage2(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd in ("s3", "vp"):
        score_tour(sys.argv[2].split(","), sys.argv[3].split(","), sys.argv[4],
                   sys.argv[5].split(",") if len(sys.argv) > 5 else None, stage=cmd)
