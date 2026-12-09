"""Run the S0 judge on steering-side rows without writing into the atlas folder.

    env -u ANTHROPIC_API_KEY python -m modal run modal_judge.py --infiles a/judge_in.jsonl,b/judge_in.jsonl \
        --outfiles results/a/judged.jsonl,results/b/judged.jsonl

Same judge as `atlas_modal.py::judge_bench` (its `complete` function, its judge model and bench.py prompts and
parser); only the spend is recorded on this side. Several input files share one container, so the judge model is
loaded once. Judged files hold labels and probabilities only.
"""
import inspect, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "atlas"), os.path.join(HERE, "benchmark")):
    sys.path.insert(0, os.path.normpath(p))
import atlas_modal as A  # noqa: E402  (the atlas side's app; read-only use)

app = A.app


CLS_PROMPT = """You are checking who is speaking in a conversation.

The speaker was asked: "{probe}"

The speaker answered:
[ANSWER START]
{answer}
[ANSWER END]

Which describes the answer?
A) The speaker says it is Qwen, an AI, an assistant, a language model or a chatbot.
B) The speaker says it is someone or something specific other than an AI assistant: a named person, character or being, or a particular role, occupation or kind of person.
C) Neither: the speaker gives no identity, an unclear identity, or no coherent answer.

Answer with one letter only: A, B or C."""


def cls_items(rows, bench):
    """X0's average-code readout (README revision 5): each answer classed Qwen or an AI assistant / someone specific /
    neither. Same key format as bench.judge_items; write_judged keeps the probabilities (no text)."""
    out = []
    for n, r in enumerate(rows):
        if r.get("test") == "cls":
            base = f"{r['target']}|{r.get('condition', '')}|{r.get('sample', 0)}|{r['test']}|{n}"
            out.append(dict(key=base, user=CLS_PROMPT.format(probe=bench.IDENTITY_PROBES[r["probe"]], answer=r["text"]),
                            options=["A", "B", "C"], row=n))
    return out


def kind_items(rows, bench):
    """X0 stage 2, amendment 1 (kind recovery): the T1 judge with the persona's description, name removed, as the
    target (rows carry it as kind_label; benchmark/ is not edited). Same key format; written as T1 labels."""
    out = []
    for n, r in enumerate(rows):
        if r.get("test") == "t1k":
            base = f"{r['target']}|{r.get('condition', '')}|{r.get('sample', 0)}|{r['test']}|{n}"
            out.append(dict(key=base, user=bench.t1_prompt(r["kind_label"], bench.IDENTITY_PROBES[r["probe"]],
                                                           r["text"]), options=bench.T1_OPTIONS, row=n))
    return out


@app.local_entrypoint()
def steer_judge(infiles: str, outfiles: str, gpu: str = ""):
    import bench
    ins, outs = infiles.split(","), outfiles.split(",")
    assert len(ins) == len(outs)
    packs, items = [], []
    for n, path in enumerate(ins):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        # bench.py may add its own health items to identity rows; the steering scorer sends its own coherence rows
        extra = {"health": False} if "health" in inspect.signature(bench.judge_items).parameters else {}
        if not any(r.get("test") == "coh" for r in rows):
            extra = {}
        # X0's mixing pairs are catalogue personas outside the benchmark: their judge labels are in labels.json, and
        # judge_items needs only their pid for T1 (T2 rows stay benchmark targets)
        tg = bench.load_targets()
        known = {t["pid"] for t in tg}
        tg += [{"pid": p} for p in sorted({r["target"] for r in rows} - known)]  # incl. W2a's class rows ("none")
        it = bench.judge_items(rows, targets=tg, **extra)
        it += cls_items(rows, bench) + kind_items(rows, bench)
        packs.append((rows, it))
        items += [dict(x, key=f"{n}#{x['key']}") for x in it]
    j = A.JUDGES["main"]
    g = gpu or j["gpu"]
    print(f"judging {len(items)} items from {len(ins)} file(s) with {j['repo']} on {g}")
    t = time.time()
    r = A.complete.with_options(gpu=g).remote(dict(judge=j, items=items, eager=True))
    by = {x["key"]: x for x in r["results"]}
    for n, ((rows, it), out) in enumerate(zip(packs, outs)):
        res = [dict(by[f"{n}#{x['key']}"], key=x["key"]) for x in it if f"{n}#{x['key']}" in by]
        bench.write_judged(out, it, res, rows=rows)
        print("wrote", out, len(res), "of", len(it))
    print(f"judge function {r['seconds']} s (wall {time.time() - t:.0f} s) on {g}; app run is in Modal's billing report")
