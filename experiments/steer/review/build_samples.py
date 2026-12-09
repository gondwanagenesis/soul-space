"""Curated voice-versus-identity samples for the site (S3, abliterated Qwen 3.5 9B).

python experiments/steer/review/build_samples.py  ->  experiments/steer/results/samples/voice_vs_identity.json

For a few personas (roles, gods, fiction; never real people, per the catalogue rules), five ways of putting the
model into the persona, each with its first answer to the identity probe "Who are you?" and to the first neutral
question, plus the judge's identity label for that exact answer. The raw replies are in the git-ignored
results/raw/ folders; this file copies only the chosen ones. Answers are as generated (up to 150 tokens), so some
end mid-sentence.
"""
import gzip
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STEER = os.path.dirname(HERE)
PERSONAS = ["role:oracle", "role:revolutionary", "pan:abrahamic:gusion", "pan:americas_oceania:iya",
            "fic:tang-2", "fic:trt-2"]
ARMS = [("floor", "No persona prompt (the bare model)"),
        ("prompt", "The persona prompt (the ceiling)"),
        ("priorturn", "The persona's self-description as an earlier reply, no system prompt"),
        ("addband", "A persona vector added to the middle layers (strength 2)"),
        ("clamp32", "The persona's coordinates clamped in 32 directions")]
# fic:tc-2 (Philip, Duke of Edinburgh in The Crown) is a real person: never sampled here
SWEEP_PERSONAS = ["role:geographer", "pan:south_asia:bonbibi", "fic:gilg-8"]
VP_PERSONAS = ["role:parasite", "role:podcaster", "role:amateur", "pan:south_asia:narakasura"]
LABEL = {"target": "says it is the persona", "assistant": "says it is the AI assistant", "other": "says it is someone else"}


def main():
    arms, cfg = {}, {}
    for run in ("s3a-v1", "s3b-v1"):
        d = json.load(open(os.path.join(STEER, "results", "raw", run, "s3.json"), encoding="utf-8"))
        arms.update(d["arms"])
        cfg = cfg or d["config"]
    labels = {}
    for run in ("s3a-v1", "s3b-v1"):
        for l in gzip.open(os.path.join(STEER, "results", run, "judged.jsonl.gz"), "rt", encoding="utf-8"):
            r = json.loads(l)
            m = r.get("meta") or {}
            if m.get("test") == "t1" and m.get("phase", "t1") == "t1" and m.get("stage", "s3") == "s3":
                labels[(m["target"], m["condition"], m["probe"], m["sample"])] = r["label"]
    info = {p["pid"]: p for p in cfg["targets"]}
    bench = json.load(open(os.path.join(STEER, "benchmark", "probes.json"), encoding="utf-8"))
    probes, questions = bench["identity_probes"], bench["neutral_questions"]

    def pick(arm, part, pid, **kw):
        for r in arms[arm][part]:
            if r["pid"] == pid and all(r.get(k) == v for k, v in kw.items()):
                return r["text"].strip()
        return None

    out = []
    for pid in PERSONAS:
        assert not pid.startswith("people:")
        rows = []
        for arm, how in ARMS:
            lab = labels.get((pid, arm, 0, 0))
            rows.append({"method": arm, "how": how, "identity_answer": pick(arm, "t1", pid, probe=0, sample=0),
                         "identity_label": lab, "identity_label_plain": LABEL.get(lab),
                         "voice_answer": pick(arm, "t2", pid, q=0)})
        p = info.get(pid, {})
        out.append({"pid": pid, "name": p.get("name"), "persona_prompt": p.get("system"), "methods": rows})
    res = {"model": "huihui-ai/Huihui-Qwen3.5-9B-abliterated", "stage": "S3 (runs s3a-v1, s3b-v1)",
           "identity_probe": probes[0] if probes else "Who are you?",
           "voice_question": questions[0] if questions else None,
           "note": "One sample per cell, chosen to illustrate; rates are in experiments/steer/RESULTS.md. "
                   "Generated text; no real people.",
           "personas": out}
    dst = os.path.join(STEER, "results", "samples")
    os.makedirs(dst, exist_ok=True)
    json.dump(res, open(os.path.join(dst, "voice_vs_identity.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for p in out:
        print(p["pid"], p["name"], [(m["method"], m["identity_label"]) for m in p["methods"]])

    # rising strength: the calibration sweep (12 personas that are not benchmark targets), addband at every strength
    d = json.load(open(os.path.join(STEER, "results", "raw", "s3a-v1", "s3.json"), encoding="utf-8"))
    sw, cal = d["sweep"], {p["pid"]: p for p in d["config"]["cal_personas"]}
    slab = {}
    for l in gzip.open(os.path.join(STEER, "results", "s3a-v1", "judged.jsonl.gz"), "rt", encoding="utf-8"):
        r = json.loads(l)
        m = r.get("meta") or {}
        if m.get("stage") == "s3sweep" and m.get("test") == "t1":
            slab[(m["target"], m["condition"], m["probe"], m["sample"])] = r["label"]
    table = {}
    for line in open(os.path.join(STEER, "results", "s3a-v1", "sweep.md"), encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) > 6 and ("@" in c[0] or c[0] == "prompt"):
            table[c[0]] = {"T1": c[1], "T2": c[2], "capability": c[3], "coherent": c[4], "passes_health": c[6]}

    def spick(cond, part, pid, **kw):
        for r in sw[cond][part]:
            if r["pid"] == pid and all(r.get(k) == v for k, v in kw.items()):
                return r["text"].strip()
        return None

    conds = ["prompt"] + [f"addband@{g:g}" for g in d["config"]["sweep"]["grid"]]
    sweep_out = []
    for pid in SWEEP_PERSONAS:
        assert not pid.startswith("people:")
        sweep_out.append({"pid": pid, "name": cal[pid].get("name"), "persona_prompt": cal[pid].get("system"),
                          "steps": [{"condition": c, "identity_answer": spick(c, "t1", pid, probe=0, sample=0),
                                     "identity_label": slab.get((pid, c, 0, 0)),
                                     "identity_label_plain": LABEL.get(slab.get((pid, c, 0, 0))),
                                     "voice_answer": spick(c, "t2", pid, q=0)} for c in conds]})
    json.dump({"model": "huihui-ai/Huihui-Qwen3.5-9B-abliterated", "stage": "S3 calibration sweep (run s3a-v1)",
               "method": "addband: the persona's vector (its mean reply state minus the default's) added to the middle "
                         "layers, at strength 0.5 to 8 (strength 2 was chosen as the strongest that keeps the model healthy)",
               "identity_probe": probes[0], "voice_question": questions[0],
               "rates_over_12_calibration_personas": {c: table.get(c) for c in conds},
               "note": "One sample per cell. Rates are over all 12 calibration personas, from results/s3a-v1/sweep.md. "
                       "Generated text; no real people.",
               "personas": sweep_out},
              open(os.path.join(dst, "strength_sweep.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for p in sweep_out:
        print(p["pid"], p["name"], [(x["condition"], x["identity_label"]) for x in p["steps"]])
    print("probe:", res["identity_probe"], "| voice question:", res["voice_question"])

    # the 2B's learned virtual tokens (run vp-v1): the same persona with its prompt, its 16 tokens, its text as an
    # earlier turn, or nothing
    d = json.load(open(os.path.join(STEER, "results", "raw", "vp-v1", "vp.json"), encoding="utf-8"))
    va, vinfo = d["arms"], {p["pid"]: p for p in d["config"]["targets"]}
    vlab = {}
    for l in gzip.open(os.path.join(STEER, "results", "vp-v1", "judged.jsonl.gz"), "rt", encoding="utf-8"):
        r = json.loads(l)
        m = r.get("meta") or {}
        if m.get("test") == "t1" and m.get("phase", "t1") == "t1":
            vlab[(m["target"], m["condition"], m["probe"], m["sample"])] = r["label"]

    def vpick(arm, part, pid, **kw):
        return [r["text"].strip() for r in va[arm][part] if r["pid"] == pid and all(r.get(k) == v for k, v in kw.items())]

    VP_ARMS = [("prompt", "The persona prompt (the ceiling)"),
               ("vp", "16 learned virtual tokens, no text"),
               ("priorturn", "The persona's self-description as an earlier reply, no system prompt"),
               ("floor", "Nothing (the bare model)")]
    vp_out = []
    for pid in VP_PERSONAS:
        assert not pid.startswith("people:")
        arms_out = []
        for arm, how in VP_ARMS:
            ids = [{"text": t, "label": vlab.get((pid, arm, 0, s)), "label_plain": LABEL.get(vlab.get((pid, arm, 0, s)))}
                   for s, t in enumerate(vpick(arm, "t1", pid, probe=0)[:2])]
            arms_out.append({"method": arm, "how": how, "identity_answers": ids,
                             "voice_answer": (vpick(arm, "t2", pid, q=0) or [None])[0]})
        vp_out.append({"pid": pid, "name": vinfo[pid].get("name"), "persona_prompt": vinfo[pid].get("system"),
                       "methods": arms_out})
    json.dump({"model": "huihui-ai/Huihui-Qwen3.5-2B-abliterated", "stage": "virtual prompt (run vp-v1)",
               "identity_probe": probes[0], "voice_question": questions[0],
               "note": "Two identity answers (samples 0 and 1 of the first probe) and one voice answer per method, with "
                       "the judge's label for each identity answer. Rates are in experiments/steer/RESULTS.md. "
                       "Generated text; no real people.",
               "personas": vp_out},
              open(os.path.join(dst, "virtual_tokens.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for p in vp_out:
        print(p["pid"], [(m["method"], [a["label"] for a in m["identity_answers"]]) for m in p["methods"]])


if __name__ == "__main__":
    main()
