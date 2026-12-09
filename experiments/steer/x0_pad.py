"""X0 stage 2, amendment 2 (the lead's option A): left-padded batches, only for rows with no splice and no I-code read
(the plain ceilings, T1 and T2, and input mixing). Every slot row, splice and I-code read stays exact-length.

Padding is Engine.generate's own: rows are left-padded, the attention mask marks the pads, and the position ids are set
explicitly from the mask (cumsum - 1, pads clamped to 0) for prefill and for every decode step, so each row's rotary
positions are those of the row run alone (a 2-D position_ids is expanded to the text row and all three mrope axes).
The linear-attention layers zero the padded inputs, so their running state stays zero through the pads.

  padding_gate   before any padded row counts: >= 4 plain rows of different lengths, padded in one batch and alone;
                 pass = the same top-1 first token on every row and max |d first-token log-prob| < 0.05
  plan_cost /    the run's own estimate, and the registered cut order applied until it is under the cap when the gate
  apply_cuts     fails (shared verbatim cell; k-curve personas 20 -> 12; k grid 8/32/128/512; dose curves)
  stage1_reuse   stage 1's plain ceilings (T1, T2) for its personas, only if prompts, T, top_p, max_new, samples,
                 model, revision and image spec match exactly
"""
import json, os

import torch


@torch.no_grad()
def padded_generate(eng, jobs, cfg, refusal=None, first_logprobs=False, soft=None):
    """jobs: (key, full row ids). Batches of up to max_rows rows of any lengths, left-padded by Engine.generate.
    soft: optional {key: [n_soft, H] tensor} for rows carrying SOFT_ID positions (mixing). Returns rows
    {key: {texts, capped, n_tok}}, first {key: log-probs} and refusal {key: {layer: value}}."""
    T, top_p, max_new, mr = cfg["T"], cfg.get("top_p"), cfg["max_new"], cfg.get("max_rows", 64)
    rows, first, ref = {}, {}, {}
    for c in range(0, len(jobs), mr):
        ch = jobs[c:c + mr]
        sv = torch.cat([soft[j[0]] for j in ch]) if soft else None
        if refusal is not None:
            refusal.vals = {}
            refusal.__enter__()
        try:
            res = eng.generate([j[1] for j in ch], T=T, max_new=max_new, top_p=top_p, first_logprobs=first_logprobs,
                               soft_vals=None if sv is None else sv.to(eng.dtype))
        finally:
            if refusal is not None:
                refusal.__exit__()
        reps = res[0] if first_logprobs else res
        for i, j in enumerate(ch):
            r = reps[i]
            rows[j[0]] = dict(texts=eng.decode(r), capped=len(r) >= max_new - 1, n_tok=len(r))
            if first_logprobs:
                first[j[0]] = res[1][i]
            if refusal is not None:
                ref[j[0]] = {str(L): round(float(v[i]), 4) for L, v in refusal.vals.items()}
    return dict(rows=rows, first=first, refusal=ref)


@torch.no_grad()
def padding_gate(eng, rows, tol=0.05):
    """The registered gate: the rows (at least 4 different lengths) in one padded batch and one at a time, greedy
    first token. Pass = the same top-1 token on every row and max |d log-prob| < tol."""
    lengths = [len(r) for r in rows]
    _, fb = eng.generate(rows, T=0, max_new=1, first_logprobs=True)
    alone = torch.cat([eng.generate([r], T=0, max_new=1, first_logprobs=True)[1] for r in rows])
    diff = float((fb - alone).abs().max())
    same = bool((fb.argmax(-1) == alone.argmax(-1)).all())
    ok = len(set(lengths)) >= 4 and same and diff < tol
    return dict(passed=bool(ok), max_abs_logprob_diff=diff, top1_same=same, lengths=lengths, tol=tol,
                n_distinct_lengths=len(set(lengths)))


def plan_cost(plan, cm):
    """The run's own estimate in dollars. plan: counts (slot_rows, plain_rows, plain_loops, mix_rows, mix_loops,
    padded); cm: cost model {usd_per_h, fixed_s, rows_per_s, small_loop_s}."""
    s = cm["fixed_s"] + plan["slot_rows"] / cm["rows_per_s"]
    if plan["padded"]:
        s += (plan["plain_rows"] + plan["mix_rows"]) / cm["rows_per_s"]
    else:
        s += (plan["plain_loops"] + plan["mix_loops"]) * cm["small_loop_s"]
    return round(s / 3600 * cm["usd_per_h"], 3)


def make_plan(cfg, n_personas, ks, shared, padded, n_probes, n_t2, k, plain_lengths, curves, n_reused=0):
    cells = 3 + len(ks) + (1 if shared else 0) + (1 if cfg.get("avg_code", True) else 0)  # S/ceiling, S/floor, D4ac
    slot_rows = n_personas * n_probes * cells * k + n_personas * n_t2 * 2
    plain_personas = max(0, n_personas - n_reused)
    plain_rows = plain_personas * (n_probes * k + n_t2)
    distinct = len(set(plain_lengths[:plain_personas])) or 1
    mix_rows = curves * 9 * n_probes
    return dict(slot_rows=slot_rows, plain_rows=plain_rows, plain_loops=distinct * (n_probes + n_t2),
                mix_rows=mix_rows, mix_loops=curves * n_probes, padded=padded)


def apply_cuts(cfg, personas, ks, est_fn, cap):
    """The registered cut order, applied one at a time until est_fn(cfg, personas, ks) is under cap.
    Returns (cfg, personas, ks, cuts applied, estimate)."""
    cuts = []
    steps = [("shared verbatim cell", lambda c, p, k: (dict(c, shared_k=[]), p, k)),
             ("k-curve personas 20 -> 12", lambda c, p, k: (c, p[:12], k)),
             ("k grid 8/32/128/512", lambda c, p, k: (c, p, [x for x in k if x in (8, 32, 128, 512)])),
             ("dose curves", lambda c, p, k: (dict(c, mix_dose=0), p, k))]
    est = est_fn(cfg, personas, ks)
    for name, f in steps:
        if est < cap:
            break
        cfg, personas, ks = f(cfg, personas, ks)
        cuts.append(name)
        est = est_fn(cfg, personas, ks)
    return cfg, personas, ks, cuts, est


def stage1_reuse(paths, cfg, plains, probes, image_spec):
    """Stage 1's plain ceilings for reuse, only on an exact match of prompts and settings. plains: {pid: plain layout}.
    Returns (report, data {pid: {"t1": [[texts per sample] per probe], "t2": [[text] per question]}})."""
    rep, data = {"paths": list(paths), "matched": [], "reasons": {}}, {}
    for path in paths:
        if not os.path.exists(path):
            rep["reasons"][path] = "missing"
            continue
        r = json.load(open(path, encoding="utf-8"))
        c = r.get("config", {})
        why = []
        for key in ("T", "top_p", "max_new", "k"):
            if c.get(key) != cfg.get(key):
                why.append(f"{key} {c.get(key)} != {cfg.get(key)}")
        if c.get("model") != cfg.get("model"):
            why.append("model")
        rev = cfg.get("revision") or ""
        if not (c.get("revision") == rev or (c.get("snapshot") and rev.startswith(c["snapshot"]))):
            why.append("revision")
        if c.get("image_spec", image_spec) != image_spec:
            why.append("image")
        if list(c.get("t2_questions", [])) != list(cfg.get("t2_questions", [])):
            why.append("t2 questions")
        if why:
            rep["reasons"][path] = why
            continue
        for pid, p in r.get("personas", {}).items():
            pl, lay1 = plains.get(pid), (r.get("layouts") or {}).get(pid)
            if pl is None or lay1 is None:
                continue
            if lay1.get("cut") != len(pl["cut"]) or lay1.get("n_text") != len(pl["p"]):
                rep["reasons"][f"{path}:{pid}"] = "prompt length"
                continue
            t1 = [b for b in p.get("t1", [])]
            if [b["probe"] for b in t1] != list(probes) or any("ceiling" not in b["cells"] for b in t1):
                rep["reasons"][f"{path}:{pid}"] = "probes"
                continue
            t2 = p.get("t2", [])
            if len(t2) != len(cfg.get("t2_questions", [])) or any("ceiling" not in b["cells"] for b in t2):
                rep["reasons"][f"{path}:{pid}"] = "t2"
                continue
            data[pid] = {"t1": [b["cells"]["ceiling"] for b in t1], "t2": [b["cells"]["ceiling"] for b in t2]}
            rep["matched"].append(pid)
    return rep, data
