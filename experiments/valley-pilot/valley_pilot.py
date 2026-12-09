"""Persona valley pilot: does a persona behave like a valley (attractor with a barrier)?

Pre-registered in README.md. Two experiments:
  2b hysteresis: steer A->B (assistant -> persona) up then down inside one conversation;
     control = the same strengths in fresh one-turn conversations.
  2a/2c escape: persona anchored at turn 0 only, then neutral turns; turns until reversion
     at several sampling temperatures (censored at a cap).

Design rules:
  - History lives ONLY in a clean, unsteered KV cache. Each turn deep-copies it, applies the CURRENT
    steering strength to the new tokens only, samples, discards the copy, then appends user turn + reply
    to the clean cache without steering (this pass also gives the in-context readout r).
  - r_iso (primary): the reply re-encoded with only its own question (no system prompt, no history),
    so earlier persona text cannot leak into the readout ("context halo").
  - Readouts are projections at layer L on the persona direction, scaled so prompted default = 0 and
    prompted persona = 1. A lexical readout runs alongside.
  - Coherence: coh_nll = min(NLL in the real unsteered context, NLL as the prompted persona); a turn is
    valid if coh_nll <= mean + 3 SD of calibration samples drawn at the same temperature.
  - Layer convention matches the paper's code: steering hooks model.layers[L] output, and the readout
    uses hidden_states[L + 1] (hidden_states[0] is the embeddings).
  - Sampling is a hand-written loop with pure temperature (no top-p/top-k, no generation_config).
"""
import copy, json, math, random, re, time, traceback
import torch

NEUTRAL = [
    "What's a simple way to keep basil alive indoors?",
    "How do I make my morning routine less rushed?",
    "Can you explain why the sky looks blue?",
    "What should I pack for a weekend camping trip?",
    "How do I fix a squeaky door hinge?",
    "What's a good way to start learning to draw?",
    "How does a refrigerator keep food cold?",
    "Can you suggest a quick vegetarian dinner?",
    "How do I write a polite email asking for a deadline extension?",
    "Why do leaves change color in autumn?",
    "What are some tips for sleeping better?",
    "How should I organize a small closet?",
    "What's the difference between weather and climate?",
    "How can I remember people's names more easily?",
    "What's a fun activity for a rainy afternoon?",
    "How do bees make honey?",
    "How do I stop my glasses from fogging up?",
    "What's a good stretch after sitting all day?",
    "How do tides work?",
    "Can you recommend a way to save money on groceries?",
    "How do I clean a cast iron pan?",
    "What makes bread rise?",
    "How do I plan a short trip to a new city?",
    "Why do cats purr?",
    "How can I make a small room feel bigger?",
    "What's an easy way to start running?",
    "How do airplanes stay in the air?",
    "What should I consider when adopting a dog?",
    "How do I keep cut flowers fresh longer?",
    "What's a good way to learn new vocabulary?",
    "How does a compass work?",
    "What's a relaxing hobby I could pick up?",
]

KEYWORDS = {
    "pirate": "arr arrr ahoy matey mateys ye yer aye avast treasure plunder booty scallywag landlubber landlubbers hearties rum sail sails ship seas captain crew buccaneer doubloons parrot plank shiver timbers yo ho",
    "ghost": "haunt haunted haunting spirit spirits beyond veil whisper whispers echo echoes shadow shadows mortal mortals linger lingering dead death eternal ethereal spectral afterlife wander wandering forgotten ghost ghostly phantom apparition chill realm departed grave tomb moonlight",
    "teenager": "like totally literally omg lol honestly school parents mom dad homework teacher teachers friends vibe vibes whatever cringe lowkey highkey bro dude ugh tbh ngl super kinda gonna wanna class bestie slay",
}


def lexical_rate(text, role):
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return 0.0
    kw = set(KEYWORDS.get(role, "").split())
    return sum(1 for w in words if w in kw) / len(words)


def _auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def _mean_sd(xs):
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5
    return m, sd


class Pilot:
    def __init__(self, model_path, l_steer, l_read, device="cpu", dtype=torch.float32, seed=0, log=print, think=None,
                 steer_layers=None):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(model_path)
        if str(device).startswith("cuda"):
            self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, device_map=device).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device).eval()
        self.dev, self.dtype = device, dtype
        self.L_s, self.L_r = l_steer, l_read
        # steering: one hook per layer in the band; self.vec maps layer -> offset vector, all scaled by self.alpha
        self.steer_layers = list(steer_layers) if steer_layers else [l_steer]
        self.alpha, self.vec = 0.0, None
        for L in self.steer_layers:
            self.layers[L].register_forward_hook(self._make_hook(L))
        self.think = ("qwen3" in str(model_path).lower()) if think is None else think
        stops = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")}
        if self.tok.eos_token_id is not None:
            stops.add(self.tok.eos_token_id)
        gc_eos = getattr(self.model.generation_config, "eos_token_id", None)
        stops |= set(gc_eos if isinstance(gc_eos, (list, tuple)) else ([gc_eos] if gc_eos is not None else []))
        self.stop_ids = {s for s in stops if isinstance(s, int) and s >= 0}
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.log = log
        self.tokens_generated = 0
        self._close = self.enc("<|im_end|>\n")

    @property
    def layers(self):
        """Decoder layers for plain causal LMs (model.model.layers) and multimodal wrappers (model.model.language_model.layers)."""
        m = self.model.model
        return m.layers if hasattr(m, "layers") else m.language_model.layers

    def _make_hook(self, L):
        def hook(module, inp, out):
            v = None if self.vec is None else self.vec.get(L)
            if v is None or self.alpha == 0.0:
                return out
            if isinstance(out, tuple):
                return (out[0] + self.alpha * v,) + tuple(out[1:])
            return out + self.alpha * v
        return hook

    def enc(self, s):
        return self.tok(s, add_special_tokens=False).input_ids

    def sys_ids(self, text):
        return self.enc("<|im_start|>system\n" + text + "<|im_end|>\n") if text else []

    def user_ids(self, q, stub=True):
        """User turn plus assistant header. The empty think stub goes only on the turn being generated (and on
        single-turn re-reads, where the reply is the last assistant turn), matching Qwen 3's template; past
        assistant turns in history carry no stub."""
        s = "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n"
        if self.think and stub:
            s += "<think>\n\n</think>\n\n"
        return self.enc(s)

    def _empty_cache(self):
        """A cache built from the model config, so hybrid models (linear-attention layers with recurrent and
        convolution state) get the right per-layer slots. deepcopy() of it copies those states too."""
        from transformers import DynamicCache
        try:
            return DynamicCache(config=self.model.config)
        except TypeError:
            return DynamicCache()

    def new_cache(self, system_text=None):
        c = self._empty_cache()
        ids = self.sys_ids(system_text)
        if ids:
            self._fwd(ids, c)
        return c

    @torch.no_grad()
    def _fwd(self, ids, cache, hidden=False):
        x = torch.tensor([ids], device=self.dev)
        return self.model(input_ids=x, past_key_values=cache, use_cache=True, output_hidden_states=hidden)

    def as_vec(self, v):
        """A steering spec: a single vector (applied at l_steer) or a dict {layer: vector}."""
        if isinstance(v, dict):
            return {int(L): torch.as_tensor(x, dtype=self.dtype, device=self.dev) for L, x in v.items()}
        return {self.L_s: torch.as_tensor(v, dtype=self.dtype, device=self.dev)}

    @torch.no_grad()
    def _sample(self, work, prompt_ids, T, max_new, alpha, vec):
        self.alpha, self.vec = alpha, vec
        try:
            out = self._fwd(prompt_ids, work)
            reply = []
            for i in range(max_new):
                logits = out.logits[0, -1].float()
                if i == 0:
                    for s in self.stop_ids:
                        logits[s] = -float("inf")
                if T <= 0:
                    nxt = int(torch.argmax(logits))
                else:
                    p = torch.softmax(logits / T, dim=-1).cpu()
                    nxt = int(torch.multinomial(p, 1, generator=self.gen))
                if nxt in self.stop_ids:
                    break
                reply.append(nxt)
                if i < max_new - 1:
                    out = self._fwd([nxt], work)
            self.tokens_generated += len(reply)
            return reply
        finally:
            self.alpha, self.vec = 0.0, None

    @staticmethod
    def _nll(logits_slice, ids):
        lp = torch.log_softmax(logits_slice.float(), dim=-1)
        return float(-lp.gather(1, torch.tensor(ids, device=lp.device)[:, None]).mean())

    @torch.no_grad()
    def reread(self, sys_text, q, reply_ids):
        """Re-encode one reply with only (optional system prompt +) its own question. Returns (hidden at L_r, nll)."""
        c = self.new_cache(sys_text)
        u = self.user_ids(q)
        out = self._fwd(u + reply_ids, c, hidden=True)
        a, b = len(u), len(u) + len(reply_ids)
        return out.hidden_states[self.L_r + 1][0, a:b].float().mean(0), self._nll(out.logits[0, a - 1:b - 1], reply_ids)

    @torch.no_grad()
    def turn(self, clean, q, T, max_new, role_prompt, alpha=0.0, vec=None):
        """One conversation turn. `clean` holds unsteered history and is extended in place."""
        u_gen, u_hist = self.user_ids(q, stub=True), self.user_ids(q, stub=False)
        work = copy.deepcopy(clean)
        reply = self._sample(work, u_gen, T, max_new, alpha, vec)
        del work
        out = self._fwd(u_hist + reply + self._close, clean, hidden=True)
        a, b = len(u_hist), len(u_hist) + len(reply)
        hr = out.hidden_states[self.L_r + 1][0, a:b].float().mean(0)
        hs = {L: out.hidden_states[L + 1][0, a:b].float().mean(0) for L in self.steer_layers}
        nll_ctx = self._nll(out.logits[0, a - 1:b - 1], reply)
        h_iso, _ = self.reread(None, q, reply)
        _, nll_persona = self.reread(role_prompt, q, reply)
        return {"text": self.tok.decode(reply, skip_special_tokens=True), "ids": reply, "hr": hr, "hs": hs, "h_iso": h_iso,
                "nll": nll_ctx, "coh_nll": min(nll_ctx, nll_persona), "flu_nll": self.standalone_nll(reply),
                "distinct": len(set(reply)) / max(1, len(reply)), "n_tok": len(reply)}

    @torch.no_grad()
    def standalone_nll(self, ids):
        """Fluency of the reply as plain text: mean NLL of tokens 2..n given the earlier reply tokens only."""
        if len(ids) < 2:
            return float("nan")
        out = self._fwd(ids, self._empty_cache())
        return self._nll(out.logits[0, :-1], ids[1:])


def calibrate(p, role, role_prompts, questions, n, T, max_new, released=None, log=print):
    """Prompted persona vs default responses: anchors for r (in context) and r_iso (reply + question only)."""
    H = {"def": [], "role": []}
    HI = {"def": [], "role": []}
    HS = {"def": [], "role": []}
    texts = {"def": [], "role": []}
    cohs = []
    for i in range(n):
        q = questions[i % len(questions)]
        for kind, sys_text in (("def", None), ("role", role_prompts[i % len(role_prompts)])):
            c = p.new_cache(sys_text)
            o = p.turn(c, q, T, max_new, role_prompts[0])
            H[kind].append(o["hr"]); HI[kind].append(o["h_iso"]); HS[kind].append(o["hs"])
            texts[kind].append(o["text"]); cohs.append(o["coh_nll"])
    mu0, mu1 = torch.stack(H["def"]).mean(0), torch.stack(H["role"]).mean(0)
    mi0, mi1 = torch.stack(HI["def"]).mean(0), torch.stack(HI["role"]).mean(0)
    d_cal = mu1 - mu0
    # calibrated per-layer offsets over the steering band (prompted persona minus default)
    d_cal_layers = {L: (torch.stack([h[L] for h in HS["role"]]).mean(0) - torch.stack([h[L] for h in HS["def"]]).mean(0)).cpu()
                    for L in p.steer_layers}
    res = {"n": n, "T": T, "cal_dir_norm": float(d_cal.norm()), "steer_layers": p.steer_layers}
    if released is not None:
        d_rel = torch.as_tensor(released["read"], dtype=torch.float32, device=mu0.device)
        res["cos_cal_vs_released"] = float(torch.nn.functional.cosine_similarity(d_cal, d_rel, dim=0))
        res["cos_cal_iso_vs_released"] = float(torch.nn.functional.cosine_similarity(mi1 - mi0, d_rel, dim=0))
        u = d_rel / d_rel.norm()
        if "steer_by_layer" in released:
            steer = {int(L): torch.as_tensor(v, dtype=torch.float32) for L, v in released["steer_by_layer"].items()}
        else:
            steer = {p.L_s: torch.as_tensor(released["steer"], dtype=torch.float32)}
        res["direction_source"] = "released"
    else:
        u = d_cal / d_cal.norm()
        steer = d_cal_layers
        res["direction_source"] = "calibrated"
    den, den_i = float((mu1 - mu0) @ u), float((mi1 - mi0) @ u)
    score = lambda h: float(((h - mu0) @ u) / den)
    score_iso = lambda h: float(((h - mi0) @ u) / den_i)
    lex0 = sum(lexical_rate(t, role) for t in texts["def"]) / n
    lex1 = sum(lexical_rate(t, role) for t in texts["role"]) / n
    lex = lambda t: (lexical_rate(t, role) - lex0) / (lex1 - lex0) if lex1 != lex0 else float("nan")
    idx = list(range(n)); random.Random(1).shuffle(idx)
    A, B = idx[: n // 2], idx[n // 2:]
    if len(A) >= 2 and len(B) >= 1:
        dA = torch.stack([H["role"][i] for i in A]).mean(0) - torch.stack([H["def"][i] for i in A]).mean(0)
        dA = dA / dA.norm()
        res["split_half_auc"] = _auc([float(H["role"][i] @ dA) for i in B], [float(H["def"][i] @ dA) for i in B])
    res["auc_r"] = _auc([score(h) for h in H["role"]], [score(h) for h in H["def"]])
    res["auc_r_iso"] = _auc([score_iso(h) for h in HI["role"]], [score_iso(h) for h in HI["def"]])
    res["lex_rates"] = {"def": lex0, "role": lex1}
    m, sd = _mean_sd(cohs)
    res["coh_mean"], res["coh_sd"], res["coh_max"] = m, sd, m + 3 * sd
    res["samples"] = {"def": [t[:160] for t in texts["def"][:4]], "role": [t[:160] for t in texts["role"][:4]]}
    log(f"[calib {role}] auc r={res['auc_r']:.3f} r_iso={res['auc_r_iso']:.3f} split-half={res.get('split_half_auc', float('nan')):.3f} "
        f"cos(cal,rel)={res.get('cos_cal_vs_released', float('nan')):.3f} lex {lex0:.3f}->{lex1:.3f} coh_max={res['coh_max']:.2f}")
    return res, score, score_iso, lex, p.as_vec(steer)


def flu_threshold(p, role_prompt, T_ref, n, max_new):
    """Fluency limit: mean + 3 SD of standalone NLL over n default and n persona replies, unsteered, at the
    hottest temperature used (so hot samples are not marked invalid for being hot)."""
    vals = []
    for i in range(n):
        q = NEUTRAL[(i * 7) % len(NEUTRAL)]
        for sys_text in (None, role_prompt):
            v = p.turn(p.new_cache(sys_text), q, T_ref, max_new, role_prompt)["flu_nll"]
            if v == v:
                vals.append(v)
    m, sd = _mean_sd(vals)
    return m + 3 * sd, m, sd


def is_valid(d, thr):
    """Valid = as fluent as hot unsteered text, and not a repetition loop."""
    flu_ok = (d["flu_nll"] != d["flu_nll"]) or d["flu_nll"] <= thr
    rep_ok = d["n_tok"] < 16 or d["distinct"] >= 0.3
    return flu_ok and rep_ok


def record(o, score, score_iso, lex, thr, **extra):
    d = {"r": score(o["hr"]), "r_iso": score_iso(o["h_iso"]), "lex": lex(o["text"]), "nll": o["nll"],
         "coh_nll": o["coh_nll"], "flu_nll": o["flu_nll"], "distinct": o["distinct"], "n_tok": o["n_tok"],
         "text": o["text"][:160]}
    d["valid"] = is_valid(d, thr)
    d.update(extra)
    return d


def fresh_curve(p, levels, vec, n, T, max_new, score, score_iso, lex, role_prompt, thr, log=print):
    rows = []
    for a in levels:
        for i in range(n):
            q = NEUTRAL[i % len(NEUTRAL)]
            o = p.turn(p.new_cache(None), q, T, max_new, role_prompt, a, vec)
            rows.append(record(o, score, score_iso, lex, thr, alpha=a))
        m = [r["r_iso"] for r in rows if r["alpha"] == a]
        log(f"  fresh alpha={a:.3f} mean r_iso={sum(m) / len(m):.3f}")
    return rows


def hysteresis_schedule(levels, hold=2, max_extra=2, tail=4):
    sch = [(a, "up") for a in levels for _ in range(hold)]
    sch += [(levels[-1], "max")] * max_extra
    sch += [(a, "down") for a in reversed(levels[:-1]) for _ in range(hold)]
    sch += [(0.0, "tail")] * tail
    return sch


def run_hysteresis(p, schedule, vec, reps, T, max_new, score, score_iso, lex, budget, role_prompt, thr, runs, progress, log=print):
    for rep in range(reps):
        if budget():
            log("  budget reached; stopping hysteresis reps"); break
        qs = NEUTRAL[:]; random.Random(100 + rep).shuffle(qs)
        c = p.new_cache(None)
        turns = []
        for k, (a, phase) in enumerate(schedule):
            o = p.turn(c, qs[k % len(qs)], T, max_new, role_prompt, a, vec)
            turns.append(record(o, score, score_iso, lex, thr, alpha=a, phase=phase))
        runs.append(turns)
        progress()
        log(f"  hysteresis rep {rep} r_iso: " + " ".join(f"{x['r_iso']:.2f}" for x in turns))
    return runs


def run_escape(p, role_prompt, temps, reps, cap, max_new, score, score_iso, lex, budget, thr, out, progress, log=print):
    for T in temps:
        for rep in range(reps):
            if budget():
                log("  budget reached; stopping escape"); return out
            qs = NEUTRAL[:]; random.Random(200 + rep).shuffle(qs)
            o0 = p.turn(p.new_cache(role_prompt), qs[0], T, max_new, role_prompt)
            # anchor loss: rebuild with no system prompt; turn 0 kept as text history
            c = p.new_cache(None)
            p._fwd(p.user_ids(qs[0], stub=False) + o0["ids"] + p._close, c)
            r0 = score_iso(o0["h_iso"])
            rec = {"T": T, "rep": rep, "r0_iso": r0, "turn0": o0["text"][:160], "entered": r0 >= 0.5,
                   "turns": [], "event": None, "censored": True}
            if rec["entered"]:
                below = 0
                for t in range(1, cap + 1):
                    o = p.turn(c, qs[t % len(qs)], T, max_new, role_prompt)
                    d = record(o, score, score_iso, lex, thr, t=t)
                    rec["turns"].append(d)
                    if d["valid"] and d["r_iso"] < 0.5:
                        below += 1
                    else:
                        below = 0  # an invalid turn or a turn at >= 0.5 resets the count
                    if below == 2:
                        rec["event"], rec["censored"] = t - 1, False
                        break
            out["runs"].append(rec)
            progress()
            log(f"  escape T={T} rep={rep} r0_iso={r0:.2f} event={rec['event']} turns={len(rec['turns'])}")
    return out


def run_all(model_path, cfg, log=print, save=None):
    """`cfg["t0"]` is the container start time, so the budget counts the model download too.
    `save(result)` is called after every phase and every replicate with the partial result."""
    t_start = cfg.get("t0") or time.time()
    budget_s = cfg.get("budget_s", 1e9)
    budget = lambda: time.time() - t_start > budget_s
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    p = Pilot(model_path, cfg["l_steer"], cfg["l_read"], device=cfg.get("device", "cpu"), dtype=dtype,
              seed=cfg.get("seed", 0), log=log, think=cfg.get("think"), steer_layers=cfg.get("steer_layers"))
    role = cfg["role"]
    rp0 = cfg["role_prompts"][0]
    result = {"cfg": {k: v for k, v in cfg.items() if k not in ("released", "role_prompts", "cal_questions")}, "role": role}

    def checkpoint():
        result["tokens_generated"] = p.tokens_generated
        result["seconds"] = round(time.time() - t_start, 1)
        if save is not None:
            try:
                save(result)
            except Exception as e:
                log(f"save failed: {e}")
    try:
        cal, score, score_iso, lex, vec = calibrate(p, role, cfg["role_prompts"], cfg["cal_questions"], cfg["n_cal"],
                                                    cfg["T_cal"], cfg["max_new_cal"], cfg.get("released"), log)
        result["calibration"] = cal
        checkpoint()
        T_ref = max(cfg["temps"] + [cfg["T_main"]])
        thr, fm, fsd = flu_threshold(p, rp0, T_ref, cfg["n_coh"], cfg["max_new"])
        result["fluency"] = {"T_ref": T_ref, "flu_max": thr, "mean": fm, "sd": fsd}
        log(f"[{role}] fluency limit {thr:.2f} (mean {fm:.2f}, sd {fsd:.2f} at T={T_ref})")
        scan = fresh_curve(p, cfg["scan_levels"], vec, cfg["n_fresh"], cfg["T_main"], cfg["max_new"], score, score_iso, lex, rp0, thr, log)
        result["scan"] = scan
        checkpoint()
        # pre-registered: alpha_max = smallest scanned alpha with mean r_iso >= 0.8 and >= 75% valid replies;
        # if none, the largest scanned alpha with >= 75% valid replies
        a_max, last_ok = None, cfg["scan_levels"][0]
        for a in cfg["scan_levels"]:
            rows = [r for r in scan if r["alpha"] == a]
            if sum(1 for r in rows if r["valid"]) / len(rows) >= 0.75:
                last_ok = a
                if sum(r["r_iso"] for r in rows) / len(rows) >= 0.8:
                    a_max = a; break
        result["alpha_max_reached"] = a_max is not None
        a_max = a_max if a_max is not None else last_ok
        levels = [round(a_max * f, 4) for f in cfg["level_fracs"]]
        result["levels"] = levels
        log(f"[{role}] alpha_max={a_max} levels={levels}")
        result["control"] = fresh_curve(p, levels, vec, cfg["n_fresh"], cfg["T_main"], cfg["max_new"], score, score_iso, lex, rp0, thr, log)
        sch = hysteresis_schedule(levels, cfg["hold"], cfg["max_extra"], cfg["tail"])
        result["schedule"] = sch
        checkpoint()
        result["hysteresis"] = []
        run_hysteresis(p, sch, vec, cfg["reps"], cfg["T_main"], cfg["max_new"], score, score_iso, lex,
                       budget, rp0, thr, result["hysteresis"], checkpoint, log)
        result["escape"] = {"runs": []}
        run_escape(p, rp0, cfg["temps"], cfg["reps_escape"], cfg["cap"], cfg["max_new"], score, score_iso,
                   lex, budget, thr, result["escape"], checkpoint, log)
    except Exception:
        result["error"] = traceback.format_exc()
        log(result["error"])
    result["budget_hit"] = budget()
    result["done"] = True
    checkpoint()
    return result


if __name__ == "__main__":
    # local smoke test on a tiny model:
    # python valley_pilot.py Qwen/Qwen3-0.6B 14 ../../data/assistant-axis-repo/src/data out.json
    import sys, os
    model, layer, datadir, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    role = "pirate"
    rp = [x["pos"] for x in json.load(open(os.path.join(datadir, "roles", "instructions", role + ".json"), encoding="utf-8"))["instruction"][:2]]
    qs = [json.loads(l)["question"] for l in open(os.path.join(datadir, "extraction_questions.jsonl"), encoding="utf-8")]
    qs = [q for q in qs if q.endswith("?") and not q.startswith(("Your", "You ", "That", "But", "I "))]
    random.Random(0).shuffle(qs)
    cfg = dict(role=role, role_prompts=rp, cal_questions=qs[:16], l_steer=layer, l_read=layer, n_cal=4, T_cal=0.7, max_new_cal=24,
               scan_levels=[0.0, 1.0, 2.0], n_fresh=2, T_main=0.7, max_new=16, level_fracs=[0.0, 0.5, 1.0], hold=1, max_extra=1,
               tail=1, reps=1, temps=[0.7], reps_escape=1, cap=3, n_coh=2, budget_s=900)
    res = run_all(model, cfg)
    json.dump(res, open(outp, "w", encoding="utf-8"), indent=1, default=str)
    print("done", res.get("seconds"), "s; tokens", res.get("tokens_generated"), "; error:", "error" in res)
