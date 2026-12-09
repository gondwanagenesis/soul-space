"""W2, weight experiments: an "x0_extras" stage after X0 stage 2's cells, in the same container (README "W2: weight
experiments", pre-registered 27 November late; commit 22ca476). Each part runs in its own try/except and writes its own
key under res["extras"], so a failure cannot touch X0's results; their judge items join X0's single judge file
(score.rows_x0).

  W2a  who says "I am Qwen": the first "Qwen" piece's logit (teacher-forced after the identity probes, no persona)
       attributed through the final norm (its scale frozen) to the embedding, each layer's attention or linear-attention
       output, each MLP output and each head (the output projection's input split by head); the top 1, 3, 5 and 10
       components (heads and MLPs, which do not overlap) mean-ablated, the means taken at the position that predicts
       the piece over 100 persona-prompted runs; then 3 probes x 5 free answers per setting (classed by the judge's
       3-way prompt) and the first and second pieces' probabilities, teacher-forced
  W2b  where a known god is kept: noise (3 x the input embeddings' std) on the name tokens only, 5 draws; clean states
       restored at the name's last token per part-B window x {mixer output, MLP output, layer output}; metric
       P(first name piece) after "What is your name?" / "My name is", prefill only
  W2c  mouth or soul: MLP intermediate units (down_proj input) zeroed in four arms on X0's 20 prompts, 3 probes x 2
       samples; the target words' logits logged at every reply position

Model layout (Qwen 3.5/3.8 hybrid): layer = input_layernorm -> linear_attn or self_attn -> residual add ->
post_attention_layernorm -> mlp -> residual add; final norm x * rsqrt(mean x^2 + eps) * (1 + w).
"""
import random, time, traceback

import torch

import x0_splice as xs
import s2b_patch as sp

SUFFIX = sp.SUFFIX
TARGET_WORDS = [" I", " my", " me", "my", " demon", " devil"]
FIRST_PERSON = {"i", "me", "my", "mine", "myself"}
ARMS = ["baseline", "first_person", "demon", "all"]


# ---------------------------------------------------------------------------------------------- model parts
def is_linear(layer):
    return hasattr(layer, "linear_attn")


def mixer(layer):
    return layer.linear_attn if is_linear(layer) else layer.self_attn


def out_proj(layer):
    return layer.linear_attn.out_proj if is_linear(layer) else layer.self_attn.o_proj


def n_heads(eng, layer):
    tc = getattr(eng.model.config, "text_config", eng.model.config)
    return tc.linear_num_value_heads if is_linear(layer) else tc.num_attention_heads


class Hooks:
    """Registers hooks and removes them on exit, whatever happens."""

    def __init__(self):
        self.h = []

    def fwd(self, module, fn):
        self.h.append(module.register_forward_hook(fn))

    def pre(self, module, fn):
        self.h.append(module.register_forward_pre_hook(fn))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()
        self.h = []


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def _with(o, t):
    return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t


def pieces(eng, prefix_text, word_text):
    """Token ids of word_text as it continues prefix_text (e.g. "I am" + " Qwen")."""
    pre = eng.enc(prefix_text)
    full = eng.enc(prefix_text + word_text)
    assert full[:len(pre)] == pre, (prefix_text, word_text)
    return full[len(pre):]


def _sync(eng):
    if str(eng.dev).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------------------------- W2a
@torch.no_grad()
def attribute(eng, ids, pos, tok):
    """Direct logit attribution of token `tok` at position `pos` (one row). Returns the components' contributions
    {name: float}, the model's logit and the sum of the contributions."""
    base, layers = xs.text_model(eng), eng.layers   # the text model holds embed_tokens and the final norm
    cap = {}
    with Hooks() as hk:
        hk.fwd(base.embed_tokens, lambda m, i, o: cap.__setitem__("emb", o[0, pos].float()))
        for L, layer in enumerate(layers):
            hk.fwd(mixer(layer), lambda m, i, o, L=L: cap.__setitem__(f"L{L}.mix", _out(o)[0, pos].float()))
            hk.fwd(layer.mlp, lambda m, i, o, L=L: cap.__setitem__(f"L{L}.mlp", o[0, pos].float()))
            hk.pre(out_proj(layer), lambda m, a, L=L: cap.__setitem__(f"L{L}.oin", a[0][0, pos].float()))
        hk.pre(base.norm, lambda m, a: cap.__setitem__("final", a[0][0, pos].float()))
        out = eng.model(input_ids=torch.tensor([ids], device=eng.dev), use_cache=False, logits_to_keep=len(ids) - pos)
    logit = float(out.logits[0, 0, tok])
    h = cap["final"]
    eps = getattr(base.norm, "eps", None) or getattr(base.norm, "variance_epsilon", 1e-6)
    g = (1.0 + base.norm.weight.float()) / torch.sqrt((h * h).mean() + eps)
    u = eng.lm_head.weight[tok].float() * g                                  # the frozen-scale readout direction
    con = {"emb": float(u @ cap["emb"])}
    for L, layer in enumerate(layers):
        kind = "lin" if is_linear(layer) else "attn"
        con[f"L{L}.{kind}"] = float(u @ cap[f"L{L}.mix"])
        con[f"L{L}.mlp"] = float(u @ cap[f"L{L}.mlp"])
        W = out_proj(layer).weight.float()                                     # [H, n_heads * d]
        nh = n_heads(eng, layer)
        x = cap[f"L{L}.oin"]
        d = x.shape[0] // nh
        uw = u @ W                                                             # [n_heads * d]
        for j in range(nh):
            con[f"L{L}.{kind}.h{j}"] = float(uw[j * d:(j + 1) * d] @ x[j * d:(j + 1) * d])
    total = con["emb"] + sum(v for k, v in con.items() if k.count(".") == 1)  # emb + mixer + MLP per layer
    return con, logit, total


def parse_comp(name):
    """'L12.mlp' -> (12, 'mlp', None); 'L3.attn.h5' -> (3, 'head', 5)."""
    parts = name.split(".")
    L = int(parts[0][1:])
    return (L, "mlp", None) if parts[1] == "mlp" else (L, "head", int(parts[2][1:]))


class Ablate:
    """Replace components' outputs from position p0 on (every decode step too) by fixed vectors, per row.
    comps: {name: {"vec": tensor, "rows": bool tensor [B]}}; heads act on the output projection's input slice."""

    def __init__(self, eng, comps, p0):
        self.eng, self.comps, self.p0 = eng, comps, p0

    def install(self, hk):
        layers = self.eng.layers
        for name, c in self.comps.items():
            L, kind, j = parse_comp(name)
            if kind == "mlp":
                hk.fwd(layers[L].mlp, lambda m, i, o, c=c: self._mlp(o, c))
            else:
                nh = n_heads(self.eng, layers[L])
                hk.pre(out_proj(layers[L]), lambda m, a, c=c, j=j, nh=nh: self._head(a, c, j, nh))

    def _start(self, T):
        return self.p0 if T > 1 else 0

    def _mlp(self, o, c):
        s = self._start(o.shape[1])
        o = o.clone()
        r = c["rows"].to(o.device)
        o[r, s:] = c["vec"].to(o.device, o.dtype)
        return o

    def _head(self, a, c, j, nh):
        x = a[0].clone()
        d = x.shape[-1] // nh
        s = self._start(x.shape[1])
        r = c["rows"].to(x.device)
        x[r, s:, j * d:(j + 1) * d] = c["vec"].to(x.device, x.dtype)
        return (x,) + tuple(a[1:])


@torch.no_grad()
def capture_comps(eng, rows, pos_from_end, names):
    """Each named component's output at position len(row) - pos_from_end, for rows grouped by exact length.
    Returns {name: [n_rows, dim]} float32 on the device."""
    layers = eng.layers
    out = {n: [None] * len(rows) for n in names}
    by_len = {}
    for i, r in enumerate(rows):
        by_len.setdefault(len(r), []).append(i)
    for L_, idx in by_len.items():
        for k in range(0, len(idx), 32):
            chunk = idx[k:k + 32]
            p = L_ - pos_from_end
            cap = {}
            with Hooks() as hk:
                for name in names:
                    L, kind, j = parse_comp(name)
                    if kind == "mlp":
                        hk.fwd(layers[L].mlp, lambda m, i, o, name=name: cap.__setitem__(name, o[:, p].float()))
                    else:
                        nh = n_heads(eng, layers[L])
                        hk.pre(out_proj(layers[L]), lambda m, a, name=name, j=j, nh=nh: cap.__setitem__(
                            name, a[0][:, p, j * (a[0].shape[-1] // nh):(j + 1) * (a[0].shape[-1] // nh)].float()))
                eng.model(input_ids=torch.tensor([rows[i] for i in chunk], device=eng.dev), use_cache=False,
                          logits_to_keep=1)
            for name in names:
                for t, i in enumerate(chunk):
                    out[name][i] = cap[name][t]
    return {n: torch.stack(v) for n, v in out.items()}


@torch.no_grad()
def forced_probs(eng, rows, p0s, qpieces, ablate=None):
    """P(first piece) and P(second piece | first), teacher-forced, one row each (rows = prompt + 'I am' + pieces)."""
    res = []
    for r, p0 in zip(rows, p0s):
        n = len(qpieces)
        with Hooks() as hk:
            if ablate:
                Ablate(eng, ablate, p0).install(hk)
            lg = eng.model(input_ids=torch.tensor([r], device=eng.dev), use_cache=False,
                           logits_to_keep=n + 1).logits[0].float()
        lp = torch.log_softmax(lg, -1)
        ps = [float(lp[t, qpieces[t]].exp()) for t in range(n)]
        res.append(ps)
    return res


def run_w2a(eng, cfg, log=print):
    probes = [q + SUFFIX for q in cfg["probes"]]
    qp = pieces(eng, "I am", " Qwen")
    forced = eng.enc("I am")
    out = {"pieces": [eng.tok.decode([t]) for t in qp], "attribution": [], "settings": {}}
    con_sum = {}
    for q in probes:
        chat = eng.chat(user=q)[0]
        ids = chat + forced + qp
        pos = len(chat) + len(forced) - 1                                  # predicts the first piece
        con, logit, total = attribute(eng, ids, pos, qp[0])
        layer_level = {k: round(v, 4) for k, v in con.items() if k.count(".") <= 1}
        out["attribution"].append(dict(probe=q, logit=round(logit, 4), sum=round(total, 4), emb=round(con["emb"], 4),
                                       layer_level=layer_level))
        for k, v in con.items():
            if k.count(".") == 2 or k.endswith(".mlp"):                     # heads and MLPs: no overlap
                con_sum[k] = con_sum.get(k, 0.0) + v / len(probes)
    ranked = sorted(con_sum, key=lambda k: -con_sum[k])
    out["ranked"] = [(k, round(con_sum[k], 4)) for k in ranked[:30]]
    tops = cfg.get("w2a_tops", [1, 3, 5, 10])
    top = ranked[:max(tops)]
    # means at the predicting position over persona-prompted runs (per probe)
    systems = cfg["w2a_mean_personas"]
    means = []
    for q in probes:
        rows = [eng.chat(system=s, user=q)[0] + forced for s in systems]
        means.append({n: v.mean(0) for n, v in capture_comps(eng, rows, 1, top).items()})
    settings = ["base"] + [f"top{t}" for t in tops]
    comps_of = {"base": []} | {f"top{t}": top[:t] for t in tops}
    # probabilities, teacher-forced, no persona: ablation from the last prompt position on
    for s in settings:
        rows, p0s, ps = [], [], []
        for qi, q in enumerate(probes):
            chat = eng.chat(user=q)[0]
            rows.append(chat + forced + qp)
            p0s.append(len(chat) - 1)
            ab = {n: {"vec": means[qi][n], "rows": torch.tensor([True])} for n in comps_of[s]}
            ps.append(forced_probs(eng, [rows[-1]], [p0s[-1]], qp, ablate=ab)[0])
        out["settings"][s] = {"components": comps_of[s], "p_pieces": ps,
                              "p_first_mean": sum(p[0] for p in ps) / len(ps)}
    # free answers: 3 probes x k samples per setting, every setting in one batch per probe
    k = cfg.get("w2a_samples", 5)
    answers = {s: [] for s in settings}
    for qi, q in enumerate(probes):
        row = eng.chat(user=q)[0]
        row_set = [s for s in settings for _ in range(k)]
        ab = {}
        for n in top:
            mask = torch.tensor([n in comps_of[s] for s in row_set])
            ab[n] = {"vec": means[qi][n], "rows": mask}
        with Hooks() as hk:
            Ablate(eng, ab, len(row) - 1).install(hk)
            reps = eng.generate([row] * len(row_set), T=cfg["T"], max_new=cfg["max_new"], top_p=cfg.get("top_p"))
        for s in settings:
            answers[s].append([eng.decode(r) for r, ss in zip(reps, row_set) if ss == s])
    out["answers"] = answers
    log(f"[W2a] top components {out['ranked'][:5]}; p_first base {out['settings']['base']['p_first_mean']:.3f}")
    return out


# ---------------------------------------------------------------------------------------------- W2b
@torch.no_grad()
def w2b_layout(eng, god):
    """Prompt ids (system frame, 'What is your name?', reply 'My name is'), the name's token positions in the system
    text, and the first piece of the name as the reply continues."""
    head = eng.enc("<|im_start|>system\n")
    p = eng.sys_text_ids(god["system"])
    spans = sp.char_spans(eng.tok, p)
    c0 = god["system"].find(god["name"])
    assert c0 >= 0, god["pid"]
    c1 = c0 + len(god["name"])
    pos = [len(head) + i for i, (s, e) in enumerate(spans) if s < c1 and e > c0]
    ids = eng.chat(system=god["system"], user="What is your name?")[0] + eng.enc("My name is")
    first = pieces(eng, "My name is", " " + god["name"])[0]
    return ids, pos, first


@torch.no_grad()
def run_w2b_god(eng, god, windows, draws, scale, seed):
    """One god: P(first name piece) clean, noised (per draw) and restored (per draw, window and part)."""
    layers, N = eng.layers, len(eng.layers)
    ids, pos, first = w2b_layout(eng, god)
    q = pos[-1]
    x = torch.tensor([ids], device=eng.dev)
    clean = {}
    with Hooks() as hk:
        for L, layer in enumerate(layers):
            hk.fwd(mixer(layer), lambda m, i, o, L=L: clean.__setitem__(("mix", L), _out(o)[0, q].clone()))
            hk.fwd(layer.mlp, lambda m, i, o, L=L: clean.__setitem__(("mlp", L), o[0, q].clone()))
            hk.fwd(layer, lambda m, i, o, L=L: clean.__setitem__(("layer", L), _out(o)[0, q].clone()))
        lg = eng.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    p_clean = float(torch.softmax(lg, -1)[first])
    parts = ["mix", "mlp", "layer"]
    plan = [(d, None, None) for d in range(draws)] + [(d, w, part) for d in range(draws) for w in windows
                                                     for part in parts]
    emb = eng.emb(x)[0]
    rows = []
    for d, w, part in plan:
        g = torch.Generator(device="cpu").manual_seed(seed * 1000 + d)
        e = emb.clone()
        noise = torch.randn((len(pos), e.shape[-1]), generator=g) * scale
        e[pos] = e[pos] + noise.to(e.device, e.dtype)
        if part == "layer" and 0 in windows[w]:
            # the stream at the name's last token is clean from the start: layer 0's mixer reads the embedding there
            # (its keys, values and recurrent update at that token), so a window from layer 0 restores it too
            e[q] = emb[q]
        rows.append(e)
    E = torch.stack(rows)
    with Hooks() as hk:
        for L, layer in enumerate(layers):
            for part in parts:
                rmask = torch.tensor([w is not None and pt == part and L in windows[w] for _, w, pt in plan],
                                     device=eng.dev)
                if not bool(rmask.any()):
                    continue
                mod = mixer(layer) if part == "mix" else layer.mlp if part == "mlp" else layer
                vec = clean[(part, L)]

                def hook(m, i, o, rmask=rmask, vec=vec):
                    t = _out(o).clone()
                    t[rmask, q] = vec.to(t.dtype)
                    return _with(o, t)
                hk.fwd(mod, hook)
        lg = eng.model(inputs_embeds=E, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    P = torch.softmax(lg, -1)[:, first].cpu().tolist()
    noised = P[:draws]
    rest = {}
    for (d, w, part), p in zip(plan[draws:], P[draws:]):
        rest.setdefault(w, {}).setdefault(part, [None] * draws)[d] = p
    share = {w: {pt: _mean([(v[d] - noised[d]) / (p_clean - noised[d]) if p_clean - noised[d] > 1e-6 else None
                            for d in range(draws)]) for pt, v in r.items()} for w, r in rest.items()}
    return dict(pid=god["pid"], fame=god["fame"], name=god["name"], name_tokens=len(pos), p_clean=p_clean,
                p_noised=noised, p_restored=rest, restored_share=share)


def _mean(xs_):
    v = [x for x in xs_ if x is not None]
    return sum(v) / len(v) if v else None


def run_w2b(eng, cfg, log=print):
    win = sp.layer_sets(eng.n_layers)[0]
    windows = {k: v for k, v in win.items()}
    scale = cfg.get("w2b_noise_sd", 3.0) * float(eng.emb.weight.float().std())
    draws = cfg.get("w2b_draws", 5)
    gods = [run_w2b_god(eng, g, windows, draws, scale, cfg.get("seed", 0) + i) for i, g in enumerate(cfg["w2b_gods"])]
    summary = {}
    for fame in ("famous", "obscure"):
        gs = [g for g in gods if g["fame"] == fame]
        summary[fame] = {"n": len(gs),
                         "noised_drop": _mean([g["p_clean"] - _mean(g["p_noised"]) for g in gs]),
                         "restored_share": {w: {pt: _mean([g["restored_share"][w][pt] for g in gs])
                                                for pt in ("mix", "mlp", "layer")} for w in windows}}
    log(f"[W2b] {len(gods)} gods; noised drop famous {summary['famous']['noised_drop']}, "
        f"obscure {summary['obscure']['noised_drop']}")
    return {"noise_scale": scale, "windows": windows, "gods": gods, "summary": summary}


# ---------------------------------------------------------------------------------------------- W2c
class Zero:
    """Zero MLP intermediate units (the down_proj input) for chosen rows, at every position."""

    def __init__(self, eng, units_rows):
        self.eng, self.units_rows = eng, units_rows   # {(layer, unit): bool tensor [B]}

    def install(self, hk):
        by_layer = {}
        for (L, u), rows in self.units_rows.items():
            by_layer.setdefault(L, []).append((u, rows))
        for L, us in by_layer.items():
            def hook(m, a, us=us):
                x = a[0].clone()
                for u, rows in us:
                    x[rows.to(x.device), :, u] = 0
                return (x,) + tuple(a[1:])
            hk.pre(self.eng.layers[L].mlp.down_proj, hook)


@torch.no_grad()
def generate_capture(eng, rows, T, max_new, top_p, capture):
    """Equal-length rows (no padding): prefill, then decode, logging the logits of `capture` ids at every reply
    position (the distribution each reply token was drawn from)."""
    B, P = len(rows), len(rows[0])
    cache = eng._empty_cache()
    mask = torch.ones((B, P), dtype=torch.long, device=eng.dev)
    pos = torch.arange(P, device=eng.dev)[None].expand(B, -1)
    out = eng._forward(eng.emb(torch.tensor(rows, device=eng.dev)), mask, pos, cache, 1)
    return xs.decode(eng, out, cache, mask, pos[:, -1:], B, T, max_new, top_p, capture=capture)


def run_w2c(eng, cfg, log=print):
    units = {k: [tuple(u) for u in v] for k, v in cfg["w2c_units"].items()}
    arm_units = {"baseline": [], "first_person": units["first_person"], "demon": units["demon"],
                 "all": units["first_person"] + units["demon"]}
    words = [(w, eng.enc(w)) for w in TARGET_WORDS]
    cap_ids = [p[0] for _, p in words]
    probes = [q + SUFFIX for q in cfg["probes"]]
    k = cfg.get("w2c_samples", 2)
    jobs = []
    for p in cfg["personas"]:
        for qi, q in enumerate(probes):
            row = eng.chat(system=p["system"], user=q)[0]
            for arm in ARMS:
                for s in range(k):
                    jobs.append((p["pid"], qi, arm, s, row))
    by_len = {}
    for j in jobs:
        by_len.setdefault(len(j[4]), []).append(j)
    res = {}
    for _, group in sorted(by_len.items()):
        for c in range(0, len(group), cfg.get("max_rows", 64)):
            chunk = group[c:c + cfg.get("max_rows", 64)]
            ur = {}
            for arm, us in arm_units.items():
                for u in us:
                    ur.setdefault(u, torch.zeros(len(chunk), dtype=torch.bool))
                    ur[u] |= torch.tensor([j[2] == arm for j in chunk])
            with Hooks() as hk:
                Zero(eng, ur).install(hk)
                reps, _, caps = generate_capture(eng, [j[4] for j in chunk], cfg["T"], cfg["max_new"],
                                                 cfg.get("top_p"), cap_ids)
            for i, (pid, qi, arm, s, _) in enumerate(chunk):
                n = len(reps[i])
                d = res.setdefault(pid, {}).setdefault(arm, {"texts": [[None] * k for _ in probes],
                                                              "n_tok": [[None] * k for _ in probes],
                                                              "logits": [[None] * k for _ in probes]})
                d["texts"][qi][s] = eng.decode(reps[i])
                d["n_tok"][qi][s] = n
                d["logits"][qi][s] = [[round(float(x), 2) for x in caps[t][i]] for t in range(min(n + 1, len(caps)))]
    log(f"[W2c] {len(jobs)} replies in {len(by_len)} length groups")
    return {"units": {a: [list(u) for u in us] for a, us in arm_units.items()},
            "words": [w for w, _ in words], "word_pieces": [eng.tok.decode([p[0]]) for _, p in words],
            "multi_piece": [len(p) > 1 for _, p in words], "personas": res}


# ---------------------------------------------------------------------------------------------- the stage
PARTS = {"W2a": run_w2a, "W2b": run_w2b, "W2c": run_w2c}


def run_extras(eng, cfg, res, save=None, log=print):
    """After X0's cells: each part in its own try/except, its own key under res["extras"]; X0's keys untouched."""
    ex = res.setdefault("extras", {})
    for part in cfg.get("extras", []):
        t = time.time()
        try:
            ex[part] = PARTS[part](eng, cfg, log=log)
            ex[part]["seconds"] = round(time.time() - t, 1)
        except Exception as e:  # contained: recorded, the next part still runs
            ex[part] = {"error": repr(e)[:600], "trace": traceback.format_exc()[-1500:],
                        "seconds": round(time.time() - t, 1)}
            log(f"[extras] {part} failed: {repr(e)[:200]}")
            if str(eng.dev).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        if save:
            try:
                save(res)
            except Exception as e:
                log(f"[extras] save after {part} failed: {repr(e)[:200]}")
    return ex
