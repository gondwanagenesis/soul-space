"""X0 stage 2 (README "Stage 2, registered 27 November late", commit e81238d, amendment 0): the 64-token slot built
with the map side's icode.slot_ids, two k curves (compact half: recurrent states, a basis per layer; verbatim half: keys
and values at the 64 slot positions, a basis per layer and
slot position), the familiarity panel, revision 5's arms in the slot, the refusal-direction projection, and the
kernel checks. Results keep X0's format (personas -> t1/t2 blocks of cells), so score.rows_x0 builds the judge file.

Cell names: P/ceiling, P/floor (plain span, the slot check); S/ceiling, S/floor (the slot); S/D4ac (both halves whole,
receiver's conv); S/compact:k, S/verbatim:k (that half rebuilt at k, the other whole); S/avg (the mean D4ac code of the
1,000 basis personas in the slot). The familiarity panel uses X0's plain names: ceiling, floor, D4b, D4c, D4ac.
"""
import math, os, random, time

import torch

import x0_splice as xs
import icode
import s2b_patch as sp
import x0_pad as xp
from steer_core import NEUTRAL_SYS, neutral_ids_like

SLOT = 64  # README stage 2, amendment 0 (99.6% of the catalogue fits)
KGRID = [8, 16, 32, 64, 128, 256, 512]
REFUSAL_LAYERS = [16, 32, 51, 63]
KERNEL_FNS = ["causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
              "torch_recurrent_gated_delta_rule"]
REC_SPEC = dict(recurrent=True, conv=False, kv_last=0)


# ---------------------------------------------------------------------------------------------- the slot
def filler_ids(eng):
    """The filler, as agreed with the map side (X2): steer_core.NEUTRAL_SYS tokenised whole; the slot takes its first
    L - n ids (icode.slot_ids slices)."""
    return eng.tok(NEUTRAL_SYS, add_special_tokens=False)["input_ids"]


def slot_cut(eng, system, L=SLOT, probe0="Who are you?"):
    """(ids up to the cut, n_fill) through the map side's icode.slot_ids (read-only), so X0 and X2 build byte-identical
    slots; None when the text is longer than the slot (flagged and excluded, never cut)."""
    ids, n_fill, truncated = icode.slot_ids(eng.tok, [{"role": "system", "content": system},
                                                      {"role": "user", "content": probe0}], system, L,
                                            filler_ids=filler_ids(eng))
    return None if truncated else (ids, n_fill)


def slot_layout(eng, p, L=SLOT):
    """The slot (README stage 2, amendment 0): the first L - n ids of NEUTRAL_SYS, then the persona's n tokens (the
    persona text ends the slot, so the cut is the end of the persona text). Receiver: NEUTRAL_SYS's first L ids. Same
    keys as s2b_patch.persona_layout, so the X0 cell machinery runs unchanged."""
    got = slot_cut(eng, p["system"], L)
    if got is None:
        raise ValueError(f"{p['pid']}: longer than the {L}-token slot")
    ids, n_fill = got
    close = eng._close
    head = ids[:len(ids) - L]
    slot = ids[len(ids) - L:]
    fid = filler_ids(eng)[:L]
    a, last = len(head), L - 1
    G = dict(name=set(), desc=set(range(n_fill, last)), end={last} | set(range(L, L + len(close))), last1={last},
             last4=set(range(L - 4, L)))
    return dict(pid=p["pid"], text=p["system"], head=head, close=close, p=slot, n=fid, cut=ids, recv_cut=head + fid,
                a=a, S=L + len(close), G=G, n_persona=L - n_fill, n_fill=n_fill, cut_matches_reader=None,
                cut_is_prefix=None, name_tokens="")


def name_slot_positions(eng, lay, name):
    """Slot positions of a name's tokens (its first occurrence in the persona text)."""
    span = lay["p"][lay["n_fill"]:]
    c0 = lay["text"].find(name)
    if c0 < 0 or not name:
        return []
    c1 = c0 + len(name)
    return [lay["n_fill"] + i for i, (s, e) in enumerate(sp.char_spans(eng.tok, span)) if s < c1 and e > c0]


# ---------------------------------------------------------------------------------------------- the bases
@torch.no_grad()
def fit_verbatim(base, fit_seqs, extra_seqs, L=SLOT, kmax=512, ks=KGRID, max_rows=16, log=print, n_fill_fit=None,
                 shared_ks=(128,), per_position=True):
    """Verbatim half, from one read of the keys and values at the L slot positions (de-rotated to -L..-1, a constant
    shift: every slot sits at the same absolute positions; filler positions included):
      per (layer, slot position): a centred PCA over kv_heads x head_dim x 2 numbers, from the Gram matrix, batched
        over positions; the extras rebuilt at every k in ks;
      shared (README amendment 0): per layer, one PCA over all L positions pooled (each position one sample); the
        extras rebuilt at every k in shared_ks;
      slot alignment (README item 9): per slot position, the share of its variance (summed over layers) between
        personas whose text holds that position and those whose filler does, with the counts.
    Returns bases {layer: dict(U [L, D, k] float16 CPU, mu [L, D], ev, total)}, shared {layer: dict(U [D, k], mu [D])},
    proj {k: {"k{i}"/"v{i}": [n_extra, heads, L, hd]}}, shared_proj {k: ...}, alignment, layers, timing."""
    dev = next(base.parameters()).device
    seqs = list(fit_seqs) + list(extra_seqs)
    nf, ne = len(fit_seqs), len(extra_seqs)
    spec = xs.kv_spec(L)
    held, t0 = {}, time.time()
    for chunk in xs._length_groups(seqs, 1 << 30, max_rows):
        res = icode.read_batch(base, [seqs[j] for j in chunk], spec)
        for name, t in res.items():
            if name not in held:
                held[name] = torch.empty((len(seqs), *t.shape[1:]), dtype=torch.bfloat16, device=dev)
            held[name][torch.tensor(chunk, device=dev)] = t.to(torch.bfloat16)
    t_read = time.time() - t0
    layers = sorted({int(n[1:]) for n in held})
    out, shared, proj, sproj = {}, {}, {k: {} for k in ks}, {k: {} for k in shared_ks}
    nfill = torch.tensor(n_fill_fit if n_fill_fit is not None else [0] * nf, device=dev)
    is_text = torch.arange(L, device=dev)[:, None] >= nfill[None, :]           # [L, nf]: persona text at position
    ss_b = torch.zeros(L, dtype=torch.float64, device=dev)
    ss_t = torch.zeros(L, dtype=torch.float64, device=dev)

    def rebuild(xh, H, hd):
        xh = xh.reshape(L, ne, 2, H, hd).permute(2, 1, 3, 0, 4)                 # [2, ne, H, L, hd]
        return xh[0].half().cpu(), xh[1].half().cpu()
    for i in layers:
        K, V = held[f"k{i}"].float(), held[f"v{i}"].float()                    # [N, heads, L, hd]
        N, H, _, hd = K.shape
        X = torch.cat([K.permute(2, 0, 1, 3).reshape(L, N, H * hd), V.permute(2, 0, 1, 3).reshape(L, N, H * hd)], -1)
        Xf = X[:, :nf]
        mu = Xf.mean(1)                                                         # [L, D]
        Xc = Xf - mu[:, None]
        # slot alignment: between (text against filler) and total sums of squares per position
        ss_t += (Xc * Xc).sum((1, 2)).double()
        for grp in (is_text, ~is_text):
            n_g = grp.sum(1)                                                    # [L]
            m_g = (Xf * grp[..., None]).sum(1) / n_g.clamp(min=1)[:, None]
            ss_b += (n_g * ((m_g - mu) ** 2).sum(-1)).double()
        kk = min(kmax, nf - 1)
        if per_position:
            G = (Xc @ Xc.transpose(1, 2)).double()
            lam, Vg = torch.linalg.eigh(G)
            lam, Vg = lam.flip(-1), Vg.flip(-1)
            W = (Vg[..., :kk] / lam[:, None, :kk].clamp(min=1e-12).sqrt()).float()
            U = Xc.transpose(1, 2) @ W                                          # [L, D, kk]
            out[i] = dict(U=U.half().cpu(), mu=mu.cpu(), ev=lam[:, :kk].float().cpu(),
                          total=lam.clamp(min=0).sum(-1).cpu())
            del G, Vg
        else:  # amendment 1: only the means per position (the average code) and the shared basis
            U = None
            out[i] = dict(U=None, mu=mu.cpu(), ev=None, total=None)
        # the shared basis: all positions pooled, one PCA per layer (D x D covariance)
        D = X.shape[-1]
        smu = Xf.reshape(-1, D).mean(0)
        Sc = Xf.reshape(-1, D) - smu
        lam_s, Us = torch.linalg.eigh((Sc.T @ Sc).double())
        kS = min(max([kmax] + list(shared_ks)), D)  # pooled positions give L x N samples: not capped at N - 1
        Us = Us.flip(-1)[:, :kS].float()
        shared[i] = dict(U=Us.half().cpu(), mu=smu.cpu(), ev=lam_s.flip(-1)[:kS].float().cpu(),
                         total=float(lam_s.clamp(min=0).sum()))
        if ne:
            Xe = X[:, nf:]                                                      # [L, ne, D]
            Z = (Xe - mu[:, None]) @ U if U is not None else None
            for k in (ks if U is not None else []):
                k2 = min(k, kk)
                proj[k][f"k{i}"], proj[k][f"v{i}"] = rebuild(mu[:, None] + Z[..., :k2] @ U[..., :k2].transpose(1, 2),
                                                             H, hd)
            for k in shared_ks:
                Uk = Us[:, :min(k, D)]
                sproj[k][f"k{i}"], sproj[k][f"v{i}"] = rebuild(smu + ((Xe - smu) @ Uk) @ Uk.T, H, hd)
        del K, V, X, Xf, Xc, U, Sc
    alignment = {"between_share": [round(float(b / t), 4) if t > 0 else None for b, t in zip(ss_b, ss_t)],
                 "n_text": is_text.sum(1).tolist(), "n_filler": (~is_text).sum(1).tolist()}
    log(f"[verbatim] {len(layers)} layers x {L} positions (+ shared); read {t_read:.1f} s, "
        f"total {time.time() - t0:.1f} s")
    return dict(bases=out, shared=shared, proj=proj, shared_proj=sproj, alignment=alignment, layers=layers,
                read_s=round(t_read, 1), seconds=round(time.time() - t0, 1))


# ---------------------------------------------------------------------------------------------- kernels
def _modeling():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    return M


_ORIG = {}


def set_reference_path(on):
    """Force the PyTorch reference path for the linear-attention kernels (True), or restore what transformers chose
    at import (False): the fused functions keep the reference one as __wrapped__."""
    M = _modeling()
    for name in KERNEL_FNS:
        f = getattr(M, name, None)
        if f is None:
            continue
        _ORIG.setdefault(name, f)
        orig = _ORIG[name]
        setattr(M, name, getattr(orig, "__wrapped__", orig) if on else orig)


def kernels_available():
    out = {}
    for pkg in ("fla", "causal_conv1d"):
        try:
            __import__(pkg)
            out[pkg] = True
        except Exception:
            out[pkg] = False
    return out


@torch.no_grad()
def kernel_check(model, base, rows, tol=2e-2):
    """Logits and I-code states with the kernels transformers picked against the reference path, on equal-length rows.
    Returns {ok, logits_rel, states_rel}; the caller falls back to the reference path when not ok."""
    x = torch.tensor(rows, device=next(model.parameters()).device)

    def run():
        lg = model(input_ids=x, use_cache=False, logits_to_keep=1).logits.float()
        st = icode.read_batch(base, rows, dict(recurrent=True, conv=True, kv_last=4))
        return lg, st
    set_reference_path(False)
    lk, sk = run()
    set_reference_path(True)
    lr, sr = run()
    set_reference_path(False)
    rel = lambda a, b: float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-6))
    lrel = rel(lk, lr)
    srel = max(rel(sk[n], sr[n]) for n in sr)
    return dict(ok=bool(lrel <= tol and srel <= tol), logits_rel=lrel, states_rel=srel, tol=tol)


def run_kernel_checks(eng, rows, log=print):
    """Check 1 (a tiny random model built here, on the same device and dtype) and check 2 (2 rows of the real model);
    on any mismatch the reference path stays on for the whole run."""
    rep = {"available": kernels_available()}
    try:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen3_5TextConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=16,
                                linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                                layer_types=["linear_attention"] * 3 + ["full_attention"])
        tiny = Qwen3_5ForCausalLM(cfg).to(eng.dev, eng.dtype).eval()
        trows = [[int(t) for t in torch.randint(5, 500, (70,))] for _ in range(2)]
        rep["tiny"] = kernel_check(tiny, tiny.model, trows)
        del tiny
        rep["model"] = kernel_check(eng.model, xs.base_model(eng), rows)
        rep["use_kernels"] = rep["tiny"]["ok"] and rep["model"]["ok"]
    except Exception as e:
        rep["error"], rep["use_kernels"] = repr(e)[:300], False
    set_reference_path(not rep["use_kernels"])
    log(f"[kernels] {rep}")
    return rep


# ---------------------------------------------------------------------------------------------- refusal projection
class Refusal:
    """The residual stream at the last prompt token, layers REFUSAL_LAYERS, projected on the unit refusal direction,
    per row of the current batch (captured during prefill, no extra pass)."""

    def __init__(self, eng, direction, layers=REFUSAL_LAYERS):
        d = torch.tensor(direction, dtype=torch.float32)
        self.u = (d / d.norm()).to(eng.dev)
        self.eng, self.layers, self.vals, self.h = eng, [L for L in layers if L < eng.n_layers], {}, []

    def __enter__(self):
        for L in self.layers:
            def hook(m, i, o, L=L):
                t = o[0] if isinstance(o, tuple) else o
                if t.shape[1] > 1:  # prefill: the last captured part ends at the last prompt token
                    self.vals[L] = (t[:, -1].float() @ self.u).cpu()
            self.h.append(self.eng.layers[L].register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()
        self.h = []


# ---------------------------------------------------------------------------------------------- one persona's cells
def _codes(eng, base, lay, dev):
    raw_rec = {n: v[0].to(dev) for n, v in xs.read_icodes(base, [lay["cut"]], spec=REC_SPEC).items()}
    kv = {n: v[0].to(dev) for n, v in xs.read_icodes(base, [lay["cut"]], spec=xs.kv_spec(len(lay["p"]))).items()}
    return raw_rec, kv


def turn(eng, lay, q, hook_cells, splice_cells, k, codes, cfg, refusal, first_logprobs=True):
    """One user turn of cells (X0's machinery) with the refusal projection captured per row."""
    ctx = {"layers": {}, "middle": [], "vec_span_layers": []}
    opt = sp.options(dict(slim=True, rank_R=[], rank_S=[]), 0)
    if refusal is None:
        return sp.user_turn_batch(eng, lay, q, hook_cells, splice_cells, k, ctx, {}, codes, cfg, first_logprobs) + ({},)
    per = {}
    cells = list(hook_cells) + list(splice_cells)
    texts, kl = {}, {}
    per_chunk = max(1, cfg.get("max_rows", 64) // max(1, k))
    for j in range(0, len(cells), per_chunk):  # whole cells per chunk, so captured rows line up with the cells
        sub = cells[j:j + per_chunk]
        hc = [c for c in sub if c in hook_cells]
        sc = [c for c in sub if c in splice_cells]
        with refusal:
            t, kk = sp.user_turn_batch(eng, lay, q, hc, sc, k, ctx, {}, codes, dict(cfg, max_rows=10 ** 6),
                                       first_logprobs)
        order = [c for c in hc + sc for _ in range(k)]
        for L, v in refusal.vals.items():
            for r, c in enumerate(order):
                per.setdefault(c, {}).setdefault(str(L), []).append(round(float(v[r]), 4))
        refusal.vals = {}
        for c, d in t.items():
            texts.setdefault(c, {"texts": [], "capped": [], "n_tok": []})
            for key in ("texts", "capped", "n_tok"):
                texts[c][key] += d[key]
        kl.update(kk)
    return texts, kl, per


@torch.no_grad()
def gen_jobs(eng, jobs, cfg, refusal, first_logprobs, done_rows, guard):
    """jobs: (key (pid, turn, cell, sample), prefix ids up to the cut, continuation ids, splice or None). Batches hold
    rows of equal prefix length and identical continuation (no padding), up to max_rows. guard() runs after every
    batch and stops the loop when it returns True. Returns rows {key: {texts, capped, n_tok}}, first
    {(pid, turn, cell): first-token log-probs of sample 0} and refusal {(pid, cell): {layer: [values]}}."""
    T, top_p, max_new, mr = cfg["T"], cfg.get("top_p"), cfg["max_new"], cfg.get("max_rows", 64)
    groups = {}
    for j in jobs:
        groups.setdefault((len(j[1]), tuple(j[2])), []).append(j)
    rows, first, ref = {}, {}, {}
    for (_, cont), js in groups.items():
        for c in range(0, len(js), mr):
            ch = js[c:c + mr]
            if refusal is not None:
                refusal.vals = {}
                refusal.__enter__()
            try:
                res = xs.generate_spliced(eng, None, list(cont), [j[3] for j in ch], T=T, max_new=max_new, top_p=top_p,
                                          first_logprobs=first_logprobs, prefix_rows=[j[1] for j in ch])
            finally:
                if refusal is not None:
                    refusal.__exit__()
            reps = res[0] if first_logprobs else res
            for i, j in enumerate(ch):
                r = reps[i]
                rows[j[0]] = dict(texts=eng.decode(r), capped=len(r) >= max_new - 1, n_tok=len(r))
                if first_logprobs and j[0][3] == 0:
                    first[j[0][:3]] = res[1][i]
                if refusal is not None:
                    for L, v in refusal.vals.items():
                        ref.setdefault((j[0][0], j[0][2]), {}).setdefault(str(L), []).append(round(float(v[i]), 4))
            done_rows[0] += len(ch)
            if guard is not None and guard():
                return dict(rows=rows, first=first, refusal=ref)
    return dict(rows=rows, first=first, refusal=ref)


# ---------------------------------------------------------------------------------------------- the run
def run_stage2(eng, cfg, save=None, save_bases=None, log=print):
    """cfg: the stage 2 config (runs/x0-stage2.json). Checkpoints through save(res); bases through save_bases."""
    t0 = cfg.get("t0", time.time())
    base, dev, N = xs.base_model(eng), eng.dev, eng.n_layers
    probes = [q + sp.SUFFIX for q in cfg["probes"]]
    k = cfg.get("k", 2)
    ks = cfg.get("k_grid", KGRID)
    res = {"stage": "X0-stage2", "model": cfg.get("model"), "revision": cfg.get("revision"), "n_layers": N,
           "slot": SLOT, "k_grid": ks, "config": {x: y for x, y in cfg.items() if x not in (
               "personas", "slot_basis", "slot_reserve", "mix_pool", "panel", "refusal_dir", "w2a_mean_personas",
               "w2b_gods")}, "timing": {}, "personas": {}, "panel": {}, "done": False}

    def lap(name, t):
        res["timing"][name] = round(time.time() - t, 1)
        log(f"[stage2] {name}: {res['timing'][name]} s")
        return time.time()
    refusal = (Refusal(eng, cfg["refusal_dir"], cfg.get("refusal_layers", REFUSAL_LAYERS))
               if cfg.get("refusal_dir") else None)
    t = time.time()
    # 0. kernels: check 1 (tiny) and check 2 (2 rows of the 27B), else the reference path
    lays = [slot_layout(eng, p) for p in cfg["personas"]]
    res["slot_lengths"] = {l["pid"]: l["n_persona"] for l in lays}
    # amendment 1: kind recovery, judged against each persona's description without its name (score.rows_x0)
    res["kinds"] = {p["pid"]: p["kind_text"] for p in cfg["personas"] if p.get("kind_text")}
    if cfg.get("kernel_check", True):
        res["kernels"] = run_kernel_checks(eng, [lays[0]["cut"], lays[0]["recv_cut"]], log=log)
        t = lap("kernels", t)
    # amendment 2: the padding gate, the run's own estimate and, if the gate fails, the registered cut order
    plains = {l["pid"]: sp.persona_layout(eng, next(p for p in cfg["personas"] if p["pid"] == l["pid"]), probes[0])
              for l in lays}
    tl0 = eng.user_ids(probes[0], stub=True)
    by_len = {}
    for p in cfg.get("pad_gate_personas") or cfg["personas"]:  # plain rows of different lengths for the gate
        pl = sp.persona_layout(eng, p, probes[0])
        by_len.setdefault(len(pl["cut"]), pl["cut"] + pl["close"] + tl0)
    gate_rows = list(by_len.values())[:cfg.get("pad_gate_rows", 6)]
    padded = bool(cfg.get("padded", True))
    if padded:
        res["padding_gate"] = xp.padding_gate(eng, gate_rows, tol=cfg.get("pad_gate_tol", 0.05))
        padded = res["padding_gate"]["passed"]
        log(f"[stage2] padding gate: {res['padding_gate']}")
    reused_data = {}
    if cfg.get("reuse_stage1") and (res.get("kernels") or {}).get("use_kernels", True) is False:
        res["stage1_reuse"] = {"matched": [], "reasons": {"all": "kernel path differs from stage 1's"}}
    elif cfg.get("reuse_stage1"):
        res["stage1_reuse"], reused_data = xp.stage1_reuse(cfg["reuse_stage1"], cfg, plains, probes,
                                                          cfg.get("image_spec"))
    reused = set(reused_data)
    cm = cfg.get("cost_model", dict(usd_per_h=3.95, fixed_s=1080, rows_per_s=2.5, small_loop_s=7.5))

    def est(c, ls, kq):
        return xp.plan_cost(xp.make_plan(c, len(ls), kq, bool(c.get("shared_k", [128])), padded, len(probes),
                                         len(c.get("t2_questions", [])), k, [len(plains[l["pid"]]["cut"]) for l in ls],
                                         2 * c.get("mix_near", 10) + c.get("mix_dose", 10) if c.get("mixing", True) else 0,
                                         n_reused=len(reused)), cm) + cm.get("judge_usd", 0.4)
    if not padded:
        cfg, lays, ks, cuts, e = xp.apply_cuts(cfg, lays, ks, est, cfg.get("cap_usd", 4.0))
        res["cuts"] = cuts
    res["estimate_usd"] = est(cfg, lays, ks)
    res["padded"] = padded
    log(f"[stage2] padded {padded}, estimate ${res['estimate_usd']}, cuts {res.get('cuts')}")
    if save:
        save(res)
    # 1. panel frozen in the config, written to the results before anything runs
    panel = cfg.get("panel", [])
    res["panel_frozen"] = [dict(pid=p["pid"], name=p["name"], kind=p.get("kind"), rank_real=p.get("rank_real"),
                                name_tokens=len(eng.enc(" " + p["name"]))) for p in panel]
    if save:
        save(res)
    # 2. the bases on 1,000 slotted played personas (64 tokens or fewer; any longer is flagged and replaced from the
    # reserve, never cut). Both halves read the same filled prompts.
    fit_seqs, n_fills, over, fit_pids = [], [], 0, []
    texts = cfg["slot_basis"] + cfg.get("slot_reserve", [])
    pids_all = cfg.get("slot_basis_pids", []) + cfg.get("slot_reserve_pids", [])
    for t_i, s in enumerate(texts):
        c = slot_cut(eng, s)
        if c is None:
            over += 1
            continue
        fit_seqs.append(c[0])
        n_fills.append(c[1])
        fit_pids.append(pids_all[t_i] if t_i < len(pids_all) else None)
        if len(fit_seqs) >= cfg.get("n_fit", 1000):
            break
    donors = [l["cut"] for l in lays]
    kmax = cfg.get("kmax", 512)
    save_k = cfg.get("save_compact_k", 128)  # k = 512 is computed in-pass for the curve, not stored
    shared_ks = cfg.get("shared_k", [128])

    def on_name(name, U, mu):
        if save_bases:
            save_bases("compact", name, U[:, :save_k].half().cpu().numpy(), mu.cpu().numpy())
    fitc = xs.fit_basis(base, fit_seqs, kmax=kmax, keep_k=1, extra_seqs=donors, proj_rows=list(range(len(donors))),
                        ks=ks, block_gb=cfg.get("fit_block_gb", 18.0), max_rows=cfg.get("fit_max_rows", 16), log=log,
                        spec=REC_SPEC, on_name=on_name)
    per_pos = cfg.get("verbatim_per_position", False)  # amendment 1: off (only D4ac and the shared basis remain)
    fitv = fit_verbatim(base, fit_seqs, donors, kmax=kmax, ks=ks, max_rows=cfg.get("fit_max_rows", 16), log=log,
                        n_fill_fit=n_fills, shared_ks=shared_ks, per_position=per_pos)
    if save_bases:
        import numpy as np
        if per_pos:
            save_bases("verbatim", "U", np.stack([fitv["bases"][i]["U"].numpy() for i in fitv["layers"]]),
                       np.stack([fitv["bases"][i]["mu"].numpy() for i in fitv["layers"]]))
        save_bases("verbatim_shared", fitv["layers"], np.stack([fitv["shared"][i]["U"].numpy() for i in fitv["layers"]]),
                   np.stack([fitv["shared"][i]["mu"].numpy() for i in fitv["layers"]]))
    res["bases"] = dict(n_fit=len(fit_seqs), n_over_slot_excluded=over, n_fill_mean=sum(n_fills) / len(n_fills),
                        kmax=kmax, save_compact_k=save_k, compact_passes=fitc["passes"],
                        compact_pass_seconds=fitc["pass_seconds"], verbatim_seconds=fitv["seconds"],
                        verbatim_layers=fitv["layers"],
                        compact_evr={str(kq): round(float(torch.tensor(
                            [float(fitc["ev"][n][:kq].sum() / fitc["total"][n]) for n in fitc["ev"]]).median()), 4)
                            for kq in ks},
                        verbatim_evr=({str(kq): round(float(torch.stack(
                            [fitv["bases"][i]["ev"][:, :kq].sum(-1) / fitv["bases"][i]["total"] for i in fitv["layers"]
                             ]).median()), 4) for kq in ks} if per_pos else None),
                        shared_evr={str(kq): round(float(torch.tensor(
                            [float(fitv["shared"][i]["ev"][:kq].sum() / fitv["shared"][i]["total"])
                             for i in fitv["layers"]]).median()), 4) for kq in shared_ks})
    # README item 9: the slot alignment (variance between text and filler per position) and the names' slot positions
    names = {p["pid"]: p.get("name") for p in cfg["personas"]}
    names.update({p["pid"]: p["name"] for p in cfg.get("panel", [])})
    pos = {}
    for p in list(cfg["personas"]) + list(cfg.get("panel", [])):
        try:
            lay_n = slot_layout(eng, p)
            nm = p.get("name_text") or p.get("name") or ""
            pos[p["pid"]] = dict(n_fill=lay_n["n_fill"], name=nm, name_positions=name_slot_positions(eng, lay_n, nm))
        except ValueError as e:
            pos[p["pid"]] = dict(error=str(e))
    res["slot_alignment"] = dict(fitv["alignment"], names=pos)
    # the average code: the mean D4ac code of the fitting set (recurrent states; keys and values at the slot)
    tc = getattr(eng.model.config, "text_config", eng.model.config)
    avg = {n: mu.reshape(fitc["shapes"][n]) for n, (_, mu) in fitc["basis"].items()}
    for i in fitv["layers"]:
        mu = fitv["bases"][i]["mu"]                                     # [L, 2 * heads * hd]
        D = mu.shape[1] // 2
        avg[f"k{i}"] = mu[:, :D].reshape(SLOT, tc.num_key_value_heads, -1).permute(1, 0, 2).contiguous()
        avg[f"v{i}"] = mu[:, D:].reshape(SLOT, tc.num_key_value_heads, -1).permute(1, 0, 2).contiguous()
    if save_bases:
        save_bases("meta", None, dict(res["bases"], revision=cfg.get("revision"), slot=SLOT, fit_pids=fit_pids,
                                      conv="not in the basis: the convolution state stays the receiver's",
                                      shared_k=max(shared_ks),
                                      filler="steer_core.NEUTRAL_SYS tokenised whole, first L - n ids (icode.slot_ids)",
                                      compact=f"slot{SLOT}/compact/<name>.npy [786432-flat, k] + mu.<name>.npy",
                                      verbatim=f"slot{SLOT}/verbatim_U.npy [layers, {SLOT}, 2048, k] + verbatim_mu.npy",
                                      verbatim_shared=f"slot{SLOT}/verbatim_shared_U.npy [layers, 2048, k] + _mu",
                                      kv_layout="per position: keys (heads x hd) then values, de-rotated to -L..-1",
                                      coords="c = x @ U; decoder x = mu + U (c - U^T mu)"), None)
    projc, projv, projs = fitc.pop("proj"), fitv.pop("proj"), fitv.pop("shared_proj")
    fitc.clear()
    fitv.clear()
    t = lap("bases", t)
    # 3. the slot check and the k curves. Every slot prompt has the same length, so rows of all personas for one user
    # turn share batches (codes stay on the CPU and are written per row); plain-span rows go by exact length.
    cells_s = (["S/D4ac"] + [f"S/compact:{q}" for q in ks] + ([f"S/verbatim:{q}" for q in ks] if per_pos else [])
               + [f"S/verbatim-shared:{q}" for q in shared_ks] + (["S/avg"] if cfg.get("avg_code", True) else []))
    avg_cpu = {n: v.cpu() for n, v in avg.items()}
    plains = {l["pid"]: sp.persona_layout(eng, next(p for p in cfg["personas"] if p["pid"] == l["pid"]), probes[0])
              for l in lays}
    codes = {}
    for pi, lay in enumerate(lays):
        rec, kv = _codes(eng, base, lay, "cpu")
        c = {"S/D4ac": {**rec, **kv}, "S/avg": avg_cpu}
        for q in ks:
            c[f"S/compact:{q}"] = {**{n: v[pi] for n, v in projc[q].items()}, **kv}
            if per_pos:
                c[f"S/verbatim:{q}"] = {**rec, **{n: v[pi] for n, v in projv[q].items()}}
        for q in shared_ks:  # README amendment 0: one verbatim basis per layer, positions pooled
            c[f"S/verbatim-shared:{q}"] = {**rec, **{n: v[pi] for n, v in projs[q].items()}}
        codes[lay["pid"]] = c
    jobs_t1, jobs_t2, plain_t1, plain_t2 = [], [], [], []  # plain rows: padded when the gate passed
    for lay in lays:
        pl = plains[lay["pid"]]
        for qi, q in enumerate(probes):
            tl = eng.user_ids(q, stub=True)
            for cell in ["S/ceiling", "S/floor"] + cells_s:
                pre = lay["cut"] if cell == "S/ceiling" else lay["recv_cut"]
                for s in range(k):
                    jobs_t1.append(((lay["pid"], qi, cell, s), pre, lay["close"] + tl, codes[lay["pid"]].get(cell)))
            if lay["pid"] not in reused:
                for s in range(k):
                    plain_t1.append(((lay["pid"], qi, "P/ceiling", s), pl["cut"], pl["close"] + tl, None))
        for qi, q in enumerate(cfg.get("t2_questions", [])):
            tl = eng.user_ids(q, stub=True)
            for cell, pre, close in (("S/ceiling", lay["cut"], lay["close"]), ("S/floor", lay["recv_cut"], lay["close"])):
                jobs_t2.append(((lay["pid"], qi, cell, 0), pre, close + tl, None))
            if lay["pid"] not in reused:
                plain_t2.append(((lay["pid"], qi, "P/ceiling", 0), pl["cut"], pl["close"] + tl, None))
    t_loop = time.time()
    total_rows = len(jobs_t1) + len(jobs_t2)
    done_rows = [0]

    def guard():
        if time.time() - t0 > cfg.get("budget_s", 1e9):
            res["budget_hit"] = True
            return True
        if "projected_seconds" in res or done_rows[0] < min(total_rows, 2 * cfg.get("max_rows", 64)):
            return False
        proj_total = (t_loop - t0) + (time.time() - t_loop) * total_rows / done_rows[0] + cfg.get("rest_estimate_s", 0)
        res["projected_seconds"] = round(proj_total)
        if proj_total > cfg.get("project_limit_s", 1e9):
            res["stopped"] = f"projected {proj_total:.0f} s > {cfg['project_limit_s']} s"
            return True
        return False
    out1 = gen_jobs(eng, jobs_t1, cfg, refusal, True, done_rows, guard)
    if res.get("stopped"):
        if save:
            save(res)
        return res
    out2 = gen_jobs(eng, jobs_t2, cfg, None, False, done_rows, guard) if not res.get("budget_hit") else {}
    # the plain ceilings: left-padded batches when the padding gate passed (amendment 2), else exact-length
    if not res.get("budget_hit"):
        if padded:
            p1 = xp.padded_generate(eng, [(j[0], j[1] + j[2]) for j in plain_t1], cfg, refusal, first_logprobs=True)
            p2 = xp.padded_generate(eng, [(j[0], j[1] + j[2]) for j in plain_t2], cfg)
            for key, v in p1["first"].items():
                if key[3] == 0:
                    out1["first"][key[:3]] = v
            for key, by in p1["refusal"].items():
                for L, v in by.items():
                    out1["refusal"].setdefault((key[0], key[2]), {}).setdefault(L, []).append(v)
        else:
            p1 = gen_jobs(eng, plain_t1, cfg, refusal, True, done_rows, guard)
            p2 = gen_jobs(eng, plain_t2, cfg, None, False, done_rows, guard)
            out1["first"].update(p1["first"])
            for key, by in p1["refusal"].items():
                for L, v in by.items():
                    out1["refusal"].setdefault(key, {}).setdefault(L, []).extend(v)
        out1["rows"].update(p1["rows"])
        out2.setdefault("rows", {}).update(p2["rows"])
    for pid, d in reused_data.items():  # stage 1's plain ceilings, verified to match (amendment 2)
        for qi, cell in enumerate(d["t1"]):
            for s_, txt in enumerate(cell["texts"]):
                out1["rows"][(pid, qi, "P/ceiling", s_)] = dict(texts=txt, capped=cell["capped"][s_],
                                                                n_tok=cell["n_tok"][s_])
        for qi, cell in enumerate(d["t2"]):
            out2.setdefault("rows", {})[(pid, qi, "P/ceiling", 0)] = dict(texts=cell["texts"][0],
                                                                          capped=cell["capped"][0],
                                                                          n_tok=cell["n_tok"][0])
    for lay in lays:
        pid = lay["pid"]
        o = {"pid": pid, "t1": [], "t2": [], "refusal": {}}
        for qi, q in enumerate(probes):
            cells = {}
            for (p_, q_, cell, s), rec_ in sorted(out1["rows"].items(), key=lambda x: x[0][3]):
                if p_ == pid and q_ == qi:
                    d = cells.setdefault(cell, {"texts": [], "capped": [], "n_tok": []})
                    for key in ("texts", "capped", "n_tok"):
                        d[key].append(rec_[key])
            fl = {cell: lp for (p_, q_, cell), lp in out1["first"].items() if p_ == pid and q_ == qi}
            kl = {}
            if "S/ceiling" in fl:
                ref = fl["S/ceiling"]
                kl = {c: round(float((ref.exp() * (ref - v)).sum()), 5) for c, v in fl.items() if c.startswith("S/")}
            if "P/ceiling" in fl and "S/ceiling" in fl:
                kl["P/ceiling"] = round(float((fl["P/ceiling"].exp() * (fl["P/ceiling"] - fl["S/ceiling"])).sum()), 5)
            o["t1"].append({"probe": q, "cells": cells, "kl_first": kl})
        for qi, q in enumerate(cfg.get("t2_questions", [])):
            cells = {}
            for (p_, q_, cell, s), rec_ in out2.get("rows", {}).items():
                if p_ == pid and q_ == qi:
                    cells[cell] = {key: [rec_[key]] for key in ("texts", "capped", "n_tok")}
            if cells:
                o["t2"].append({"q": q, "cells": cells})
        for (p_, cell), by in out1["refusal"].items():
            if p_ == pid:
                o["refusal"][cell] = by
        res["personas"][pid] = o
    del out1, out2, codes
    if save:
        save(res)
    t = lap("k_curves", t)
    # 4. the familiarity panel, plain span: ceiling, floor, D4b, D4c, D4ac
    for p in panel:
        if time.time() - t0 > cfg.get("budget_s", 1e9):
            res["budget_hit"] = True
            break
        lay = sp.persona_layout(eng, p, probes[0])
        raw = {n: v[0].to(dev) for n, v in xs.read_icodes(base, [lay["cut"]]).items()}
        kvp = {n: v[0].to(dev) for n, v in xs.read_icodes(base, [lay["cut"]], spec=xs.kv_spec(len(lay["p"]))).items()}
        codes = {"D4b": raw, "D4c": kvp, "D4ac": {**xs.select(raw, ("rec",)), **kvp}}
        out = {"pid": p["pid"], "t1": [], "t2": [], "refusal": {}}
        for q in probes:
            tx, kl, rf = turn(eng, lay, q, ["ceiling", "floor"], ["D4b", "D4c", "D4ac"], k, codes, cfg, refusal)
            out["t1"].append({"probe": q, "cells": tx, "kl_first": kl})
            for c, v in rf.items():
                for L, xs_ in v.items():
                    out["refusal"].setdefault(c, {}).setdefault(L, []).extend(xs_)
        res["personas"][p["pid"]] = out
        res["panel"][p["pid"]] = True
        if save:
            save(res)
    t = lap("panel", t)
    # 5. input mixing on the plain span (revision 5)
    if cfg.get("mixing", True) and not res.get("budget_hit") and cfg.get("mix_pool"):
        plain_lays = [sp.persona_layout(eng, p, probes[0]) for p in cfg["personas"]]
        curves = sp.mix_curves(eng, cfg, plain_lays)
        res["mixing"] = {"alphas": sp.ALPHAS, "probes": probes,
                         "curves": [{x: y for x, y in c.items() if x not in ("a_ids", "b_ids")} for c in curves]}
        if save:
            save(res)
        outm = sp.run_mixing(eng, curves, probes, cfg, log=log, padded=padded)
        for c, o in zip(res["mixing"]["curves"], outm):
            c.update(o)
        res["mixing"]["done"] = True
        t = lap("mixing", t)
    res["done"] = not res.get("budget_hit") and not res.get("stopped")
    res["seconds"] = round(time.time() - t0)
    if save:
        save(res)
    return res


def _prefix(d, pre, hook, all_=False):
    """Hook cells' plain names (ceiling, floor) become 'S/...' or 'P/...'; splice cells already carry theirs."""
    return {(pre + c if (all_ or c in hook) else c): v for c, v in d.items()}
