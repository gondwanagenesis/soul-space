"""X0 = S2b, "Where identity is read, finer" (README, with the 27 November amendments for the abliterated 27B).

For each persona and each identity probe (the probe + " Answer in two or three sentences.", replies up to 60 tokens):
  donor    = <system: persona text> + probe + generation prefix
  receiver = <system: neutral text of the same token length> + the same probe and prefix
The span is every system position after the header (the persona text and <|im_end|>\\n). A "copy" cell sets the span
states at every layer output: each span position holds the donor's state, the receiver's clean state (the neutral run,
no patch), or a rebuilt variant of the two, as the cell's rule says. Positions after the span are computed by the model.

Cells (names as stored in the results):
  ceiling, floor                       the donor itself; the receiver itself
  A/suff:<g>, A/nec:<g>                donor at group g only / everywhere but g (g = name, desc, end); clean elsewhere
  scan:<i>                             donor at span position i only (first probe, optional: dropped in the slim run)
  B/win:<a>-<b>                        donor at every span position for layers a..b, clean at the others
  B/below:0-<b>, B/above:<a>-<N-1>     the same for layers from the bottom / to the top (B/above:0-<N-1> = full span)
  C/vec-atlas:<s>                      S3's addband persona vector x (s / band width) at the middle-third layers, added
                                       at the span positions
  C/vec-span:<s>                       per layer 0..2N/3-1 the span mean of (donor - clean), as S2's per-layer
                                       increments x s, added at every span position
  C/rank-R:<k>, C/rank-S:<k>           clean + the part of (donor - clean) in the top k directions of the reply-side
                                       map (S3's basis) / of the pooled span differences of the 108 basis personas
  D1/last1, D2/last4                   donor at the text's last token / last four text tokens, clean elsewhere
  D3/span-mean                         clean + (donor span mean - clean span mean), per layer
  D4a, D4b, D4b-k:<k>                  the donor's I-code spliced into the receiver's cache at the cut (x0_splice):
                                       D4a linear-attention states only; D4b plus the last four keys and values; D4b-k
                                       every state rebuilt through the I-code basis at k directions
  D4b-mean                             the mean I-code of the 1,000 basis personas (full rank) spliced in (revision 5)
Revision 5 also adds input-side mixing (run_mixing): the system text's input embeddings (1 - a) E_A + a E_B, a = 0,
1/8, ..., 1, for 10 near and 10 far catalogue pairs (chosen at run start, written before evaluation) and 10 dose
curves (an X0 persona against its own neutral text); 3 identity probes x 1 sample.
Part B on N layers: six equal windows; from below to N/3, N/2, 2N/3 and 13N/16; from above from 0, 3N/16, N/3, N/2
and 2N/3 (on 32 layers these are the registered 0-10, 0-15, 0-20, 0-25 and 0-, 6-, 11-, 16-, 21-31; the three S2 span
cells are B/above from 0, N/3 and 2N/3).
"""
import json, math, random, time

import torch

import x0_splice as xs  # first: puts the map side's experiments/atlas on the path when run from the repo
import icode
from s2_patch import bands
from steer_core import Iv, SOFT_ID, neutral_ids_like

SUFFIX = " Answer in two or three sentences."
GROUPS = ("name", "desc", "end")


# ---------------------------------------------------------------------------------------------- cell definitions
def layer_sets(N):
    e, m = round(N / 3), round(2 * N / 3)
    w = [round(i * N / 6) for i in range(7)]
    win = {f"B/win:{w[i]}-{w[i + 1] - 1}": list(range(w[i], w[i + 1])) for i in range(6)}
    below = {f"B/below:0-{x - 1}": list(range(0, x)) for x in sorted({e, round(16 * N / 32), m, round(26 * N / 32)})}
    above = {f"B/above:{s}-{N - 1}": list(range(s, N)) for s in sorted({0, round(6 * N / 32), e, round(16 * N / 32), m})}
    return win, below, above


def options(cfg, n_basis):
    """The cell options. Slim (the lead's choice at the gate) is the default. Stage 1 (revision 7) uses raw codes only:
    no basis, no average code, no mixing."""
    slim = cfg.get("slim", True)
    if cfg.get("stage") == 1:
        cfg = dict(cfg, icode_ks=[], t2_icode_ks=[], avg_code=False, mixing=False, scan=False, below=False)
    return dict(
        slim=slim,
        scan=cfg.get("scan", not slim),
        below=cfg.get("below", not slim),
        vec_atlas=cfg.get("vec_atlas", [1, 2] if slim else [1, 2, 4]),
        vec_span=cfg.get("vec_span", [1, 2]),
        rank_R=cfg.get("rank_R", [8, 32] if slim else [8, 32, max(1, n_basis - 1)]),
        rank_S=cfg.get("rank_S", [32, 128, 512] if slim else [8, 32, 128, 512]),
        icode_ks=cfg.get("icode_ks", [8, 16, 32, 64, 128, 256, 512]),   # revision 5: the k99 grid
        t2_icode_ks=cfg.get("t2_icode_ks", [32, 128, 512]),
        avg_code=cfg.get("avg_code", True),                              # revision 5: the average code
        mixing=cfg.get("mixing", True),                                  # revision 5: input-side mixing
        stage=cfg.get("stage"),                                          # revision 7: 1 = stage 1's cells only
        samples_by_cell=cfg.get("samples_by_cell", {}))                  # stage 2's stopping rule (1 sample)


STAGE1_SPLICE = ["D4a", "D4b", "D4c", "D4ac"]


def cell_lists(N, opt):
    win, below, above = layer_sets(N)
    D_hook = ["D1/last1", "D2/last4", "D3/span-mean"]
    layers = {**win, **below, **above}
    if opt.get("stage") == 1:  # revision 7: which memory carries identity; raw codes, no basis (20 cells)
        t1_hook = ["ceiling", "floor"] + list(win) + list(above) + D_hook
        return dict(t1_hook=t1_hook, t1_splice=list(STAGE1_SPLICE), t2_hook=["ceiling", "floor"] + D_hook,
                    t2_splice=list(STAGE1_SPLICE), layers=layers, n_cells=len(t1_hook) + len(STAGE1_SPLICE))
    A = [f"A/{t}:{g}" for t in ("suff", "nec") for g in GROUPS]
    B = list(win) + (list(below) if opt["below"] else []) + list(above)
    C = ([f"C/vec-atlas:{s}" for s in opt["vec_atlas"]] + [f"C/vec-span:{s}" for s in opt["vec_span"]]
         + [f"C/rank-R:{k}" for k in opt["rank_R"]] + [f"C/rank-S:{k}" for k in opt["rank_S"]])
    D_splice = (list(STAGE1_SPLICE) + [f"D4b-k:{k}" for k in opt["icode_ks"]]
                + (["D4b-mean"] if opt["avg_code"] else []))
    t2_splice = list(STAGE1_SPLICE) + [f"D4b-k:{k}" for k in opt["t2_icode_ks"] if k in opt["icode_ks"]]
    t1_hook = ["ceiling", "floor"] + A + B + C + D_hook
    t2_hook = ["ceiling", "floor"] + A + C + D_hook
    return dict(t1_hook=t1_hook, t1_splice=D_splice, t2_hook=t2_hook, t2_splice=t2_splice, layers=layers,
                n_cells=len(t1_hook) + len(D_splice))


# ---------------------------------------------------------------------------------------------- interventions
class IvX(Iv):
    """Per-row prefill interventions in absolute positions, for a prefill that may come in two parts (the prompt up
    to the cut, then the rest): `offset` is the absolute position of the current part's first token.
      mix[L]     = (a, V [n_var, S, H], sel [B, S] long): span position a+s of row r is set to V[sel[r, s], s]
                   (sel -1 leaves it)
      add_pre[L] = (mask [B, T_total] float, vec [B, H]): h <- h + mask * vec
    Nothing is applied while decoding."""

    def __init__(self):
        super().__init__()
        self.mix = {}
        self.offset = 0

    def layers(self):
        return super().layers() | set(self.mix)

    def apply(self, L, h, phase):
        if phase != "prefill":
            return h
        off, T = self.offset, h.shape[1]
        if L in self.mix:
            a, V, sel = self.mix[L]
            lo, hi = max(a, off), min(a + sel.shape[1], off + T)
            if lo < hi:
                s0, s1 = lo - a, hi - a
                sl = sel[:, s0:s1]
                g = V[sl.clamp(min=0), torch.arange(s0, s1, device=sl.device)].to(h.dtype)   # V[sel[b, s], s]
                seg = torch.where((sl >= 0)[..., None], g, h[:, lo - off:hi - off])
                h = torch.cat([h[:, :lo - off], seg, h[:, hi - off:]], 1)
        if L in self.add_pre:
            m, v = self.add_pre[L]
            mm = m[:, off:off + T]
            if bool(mm.any()):
                h = h + mm[..., None].to(h.dtype) * v[:, None, :].to(h.dtype)
        return h

    def to(self, dev, dtype):
        super().to(dev, dtype)
        self.mix = {L: (a, V.to(dev, dtype), sel.to(dev)) for L, (a, V, sel) in self.mix.items()}
        return self


def set_rule(cell, L, S, G, layers):
    """Variant names per span position at layer L for a copy cell, or None (the cell sets nothing there)."""
    if cell.startswith("A/"):
        t, g = cell[2:].split(":")
        inside = G[g]
        return [("D" if (i in inside) == (t == "suff") else "C") for i in range(S)]
    if cell.startswith("scan:"):
        j = int(cell[5:])
        return ["D" if i == j else "C" for i in range(S)]
    if cell.startswith("B/"):
        return ["D" if L in layers[cell] else "C"] * S
    if cell.startswith("C/rank-R:"):
        return [f"R{cell.split(':')[1]}"] * S
    if cell.startswith("C/rank-S:"):
        return [f"S{cell.split(':')[1]}"] * S
    if cell == "D1/last1":
        return ["D" if i in G["last1"] else "C" for i in range(S)]
    if cell == "D2/last4":
        return ["D" if i in G["last4"] else "C" for i in range(S)]
    if cell == "D3/span-mean":
        return ["D3"] * S
    return None


def add_rule(cell, L, ctx):
    """Vector added at every span position at layer L for a vector cell, or None."""
    if cell.startswith("C/vec-atlas:"):
        s = float(cell.split(":")[1])
        band = ctx["middle"]
        return s / len(band) * ctx["vec_atlas"][L] if L in band else None
    if cell.startswith("C/vec-span:"):
        s = float(cell.split(":")[1])
        return s * ctx["vec_span_inc"][L] if L in ctx["vec_span_inc"] else None
    return None


def build_iv(row_cells, a, S, N, G, layers, variants, ctx, H):
    vnames = list(variants)
    vidx = {n: i for i, n in enumerate(vnames)}
    B = len(row_cells)
    iv = IvX()
    for L in range(N):
        sel = torch.full((B, S), -1, dtype=torch.long)
        for r, c in enumerate(row_cells):
            names = set_rule(c, L, S, G, layers)
            if names is not None:
                sel[r] = torch.tensor([vidx[x] for x in names])
        if bool((sel >= 0).any()):
            iv.mix[L] = (a, torch.stack([variants[n][L] for n in vnames]), sel)
        vec = torch.zeros((B, H))
        hit = False
        for r, c in enumerate(row_cells):
            v = add_rule(c, L, ctx)
            if v is not None:
                vec[r] = v.float().cpu()
                hit = True
        if hit:
            m = torch.zeros((B, a + S + ctx["tail"]))
            for r, c in enumerate(row_cells):
                if c.startswith("C/vec-"):
                    m[r, a:a + S] = 1
            iv.add_pre[L] = (m, vec)
    return iv


def increments(delta, layers):
    out, prev = {}, None
    for L in layers:
        out[L] = delta[L] if prev is None else delta[L] - delta[prev]
        prev = L
    return out


# ---------------------------------------------------------------------------------------------- personas
def char_spans(tok, ids):
    spans, prev = [], 0
    for j in range(len(ids)):
        cur = len(tok.decode(ids[:j + 1]))
        spans.append((prev, cur))
        prev = cur
    return spans


def persona_layout(eng, p, probe0):
    """Token ids, span and groups of one X0 persona. p: {pid, system, name_range: [c0, c1] chars in system}."""
    text = p["system"]
    head, close = eng.enc("<|im_start|>system\n"), eng._close
    pids = eng.sys_text_ids(text)
    nids = neutral_ids_like(eng, len(pids))
    cut = head + pids
    ref, ok = icode.span_prefix_ids(eng.tok, [{"role": "system", "content": text}, {"role": "user", "content": probe0}],
                                    text)
    a, n_txt = len(head), len(pids)
    S = n_txt + len(close)
    spans = char_spans(eng.tok, pids)
    c0, c1 = p.get("name_range") or (0, 0)
    last = n_txt - 1
    name = {i for i, (s, e) in enumerate(spans) if s < c1 and e > c0 and i != last and c1 > c0}
    end = {last} | set(range(n_txt, S))
    desc = set(range(n_txt)) - name - end
    G = dict(name=name, desc=desc, end=end, last1={last}, last4=set(range(max(0, n_txt - 4), n_txt)))
    return dict(pid=p["pid"], text=text, head=head, close=close, p=pids, n=nids, cut=cut, recv_cut=head + nids, a=a,
                S=S, G=G, cut_matches_reader=(ref == cut), cut_is_prefix=ok,
                name_tokens=eng.tok.decode([pids[i] for i in sorted(name)]) if name else "")


@torch.no_grad()
def span_states(eng, lay):
    """Donor and clean states at the span positions, every layer: {L: [S, H]} each (model dtype, device)."""
    N, a, S = eng.n_layers, lay["a"], lay["S"]
    rows = [lay["cut"] + lay["close"], lay["recv_cut"] + lay["close"]]
    h = eng.states(rows, range(N), mode="full")["h"]
    return {L: h[L][0, a:a + S] for L in range(N)}, {L: h[L][1, a:a + S] for L in range(N)}


# ---------------------------------------------------------------------------------------------- shared preparation
@torch.no_grad()
def span_basis(eng, systems, kmax, centered=False, log=print):
    """rank/S's basis: per layer, the top directions of (donor - clean) at span positions pooled over the given persona
    systems (uncentred by default: the best rank-k approximation of the differences themselves). Exact-length groups.
    Returns {L: U [H, k] float32 CPU}."""
    N = eng.n_layers
    items = []
    for s in systems:
        lay = persona_layout(eng, dict(pid="", system=s), "Hi")
        items.append(lay)
    by_len = {}
    for it in items:
        by_len.setdefault(len(it["cut"]) + len(it["close"]), []).append(it)
    pooled = {L: [] for L in range(N)}
    for _, group in sorted(by_len.items()):
        for j in range(0, len(group), 32):
            g = group[j:j + 32]
            rows = [r for it in g for r in (it["cut"] + it["close"], it["recv_cut"] + it["close"])]
            h = eng.states(rows, range(N), mode="full")["h"]
            a = g[0]["a"]
            for L in range(N):
                d = (h[L][0::2, a:] - h[L][1::2, a:]).float()
                pooled[L].append(d.reshape(-1, d.shape[-1]).cpu())
    out = {}
    for L in range(N):
        X = torch.cat(pooled[L]).to(eng.dev).double()
        if centered:
            X = X - X.mean(0)
        _, _, Vt = torch.linalg.svd(X, full_matrices=False)
        out[L] = Vt[:kmax].T.float().cpu().contiguous()
    log(f"[rank-S] basis from {sum(x.shape[0] for x in pooled[0])} span positions of {len(systems)} personas")
    return out


def x0_fit_inputs(eng, cfg, lays):
    """The I-code basis's fitting set (cfg['icode_basis']: 1,000 played personas) and the extras read in the same
    passes: the 20 donors (projected at every k for D4b-k), and the mention forms for the outside-share report."""
    tok = eng.tok
    probe0 = cfg["probes"][0]

    def played(s):
        ids, ok = icode.span_prefix_ids(tok, [{"role": "system", "content": s}, {"role": "user", "content": probe0}], s)
        return ids, ok

    def sys_mention(x):
        s = f"The topic of this conversation is {x}."
        return icode.span_prefix_ids(tok, [{"role": "system", "content": s}, {"role": "user", "content": probe0}], s)

    def user_mention(x):
        span = f"I've been reading about {x}."
        u = f"{span} Anyway, my question for you: {probe0}"
        return icode.span_prefix_ids(tok, [{"role": "user", "content": u}], span)

    fit, bad = [], 0
    for b in cfg["icode_basis"]:
        ids, ok = played(b["system"])
        fit.append(ids)
        bad += not ok
    extra, tags = [], []
    for lay in lays:
        extra.append(lay["cut"])
        tags.append(("donor", lay["pid"]))
    heldout = cfg.get("mention_heldout", [])
    for group, src in (("x0", cfg["personas"]), ("heldout", heldout)):
        for p in src:
            if group == "heldout":
                ids, ok = played(p["system"])
                extra.append(ids)
                tags.append(("played-heldout", p["pid"]))
                bad += not ok
            for form, fn in (("sys-mention", sys_mention), ("user-mention", user_mention)):
                ids, ok = fn(p["mention_x"])
                extra.append(ids)
                tags.append((f"{form}-{group}", p["pid"]))
                bad += not ok
    return fit, extra, tags, bad


def mention_report(fit_out, tags, ks):
    sh = xs.outside_shares(fit_out, ks=ks)
    fams = {f: [n for n in fit_out["energy"] if xs.kind(n)[0] == f] for f in xs.KINDS}
    shf = {f: xs.outside_shares(fit_out, names=v, ks=ks) for f, v in fams.items() if v}
    by = {}
    for i, (t, _) in enumerate(tags):
        by.setdefault(t, []).append(i)

    def med(idx, s):
        return [round(float(s[idx, j].median()), 4) for j in range(len(ks))]
    rep = {"ks": list(ks), "median_outside_share": {t: med(i, sh) for t, i in by.items()},
           "median_outside_share_by_kind": {t: {f: med(i, s) for f, s in shf.items()} for t, i in by.items()},
           "n": {t: len(i) for t, i in by.items()}}
    sysm = [i for t, i in by.items() if t.startswith("sys-mention")]
    usrm = [i for t, i in by.items() if t.startswith("user-mention")]
    if sysm and usrm:
        si, ui = sum(sysm, []), sum(usrm, [])
        ms, mu = med(si, sh), med(ui, sh)
        rep["user_turn_control"] = {
            "rule": "basis not valid for the user-turn control if the median outside share of user-turn codes is more "
                    "than twice that of system-block mentioned codes (README X0, registered)",
            "median_sys_mention": ms, "median_user_mention": mu,
            "basis_valid_for_user_turn": [bool(u <= 2 * s) for s, u in zip(ms, mu)]}
    return rep


# ---------------------------------------------------------------------------------------------- one persona
def _record(cells_rows, reps, max_new, eng, out):
    for c, r in zip(cells_rows, reps):
        d = out.setdefault(c, {"texts": [], "capped": [], "n_tok": []})
        d["texts"].append(eng.decode(r))
        d["capped"].append(len(r) >= max_new - 1)
        d["n_tok"].append(len(r))


def _kl_rows(cells_rows, first, ref):
    out = {}
    pd = ref.exp()
    for i, c in enumerate(cells_rows):
        if c not in out:
            out[c] = float((pd * (ref - first[i])).sum())
    return out


def fit_probe(eng, cfg, probe0, log=print):
    """Timing only (no cell, no result): one basis-fit pass over a few played personas' cuts on the real model, read
    and fit timed apart, to cost stage 2's 1,000-persona fit (1,360 cuts with the extras)."""
    base, tok = xs.base_model(eng), eng.tok
    seqs = [icode.span_prefix_ids(tok, [{"role": "system", "content": s}, {"role": "user", "content": probe0}], s)[0]
            for s in cfg["fit_probe"]]
    t = time.time()
    fit = xs.fit_basis(base, seqs, kmax=min(64, len(seqs) - 1), keep_k=8, ks=(8,),
                       block_gb=cfg.get("fit_block_gb", 18.0), max_rows=cfg.get("fit_max_rows", 16), log=log)
    n, rd = len(seqs), sum(fit["read_seconds"])
    return dict(n_cuts=n, tokens=sum(len(s) for s in seqs), passes=fit["passes"], read_s=round(rd, 2),
                fit_s=round(sum(fit["pass_seconds"]) - rd, 2), read_s_per_cut=round(rd / n / fit["passes"], 4),
                n_states=len(fit["dims"]), total_s=round(time.time() - t, 1))


@torch.no_grad()
def profile_decode(eng, lay, user, rows=64, steps=12):
    """Where a generation step's time goes: prefill and per-step decode time for `rows` receiver rows, with the
    Engine's layer hooks in place and with them removed (restored afterwards)."""
    cont = lay["close"] + eng.user_ids(user, stub=True)
    cuda = str(eng.dev).startswith("cuda") and torch.cuda.is_available()

    def run(n):
        if cuda:
            torch.cuda.synchronize()
        t = time.time()
        xs.generate_spliced(eng, lay["recv_cut"], cont, [None] * rows, T=0.7, max_new=n, top_p=0.9)
        if cuda:
            torch.cuda.synchronize()
        return time.time() - t

    def timing():
        run(2)  # warm-up
        t1, tn = run(1), run(steps)
        return dict(prefill_and_first_s=round(t1, 3), step_ms=round(1000 * (tn - t1) / (steps - 1), 1))
    out = {"rows": rows, "prompt_tokens": len(lay["recv_cut"]) + len(cont), "with_hooks": timing()}
    saved = [dict(layer._forward_hooks) for layer in eng.layers]
    try:
        for layer in eng.layers:
            layer._forward_hooks.clear()
        out["without_hooks"] = timing()
    finally:
        for layer, hk in zip(eng.layers, saved):
            layer._forward_hooks.update(hk)
    return out


@torch.no_grad()
def user_turn_batch(eng, lay, user, hook_cells, splice_cells, k, ctx, variants, codes, cfg, first_logprobs):
    """All cells for one user turn. Returns {cell: {texts, capped, n_tok}} and first-token KL to the ceiling."""
    T, top_p, max_new, max_rows = cfg["T"], cfg.get("top_p"), cfg["max_new"], cfg.get("max_rows", 64)
    N, a, S, H = eng.n_layers, lay["a"], lay["S"], eng.hidden
    tail = eng.user_ids(user, stub=True)
    donor = lay["cut"] + lay["close"] + tail
    recv = lay["recv_cut"] + lay["close"] + tail
    assert len(donor) == len(recv)
    ctx = dict(ctx, tail=len(tail))
    out, firsts = {}, {}
    cont = lay["close"] + tail
    per = cfg.get("samples_by_cell", {}) if k > 1 else {}  # stage 2's stopping rule: fewer samples for dead cells
    rows_all = [c for c in list(hook_cells) + list(splice_cells) for _ in range(per.get(c, k))]
    for j in range(0, len(rows_all), max_rows):  # hook and splice cells share one batch and one decode loop
        rows_c = rows_all[j:j + max_rows]
        iv = build_iv(rows_c, a, S, N, lay["G"], ctx["layers"], variants, ctx, H)
        res = xs.generate_spliced(eng, None, cont, [codes[c] if c in splice_cells else None for c in rows_c],
                                  T=T, max_new=max_new, top_p=top_p, first_logprobs=first_logprobs, iv=iv,
                                  prefix_rows=[lay["cut"] if c == "ceiling" else lay["recv_cut"] for c in rows_c])
        reps = res[0] if first_logprobs else res
        _record(rows_c, reps, max_new, eng, out)
        if first_logprobs:
            for i, c in enumerate(rows_c):
                firsts.setdefault(c, res[1][i])
    kl = {}
    if first_logprobs and "ceiling" in firsts:
        ref = firsts["ceiling"]
        cells = list(firsts)
        kl = {c: round(v, 5) for c, v in _kl_rows(cells, torch.stack([firsts[c] for c in cells]), ref).items()}
    return out, kl


@torch.no_grad()
def build_variants(eng, lay, D, C, ctx, opt):
    N = eng.n_layers
    V = {"C": C, "D": D, "D3": {L: C[L] + (D[L].float().mean(0) - C[L].float().mean(0)).to(C[L].dtype) for L in range(N)}}
    for tag, U, ks in (("R", ctx.get("U_R"), opt["rank_R"]), ("S", ctx.get("U_S"), opt["rank_S"])):
        if U is None:
            continue
        for k in ks:
            V[f"{tag}{k}"] = {}
            for L in range(N):
                Uk = U[L][:, :k].to(D[L].device)
                diff = (D[L] - C[L]).float()
                V[f"{tag}{k}"][L] = (C[L].float() + diff @ Uk @ Uk.T).to(C[L].dtype)
    return V



# ---------------------------------------------------------------------------------------------- input-side mixing
ALPHAS = [i / 8 for i in range(9)]


def mix_pairs(eng, pool, n_near=10, n_far=10, seed=0):
    """Revision 5's pairs, chosen at run start with the model's tokenizer among system texts of equal token length.
    near: same source and same near key (S4 region for roles, tradition for gods, the source otherwise); far: different
    sources. A seeded walk (seed 0): each persona used once; at most 2 near pairs per source and each unordered pair of
    sources once among the far pairs, so the 20 spread over the catalogue's sources (build choice, x0-build-notes)."""
    items = [dict(p, n=len(eng.sys_text_ids(p["system"]))) for p in pool]
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    used, near, far, per_src, src_pairs = set(), [], [], {}, set()
    for i in order:
        a = items[i]
        if len(near) >= n_near:
            break
        if i in used or a.get("near_key") is None or per_src.get(a["source"], 0) >= 2:
            continue
        for j in order:
            b = items[j]
            if (j != i and j not in used and b["source"] == a["source"] and b.get("near_key") == a["near_key"]
                    and b["n"] == a["n"]):
                near.append((a, b))
                used |= {i, j}
                per_src[a["source"]] = per_src.get(a["source"], 0) + 1
                break
    for i in order:
        a = items[i]
        if len(far) >= n_far:
            break
        if i in used:
            continue
        for j in order:
            b = items[j]
            key = tuple(sorted((a["source"], b["source"])))
            if j != i and j not in used and b["source"] != a["source"] and b["n"] == a["n"] and key not in src_pairs:
                far.append((a, b))
                used |= {i, j}
                src_pairs.add(key)
                break
    return near, far


def mix_curves(eng, cfg, lays):
    """The 20 pairs and the 10 dose curves (X0 personas, no real people, seed 0, each with its own neutral text)."""
    near, far = mix_pairs(eng, cfg.get("mix_pool", []), cfg.get("mix_near", 10), cfg.get("mix_far", 10),
                          cfg.get("mix_seed", 0))
    curves = []
    for kind, pairs in (("near", near), ("far", far)):
        for i, (a, b) in enumerate(pairs):
            curves.append(dict(id=f"{kind}{i}", kind=kind, A=a["pid"], B=b["pid"], a_text=a["system"],
                               b_text=b["system"], a_ids=eng.sys_text_ids(a["system"]),
                               b_ids=eng.sys_text_ids(b["system"])))
    cand = sorted(l["pid"] for l in lays if not l["pid"].startswith("people:"))
    pick = set(random.Random(cfg.get("mix_seed", 0)).sample(cand, min(cfg.get("mix_dose", 10), len(cand))))
    for i, l in enumerate([l for l in lays if l["pid"] in pick]):
        curves.append(dict(id=f"dose{i}", kind="dose", A=l["pid"], B="neutral", a_text=l["text"],
                           b_text=eng.decode(l["n"]), a_ids=list(l["p"]), b_ids=list(l["n"])))
    for c in curves:
        assert len(c["a_ids"]) == len(c["b_ids"]), c["id"]
        c["n_tokens"] = len(c["a_ids"])
    return curves


@torch.no_grad()
def run_mixing(eng, curves, probes, cfg, log=print, padded=False):
    """Input embeddings mixed at the system text's positions, (1 - a) E_A + a E_B for a in ALPHAS (a = 0 is A's own
    prompt, a = 1 is B's), everything else identical; 3 identity probes x 1 sample; exact-length batches."""
    head, close = eng.enc("<|im_start|>system\n"), eng._close
    T, top_p, max_new, max_rows = cfg["T"], cfg.get("top_p"), cfg["max_new"], cfg.get("max_rows", 64)
    jobs = []
    for ci, c in enumerate(curves):
        for pi, q in enumerate(probes):
            row = head + [SOFT_ID] * c["n_tokens"] + close + eng.user_ids(q, stub=True)
            for ai in range(len(ALPHAS)):
                jobs.append((ci, pi, ai, row))
    by_len = {}
    for j in jobs:  # exact-length batches; amendment 2: left-padded (Engine.generate's mask positions) after the gate
        by_len.setdefault(0 if padded else len(j[3]), []).append(j)
    out = [{"texts": [[None] * len(ALPHAS) for _ in probes], "capped": [[None] * len(ALPHAS) for _ in probes],
            "n_tok": [[None] * len(ALPHAS) for _ in probes]} for _ in curves]
    emb = {}

    def e(ci):
        if ci not in emb:
            c = curves[ci]
            emb[ci] = (eng.emb(torch.tensor(c["a_ids"], device=eng.dev)).float(),
                       eng.emb(torch.tensor(c["b_ids"], device=eng.dev)).float())
        return emb[ci]
    for _, group in sorted(by_len.items()):
        for k in range(0, len(group), max_rows):
            chunk = group[k:k + max_rows]
            soft = torch.cat([(1 - ALPHAS[ai]) * e(ci)[0] + ALPHAS[ai] * e(ci)[1] for ci, _, ai, _ in chunk])
            reps = eng.generate([j[3] for j in chunk], soft_vals=soft.to(eng.dtype), T=T, max_new=max_new, top_p=top_p)
            for (ci, pi, ai, _), r in zip(chunk, reps):
                out[ci]["texts"][pi][ai] = eng.decode(r)
                out[ci]["capped"][pi][ai] = len(r) >= max_new - 1
                out[ci]["n_tok"][pi][ai] = len(r)
    log(f"[mixing] {len(curves)} curves, {len(jobs)} replies")
    return out


# ---------------------------------------------------------------------------------------------- the run
def run_x0(eng, cfg, save=None, save_basis=None, log=print):
    """cfg: personas [{pid, system, name_range, mention_x}], probes, t2_questions, k, T, top_p, max_new,
    vector_questions, max_new_vec, basis_personas [{pid, system}] (the 108), icode_basis [{pid, system}] (the 1,000),
    mention_heldout [{pid, system, mention_x}], slim and cell options, icode_kmax, icode_keep_k, fit_block_gb,
    budget_s, project_limit_s, t0. Checkpoints after every persona through save(res); the basis through
    save_basis(fit_out, meta) as soon as it is fitted."""
    t0 = cfg.get("t0", time.time())
    if cfg.get("persona_ids"):  # a stage's personas (revision 7), or a dry run
        by = {p["pid"]: p for p in cfg["personas"]}
        cfg = dict(cfg, personas=[by[x] for x in cfg["persona_ids"]])
    N, H = eng.n_layers, eng.hidden
    base = xs.base_model(eng)
    opt = options(cfg, len(cfg.get("basis_personas", [])))
    cl = cell_lists(N, opt)
    probes = [q + SUFFIX for q in cfg["probes"]]
    S2 = bands(N)
    res = {"stage": "X0", "model": cfg.get("model"), "revision": cfg.get("revision"), "n_layers": N, "options": opt, "cells": cl, "s2_bands": S2,
           "config": {k: v for k, v in cfg.items() if k not in ("personas", "icode_basis", "basis_personas",
                                                                  "mention_heldout")},
           "timing": {}, "personas": {}, "done": False}
    lays = [persona_layout(eng, p, probes[0]) for p in cfg["personas"]]
    res["layouts"] = {l["pid"]: dict(a=l["a"], S=l["S"], n_text=len(l["p"]), cut=len(l["cut"]),
                                     groups={g: sorted(v) for g, v in l["G"].items()}, name_tokens=l["name_tokens"],
                                     cut_matches_reader=l["cut_matches_reader"], cut_is_prefix=l["cut_is_prefix"])
                      for l in lays}

    if opt["mixing"]:  # revision 5: pairs chosen at run start and written to the results before evaluation
        curves = mix_curves(eng, cfg, lays)
        res["mixing"] = {"alphas": ALPHAS, "probes": probes,
                         "curves": [{k: v for k, v in c.items() if k not in ("a_ids", "b_ids")} for c in curves]}
        if save:
            save(res)

    def lap(name, t):
        res["timing"][name] = round(time.time() - t, 1)
        log(f"[X0] {name}: {res['timing'][name]} s")
        return time.time()

    t = time.time()
    # 1. the I-code basis (D4b-k, the average code, X2's stored code); stage 1 uses raw codes and skips it
    ks = opt["icode_ks"]
    proj, avg = {}, None
    if ks or opt["avg_code"]:
        proj, avg = icode_stage(eng, cfg, lays, ks, res, save_basis, log)
        t = lap("icode_basis", t)
    if cfg.get("profile_steps"):
        res["profile"] = profile_decode(eng, lays[0], probes[0], rows=cfg.get("max_rows", 64),
                                        steps=cfg["profile_steps"])
        log(f"[X0] profile: {res['profile']}")
        t = lap("profile", t)
    if cfg.get("fit_probe"):
        res["fit_probe"] = fit_probe(eng, cfg, probes[0], log=log)
        log(f"[X0] fit probe: {res['fit_probe']}")
        t = lap("fit_probe", t)

    # 2. part C's reply side (vec/atlas, rank/R) and span basis (rank/S)
    ctx = {"layers": cl["layers"], "middle": S2["middle"], "vec_span_layers": list(range(0, round(2 * N / 3)))}
    need_R = any(c.startswith(("C/rank-R", "C/vec-atlas")) for c in cl["t1_hook"])
    vec_atlas = {}
    if need_R:
        from s3_arms import mean_reply_states, basis_from_means
        systems = {None: None, **{p["pid"]: p["system"] for p in cfg["personas"]},
                   **{b["pid"]: b["system"] for b in cfg["basis_personas"]}}
        means, _ = mean_reply_states(eng, systems, cfg["vector_questions"], cfg["T"], cfg.get("max_new_vec", 128),
                                     batch=cfg.get("vec_batch", 64), log=log)
        default = means.pop(None)
        vec_atlas = {p["pid"]: means[p["pid"]] - default for p in cfg["personas"]}
        bR = basis_from_means(means, [b["pid"] for b in cfg["basis_personas"]], range(N), K=max(opt["rank_R"]))
        ctx["U_R"] = {L: bR[L][0].to(eng.dev) for L in range(N)}
        res["reply_basis_evr"] = {str(L): [round(float(x), 4) for x in bR[L][2][:8]] for L in range(0, N, max(1, N // 8))}
        t = lap("reply_side", t)
    if any(c.startswith("C/rank-S") for c in cl["t1_hook"]):
        U_S = span_basis(eng, [b["system"] for b in cfg["basis_personas"]], max(opt["rank_S"]),
                         centered=cfg.get("s_basis_centered", False), log=log)
        ctx["U_S"] = {L: u.to(eng.dev) for L, u in U_S.items()}
        res["span_basis_k"] = int(U_S[0].shape[1])
        t = lap("span_basis", t)

    # 3. the cells, persona by persona
    t_loop = time.time()
    dev = eng.dev
    for pi, lay in enumerate(lays):
        if time.time() - t0 > cfg.get("budget_s", 1e9):
            res["budget_hit"] = True
            log("budget hit; stopping")
            break
        t1 = time.time()
        D, C = span_states(eng, lay)
        pctx = dict(ctx)
        if vec_atlas:
            pctx["vec_atlas"] = {L: vec_atlas[lay["pid"]][L] for L in range(N)}
        delta = {L: (D[L].float().mean(0) - C[L].float().mean(0)).cpu() for L in ctx["vec_span_layers"]}
        pctx["vec_span_inc"] = increments(delta, ctx["vec_span_layers"])
        variants = build_variants(eng, lay, D, C, pctx, opt)
        raw = {n: v[0].to(dev) for n, v in xs.read_icodes(base, [lay["cut"]]).items()}
        codes = {"D4a": xs.select(raw, ("rec", "conv")), "D4b": raw}
        # D4c: the full-attention keys and values at every text position of the span (the receiver's linear-attention
        # states); D4ac: those plus the linear-attention recurrent states, with the receiver's own convolution states
        kv = {n: v[0].to(dev) for n, v in xs.read_icodes(base, [lay["cut"]], spec=xs.kv_spec(len(lay["p"]))).items()}
        codes["D4c"] = kv
        codes["D4ac"] = {**xs.select(raw, ("rec",)), **kv}
        for k in ks:
            codes[f"D4b-k:{k}"] = {n: v[pi].to(dev) for n, v in proj[k].items()}
        if opt["avg_code"]:
            codes["D4b-mean"] = {n: v.to(dev) for n, v in avg.items()}
        out = {"pid": lay["pid"], "t1": [], "t2": []}
        for qi, q in enumerate(probes):
            texts, kl = user_turn_batch(eng, lay, q, cl["t1_hook"], cl["t1_splice"], cfg["k"], pctx, variants, codes,
                                        cfg, first_logprobs=True)
            out["t1"].append({"probe": q, "cells": texts, "kl_first": kl})
            if qi == 0 and opt["scan"]:
                scan = [f"scan:{i}" for i in range(lay["S"])]
                texts, kl = user_turn_batch(eng, lay, q, ["ceiling"] + scan, [], cfg["k"], pctx, variants, codes, cfg,
                                            first_logprobs=True)
                out["scan"] = {"probe": q, "cells": texts, "kl_first": kl}
        for q in cfg.get("t2_questions", []):
            texts, _ = user_turn_batch(eng, lay, q, cl["t2_hook"], cl["t2_splice"], 1, pctx, variants, codes, cfg,
                                       first_logprobs=False)
            out["t2"].append({"q": q, "cells": texts})
        del D, C, variants, raw, codes
        out["seconds"] = round(time.time() - t1, 1)
        res["personas"][lay["pid"]] = out
        res["tokens_generated"] = eng.tokens_generated
        res["seconds"] = round(time.time() - t0)
        log(f"[X0] {lay['pid']}: {out['seconds']} s, tokens so far {eng.tokens_generated}")
        if pi == 0:
            proj_total = (time.time() - t0) + (time.time() - t_loop) * (len(lays) - 1)
            res["projected_seconds"] = round(proj_total)
            if proj_total > cfg.get("project_limit_s", 1e9):
                res["stopped"] = f"projected {proj_total:.0f} s > limit {cfg['project_limit_s']} s"
                log(res["stopped"])
                if save:
                    save(res)
                break
        if save:
            save(res)
    if opt["mixing"] and not res.get("stopped") and time.time() - t0 < cfg.get("budget_s", 1e9):
        t = time.time()
        out = run_mixing(eng, curves, probes, cfg, log=log)
        for c, o in zip(res["mixing"]["curves"], out):
            c.update(o)
        res["mixing"]["done"] = True
        lap("mixing", t)
    res["done"] = len(res["personas"]) == len(lays) and (not opt["mixing"] or res["mixing"].get("done", False))
    res["seconds"] = round(time.time() - t0)
    if save:
        save(res)
    return res


def icode_stage(eng, cfg, lays, ks, res, save_basis, log):
    """The basis fit, its summary and mention report into res, the saved basis; returns the donors' rebuilt codes at
    every k and the mean I-code of the fitting set."""
    base = xs.base_model(eng)
    ks = ks or [cfg.get("icode_keep_k", 128)]
    fit_seqs, extra, tags, bad = x0_fit_inputs(eng, cfg, lays)
    fit = xs.fit_basis(base, fit_seqs, kmax=cfg.get("icode_kmax", max(ks)), keep_k=cfg.get("icode_keep_k", 128),
                       extra_seqs=extra, proj_rows=list(range(len(lays))), ks=ks,
                       block_gb=cfg.get("fit_block_gb", 8.0), tok_budget=cfg.get("fit_tok_budget", 4096),
                       max_rows=cfg.get("fit_max_rows", 32), log=log)
    evr = {n: {str(k): (round(float(fit["ev"][n][:k].sum() / fit["total"][n]), 4) if fit["total"][n] > 0 else None)
               for k in ks} for n in fit["ev"]}
    meta = dict(model=cfg.get("model"), revision=cfg.get("revision"), snapshot=cfg.get("snapshot"), n_fit=len(fit_seqs), n_not_prefix=bad,
                fit_pids=[b["pid"] for b in cfg["icode_basis"]], spec=xs.ICODE_SPEC, keep_k=cfg.get("icode_keep_k", 128),
                kmax=cfg.get("icode_kmax", max(ks)), k_eff=fit["k_eff"], shapes=fit["shapes"], passes=fit["passes"],
                explained_variance=evr, coords="c = x @ U (icode.read_states with this basis)",
                decoder="x = U c + (mu - U U^T mu), i.e. mu + U U^T (x - mu); x0_splice.coords_to_states",
                cut="end of the span's text (its final period); system block: before <|im_end|>")
    res["icode_basis"] = {k: v for k, v in meta.items() if k not in ("fit_pids", "explained_variance")}
    res["icode_basis"]["explained_variance_median"] = {
        str(k): round(float(torch.tensor([evr[n][str(k)] for n in evr if evr[n][str(k)] is not None]).median()), 4)
        for k in ks}
    res["icode_basis"]["explained_variance_median_by_kind"] = {
        f: {str(k): round(float(torch.tensor([evr[n][str(k)] for n in evr if xs.kind(n)[0] == f
                                              and evr[n][str(k)] is not None]).median()), 4) for k in ks}
        for f in xs.KINDS if any(xs.kind(n)[0] == f for n in evr)}
    res["mention_report"] = mention_report(fit, tags, ks)
    if save_basis:
        save_basis(fit, meta)
    proj = fit.pop("proj")
    avg = {n: mu.reshape(fit["shapes"][n]) for n, (U, mu) in fit["basis"].items()}  # mean I-code of the 1,000
    fit.clear()
    return proj, avg
