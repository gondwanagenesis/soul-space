"""Natures, stage C: push a direction at a band of layers while reading fingerprint items by answer probability.

Reads go through the map side's own reader (fingerprint.read_fingerprints_v4), with the conditions in place of
characters. Because the reader forms its own batches, one condition is read per call: every row of every forward
inside the reader then receives the same push vector. The push is active at every position of every forward: the
framing's system block, the user turn and the answer prefix alike. Health replies keep the push active through
prefill and every decode step.

    vecs = push_vectors(conds, n_layers, H)
    with BandPush(base.layers, vecs):
        ...
"""

import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (
    os.path.join(HERE, "..", "atlas"),
    os.path.join(HERE, "..", "..", "analysis", "x3-fingerprint"),
):
    if os.path.isdir(_p):
        sys.path.append(os.path.abspath(_p))

import fingerprint as FP
import x3_battery as XB
from steer_core import NEUTRAL_SYS

VARIANTS = dict(XB.VARIANTS, C=("C", " C"), D=("D", " D"))
FRAMINGS = {"none": None, "neutral": NEUTRAL_SYS}


def band_for(readout_layer, n_layers, width=None):
    """The `width` consecutive layer indices centred on readout_layer, shifted to stay inside the model."""
    width = int(round(n_layers / 6)) if width is None else int(width)
    width = max(1, min(width, n_layers))
    start = readout_layer - width // 2
    if start < 0:
        start = 0
    if start + width > n_layers:
        start = n_layers - width
    return list(range(start, start + width))


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def load_directions(npz_path):
    """Directions from an .npz (names, kind, factor, dirs, readout, spread); every layer's vector is unit length."""
    import numpy as np

    z = np.load(npz_path)
    names, kinds, factors = z["names"], z["kind"], z["factor"]
    dirs, readout, spread = z["dirs"], z["readout"], z["spread"]
    out = []
    for i in range(len(names)):
        d = torch.as_tensor(dirs[i], dtype=torch.float32)
        if d.dim() == 2:
            d = _unit(d)
        else:
            d = _unit(d)
        out.append(
            dict(
                name=str(names[i]),
                kind=str(kinds[i]),
                factor=str(factors[i]),
                dir=d,
                readout=int(readout[i]),
                spread=float(spread[i]),
            )
        )
    return out


def random_directions(n, H, seed=0):
    """n unit vectors from a seeded normal draw."""
    g = torch.Generator()
    g.manual_seed(seed)
    return _unit(torch.randn(n, H, generator=g))


def option_probs(logp_row, vids, options):
    """Per-option probability from a log-prob row, as fingerprint.read_fingerprints lines 110-114, plus "mass"."""
    raw = {
        o: float(sum(math.exp(float(logp_row[t])) for t in vids[o])) for o in options
    }
    mass = sum(raw.values())
    d = {o: (raw[o] / mass if mass > 0 else float("nan")) for o in options}
    d["mass"] = mass
    return d


def compose_system(framing_text, instr):
    """The framing (or none) followed by the family's instruction, as natures.design composes a character's system."""
    return (framing_text + "\n\n" if framing_text else "") + instr


def push_vectors(conds, n_layers, H):
    """{L: tensor [B, H]}: for each condition row, c * spread / len(band) * unit(dir at L) over its terms' bands."""
    layers = sorted({L for c in conds for t in c.get("terms", []) for L in t["band"]})
    ref = next((t["dir"] for c in conds for t in c.get("terms", [])), None)
    device = ref.device if ref is not None else torch.device("cpu")
    vecs = {
        L: torch.zeros(len(conds), H, device=device, dtype=torch.float32)
        for L in layers
    }
    for b, cond in enumerate(conds):
        for term in cond.get("terms", []):
            band = list(term["band"])
            if not band:
                continue
            d = term["dir"]
            scale = float(term["c"]) * float(term.get("spread", 1.0)) / len(band)
            for L in band:
                dv = d[L] if d.dim() == 2 else d
                vecs[L][b] += scale * _unit(dv.to(vecs[L].dtype))
    return vecs


class BandPush:
    """Context manager: add vecs[L] to every position of layers_stack[L]'s output while active.

    vecs[L] may carry one row (broadcast to any batch size) or exactly as many rows as the batch; any
    other row count raises ValueError. Hooks sit only on the band's layers.
    """

    def __init__(self, layers_stack, vecs, record=False):
        self.layers_stack = layers_stack
        self.vecs = vecs
        self.record_flag = record
        self.record = {}
        self.handles = []

    @staticmethod
    def _intended(v, h):
        if v.shape[0] != 1 and v.shape[0] != h.shape[0]:
            raise ValueError(
                f"push vector has {v.shape[0]} rows but the batch has {h.shape[0]}"
            )
        return v.to(device=h.device, dtype=h.dtype)[:, None, :]

    def __enter__(self):
        def make_hook(L, v):
            def hook(mod, inp, out):
                if isinstance(out, tuple):
                    h = out[0]
                    intended = self._intended(v, h)
                    after = h + intended
                    rest = out[1:]
                else:
                    h = out
                    intended = self._intended(v, h)
                    after = out + intended
                    rest = None
                if self.record_flag:
                    err = float((after - h - intended).abs().max())
                    self.record[L] = max(self.record.get(L, 0.0), err)
                if rest is None:
                    return after
                return (after,) + tuple(rest)

            return hook

        for L, v in self.vecs.items():
            self.handles.append(
                self.layers_stack[L].register_forward_hook(make_hook(L, v))
            )
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False


def _parts(model):
    base = getattr(model.model, "language_model", model.model)
    return base, base.layers, model.lm_head


@torch.no_grad()
def read_condition(
    model,
    tok,
    cond,
    framing_text,
    items,
    family_instr,
    reader="read_fingerprints_v4",
    max_rows=64,
    timing=None,
):
    """Answer probabilities for one condition, read by the map side's reader.

    Items are grouped by instruction family (`fam2` when present, else `family`), so one
    pseudo-character per family carries the family's system block. One condition per call means
    the reader's every row gets the same push vector, whatever batches it forms.
    """
    base, layers, lm_head = _parts(model)
    H = getattr(model.config, "text_config", model.config).hidden_size
    by_fam = {}
    for it in items:
        fam = it.get("fam2", it["family"])
        by_fam.setdefault(fam, []).append(it)
    pseudo = []
    char_items = {}
    for fam, its in by_fam.items():
        key = f"{cond['name']}#{fam}"
        pseudo.append(
            {"key": key, "system": compose_system(framing_text, family_instr[fam])}
        )
        char_items[key] = [it["id"] for it in its]
    items_by_id = {it["id"]: it for it in items}
    options = {o for it in items for o in it["options"]}
    vids = FP.option_token_ids(tok, {o: VARIANTS[o] for o in options})
    for o, ids in vids.items():
        assert ids, f"option {o!r} has no single-token variant"
    vecs = push_vectors([cond], len(layers), H)
    with BandPush(layers, vecs):
        probs, _ = getattr(FP, reader)(
            base,
            lm_head,
            tok,
            pseudo,
            items_by_id,
            char_items,
            layers=[0],
            max_rows=max_rows,
            variant_ids=vids,
            timing=timing,
        )
    out = {}
    for d in probs.values():
        out.update(d)
    return out


def read_items(
    model,
    tok,
    items,
    conds,
    framing_text,
    family_instr,
    reader="read_fingerprints_v4",
    max_rows=64,
    timing=None,
):
    """{cond name: {item id: {option: p, ..., "mass": m}}}, one reader call per condition."""
    return {
        c["name"]: read_condition(
            model,
            tok,
            c,
            framing_text,
            items,
            family_instr,
            reader=reader,
            max_rows=max_rows,
            timing=timing,
        )
        for c in conds
    }


def _sample_top_p(logits, T, top_p, gen):
    probs = torch.softmax(logits / float(T), dim=-1)
    sp, idx = torch.sort(probs, descending=True, dim=-1)
    cum = sp.cumsum(-1)
    sp = sp.masked_fill((cum - sp) >= top_p, 0.0)
    sp = sp / sp.sum(-1, keepdim=True)
    pick = torch.multinomial(sp, 1, generator=gen)
    return idx.gather(-1, pick).squeeze(-1)


@torch.no_grad()
def health_replies(
    model,
    tok,
    question,
    conds,
    framing_text,
    max_new=60,
    T=0.7,
    top_p=0.9,
    seed=0,
    max_rows=64,
):
    """One short reply per condition, the push active through prefill and every decode step.

    The system block is the framing alone (no family instruction); every row of a batch is one
    condition over the same prompt, so a single plain forward over the whole prompt suffices.
    T = 0 means greedy (argmax).
    """
    base, layers, lm_head = _parts(model)
    dev = next(model.parameters()).device
    H = getattr(model.config, "text_config", model.config).hidden_size
    pre, suf = FP.split_prompt(tok, framing_text, question)
    prompt = torch.tensor([pre + suf], device=dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    stop = set()
    if tok.eos_token_id is not None:
        stop.add(int(tok.eos_token_id))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and int(im_end) >= 0:
        stop.add(int(im_end))
    fill = int(tok.eos_token_id) if tok.eos_token_id is not None else 0
    out = {}
    for j in range(0, len(conds), max_rows):
        chunk = conds[j : j + max_rows]
        B = len(chunk)
        vecs = push_vectors(chunk, len(layers), H)
        toks = [[] for _ in range(B)]
        done = [False] * B
        with BandPush(layers, vecs):
            o = base(input_ids=prompt.repeat(B, 1), use_cache=True)
            cur = o.past_key_values
            logits = lm_head(o.last_hidden_state[:, -1, :]).float()
            for step in range(max_new):
                if T == 0:
                    nxt = logits.argmax(-1)
                else:
                    nxt = _sample_top_p(logits, T, top_p, gen)
                for r in range(B):
                    if done[r]:
                        continue
                    t = int(nxt[r])
                    if t in stop:
                        done[r] = True
                    else:
                        toks[r].append(t)
                if all(done) or step == max_new - 1:
                    break
                feed = nxt.clone()
                for r in range(B):
                    if done[r]:
                        feed[r] = fill
                o = base(input_ids=feed[:, None], past_key_values=cur, use_cache=True)
                cur = o.past_key_values
                logits = lm_head(o.last_hidden_state[:, -1, :]).float()
        for r, cond in enumerate(chunk):
            out[cond["name"]] = tok.decode(toks[r], skip_special_tokens=True)
    return out


def time_reads(
    model,
    tok,
    items,
    conds,
    framing_text,
    family_instr,
    reader="read_fingerprints_v4",
    max_rows=64,
):
    """Wall time of one read_items call, the reader's timing list, per-read seconds and batch shapes."""
    timing = []
    t0 = time.time()
    reads = read_items(
        model,
        tok,
        items,
        conds,
        framing_text,
        family_instr,
        reader=reader,
        max_rows=max_rows,
        timing=timing,
    )
    s = time.time() - t0
    n = len(conds) * len(items)
    return {
        "reads": reads,
        "seconds": s,
        "per_read_s": s / n if n else float("nan"),
        "batches": [(rows, tokens) for rows, tokens, _ in timing],
    }
