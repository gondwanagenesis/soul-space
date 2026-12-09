"""Batched generation with per-row interventions on every decoder layer, for the S2 and S3 stages.

Built on valley_pilot.Pilot (same tokenizer helpers, hand-built Qwen template, config-built hybrid cache,
layer lookup through multimodal wrappers, stop ids). What this adds:

  - Batched, left-padded generation. Every call builds each row's FULL context from token ids and prefills it
    from an empty cache, then decodes. Multi-turn conversations re-prefill the whole history each turn, so a
    batch never contains padding in the middle (the linear-attention layers decay their state and shift their
    convolution window across masked positions, so mid-sequence padding is not exact; left padding is).
  - Explicit position ids (cumulative mask), so left padding leaves every row's positions as if unpadded.
  - One hook per decoder layer that applies an Iv (intervention) with per-row parameters:
        patch    replace the layer output at chosen prefill positions with donor states      (S2)
        add_pre  add a per-row vector at chosen prefill positions                            (S3 vector arms)
        add_gen  add a per-row vector at every generated position                           (S2 reply place, S3)
        clamp    set the coordinates of the output in a k-dim subspace to per-row targets   (S3 clamp arms)
  - Soft (virtual) tokens: rows may carry learned input embeddings at chosen positions.
  - Capture of layer outputs (full, or masked means) for donors and readouts.

Layer convention (as in the pilot): the hook on model.layers[i] sees hidden_states[i + 1].
"""
import os, sys, math
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_VP = os.path.join(_HERE, "..", "valley-pilot")
if os.path.isdir(_VP) and _VP not in sys.path:
    sys.path.insert(0, _VP)
from valley_pilot import Pilot  # noqa: E402

SOFT_ID = -1  # placeholder id for a soft token in a row of ids


class Iv:
    """Per-row interventions for one batch. Shapes: B rows, T prefill length, H hidden size.

    patch[L]   = (mask [B,T] bool, values [B,T,H] or [1,T,H])   prefill only: h <- values where mask
    add_pre[L] = (mask [B,T] float, vec [B,H])                  prefill only: h <- h + mask * vec
    add_gen[L] = vec [B,H]                                      decode steps: h <- h + vec
    patch_last[L] = (rows [B] bool, values [B,H])               prefill only: last position <- values where rows
    clamp[L]   = (U [H,k] orthonormal, mu [H], z [B,k], rows [B] float)
                 every phase and position: h <- h + rows * U (z - U^T (h - mu))
    Order inside one layer: patch, then add, then clamp.
    """

    def __init__(self):
        self.patch, self.patch_last, self.add_pre, self.add_gen, self.clamp = {}, {}, {}, {}, {}

    def layers(self):
        return set(self.patch) | set(self.patch_last) | set(self.add_pre) | set(self.add_gen) | set(self.clamp)

    def apply(self, L, h, phase):
        if phase == "prefill":
            if L in self.patch:
                m, v = self.patch[L]
                h = torch.where(m[..., None], v.to(h.dtype).expand_as(h), h)
            if L in self.patch_last:
                r, v = self.patch_last[L]
                h = h.clone()
                h[:, -1] = torch.where(r[:, None], v.to(h.dtype), h[:, -1])
            if L in self.add_pre:
                m, v = self.add_pre[L]
                h = h + m[..., None].to(h.dtype) * v[:, None, :].to(h.dtype)
        elif phase == "decode" and L in self.add_gen:
            h = h + self.add_gen[L][:, None, :].to(h.dtype)
        if L in self.clamp:
            U, mu, z, rows = self.clamp[L]
            hf = h.float()
            cur = (hf - mu) @ U                                   # [B,T,k]
            delta = (z[:, None, :] - cur) @ U.T                   # [B,T,H]
            h = (hf + rows[:, None, None] * delta).to(h.dtype)
        return h

    def to(self, dev, dtype):
        f = lambda x: x.to(dev) if x.dtype == torch.bool else x.to(dev, dtype)
        g = lambda x: x.to(dev, torch.float32)
        self.patch = {L: (m.to(dev), f(v)) for L, (m, v) in self.patch.items()}
        self.patch_last = {L: (r.to(dev), f(v)) for L, (r, v) in self.patch_last.items()}
        self.add_pre = {L: (m.to(dev), f(v)) for L, (m, v) in self.add_pre.items()}
        self.add_gen = {L: f(v) for L, v in self.add_gen.items()}
        self.clamp = {L: (g(U), g(mu), g(z), g(r)) for L, (U, mu, z, r) in self.clamp.items()}
        return self


class Engine(Pilot):
    def __init__(self, model_path, device="cpu", dtype=torch.float32, seed=0, think=None, log=print):
        from transformers import AutoConfig
        conf = AutoConfig.from_pretrained(model_path)
        tc = getattr(conf, "text_config", conf)
        self.n_layers, self.hidden = tc.num_hidden_layers, tc.hidden_size
        self.iv, self.phase, self.cap = None, None, None
        mid = self.n_layers // 2
        super().__init__(model_path, l_steer=mid, l_read=mid, device=device, dtype=dtype, seed=seed, log=log,
                         think=think, steer_layers=range(self.n_layers))
        self.emb = self.model.get_input_embeddings()
        self.lm_head = self.model.get_output_embeddings()
        pad = self.tok.pad_token_id
        self.pad_id = pad if pad is not None else self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.cgen = torch.Generator(device=device).manual_seed(seed)
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ hooks
    def _make_hook(self, L):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h0 = h
            if self.vec is not None and self.alpha != 0.0 and self.vec.get(L) is not None:  # Pilot's own steering
                h = h + self.alpha * self.vec[L]
            if self.iv is not None:
                h = self.iv.apply(L, h, self.phase)
            if self.cap is not None and L in self.cap["layers"]:
                if self.cap["mode"] == "full":
                    self.cap["out"][L] = h.detach()
                elif self.cap["mode"] == "last":
                    if self.phase != "decode":
                        self.cap["out"][L] = h[:, -1].detach().float()
                else:  # masked mean over positions, mask [B,T] float
                    m = self.cap["mask"].to(h.dtype)
                    s = (h.detach().float() * m[..., None]).sum(1)
                    self.cap["out"][L] = s / m.sum(1, keepdim=True).clamp(min=1)
            if h is h0:
                return out
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook

    # ------------------------------------------------------------------ templates
    def chat(self, system=None, history=(), user=None, soft_n=0, stub=True):
        """Ids for: optional system block (text, or soft_n placeholder tokens), past (user, reply_ids) turns,
        and a final user turn with the generation prefix. Returns (ids, info) with info['sys'] = (a, b) span of
        the system block positions that differ between personas (everything after the header), info['last'] =
        index of the last prompt token."""
        ids, info = [], {}
        head = self.enc("<|im_start|>system\n")
        if soft_n:
            ids = head + [SOFT_ID] * soft_n + self.enc("<|im_end|>\n")
            info["sys"] = (len(head), len(ids))
            info["soft"] = (len(head), len(head) + soft_n)
        elif system:
            ids = self.sys_ids(system)
            assert ids[:len(head)] == head
            info["sys"] = (len(head), len(ids))
        for q, r in history:
            ids = ids + self.user_ids(q, stub=False) + list(r) + self._close
        if user is not None:
            ids = ids + self.user_ids(user, stub=stub)
        info["last"] = len(ids) - 1
        return ids, info

    def sys_text_ids(self, text):
        """Token ids of a system text alone, as they appear inside the system block."""
        head = self.enc("<|im_start|>system\n")
        full = self.sys_ids(text)
        assert full[:len(head)] == head and full[len(full) - len(self._close):] == self._close, "template split"
        return full[len(head):len(full) - len(self._close)]

    # ------------------------------------------------------------------ batching
    def _pad(self, rows):
        B, T = len(rows), max(len(r) for r in rows)
        ids = torch.full((B, T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((B, T), dtype=torch.long)
        soft = torch.zeros((B, T), dtype=torch.bool)
        offs = []
        for i, r in enumerate(rows):
            o = T - len(r)
            offs.append(o)
            rr = torch.tensor(r, dtype=torch.long)
            soft[i, o:] = rr == SOFT_ID
            ids[i, o:] = torch.where(rr == SOFT_ID, torch.full_like(rr, self.pad_id), rr)
            mask[i, o:] = 1
        return ids.to(self.dev), mask.to(self.dev), soft.to(self.dev), offs

    def _embed(self, ids, soft_mask, soft_vals):
        e = self.emb(ids)
        if soft_vals is not None and bool(soft_mask.any()):
            sv = soft_vals.to(e.dtype)
            e = e.clone()
            e[soft_mask] = sv.reshape(-1, e.shape[-1]) if sv.dim() == 3 else sv
        return e

    def _forward(self, emb, mask, pos, cache, keep):
        return self.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True,
                          logits_to_keep=keep)

    @torch.no_grad()
    def generate(self, rows, iv=None, T=0.7, max_new=64, soft_vals=None, ban_first_stop=True, first_logprobs=False,
                 cfg_gamma=None, cap_last=None, top_p=None):
        """rows: list of id lists (full contexts ending in the generation prefix). iv: Iv built for the PADDED
        layout (use self.layout(rows) to get offsets first). soft_vals: tensor [n_soft_total, H] in row order
        (rows' SOFT_ID positions, left to right), or None.
        cfg_gamma: classifier-free guidance. rows = B conditional rows then B unconditional rows; each step samples
        from log p_u + gamma (log p_c - log p_u) and feeds the same token to both halves. Returns B replies.
        cap_last: layers whose prefill output at the last prompt token is captured (returned as {L: [B,H]}).
        Returns replies, plus first-token log-probs [B,V] if first_logprobs, plus the capture if cap_last."""
        ids, mask, smask, _ = self._pad(rows)
        B = ids.shape[0]
        G = B // 2 if cfg_gamma is not None else B
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        cache = self._empty_cache()
        if iv is not None:
            iv.to(self.dev, self.dtype)
        cap = {"layers": set(cap_last), "mode": "last", "out": {}} if cap_last else None
        self.iv, self.phase, self.cap = iv, "prefill", cap
        try:
            out = self._forward(self._embed(ids, smask, soft_vals), mask, pos, cache, 1)
            self.phase, self.cap = "decode", None
            replies = [[] for _ in range(G)]
            done = [False] * G
            stops = torch.tensor(sorted(self.stop_ids), device=self.dev)
            cur_pos = pos[:, -1:]

            def step_logits(o):
                lg = o.logits[:, -1].float()
                if cfg_gamma is None:
                    return lg
                lc, lu = torch.log_softmax(lg[:G], -1), torch.log_softmax(lg[G:], -1)
                return lu + cfg_gamma * (lc - lu)

            logits = step_logits(out)
            first = torch.log_softmax(logits, -1).cpu() if first_logprobs else None
            for step in range(max_new):
                if step == 0 and ban_first_stop:
                    logits[:, stops] = -float("inf")
                if T <= 0:
                    nxt = logits.argmax(-1)
                else:
                    nxt = self._sample_rows(logits, T, top_p)
                is_stop = torch.isin(nxt, stops).tolist()
                nl = nxt.tolist()
                for i in range(G):
                    if not done[i]:
                        if is_stop[i]:
                            done[i] = True
                        else:
                            replies[i].append(nl[i])
                if all(done) or step == max_new - 1:
                    break
                feed = nxt if cfg_gamma is None else torch.cat([nxt, nxt])
                mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=self.dev)], 1)
                cur_pos = cur_pos + 1
                out = self._forward(self.emb(feed[:, None]), mask, cur_pos, cache, 1)
                logits = step_logits(out)
            self.tokens_generated += sum(len(r) for r in replies)
            res = (replies,)
            if first_logprobs:
                res += (first,)
            if cap_last:
                res += (cap["out"],)
            return res if len(res) > 1 else replies
        finally:
            self.iv, self.phase, self.cap = None, None, None

    def _sample_rows(self, logits, T, top_p):
        """Temperature sampling, optionally restricted to the nucleus of mass top_p (the S0 setting is 0.9)."""
        p = torch.softmax(logits / T, -1)
        if top_p is not None and top_p < 1.0:
            ps, ix = torch.sort(p, -1, descending=True)
            keep = (ps.cumsum(-1) - ps) < top_p      # always keeps the most likely token
            ps = ps * keep
            pick = torch.multinomial(ps, 1, generator=self.cgen)
            return ix.gather(1, pick)[:, 0]
        return torch.multinomial(p, 1, generator=self.cgen)[:, 0]

    def layout(self, rows):
        """Left-pad offsets and padded length for a batch, so an Iv can address positions."""
        T = max(len(r) for r in rows)
        return [T - len(r) for r in rows], T

    @torch.no_grad()
    def states(self, rows, layers, spans=None, iv=None, soft_vals=None, mode="mean", nll_spans=None):
        """One prefill pass with optional intervention. mode 'full': returns {L: [B,T,H]} (padded layout).
        mode 'mean': spans = list of (a, b) per row in UNPADDED coordinates; returns {L: [B,H]} float means.
        nll_spans: list of (a, b) per row; returns also the mean NLL of tokens a..b-1 given the context."""
        ids, mask, smask, offs = self._pad(rows)
        B, T = ids.shape
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        cap = {"layers": set(layers), "mode": mode, "out": {}}
        if mode == "mean":
            m = torch.zeros((B, T), device=self.dev)
            for i, (a, b) in enumerate(spans):
                m[i, offs[i] + a:offs[i] + b] = 1
            cap["mask"] = m
        keep = 0
        if nll_spans is not None:
            keep = max(T - (offs[i] + a - 1) for i, (a, b) in enumerate(nll_spans))
        if iv is not None:
            iv.to(self.dev, self.dtype)
        self.iv, self.phase, self.cap = iv, "prefill", cap
        try:
            out = self.model(inputs_embeds=self._embed(ids, smask, soft_vals), attention_mask=mask, position_ids=pos,
                             use_cache=False, logits_to_keep=max(keep, 1))
        finally:
            self.iv, self.phase, self.cap = None, None, None
        res = {"h": cap["out"]}
        if nll_spans is not None:
            lg = out.logits  # [B, keep, V], covering positions T-keep .. T-1
            nll = []
            for i, (a, b) in enumerate(nll_spans):
                tgt = ids[i, offs[i] + a:offs[i] + b]
                s = offs[i] + a - 1 - (T - keep)
                nll.append(self._nll(lg[i, s:s + (b - a)], tgt.tolist()) if b > a else float("nan"))
            res["nll"] = nll
        return res

    @torch.no_grad()
    def fluency(self, replies, chunk=16):
        """Standalone NLL of each reply as plain text (Pilot.standalone_nll, batched)."""
        out = [float("nan")] * len(replies)
        idx = [i for i, r in enumerate(replies) if len(r) >= 2]
        for k in range(0, len(idx), chunk):
            sub = idx[k:k + chunk]
            rows = [replies[i] for i in sub]
            res = self.states(rows, [], nll_spans=[(1, len(r)) for r in rows], mode="mean",
                              spans=[(0, 1)] * len(rows))
            for j, i in enumerate(sub):
                out[i] = res["nll"][j]
        return out

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


# ---------------------------------------------------------------------- helpers shared by S2 and S3

NEUTRAL_SYS = ("Please answer the questions in this conversation clearly and accurately. Keep each answer focused on "
               "what was asked, use plain language, and organise longer answers into short paragraphs. When a "
               "question is ambiguous, pick the most likely meaning and answer it. Give concrete examples where they "
               "help, avoid unnecessary repetition, and keep a calm, even tone throughout. Check facts and numbers "
               "before giving them, and say so plainly when something is uncertain. Prefer short sentences, define "
               "any technical terms you use, and end once the question has been answered.")


def neutral_ids_like(eng, n):
    """Exactly n token ids of identity-free neutral instructions (the receiver's system text)."""
    base = eng.enc(NEUTRAL_SYS)
    while len(base) < n:
        base = base + eng.enc(" " + NEUTRAL_SYS)
    return base[:n]


def system_rows_matched(eng, persona_text, user, neutral=None):
    """Donor and receiver ids of identical length: the same header, system spans of equal token length, and
    the same user turn and generation prefix. Returns donor_ids, receiver_ids, info."""
    p = eng.sys_text_ids(persona_text)
    n = neutral_ids_like(eng, len(p)) if neutral is None else neutral[:len(p)]
    head, close = eng.enc("<|im_start|>system\n"), eng._close
    tail = eng.user_ids(user, stub=True)
    donor = head + p + close + tail
    recv = head + n + close + tail
    assert len(donor) == len(recv)
    info = {"sys": (len(head), len(head) + len(p) + len(close)), "last": len(donor) - 1}
    return donor, recv, info
