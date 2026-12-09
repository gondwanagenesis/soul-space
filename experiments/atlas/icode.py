"""I-code reader (X0's address, X2's map): the model's own states at the end of a span, for hybrid Qwen 3.5/3.8.

The input is cut at the end of the span (the persona text X in "You are {X}." or in a user turn), so the cache after the
forward pass IS the end-of-span state:
  - linear-attention layers: the recurrent state [heads, k_dim, v_dim] and, optionally, the conv state;
  - full-attention layers: keys and values at the last `kv_last` positions (spec derotate_keys=True: keys moved to
    cut-relative positions -kv_last..-1, X0's rule; rerotate_keys moves them to a receiver's positions for splicing);
  - hidden states at any layers, for the last `hidden_last` positions.
Prompts are grouped by exact token length, so no padding ever enters a running state.
Projection: `basis` maps a state name ("rec{i}", "k{i}", "v{i}", "h{l}") to a [flat_dim, k] matrix; codes are the
flattened state times the basis. States without a basis are returned raw (float16) - only for small fitting sets.

    ids, ok = span_prefix_ids(tok, msgs, X)                   # ids up to the last token of X; ok: a prefix of the full prompt
    codes = read_states(base_model, [ids, ...], spec, basis)  # {name: [N, k or flat]}, in input order
"""
import collections

import torch


def span_prefix_ids(tok, msgs, span_text, occurrence="last"):
    """Token ids of the rendered chat up to the end of span_text (thinking off, generation prompt appended in the full
    render only). Returns (ids, is_prefix_of_full_prompt)."""
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    i = rendered.rfind(span_text) if occurrence == "last" else rendered.find(span_text)
    if i < 0:
        raise ValueError(f"span not found in the rendered prompt: {span_text[:60]!r}")
    ids = tok(rendered[: i + len(span_text)], add_special_tokens=False)["input_ids"]
    full = tok(rendered, add_special_tokens=False)["input_ids"]
    return ids, full[: len(ids)] == ids


def slot_ids(tok, msgs, span_text, L, filler_text=" .", side="left", filler_ids=None):
    """X0's verdict (both memories, revision 9): the span is held in a fixed slot of exactly L tokens, so keys and values
    over the slot have a fixed shape. side="left" puts neutral filler before the span inside the same message, so the
    span still ends at the cut (the end-of-span running state is read right after it). Spans longer than L keep their
    last L tokens. Returns (ids, n_fill, truncated). The slot is the last L positions of ids.
    filler_ids (agreed with X0, stage 2 amendment 0): a token-id sequence whose first L - n ids are the filler (the
    steering side's steer_core.NEUTRAL_SYS, tokenised whole); it takes precedence over filler_text."""
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    i1 = rendered.rfind(span_text)
    if i1 < 0:
        raise ValueError(f"span not found in the rendered prompt: {span_text[:60]!r}")
    pre = tok(rendered[:i1], add_special_tokens=False)["input_ids"]
    span = tok(span_text, add_special_tokens=False)["input_ids"]
    whole = tok(rendered[: i1 + len(span_text)], add_special_tokens=False)["input_ids"]
    if pre + span != whole:  # a merge across the boundary: take the span as the tail of the joint tokenisation
        span = whole[len(pre):] if whole[: len(pre)] == pre else span
    truncated = len(span) > L
    if truncated:
        span = span[-L:]
    n_fill = L - len(span)
    if filler_ids is not None:
        fid = list(filler_ids)
        fill = fid[:n_fill] if len(fid) >= n_fill else (fid * (n_fill // max(1, len(fid)) + 1))[:n_fill]
    else:
        fid = tok(filler_text, add_special_tokens=False)["input_ids"] or [tok.pad_token_id]
        fill = (fid * (n_fill // len(fid) + 1))[:n_fill]
    ids = pre + (fill + span if side == "left" else span + fill)
    return ids, n_fill, truncated


def _is_linear(layer):
    return any(c.__name__ == "LinearAttentionCacheLayerMixin" for c in type(layer).__mro__)


def _text_model(base_model):
    return getattr(base_model, "language_model", base_model)  # the multimodal wrapper holds the text model


def rerotate_keys(keys, from_pos, to_pos, rotary_emb):
    """Move rotary-encoded keys from absolute positions from_pos to to_pos (1-D tensors of length n, the keys' third
    axis): rotate each frequency pair by (to - from). Exact on the rotary part of each head (partial rotary: the first
    cos.shape[-1] dims, as in apply_rotary_pos_emb); the rest is untouched. keys: [B, heads, n, head_dim].
    Text-only Qwen 3.5/3.8 uses the same position on all three mrope axes, so this is plain rotary in the model's layout."""
    delta = (to_pos - from_pos).to(keys.device)
    pid = delta.view(1, 1, -1).expand(3, keys.shape[0], -1)
    cos, sin = rotary_emb(keys, pid)
    scale = float(getattr(rotary_emb, "attention_scaling", 1.0) or 1.0)
    cos, sin = (cos.float() / scale).unsqueeze(1), (sin.float() / scale).unsqueeze(1)
    rd = cos.shape[-1]
    k = keys.float()
    kr, kp = k[..., :rd], k[..., rd:]
    half = rd // 2
    rot = torch.cat((-kr[..., half:], kr[..., :half]), dim=-1)  # rotate_half
    return torch.cat((kr * cos + rot * sin, kp), dim=-1).to(keys.dtype)


@torch.no_grad()
def read_batch(base_model, ids_batch, spec):
    """One forward pass over equal-length sequences. Returns {name: tensor [B, ...]} on the model's device."""
    dev = next(base_model.parameters()).device
    x = torch.tensor(ids_batch, device=dev)
    hl = list(spec.get("hidden_layers", []))
    out = base_model(input_ids=x, use_cache=True, output_hidden_states=bool(hl))
    cache = out.past_key_values
    res = {}
    for i, layer in enumerate(cache.layers):
        if _is_linear(layer):
            if spec.get("recurrent", True):
                res[f"rec{i}"] = cache.get_recurrent_state(i)
            if spec.get("conv", False):
                res[f"conv{i}"] = cache.get_conv_state(i)
        elif spec.get("kv_last", 0):
            n = spec["kv_last"]
            k = layer.keys[:, :, -n:, :]
            if spec.get("derotate_keys", False):  # store keys at cut-relative positions -n..-1 (X0's rule, ff716af)
                L = x.shape[1]
                k = rerotate_keys(k, torch.arange(L - n, L), torch.arange(-n, 0), _text_model(base_model).rotary_emb)
            res[f"k{i}"] = k
            res[f"v{i}"] = layer.values[:, :, -n:, :]
    for l in hl:
        res[f"h{l}"] = out.hidden_states[l + 1][:, -spec.get("hidden_last", 1):, :]  # hidden_states[0] is the embeddings
    return res


def read_states(base_model, seqs, spec, basis=None, tok_budget=16384, max_rows=None):
    """All sequences, grouped by exact length. Returns {name: float16 tensor [N, ...]} in input order (CPU).
    max_rows caps the batch by rows: on the 27B one row's raw states are ~80-150 MB on the GPU before projection,
    so short spans must be batched by rows, not tokens (X0 build note, fe584aa)."""
    basis = basis or {}
    by_len = collections.defaultdict(list)
    for n, s in enumerate(seqs):
        by_len[len(s)].append(n)
    out, order = collections.defaultdict(list), []
    for L, idx in sorted(by_len.items()):
        bsz = max(1, tok_budget // L)
        if max_rows:
            bsz = min(bsz, max_rows)
        for j in range(0, len(idx), bsz):
            chunk = idx[j:j + bsz]
            res = read_batch(base_model, [seqs[n] for n in chunk], spec)
            for name, t in res.items():
                flat = t.reshape(t.shape[0], -1)
                if name in basis:
                    flat = flat.to(basis[name].dtype) @ basis[name]
                out[name].append(flat.float().half().cpu())
            order += chunk
    inv = torch.empty(len(order), dtype=torch.long)
    inv[torch.tensor(order)] = torch.arange(len(order))
    return {name: torch.cat(v)[inv] for name, v in out.items()}


def tiny_test():
    """CPU check on a random tiny Qwen 3.5: batching by length equals one-at-a-time, the cut prefix state equals the state
    inside a longer run, and the shapes are as documented."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                            linear_num_key_heads=2, linear_num_value_heads=4,
                            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    m = Qwen3_5ForCausalLM(cfg).eval()
    base = m.model
    seqs = [[int(t) for t in torch.randint(5, 500, (L,))] for L in (7, 9, 7, 12, 9)]
    spec = dict(recurrent=True, conv=True, kv_last=4, hidden_layers=[1, 3], hidden_last=2)
    batched = read_states(base, seqs, spec)
    single = {k: torch.cat([read_states(base, [s], spec)[k] for s in seqs]) for k in batched}
    err = max(float((batched[k].float() - single[k].float()).abs().max()) for k in batched)
    # a longer run: does the state at a cut equal the state of the cut prefix? (hidden state at position 6 of seq 0)
    long = seqs[0] + [11, 12, 13]
    h_long = base(input_ids=torch.tensor([long]), output_hidden_states=True).hidden_states[2][0, 6]
    h_cut = read_states(base, [seqs[0]], dict(recurrent=False, hidden_layers=[1], hidden_last=1))["h1"][0]
    print("names:", sorted(batched), "| shapes:", {k: tuple(v.shape) for k, v in list(batched.items())[:4]})
    print("batched vs single max |diff| (fp16):", round(err, 5), "| prefix-cut hidden vs long run:",
          round(float((h_long - h_cut.float()).abs().max()), 5))
    # de-rotation: a full-attention layer 0 sees only the tokens, so the same last 4 tokens at different absolute
    # positions must give identical de-rotated keys; and re-rotating back must recover the cached keys
    cfg2 = Qwen3_5TextConfig(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                             linear_num_key_heads=2, linear_num_value_heads=4, layer_types=["full_attention", "linear_attention"],
                             rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5,
                                                  mrope_section=[2, 1, 1], mrope_interleaved=True))
    b2 = Qwen3_5ForCausalLM(cfg2).eval().model
    tail = [21, 22, 23, 24]
    sa, sb = [7, 8, 9] + tail, [7, 8, 9, 10, 11, 12, 13, 14, 15] + tail
    sp = dict(recurrent=False, kv_last=4)
    raw_a, raw_b = read_states(b2, [sa], sp)["k0"], read_states(b2, [sb], sp)["k0"]
    da = read_states(b2, [sa], dict(sp, derotate_keys=True))["k0"]
    db = read_states(b2, [sb], dict(sp, derotate_keys=True))["k0"]
    back = rerotate_keys(da.view(1, 2, 4, 16).float(), torch.arange(-4, 0), torch.arange(3, 7), b2.rotary_emb)
    print("keys, same tokens at other positions: raw |diff|", round(float((raw_a.float() - raw_b.float()).abs().max()), 4),
          "| de-rotated |diff|", round(float((da.float() - db.float()).abs().max()), 5),
          "| round trip |diff|", round(float((back.reshape(1, -1) - raw_a.float()).abs().max()), 5))
    return err


def slot_test():
    """slot_ids on a real chat template is not available offline here; check the arithmetic with a stub tokenizer."""
    class Tok:
        pad_token_id = 0
        def apply_chat_template(self, msgs, **kw):
            return "<s>" + "".join(f"[{m['role']}]{m['content']}" for m in msgs) + "[assistant]"
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}
    t = Tok()
    msgs = [{"role": "system", "content": "You are a cat."}, {"role": "user", "content": "Hi"}]
    ids, n_fill, tr = slot_ids(t, msgs, "You are a cat.", 20, filler_text=".")
    pre = len("<s>[system]")
    assert len(ids) == pre + 20 and n_fill == 6 and not tr and "".join(map(chr, ids[-14:])) == "You are a cat."
    ids2, n2, tr2 = slot_ids(t, msgs, "You are a cat.", 8, filler_text=".")
    assert len(ids2) == pre + 8 and n2 == 0 and tr2
    neutral = [ord(c) for c in "Please answer clearly."]
    ids3, n3, _ = slot_ids(t, msgs, "You are a cat.", 20, filler_ids=neutral)
    assert ids3[pre:pre + 6] == neutral[:6] and "".join(map(chr, ids3[-14:])) == "You are a cat."
    print("slot_ids: ok")


if __name__ == "__main__":
    slot_test()
    tiny_test()
