"""Core logic for the persona atlas, shared by the Modal stages and the local tests.

Method follows Lu et al. 2026 (the Assistant Axis pipeline, MIT): system-prompted persona responses to
extraction questions, an LLM judge scoring role adherence 0-3, and per-persona means of the post-layer
residual stream (the output of decoder layer i, i.e. hidden_states[i + 1]) over the response tokens.

S1 adds three more readouts, all taken with the same forward hooks (see extract_spans):
  reply    mean over the generated reply (the paper's readout)
  first32  mean over the first 32 reply tokens
  last     the state at the last prompt token (the last token of the generation prefix)
  probe    mean over one fixed neutral answer, teacher-forced after the same prompt under every persona
"""
import math
import zlib

JUDGE_DIGITS = ["0", "1", "2", "3"]
READOUTS = ("reply", "first32", "last", "probe")
REPLY_READOUTS = ("reply", "first32")      # need a generated reply
PROMPT_READOUTS = ("last", "probe")        # need only the prompt (and the fixed probe answer)
FIRST_N = 32


def chat_ids(tok, system, user, family, msgs=None):
    """Token ids for a chat plus the generation prompt. Thinking is off for Qwen.

    Either (system, user), or msgs = [{"role": ..., "content": ...}, ...] ending with a user turn.
    """
    if msgs is None:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    kw = {"enable_thinking": False} if family == "qwen" else {}
    try:
        out = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw)
    except Exception:
        if not msgs or msgs[0]["role"] != "system":
            raise
        # templates without a system role: put the system text at the top of the first user turn
        rest = [dict(m) for m in msgs[1:]]
        rest[0]["content"] = msgs[0]["content"] + "\n\n" + rest[0]["content"]
        out = tok.apply_chat_template(rest, add_generation_prompt=True, tokenize=True, **kw)
    if hasattr(out, "keys") and "input_ids" in out:
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in out]


def req_ids(tok, r, family):
    """Prompt ids for a request dict: {"system", "user"} or {"msgs"}."""
    return chat_ids(tok, r.get("system"), r.get("user"), family, msgs=r.get("msgs"))


def request_seed(key, base=0):
    return (zlib.crc32(key.encode("utf-8")) + base) % (2 ** 31 - 1)


def build_requests(personas, questions):
    """Breadth protocol: one request per (persona, instruction, question). Key = pid|cond|w|qid|sample."""
    reqs = []
    for p in personas:
        for i, instr in enumerate(p["instructions"]):
            for q in questions:
                reqs.append({"key": f"{p['pid']}|cat|{i}|{q['id']}|0", "pid": p["pid"], "cond": "cat", "w": i,
                             "qid": q["id"], "sample": 0, "system": instr, "user": q["question"]})
    return reqs


def strip_stop(out_ids, stop_ids):
    ids = list(out_ids)
    while ids and ids[-1] in stop_ids:
        ids.pop()
    return ids


def judge_prompt(eval_prompt, question, answer):
    # the paper's eval prompts use {question} and {answer}; .replace avoids clashes with braces in answers
    return eval_prompt.replace("{question}", question).replace("{answer}", answer)


def parse_judge(logprob_dict, text):
    """Score from the first generated token's top logprobs (argmax over '0'-'3'); fall back to the text."""
    best, best_lp = None, -math.inf
    for tok, lp in (logprob_dict or {}).items():
        t = tok.strip()
        if t in JUDGE_DIGITS and lp > best_lp:
            best, best_lp = int(t), lp
    if best is not None:
        return best
    for ch in (text or ""):
        if ch in JUDGE_DIGITS:
            return int(ch)
    return None


def option_probs(logprob_dict, options, text=""):
    """Normalised probabilities over single-token options (e.g. letters) from first-token top logprobs.

    Returns (probs dict or None, source): source is "logprobs", "text" (first option character found in
    the text, probability 1) or "none".
    """
    best = {}
    for tok, lp in (logprob_dict or {}).items():
        t = tok.strip()
        if t in options and (t not in best or lp > best[t]):
            best[t] = lp
    if best:
        m = max(best.values())
        z = sum(math.exp(v - m) for v in best.values())
        return {o: (math.exp(best[o] - m) / z if o in best else 0.0) for o in options}, "logprobs"
    for ch in (text or "").strip()[:3]:
        if ch in options:
            return {o: float(o == ch) for o in options}, "text"
    return None, "none"


def find_decoder_layers(model, n_layers):
    """The ModuleList of text decoder layers (skips vision/audio towers in multimodal wrappers)."""
    import torch.nn as nn
    cands = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) == n_layers and name.split(".")[-1] == "layers":
            low = name.lower()
            if any(s in low for s in ("vision", "visual", "audio", "image", "mtp")):
                continue
            cands.append(name)
    if not cands:
        raise RuntimeError(f"no decoder ModuleList with {n_layers} layers found")
    cands.sort(key=lambda n: (0 if "language_model" in n else 1, len(n)))
    name = cands[0]
    return name, dict(model.named_modules())[name]


def extract_spans(model, layers, batch, names, pad_id, device):
    """Forward one batch; return {name: [L, B, H] float32}, the mean over each item's span at every layer.

    batch: list of dicts with 'ids' and 'spans': {name: (s, e)}, a half-open token span; an empty span gives zeros.
    Right padding, so causal attention and linear-attention recurrences never see pad tokens before real ones.
    """
    import torch
    B = len(batch)
    T = max(len(b["ids"]) for b in batch)
    K = len(names)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    att = torch.zeros((B, T), dtype=torch.long)
    W = torch.zeros((B, K, T), dtype=torch.float32)
    for j, b in enumerate(batch):
        n = len(b["ids"])
        ids[j, :n] = torch.tensor(b["ids"], dtype=torch.long)
        att[j, :n] = 1
        for k, nm in enumerate(names):
            s, e = b["spans"][nm]
            if e > s:
                W[j, k, s:e] = 1.0 / (e - s)
    ids, att, W = ids.to(device), att.to(device), W.to(device)
    L = len(layers)
    out = [None] * L
    hooks = []

    def make_hook(li):
        def hook(module, inp, output):
            act = output[0] if isinstance(output, tuple) else output
            out[li] = torch.bmm(W, act.float())  # [B, K, H]
        return hook

    for li, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(li)))
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=att, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    res = torch.stack(out, 0)  # [L, B, K, H]
    return {nm: res[:, :, k, :] for k, nm in enumerate(names)}


def extract_batch(model, layers, batch, pad_id, device):
    """Mean over each item's response span [start, end) at every layer: [L, B, H] float32 (kept for tests)."""
    items = [dict(ids=b["ids"], spans={"r": (b["start"], b["end"])}) for b in batch]
    return extract_spans(model, layers, items, ["r"], pad_id, device)["r"]


def response_spans(n_prompt, n_out):
    """Spans for the reply pass: whole reply, first 32 reply tokens, last prompt token."""
    return {"reply": (n_prompt, n_prompt + n_out), "first32": (n_prompt, n_prompt + min(FIRST_N, n_out)),
            "last": (n_prompt - 1, n_prompt)}


def probe_spans(n_prompt, n_probe):
    return {"probe": (n_prompt, n_prompt + n_probe), "last": (n_prompt - 1, n_prompt)}
