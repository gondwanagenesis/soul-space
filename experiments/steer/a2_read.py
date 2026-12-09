"""Fingerprint reader with a conversation in the context (natures programme, stage A2: the reads of test 2).

The reader is fingerprint.read_fingerprints_v3 generalised from "a system prompt" to "a list of messages": the context
is the system block and any earlier user/assistant turns; the item is the final user turn. Prefixes (the rendered
history up to the last user turn) are grouped by exact length and run once per group; every (context, item) row takes
its context's prefix cache (fingerprint.select_cache) and runs only the item's suffix, grouped by exact suffix length.
The probability arithmetic is fingerprint's: first answer token, variants summed, renormalised, allowed mass kept.

    res = read_with_history(model, tok, contexts, items)   # {context key: {item id: {option: p, "mass": m}}}
"""

import collections
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (
    os.path.join(_HERE, "..", "atlas"),
    os.path.join(_HERE, "..", "..", "analysis", "x3-fingerprint"),
):
    _p = os.path.abspath(_p)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

import torch

import fingerprint as FP
import x3_battery as XB

VARIANTS = dict(XB.VARIANTS, C=("C", " C"), D=("D", " D"))


def split_history(tok, messages, user):
    """(prefix_ids, suffix_ids) split at the last user turn: the prefix is the rendered history, the suffix the item's
    user turn plus the generation prompt. messages may be empty."""
    msgs = list(messages) + [{"role": "user", "content": user}]
    rendered = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    i = rendered.rindex("<|im_start|>user")
    pre = tok(rendered[:i], add_special_tokens=False)["input_ids"]
    suf = tok(rendered[i:], add_special_tokens=False)["input_ids"]
    whole = tok(rendered, add_special_tokens=False)["input_ids"]
    assert pre + suf == whole, (
        "the prompt does not split cleanly at the final user turn"
    )
    return pre, suf


def _probs_from_logp(logp_row, item, variant_ids):
    """fingerprint.py's probability arithmetic for one row: variants summed, renormalised, mass kept."""
    raw = {
        opt: float(sum(math.exp(float(logp_row[t])) for t in variant_ids[opt]))
        for opt in item["options"]
    }
    mass = sum(raw.values())
    d = {
        opt: (raw[opt] / mass if mass > 0 else float("nan")) for opt in item["options"]
    }
    d["mass"] = mass
    return d


@torch.no_grad()
def read_with_history(
    model, tok, contexts, items, max_rows=64, max_prefix=64, timing=None
):
    """contexts: [{"key", "messages"}]; items: [{"id", "user", "options", ...}]. Returns
    {context key: {item id: {option: p, ..., "mass": m}}}. Contexts are grouped by exact prefix length (chunks of
    max_prefix); every (context, item) row is grouped by exact suffix length and batched up to max_rows rows, each row
    taking its context's prefix cache by index. No padding; an empty prefix runs the full suffix with no cache."""
    import time

    base = getattr(model.model, "language_model", model.model)
    lm_head = model.lm_head
    dev = next(base.parameters()).device
    used = {o for it in items for o in it["options"]}
    missing = used.difference(VARIANTS)
    assert not missing, "no token variants for options %s" % sorted(missing)
    variant_ids = FP.option_token_ids(tok, {o: VARIANTS[o] for o in used})
    for it in items:
        for opt in it["options"]:
            assert variant_ids.get(opt), (
                "item %r option %r has no single-token variant" % (it["id"], opt)
            )
    items_by_id = {it["id"]: it for it in items}
    assert len(items_by_id) == len(items), "duplicate item ids"
    # the prefix of a context is its rendered history; the item's suffix must be the same in every context
    first_user = items[0]["user"]
    pre_by_key = {}
    groups = collections.defaultdict(list)
    for c in contexts:
        pre, _ = split_history(tok, c["messages"], first_user)
        pre_by_key[c["key"]] = pre
        groups[len(pre)].append(c["key"])
    suffix = {}
    for it in items:
        seen = None
        for c in contexts:
            _, suf = split_history(tok, c["messages"], it["user"])
            if seen is None:
                seen = suf
            else:
                assert suf == seen, "item %r suffix depends on the context" % (
                    it["id"],
                )
        suffix[it["id"]] = seen
    probs = {c["key"]: {} for c in contexts}
    for plen, keys in sorted(groups.items()):
        for j in range(0, len(keys), max_prefix):
            chunk_keys = keys[j : j + max_prefix]
            Bc = len(chunk_keys)
            chunk = [(k, pre_by_key[k]) for k in chunk_keys]
            cache = (
                base(
                    input_ids=torch.tensor([p for _, p in chunk], device=dev),
                    use_cache=True,
                ).past_key_values
                if plen
                else None
            )
            rows_by_len = collections.defaultdict(list)
            for ci, (k, _) in enumerate(chunk):
                for it in items:
                    rows_by_len[len(suffix[it["id"]])].append((ci, it["id"]))
            for sl, rows_all in sorted(rows_by_len.items()):
                for kk in range(0, len(rows_all), max_rows):
                    rows = rows_all[kk : kk + max_rows]
                    t0 = time.time()
                    ids = torch.tensor([suffix[iid] for _, iid in rows], device=dev)
                    c2 = (
                        FP.select_cache(cache, Bc, [ci for ci, _ in rows])
                        if cache is not None
                        else None
                    )
                    o = base(input_ids=ids, past_key_values=c2, use_cache=True)
                    logp = torch.log_softmax(
                        lm_head(o.last_hidden_state[:, -1, :]).float(), dim=-1
                    )
                    for r, (ci, iid) in enumerate(rows):
                        key = chunk[ci][0]
                        probs[key][iid] = _probs_from_logp(
                            logp[r], items_by_id[iid], variant_ids
                        )
                    del o, c2
                    if timing is not None:
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        timing.append(
                            (len(rows), len(rows) * (plen + sl), time.time() - t0)
                        )
    return probs
