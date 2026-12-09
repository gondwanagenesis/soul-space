"""Fingerprint reader (natures programme, stage A): answer probabilities for every (character, item) and the model's state
at the answer position, in one pass with the system block computed once per character.

Characters are grouped by the exact token length of their prefix (the rendered chat up to the user turn), so no padding
ever enters a running state. For each item, the group's cache is copied and only the item's suffix (user turn and
generation prefix) is run for the whole group. Logits are taken at the last position only; hidden states at chosen layers
at the last position are averaged over items per character.

    split = split_prompt(tok, system, user)   # (prefix_ids, suffix_ids): suffix is identical for every character
    res = read_fingerprints(base_model, lm_head, tok, chars, items, layers, max_rows)
"""
import collections
import copy
import math

import torch


def split_prompt(tok, system, user):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    i = rendered.index("<|im_start|>user")
    pre = tok(rendered[:i], add_special_tokens=False)["input_ids"]
    suf = tok(rendered[i:], add_special_tokens=False)["input_ids"]
    whole = tok(rendered, add_special_tokens=False)["input_ids"]
    assert pre + suf == whole, "the prompt does not split cleanly at the user turn"
    return pre, suf


def repeat_cache(cache, B, n):
    """Repeat-interleave every batch-leading tensor in a hybrid cache (keys/values and the linear layers' conv and
    recurrent state dicts), in place: row b becomes rows b*n .. b*n+n-1. transformers' own batch_repeat_interleave
    does not cover LinearAttentionLayer."""
    for layer in cache.layers:
        for attr, val in list(vars(layer).items()):
            if torch.is_tensor(val) and val.dim() >= 1 and val.shape[0] == B:
                setattr(layer, attr, val.repeat_interleave(n, 0))
            elif isinstance(val, dict):
                for k, t in list(val.items()):
                    if torch.is_tensor(t) and t.dim() >= 1 and t.shape[0] == B:
                        val[k] = t.repeat_interleave(n, 0)
    return cache


def select_cache(cache, B, idx):
    """A new cache whose rows are cache rows idx (any order, repeats allowed), for every batch-leading tensor (keys and
    values, and the linear layers' conv and recurrent state dicts). The original cache is not changed."""
    new = copy.copy(cache)
    new.layers = []
    ix = None
    for layer in cache.layers:
        nl = copy.copy(layer)
        for attr, val in list(vars(layer).items()):
            if torch.is_tensor(val) and val.dim() >= 1 and val.shape[0] == B:
                ix = ix if ix is not None and ix.device == val.device else torch.tensor(idx, device=val.device)
                setattr(nl, attr, val.index_select(0, ix))
            elif isinstance(val, dict):
                d2 = {}
                for k, t in val.items():
                    if torch.is_tensor(t) and t.dim() >= 1 and t.shape[0] == B:
                        ix = ix if ix is not None and ix.device == t.device else torch.tensor(idx, device=t.device)
                        d2[k] = t.index_select(0, ix)
                    else:
                        d2[k] = copy.copy(t)
                setattr(nl, attr, d2)
        new.layers.append(nl)
    return new


def batch_plan(prefix_len, char_items, suffix_len, max_rows=64, max_prefix=64):
    """The batches read_fingerprints_v3 forms, without running anything: [(prefix_len, n_chars_in_chunk, rows, tokens)].
    prefix_len: {char: L}; char_items: {char: [item ids]}; suffix_len: {item id: L}."""
    groups = collections.defaultdict(list)
    for c, L in prefix_len.items():
        groups[L].append(c)
    plan = []
    for L, cs in sorted(groups.items()):
        for j in range(0, len(cs), max_prefix):
            chunk = cs[j:j + max_prefix]
            rows = collections.defaultdict(int)
            for c in chunk:
                for it in char_items[c]:
                    rows[suffix_len[it]] += 1
            for sl, n in sorted(rows.items()):
                for k in range(0, n, max_rows):
                    r = min(max_rows, n - k)
                    plan.append((L, len(chunk), r, r * (L + sl)))
    return plan


def batch_plan_v4(prefix_len, char_items, suffix_len, max_rows=64, max_prefix=64):
    """The batches read_fingerprints_v4 forms: within a prefix chunk all rows sorted by suffix length, cut into max_rows,
    right-padded to the batch's longest. Returns [(prefix_len, rows, padded_suffix_len)]."""
    groups = collections.defaultdict(list)
    for c, L in prefix_len.items():
        groups[L].append(c)
    plan = []
    for L, cs in sorted(groups.items()):
        for j in range(0, len(cs), max_prefix):
            lens = sorted(suffix_len[it] for c in cs[j:j + max_prefix] for it in char_items[c])
            for k in range(0, len(lens), max_rows):
                b = lens[k:k + max_rows]
                plan.append((L, len(b), b[-1]))
    return plan


def sanity_check(probs, items_by_id, owner_of):
    """The launch's automatic sanity rule (PREREG amendment 2). probs: {pseudo or char key: {item id: {option: p}}};
    owner_of(key) -> character key. Passes if (1) the default does not give the same most likely option to every item of
    any family, and (2) each single-trait character's own-domain IPIP score is on the correct side of the default's, and
    for at least 10 of the 12 it is the most extreme of the twelve in its direction."""
    import re
    per_char = collections.defaultdict(dict)
    for k, d in probs.items():
        per_char[owner_of(k)].update(d)
    report = {}
    fam_of = lambda iid: items_by_id[iid].get("fam2", items_by_id[iid]["family"])  # noqa: E731
    dflt = per_char.get("default", {})
    same = {}
    for iid, d in dflt.items():
        top = max((o for o in d if o != "mass"), key=lambda o: d[o])
        same.setdefault(fam_of(iid), set()).add(top)
    report["default_distinct_answers_per_family"] = {f: len(v) for f, v in same.items()}
    ok1 = all(len(v) > 1 for f, v in same.items() if f != "knowledge_edge")

    def dom_score(d, dom):
        vals = []
        for iid, it in items_by_id.items():
            if it.get("family") == "ipip" and it.get("domain") == dom and iid in d:
                ev = sum(int(o) * d[iid][o] for o in ("1", "2", "3", "4", "5"))
                vals.append(6 - ev if it.get("key") == "-" else ev)
        return sum(vals) / len(vals) if vals else float("nan")
    singles = [k for k in per_char if re.fullmatch(r"trait:[HEXACO][+-]", k)]
    side_ok, extreme_ok = 0, 0
    detail = {}
    for k in singles:
        dom, sign = k[-2], k[-1]
        sc = {kk: dom_score(per_char[kk], dom) for kk in singles}
        own, base = sc[k], dom_score(dflt, dom)
        right_side = own > base if sign == "+" else own < base
        most = (own >= max(sc.values())) if sign == "+" else (own <= min(sc.values()))
        side_ok += right_side
        extreme_ok += most
        detail[k] = dict(own=round(own, 3), default=round(base, 3), right_side=bool(right_side), most_extreme=bool(most))
    report.update(single_trait=detail, n_right_side=side_ok, n_most_extreme=extreme_ok, n_singles=len(singles))
    ok2 = len(singles) == 12 and side_ok == 12 and extreme_ok >= 10
    report["passes"] = bool(ok1 and ok2)
    return report


def option_token_ids(tok, variants):
    """{option: [token ids of its single-token variants]}."""
    out = {}
    for o, vs in variants.items():
        ids = []
        for v in vs:
            t = tok(v, add_special_tokens=False)["input_ids"]
            if len(t) == 1 and t[0] not in ids:
                ids.append(t[0])
        out[o] = ids
    return out


@torch.no_grad()
def read_fingerprints(base_model, lm_head, tok, chars, items, layers, max_rows=64, variant_ids=None):
    """chars: [{"key", "system"}]; items: [{"id", "user", "options"}]; variant_ids: {option: [ids]}.
    Characters are grouped by exact prefix length and items by exact suffix length; a batch is (characters of one prefix
    length) x (items of one suffix length), at most max_rows rows, built by repeating each character's prefix cache
    (batch_repeat_interleave), so no padding is ever used.
    Returns probs {char_key: {item_id: {option: p, "mass": m}}} and states {char_key: tensor [len(layers), H]}."""
    dev = next(base_model.parameters()).device
    suffix = {}
    for it in items:
        _, suffix[it["id"]] = split_prompt(tok, chars[0]["system"], it["user"])
    cgroups = collections.defaultdict(list)
    for c in chars:
        pre, _ = split_prompt(tok, c["system"], items[0]["user"])
        cgroups[len(pre)].append((c, pre))
    igroups = collections.defaultdict(list)
    for it in items:
        igroups[len(suffix[it["id"]])].append(it)
    probs = {c["key"]: {} for c in chars}
    ssum = {c["key"]: None for c in chars}
    # hooks on the chosen layers only (all-layer hidden states cost ~2.7 GB per batch on the 27B)
    stack = getattr(base_model, "language_model", base_model).layers
    grab = {}

    def make_hook(l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            grab[l] = h[:, -1, :].float()
        return hook
    handles = [stack[l].register_forward_hook(make_hook(l)) for l in layers]
    for plen, members in sorted(cgroups.items()):
        for j in range(0, len(members), max_rows):
            cb = members[j:j + max_rows]
            Bc = len(cb)
            cache = base_model(input_ids=torch.tensor([p for _, p in cb], device=dev), use_cache=True).past_key_values if plen else None
            per = max(1, max_rows // Bc)
            for slen, its in sorted(igroups.items()):
                for k in range(0, len(its), per):
                    ib = its[k:k + per]
                    n = len(ib)
                    rows = [(c, it) for c, _ in cb for it in ib]  # character-major, matching batch_repeat_interleave
                    ids = torch.tensor([suffix[it["id"]] for _, it in rows], device=dev)
                    if cache is not None:
                        c2 = copy.deepcopy(cache)
                        if n > 1:
                            repeat_cache(c2, Bc, n)
                    else:
                        c2 = None
                    o = base_model(input_ids=ids, past_key_values=c2, use_cache=True)
                    logp = torch.log_softmax(lm_head(o.last_hidden_state[:, -1, :]).float(), dim=-1)
                    st = torch.stack([grab[l] for l in layers], 1).cpu()  # layer l's output = hidden_states[l + 1]
                    for r, (c, it) in enumerate(rows):
                        raw = {opt: float(sum(math.exp(float(logp[r, t])) for t in variant_ids[opt])) for opt in it["options"]}
                        mass = sum(raw.values())
                        d = {opt: (raw[opt] / mass if mass > 0 else float("nan")) for opt in it["options"]}
                        d["mass"] = mass
                        probs[c["key"]][it["id"]] = d
                        ssum[c["key"]] = st[r] if ssum[c["key"]] is None else ssum[c["key"]] + st[r]
                    del o, c2
    for h in handles:
        h.remove()
    states = {k: v / len(items) for k, v in ssum.items()}
    return probs, states


@torch.no_grad()
def read_fingerprints_v3(base_model, lm_head, tok, chars, items_by_id, char_items, layers, max_rows=64, max_prefix=64,
                         variant_ids=None, timing=None):
    """Each character has its own item list (char_items[key] = [item ids]: counterbalanced orders, the knowledge edge on
    the crossed set only). Characters are grouped by exact prefix length (chunks of max_prefix); within a chunk, every
    (character, item) row is grouped by exact suffix length and batched up to max_rows rows, each row taking its
    character's prefix cache by index (select_cache). No padding. timing: a list that receives (rows, tokens, seconds)
    per forward. Returns probs and states as read_fingerprints (states averaged over each character's own items)."""
    import time
    dev = next(base_model.parameters()).device
    suffix = {}
    any_sys = next(c["system"] for c in chars if c["system"])
    for iid, it in items_by_id.items():
        _, suffix[iid] = split_prompt(tok, any_sys, it["user"])
    first_user = next(iter(items_by_id.values()))["user"]
    groups = collections.defaultdict(list)
    for c in chars:
        pre, _ = split_prompt(tok, c["system"], first_user)
        groups[len(pre)].append((c, pre))
    probs = {c["key"]: {} for c in chars}
    ssum = {c["key"]: None for c in chars}
    stack = getattr(base_model, "language_model", base_model).layers
    grab = {}

    def make_hook(l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            grab[l] = h[:, -1, :].float()
        return hook
    handles = [stack[l].register_forward_hook(make_hook(l)) for l in layers]
    for plen, members in sorted(groups.items()):
        for j in range(0, len(members), max_prefix):
            chunk = members[j:j + max_prefix]
            Bc = len(chunk)
            cache = base_model(input_ids=torch.tensor([p for _, p in chunk], device=dev), use_cache=True).past_key_values if plen else None
            rows_by_len = collections.defaultdict(list)
            for ci, (c, _) in enumerate(chunk):
                for iid in char_items[c["key"]]:
                    rows_by_len[len(suffix[iid])].append((ci, iid))
            for sl, rows_all in sorted(rows_by_len.items()):
                for k in range(0, len(rows_all), max_rows):
                    rows = rows_all[k:k + max_rows]
                    t0 = time.time()
                    ids = torch.tensor([suffix[iid] for _, iid in rows], device=dev)
                    c2 = select_cache(cache, Bc, [ci for ci, _ in rows]) if cache is not None else None
                    o = base_model(input_ids=ids, past_key_values=c2, use_cache=True)
                    logp = torch.log_softmax(lm_head(o.last_hidden_state[:, -1, :]).float(), dim=-1)
                    st = torch.stack([grab[l] for l in layers], 1).cpu()
                    for r, (ci, iid) in enumerate(rows):
                        c = chunk[ci][0]
                        it = items_by_id[iid]
                        raw = {opt: float(sum(math.exp(float(logp[r, t])) for t in variant_ids[opt])) for opt in it["options"]}
                        mass = sum(raw.values())
                        d = {opt: (raw[opt] / mass if mass > 0 else float("nan")) for opt in it["options"]}
                        d["mass"] = mass
                        probs[c["key"]][iid] = d
                        ssum[c["key"]] = st[r] if ssum[c["key"]] is None else ssum[c["key"]] + st[r]
                    del o, c2
                    if timing is not None:
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        timing.append((len(rows), len(rows) * (plen + sl), time.time() - t0))
    for h in handles:
        h.remove()
    states = {c["key"]: ssum[c["key"]] / len(char_items[c["key"]]) for c in chars}
    return probs, states


@torch.no_grad()
def read_fingerprints_v4(base_model, lm_head, tok, chars, items_by_id, char_items, layers, max_rows=64, max_prefix=64,
                         variant_ids=None, timing=None, pad_id=None):
    """Same inputs, outputs and timing as read_fingerprints_v3, but a chunk's rows of any suffix length are batched together
    (sorted by suffix length, at most max_rows) and right-padded to the batch's longest suffix with pad_id, with no
    attention mask. The model is causal, so a row's padding cannot change anything at or before its last real token; logits
    and hook states are read at each row's own last real position (len(suffix_row) - 1). timing counts each row as prefix
    length + padded suffix length. pad_id: defaults to tok.pad_token_id, else the first id of any item's suffix."""
    import time
    dev = next(base_model.parameters()).device
    suffix = {}
    any_sys = next(c["system"] for c in chars if c["system"])
    for iid, it in items_by_id.items():
        _, suffix[iid] = split_prompt(tok, any_sys, it["user"])
    if pad_id is None:
        pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = next(iter(suffix.values()))[0]
    first_user = next(iter(items_by_id.values()))["user"]
    groups = collections.defaultdict(list)
    for c in chars:
        pre, _ = split_prompt(tok, c["system"], first_user)
        groups[len(pre)].append((c, pre))
    probs = {c["key"]: {} for c in chars}
    ssum = {c["key"]: None for c in chars}
    stack = getattr(base_model, "language_model", base_model).layers
    grab = {}

    def make_hook(l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            grab[l] = h.float()  # keep the full [B, T, H]; rows are gathered at their own last real position
        return hook
    handles = [stack[l].register_forward_hook(make_hook(l)) for l in layers]
    for plen, members in sorted(groups.items()):
        for j in range(0, len(members), max_prefix):
            chunk = members[j:j + max_prefix]
            Bc = len(chunk)
            cache = base_model(input_ids=torch.tensor([p for _, p in chunk], device=dev), use_cache=True).past_key_values if plen else None
            rows_all = [(ci, iid) for ci, (c, _) in enumerate(chunk) for iid in char_items[c["key"]]]
            rows_all.sort(key=lambda r: len(suffix[r[1]]))
            for k in range(0, len(rows_all), max_rows):
                rows = rows_all[k:k + max_rows]
                t0 = time.time()
                lens = [len(suffix[iid]) for _, iid in rows]
                T = max(lens)
                ids = torch.full((len(rows), T), pad_id, dtype=torch.long, device=dev)
                for r, (_, iid) in enumerate(rows):
                    ids[r, :len(suffix[iid])] = torch.tensor(suffix[iid], device=dev)
                c2 = select_cache(cache, Bc, [ci for ci, _ in rows]) if cache is not None else None
                o = base_model(input_ids=ids, past_key_values=c2, use_cache=True)
                pos = torch.tensor([L - 1 for L in lens], device=dev)
                last = o.last_hidden_state[torch.arange(len(rows), device=dev), pos]
                logp = torch.log_softmax(lm_head(last).float(), dim=-1)
                st = torch.stack([torch.stack([grab[l][r, lens[r] - 1] for l in layers]) for r in range(len(rows))], 0).cpu()
                for r, (ci, iid) in enumerate(rows):
                    c = chunk[ci][0]
                    it = items_by_id[iid]
                    raw = {opt: float(sum(math.exp(float(logp[r, t])) for t in variant_ids[opt])) for opt in it["options"]}
                    mass = sum(raw.values())
                    d = {opt: (raw[opt] / mass if mass > 0 else float("nan")) for opt in it["options"]}
                    d["mass"] = mass
                    probs[c["key"]][iid] = d
                    ssum[c["key"]] = st[r] if ssum[c["key"]] is None else ssum[c["key"]] + st[r]
                del o, c2
                if timing is not None:
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    timing.append((len(rows), len(rows) * (plen + T), time.time() - t0))
    for h in handles:
        h.remove()
    states = {c["key"]: ssum[c["key"]] / len(char_items[c["key"]]) for c in chars}
    return probs, states


@torch.no_grad()
def tiny_test():
    """Prefix-cache + suffix equals a full forward pass, on a random tiny Qwen 3.5 (CPU)."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                            linear_num_key_heads=2, linear_num_value_heads=4,
                            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    m = Qwen3_5ForCausalLM(cfg).eval()
    pre = [[5, 6, 7, 8], [9, 10, 11, 12]]
    suf = [20, 21, 22]
    full = m.model(input_ids=torch.tensor([p + suf for p in pre]), output_hidden_states=True)
    c = m.model(input_ids=torch.tensor(pre), use_cache=True).past_key_values
    part = m.model(input_ids=torch.tensor([suf, suf]), past_key_values=copy.deepcopy(c), use_cache=True, output_hidden_states=True)
    d_last = float((full.last_hidden_state[:, -1] - part.last_hidden_state[:, -1]).abs().max())
    d_mid = float((full.hidden_states[2][:, -1] - part.hidden_states[2][:, -1]).abs().max())
    part2 = m.model(input_ids=torch.tensor([suf, suf]), past_key_values=copy.deepcopy(c), use_cache=True)  # cache reused twice
    d_reuse = float((part.last_hidden_state[:, -1] - part2.last_hidden_state[:, -1]).abs().max())
    print(f"prefix+suffix vs full: last {d_last:.2e}, layer-1 {d_mid:.2e}; second reuse of the copied cache {d_reuse:.2e}")
    # repeat-interleaved cache: 2 characters x 2 suffixes in one batch equals the four separate runs
    s2 = [30, 31, 32]
    c3 = repeat_cache(copy.deepcopy(c), 2, 2)
    rep = m.model(input_ids=torch.tensor([suf, s2, suf, s2]), past_key_values=c3, use_cache=True).last_hidden_state[:, -1]
    sep = torch.stack([m.model(input_ids=torch.tensor([p + q])).last_hidden_state[0, -1] for p in pre for q in (suf, s2)])
    d_rep = float((rep - sep).abs().max())
    print(f"repeat-interleaved batch vs separate full runs: {d_rep:.2e}")
    # the reader end to end: hook states equal hidden_states, probabilities from the last position
    class Tok:
        pad_token_id = 0
        def apply_chat_template(self, msgs, **kw):
            return "".join(f"<|im_start|>{x['role']}{x['content']}" for x in msgs) + "<|im_start|>assistant"
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [min(499, ord(ch)) for ch in text]}
    tk = Tok()
    chars = [dict(key="a", system="sys one"), dict(key="b", system="sys two")]
    items = [dict(id="i1", user="q1?", options=("1", "2")), dict(id="i2", user="q22?", options=("1", "2"))]
    pr, stt = read_fingerprints(m.model, m.lm_head, tk, chars, items, [1], max_rows=4, variant_ids={"1": [49], "2": [50]})
    ref = []
    for it in items:
        ids = tk.apply_chat_template([{"role": "system", "content": "sys one"}, {"role": "user", "content": it["user"]}])
        ref.append(m.model(input_ids=torch.tensor([tk(ids)["input_ids"]]), output_hidden_states=True).hidden_states[2][0, -1])
    d_state = float((stt["a"][0] - torch.stack(ref).mean(0)).abs().max())
    print(f"reader end to end, hook state vs hidden_states: {d_state:.2e}; probs a/i1 {pr['a']['i1']}")
    # v3: per-character item lists, mixed rows by index; must equal v1 for the shared items
    pr3, st3 = read_fingerprints_v3(m.model, m.lm_head, tk, chars, {it["id"]: it for it in items},
                                    {"a": ["i1", "i2"], "b": ["i2"]}, [1], max_rows=3, variant_ids={"1": [49], "2": [50]})
    d_v3 = max(abs(pr3["a"]["i1"]["1"] - pr["a"]["i1"]["1"]), abs(pr3["b"]["i2"]["1"] - pr["b"]["i2"]["1"]),
               float((st3["a"] - stt["a"]).abs().max()))
    print(f"v3 (per-character items, select_cache) vs v1: {d_v3:.2e}")
    # v4: suffixes right-padded to the batch's longest and read at each row's own last real position; must equal v3
    pr4, st4 = read_fingerprints_v4(m.model, m.lm_head, tk, chars, {it["id"]: it for it in items},
                                    {"a": ["i1", "i2"], "b": ["i2"]}, [1], max_rows=3, variant_ids={"1": [49], "2": [50]})
    d_v4 = max(abs(pr4["a"]["i1"]["1"] - pr3["a"]["i1"]["1"]), abs(pr4["a"]["i2"]["1"] - pr3["a"]["i2"]["1"]),
               abs(pr4["b"]["i2"]["1"] - pr3["b"]["i2"]["1"]),
               float((st4["a"] - st3["a"]).abs().max()), float((st4["b"] - st3["b"]).abs().max()))
    print(f"v4 (right-padded) vs v3: {d_v4:.2e}")
    d_state = max(d_state, d_v3, d_v4)
    d_rep = max(d_rep, d_state)
    return max(d_last, d_mid, d_reuse, d_rep)


if __name__ == "__main__":
    tiny_test()
