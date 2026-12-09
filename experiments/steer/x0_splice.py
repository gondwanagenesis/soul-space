"""X0's writing side (README, S2b part D and "The I-code's definition"): splice an I-code into a receiver's cache at the
cut, fit the shrinking basis, and turn coordinates back into states (the training-free decoder for summon-by-splice).

The reading side is the map side's experiments/atlas/icode.py, imported read-only (span_prefix_ids, read_batch,
read_states, rerotate_keys): one reader for both sides.

The I-code is the cache at the cut (the end of the span's text, its final period; before <|im_end|> in a system block):
    rec{i}   [heads, k_dim, v_dim]     linear-attention layer i: recurrent state
    conv{i}  [conv_dim, kernel]        linear-attention layer i: convolution state (as the cache keeps it)
    k{i}     [kv_heads, 4, head_dim]   full-attention layer i: keys at the text's last four tokens, de-rotated to
                                       cut-relative positions -4..-1 (re-rotated to the receiver's positions here)
    v{i}     [kv_heads, 4, head_dim]   the values there, used as read
D4a splices rec/conv only; D4b splices all four kinds.

Basis, per state name: centred PCA from the Gram matrix of one block of names at a time (one prefill pass over the
fitting set per block, the block's states held on the device; all states are never held at once). Stored as
U [D, k] (orthonormal columns) and the mean mu [D]. Coordinates are what icode.read_states returns with the basis,
c = x @ U (the map side's codes, uncentred). Decoder:
    x_hat = U c + (mu - U U^T mu)        (== mu + U U^T (x - mu) for c = x @ U)
k = 512 is never stored: the projections the X0 cells need at every k (donors' states, outside shares) are made inside
the fit pass, layer by layer, while that layer's directions exist.
"""
import collections, math, os, sys, time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ATLAS = os.path.join(_HERE, "..", "atlas")
if os.path.isdir(_ATLAS) and _ATLAS not in sys.path:
    sys.path.append(_ATLAS)
import icode  # noqa: E402  (the map side's reader, read-only)

ICODE_SPEC = dict(recurrent=True, conv=True, kv_last=4, derotate_keys=True)
KINDS = ("rec", "conv", "k", "v")


def kind(name):
    for k in KINDS:
        if name.startswith(k) and name[len(k):].isdigit():
            return k, int(name[len(k):])
    raise ValueError(name)


def check_revision(path, revision):
    """Refuse a snapshot folder whose commit is not the configured revision (the full 40-character hash). Two
    abliterated uploads of the 27B exist (d42ca89, 17 Aug; 739e3c5b..., 24 Aug) and 6 of 18 weight files differ."""
    got = os.path.basename(os.path.normpath(path))
    if not revision or got != revision:
        raise ValueError(f"model snapshot {got!r} is not the configured revision {revision!r}; refusing to open it")
    return path


def pinned_snapshot(repo, revision, local_files_only=True, cache_dir=None, allow_patterns=None):
    """The snapshot folder of repo at exactly `revision`, from the local cache (never 'main'), checked."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo, revision=revision, local_files_only=local_files_only, cache_dir=cache_dir,
                             allow_patterns=allow_patterns)
    return check_revision(path, revision)


def base_model(eng):
    """The decoder stack icode reads from (CausalLM.model; a multimodal wrapper is handled by icode)."""
    return eng.model.model


def text_model(eng):
    return icode._text_model(base_model(eng))


# ---------------------------------------------------------------------------------------------- reading helpers
def state_shapes(base, ids, spec=ICODE_SPEC):
    """{name: shape without the batch axis} from one read (ids: any sequence at least kv_last long)."""
    return {n: tuple(t.shape[1:]) for n, t in icode.read_batch(base, [ids], spec).items()}


def unflatten(codes, shapes, i=None):
    """read_states output {name: [N, D]} -> {name: [N, *shape]} (or one row i -> {name: [*shape]})."""
    if i is None:
        return {n: v.reshape(v.shape[0], *shapes[n]) for n, v in codes.items()}
    return {n: v[i].reshape(*shapes[n]) for n, v in codes.items()}


def read_icodes(base, seqs, tok_budget=4096, spec=ICODE_SPEC):
    """Raw I-codes (float16, CPU) of sequences cut at their span end, unflattened. Exact-length groups (icode).
    spec=kv_spec(n) reads D4c's keys and values at the last n positions instead."""
    if not seqs:
        return {}
    shapes = state_shapes(base, seqs[0], spec)
    return unflatten(icode.read_states(base, seqs, spec, tok_budget=tok_budget), shapes)


def kv_spec(n):
    """D4c: the full-attention keys and values at the span's n text positions (de-rotated), no linear-attention state."""
    return dict(recurrent=False, conv=False, kv_last=n, derotate_keys=True)


def select(states, kinds):
    return {n: v for n, v in states.items() if kind(n)[0] in kinds}


# ---------------------------------------------------------------------------------------------- the splice
@torch.no_grad()
def splice(cache, rows, states, P, rotary_emb):
    """Write one I-code into the given rows of a cache whose length is P (the cut). states: {name: tensor [*shape]}
    (keys de-rotated to -n..-1; they are re-rotated here to P-n..P-1). Names not given keep the receiver's own."""
    rows = list(rows)
    for name, x in states.items():
        knd, i = kind(name)
        layer = cache.layers[i]
        if knd == "rec":
            t = layer.recurrent_states[0]
            t[rows] = x.to(t.device, t.dtype)
        elif knd == "conv":
            t = layer.conv_states[0]
            t[rows] = x.to(t.device, t.dtype)
        else:
            t = layer.keys if knd == "k" else layer.values
            n = x.shape[-2]
            assert t.shape[2] == P, f"cache length {t.shape[2]} != cut {P}"
            v = x.to(t.device)
            if knd == "k":
                v = icode.rerotate_keys(v[None].float(), torch.arange(-n, 0), torch.arange(P - n, P), rotary_emb)[0]
            t[rows, :, P - n:P] = v.to(t.dtype)


@torch.no_grad()
def read_cache_icode(cache, P, rotary_emb, kv_last=4):
    """The I-code a cache holds at length P (row-batched, keys de-rotated as icode does): for write/read checks."""
    out = {}
    for i, layer in enumerate(cache.layers):
        if icode._is_linear(layer):
            out[f"rec{i}"] = layer.recurrent_states[0].clone()
            out[f"conv{i}"] = layer.conv_states[0].clone()
        else:
            n = kv_last
            k = layer.keys[:, :, P - n:P]
            out[f"k{i}"] = icode.rerotate_keys(k, torch.arange(P - n, P), torch.arange(-n, 0), rotary_emb)
            out[f"v{i}"] = layer.values[:, :, P - n:P].clone()
    return out


@torch.no_grad()
def decode(eng, out, cache, mask, cur_pos, B, T, max_new, top_p=None, ban_first_stop=True, first_logprobs=False,
           capture=None):
    """Engine.generate's decode loop, from a forward output whose cache already holds the whole prompt. capture: token
    ids whose logits are logged at every step (W2c); then returns (replies, first or None, [per step: [B, n] CPU])."""
    stops = torch.tensor(sorted(eng.stop_ids), device=eng.dev)
    logits = out.logits[:, -1].float()
    first = torch.log_softmax(logits, -1).cpu() if first_logprobs else None
    replies, done = [[] for _ in range(B)], [False] * B
    caps, cap_t = [], (torch.tensor(capture, device=eng.dev) if capture is not None else None)
    for step in range(max_new):
        if cap_t is not None:
            caps.append(logits[:, cap_t].cpu())
        if step == 0 and ban_first_stop:
            logits[:, stops] = -float("inf")
        nxt = logits.argmax(-1) if T <= 0 else eng._sample_rows(logits, T, top_p)
        is_stop, nl = torch.isin(nxt, stops).tolist(), nxt.tolist()
        for i in range(B):
            if not done[i]:
                if is_stop[i]:
                    done[i] = True
                else:
                    replies[i].append(nl[i])
        if all(done) or step == max_new - 1:
            break
        mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=eng.dev)], 1)
        cur_pos = cur_pos + 1
        out = eng._forward(eng.emb(nxt[:, None]), mask, cur_pos, cache, 1)
        logits = out.logits[:, -1].float()
    eng.tokens_generated += sum(len(r) for r in replies)
    if capture is not None:
        return replies, first, caps
    return (replies, first) if first_logprobs else replies


@torch.no_grad()
def generate_spliced(eng, prefix_ids, cont_ids, splices, T=0.7, max_new=60, top_p=None, first_logprobs=False,
                     return_cache=False, iv=None, prefix_rows=None):
    """Prefill each row's prompt up to the cut (prefix_ids for every row, or prefix_rows: one per row, all of length P),
    write each row's I-code (splices[r]: {name: state}, or None to keep the row's own), then prefill cont_ids
    (<|im_end|>\\n, the user turn and the generation prefix) on that cache and decode. Rows have equal lengths, so
    nothing is padded. iv (s2b_patch.IvX, absolute positions) acts on both prefill parts and not while decoding, so
    hook cells and splice cells share one batch and one decode loop."""
    rows = [list(r) for r in prefix_rows] if prefix_rows is not None else [list(prefix_ids)] * len(splices)
    B, P, C = len(rows), len(rows[0]), len(cont_ids)
    assert all(len(r) == P for r in rows) and len(splices) == B
    dev = eng.dev
    cache = eng._empty_cache()
    if iv is not None:
        iv.to(dev, eng.dtype)
        iv.offset = 0
    eng.iv, eng.phase, eng.cap = iv, "prefill", None
    try:
        x = torch.tensor(rows, device=dev)
        mask = torch.ones((B, P), dtype=torch.long, device=dev)
        pos = torch.arange(P, device=dev)[None].expand(B, -1)
        eng.model(inputs_embeds=eng.emb(x), attention_mask=mask, position_ids=pos, cache=cache, use_cache=True,
                  logits_to_keep=1)
        rot = text_model(eng).rotary_emb
        groups = collections.defaultdict(list)  # rows sharing one I-code are written together
        for r, st in enumerate(splices):
            if st:
                groups[id(st)].append(r)
        for r0 in groups.values():
            splice(cache, r0, splices[r0[0]], P, rot)
        if return_cache:
            return cache
        if iv is not None:
            iv.offset = P
        y = torch.tensor([list(cont_ids)] * B, device=dev)
        mask = torch.ones((B, P + C), dtype=torch.long, device=dev)
        pos = torch.arange(P, P + C, device=dev)[None].expand(B, -1)
        out = eng._forward(eng.emb(y), mask, pos, cache, 1)
        eng.iv, eng.phase = None, None  # nothing is applied while decoding
        return decode(eng, out, cache, mask, pos[:, -1:], B, T, max_new, top_p, first_logprobs=first_logprobs)
    finally:
        eng.iv, eng.phase, eng.cap = None, None, None


# ---------------------------------------------------------------------------------------------- the basis
def _length_groups(seqs, tok_budget, max_rows=10 ** 9):
    """Exact-length groups (no padding), at most tok_budget tokens and max_rows rows per batch. On the 27B a row's
    raw I-code is ~80-150 MB of device memory, so short spans are bounded by rows, not tokens."""
    by_len = collections.defaultdict(list)
    for n, s in enumerate(seqs):
        by_len[len(s)].append(n)
    for L, idx in sorted(by_len.items()):
        bsz = max(1, min(tok_budget // L, max_rows))
        for j in range(0, len(idx), bsz):
            yield idx[j:j + bsz]


def _blocks(dims, rows, block_gb):
    """Greedy blocks of state names whose held states (rows x D, 2 bytes) fit in block_gb."""
    cap, out, cur, used = block_gb * 1e9, [], [], 0
    for n, d in dims.items():
        b = rows * d * 2
        if cur and used + b > cap:
            out.append(cur)
            cur, used = [], 0
        cur.append(n)
        used += b
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def _pca_gram(X, kmax, chunk=1 << 16):
    """Centred PCA of X [N, D] (any float dtype, on device) through its N x N Gram matrix. Returns U [D, k] float32
    (orthonormal columns), mu [D] float32, eigenvalues [k] float64 and the total variance (sum of all eigenvalues)."""
    N, D = X.shape
    mu = torch.zeros(D, dtype=torch.float32, device=X.device)
    for d0 in range(0, D, chunk):
        mu[d0:d0 + chunk] = X[:, d0:d0 + chunk].float().mean(0)
    G = torch.zeros((N, N), dtype=torch.float64, device=X.device)
    for d0 in range(0, D, chunk):
        Xc = X[:, d0:d0 + chunk].float() - mu[d0:d0 + chunk]
        G += (Xc @ Xc.T).double()
    lam, V = torch.linalg.eigh(G)
    lam, V = lam.flip(0), V.flip(1)
    total = float(lam.clamp(min=0).sum())
    keep = int((lam > lam[0] * 1e-10).sum()) if lam[0] > 0 else 0
    k = min(kmax, keep)
    W = (V[:, :k] / lam[:k].sqrt()).float()
    U = torch.empty((D, k), dtype=torch.float32, device=X.device)
    for d0 in range(0, D, chunk):
        U[d0:d0 + chunk] = (X[:, d0:d0 + chunk].float() - mu[d0:d0 + chunk]).T @ W
    return U, mu, lam[:k].cpu(), total


@torch.no_grad()
def fit_basis(base, fit_seqs, kmax, keep_k=128, extra_seqs=(), proj_rows=(), ks=(32, 128, 512), block_gb=8.0,
              tok_budget=4096, max_rows=32, log=print, spec=ICODE_SPEC, on_name=None):
    """The I-code basis, fitted on fit_seqs (token ids cut at the span end), per state name.

    extra_seqs are read in the same passes but not fitted: for each, the share of its centred code that falls outside
    the top-k directions (k in ks), per name; extra rows listed in proj_rows (indices into extra_seqs) also get their
    states rebuilt at every k (mu + U_k U_k^T (x - mu)), for the D4b-k splices.
    Returns dict(basis={name: (U[:, :keep_k] float16 CPU, mu float32 CPU)}, ev={name: eigenvalues}, total={name: var},
    energy={name: (tot [n_extra], cap [n_extra, len(ks)])}, proj={k: {name: [len(proj_rows), *shape] float16 CPU}},
    shapes, passes, dims)."""
    dev = next(base.parameters()).device
    seqs = list(fit_seqs) + list(extra_seqs)
    nf, ne = len(fit_seqs), len(extra_seqs)
    if nf <= kmax:
        log(f"[basis] warning: {nf} fitting rows cannot give {kmax} directions; k is capped at {nf - 1}")
    probe = icode.read_batch(base, [seqs[0]], spec)
    shapes = {n: tuple(t.shape[1:]) for n, t in probe.items()}
    dims = {n: math.prod(s) for n, s in shapes.items()}
    del probe
    blocks = _blocks(dims, nf + ne, block_gb)
    ks = [k for k in ks]
    out = dict(basis={}, ev={}, total={}, energy={}, proj={k: {} for k in ks}, shapes=shapes, dims=dims,
               passes=len(blocks), k_eff={})
    proj_rows = list(proj_rows)
    order = list(_length_groups(seqs, tok_budget, max_rows))
    n_tok = sum(len(s) for s in seqs)
    cuda = dev.type == "cuda"
    out["pass_seconds"], out["read_seconds"] = [], []
    for bi, block in enumerate(blocks):
        t_pass = time.time()
        held = {n: torch.empty((nf + ne, dims[n]), dtype=torch.bfloat16, device=dev) for n in block}
        for chunk in order:  # raw states stay on the device: read, keep this block's names, drop the rest
            res = icode.read_batch(base, [seqs[j] for j in chunk], spec)
            idx = torch.tensor(chunk, device=dev)
            for n in block:
                held[n][idx] = res[n].reshape(len(chunk), -1).to(torch.bfloat16)
            del res
        if cuda:
            torch.cuda.synchronize()
        t_read = time.time() - t_pass
        for n in block:
            X = held.pop(n)
            U, mu, lam, total = _pca_gram(X[:nf], kmax)
            k_eff = U.shape[1]
            out["k_eff"][n] = k_eff
            if on_name is not None:  # streamed (stage 2's 38.6 GB compact basis): saved per name, only mu kept
                on_name(n, U, mu)
                out["basis"][n] = (None, mu.cpu())
            else:
                out["basis"][n] = (U[:, :keep_k].half().cpu(), mu.cpu())
            out["ev"][n], out["total"][n] = lam, total
            if ne:
                Xe = X[nf:].float() - mu
                Z = Xe @ U                                            # [ne, k_eff]
                tot = (Xe * Xe).sum(1)
                cum = (Z * Z).cumsum(1)
                cap = torch.stack([cum[:, min(k, k_eff) - 1] if k_eff else torch.zeros_like(tot) for k in ks], 1)
                out["energy"][n] = (tot.cpu(), cap.cpu())
                if proj_rows:
                    pr = torch.tensor(proj_rows, device=dev)
                    for k in ks:
                        kk = min(k, k_eff)
                        xh = mu + Z[pr, :kk] @ U[:, :kk].T
                        out["proj"][k][n] = xh.half().cpu().reshape(len(proj_rows), *shapes[n])
                del Xe, Z
            del X, U
        if cuda:
            torch.cuda.empty_cache()
        dt = time.time() - t_pass
        out["pass_seconds"].append(round(dt, 2))
        out["read_seconds"].append(round(t_read, 2))
        log(f"[basis] pass {bi + 1}/{len(blocks)} ({len(block)} states): read {t_read:.1f} s "
            f"({n_tok / max(t_read, 1e-9):.0f} tok/s, {nf + ne} rows), fit {dt - t_read:.1f} s")
    return out


def outside_shares(fit, names=None, ks=(32, 128, 512)):
    """Per extra row: share of its centred code (all names pooled) outside the top-k directions, for each k.
    Returns tensor [n_extra, len(ks)]."""
    names = names or list(fit["energy"])
    tot = sum(fit["energy"][n][0].double() for n in names)
    cap = sum(fit["energy"][n][1].double() for n in names)
    return (1 - cap / tot[:, None]).float()


def save_basis(path, fit, k):
    """npz with one [D, k] float16 matrix per state name (what icode.read_states projects with) and mu.<name>
    (float32): the map side's X2 loads it as the basis; the decoder uses both."""
    import numpy as np
    arrays = {}
    for n, (U, mu) in fit["basis"].items():
        arrays[n] = U[:, :k].numpy()
        arrays[f"mu.{n}"] = mu.numpy()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **arrays)


def load_basis(path, device="cpu"):
    """{name: (U [D, k], mu [D])} from save_basis's npz."""
    import numpy as np
    z = np.load(path)
    names = [f for f in z.files if not f.startswith("mu.")]
    return {n: (torch.tensor(z[n], device=device), torch.tensor(z[f"mu.{n}"], device=device)) for n in names}


# ---------------------------------------------------------------------------------------------- the decoder
@torch.no_grad()
def coords_to_states(coords, basis, shapes, k=None):
    """The training-free decoder: coordinates (as icode.read_states gives them with the basis, c = x @ U, any number
    of rows) -> I-code states ready for splice(). coords {name: [n, >=k]} -> {name: [n, *shape]} (float32)."""
    out = {}
    for n, c in coords.items():
        U, mu = basis[n]
        kk = k or U.shape[1]
        U = U[:, :kk].float()
        mu = mu.float().to(U.device)
        off = mu - U @ (U.T @ mu)
        x = c[:, :kk].float().to(U.device) @ U.T + off
        out[n] = x.reshape(x.shape[0], *shapes[n])
    return out


@torch.no_grad()
def project_states(states, basis, k=None):
    """mu + U_k U_k^T (x - mu) for unbatched states {name: [*shape]}: a code's rebuild through the basis."""
    out = {}
    for n, x in states.items():
        U, mu = basis[n]
        kk = k or U.shape[1]
        U = U[:, :kk].float()
        xc = x.reshape(-1).float().to(U.device) - mu.float().to(U.device)
        out[n] = (mu.float().to(U.device) + U @ (U.T @ xc)).reshape(x.shape)
    return out
