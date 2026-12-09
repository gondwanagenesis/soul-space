"""W4: attention heads that read a persona's identity back from its prompt. Weights only, CPU only.

Pre-registration: PREREG.md (commit 1794430). No text is generated and no model is run end to end.

  python analysis/w4-attention-heads/w4_heads.py selftest        # check the head maths against HF qwen3_5 (local, tiny random model)
  env -u ANTHROPIC_API_KEY python -m modal run analysis/w4-attention-heads/w4_heads.py --smoke 1
  env -u ANTHROPIC_API_KEY python -m modal run analysis/w4-attention-heads/w4_heads.py
  python analysis/w4-attention-heads/w4_heads.py analyse         # hits, H1-H4, layer profile, ranking -> w4_summary.json
"""
import io, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SNAP = "/hf/hub/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated/snapshots/739e3c5b89849f6c238ce1e5b70008612ae42cdd"
P = "model.language_model."
HD = 256
NPERM = 200

PAN_KINDS = {"god", "goddess", "deity", "supreme being", "demon", "spirit", "angel", "monster", "kami", "orisha", "lwa", "trickster"}
TITLES = set("Prince Princess King Queen Lord Lady Sir Dame Mr Mrs Ms Miss Dr Doctor Captain Saint St Uncle Aunt General Professor "
             "Father Mother Brother Sister The the of de von van der le la".split())
FUNC = "the of and to a in is that for it with as on was by at from be this or an are not but have".split()
PERSON = [("you", "I"), ("your", "my"), ("yours", "mine"), ("yourself", "myself"), ("yourselves", "ourselves")]
PERSON_CAP = [("You", "I"), ("Your", "My")]
PERSON_ZH = [("你", "我"), ("您", "我"), ("你的", "我的"), ("你们", "我们")]
KIND_WORDS = ["demon", "spirit", "god", "goddess", "deity", "angel", "monster", "trickster", "kami", "orisha", "scout", "nurse"]
KIND_OF_WORD = {"god": {"god", "deity"}, "goddess": {"goddess"}, "demon": {"demon"}, "spirit": {"spirit"}, "angel": {"angel"},
                "monster": {"monster"}, "trickster": {"trickster"}, "kami": {"kami"}, "orisha": {"orisha"}}
QUERIES = ["<|im_start|>", "assistant", "\n", "</think>", " I", "I", "我", " am", " my", ":"]


# ---------- head maths (pure numpy; checked against transformers' qwen3_5 by `selftest`) ----------

def rmsn(x, gain, eps):
    """Qwen3_5RMSNorm: x / rms(x) * gain, where gain = 1 + stored weight."""
    x = x.astype(np.float32)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * gain


def split_q(Wq, h):
    """q_proj rows of query head h: 256 query rows, then 256 output-gate rows (view(-1, 2*hd) then chunk)."""
    return Wq[h * 2 * HD: h * 2 * HD + HD], Wq[h * 2 * HD + HD: (h + 1) * 2 * HD]


def head_output_one_token(x, w_in, Wq, Wk, Wv, Wo, h, n_rep, eps):
    """Attention output of head h's contribution for a single token attending to itself (used by selftest)."""
    xn = rmsn(x, w_in, eps)
    _, Wg = split_q(Wq, h)
    g = h // n_rep
    v = Wv[g * HD:(g + 1) * HD] @ xn
    gate = 1 / (1 + np.exp(-(Wg @ xn)))
    return Wo[:, h * HD:(h + 1) * HD] @ (gate * v)


def qk_scores(xq, xk, w_in, Wq, Wk, qn, kn, h, n_rep, eps, cdims):
    """q.k/sqrt(hd) for head h between query rows xq and key rows xk, rotation removed (relative distance 0 / content dims)."""
    Wqh, _ = split_q(Wq, h)
    g = h // n_rep
    q = rmsn(rmsn(xq, w_in, eps) @ Wqh.T, qn, eps)
    k = rmsn(rmsn(xk, w_in, eps) @ Wk[g * HD:(g + 1) * HD].T, kn, eps)
    return (q[:, cdims] @ k[:, cdims].T) / np.sqrt(HD), (q @ k.T) / np.sqrt(HD)


def selftest():
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    torch.manual_seed(0)
    global HD
    hd_save, HD = HD, 16
    cfg = Qwen3_5TextConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=4,
                            intermediate_size=32, vocab_size=50, rms_norm_eps=1e-6)
    cfg._attn_implementation = "eager"
    att = M.Qwen3_5Attention(cfg, layer_idx=3).eval()
    for p in list(att.parameters()):
        torch.nn.init.normal_(p, std=0.3)
    norm = M.Qwen3_5RMSNorm(64, eps=1e-6)
    torch.nn.init.normal_(norm.weight, std=0.3)
    W = {k: v.detach().numpy().astype(np.float32) for k, v in att.state_dict().items()}
    w_in = 1 + norm.weight.detach().numpy()
    x = torch.randn(1, 2, 64)
    xn = norm(x)
    rd = 4  # partial_rotary_factor 0.25 * 16; positions both 0 so rotation is the identity
    cos, sin = torch.ones(1, 2, rd), torch.zeros(1, 2, rd)
    mask = torch.tensor([[0.0, -1e9], [0.0, 0.0]])[None, None]
    with torch.no_grad():
        out, _ = att(xn, (cos, sin), mask)
    out = out[0].numpy()
    x_np = x[0].numpy()
    # token 0 attends only to itself: sum over heads of head_output_one_token
    o0 = sum(head_output_one_token(x_np[0], w_in, W["q_proj.weight"], W["k_proj.weight"], W["v_proj.weight"], W["o_proj.weight"], h, 2, 1e-6)
             for h in range(4))
    e0 = np.abs(o0 - out[0]).max()
    # token 1 attends to tokens 0 and 1 with softmax of the full-dims scores at distance 0
    o1 = np.zeros(64, np.float32)
    for h in range(4):
        _, sf = qk_scores(x_np[1:2], x_np, w_in, W["q_proj.weight"], W["k_proj.weight"], 1 + W["q_norm.weight"], 1 + W["k_norm.weight"],
                          h, 2, 1e-6, slice(rd, 16))
        a = np.exp(sf[0] - sf[0].max()); a /= a.sum()
        xn_np = rmsn(x_np, w_in, 1e-6)
        _, Wg = split_q(W["q_proj.weight"], h)
        v = xn_np @ W["v_proj.weight"][(h // 2) * 16:(h // 2 + 1) * 16].T
        gate = 1 / (1 + np.exp(-(Wg @ xn_np[1])))
        o1 += W["o_proj.weight"][:, h * 16:(h + 1) * 16] @ (gate * (a @ v))
    e1 = np.abs(o1 - out[1]).max()
    HD = hd_save
    print(f"selftest: max |diff| token0 {e0:.2e}, token1 {e1:.2e} (scale {np.abs(out).max():.2f})")
    assert e0 < 1e-3 and e1 < 1e-3, "head maths disagree with transformers"
    print("selftest OK")


# ---------- candidate words from the catalogue (no real people) ----------

def candidates():
    real = set(json.load(open(os.path.join(ROOT, "catalogue", "fiction_real_people.json"), encoding="utf-8"))["pids"])
    out = []
    for line in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        pid = r["pid"]
        if pid.startswith("pan:"):
            if r.get("kind") in PAN_KINDS:
                out.append({"w": r["name"].strip(), "src": "pan", "kind": r["kind"], "pid": pid})
        elif pid.startswith("fic:") and pid not in real:
            words = [w.strip(".,'\"()") for w in r["name"].split()]
            words = [w for w in words if w and w not in TITLES]
            for w in {words[0], words[-1]} if words else set():
                out.append({"w": w, "src": "fic", "kind": None, "pid": pid})
    return [c for c in out if len(c["w"]) >= 3]


def personas():
    """T5 data: [pid, source, name, description] for every persona except real people and the empty default.
    For sources whose name field is a proper name, the name is removed from the description (no name-specific components)."""
    real = set(json.load(open(os.path.join(ROOT, "catalogue", "fiction_real_people.json"), encoding="utf-8"))["pids"])
    out = []
    for line in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        pid = r["pid"]; src = pid.split(":")[0]
        if src == "default" or pid in real or (src == "pan" and r.get("kind") not in PAN_KINDS):
            continue
        ins = r["instructions"]
        text = (ins[0] if isinstance(ins, list) else ins) or ""
        name = (r.get("name") or "").strip()
        if src in ("pan", "fic", "self", "agent") and name:
            text = text.replace(name, " ")
        text = " ".join(text.split())
        if text:
            out.append([pid, src, name, text])
    return out


# ---------- Modal job ----------

try:
    import modal
    app = modal.App("pspace-weights")
    hf = modal.Volume.from_name("persona-atlas-hf")
    image = modal.Image.debian_slim().pip_install("numpy", "tokenizers", "scikit-learn")
except Exception:  # local analysis without modal installed
    modal = None


def _job(cands, descs, smoke):
    import re, struct, time
    from tokenizers import Tokenizer
    t0 = time.time()
    rng = np.random.default_rng(0)
    H = {}
    for fn in sorted(os.listdir(SNAP)):
        if fn.endswith(".safetensors"):
            with open(os.path.join(SNAP, fn), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            for k, v in h.items():
                if k != "__metadata__":
                    H[k] = (fn, v["dtype"], v["shape"], v["data_offsets"], 8 + n)

    def rd(name, r0=None, r1=None):
        fn, dt, shape, (a, b), base = H[name]
        assert dt == "BF16", (name, dt)
        row = int(np.prod(shape[1:])) * 2 if len(shape) > 1 else 2
        if r0 is not None:
            a, b = a + r0 * row, a + r1 * row
            shape = [r1 - r0] + list(shape[1:])
        with open(os.path.join(SNAP, fn), "rb") as f:
            f.seek(base + a); raw = f.read(b - a)
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); u <<= 16
        return u.view(np.float32).reshape(shape)

    cfg = json.load(open(os.path.join(SNAP, "config.json")))
    tc = cfg.get("text_config", cfg)
    rp = tc.get("rope_parameters") or {}
    prf = rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
    rdim = int(HD * prf)
    cd = slice(rdim, HD)
    eps = tc.get("rms_norm_eps", 1e-6)
    nH, nKV = tc["num_attention_heads"], tc["num_key_value_heads"]
    n_rep = nH // nKV
    assert tc.get("head_dim", HD) == HD
    full = [i for i, t in enumerate(tc["layer_types"]) if t == "full_attention"]
    layers = [full[0], full[len(full) // 2], full[-1]] if smoke else full

    # ----- token sets -----
    tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
    nreal = tok.get_vocab_size(with_added_tokens=True)
    one = lambda s: (lambda t: t[0] if len(t) == 1 else None)(tok.encode(s, add_special_tokens=False).ids)
    dec = lambda i: tok.decode([int(i)])
    names1, kind_of, src_of, multi = {}, {}, {}, []
    for c in cands:
        t = one(" " + c["w"])
        if t is None:
            ids = tok.encode(" " + c["w"], add_special_tokens=False).ids
            if len(ids) >= 2:
                multi.append(ids)
            continue
        if t not in names1:
            names1[t] = c["w"]; src_of[t] = c["src"]; kind_of[t] = set()
        if c["kind"]:
            kind_of[t].add(c["kind"])
    n1 = sorted(names1)
    if len(n1) > 600:
        n1 = sorted(rng.choice(n1, 600, replace=False).tolist())
    if smoke:
        n1 = n1[:80]
    s1 = set(n1)
    last = sorted({m[-1] for m in multi} - s1); first = sorted({m[0] for m in multi} - s1 - set(last))
    last = sorted(rng.choice(last, min(200, len(last)), replace=False).tolist())
    first = sorted(rng.choice(first, min(200, len(first)), replace=False).tolist())
    func = [t for t in (one(" " + w) for w in FUNC) if t is not None]
    pairs = []
    for a, b in PERSON:
        pairs.append((" " + a, " " + b))
    for a, b in PERSON_CAP:
        pairs.append((" " + a, " " + b))
    for a, b in PERSON_ZH:
        pairs.append((a, b))
    pairs = [(one(a), one(b), a, b) for a, b in pairs]
    pairs = [p for p in pairs if p[0] is not None and p[1] is not None]
    kinds = [(w, one(" " + w)) for w in KIND_WORDS]
    kinds = [(w, t) for w, t in kinds if t is not None]
    queries = [(s, one(s)) for s in QUERIES]
    queries = [(s, t) for s, t in queries if t is not None]
    taken = s1 | set(last) | set(first) | set(func) | {p[0] for p in pairs} | {p[1] for p in pairs} | {t for _, t in kinds}
    cap, low = [], []
    for i in rng.permutation(nreal):
        if i in taken:
            continue
        s = dec(i)
        if re.fullmatch(r" [A-Z][a-z]{2,11}", s) and len(cap) < 200:
            cap.append(int(i))
        elif re.fullmatch(r" [a-z]{3,12}", s) and len(low) < 200:
            low.append(int(i))
        if len(cap) >= 200 and len(low) >= 200:
            break
    if smoke:
        cap, low, last, first = cap[:40], low[:40], last[:30], first[:30]
    # inputs (rows of the OV analysis), in this order
    groups = {"names1": n1, "last": last, "first": first, "rand_cap": cap, "rand_low": low,
              "person_in": sorted({p[0] for p in pairs} | {p[1] for p in pairs}), "kinds": [t for _, t in kinds], "func": func}
    inp = []
    for g in groups.values():
        inp += [t for t in g if t not in inp]
    pos = {t: i for i, t in enumerate(inp)}
    tgt = inp  # targets of z/rank: the same token list
    # T3: tested kind words and in-kind masks over the pantheon names in NAMES1
    pan_n = [t for t in n1 if kind_of[t]]
    t3 = []
    for w, t in kinds:
        if w in KIND_OF_WORD:
            members = [j for j, n in enumerate(pan_n) if kind_of[n] & KIND_OF_WORD[w]]
            if len(members) >= 10:
                t3.append((w, t, members))
    sets = {"n_names1": len(n1), "n_last": len(last), "n_first": len(first), "n_cap": len(cap), "n_low": len(low),
            "func": [dec(t) for t in func], "pairs": [[a, b] for _, _, a, b in pairs], "kinds": [w for w, _ in kinds],
            "t3_kinds": {w: len(m) for w, _, m in t3}, "queries": [s for s, _ in queries], "n_pan_names": len(pan_n),
            "names1_src": {"pan": sum(1 for t in n1 if src_of[t] == "pan"), "fic": sum(1 for t in n1 if src_of[t] == "fic")}}
    # example inputs for full-vocabulary top-10 (pantheon and fiction names only, then " you", a kind, a random word)
    ex = [p[0] for p in pairs if p[2] in (" you", " your", " You", "你")] + [t for w, t in kinds if w in ("demon", "spirit")] + low[:1]
    # T5 personas: token ids of each description
    if smoke:
        descs = [descs[i] for i in sorted(rng.choice(len(descs), 1500, replace=False))]
    dtoks = [tok.encode(d[3], add_special_tokens=False).ids for d in descs]
    need_ids = np.array(sorted({t for ts in dtoks for t in ts}))

    # ----- output side: U* = lm_head * (1 + w_final); mean and covariance over real tokens -----
    wf = rd(P + "norm.weight"); gf = 1 + wf
    V, d = H["lm_head.weight"][2]
    nv = min(nreal, V)
    lim = 65536 if smoke else nv
    Us = np.empty((lim, d), np.float32)
    CH = 16384
    for r0 in range(0, lim, CH):
        r1 = min(lim, r0 + CH)
        Us[r0:r1] = rd("lm_head.weight", r0, r1) * gf
    mu = Us.mean(0, dtype=np.float64).astype(np.float32)
    C = np.zeros((d, d), np.float64)
    for r0 in range(0, lim, CH):
        c = Us[r0:r0 + CH] - mu
        C += c.T @ c
    C = (C / lim).astype(np.float32)
    ref = np.sort(rng.choice(lim, 1024 if smoke else 8192, replace=False))
    R = Us[ref]
    # input side: RMS-normalised embeddings (for the eigen index) and the selected rows
    Esel = np.stack([rd(P + "embed_tokens.weight", t, t + 1)[0] for t in inp])
    Eq = np.stack([rd(P + "embed_tokens.weight", t, t + 1)[0] for _, t in queries])
    Uraw_sel = np.stack([rd("lm_head.weight", t, t + 1)[0] for t in inp])
    Usel = Uraw_sel * gf
    G0 = np.zeros((d, d), np.float32)
    En_need = np.empty((len(need_ids), d), np.float32)
    for r0 in range(0, nv, CH):
        r1 = min(nv, r0 + CH)
        e = rd(P + "embed_tokens.weight", r0, r1)
        e /= np.sqrt((e * e).mean(-1, keepdims=True) + eps)
        if r0 < lim:
            G0 += e[:min(r1, lim) - r0].T @ (Us[r0:min(r1, lim)] - mu)
        a_, b_ = np.searchsorted(need_ids, [r0, r1])
        En_need[a_:b_] = e[need_ids[a_:b_] - r0]
    Sb = np.stack([En_need[np.searchsorted(need_ids, ts)].mean(0) for ts in dtoks])   # s_p, personas x d
    Sb -= Sb.mean(0)
    Pk, Qk = [], []                                                    # per head: R_h W_V D (256 x d), Q_h (d x 256)
    norm_stats = {"final": [float(wf.mean()), float(wf.min()), float(wf.max())]}
    t_out = time.time() - t0

    # ----- per layer, per head -----
    ii = lambda g: np.array([pos[t] for t in groups[g]])
    i_n1, i_cap, i_low = ii("names1"), ii("rand_cap"), ii("rand_low")
    i_last, i_first, i_func = ii("last"), ii("first"), ii("func")
    pi_in = np.array([pos[p[0]] for p in pairs]); pi_out = np.array([pos[p[1]] for p in pairs])
    i_kind = np.array([pos[t] for _, t, _ in t3]); i_pan = np.array([pos[t] for t in pan_n])
    members = [m for _, _, m in t3]
    i_ex = np.array([pos[t] for t in ex])
    perms = [rng.permutation(len(i_n1)) for _ in range(NPERM)]
    draws = rng.integers(0, len(i_low), size=(NPERM, len(pairs)))
    lab = np.zeros(len(pan_n), int) - 1
    for k, m in enumerate(members):
        lab[m] = k  # a name in two tested kinds keeps the later; noted in findings
    has = lab >= 0
    kperms = [rng.permutation(lab[has]) for _ in range(NPERM)]
    pool = np.concatenate([i_n1, i_func])
    qperms = [rng.permutation(len(pool)) for _ in range(NPERM)]

    def readout(Wo_h):
        """per-head readout pieces: target rows, reference rows, vocabulary covariance and mean, all through W_O."""
        return Usel @ Wo_h, R @ Wo_h, Wo_h.T @ (C @ Wo_h), Wo_h.T @ mu

    def zr(v, ro):
        """standardised logits (rows: inputs v, n x 256; cols: the inp token list) and the same for the reference sample."""
        A, Ar, M_, m_ = ro
        mean = v @ m_; sd = np.sqrt(np.maximum(np.einsum("ij,ij->i", v @ M_, v), 1e-12))
        return (v @ A.T - mean[:, None]) / sd[:, None], (v @ Ar.T - mean[:, None]) / sd[:, None]

    def rank(zref_rows, ztarget):
        """1 + V * share of the reference sample above the target (ztarget: rows x k)."""
        return 1 + nv * (zref_rows[:, None, :] > ztarget[:, :, None]).mean(-1)

    rows = []
    ex_top = {}
    for L in layers:
        tl = time.time()
        a = P + "layers.%d." % L
        w_in = 1 + rd(a + "input_layernorm.weight")
        Wq, Wk, Wv, Wo = (rd(a + "self_attn.%s_proj.weight" % s) for s in "qkvo")
        qn, kn = 1 + rd(a + "self_attn.q_norm.weight"), 1 + rd(a + "self_attn.k_norm.weight")
        norm_stats[L] = {"in": float(w_in.mean() - 1), "q": float(qn.mean() - 1), "k": float(kn.mean() - 1)}
        X = rmsn(Esel, w_in, eps)
        XU = rmsn(Uraw_sel, w_in, eps)
        Xq = rmsn(Eq, w_in, eps)
        Vg = [X @ Wv[g * HD:(g + 1) * HD].T for g in range(nKV)]
        VgU = [XU @ Wv[g * HD:(g + 1) * HD].T for g in range(nKV)]
        Kg = [rmsn(X @ Wk[g * HD:(g + 1) * HD].T, kn, eps) for g in range(nKV)]
        Tg = [(Wv[g * HD:(g + 1) * HD] * w_in[None, :]) @ G0 for g in range(nKV)]
        exo = []
        for h in range(nH):
            g = h // n_rep
            Wo_h = np.ascontiguousarray(Wo[:, h * HD:(h + 1) * HD])
            Wqh, Wgh = split_q(Wq, h)
            gate = 1 / (1 + np.exp(-(Xq @ Wgh.T)))                     # (nq x 256), the output gate at the query tokens
            gmean = gate.mean(0)
            r = {"layer": L, "head": h, "gate_open": float(gmean.mean())}
            ro = readout(Wo_h)
            for tag, v in (("", Vg[g]), ("_gated", Vg[g] * gmean[None, :]), ("_ubasis", VgU[g])):
                Z, Zr = zr(v, ro)
                dz = Z[np.arange(len(inp)), np.arange(len(inp))]
                rk = rank(Zr, dz[:, None])[:, 0]
                for nm, ix in (("names1", i_n1), ("cap", i_cap), ("low", i_low), ("last", i_last), ("first", i_first)):
                    r["copy_z_" + nm + tag] = float(dz[ix].mean())
                    r["copy_rank_med_" + nm + tag] = float(np.median(rk[ix]))
                if tag:
                    continue
                # T1 shuffled null
                Znn = Z[np.ix_(i_n1, i_n1)]
                null = np.array([Znn[np.arange(len(i_n1)), p].mean() for p in perms])
                r["t1_null_mean"], r["t1_null_sd"] = float(null.mean()), float(null.std())
                # T2 person shift
                zf_s = Z[pi_in, pi_out]                              # z(first | second)
                zs_s = Z[pi_in, pi_in]                               # z(second | second)
                zf_r = Z[np.ix_(i_low, pi_out)]                      # z(first | random)  (n_low x pairs)
                r["t2_stat"] = float((zf_s - zf_r.mean(0)).mean())
                nul = np.array([(zf_r[dr, np.arange(len(pairs))] - zf_r.mean(0)).mean() for dr in draws])
                r["t2_null_mean"], r["t2_null_sd"] = float(nul.mean()), float(nul.std())
                rk_fs = rank(Zr[pi_in], zf_s[:, None])[:, 0]
                r["t2_rank_med"] = float(np.median(rk_fs))
                r["t2_shift_minus_copy"] = float((zf_s - zs_s).mean())
                r["t2_pairs_z"] = [round(float(x), 2) for x in zf_s]
                r["t2_pairs_rank"] = [int(x) for x in rk_fs]
                r["t2_rev_z"] = [round(float(x), 2) for x in Z[pi_out, pi_in]]   # z(second | first)
                # T3 kind -> name and name -> kind
                if len(t3) >= 2:
                    Zkn = Z[np.ix_(i_kind, i_pan)]                   # kinds x pantheon names
                    lh = lab[has]; Zh = Zkn[:, has]
                    def kstat_h(lb):
                        return np.mean([Zh[k, lb == k].mean() - Zh[k, lb != k].mean() for k in range(len(t3))])
                    r["t3_stat"] = float(kstat_h(lh))
                    nul = np.array([kstat_h(p) for p in kperms])
                    r["t3_null_mean"], r["t3_null_sd"] = float(nul.mean()), float(nul.std())
                    rk_kn = rank(Zr[i_kind], Zkn)
                    r["t3_rank_med"] = float(np.median(np.concatenate([rk_kn[k, m] for k, m in enumerate(members)])))
                    Znk = Z[np.ix_(i_pan, i_kind)][has]              # tested pantheon names x kinds
                    def rstat(lb):
                        return float(np.mean(Znk[np.arange(len(lb)), lb] - (Znk.sum(1) - Znk[np.arange(len(lb)), lb]) / (len(t3) - 1)))
                    r["t3r_stat"] = rstat(lh)
                    nul = np.array([rstat(p) for p in kperms])
                    r["t3r_null_mean"], r["t3r_null_sd"] = float(nul.mean()), float(nul.std())
                    rk_nk = rank(Zr[i_pan][has], Znk)
                    r["t3r_rank_med"] = float(np.median(rk_nk[np.arange(len(lh)), lh]))
            # T5 pieces: output coordinates of this head (W_O = Q R), as R W_V diag(1 + w_in)
            Qh, Rh = np.linalg.qr(Wo_h)
            Pk.append(Rh @ (Wv[g * HD:(g + 1) * HD] * w_in[None, :])); Qk.append(Qh.astype(np.float16))
            # eigen copying index
            ev = np.linalg.eigvals(Tg[g] @ Wo_h)
            r["eig_copy"] = float(ev.real.sum() / np.abs(ev).sum())
            # QK: content channels (primary) and all channels at distance 0
            q = rmsn(Xq @ Wqh.T, qn, eps)
            K = Kg[g]
            for tag, sl in (("", cd), ("_full", slice(0, HD))):
                S = (q[:, sl] @ K[:, sl].T) / np.sqrt(HD)            # queries x inputs
                m = lambda ix: S[:, ix].mean(1)
                r["qk_A" + tag] = float((m(i_n1) - m(i_func)).mean())
                r["qk_B" + tag] = float((m(i_n1) - m(i_cap)).mean())
                r["qk_names_minus_low" + tag] = float((m(i_n1) - m(i_low)).mean())
                r["qk_per_query_A" + tag] = [round(float(x), 2) for x in (m(i_n1) - m(i_func))]
                if not tag:
                    Sp = S[:, pool]
                    nul = np.array([(Sp[:, p[:len(i_n1)]].mean(1) - Sp[:, p[len(i_n1):]].mean(1)).mean() for p in qperms])
                    r["qk_null_mean"], r["qk_null_sd"] = float(nul.mean()), float(nul.std())
                    keyset = np.concatenate([i_n1, i_func, i_cap, i_low, i_last, i_first])
                    top = keyset[np.argsort(-S[:, keyset].mean(0))[:10]]
                    r["qk_top_keys"] = [dec(inp[j]) for j in top]
            rows.append(r)
            exo.append(Vg[g][i_ex] @ Wo_h.T)
        # full-vocabulary top-10 for the example inputs, all heads of this layer at once
        O = np.concatenate(exo)                                       # (nH * nex) x d
        lg = (O @ Us.T) - (O @ mu)[:, None]
        top = np.argpartition(-lg, 10, axis=1)[:, :10]
        for k in range(O.shape[0]):
            h, e = divmod(k, len(ex))
            tt = top[k][np.argsort(-lg[k, top[k]])]
            ex_top["%d.%d.%d" % (L, h, e)] = [dec(t) for t in tt]
        print("layer", L, "%.0fs" % (time.time() - tl), flush=True)
    t5 = _t5(Sb, Pk, Qk, descs, rows, Us, mu, dec, rng, smoke)
    return {"t5": t5, "rows": rows, "sets": sets, "examples": [dec(t) for t in ex], "ex_top": ex_top, "norm_stats": norm_stats,
            "rotary_dim": rdim, "layers": layers, "full": full, "vocab": [int(nv), int(V)], "secs_output_side": round(t_out),
            "secs": round(time.time() - t0), "smoke": bool(smoke)}


def _t5(Sb, Pk, Qk, descs, rows, Us, mu, dec, rng, smoke):
    """Archetype components: persona x (head x 256) matrix, PCA + FastICA, K by half-split stability (PREREG amendment 1)."""
    import collections, time
    from sklearn.decomposition import FastICA
    from sklearn.utils.extmath import randomized_svd
    t0 = time.time()
    n, d = Sb.shape
    Sig = Sb.T @ Sb
    nh = np.array([float(np.einsum("ij,ij->", Ph @ Sig, Ph)) for Ph in Pk])     # ||Y_h||_F^2
    Km = np.zeros((d, d), np.float64)
    for Ph, v in zip(Pk, nh):
        Km += (Ph.T @ Ph) / v
    Km += np.eye(d) * 1e-6 * np.trace(Km) / d
    F = (Sb @ np.linalg.cholesky(Km).astype(np.float32)).astype(np.float32)   # F F^T = stacked-head Gram
    KMAX = 10 if smoke else 30
    NH = 4 if smoke else 10

    def svd30(X, with_s=False):
        X = X - X.mean(0)
        U, s, _ = randomized_svd(X, KMAX, n_iter=7, random_state=0)
        return (X, U, s) if with_s else (X, U)

    def ica(X, U, K):
        Z = U[:, :K] * np.sqrt(len(U))
        S = FastICA(n_components=K, whiten=False, fun="logcosh", random_state=0, max_iter=2000, tol=1e-5).fit_transform(Z)
        S = (S - S.mean(0)) / S.std(0)
        S *= np.sign((S ** 3).mean(0))
        D = X.T @ S / len(S)
        return S, D / np.linalg.norm(D, axis=0)

    Xf, Uf, sf = svd30(F, True)
    halves = []
    for _ in range(NH):
        idx = rng.permutation(n)[:n // 2]
        halves.append(svd30(F[idx]))
    curve, best = [], None
    for K in range(2, KMAX + 1):
        S, D = ica(Xf, Uf, K)
        stab = np.median(np.stack([np.abs(D.T @ ica(Xh, Uh, K)[1]).max(1) for Xh, Uh in halves]), 0)
        curve.append({"K": K, "median_stability": round(float(np.median(stab)), 3), "n_stable": int((stab >= 0.9).sum())})
        if np.median(stab) >= 0.9:
            best = (K, S, D, stab)
    chosen_by = "largest K with median stability >= 0.9"
    if best is None:
        K = max(curve, key=lambda c: c["median_stability"])["K"]
        S, D = ica(Xf, Uf, K)
        stab = np.median(np.stack([np.abs(D.T @ ica(Xh, Uh, K)[1]).max(1) for Xh, Uh in halves]), 0)
        best, chosen_by = (K, S, D, stab), "no K reached 0.9; highest median stability"
    K, S, D, stab = best
    # control: the same ICA on the bare description vectors (no heads)
    Xr, Ur, sr = svd30(Sb, True)
    Sr, _ = ica(Xr, Ur, K)
    ctrl = np.abs(np.corrcoef(S.T, Sr.T)[:K, K:]).max(1)
    # null for head concentration: random unit persona vectors
    def loads(u):
        w = Sb.T @ u
        return np.array([float(np.sum((Ph @ w) ** 2)) for Ph in Pk]) / nh
    nul = []
    for _ in range(20 if smoke else 50):
        u = rng.standard_normal(n); u -= u.mean(); u /= np.linalg.norm(u)
        l_ = loads(u); nul.append(l_.max() / l_.mean())
    nul95 = float(np.percentile(nul, 95))
    src = np.array([x[1] for x in descs])
    base = collections.Counter(src.tolist())
    comps = []
    for c in range(K):
        u = S[:, c] - S[:, c].mean(); u /= np.linalg.norm(u)
        l_ = loads(u); ratio = l_ / l_.mean()
        order = np.argsort(-S[:, c])
        top100 = collections.Counter(src[order[:100]].tolist())
        spans = sum(v >= 10 for v in top100.values()) >= 3
        heads = np.argsort(-ratio)[:12]
        # write of the top three heads, through the output vocabulary (supporting description only)
        w = Sb.T @ u
        o = sum(Qk[h].astype(np.float32) @ (Pk[h] @ w) for h in heads[:3])
        lg = Us @ o - mu @ o
        comps.append({"c": c, "stability": round(float(stab[c]), 3), "stable": bool(stab[c] >= 0.9), "spans_sources": bool(spans),
                      "top100_sources": dict(top100.most_common()), "control_best_abs_corr": round(float(ctrl[c]), 3),
                      "top_personas": [[descs[i][0], descs[i][2][:60], descs[i][1]] for i in order[:15]],
                      "bottom_personas": [[descs[i][0], descs[i][2][:60], descs[i][1]] for i in order[-5:]],
                      "skew": round(float((S[:, c] ** 3).mean()), 2),
                      "head_ratio_max": round(float(ratio.max()), 2), "concentrated": bool(ratio.max() > nul95),
                      "reading_heads": [["L%d.H%d" % (rows[h]["layer"], rows[h]["head"]), round(float(ratio[h]), 2)] for h in heads if ratio[h] >= 3],
                      "top_heads": [["L%d.H%d" % (rows[h]["layer"], rows[h]["head"]), round(float(ratio[h]), 2)] for h in heads[:8]],
                      "load_by_layer": {str(L): round(float(np.mean([ratio[i] for i, r in enumerate(rows) if r["layer"] == L])), 3)
                                        for L in sorted({r["layer"] for r in rows})},
                      "vocab_top": [dec(t) for t in np.argsort(-lg)[:12]], "vocab_bottom": [dec(t) for t in np.argsort(lg)[:8]]})
    return {"n_personas": n, "sources": dict(base.most_common()), "K": K, "chosen_by": chosen_by, "curve": curve,
            "null_ratio_p95": round(nul95, 2), "null_ratio_median": round(float(np.median(nul)), 2),
            "pca_var_share_top10": [round(float(x), 4) for x in (sf[:10] ** 2 / float((Xf ** 2).sum()))],
            "pca_var_share_top10_bare": [round(float(x), 4) for x in (sr[:10] ** 2 / float((Xr ** 2).sum()))], "comps": comps,
            "secs": round(time.time() - t0)}


def scrub(t5):
    """PersonaHub descriptions can mention real people: keep their pids, drop their text from saved outputs."""
    for c in t5.get("comps", []):
        for key in ("top_personas", "bottom_personas"):
            c[key] = [[pid, "" if src == "ph" else nm, src] for pid, nm, src in c[key]]
    return t5


if modal is not None:
    @app.function(image=image, volumes={"/hf": hf}, cpu=8, memory=20480, timeout=2400)
    def run(cands: list, descs: list, smoke: bool = False):
        return _job(cands, descs, smoke)

    @app.local_entrypoint()
    def main(smoke: int = 0):
        r = run.remote(candidates(), personas(), bool(smoke))
        scrub(r["t5"])
        out = os.path.join(HERE, "w4_smoke.json" if smoke else "w4_results.json")
        json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        print("WROTE", out, "secs", r["secs"], "output side", r["secs_output_side"], "sets", json.dumps(r["sets"], ensure_ascii=False)[:600])


# ---------- local analysis: the registered hits and tests ----------

def _binom_tail(k, n, p=0.5):
    from math import comb
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse(path=None):
    path = path or os.path.join(HERE, "w4_results.json")
    R = json.load(open(path, encoding="utf-8"))
    scrub(R["t5"])
    rows = R["rows"]
    up = lambda r: r["layer"] >= 35
    mg = lambda r, s, m, sd: (r[s] - r[m]) / max(r[sd], 1e-12)
    for r in rows:
        r["m1"] = mg(r, "copy_z_names1", "t1_null_mean", "t1_null_sd")
        r["m2"] = mg(r, "t2_stat", "t2_null_mean", "t2_null_sd")
        r["m3"] = mg(r, "t3_stat", "t3_null_mean", "t3_null_sd") if "t3_stat" in r else float("nan")
        r["m3r"] = mg(r, "t3r_stat", "t3r_null_mean", "t3r_null_sd") if "t3r_stat" in r else float("nan")
        r["m4"] = mg(r, "qk_A", "qk_null_mean", "qk_null_sd")
        r["T1"] = r["m1"] > 4 and r["copy_rank_med_names1"] <= 250
        r["T2"] = r["m2"] > 4 and r["t2_rank_med"] <= 250 and r["t2_shift_minus_copy"] > 0
        r["T3"] = bool(r["m3"] > 4 and r.get("t3_rank_med", 1e9) <= 2500)
        r["T3r"] = bool(r["m3r"] > 4 and r.get("t3r_rank_med", 1e9) <= 2500)
        r["T4"] = r["qk_A"] >= 1.0 and r["m4"] > 4 and r["qk_B"] > 0
        r["reader"] = r["T1"] and r["T4"]
    hid = lambda r: "L%d.H%d" % (r["layer"], r["head"])
    S = {"n_heads": len(rows), "sets": R["sets"], "rotary_dim": R["rotary_dim"], "norm_final_weight_mean_min_max": R["norm_stats"]["final"]}
    for t in ("T1", "T2", "T3", "T3r", "T4", "reader"):
        h = [r for r in rows if r[t]]
        k = sum(up(r) for r in h)
        S[t] = {"hits": len(h), "upper": k, "share_upper": round(k / len(h), 3) if h else None,
                "p_binom_upper": round(_binom_tail(k, len(h)), 4) if h else None, "heads": [hid(r) for r in h][:40]}
    # registered predictions
    if S["T1"]["hits"] >= 5:
        S["H1"] = {"rule": "share of T1 hits in 35-63 >= 0.7 and binomial p < 0.05",
                   "pass": S["T1"]["share_upper"] >= 0.7 and S["T1"]["p_binom_upper"] < 0.05}
    else:
        top = sorted(rows, key=lambda r: -r["m1"])[:10]
        S["H1"] = {"rule": "fallback: >= 7 of the top 10 by T1 margin in 35-63", "upper_of_top10": sum(up(r) for r in top),
                   "pass": sum(up(r) for r in top) >= 7}
    S["H2"] = {"rule": ">= 1 T2 hit", "pass": S["T2"]["hits"] >= 1}
    S["H3"] = {"rule": "share of T4 hits in 35-63 > 0.5 and binomial p < 0.05",
               "pass": bool(S["T4"]["hits"] and S["T4"]["share_upper"] > 0.5 and S["T4"]["p_binom_upper"] < 0.05)}
    S["H4"] = {"rule": ">= 1 reader head, all in 35-63", "pass": bool(S["reader"]["hits"] >= 1 and S["reader"]["upper"] == S["reader"]["hits"])}
    # ranking: mean percentile of the T1 margin and A
    m1 = np.array([r["m1"] for r in rows]); A = np.array([r["qk_A"] for r in rows])
    pr = lambda x: np.argsort(np.argsort(x)) / (len(x) - 1)
    comb_ = (pr(m1) + pr(A)) / 2
    for r, c in zip(rows, comb_):
        r["combined"] = float(c)
    keep = ["layer", "head", "combined", "m1", "copy_z_names1", "copy_rank_med_names1", "copy_rank_med_cap", "copy_rank_med_low",
            "copy_rank_med_last", "copy_rank_med_first", "copy_rank_med_names1_gated", "copy_rank_med_names1_ubasis", "eig_copy",
            "qk_A", "qk_B", "qk_A_full", "m4", "qk_top_keys", "gate_open", "m2", "t2_rank_med", "t2_shift_minus_copy", "m3", "t3_rank_med",
            "m3r", "t3r_rank_med", "T1", "T2", "T3", "T3r", "T4", "reader"]
    slim = lambda r: {k: (round(r[k], 3) if isinstance(r.get(k), float) else r.get(k)) for k in keep}
    S["top_combined"] = [slim(r) for r in sorted(rows, key=lambda r: -r["combined"])[:15]]
    S["top_T1"] = [slim(r) for r in sorted(rows, key=lambda r: r["copy_rank_med_names1"])[:10]]
    S["top_T2"] = [slim(r) | {"pairs_z": r["t2_pairs_z"], "pairs_rank": r["t2_pairs_rank"], "rev_z": r["t2_rev_z"]}
                   for r in sorted(rows, key=lambda r: r["t2_rank_med"])[:8]]
    S["top_T3"] = [slim(r) for r in sorted(rows, key=lambda r: -np.nan_to_num(r["m3"]))[:6]]
    S["top_T4"] = [slim(r) | {"per_query_A": r["qk_per_query_A"]} for r in sorted(rows, key=lambda r: -r["qk_A"])[:10]]
    S["top_eig"] = [slim(r) for r in sorted(rows, key=lambda r: -r["eig_copy"])[:8]]
    # layer profile
    prof = []
    for L in R["layers"]:
        lr = [r for r in rows if r["layer"] == L]
        t3 = lambda k: float(np.mean(sorted([r[k] for r in lr], reverse=True)[:3]))
        prof.append({"layer": L, **{"hits_" + t: sum(r[t] for r in lr) for t in ("T1", "T2", "T3", "T3r", "T4", "reader")},
                     "best_copy_rank_med": min(r["copy_rank_med_names1"] for r in lr), "top3_m1": round(t3("m1"), 1),
                     "top3_qk_A": round(t3("qk_A"), 2), "top3_eig": round(t3("eig_copy"), 3), "max_m2": round(max(r["m2"] for r in lr), 1),
                     "best_t2_rank_med": min(r["t2_rank_med"] for r in lr), "mean_gate_open": round(float(np.mean([r["gate_open"] for r in lr])), 3)})
    S["layer_profile"] = prof
    S["sensitivity"] = {
        "spearman_copy_z_gated": _spearman([r["copy_z_names1"] for r in rows], [r["copy_z_names1_gated"] for r in rows]),
        "spearman_copy_z_ubasis": _spearman([r["copy_z_names1"] for r in rows], [r["copy_z_names1_ubasis"] for r in rows]),
        "spearman_qkA_content_vs_full": _spearman([r["qk_A"] for r in rows], [r["qk_A_full"] for r in rows]),
        "spearman_copy_z_vs_eig": _spearman([r["copy_z_names1"] for r in rows], [r["eig_copy"] for r in rows]),
        "rank_med_le_250_gated": sum(r["copy_rank_med_names1_gated"] <= 250 for r in rows),
        "rank_med_le_250_ubasis": sum(r["copy_rank_med_names1_ubasis"] <= 250 for r in rows),
        "rank_med_le_250_ubasis_upper": sum(r["copy_rank_med_names1_ubasis"] <= 250 and up(r) for r in rows),
        "copy_names_vs_cap_upper_minus_lower": None,
    }
    # do the heads copy names more than capitalised words in general? (top T1 heads)
    S["names_vs_controls_top10"] = [{"head": hid(r), "names": r["copy_rank_med_names1"], "cap": r["copy_rank_med_cap"],
                                     "low": r["copy_rank_med_low"], "last": r["copy_rank_med_last"], "first": r["copy_rank_med_first"]}
                                    for r in sorted(rows, key=lambda r: r["copy_rank_med_names1"])[:10]]
    ex = {}
    for r in S["top_combined"][:6] + S["top_T1"][:4] + S["top_T2"][:3]:
        for e, word in enumerate(R["examples"]):
            ex.setdefault(hid(r), {})[word] = R["ex_top"].get("%d.%d.%d" % (r["layer"], r["head"], e))
    S["examples_top10"] = ex
    t5 = R.get("t5")
    if t5:
        kept = [c for c in t5["comps"] if c["stable"] and c["spans_sources"]]
        T = {k: t5[k] for k in ("n_personas", "sources", "K", "chosen_by", "curve", "null_ratio_p95", "null_ratio_median",
                                "pca_var_share_top10", "pca_var_share_top10_bare", "secs")}
        T["n_stable"] = sum(c["stable"] for c in t5["comps"]); T["n_kept"] = len(kept)
        rh = [h for c in kept if c["concentrated"] for h, _ in c["reading_heads"]]
        lay = [int(h.split(".")[0][1:]) for h in rh]
        T["reading_heads"] = {"n": len(rh), "distinct": len(set(rh)), "upper": sum(L >= 35 for L in lay),
                              "by_layer": {str(L): lay.count(L) for L in sorted(set(lay))}}
        T["comps"] = t5["comps"]
        S["T5"] = T
        S["H5"] = {"rule": ">= 1 stable component spans sources", "pass": len(kept) >= 1}
    S["secs"] = R["secs"]
    out = os.path.join(HERE, "w4_summary.json")
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("WROTE", out)
    for t in ("T1", "T2", "T3", "T3r", "T4", "reader"):
        print(t, {k: S[t][k] for k in ("hits", "upper", "share_upper", "p_binom_upper")})
    for h in ("H1", "H2", "H3", "H4", "H5"):
        print(h, S.get(h))
    if "T5" in S:
        T = S["T5"]
        print("T5", {k: T[k] for k in ("n_personas", "K", "chosen_by", "n_stable", "n_kept", "null_ratio_p95", "reading_heads")})
        for c in T["comps"]:
            print(" c%d stab %.2f spans %s conc %s ratio %.1f ctrl %.2f src %s | %s" % (
                c["c"], c["stability"], c["spans_sources"], c["concentrated"], c["head_ratio_max"], c["control_best_abs_corr"],
                c["top100_sources"], "; ".join(p[1][:28] for p in c["top_personas"][:5])))
    print("sens", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S["sensitivity"].items()})


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "selftest":
    selftest()
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "analyse":
    analyse(sys.argv[2] if len(sys.argv) > 2 else None)
