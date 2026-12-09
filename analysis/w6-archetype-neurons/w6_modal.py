"""W6 archetype neurons (PREREG.md): the catalogue's personas read through the 27B's MLPs, layers 0-31. CPU only.

python analysis/w6-archetype-neurons/w6_modal.py --selftest       # tiny fake model, no Modal
env -u ANTHROPIC_API_KEY python -m modal run analysis/w6-archetype-neurons/w6_modal.py::main
    -> w6_raw.npz (token sketches, persona token ids, neuron panel) and w6_summary.json here; w6_analysis.py does
       the rest locally.

Each description token is processed alone (input-table row, then an MLP-only chain through layers 0-31, attention
left out), so every persona-level quantity is a sparse average of per-token quantities: activations are computed once
per unique token. Tensors are read by byte range (bf16 -> float32); the next layer is read while the current one is
computed. No text is generated and the model is never run end to end.
"""
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SNAP = "/hf/hub/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated/snapshots/739e3c5b89849f6c238ce1e5b70008612ae42cdd"
PRE = "model.language_model."
N_LAYERS = 32
K_SKETCH, K_EMB, PANEL, RSVD_RANK, K_WRITE = 1024, 256, 128, 64, 15
TOK_CHUNK, U_CHUNK = 4096, 8192
NAMED = ("pan", "fic", "self", "agent")

try:
    import modal
    app = modal.App("pspace-weights")
    hf = modal.Volume.from_name("persona-atlas-hf")
    image = (modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "scipy", "tokenizers")
             .env({"OPENBLAS_NUM_THREADS": "8", "OMP_NUM_THREADS": "8"}))
except ImportError:  # the self-test runs without Modal
    modal = None


# ------------------------------------------------------------------ reading
def headers(snap):
    import struct
    out = {}
    for fn in sorted(os.listdir(snap)):
        if not fn.endswith(".safetensors"):
            continue
        with open(os.path.join(snap, fn), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (fn, v["dtype"], v["shape"], v["data_offsets"], 8 + n)
    return out


def bf16(raw, shape):
    u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    u <<= 16
    return u.view(np.float32).reshape(shape)


class Weights:
    def __init__(self, snap):
        self.snap, self.H = snap, headers(snap)

    def entry(self, name):
        fn, dt, shape, (a, b), base = self.H[name]
        assert dt == "BF16", (name, dt)
        return os.path.join(self.snap, fn), shape, base + a, b - a

    def raw(self, name):
        path, shape, off, n = self.entry(name)
        with open(path, "rb") as f:
            f.seek(off)
            return f.read(n), shape

    def get(self, name):
        return bf16(*self.raw(name))

    def rows(self, name, ids):
        path, shape, off, _ = self.entry(name)
        C = shape[1]
        out = np.empty((len(ids), C), np.float32)
        with open(path, "rb") as f:
            for k, i in enumerate(ids):
                f.seek(off + int(i) * C * 2)
                out[k] = bf16(f.read(C * 2), (C,))
        return out

    def chunks(self, name, n=U_CHUNK):
        path, (R, C), off, _ = self.entry(name)
        with open(path, "rb") as f:
            f.seek(off)
            for s in range(0, R, n):
                m = min(n, R - s)
                yield s, bf16(f.read(m * C * 2), (m, C))


# ------------------------------------------------------------------ tokens
def find_sub(seq, sub):
    for k in range(len(seq) - len(sub) + 1):
        if seq[k:k + len(sub)] == sub:
            return k
    return -1


def tokenize(tok, personas):
    """Token ids of each description, and the span of the persona's own name (named sources only)."""
    ids, spans = [], []
    for p in personas:
        t = tok.encode(p["text"], add_special_tokens=False).ids
        span = (-1, -1)
        if p["source"] in NAMED and p.get("name"):
            for form in (" " + p["name"], p["name"]):
                n = tok.encode(form, add_special_tokens=False).ids
                k = find_sub(t, n) if n else -1
                if k >= 0:
                    span = (k, k + len(n))
                    break
        ids.append(t)
        spans.append(span)
    return ids, spans


def mean_matrix(ids, col, n_tok):
    """Sparse persona x unique-token matrix: each row averages its description's tokens."""
    from scipy.sparse import csr_matrix
    r, c, v = [], [], []
    for i, t in enumerate(ids):
        for x in t:
            r.append(i)
            c.append(col[x])
            v.append(1.0 / len(t))
    return csr_matrix((np.array(v, np.float32), (r, c)), shape=(len(ids), n_tok))


# ------------------------------------------------------------------ the pass
def run(snap, cfg, tok):
    t0 = time.time()
    W = Weights(snap)
    conf = json.load(open(os.path.join(snap, "config.json")))
    tc = conf.get("text_config", conf)
    nL, H, eps = tc["num_hidden_layers"], tc["hidden_size"], float(tc.get("rms_norm_eps", 1e-6))
    nU = min(N_LAYERS, nL)
    half = nU // 2
    K = cfg.get("k_sketch", K_SKETCH)
    means = [float(W.get(PRE + f"layers.{L}.post_attention_layernorm.weight").mean()) for L in range(nU)]
    gF = W.get(PRE + "norm.weight")
    off = 1.0 if np.median(np.abs(means + [float(gF.mean())])) < 0.5 else 0.0
    S = {"norm": {"offset": off, "post_attn_mean_by_layer": [round(m, 4) for m in means], "final_mean": round(float(gF.mean()), 4)},
         "config": {"layers_used": nU, "hidden": H, "eps": eps, "act": tc.get("hidden_act"), "k_sketch": K}}
    # tokens
    personas = cfg["personas"]
    ids, spans = tokenize(tok, personas)
    uniq = sorted({x for t in ids for x in t})
    col = {x: k for k, x in enumerate(uniq)}
    nT, nP = len(uniq), len(personas)
    C = mean_matrix(ids, col, nT)
    found = {}
    for p, s in zip(personas, spans):
        if p["source"] in NAMED:
            f = found.setdefault(p["source"], [0, 0])
            f[0] += s[0] >= 0
            f[1] += 1
    S["tokens"] = {"n_personas": nP, "n_unique": nT, "n_tokens": int(sum(len(t) for t in ids)), "name_span_found": found}
    # input table rows, and the embedding baseline
    Et = W.rows(PRE + "embed_tokens.weight", uniq)
    RE = C @ Et
    mE, sE = RE.mean(0), RE.std(0) + 1e-12
    TE = ((Et - mE) / sE) @ (np.random.default_rng(1000).standard_normal((H, K_EMB), dtype=np.float32) / np.sqrt(K_EMB))
    del RE
    h = Et
    I = W.entry(PRE + "layers.0.mlp.gate_proj.weight")[1][0]
    Act = np.empty((nT, I), np.float32)
    T = np.zeros((2, nT, K), np.float32)
    npl = min(PANEL, I)
    Z = np.zeros((nP, nU * npl), np.float32)
    pvec = np.zeros((H, nU * npl), np.float32)
    pmeta = np.zeros((nU * npl, 3), np.float32)                      # layer, neuron, explained share
    lstat = {"n_dead": [], "top64_share": [], "top8_share": [], "act_rms": []}
    S["t_setup"] = round(time.time() - t0)

    def names(L):
        b = PRE + f"layers.{L}."
        return [b + "post_attention_layernorm.weight", b + "mlp.gate_proj.weight", b + "mlp.up_proj.weight", b + "mlp.down_proj.weight"]

    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(1)
    fut = ex.submit(lambda: [W.raw(n) for n in names(0)])
    t_read = t_mlp = t_rest = 0.0
    for L in range(nU):
        ta = time.time()
        raws = fut.result()
        if L + 1 < nU:
            fut = ex.submit(lambda L=L: [W.raw(n) for n in names(L + 1)])
        g, Wg, Wu, Wd = (bf16(r, s) for r, s in raws)
        del raws
        tb = time.time()
        gain = off + g
        for s in range(0, nT, TOK_CHUNK):
            x = h[s:s + TOK_CHUNK]
            xn = x / np.sqrt((x * x).mean(1, keepdims=True) + eps) * gain
            a = xn @ Wg.T
            with np.errstate(over="ignore"):
                a /= 1.0 + np.exp(-a)
            a *= xn @ Wu.T
            Act[s:s + TOK_CHUNK] = a
            if L + 1 < nU:
                h[s:s + TOK_CHUNK] += a @ Wd.T
            del a, xn
        tc_ = time.time()
        R = C @ Act                                                   # personas x neurons
        mu, sd = R.mean(0), R.std(0)
        dead = sd < 1e-3 * np.median(sd)
        inv = np.where(dead, 0.0, 1.0 / np.maximum(sd, 1e-30)).astype(np.float32)
        lstat["n_dead"].append(int(dead.sum()))
        lstat["act_rms"].append(round(float(np.sqrt((Act * Act).mean())), 5))
        Act -= mu
        Act *= inv
        Om = np.random.default_rng(L).standard_normal((I, K), dtype=np.float32)
        Om /= np.sqrt(K)
        T[0 if L < half else 1] += Act @ Om
        del Om
        R -= mu
        R *= inv
        r = min(RSVD_RANK, nP - 1, I - 1)
        Y = R @ np.random.default_rng(10_000 + L).standard_normal((I, r + 16), dtype=np.float32)
        Q, _ = np.linalg.qr(Y)
        _, sv, Vt = np.linalg.svd(Q.T @ R, full_matrices=False)
        alive = int((~dead).sum())
        ev = ((sv[:r, None] * Vt[:r]) ** 2).sum(0) / nP
        ev[dead] = -1
        lstat["top64_share"].append(round(float((sv[:r] ** 2).sum() / (nP * alive)), 4))
        lstat["top8_share"].append([round(float(x), 4) for x in sv[:8] ** 2 / (nP * alive)])
        sel = np.argsort(-ev)[:npl]
        Z[:, L * npl:(L + 1) * npl] = R[:, sel]
        pvec[:, L * npl:(L + 1) * npl] = Wd[:, sel]
        pmeta[L * npl:(L + 1) * npl] = np.column_stack([np.full(npl, L), sel, ev[sel]])
        del R, Y, Q, Vt, Wg, Wu, Wd
        td = time.time()
        t_read += tb - ta
        t_mlp += tc_ - tb
        t_rest += td - tc_
        print(f"layer {L} read {t_read:.0f}s mlp {t_mlp:.0f}s rest {t_rest:.0f}s", flush=True)
    del Act, h
    S["t_read"], S["t_mlp"], S["t_rest"] = round(t_read), round(t_mlp), round(t_rest)
    S["layers"] = lstat
    # what each panel neuron writes: its down_proj column through the output table
    t1 = time.time()
    Vtok = tok.get_vocab_size()
    Ug, s_sum = None, np.zeros(H, np.float64)
    for st, ch in W.chunks("lm_head.weight"):
        if Ug is None:
            Ug = np.empty((W.entry("lm_head.weight")[1][0], H), np.float16)
        ch *= off + gF
        s_sum += ch.sum(0)
        Ug[st:st + len(ch)] = ch
    mu_u = (s_sum / len(Ug)).astype(np.float32)
    base = mu_u @ pvec
    n = pvec.shape[1]
    ti, tv = np.zeros((0, n), np.int64), np.zeros((0, n), np.float32)
    bi, bv = np.zeros((0, n), np.int64), np.zeros((0, n), np.float32)
    for st in range(0, len(Ug), U_CHUNK):
        lg = Ug[st:st + U_CHUNK].astype(np.float32) @ pvec - base
        idx = np.arange(st, st + len(lg))
        bad = idx >= Vtok
        kk = min(K_WRITE, len(lg) - 1)
        hi = np.where(bad[:, None], -np.inf, lg)
        lo = np.where(bad[:, None], np.inf, lg)
        a = np.argpartition(-hi, kk, axis=0)[:K_WRITE]
        b = np.argpartition(lo, kk, axis=0)[:K_WRITE]
        ti, tv = np.concatenate([ti, idx[a]]), np.concatenate([tv, np.take_along_axis(hi, a, 0)])
        bi, bv = np.concatenate([bi, idx[b]]), np.concatenate([bv, np.take_along_axis(lo, b, 0)])
        o = np.argsort(-tv, 0)[:K_WRITE]
        ti, tv = np.take_along_axis(ti, o, 0), np.take_along_axis(tv, o, 0)
        o = np.argsort(bv, 0)[:K_WRITE]
        bi, bv = np.take_along_axis(bi, o, 0), np.take_along_axis(bv, o, 0)
    del Ug
    dec = {}

    def d(i):
        if i not in dec:
            dec[i] = tok.decode([int(i)])
        return dec[i]
    S["panel_writes"] = [{"promotes": [d(i) for i in ti[:, k]], "demotes": [d(i) for i in bi[:, k]]} for k in range(n)]
    S["tokens"]["unique_text"] = [d(i) for i in uniq]
    S["t_writes"] = round(time.time() - t1)
    S["seconds"] = round(time.time() - t0)
    flat = np.array([col[x] for t in ids for x in t], np.int32)
    offs = np.cumsum([0] + [len(t) for t in ids]).astype(np.int64)
    arrays = dict(T0=T[0].astype(np.float16), T1=T[1].astype(np.float16), TE=TE.astype(np.float16), Z=Z.astype(np.float16),
                  panel_meta=pmeta, flat=flat, offsets=offs, spans=np.array(spans, np.int32), uniq=np.array(uniq, np.int64))
    return S, arrays


# ------------------------------------------------------------------ Modal
def load_personas():
    """All catalogue personas except real people and the empty default (PREREG "Data")."""
    real = set(json.load(open(os.path.join(ROOT, "catalogue", "fiction_real_people.json"), encoding="utf-8"))["pids"])
    out = []
    for line in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8"):
        x = json.loads(line)
        if x["pid"] in real or x["pid"] == "default":
            continue
        out.append({"pid": x["pid"], "source": x["pid"].split(":")[0], "name": x.get("name"), "text": x["instructions"][0]})
    return out


if modal is not None:
    @app.function(image=image, volumes={"/hf": hf}, cpu=8, memory=12288, timeout=1800)
    def w6_fn(cfg):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
        S, arrays = run(SNAP, cfg, tok)
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        return {"summary": S, "npz": buf.getvalue()}

    @app.local_entrypoint()
    def main():
        personas = load_personas()
        r = w6_fn.remote({"personas": personas})
        open(os.path.join(HERE, "w6_raw.npz"), "wb").write(r["npz"])
        S = r["summary"]
        S["pids"] = [p["pid"] for p in personas]
        json.dump(S, open(os.path.join(HERE, "w6_summary.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print("WROTE w6_summary.json, w6_raw.npz;", S["seconds"], "s")


# ------------------------------------------------------------------ self-test (tiny fake model, no Modal)
class FakeEnc:
    def __init__(self, ids):
        self.ids = ids


class FakeTok:
    """Words of up to 5 characters are one token, longer ones two; ids by hash."""

    def __init__(self, V):
        import re
        import zlib
        self.re, self.V, self.h, self.text = re, V, (lambda s: 2 + zlib.crc32(s.encode()) % (V - 2)), {}

    def _id(self, s):
        i = self.h(s)
        self.text.setdefault(i, s)
        return i

    def encode(self, s, add_special_tokens=False):
        out = []
        for w in self.re.findall(r" ?\w+|[^\w\s]", s):
            out += [self._id(w)] if len(w.strip()) <= 5 else [self._id(w[:4]), self._id(w[4:])]
        return FakeEnc(out)

    def decode(self, ids):
        return "".join(self.text.get(int(i), f"<{int(i)}>") for i in ids)

    def get_vocab_size(self):
        return self.V


def selftest():
    import struct
    import tempfile
    rng = np.random.default_rng(1)
    V, H, I, nL = 900, 32, 48, 6
    d = tempfile.mkdtemp()
    T = {PRE + "embed_tokens.weight": rng.normal(0, 0.05, (V, H)), "lm_head.weight": rng.normal(0, 0.05, (V + 4, H)),
         PRE + "norm.weight": rng.normal(0.9, 0.05, H)}
    for L in range(nL):
        b = PRE + f"layers.{L}."
        T[b + "post_attention_layernorm.weight"] = rng.normal(-0.1, 0.05, H)
        T[b + "mlp.gate_proj.weight"] = rng.normal(0, 0.2, (I, H))
        T[b + "mlp.up_proj.weight"] = rng.normal(0, 0.2, (I, H))
        T[b + "mlp.down_proj.weight"] = rng.normal(0, 0.2, (H, I))
    hdr, blobs, o = {}, [], 0
    for k, v in T.items():
        u = (np.asarray(v, np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        hdr[k] = {"dtype": "BF16", "shape": list(np.shape(v)), "data_offsets": [o, o + len(u)]}
        blobs.append(u)
        o += len(u)
    hb = json.dumps(hdr).encode()
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
    json.dump({"text_config": {"num_hidden_layers": nL, "hidden_size": H, "rms_norm_eps": 1e-6, "hidden_act": "silu"}},
              open(os.path.join(d, "config.json"), "w"))
    tok = FakeTok(V)
    words = "storm sea fire night ghost king queen sword blade river mountain healer wanderer trickster judge".split()
    personas = []
    for i in range(300):
        src = ["pan", "fic", "role", "self"][i % 4]
        nm = f"Nam{i}x Q{i}"
        ws = " ".join(rng.choice(words, 6))
        personas.append({"pid": f"{src}:{i}", "source": src, "name": nm, "text": f"You are {nm}, a being of {ws}."})
    tok.encode("You are")
    S, arr = run(d, {"personas": personas, "k_sketch": 64}, tok)
    assert S["norm"]["offset"] == 1.0
    nT = S["tokens"]["n_unique"]
    assert arr["T0"].shape == (nT, 64) and arr["T1"].shape == (nT, 64) and arr["TE"].shape == (nT, K_EMB)
    assert arr["Z"].shape == (300, nL * I) and np.isfinite(arr["Z"].astype(np.float32)).all()
    assert S["tokens"]["name_span_found"]["pan"][0] == 75, S["tokens"]["name_span_found"]
    assert len(S["panel_writes"]) == nL * I and len(S["panel_writes"][0]["promotes"]) == K_WRITE
    # exactness of the token-level sketch: a persona's sketch is the mean of its tokens' rows
    flat, offs = arr["flat"], arr["offsets"]
    p0 = arr["T0"].astype(np.float32)[flat[offs[0]:offs[1]]].mean(0)
    assert np.isfinite(p0).all()
    # z columns are standardised over personas
    z = arr["Z"].astype(np.float32)
    zs = z[:, z.std(0) > 0]
    assert np.allclose(zs.mean(0), 0, atol=0.02) and np.allclose(zs.std(0), 1, atol=0.02)
    buf = io.BytesIO()
    np.savez(buf, **arr)
    json.dumps(S)
    print("selftest ok:", S["seconds"], "s;", len(buf.getvalue()) // 1024, "kB; layers", S["layers"]["top8_share"][0][:3])


if __name__ == "__main__" and "--selftest" in sys.argv:
    selftest()
