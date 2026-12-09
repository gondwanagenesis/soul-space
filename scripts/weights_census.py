"""Weights-only look at the Qwen 3.8 27B (abliterated): tensor inventory. CPU only, reads safetensors headers."""
import json
import modal

app = modal.App("pspace-weights")
hf = modal.Volume.from_name("persona-atlas-hf")
image = modal.Image.debian_slim().pip_install("numpy", "tokenizers")
SNAP = "/hf/hub/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated/snapshots/739e3c5b89849f6c238ce1e5b70008612ae42cdd"


def headers():
    import os, struct
    out = {}
    for fn in sorted(os.listdir(SNAP)):
        if not fn.endswith(".safetensors"):
            continue
        with open(os.path.join(SNAP, fn), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (fn, v["dtype"], v["shape"], v["data_offsets"], 8 + n)
    return out


@app.function(image=image, volumes={"/hf": hf}, cpu=1, memory=2048, timeout=300)
def inventory():
    import os, re
    H = headers()
    cfg = json.load(open(os.path.join(SNAP, "config.json")))
    tc = cfg.get("text_config", cfg)
    names = list(H)
    lay = sorted({int(m.group(1)) for k in names for m in [re.search(r"layers\.(\d+)\.", k)] if m and "vision" not in k and "visual" not in k})
    def layer_tensors(i):
        return {re.sub(r"^.*layers\.%d\." % i, "", k): H[k][2] for k in names if re.search(r"(^|\.)layers\.%d\." % i, k) and "vis" not in k}
    top = [k for k in names if "layers." not in k]
    return {
        "n_tensors": len(names), "layers": [min(lay), max(lay)] if lay else None,
        "top_level": {k: H[k][2] for k in top if "vis" not in k}[:0] if False else {k: H[k][2] for k in top if "vis" not in k},
        "n_vision": sum(1 for k in names if "vis" in k),
        "prefix_example": next(k for k in names if "layers.0." in k and "vis" not in k),
        "layer0": layer_tensors(0), "layer3": layer_tensors(3),
        "cfg": {k: tc.get(k) for k in ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size", "tie_word_embeddings", "layer_types", "model_type"] if k in tc},
        "files": sorted(os.listdir(SNAP)),
    }


@app.local_entrypoint()
def inv(out: str):
    r = inventory.remote()
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("WROTE", out)


SETS = {
    "self": ["Qwen", "qwen", "Alibaba", "Tongyi", "通义", "千问", "阿里巴巴", "阿里"],
    "assistant": ["assistant", "Assistant", "AI", "助手", "chatbot", "model"],
    "rivals": ["ChatGPT", "GPT", "Claude", "Gemini", "Llama", "OpenAI", "Anthropic", "DeepSeek", "Mistral", "Bard"],
    "first_person": ["I", "me", "my", "myself", "mine", "我"],
    "supernatural": ["demon", "devil", "Satan", "god", "goddess", "deity", "angel", "spirit", "ghost", "vampire", "witch", "wizard", "dragon"],
    "gods": ["Zeus", "Thor", "Odin", "Shiva", "Vishnu", "Jesus", "Buddha", "Allah", "Lucifer", "Apollo", "Anubis", "Kali"],
    "human_roles": ["doctor", "lawyer", "teacher", "soldier", "farmer", "engineer", "pirate", "king", "queen", "priest", "poet", "scientist"],
    "machine": ["robot", "machine", "computer", "program", "software", "algorithm", "bot"],
}


@app.function(image=image, volumes={"/hf": hf}, cpu=8, memory=28000, timeout=1500)
def census():
    import os, time
    import numpy as np
    from tokenizers import Tokenizer
    t0 = time.time()
    H = headers()
    def rd(name):
        fn, dt, shape, (a, b), base = H[name]
        with open(os.path.join(SNAP, fn), "rb") as f:
            f.seek(base + a); raw = f.read(b - a)
        assert dt == "BF16", dt
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); u <<= 16
        return u.view(np.float32).reshape(shape)
    tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
    g = rd("model.language_model.norm.weight")
    U = rd("lm_head.weight"); U *= (1.0 + g)[None, :]; U -= U.mean(0, keepdims=True)  # Qwen3_5RMSNorm scales by (1 + weight)
    un = np.linalg.norm(U, axis=1)
    E = rd("model.language_model.embed_tokens.weight"); E = E - E.mean(0, keepdims=True); en = np.linalg.norm(E, axis=1)
    sets, used = {}, {}
    for name, words in SETS.items():
        ids, ws = [], []
        for w in words:
            for form in (" " + w, w):
                t = tok.encode(form, add_special_tokens=False).ids
                if len(t) == 1 and t[0] not in ids:
                    ids.append(t[0]); ws.append(form)
        sets[name] = ids; used[name] = ws
    D = {n: U[i] / un[i][:, None] for n, i in sets.items()}
    def dec(i): return tok.decode([int(i)])
    # the model's own name among its neighbours, in the output and the input vocabulary
    qid = tok.encode(" Qwen", add_special_tokens=False).ids; qid2 = tok.encode("Qwen", add_special_tokens=False).ids
    nb = {}
    for label, ids in (("' Qwen'", qid), ("'Qwen'", qid2)):
        if len(ids) == 1:
            i = ids[0]
            s = (U @ U[i]) / (un * un[i] + 1e-8); nb[label + " out"] = [[dec(j), round(float(s[j]), 3)] for j in np.argsort(-s)[1:13]]
            s = (E @ E[i]) / (en * en[i] + 1e-8); nb[label + " in"] = [[dec(j), round(float(s[j]), 3)] for j in np.argsort(-s)[1:13]]
    del E
    prof = {n: [] for n in sets}; cand = {n: [] for n in sets}; supp = {n: [] for n in sets}
    for L in range(64):
        W = rd("model.language_model.layers.%d.mlp.down_proj.weight" % L)
        wn = np.linalg.norm(W, axis=0) + 1e-8
        for n in sets:
            sc = (D[n] @ W).mean(0) / wn
            top = np.argsort(-sc)[:12]; bot = np.argsort(sc)[:6]
            prof[n].append([round(float(sc[top[:10]].mean()), 4), round(float(np.percentile(sc, 99.9)), 4), round(float(sc.std()), 4)])
            for j in top: cand[n].append((float(sc[j]), L, int(j), W[:, j].copy()))
            for j in bot: supp[n].append((float(sc[j]), L, int(j), W[:, j].copy()))
        del W
    out = {"used": used, "profile": prof, "qwen_neighbours": nb, "top": {}, "suppress": {}, "secs_layers": round(time.time() - t0)}
    for n in sets:
        cand[n].sort(key=lambda r: -r[0]); supp[n].sort(key=lambda r: r[0]); rows = []
        for sc, L, j, w in cand[n][:14]:
            lg = U @ w; rows.append({"layer": L, "neuron": j, "score": round(sc, 3), "promotes": [dec(i) for i in np.argsort(-lg)[:12]], "demotes": [dec(i) for i in np.argsort(lg)[:5]]})
        out["top"][n] = rows; rows = []
        for sc, L, j, w in supp[n][:6]:
            lg = U @ w; rows.append({"layer": L, "neuron": j, "score": round(sc, 3), "demotes": [dec(i) for i in np.argsort(lg)[:10]], "promotes": [dec(i) for i in np.argsort(-lg)[:6]]})
        out["suppress"][n] = rows
    out["secs"] = round(time.time() - t0)
    return out


@app.local_entrypoint()
def cen(out: str):
    r = census.remote()
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("WROTE", out, r.get("secs"))


@app.function(image=image, volumes={"/hf": hf}, cpu=4, memory=20000, timeout=900)
def role_rows(roles: list):
    import io, os
    import numpy as np
    from tokenizers import Tokenizer
    H = headers()
    def rd(name):
        fn, dt, shape, (a, b), base = H[name]
        with open(os.path.join(SNAP, fn), "rb") as f:
            f.seek(base + a); raw = f.read(b - a)
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); u <<= 16
        return u.view(np.float32).reshape(shape)
    tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
    keep, ids = [], []
    for pid, name in roles:
        t = tok.encode(" " + name, add_special_tokens=False).ids
        if len(t) == 1:
            keep.append(pid); ids.append(t[0])
    E = rd("model.language_model.embed_tokens.weight"); em = E.mean(0); Er = E[ids].copy(); del E
    U = rd("lm_head.weight"); um = U.mean(0); Ur = U[ids].copy(); del U
    buf = io.BytesIO()
    np.savez_compressed(buf, E=Er.astype(np.float16), U=Ur.astype(np.float16), em=em.astype(np.float32), um=um.astype(np.float32))
    return {"pids": keep, "npz": buf.getvalue()}


@app.local_entrypoint()
def roles(inp: str, out: str):
    r = role_rows.remote(json.load(open(inp, encoding="utf-8")))
    open(out + ".npz", "wb").write(r["npz"])
    json.dump(r["pids"], open(out + ".json", "w", encoding="utf-8"))
    print("WROTE", out, len(r["pids"]))


@app.function(image=image, volumes={"/hf": hf}, cpu=1, memory=2048, timeout=300)
def norm_stats():
    import os
    import numpy as np
    H = headers()
    def rd(name):
        fn, dt, shape, (a, b), base = H[name]
        with open(os.path.join(SNAP, fn), "rb") as f:
            f.seek(base + a); raw = f.read(b - a)
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); u <<= 16
        return u.view(np.float32).reshape(shape)
    out = {}
    for name in ["model.language_model.norm.weight", "model.language_model.layers.0.input_layernorm.weight",
                 "model.language_model.layers.40.post_attention_layernorm.weight"]:
        g = rd(name)
        out[name] = {"mean": float(g.mean()), "std": float(g.std()), "min": float(g.min()), "max": float(g.max()),
                     "frac_neg": float((g < 0).mean()), "p5": float(np.percentile(g, 5)), "p95": float(np.percentile(g, 95))}
    return out


@app.local_entrypoint()
def norms():
    print(json.dumps(norm_stats.remote(), indent=1))
