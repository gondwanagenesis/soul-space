"""Nearest vocabulary tokens for the 2B's trained virtual tokens (run vp-v1). CPU only; reads the cached 2B."""
import io
import json
import modal

app = modal.App("pspace-steer")
hf = modal.Volume.from_name("persona-atlas-hf")
image = modal.Image.debian_slim().pip_install("numpy", "tokenizers")
SNAP = "/hf/hub/models--huihui-ai--Huihui-Qwen3.5-2B-abliterated/snapshots/b2e291a65f29a9b148981fa5299caea5d35bd4c8"


@app.function(image=image, volumes={"/hf": hf}, cpu=2, memory=8192, timeout=600)
def nearest(npz_bytes: bytes, k: int = 6):
    import os
    import struct
    import numpy as np
    from tokenizers import Tokenizer

    files = os.listdir(SNAP)
    if "model.safetensors.index.json" in files:
        idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))
        name = next(n for n in idx["weight_map"] if n.endswith("embed_tokens.weight"))
        fname = idx["weight_map"][name]
    else:
        fname, name = "model.safetensors", None
    path = os.path.join(SNAP, fname)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        if name is None:
            name = next(t for t in header if t.endswith("embed_tokens.weight"))
        meta = header[name]
        a, b = meta["data_offsets"]
        f.seek(8 + n + a)
        raw = f.read(b - a)
    assert meta["dtype"] == "BF16", meta["dtype"]
    u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    E = u.view(np.float32).reshape(meta["shape"])
    norms = np.linalg.norm(E, axis=1)
    En = E / np.maximum(norms[:, None], 1e-8)
    tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
    z = np.load(io.BytesIO(npz_bytes))
    out = {"vocab_norm_pct": {p: float(np.percentile(norms, p)) for p in (5, 50, 95)}, "personas": {}}
    for key in z.files:
        V = z[key].astype(np.float32)
        Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
        S = Vn @ En.T
        rows = []
        for i in range(V.shape[0]):
            top = np.argsort(-S[i])[:k]
            rows.append({"i": i, "norm": float(np.linalg.norm(V[i])),
                         "near": [[tok.decode([int(t)]), round(float(S[i, t]), 3)] for t in top]})
        g = Vn.mean(0)
        g = g / np.linalg.norm(g)
        gs = En @ g
        gtop = np.argsort(-gs)[:12]
        out["personas"][key] = {"tokens": rows, "gist": [[tok.decode([int(t)]), round(float(gs[t]), 3)] for t in gtop]}
    return out


@app.local_entrypoint()
def main(npz: str, out: str):
    res = nearest.remote(open(npz, "rb").read())
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("WROTE", out, len(res["personas"]))


INIT = "Please answer the questions in this conversation clearly and accurately. Keep each answer focused on"


@app.function(image=image, volumes={"/hf": hf}, cpu=2, memory=8192, timeout=600)
def shifts(npz_bytes: bytes, k: int = 8):
    import os, struct
    import numpy as np
    from tokenizers import Tokenizer
    idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json"))) if os.path.exists(os.path.join(SNAP, "model.safetensors.index.json")) else None
    if idx:
        name = next(n for n in idx["weight_map"] if n.endswith("embed_tokens.weight")); fname = idx["weight_map"][name]
    else:
        fname, name = "model.safetensors", None
    with open(os.path.join(SNAP, fname), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; header = json.loads(f.read(n))
        name = name or next(t for t in header if t.endswith("embed_tokens.weight"))
        a, b = header[name]["data_offsets"]; f.seek(8 + n + a); raw = f.read(b - a)
    E = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(header[name]["shape"])
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
    ids = tok.encode(INIT, add_special_tokens=False).ids
    z = np.load(io.BytesIO(npz_bytes)); keys = list(z.files)
    V = {k_: z[k_].astype(np.float32) for k_ in keys}
    assert len(ids) == V[keys[0]].shape[0], (len(ids), [tok.decode([i]) for i in ids])
    I = E[ids]
    M = np.mean([V[k_] for k_ in keys], axis=0)
    def near(vec, kk):
        v = vec / max(np.linalg.norm(vec), 1e-8); s = En @ v; top = np.argsort(-s)[:kk]
        return [[tok.decode([int(t)]), round(float(s[t]), 3)] for t in top]
    out = {"init_tokens": [tok.decode([i]) for i in ids], "personas": {}}
    for k_ in keys:
        D = V[k_] - I          # shift from the starting sentence
        P = V[k_] - M          # what sets this persona apart from the other eight
        out["personas"][k_] = {
            "moved": [round(float(np.linalg.norm(D[i]) / np.linalg.norm(I[i])), 2) for i in range(len(ids))],
            "shift_tokens": [near(D[i], 4) for i in range(len(ids))],
            "shift_gist": near(D.sum(0), k * 2),
            "own_gist": near(P.sum(0), k * 2),
            "own_tokens": [near(P[i], 3) for i in range(len(ids))],
        }
    return out


@app.local_entrypoint()
def delta(npz: str, out: str):
    res = shifts.remote(open(npz, "rb").read())
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("WROTE", out, len(res["personas"]))


STOP = {"you", "are", "that", "from", "with", "associated", "who", "and", "the", "this", "person", "works", "occupation",
        "your", "work", "about", "other", "through", "their", "into", "drawn", "survives", "creates", "shares", "pursues"}


@app.function(image=image, volumes={"/hf": hf}, cpu=2, memory=8192, timeout=600)
def structure(npz_bytes: bytes, prompts: dict):
    import os, struct
    import numpy as np
    from tokenizers import Tokenizer
    ip = os.path.join(SNAP, "model.safetensors.index.json")
    if os.path.exists(ip):
        idx = json.load(open(ip)); name = next(n for n in idx["weight_map"] if n.endswith("embed_tokens.weight")); fname = idx["weight_map"][name]
    else:
        fname, name = "model.safetensors", None
    with open(os.path.join(SNAP, fname), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; header = json.loads(f.read(n))
        name = name or next(t for t in header if t.endswith("embed_tokens.weight"))
        a, b = header[name]["data_offsets"]; f.seek(8 + n + a); raw = f.read(b - a)
    E = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(header[name]["shape"])
    mu = E.mean(0); Ec = E - mu; Ecn = Ec / np.maximum(np.linalg.norm(Ec, axis=1, keepdims=True), 1e-8)
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
    ids = tok.encode(INIT, add_special_tokens=False).ids
    z = np.load(io.BytesIO(npz_bytes)); keys = list(z.files)
    V = {k: z[k].astype(np.float32) for k in keys}; I = E[ids]
    D = {k: V[k] - I for k in keys}; Sh = np.mean([D[k] for k in keys], axis=0); U = {k: D[k] - Sh for k in keys}
    def unit(v): return v / max(np.linalg.norm(v), 1e-8)
    def near(vec, kk, M=En): 
        s = M @ unit(vec); top = np.argsort(-s)[:kk]; return [[tok.decode([int(t)]), round(float(s[t]), 3)] for t in top]
    def pr(M):
        s = np.linalg.svd(M, compute_uv=False) ** 2; return round(float(s.sum() ** 2 / (s ** 2).sum()), 2)
    cont = {}
    for k in keys:
        t = tok.encode(prompts[k], add_special_tokens=False).ids
        keep = []
        for i in t:
            w = tok.decode([i]).strip()
            if len(w) >= 4 and w.isalpha() and w.lower() not in STOP and i not in ids: keep.append(i)
        cont[k] = sorted(set(keep))
    A = [[0.0] * len(keys) for _ in keys]; B = [[0.0] * len(keys) for _ in keys]
    for ai, a_ in enumerate(keys):
        g = unit(U[a_].sum(0)); Un = U[a_] / np.linalg.norm(U[a_], axis=1, keepdims=True)
        for bi, b_ in enumerate(keys):
            T = Ecn[cont[b_]]
            A[ai][bi] = round(float((T @ g).mean()), 3)
            B[ai][bi] = round(float((T @ Un.T).max(1).mean()), 3)
    flat = {k: unit(U[k].ravel()) for k in keys}; gist = {k: unit(U[k].sum(0)) for k in keys}; dflat = {k: unit(D[k].ravel()) for k in keys}
    return {
        "keys": keys,
        "content_words": {k: [tok.decode([i]).strip() for i in cont[k]] for k in keys},
        "energy": {"init": round(float((I ** 2).sum()), 3), "shared": round(float((Sh ** 2).sum()), 3),
                   "specific_mean": round(float(np.mean([(U[k] ** 2).sum() for k in keys])), 3),
                   "total_mean": round(float(np.mean([(D[k] ** 2).sum() for k in keys])), 3)},
        "moved_by_position": [round(float(np.mean([np.linalg.norm(D[k][i]) / np.linalg.norm(I[i]) for k in keys])), 2) for i in range(len(ids))],
        "shared_by_position": [round(float(np.linalg.norm(Sh[i]) / np.linalg.norm(I[i])), 2) for i in range(len(ids))],
        "specific_by_position": [round(float(np.mean([np.linalg.norm(U[k][i]) / np.linalg.norm(I[i]) for k in keys])), 2) for i in range(len(ids))],
        "shared_near": near(Sh.sum(0), 24), "shared_near_centered": near(Sh.sum(0), 24, Ecn),
        "shared_per_pos": [near(Sh[i], 3) for i in range(len(ids))],
        "pr_specific": {k: pr(U[k]) for k in keys}, "pr_total": {k: pr(D[k]) for k in keys},
        "cos_specific_flat": [[round(float(flat[a_] @ flat[b_]), 3) for b_ in keys] for a_ in keys],
        "cos_specific_gist": [[round(float(gist[a_] @ gist[b_]), 3) for b_ in keys] for a_ in keys],
        "cos_total_flat": [[round(float(dflat[a_] @ dflat[b_]), 3) for b_ in keys] for a_ in keys],
        "align_gist": A, "align_slot": B,
        "init": I.astype(np.float16).tolist(),
    }


@app.local_entrypoint()
def struct_run(npz: str, prompts: str, out: str):
    res = structure.remote(open(npz, "rb").read(), json.load(open(prompts, encoding="utf-8")))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print("WROTE", out)
