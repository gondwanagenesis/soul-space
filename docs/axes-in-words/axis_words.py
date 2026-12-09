"""Translate the 9B map's ten axes into their nearest words, through the 9B's own word tables. CPU only."""
import json
import modal

app = modal.App("pspace-weights")
hf = modal.Volume.from_name("persona-atlas-hf")
image = modal.Image.debian_slim().pip_install("numpy", "tokenizers")
SNAP = "/hf/hub/models--huihui-ai--Huihui-Qwen3.5-9B-abliterated/snapshots/05b9e7c9b978ba29bdb8f50a49c30e4b91183339"


@app.function(image=image, volumes={"/hf": hf}, cpu=4, memory=20000, timeout=900)
def translate(dirs: list, k: int = 22):
    import os, re, struct
    import numpy as np
    from tokenizers import Tokenizer
    H = {}
    for fn in sorted(os.listdir(SNAP)):
        if fn.endswith(".safetensors"):
            with open(os.path.join(SNAP, fn), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            for kk, v in h.items():
                if kk != "__metadata__":
                    H[kk] = (fn, v["shape"], v["data_offsets"], 8 + n)
    def rd(name):
        fn, shape, (a, b), base = H[name]
        with open(os.path.join(SNAP, fn), "rb") as f:
            f.seek(base + a); raw = f.read(b - a)
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); u <<= 16
        return u.view(np.float32).reshape(shape)
    tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
    V = tok.get_vocab_size()
    words = [tok.decode([i]) for i in range(V)]
    ok = np.array([bool(re.fullmatch(r" ?[A-Za-z]{4,}", w)) or bool(re.fullmatch(r"[一-鿿]{2,}", w)) for w in words])
    D = np.array(dirs, dtype=np.float32); D /= np.linalg.norm(D, axis=1, keepdims=True)
    ename = next(x for x in H if x.endswith("embed_tokens.weight") and "mtp" not in x)
    gname = next(x for x in H if x.endswith("language_model.norm.weight") or x == "model.norm.weight")
    out = {}
    for which, tname in (("in", ename), ("out", "lm_head.weight" if "lm_head.weight" in H else ename)):
        M = rd(tname)
        if which == "out":
            M *= (1.0 + rd(gname))[None, :]
        M -= M.mean(0, keepdims=True)
        M = M[:V]
        nrm = np.linalg.norm(M, axis=1) + 1e-8
        S = (M @ D.T) / nrm[:, None]
        S[~ok] = 0.0
        res = []
        for a in range(D.shape[0]):
            s = S[:, a]
            hi = np.argsort(-s)[:k]; lo = np.argsort(s)[:k]
            res.append({"high": [[words[i].strip(), round(float(s[i]), 3)] for i in hi],
                        "low": [[words[i].strip(), round(float(s[i]), 3)] for i in lo]})
        # baseline: how large is a top cosine for random directions?
        rng = np.random.default_rng(0)
        R = rng.standard_normal((50, M.shape[1])).astype(np.float32); R /= np.linalg.norm(R, axis=1, keepdims=True)
        SR = (M @ R.T) / nrm[:, None]; SR[~ok] = 0.0
        out[which] = {"axes": res, "random_top_cos_mean": round(float(SR.max(0).mean()), 3)}
        del M, S, SR
    return out


@app.local_entrypoint()
def main(inp: str, out: str):
    r = translate.remote(json.load(open(inp))["dirs"])
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("WROTE", out)
