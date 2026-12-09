"""Where the model's favourite invented names sit in its word tables (9B generator and 27B). CPU only."""
import json
import modal

app = modal.App("pspace-weights")
hf = modal.Volume.from_name("persona-atlas-hf")
image = modal.Image.debian_slim().pip_install("numpy", "tokenizers")
SNAPS = {
    "9B": "/hf/hub/models--huihui-ai--Huihui-Qwen3.5-9B-abliterated/snapshots/05b9e7c9b978ba29bdb8f50a49c30e4b91183339",
    "27B": "/hf/hub/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated/snapshots/739e3c5b89849f6c238ce1e5b70008612ae42cdd",
}
NAMES = ["Glimmer", "Barnaby", "Silas", "Vellum", "Gristle", "Aethelgard", "Gloop", "Vesper", "Gossamer"]


def headers(snap):
    import os, struct
    out = {}
    for fn in sorted(os.listdir(snap)):
        if fn.endswith(".safetensors"):
            with open(os.path.join(snap, fn), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            for k, v in h.items():
                if k != "__metadata__":
                    out[k] = (fn, v["dtype"], v["shape"], v["data_offsets"], 8 + n)
    return out


@app.function(image=image, volumes={"/hf": hf}, cpu=4, memory=24000, timeout=1200)
def probe():
    import os
    import numpy as np
    from tokenizers import Tokenizer
    res = {}
    for label, snap in SNAPS.items():
        H = headers(snap)
        def rd(name):
            fn, dt, shape, (a, b), base = H[name]
            with open(os.path.join(snap, fn), "rb") as f:
                f.seek(base + a); raw = f.read(b - a)
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); u <<= 16
            return u.view(np.float32).reshape(shape)
        tok = Tokenizer.from_file(os.path.join(snap, "tokenizer.json"))
        ename = next(k for k in H if k.endswith("embed_tokens.weight") and "mtp" not in k)
        uname = "lm_head.weight" if "lm_head.weight" in H else ename
        gname = next(k for k in H if k.endswith("language_model.norm.weight") or k == "model.norm.weight")
        out = {}
        for which, tname in (("in", ename), ("out", uname)):
            M = rd(tname)
            if which == "out":
                M *= (1.0 + rd(gname))[None, :]
            M -= M.mean(0, keepdims=True)
            nrm = np.linalg.norm(M, axis=1) + 1e-8
            for nm in NAMES:
                ids = tok.encode(" " + nm, add_special_tokens=False).ids
                e = out.setdefault(nm, {"pieces": [tok.decode([i]) for i in ids]})
                if len(ids) == 1:
                    v = M[ids[0]]
                    s = (M @ v) / (nrm * nrm[ids[0]])
                    top = [int(j) for j in np.argsort(-s)[1:16]]
                    e[which] = [[tok.decode([j]), round(float(s[j]), 3)] for j in top]
                    e[which + "_norm_pct"] = round(float((nrm < nrm[ids[0]]).mean() * 100), 1)
            del M
        res[label] = out
    return res


@app.local_entrypoint()
def main(out: str):
    r = probe.remote()
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("WROTE", out)


@app.function(image=image, volumes={"/hf": hf}, cpu=1, memory=2048, timeout=300)
def firsts(names: dict):
    import os, collections
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(SNAPS["9B"], "tokenizer.json"))
    out = {}
    for k, lst in names.items():
        c = collections.Counter()
        for n in lst:
            ids = tok.encode(" " + n.strip(), add_special_tokens=False).ids
            if ids: c[tok.decode([ids[0]])] += 1
        out[k] = {"n": len(lst), "top": c.most_common(15), "G": c.get(" G", 0), "V": c.get(" V", 0)}
    return out


@app.local_entrypoint()
def first(inp: str, out: str):
    r = firsts.remote(json.load(open(inp, encoding="utf-8")))
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("WROTE", out)
