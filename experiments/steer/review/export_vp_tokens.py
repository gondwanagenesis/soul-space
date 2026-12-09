"""Export the 2B's trained virtual tokens (run vp-v1: 16 soft tokens per persona) for the site.

python experiments/steer/review/export_vp_tokens.py              vectors and norms only (no download)
python experiments/steer/review/export_vp_tokens.py --embed      also nearest vocabulary tokens and typical word norms;
                                                                 reads only the input-embedding tensor (about 1 GB) of
                                                                 huihui-ai/Huihui-Qwen3.5-2B-abliterated from Hugging Face,
                                                                 by byte range, cached in the scratch folder given by --cache

Writes experiments/steer/results/vp-v1/tokens.npz (float16 vectors of every persona except real people) and
tokens.json (per persona and token: norm, and with --embed the 8 nearest tokens by cosine with their cosines,
plus the vocabulary's norm percentiles). Real people (people:) are left out entirely.
"""
import argparse
import json
import os
import struct

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STEER = os.path.dirname(HERE)
REPO = "huihui-ai/Huihui-Qwen3.5-2B-abliterated"
FEATURED = ["role:parasite", "pan:south_asia:narakasura"]


def embedding_matrix(cache):
    """The input-embedding tensor only, read by byte range from the safetensors file that holds it."""
    out = os.path.join(cache, "q35-2b-abl_embed.npy")
    if os.path.exists(out):
        return np.load(out, mmap_mode="r")
    from huggingface_hub import HfFileSystem, hf_hub_download
    fs = HfFileSystem()
    files = [f.split("/")[-1] for f in fs.ls(REPO, detail=False)]
    if "model.safetensors.index.json" in files:
        idx = json.load(open(hf_hub_download(REPO, "model.safetensors.index.json", cache_dir=cache), encoding="utf-8"))
        name = next(k for k in idx["weight_map"] if k.endswith("embed_tokens.weight"))
        fname = idx["weight_map"][name]
    else:
        fname = "model.safetensors"
        name = None
    with fs.open(f"{REPO}/{fname}", "rb", block_size=0) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        name = name or next(k for k in header if k.endswith("embed_tokens.weight"))
        meta = header[name]
        a, b = meta["data_offsets"]
        f.seek(8 + n + a)
        raw = f.read(b - a)
    assert meta["dtype"] in ("BF16", "F16", "F32"), meta["dtype"]
    if meta["dtype"] == "BF16":
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
    else:
        t = torch.frombuffer(bytearray(raw), dtype={"F16": torch.float16, "F32": torch.float32}[meta["dtype"]]).float()
    E = t.reshape(meta["shape"]).numpy().astype(np.float32)
    os.makedirs(cache, exist_ok=True)
    np.save(out, E)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--cache", default=os.path.join(os.environ.get("TEMP", "/tmp"), "pspace-hf"))
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    soft = torch.load(os.path.join(STEER, "results", "raw", "vp-v1", "vp_soft.pt"), map_location="cpu", weights_only=False)
    soft = {p: v.float().numpy() for p, v in soft.items() if not p.startswith("people:")}
    dst = os.path.join(STEER, "results", "vp-v1")
    np.savez_compressed(os.path.join(dst, "tokens.npz"), **{p.replace(":", "__"): v.astype(np.float16) for p, v in soft.items()})
    res = {"model": REPO, "run": "vp-v1", "n_soft": 16, "featured": FEATURED,
           "note": "16 learned input vectors per persona, trained so the frozen 2B behaves as if given the persona's "
                   "system prompt (KL to the prompted model). Real people are left out.",
           "personas": {}}
    E = tok = None
    if a.embed:
        from transformers import AutoTokenizer
        E = embedding_matrix(a.cache)
        tok = AutoTokenizer.from_pretrained(REPO, cache_dir=a.cache)
        norms = np.linalg.norm(E, axis=1)
        res["vocab_norm_percentiles"] = {str(q): round(float(np.percentile(norms, q)), 4) for q in (5, 25, 50, 75, 95)}
        En = E / np.maximum(norms[:, None], 1e-8)
    for p, V in soft.items():
        rows = []
        for i, v in enumerate(V):
            r = {"i": i, "norm": round(float(np.linalg.norm(v)), 4)}
            if E is not None:
                c = En @ (v / max(np.linalg.norm(v), 1e-8))
                top = np.argsort(-c)[: a.k]
                r["nearest"] = [{"token": tok.decode([int(t)]), "id": int(t), "cos": round(float(c[t]), 4)} for t in top]
            rows.append(r)
        res["personas"][p] = rows
    json.dump(res, open(os.path.join(dst, "tokens.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({p: [r["norm"] for r in rows][:4] for p, rows in res["personas"].items() if p in FEATURED},
          res.get("vocab_norm_percentiles"))


if __name__ == "__main__":
    main()
