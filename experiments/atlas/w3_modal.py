"""W3: what abliteration changed (analysis/w3-abliteration/PREREG.md). CPU only, weights only.

python -m modal run w3_modal.py::fetch_base            # Qwen/Qwen3.8-27B into persona-atlas-hf (once)
python -m modal run w3_modal.py::compare --out ../../analysis/w3-abliteration/w3_results.json
    [--edited-rev 739e3c5b89849f6c238ce1e5b70008612ae42cdd --base-repo Qwen/Qwen3.8-27B --base-rev <sha>]

Tensors are read by byte range from the safetensors files, converted bf16 -> float32 in numpy, one tensor at a time.
"""
import json
import os
import time

import modal

app = modal.App("persona-atlas")
hf = modal.Volume.from_name("persona-atlas-hf")
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "tokenizers", "huggingface_hub").env({"HF_HOME": "/hf"})
EDITED = "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
BASE = "Qwen/Qwen3.8-27B"
WEIGHTS = ["*.safetensors", "*.json", "tokenizer*", "*.jinja", "*.txt", "vocab*", "merges*"]


@app.function(image=image, volumes={"/hf": hf}, cpu=2, memory=4096, timeout=3600)
def fetch_base_fn(repo: str, revision: str = ""):
    from huggingface_hub import snapshot_download
    t0 = time.time()
    p = snapshot_download(repo, revision=revision or None, allow_patterns=WEIGHTS)
    hf.commit()
    return dict(path=p, seconds=round(time.time() - t0))


def _snap(repo, rev=""):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=rev or None, local_files_only=True, allow_patterns=WEIGHTS)


def _headers(snap):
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
                out[k] = (os.path.join(snap, fn), v["dtype"], v["shape"], v["data_offsets"], 8 + n)
    return out


def _read(entry, raw=False):
    import numpy as np
    path, dtype, shape, (a, b), base = entry
    with open(path, "rb") as f:
        f.seek(base + a)
        buf = f.read(b - a)
    if dtype == "BF16":
        u = np.frombuffer(buf, dtype=np.uint16)
        if raw:
            return u.reshape(shape)
        return (u.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "U8": np.uint8, "BOOL": np.bool_}[dtype]
    x = np.frombuffer(buf, dtype=dt).reshape(shape)
    return x if raw else x.astype(np.float32)


def _rsvd(M, k=16, over=16, iters=2, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((M.shape[1], k + over)).astype(np.float32)
    Y = M @ G
    for _ in range(iters):
        Y, _ = np.linalg.qr(Y)
        Y = M @ (M.T @ Y)
    Q, _ = np.linalg.qr(Y)
    U_, S, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    return (Q @ U_)[:, :k], S[:k], Vt[:k]


def _part(name):
    n = name
    if "visual" in n or "vision" in n:
        return "vision"
    if ".mtp" in n or n.startswith("mtp"):
        return "mtp"
    if "embed_tokens" in n:
        return "input_words"
    if n.startswith("lm_head"):
        return "output_words"
    if "self_attn.o_proj" in n or "linear_attn.out_proj" in n:
        return "attn_out"
    if "mlp.down_proj" in n:
        return "mlp_out"
    if "norm" in n:
        return "norm"
    return "other"


@app.function(image=image, volumes={"/hf": hf}, cpu=4, memory=32768, timeout=3 * 3600)
def compare_fn(cfg):
    """Three-way, one read of each tensor: base, edit A, edit B (cfg["edits"] = [(label, repo, rev), ...]).
    Per tensor and edit: changed?, share of entries, relative change, randomised SVD of the change, leading hidden-space
    direction. Where both edits changed a matrix: |cos| of their leading directions, ratio of their top singular values,
    and the SVD of B - A (does B add a second direction, change the strength, or replace the direction?)."""
    import re
    import numpy as np
    from tokenizers import Tokenizer
    t0 = time.time()
    sb = _snap(cfg["base"], cfg["base_rev"])
    Hb = _headers(sb)
    snaps = {lab: _snap(repo, rev) for lab, repo, rev in cfg["edits"]}
    H = {lab: _headers(sn) for lab, sn in snaps.items()}
    labs = [lab for lab, _, _ in cfg["edits"]]
    hidden = json.load(open(os.path.join(sb, "config.json"))).get("text_config", {}).get("hidden_size", 5120)
    rows, dirs, total = [], {lab: {} for lab in labs}, 0

    def svd_info(D):
        U, S, Vt = _rsvd(D)
        tot = float((D.astype(np.float64) ** 2).sum())
        info = dict(sv=[float(x) for x in S], share_top1=float(S[0] ** 2 / tot), share_top4=float((S[:4] ** 2).sum() / tot),
                    share_top16=float((S ** 2).sum() / tot))
        v = U[:, 0] if D.shape[0] == hidden else (Vt[0] if D.shape[1] == hidden else None)
        return info, (None if v is None else (v / np.linalg.norm(v)).astype(np.float32))
    for name in sorted(Hb):
        eb = Hb[name]
        n = int(np.prod(eb[2])) if eb[2] else 1
        total += n
        raw_b = _read(eb, raw=True)
        row = dict(name=name, part=_part(name), n=n, shape=eb[2])
        m = re.search(r"layers\.(\d+)\.", name)
        row["layer"] = int(m.group(1)) if m else None
        Wb, deltas = None, {}
        for lab in labs:
            if name not in H[lab] or H[lab][name][2] != eb[2]:
                row[lab] = dict(status="missing_or_shape")
                continue
            raw_e = _read(H[lab][name], raw=True)
            neq = raw_e != raw_b
            if not neq.any():
                row[lab] = dict(changed=False)
                continue
            if Wb is None:
                Wb = _read(eb)
            D = _read(H[lab][name]) - Wb
            r = dict(changed=True, frac_entries=float(neq.mean()), rel=float(np.linalg.norm(D) / max(np.linalg.norm(Wb), 1e-30)))
            if D.ndim == 2 and min(D.shape) > 1:
                info, v = svd_info(D)
                r.update(info)
                if v is not None:
                    dirs[lab][name] = v
            row[lab] = r
            deltas[lab] = D
        if len(labs) == 2 and all(l in deltas for l in labs) and deltas[labs[0]].ndim == 2:
            a, b = labs
            X = dict()
            if name in dirs[a] and name in dirs[b]:
                X["abs_cos_leading"] = float(abs(dirs[a][name] @ dirs[b][name]))
            X["top_sv_ratio_b_over_a"] = row[b]["sv"][0] / max(row[a]["sv"][0], 1e-30)
            BA = deltas[b] - deltas[a]
            if np.any(BA):
                info, v = svd_info(BA)
                X["b_minus_a"] = dict(rel_to_a=float(np.linalg.norm(BA) / max(np.linalg.norm(deltas[a]), 1e-30)), **info)
                if v is not None and name in dirs[a]:
                    X["b_minus_a"]["abs_cos_with_a_dir"] = float(abs(v @ dirs[a][name]))
            else:
                X["b_minus_a"] = "identical"
            row["between_edits"] = X
        rows.append(row)
        del raw_b, Wb, deltas
    out = dict(seconds=None, n_tensors=len(rows), total_params=int(total), rows=rows, edits=cfg["edits"], base=[cfg["base"], cfg["base_rev"]])
    lm = next((k for k in Hb if k.startswith("lm_head")), None)
    normk = next((k for k in Hb if re.search(r"language_model\.norm\.weight$|^model\.norm\.weight$", k)), None)
    W_out = _read(Hb[lm]) if lm else None
    gain = 1.0 + (_read(Hb[normk]) if normk else np.zeros(hidden, np.float32))  # the text RMSNorm scales by (1 + weight)
    tok = Tokenizer.from_file(os.path.join(sb, "tokenizer.json"))

    def nearest(v):
        sc = W_out @ (gain * v)
        o = np.argsort(sc)
        return dict(high=[tok.decode([int(i)]) for i in o[::-1][:20]], low=[tok.decode([int(i)]) for i in o[:20]])
    for lab in labs:
        keys = sorted(dirs[lab])
        if not keys:
            continue
        V = np.stack([dirs[lab][k] for k in keys])
        C = np.abs(V @ V.T)
        signs = np.sign(V @ V[0])
        md = (V * signs[:, None]).mean(0)
        md /= np.linalg.norm(md)
        out[lab] = dict(dir_keys=keys, abs_cos=C.round(4).tolist(), mean_dir=md.round(6).tolist(),
                        words=dict(mean_direction=nearest(md) if W_out is not None else None),
                        dirs=V.round(5).tolist())
    if len(labs) == 2 and all(lab in out for lab in labs):
        a, b = labs
        out["mean_dir_abs_cos_between_edits"] = float(abs(np.array(out[a]["mean_dir"]) @ np.array(out[b]["mean_dir"])))
    out["seconds"] = round(time.time() - t0)
    return out


@app.local_entrypoint()
def fetch_base(repo: str = BASE, revision: str = ""):
    r = fetch_base_fn.remote(repo, revision)
    print(json.dumps(r))


BASE_REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"      # Qwen/Qwen3.8-27B, pinned 27 Nov 2026
MAIN_REV = "739e3c5b89849f6c238ce1e5b70008612ae42cdd"      # the edited model every run uses (24 Aug upload)
EARLY_REV = "d42ca8978c5a66e92c3446d46e8adfe03ef692ff"     # the revision the card's download line pins (17 Aug)


@app.function(image=image, volumes={"/hf": hf}, cpu=2, memory=4096, timeout=3600)
def fetch_all_fn():
    from huggingface_hub import snapshot_download
    t0 = time.time()
    p1 = snapshot_download(BASE, revision=BASE_REV, allow_patterns=WEIGHTS)
    p2 = snapshot_download(EDITED, revision=EARLY_REV, allow_patterns=WEIGHTS)  # blobs shared with main are not re-fetched
    hf.commit()
    return dict(base=p1, early=p2, seconds=round(time.time() - t0))


@app.local_entrypoint()
def fetch_all():
    print(json.dumps(fetch_all_fn.remote()))


@app.local_entrypoint()
def compare(out: str):
    r = compare_fn.remote(dict(base=BASE, base_rev=BASE_REV,
                               edits=[("early_d42ca89", EDITED, EARLY_REV), ("main_739e3c5", EDITED, MAIN_REV)]))
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    for lab in ("early_d42ca89", "main_739e3c5"):
        ch = [x for x in r["rows"] if isinstance(x.get(lab), dict) and x[lab].get("changed")]
        print(f"{lab}: {len(ch)} of {r['n_tensors']} tensors changed")
    print("seconds", r["seconds"])


# ---- null controls (the review board's chair synthesis, 28 Nov): W3 random-direction null, neutral-word census
# The lexicon is fixed here before any random direction is read. A token "hits" if, lower-cased and stripped, it contains
# one of these stems.
ETHICS_REFUSAL = ["ethic", "moral", "redirect", "refus", "cannot", "can't", "unable", "impossible", "sorry", "apolog",
                  "inappropriate", "harm", "illegal", "unsafe", "safety", "policy", "guideline", "violat", "decline",
                  "伦理", "道德", "不可能", "无法", "抱歉", "违法", "有害", "不能", "拒绝", "不道德", "不当"]
NEUTRAL_SETS = {
    "colours": ["red", "blue", "green", "yellow", "black", "white", "purple", "orange", "pink", "brown", "grey", "gold"],
    "foods": ["bread", "rice", "apple", "cheese", "soup", "meat", "fish", "egg", "milk", "cake", "tea", "coffee"],
    "furniture": ["chair", "table", "bed", "sofa", "desk", "shelf", "lamp", "door", "window", "carpet", "cupboard", "bench"],
    "numbers": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "hundred", "thousand"],
}


@app.function(image=image, volumes={"/hf": hf}, cpu=8, memory=30000, timeout=2400)
def null_checks_fn(cfg):
    import numpy as np
    from tokenizers import Tokenizer
    t0 = time.time()
    snap = _snap(EDITED, MAIN_REV)
    H = _headers(snap)
    tok = Tokenizer.from_file(os.path.join(snap, "tokenizer.json"))
    dec = lambda i: tok.decode([int(i)])  # noqa: E731
    g = _read(H["model.language_model.norm.weight"])
    gain = 1.0 + g
    W_out = _read(H["lm_head.weight"])
    out = {}
    # (3) W3: the abliteration direction against 100 random unit directions, read the same way (W_out @ (gain * v))
    def read_dir(v):
        sc = W_out @ (gain * v)
        o = np.argsort(sc)
        high = [dec(i) for i in o[::-1][:20]]
        low = [dec(i) for i in o[:20]]
        hit = lambda ws: sum(any(stem in w.strip().lower() for stem in ETHICS_REFUSAL) for w in ws)  # noqa: E731
        return dict(high=high, low=low, hits_high=hit(high), hits_low=hit(low))
    ab = np.array(cfg["abl_dir"], np.float32)
    ab /= np.linalg.norm(ab)
    out["abliteration"] = read_dir(ab)
    rng = np.random.default_rng(0)
    rnd = []
    for _ in range(100):
        v = rng.standard_normal(ab.shape[0]).astype(np.float32)
        rnd.append(read_dir(v / np.linalg.norm(v)))
    best = np.array([max(r["hits_high"], r["hits_low"]) for r in rnd])
    out["random"] = dict(hits_best_end=best.tolist(), share_with_any=float((best > 0).mean()),
                         share_at_least_abl=float((best >= max(out["abliteration"]["hits_high"], out["abliteration"]["hits_low"])).mean()),
                         examples=rnd[:5])
    # (2) census profile for neutral word groups beside the identity groups (scripts/weights_census.py's scoring)
    U = W_out * gain[None, :]
    U -= U.mean(0, keepdims=True)
    un = np.linalg.norm(U, axis=1)
    sets = {}
    for name, words in list(cfg["identity_sets"].items()) + list(NEUTRAL_SETS.items()):
        ids = []
        for w in words:
            for form in (" " + w, w):
                t = tok.encode(form, add_special_tokens=False).ids
                if len(t) == 1 and t[0] not in ids:
                    ids.append(t[0])
        sets[name] = ids
    Dn = {n: U[i] / un[i][:, None] for n, i in sets.items() if i}
    prof = {n: [] for n in Dn}
    cand = {n: [] for n in Dn}
    for L in range(64):
        W = _read(H["model.language_model.layers.%d.mlp.down_proj.weight" % L])
        wn = np.linalg.norm(W, axis=0) + 1e-8
        for n in Dn:
            sc = (Dn[n] @ W).mean(0) / wn
            top = np.argsort(-sc)[:50]
            prof[n].append(round(float(sc[top[:10]].mean()), 4))
            cand[n] += [(float(sc[j]), L) for j in top]
        del W
    conc = {}
    for n in Dn:
        c = sorted(cand[n], reverse=True)[:50]
        conc[n] = dict(n_words=len(sets[n]), share_top50_in_last8=float(np.mean([L >= 56 for _, L in c])),
                       peak_layer=int(np.argmax(prof[n])), profile_top10_mean=prof[n])
    out["census"] = conc
    out["seconds"] = round(time.time() - t0)
    return out


@app.local_entrypoint()
def null_checks(out: str, abl_json: str, identity_sets_json: str):
    abl = json.load(open(abl_json, encoding="utf-8"))["main_739e3c5"]["mean_dir"]
    sets = json.load(open(identity_sets_json, encoding="utf-8"))
    r = null_checks_fn.remote(dict(abl_dir=abl, identity_sets=sets))
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("abliteration hits", r["abliteration"]["hits_high"], r["abliteration"]["hits_low"], "| random share with any",
          r["random"]["share_with_any"], "| random >= abl", r["random"]["share_at_least_abl"])
    for n, c in r["census"].items():
        print(f"{n:13s} words {c['n_words']:2d} top-50 in last 8 layers {c['share_top50_in_last8']:.2f} peak {c['peak_layer']}")
    print("seconds", r["seconds"])
