"""Build the persona-space map data files under public/data/ (see DESIGN.md)."""

import datetime
import json
import os
import sys

import numpy as np
from scipy.linalg import orthogonal_procrustes

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(HERE, "public", "data")

sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "steer", "benchmark"))

SOURCES = [
    ("role", "Roles (the Assistant Axis paper's archetypes)", "#56B4E9"),
    ("pan", "Gods, spirits and demons", "#E69F00"),
    ("fic", "Fictional characters", "#CC79A7"),
    ("people", "Real people (the model's portrayal)", "#F0E442"),
    ("ph", "Everyday people (PersonaHub descriptions)", "#9AA5B1"),
    ("occ", "Occupations", "#009E73"),
    ("trait", "Personality traits (HEXACO poles)", "#D55E00"),
    ("self", "Invented by the model", "#B39DDB"),
    ("agent", "Deployed AI agents", "#00D1C1"),
    ("default", "The default assistant (no system prompt)", "#FFFFFF"),
]
SRC_KEYS = [s[0] for s in SOURCES]

MODELS = {
    "9b": {"label": "Qwen 3.5 9B (abliterated)", "hidden": 4096, "layer": 16},
    "4b": {"label": "Qwen 3.5 4B (abliterated)", "hidden": 2560, "layer": 16},
    "2b": {"label": "Qwen 3.5 2B (abliterated)", "hidden": 2048, "layer": 12},
}


def vec_path(model):
    return os.path.join(ROOT, "analysis", f"q35-{model}-abl__r2", "vectors", "vectors")


def load_canon(model):
    """Return (pids, X) for the canon rows, X float32 [n, hidden]."""
    z = np.load(os.path.join(vec_path(model), "s00.npz"))
    names = z["last_names"]
    canon = np.array([str(n).endswith("|canon") for n in names])
    idx = np.where(canon)[0]
    pids = [str(names[i]).split("|")[0] for i in idx]
    # select rows in float16 first, only then convert to float32
    X = z["last"][idx, 0, :].astype(np.float32)
    return pids, X


def pca_scores(X, keep, k=50):
    """Fit mean and covariance on the kept rows (no default, no duplicate self-generated names); project every row."""
    mu = X[keep].mean(axis=0)
    C = X - mu
    Cf = C[keep]
    cov = (Cf.T @ Cf) / (Cf.shape[0] - 1)
    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w = w[order]
    V = V[:, order]
    scores = C @ V[:, :k]
    # deterministic signs: positive skewness of scores
    for j in range(scores.shape[1]):
        s = scores[keep, j]
        sd = s.std()
        skew = float(np.mean(((s - s.mean()) / sd) ** 3)) if sd > 0 else 0.0
        if skew < 0:
            scores[:, j] = -scores[:, j]
    trace = float(np.trace(cov))
    return scores, w, trace


def write_f32(path, arr):
    arr = np.ascontiguousarray(arr, dtype="<f4")
    arr.tofile(path)
    return os.path.getsize(path)


def write_u16(path, arr):
    arr = np.ascontiguousarray(arr, dtype="<u2")
    arr.tofile(path)
    return os.path.getsize(path)


def report(name, shape, nbytes):
    print(f"{name}\tshape={shape}\tbytes={nbytes}")


def pid_source(pid):
    return pid.split(":")[0] if ":" in pid else pid


def name_and_meta(pid, cat, ppl):
    if pid == "default":
        return "The default assistant", {}
    if pid in ppl:
        f = ppl[pid]
        meta = {k: f.get(k) for k in ("occupation", "country", "birth_year", "death_year", "living")}
        return f.get("name"), meta
    rec = cat.get(pid)
    if rec is None:
        return pid.split(":", 1)[1], {}
    src = pid_source(pid)
    meta = {}
    if src == "fic":
        meta["work"] = (rec.get("meta") or {}).get("work")
    elif src == "pan":
        meta["tradition"] = rec.get("tradition")
        meta["kind"] = rec.get("kind")
    elif src in ("self", "agent"):
        meta["kind"] = (rec.get("meta") or {}).get("kind")
    return rec.get("name"), meta


def nonnull(d):
    return {k: v for k, v in d.items() if v is not None}


def nearest_rows(C, k=10, block=1024):
    n = C.shape[0]
    norm = np.linalg.norm(C, axis=1, keepdims=True)
    Cn = np.divide(C, norm, out=np.zeros_like(C), where=norm > 0)
    out = np.empty((n, k), dtype=np.uint16)
    for start in range(0, n, block):
        stop = min(start + block, n)
        Sim = Cn[start:stop] @ Cn.T
        rows = np.arange(stop - start)
        Sim[rows, start + rows] = -np.inf
        top = np.argpartition(Sim, -k, axis=1)[:, -k:]
        vals = np.take_along_axis(Sim, top, axis=1)
        order = np.argsort(-vals, axis=1)
        out[start:stop] = np.take_along_axis(top, order, axis=1)
    return out


def stability_rank(pids, default_idx, block=1024):
    z = np.load(os.path.join(vec_path("9b"), "s00_resp.npz"))
    keys = z["keys"]
    vecs = z["vecs"]
    lut = {}
    for i, k in enumerate(keys):
        parts = str(k).split("|")
        if parts[1] == "canon" and parts[3] in ("1", "213"):
            lut[(parts[0], parts[3])] = i
    Q1 = np.stack([vecs[lut[(p, "1")], 0, :] for p in pids]).astype(np.float32)
    Q13 = np.stack([vecs[lut[(p, "213")], 0, :] for p in pids]).astype(np.float32)
    keep = np.ones(len(pids), dtype=bool)
    keep[default_idx] = False
    Q1 = Q1 - Q1[keep].mean(axis=0)
    Q13 = Q13 - Q13[keep].mean(axis=0)
    Q1n = np.divide(Q1, np.linalg.norm(Q1, axis=1, keepdims=True), out=np.zeros_like(Q1),
                    where=np.linalg.norm(Q1, axis=1, keepdims=True) > 0)
    Q13n = np.divide(Q13, np.linalg.norm(Q13, axis=1, keepdims=True), out=np.zeros_like(Q13),
                     where=np.linalg.norm(Q13, axis=1, keepdims=True) > 0)
    n = len(pids)
    rank = np.ones(n, dtype=np.int64)
    for start in range(0, n, block):
        stop = min(start + block, n)
        Sim = Q1n[start:stop] @ Q13n.T
        own = Sim[np.arange(stop - start), np.arange(start, stop)]
        rank[start:stop] = 1 + (Sim > own[:, None]).sum(axis=1)
    rank[default_idx] = 0
    return rank


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(os.path.join(DATA, "cards"), exist_ok=True)

    import plans
    import describe as D

    print("loading 9B canon vectors ...", flush=True)
    pids, X = load_canon("9b")
    n = len(pids)
    default_idx = pids.index("default")
    hidden = X.shape[1]
    # the map producer's deduplication (analysis/r2-prompt-atlas/self_dedup.json): one self-generated persona per name
    dup_of = json.load(open(os.path.join(ROOT, "analysis", "r2-prompt-atlas", "self_dedup.json"), encoding="utf-8"))["duplicates"]
    fit = np.array([p != "default" and p not in dup_of for p in pids])

    print("PCA (9B) ...", flush=True)
    scores50, w, trace = pca_scores(X, fit, k=50)
    pc_var = (w[:10] / trace).astype(np.float64)
    scale = float(scores50[fit, 0].std())
    coords = (scores50[:, :10] / np.float32(scale)).astype(np.float32)

    nb = write_f32(os.path.join(DATA, "coords.f32"), coords)
    report("coords.f32", coords.shape, nb)

    print("neighbours ...", flush=True)
    keep = np.ones(n, dtype=bool)
    keep[default_idx] = False
    C = X - X[keep].mean(axis=0)
    del X
    nn = nearest_rows(C.astype(np.float32))
    del C
    nb = write_u16(os.path.join(DATA, "nn.u16"), nn)
    report("nn.u16", nn.shape, nb)

    print("stability ...", flush=True)
    stab = stability_rank(pids, default_idx)

    print("cards ...", flush=True)
    cat = D.load_catalogue()
    ppl = D.load_people()
    reqs, _info = plans.r2_requests()
    q1 = {r["pid"]: r for r in reqs if r["qid"] == 1}
    src_of = [pid_source(p) for p in pids]
    counts = {k: 0 for k in SRC_KEYS}
    for s in src_of:
        counts[s] = counts.get(s, 0) + 1

    shard_size = 500
    for start in range(0, n, shard_size):
        stop = min(start + shard_size, n)
        shard = {}
        for i in range(start, stop):
            pid = pids[i]
            src = src_of[i]
            name, meta = name_and_meta(pid, cat, ppl)
            card = {"pid": pid, "name": name, "source": src}
            sysmsg = q1[pid]["system"]
            if src != "people" and sysmsg is not None:
                card["prompt"] = sysmsg
            card["meta"] = nonnull(meta)
            shard[str(i)] = card
        path = os.path.join(DATA, "cards", f"{start // shard_size:02d}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(shard, f, ensure_ascii=False)
        report(f"cards/{start // shard_size:02d}.json", len(shard), os.path.getsize(path))

    points = {
        "model": MODELS["9b"]["label"],
        "layer": MODELS["9b"]["layer"],
        "readout": "last prompt token, mean of questions 1 and 213",
        "n": n,
        "built": datetime.date.today().isoformat(),
        "sources": [
            {"key": k, "label": lab, "color": col, "count": counts.get(k, 0),
             "distinct": int(sum(1 for i, s in enumerate(src_of) if s == k and (fit[i] or pids[i] == "default")))}
            for k, lab, col in SOURCES
        ],
        "dup": [i for i, p in enumerate(pids) if p in dup_of],
        "n_distinct": int(fit.sum()),
        "ids": pids,
        "names": [name_and_meta(p, cat, ppl)[0] for p in pids],
        "src": [SRC_KEYS.index(s) for s in src_of],
        "stab": [int(v) for v in stab],
        "pc_var": [float(v) for v in pc_var],
        "scale": scale,
        "k_nn": 10,
    }
    path = os.path.join(DATA, "points.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(points, f, ensure_ascii=False)
    report("points.json", (n,), os.path.getsize(path))

    print("axes ...", flush=True)
    lo_idx = [i for i in range(n) if fit[i]]
    axes = []
    for pc in range(5):
        col = coords[:, pc].astype(np.float64)
        order = np.array(sorted(lo_idx, key=lambda i: (col[i], i)))
        lo, hi = np.percentile(col[fit], [0.5, 99.5])
        edges = np.linspace(lo, hi, 25)
        colc = np.clip(col, lo, hi)
        hist = {}
        for key in SRC_KEYS:
            mask = np.array([s == key for s in src_of]) & fit
            hist[key] = [int(v) for v in np.histogram(colc[mask], bins=edges)[0]]
        total = float(np.sum((col[lo_idx] - col[lo_idx].mean()) ** 2))
        within = 0.0
        for key in SRC_KEYS:
            mask = np.array([s == key and bool(fit[i]) for i, s in enumerate(src_of)])
            if mask.any():
                within += float(np.sum((col[mask] - col[mask].mean()) ** 2))
        axes.append({
            "pc": pc + 1,
            "var": float(pc_var[pc]),
            "neg": [int(i) for i in order[:12]],
            "pos": [int(i) for i in order[-12:][::-1]],
            "bins": [float(v) for v in edges],
            "hist": hist,
            "source_r2": 1.0 - within / total if total > 0 else 0.0,
        })
    path = os.path.join(DATA, "axes.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(axes, f, ensure_ascii=False)
    report("axes.json", len(axes), os.path.getsize(path))

    print("other models ...", flush=True)
    idx9 = {p: i for i, p in enumerate(pids)}
    nine_scores = scores50[:, :10].astype(np.float64)
    models = {
        "9b": {
            "label": MODELS["9b"]["label"],
            "hidden": hidden,
            "layer": MODELS["9b"]["layer"],
            "pc_var_cum": [float(v) for v in (np.cumsum(w[:50]) / trace)],
            "participation_ratio": float((w.sum() ** 2) / (w ** 2).sum()),
        }
    }
    for m in ("4b", "2b"):
        mpids, Xm = load_canon(m)
        pos = {p: i for i, p in enumerate(mpids)}
        Xm = Xm[[pos[p] for p in pids]]
        sm, wm, trm = pca_scores(Xm, fit, k=50)
        del Xm
        models[m] = {
            "label": MODELS[m]["label"],
            "hidden": MODELS[m]["hidden"],
            "layer": MODELS[m]["layer"],
            "pc_var_cum": [float(v) for v in (np.cumsum(wm[:50]) / trm)],
            "participation_ratio": float((wm.sum() ** 2) / (wm ** 2).sum()),
        }
        A = sm[:, :10].astype(np.float64)
        R, _ = orthogonal_procrustes(A, nine_scores)
        rot = A @ R
        rs = float(rot[:, 0].std())
        arr = (rot[:, :3] / rs).astype(np.float32)
        nb = write_f32(os.path.join(DATA, f"coords_{m}.f32"), arr)
        report(f"coords_{m}.f32", arr.shape, nb)

    with open(os.path.join(ROOT, "analysis", "r2-prompt-atlas", "r2_results.json"), encoding="utf-8") as f:
        models["r2_results"] = json.load(f)
    path = os.path.join(DATA, "models.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(models, f, ensure_ascii=False)
    report("models.json", len(models), os.path.getsize(path))


if __name__ == "__main__":
    main()
