"""Do natures add up as vectors? The catalogue has 232 name-free trait personas built from 12 HEXACO poles:
12 singles, 60 pairs, 160 triples. Fit one vector per pole on singles + pairs, predict the triples.
Local CPU. Models: 2B, 4B, 9B prompt-side states; baseline: a text embedding of the same prompts.
"""
import json, os, re, itertools
import numpy as np

R = r"."
POLES = [f + s for f in "HEXACO" for s in "+-"]

def parse(pid):
    code = pid.split(":")[1]
    return re.findall(r"[HEXACO][+-]", code)

def design(pids):
    D = np.zeros((len(pids), 12), dtype=np.float32)
    for i, p in enumerate(pids):
        for q in parse(p): D[i, POLES.index(q)] = 1
    return D

def load_model(m):
    z = np.load(os.path.join(R, "analysis", f"q35-{m}-abl__r2", "vectors", "vectors", "s00.npz"), allow_pickle=True)
    nm = [str(x) for x in z["last_names"]]
    rows = {n.split("|")[0]: i for i, n in enumerate(nm) if n.endswith("|canon") and n.startswith("trait:")}
    pids = sorted(rows)
    return pids, z["last"][[rows[p] for p in pids], 0, :].astype(np.float32)

def load_text():
    pids_all = json.load(open(os.path.join(R, "analysis", "nulls", "census_pids.json"), encoding="utf-8"))
    E = np.load(os.path.join(R, "analysis", "nulls", "canon_emb_mpnet.npz"), allow_pickle=True)["sentence-transformers__all-mpnet-base-v2"]
    ix = [i for i, p in enumerate(pids_all) if p.startswith("trait:")]
    return [pids_all[i] for i in ix], E[ix].astype(np.float32)

def report(name, pids, X):
    D = design(pids); k = D.sum(1)
    tr, te = k <= 2, k == 3
    mu = X[tr].mean(0)
    A = np.c_[np.ones(tr.sum()), D[tr]]
    W, *_ = np.linalg.lstsq(A, X[tr], rcond=None)
    pred = np.c_[np.ones(te.sum()), D[te]] @ W
    sse = ((X[te] - pred) ** 2).sum(); sst = ((X[te] - X[te].mean(0)) ** 2).sum()
    r2 = 1 - sse / sst
    # identification: is each held-out triple nearest to its own prediction among all 160?
    d = ((X[te][:, None, :] - pred[None, :, :]) ** 2).sum(-1)
    top1 = (d.argmin(1) == np.arange(te.sum())).mean()
    V = W[1:]                                    # 12 pole vectors
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    opp = [float(Vn[2 * f] @ Vn[2 * f + 1]) for f in range(6)]
    C = Vn @ Vn.T
    off = [C[i, j] for i in range(12) for j in range(12) if i // 2 != j // 2]
    print(f"{name:12s} n={len(pids)} | additive model on held-out triples: R2 {r2:.2f} | right triple picked {top1:.0%} (chance 0.6%) | opposite poles cos {np.mean(opp):+.2f} | different traits |cos| {np.mean(np.abs(off)):.2f}")
    return C, {"r2": float(r2), "top1": float(top1), "opp": opp}

out = {}
Cs = {}
for m in ("2b", "4b", "9b"):
    p, X = load_model(m); Cs[m], out[m] = report("model " + m.upper(), p, X)
p, X = load_text(); Cs["text"], out["text"] = report("text (mpnet)", p, X)
iu = np.triu_indices(12, 1)
for a, b in (("9b", "4b"), ("9b", "2b"), ("9b", "text")):
    print(f"pole-geometry agreement {a} vs {b}: r = {np.corrcoef(Cs[a][iu], Cs[b][iu])[0,1]:.2f}")
print("9B cosines between poles (rows/cols " + " ".join(POLES) + "):")
for i in range(12): print("  " + POLES[i] + " " + " ".join(f"{Cs['9b'][i,j]:+.1f}" for j in range(12)))
json.dump(out, open("trait_additivity.json", "w"), indent=1)
