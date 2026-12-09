"""How many directions does persona variation need? Full cumulative variance curves and a noise floor.

Usage (from the repository root):  python scripts/variance_curve.py
- PCA of the 275 mean-centred role vectors at each model's target layer (Gemma 22, Qwen 32, Llama 40).
- Components needed for 50/73/80/90/95/98/99% of the variance.
- Horn's parallel analysis: each dimension is shuffled across roles independently (destroying shared structure);
  a component counts as real if its eigenvalue beats the 95th percentile of the shuffled eigenvalues.
Writes figures/variance-cumulative.png and prints a table.
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, "data", "assistant-axis-vectors")
MODELS = [("gemma-2-27b", "Gemma 2 27B", 22, "#1c66c9"), ("qwen-3-32b", "Qwen 3 32B", 32, "#b7831a"), ("llama-3.3-70b", "Llama 3.3 70B", 40, "#c93e2b")]
THRESH = [0.5, 0.73, 0.8, 0.9, 0.95, 0.98, 0.99]
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(9, 5.2), facecolor="#fbfaf7")
ax.set_facecolor("#fbfaf7")
rows = []
export = {}
for key, label, L, col in MODELS:
    names = sorted(f[:-3] for f in os.listdir(os.path.join(V, key, "role_vectors")) if f.endswith(".pt"))
    X = np.stack([torch.load(os.path.join(V, key, "role_vectors", n + ".pt"), weights_only=True)[L].float().numpy() for n in names])
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False)
    ev = s ** 2
    evr = ev / ev.sum()
    cum = np.cumsum(evr)
    need = {t: int(np.searchsorted(cum, t) + 1) for t in THRESH}
    # parallel analysis: shuffle each dimension across roles independently
    null = []
    for _ in range(5):
        Xs = np.empty_like(Xc)
        for j in range(Xc.shape[1]):
            Xs[:, j] = Xc[rng.permutation(Xc.shape[0]), j]
        null.append(np.linalg.svd(Xs - Xs.mean(0), compute_uv=False) ** 2)
    null = np.array(null)
    thr = np.percentile(null, 95, axis=0)
    real = int(np.argmax(ev <= thr)) if np.any(ev <= thr) else len(ev)
    pr = ev.sum() ** 2 / (ev ** 2).sum()
    rows.append((label, need, real, cum[real - 1], pr))
    export[key] = {"label": label, "cum": [round(float(c), 5) for c in cum], "need": {str(t): need[t] for t in THRESH},
                   "real_dims": real, "real_share": round(float(cum[real - 1]), 4), "participation_ratio": round(float(pr), 2)}
    ax.plot(np.arange(1, len(cum) + 1), cum * 100, color=col, lw=2, label=label)
    ax.axvline(real, color=col, lw=1, ls=":", alpha=0.8)
for y in (73, 90, 95, 98):
    ax.axhline(y, color="#d1d5db", lw=0.8)
    ax.text(285, y, f"{y}%", va="center", fontsize=8, color="#6b7280")
ax.set_xscale("log")
ax.set_xlim(1, 300)
ax.set_ylim(0, 101)
ax.set_xlabel("number of directions (principal components), log scale", color="#6b7280")
ax.set_ylabel("% of the variation among 275 personas", color="#6b7280")
ax.set_title("How many directions do the personas need?  (dotted: where real signal ends, by parallel analysis)",
             loc="left", fontsize=10.5, color="#1d2433")
ax.legend(frameon=False)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.grid(color="#e5e7eb", lw=0.6)
fig.tight_layout()
out = os.path.join(ROOT, "figures", "variance-cumulative.png")
fig.savefig(out, dpi=160)
print("| model | " + " | ".join(f"{int(t * 100)}%" for t in THRESH) + " | real signal (parallel analysis) | variance in real dims | participation ratio |")
for label, need, real, frac, pr in rows:
    print(f"| {label} | " + " | ".join(str(need[t]) for t in THRESH) + f" | {real} | {frac * 100:.1f}% | {pr:.1f} |")
print("wrote", out)
import json
json.dump(export, open(os.path.join(ROOT, "atlas", "dimension-data.json"), "w", encoding="utf-8"), separators=(",", ":"))
print("wrote atlas/dimension-data.json")
