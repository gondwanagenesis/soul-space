"""Axis data for chapter 2, directions 1 to 10 -> public/data/axes.json (replaces build_map's five).

Uses coords.f32 and points.json. Ends, histograms and the source share use only the fitted rows: no default, and no
duplicate self-generated names (the map producer's deduplication).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "public", "data")


def main(n_axes=10):
    pts = json.load(open(os.path.join(DATA, "points.json"), encoding="utf-8"))
    n = pts["n"]
    C = np.fromfile(os.path.join(DATA, "coords.f32"), dtype="<f4").reshape(n, 10).astype(np.float64)
    keys = [s["key"] for s in pts["sources"]]
    src = np.array([keys[s] for s in pts["src"]])
    dup = set(pts.get("dup", []))
    fit = np.array([src[i] != "default" and i not in dup for i in range(n)])
    idx = np.where(fit)[0]
    axes = []
    for k in range(n_axes):
        col = C[:, k]
        order = idx[np.argsort(col[idx], kind="stable")]
        lo, hi = np.percentile(col[fit], [0.5, 99.5])
        edges = np.linspace(lo, hi, 25)
        colc = np.clip(col, lo, hi)
        hist = {key: [int(v) for v in np.histogram(colc[(src == key) & fit], bins=edges)[0]] for key in keys}
        total = float(np.sum((col[fit] - col[fit].mean()) ** 2))
        within = sum(float(np.sum((col[(src == key) & fit] - col[(src == key) & fit].mean()) ** 2))
                     for key in keys if ((src == key) & fit).any())
        axes.append(dict(pc=k + 1, var=float(pts["pc_var"][k]), neg=[int(i) for i in order[:12]],
                         pos=[int(i) for i in order[-12:][::-1]], bins=[float(v) for v in edges], hist=hist,
                         source_r2=1.0 - within / total if total > 0 else 0.0))
    json.dump(axes, open(os.path.join(DATA, "axes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"axes.json  {len(axes)} directions; source share " + ", ".join(f"{a['source_r2']:.2f}" for a in axes))


if __name__ == "__main__":
    main()
