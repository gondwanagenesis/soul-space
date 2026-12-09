"""Checks the site's own map against the map producer's canonical export (site_map_9b.json): PC1-3 and neighbours."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ex = json.load(open(os.path.join(HERE, "..", "analysis", "r2-prompt-atlas", "site_map_9b.json"), encoding="utf-8"))
pts = json.load(open(os.path.join(HERE, "public", "data", "points.json"), encoding="utf-8"))
C = np.fromfile(os.path.join(HERE, "public", "data", "coords.f32"), dtype="<f4").reshape(-1, 10)
NN = np.fromfile(os.path.join(HERE, "public", "data", "nn.u16"), dtype="<u2").reshape(-1, 10)
row = {p: i for i, p in enumerate(pts["ids"])}
P = [p for p in ex["personas"] if p["pid"] in row]
idx = np.array([row[p["pid"]] for p in P])
T = np.array([p["pc"] for p in P])
r = [abs(np.corrcoef(C[idx, k], T[:, k])[0, 1]) for k in range(3)]
ov = np.mean([len(set(pts["ids"][j] for j in NN[row[p["pid"]]]) & set(p["nn"])) / 10 for p in P])
print(f"matched {len(P)} of {len(ex['personas'])}; |r| PC1-3 = {[round(x, 4) for x in r]}; neighbour overlap {ov:.3f}")
assert min(r) > 0.99, "PC1-3 disagree with the producer's export"
print("AGREE OK" if ov > 0.9 else "NEIGHBOURS DIFFER (producer's win)")
