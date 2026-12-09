"""Folds the retired atlas/ pages' one unique map into the site: the reply-side reflection of the S4 core
(576 personas, abliterated Qwen 3.5 9B, 16 replies each, layer 16) -> public/data/reply576.json.

Reads atlas/explorer/spaces.json (the presenter's own retired page, built by the steering side's
build_explorer_data.py from analysis/s4-atlas). Rows are matched to points.json by pid.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "atlas", "explorer", "spaces.json")
PTS = os.path.join(HERE, "public", "data", "points.json")
OUT = os.path.join(HERE, "public", "data", "reply576.json")


def main():
    sp = json.load(open(SRC, encoding="utf-8"))["spaces"]["q9b"]
    pts = json.load(open(PTS, encoding="utf-8"))
    row = {p: i for i, p in enumerate(pts["ids"])}
    C = np.array(sp["coords"], dtype=np.float32)[:, :3]
    C = C / C[:, 0].std()
    rows, xyz, missing = [], [], []
    for pid, c in zip(sp["ids"], C):
        if pid in row:
            rows.append(row[pid]); xyz.extend(round(float(v), 4) for v in c)
        else:
            missing.append(pid)
    json.dump(dict(label="Reply side, S4 core (576 personas), abliterated Qwen 3.5 9B, layer 16, 16 replies each",
                   explained=[round(float(v), 4) for v in sp["explained"][:3]], rows=rows, xyz=xyz,
                   source="atlas/explorer/spaces.json (from analysis/s4-atlas)"),
              open(OUT, "w", encoding="utf-8"), separators=(",", ":"))
    print(f"reply576.json  {len(rows)} rows matched, {len(missing)} missing {missing[:3]}")


if __name__ == "__main__":
    main()
