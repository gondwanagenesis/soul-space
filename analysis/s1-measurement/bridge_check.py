"""Pipeline validation: our Qwen3-32B role-minus-default directions against the paper's released vectors.

python bridge_check.py [run]      (default q3-32b__bridge48) -> bridge_results.json here
"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RUN = sys.argv[1] if len(sys.argv) > 1 else "q3-32b__bridge48"
REL = os.path.join(ROOT, "data", "assistant-axis-vectors", "qwen-3-32b")
LAYER = 32


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    arrs = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "analysis", RUN, "vectors", "vectors", "s*.npz"))):
        if f.endswith("_resp.npz"):
            continue
        z = np.load(f)
        for var in ("reply", "reply_s3"):
            if var in z:
                for n, v, c in zip(z[var + "_names"], z[var], z[var + "_n"]):
                    arrs.setdefault(var, {})[str(n).split("|")[0]] = (v.astype(np.float32), int(c))
    rel_default = torch.load(os.path.join(REL, "default_vector.pt"), weights_only=True).float().numpy()
    axis = torch.load(os.path.join(REL, "assistant_axis.pt"), weights_only=True).float().numpy()
    out = dict(run=RUN, layer=LAYER)
    for var, d in arrs.items():
        ours_def = d["default"][0]
        rows = {}
        for pid, (v, c) in sorted(d.items()):
            if pid == "default":
                continue
            rel = torch.load(os.path.join(REL, "role_vectors", pid.split(":", 1)[1] + ".pt"), weights_only=True).float().numpy()
            per_layer = [cos(v[l] - ours_def[l], rel[l] - rel_default[l]) for l in range(v.shape[0])]
            rows[pid] = dict(n=c, cos_layer32=per_layer[LAYER], cos_by_layer=[round(x, 3) for x in per_layer],
                             raw_cos_layer32=cos(v[LAYER], rel[LAYER]))
        c32 = [r["cos_layer32"] for r in rows.values()]
        # our assistant axis: default minus the mean of the roles (the paper's definition), against the released axis
        roles_mean = np.mean([d[p][0] for p in d if p != "default"], axis=0)
        ax_cos = cos(ours_def[LAYER] - roles_mean[LAYER], axis[LAYER])
        out[var] = dict(n_roles=len(rows), cos32_mean=float(np.mean(c32)), cos32_median=float(np.median(c32)),
                        cos32_min=float(np.min(c32)), axis_cos32=ax_cos, roles=rows)
        print(f"{var}: {len(rows)} roles; role-minus-default cosine at layer {LAYER}: mean {np.mean(c32):.3f}, "
              f"median {np.median(c32):.3f}, min {np.min(c32):.3f}; axis cosine {ax_cos:.3f}")
        for pid, r in sorted(rows.items(), key=lambda kv: kv[1]["cos_layer32"]):
            print(f"   {pid:28s} n={r['n']:4d} cos={r['cos_layer32']:.3f}")
    json.dump(out, open(os.path.join(HERE, "bridge_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
