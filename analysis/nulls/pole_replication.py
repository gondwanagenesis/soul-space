"""Cross-model replication of the 9B pilot's recurring poles (the lead's criterion, docs/natural-poles, C44).

python pole_replication.py -> pole_replication.json

The 9B recurring poles come from pole_nulls.py's sweep (the same rule as recurring_poles.py). A pole's persona scores are
its mean projection over the settings where it recurs. In the 2B and the 4B (same 12,466 personas, source means removed,
PCA 50), FastICA at every n = 4..20 (random_state 0). A 9B pole replicates in a model if some component there has
persona scores at |r| >= 0.7 with the pole's, at any n:
  lenient: any component; strict: a stable (>= 0.9 over 10 subsamples) cross-source component (pole_nulls.sweep).
It replicates across models if it does so in both the 2B and the 4B.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis", "r2-prompt-atlas"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
import pole_nulls as PN  # noqa: E402


def all_component_scores(Z):
    from sklearn.decomposition import FastICA
    out = []
    for n in range(4, 21):
        C = FastICA(n, random_state=0, max_iter=2000).fit(Z).components_
        out.append(Z @ (C / np.linalg.norm(C, axis=1, keepdims=True)).T)
    return np.concatenate(out, 1)  # personas x (sum of n)


def best_abs_r(s, S):
    s = (s - s.mean()) / s.std()
    S = (S - S.mean(0)) / S.std(0)
    return float(np.abs(s @ S / len(s)).max())


def main():
    import r2_analysis as A
    import describe as D
    pids = json.load(open(os.path.join(HERE, "census_pids.json")))
    src = np.array([D.source(p) for p in pids])
    Z9 = PN.prep(np.stack([A.groups("q35-9b-abl")[f"{p}|canon"] for p in pids]), src)
    rec = PN.sweep(Z9, src)["recurring"]
    scores = [np.mean([Z9 @ v for v in g["vs"]], 0) for g in rec]
    out = dict(n_recurring_9b=len(rec), poles=[])
    other = {}
    for m in ("q35-4b-abl", "q35-2b-abl"):
        Zm = PN.prep(np.stack([A.groups(m)[f"{p}|canon"] for p in pids]), src)
        sw = PN.sweep(Zm, src)
        other[m] = dict(all=all_component_scores(Zm), stable=np.stack([Zm @ p["v"] for p in sw["all_poles"]], 1) if sw["all_poles"] else None)
    for i, (g, s) in enumerate(zip(rec, scores)):
        row = dict(pole=i, n_settings=len(g["ns"]))
        for m, d in other.items():
            row[m] = dict(lenient=round(best_abs_r(s, d["all"]), 3),
                          strict=round(best_abs_r(s, d["stable"]), 3) if d["stable"] is not None else None)
        row["replicates_lenient"] = all(row[m]["lenient"] >= 0.7 for m in other)
        row["replicates_strict"] = all((row[m]["strict"] or 0) >= 0.7 for m in other)
        out["poles"].append(row)
        print(row)
    # text-borne check against BOTH text embeddings' stable cross-source poles (Jaccard of top-200 members >= 0.3)
    texts = {"mpnet": np.load(os.path.join(HERE, "canon_emb_mpnet.npz"))["sentence-transformers__all-mpnet-base-v2"],
             "qwen3emb": np.load(os.path.join(HERE, "canon_emb_q3.npz"))["Qwen__Qwen3-Embedding-0.6B"]}
    tz = {k: PN.prep(v, src) for k, v in texts.items()}
    tsw = {k: PN.sweep(z, src) for k, z in tz.items()}
    out["text_recurring"] = {k: len(v["recurring"]) for k, v in tsw.items()}
    for row, g in zip(out["poles"], rec):
        best = max((len(g["top"] & p["top"]) / len(g["top"] | p["top"]) for k in tsw for p in tsw[k]["all_poles"]), default=0.0)
        row["best_jaccard_text"] = round(best, 3)
        row["text_borne"] = bool(best >= 0.3)
    # the lead's shared-dimension test: 9B PCs 1-30 predicted from the 4B / 2B / text (10-fold CV ridge R2)
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    kf = KFold(10, shuffle=True, random_state=0)
    preds = {"q35-4b-abl": PN.prep(np.stack([A.groups("q35-4b-abl")[f"{p}|canon"] for p in pids]), src),
             "q35-2b-abl": PN.prep(np.stack([A.groups("q35-2b-abl")[f"{p}|canon"] for p in pids]), src), **tz}
    r2 = {k: [] for k in preds}
    for j in range(30):
        y = Z9[:, j]
        for k, Xp in preds.items():
            yp = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 10)), Xp, y, cv=kf)
            r2[k].append(float(1 - ((y - yp) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    best_text = np.maximum(r2["mpnet"], r2["qwen3emb"])
    shared = {m: int(sum(1 for j in range(30) if r2[m][j] >= 0.5 and r2[m][j] >= best_text[j] + 0.2)) for m in ("q35-4b-abl", "q35-2b-abl")}
    out["shared_dimensions"] = dict(r2={k: [round(x, 3) for x in v] for k, v in r2.items()}, n_shared_vs_text=shared,
                                    n_r2_05={k: int(sum(x >= 0.5 for x in v)) for k, v in r2.items()})
    print("text recurring:", out["text_recurring"]); print("shared dims (R2>=0.5 and >= text+0.2):", shared, "| R2>=0.5 counts:", out["shared_dimensions"]["n_r2_05"])
    print("PC1-10 R2:", {k: [round(x, 2) for x in v[:10]] for k, v in r2.items()})
    json.dump(out, open(os.path.join(HERE, "pole_replication.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
