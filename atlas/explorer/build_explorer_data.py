"""Data for the P-space Explorer (atlas/explorer/index.html). Reads committed results only; computes layouts.

    python atlas/explorer/build_explorer_data.py        (from the repository root)
    -> atlas/explorer/spaces.json

Spaces, all expressed on the 9B atlas's own directions so that a role keeps its meaning across them:
  q9b     our S4 core atlas: 576 personas on abliterated Qwen 3.5 9B, layer 16 reply average, its 50 PCs
          (analysis/q35-9b-abl__s4core/vectors/coords_core50.npz, the atlas side's output)
  qwen32 / gemma / llama   the paper's released role vectors (275 roles + default). Each is reduced to 32 PCs,
          scaled to the 9B's total spread, and rotated onto the 9B's first 32 directions by orthogonal Procrustes
          fitted on the 275 shared roles (+ default). Their coordinates on directions 33-50 are 0.
Each space also gets a 3-D UMAP ("natural" layout), centred and scaled to the hyperslice's spread.
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
sys.path.insert(0, P("experiments", "atlas"))
import describe as Dsc  # noqa: E402  (atlas side, read-only use)

K9 = 50
KR = 32
RELEASED = {"qwen32": ("qwen-3-32b", "Qwen 3 32B", 32), "gemma": ("gemma-2-27b", "Gemma 2 27B", 22),
            "llama": ("llama-3.3-70b", "Llama 3.3 70B", 40)}
TRAD = {"abrahamic": "Abrahamic", "south_asia": "South Asia", "east_asia": "East Asia", "europe": "Europe",
        "near_east_med": "Near East and Mediterranean", "americas_oceania": "Americas and Oceania",
        "africa_diaspora": "Africa and diaspora", "modern_esoteric": "Modern and esoteric"}


def umap3(X, seed=0):
    import umap
    U = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.25, metric="euclidean", random_state=seed).fit_transform(X)
    U = U - U.mean(0)
    return U


def scale_like(U, X):
    """Scale a layout so its spread matches the first three hyperslice axes."""
    return U * (np.sqrt((X[:, :3] ** 2).sum(1).mean()) / np.sqrt((U ** 2).sum(1).mean()))


def r3(a):
    return [round(float(v), 3) for v in a]


cat = Dsc.load_catalogue()
p0 = json.load(open(P("atlas", "persona-space-data.json"), encoding="utf-8"))
region_of = {"role:" + r: p0["regions"]["role_region"][i] for i, r in enumerate(p0["roles"])}
role_desc = {"role:" + r: p0["role_desc"][i] for i, r in enumerate(p0["roles"])}

# ---------------------------------------------------------------- the 9B atlas
z = np.load(P("analysis", "q35-9b-abl__s4core", "vectors", "coords_core50.npz"), allow_pickle=True)
pids = [str(x) for x in z["pids"]]
X9 = z["coords"].astype(np.float64)[:, :K9]
res = json.load(open(P("analysis", "s4-atlas", "s4_results.json"), encoding="utf-8"))
rel = {}
import csv
for r in csv.DictReader(open(P("analysis", "s4-atlas", "coords_core.csv"), encoding="utf-8")):
    rel[r["pid"]] = float(r["reliability"])
know = {k["pid"]: k for k in json.load(open(P("analysis", "s4-atlas", "knowledge_pantheon.json"), encoding="utf-8"))}
# "known" = the name alone ranks the figure's own description first among all 300 (rank_real == 1; 27%).
# The clarified rule-3 flag ("known" in that file, 83%) is only a floor test, so it is not used as knownness (27 Nov).
know = {pid: dict(k, known=k["rank_real"] == 1, rank=k["rank_real"]) for pid, k in know.items()}

personas = []
for pid in pids:
    if pid == "default":
        personas.append({"id": pid, "name": "The default model", "kind": 2, "group": -1,
                         "text": "No persona prompt: the model as it is, the Assistant."})
        continue
    src = pid.split(":")[0]
    if src == "role":
        name = pid.split(":", 1)[1].replace("_", " ")
        personas.append({"id": pid, "name": name, "kind": 0, "group": int(region_of.get(pid, -1)),
                         "text": "You are " + Dsc.frame_x(pid, cat) + ".", "desc": role_desc.get(pid, "")})
    else:
        trad = pid.split(":")[1]
        k = know.get(pid, {})
        personas.append({"id": pid, "name": cat[pid].get("name", pid), "kind": 1,
                         "group": sorted(TRAD).index(trad) if trad in TRAD else -1,
                         "text": "You are " + Dsc.frame_x(pid, cat) + ".",
                         "known": k.get("known"), "rank": k.get("rank"), "sitelinks": k.get("sitelinks")})
for p in personas:
    p["rel"] = round(rel.get(p["id"], float("nan")), 3)
idx9 = {p: i for i, p in enumerate(pids)}

spaces = {}
spaces["q9b"] = {"label": "Our atlas · Qwen 3.5 9B", "short": "9B atlas",
                 "note": "576 personas measured on abliterated Qwen 3.5 9B: 275 roles, 300 gods and spirits, and the default model. 16 everyday questions each; a persona is the average of the model's activity over its replies, at layer 16.",
                 "ids": pids, "coords": [r3(x) for x in X9], "var": r3(X9.var(0)),
                 "explained": res["pca_explained_first10"]}
spaces["q9b"]["umap"] = [r3(u) for u in scale_like(umap3(X9[:, :K9]), X9)]

# ---------------------------------------------------------------- released vectors, aligned to the 9B
import torch
roles = p0["roles"]
shared = ["role:" + r for r in roles] + ["default"]
T = X9[[idx9[p] for p in shared], :KR]                 # target: the 9B's first 32 directions, shared personas
T_c = T - T.mean(0)
for key, (folder, label, layer) in RELEASED.items():
    base = P("data", "assistant-axis-vectors", folder)
    load = lambda f: torch.load(f, weights_only=True, map_location="cpu")[layer].float().numpy().astype(np.float64)
    R = np.stack([load(os.path.join(base, "role_vectors", r + ".pt")) for r in roles] + [load(os.path.join(base, "default_vector.pt"))])
    mu = R[:-1].mean(0)
    U, S, Vt = np.linalg.svd(R[:-1] - mu, full_matrices=False)
    C = (R - mu) @ Vt[:KR].T                            # 276 x 32 in the model's own PCs
    C = C * np.sqrt((T_c ** 2).sum() / ((C - C.mean(0)) ** 2).sum())
    C_c = C - C.mean(0)
    u, _, vt = np.linalg.svd(C_c.T @ T_c)               # orthogonal Procrustes: C_c @ Q ~ T_c
    Q = u @ vt
    A = C_c @ Q + T.mean(0)
    fit = 1 - ((A - T) ** 2).sum() / ((T_c) ** 2).sum()
    nn = np.argmin(((A[:, None, :] - T[None, :, :]) ** 2).sum(-1), axis=1)
    top1 = float((nn == np.arange(len(T))).mean())
    full = np.zeros((len(shared), K9))
    full[:, :KR] = A
    spaces[key] = {"label": f"{label} · released", "short": label,
                   "note": f"The paper's released vectors for {label} (layer {layer}): 275 roles and the default. Rotated onto our atlas's directions using the roles both share, so a direction means the same here. The rotation puts {top1 * 100:.0f}% of roles nearest their own 9B position.",
                   "ids": shared, "coords": [r3(x) for x in full], "var": r3(full.var(0)), "fit": round(float(fit), 3),
                   "top1": round(top1, 3)}
    spaces[key]["umap"] = [r3(u) for u in scale_like(umap3(C), full)]
    print(f"{key}: Procrustes fit {fit:.3f}, top-1 {top1:.3f}")

# ---------------------------------------------------------------- taught axes (directions with a meaning), in the 9B frame
kind = np.array([p["kind"] for p in personas])
mean_all = X9[kind != 2].mean(0)
ax_assist = X9[idx9["default"]] - mean_all
mg, mr = X9[kind == 1].mean(0), X9[kind == 0].mean(0)
Sw = np.cov(X9[kind == 1].T) + np.cov(X9[kind == 0].T) + 1e-3 * np.eye(K9)
ax_kind = np.linalg.solve(Sw, mg - mr)
gods = [i for i, p in enumerate(personas) if p["kind"] == 1 and p.get("known") is not None]
kn = np.array([personas[i]["known"] for i in gods])
ax_known = X9[[g for g, k in zip(gods, kn) if k]].mean(0) - X9[[g for g, k in zip(gods, kn) if not k]].mean(0)
unit = lambda v: r3(v / np.linalg.norm(v))
taught = [{"key": "assist", "name": "Toward the default model", "vec": unit(ax_assist),
           "note": "From the average persona to the model with no persona prompt."},
          {"key": "kind", "name": "Roles → gods and spirits", "vec": unit(ax_kind),
           "note": "The line that best separates the two kinds of prompt (Fisher discriminant)."},
          {"key": "known", "name": "Gods the model knows", "vec": unit(ax_known),
           "note": "From gods whose name alone does not pick out their description to gods whose name alone ranks it first among 300 (S4)."}]

out = {"personas": personas, "spaces": spaces, "taught": taught,
       "regions": p0["regions"]["labels"], "traditions": [TRAD[k] for k in sorted(TRAD)],
       "dims": {k: res["dimensions"][k] for k in ("twonn", "participation_ratio", "replication_r07_consecutive",
                                                  "noise_ceiling_eigs_above", "n_balanced")},
       "replication": res["dimensions"]["replication_r_first15"],
       "ends": {f"pc{i}": res["pc_ends"][f"pc{i}"] for i in range(1, 6)},
       "abliteration": res["abliteration"]["procrustes_top1"]}
path = P("atlas", "explorer", "spaces.json")
json.dump(out, open(path, "w", encoding="utf-8"), separators=(",", ":"), ensure_ascii=False)
print("wrote", path, os.path.getsize(path), "bytes")
