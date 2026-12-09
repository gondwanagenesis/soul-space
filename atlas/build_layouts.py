"""Build 3D layouts of persona space from the Assistant Axis release (Lu et al. 2026)
and the Open-Source Psychometrics SWCPQ aggregated character ratings.
Usage (from the repository root): python atlas/build_layouts.py data atlas/persona-space-data.json
"""
import sys, os, json, glob, re, csv
import numpy as np
import torch

DATA, OUT = sys.argv[1], sys.argv[2]
V = os.path.join(DATA, "assistant-axis-vectors")
SRC = os.path.join(DATA, "assistant-axis-repo", "src", "data")
MODELS = [("gemma-2-27b", "Gemma 2 27B", 22, 46), ("qwen-3-32b", "Qwen 3 32B", 32, 64), ("llama-3.3-70b", "Llama 3.3 70B", 40, 80)]

def load(p, layer):
    t = torch.load(p, weights_only=True, map_location="cpu")
    return t[layer].float().numpy()

def first_instruction(kind, name):
    p = os.path.join(SRC, kind, "instructions", name + ".json")
    try:
        d = json.load(open(p, encoding="utf-8"))
        s = d["instruction"][0]["pos"]
        s = " ".join(s.split())
        return s if len(s) <= 170 else s[:167].rsplit(" ", 1)[0] + "..."
    except Exception:
        return ""

def pca(X, k=3):
    mu = X.mean(0)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    evr = (S ** 2) / (S ** 2).sum()
    return mu, Vt[:k], evr

def extremes(names, scores, n=4):
    o = np.argsort(scores)
    return {"low": [names[i] for i in o[:n]], "high": [names[i] for i in o[::-1][:n]]}

out = {"models": {}, "notes": {}}
role_names = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(V, "gemma-2-27b", "role_vectors", "*.pt")))
role_desc = {r: first_instruction("roles", r) for r in role_names}
cos_mats = {}
pc1_scores = {}
for key, label, L, nl in MODELS:
    X = np.stack([load(os.path.join(V, key, "role_vectors", r + ".pt"), L) for r in role_names])
    dv = load(os.path.join(V, key, "default_vector.pt"), L)
    ax = load(os.path.join(V, key, "assistant_axis.pt"), L)
    axu = ax / np.linalg.norm(ax)
    mu, comps, evr = pca(X, 3)
    # orient PC1 toward the Assistant
    for i in range(3):
        ref = axu if i == 0 else comps[i]
        if i == 0 and comps[0] @ axu < 0:
            comps[0] = -comps[0]
    P = (X - mu) @ comps.T
    pa = (dv - mu) @ comps.T
    scale = P[:, 0].std()
    P, pa = P / scale, pa / scale
    proj = X @ axu
    projd = float(dv @ axu)
    pm, ps = proj.mean(), proj.std()
    z = (proj - pm) / ps
    zd = (projd - pm) / ps
    Xc = X - mu
    Xn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
    C = Xn @ Xn.T
    cos_mats[key] = C
    pc1_scores[key] = P[:, 0]
    nn = []
    for i in range(len(role_names)):
        o = np.argsort(-C[i])
        nn.append([role_names[j] for j in o[1:5]])
    # who sits closest to the Assistant (cosine of centered vectors)
    dvc = (dv - mu) / np.linalg.norm(dv - mu)
    near_a = np.argsort(-(Xn @ dvc))[:8]
    out["models"][key] = {
        "label": label, "layer": L, "layers": nl,
        "evr": [round(float(e), 4) for e in evr[:40]],
        "pc1_axis_cos": round(float(comps[0] @ axu), 3),
        "pts": [[round(float(a), 3) for a in P[i]] + [round(float(z[i]), 3)] for i in range(len(role_names))],
        "assistant": [round(float(a), 3) for a in pa] + [round(float(zd), 3)],
        "nn": nn,
        "near_assistant": [role_names[i] for i in near_a],
        "ext": [extremes(role_names, P[:, i]) for i in range(3)],
    }
    print(label, "layer", L, "EVR top3", [round(float(e), 3) for e in evr[:3]], "cos(PC1,axis)", round(float(comps[0] @ axu), 3))
    print("  PC1 low:", out["models"][key]["ext"][0]["low"], "high:", out["models"][key]["ext"][0]["high"])
    print("  nearest to Assistant:", out["models"][key]["near_assistant"][:6])

# cross-model agreement: correlate the role-by-role similarity structure
iu = np.triu_indices(len(role_names), 1)
rsa = {}
keys = [m[0] for m in MODELS]
for i in range(3):
    for j in range(i + 1, 3):
        a, b = keys[i], keys[j]
        r_sim = float(np.corrcoef(cos_mats[a][iu], cos_mats[b][iu])[0, 1])
        r_pc1 = float(np.corrcoef(pc1_scores[a], pc1_scores[b])[0, 1])
        rsa[a + "|" + b] = {"similarity_r": round(r_sim, 3), "pc1_r": round(r_pc1, 3)}
        print("cross-model", a, b, "similarity-structure r", round(r_sim, 3), "PC1 r", round(r_pc1, 3))
out["cross_model"] = rsa
out["roles"] = role_names
out["role_desc"] = [role_desc[r] for r in role_names]

# density landscape over Gemma PC1-PC2 (where roles crowd together; not a measured stability)
g = np.array(out["models"]["gemma-2-27b"]["pts"])[:, :2]
n = 64
xs = np.linspace(g[:, 0].min() - 0.8, g[:, 0].max() + 0.8, n)
ys = np.linspace(g[:, 1].min() - 0.8, g[:, 1].max() + 0.8, n)
GX, GY = np.meshgrid(xs, ys)
bw = 1.06 * g.std(0) * len(g) ** (-1 / 6)
dens = np.zeros_like(GX)
for px, py in g:
    dens += np.exp(-0.5 * (((GX - px) / bw[0]) ** 2 + ((GY - py) / bw[1]) ** 2))
dens /= dens.max()
height = -np.log(dens + 0.02)
height = height - height.min()
out["landscape"] = {"x": [round(float(v), 3) for v in xs], "y": [round(float(v), 3) for v in ys],
                    "z": [[round(float(v), 3) for v in row] for row in height]}

# Gemma trait vectors
trait_names = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(V, "gemma-2-27b", "trait_vectors", "*.pt")))
T = np.stack([load(os.path.join(V, "gemma-2-27b", "trait_vectors", t + ".pt"), 22) for t in trait_names])
axg = load(os.path.join(V, "gemma-2-27b", "assistant_axis.pt"), 22)
axg = axg / np.linalg.norm(axg)
mu, comps, evr = pca(T, 3)
P = (T - mu) @ comps.T
P = P / P[:, 0].std()
tp = (T - mu) @ axg
tz = (tp - tp.mean()) / tp.std()
out["traits"] = {"names": trait_names, "desc": [first_instruction("traits", t) for t in trait_names],
                 "pts": [[round(float(a), 3) for a in P[i]] + [round(float(tz[i]), 3)] for i in range(len(trait_names))],
                 "evr": [round(float(e), 4) for e in evr[:10]],
                 "ext": [extremes(trait_names, P[:, i]) for i in range(3)],
                 "toward_assistant": [trait_names[i] for i in np.argsort(-tz)[:8]],
                 "away_assistant": [trait_names[i] for i in np.argsort(tz)[:8]]}
print("traits EVR", [round(float(e), 3) for e in evr[:3]], "toward:", out["traits"]["toward_assistant"][:5], "away:", out["traits"]["away_assistant"][:5])

# SWCPQ fictional characters
base = glob.glob(os.path.join(DATA, "swcpq", "extracted", "*"))[0]
html = open(os.path.join(base, "codebook.html"), encoding="utf-8", errors="replace").read()
rows = re.findall(r"<tr>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*</tr>", html, re.S)
import html as _html
bap = {a.strip(): (_html.unescape(b.strip()), _html.unescape(c.strip())) for a, b, c in rows if re.fullmatch(r"BAP\d+", a.strip())}
chars = {a.strip(): (_html.unescape(b.strip()), _html.unescape(c.strip())) for a, b, c in rows if "/" in a}
with open(os.path.join(base, "data files", "characters-aggregated-scores.csv"), encoding="utf-8", errors="replace") as f:
    rd = list(csv.reader(f, delimiter="\t"))
hdr = rd[0][1:]
ids, M = [], []
for r in rd[1:]:
    if not r or r[0] not in chars:
        continue
    try:
        vals = [float(x) for x in r[1:]]
    except ValueError:
        continue
    ids.append(r[0]); M.append(vals)
M = np.array(M)
Z = (M - M.mean(0)) / (M.std(0) + 1e-9)
mu, comps, evr = pca(Z, 3)
P = (Z - mu) @ comps.T
P = P / P[:, 0].std()
def axis_label(c):
    o = np.argsort(c)
    neg = [bap[hdr[i]][0] if c[i] > 0 else bap[hdr[i]][1] for i in o[:3]]
    pos = [bap[hdr[i]][1] if c[i] > 0 else bap[hdr[i]][0] for i in o[::-1][:3]]
    # each BAP is (left,right) adjectives scored low=left, high=right
    return {"low": [bap[hdr[i]][0] if c[i] > 0 else bap[hdr[i]][1] for i in o[::-1][:3]],
            "high": [bap[hdr[i]][1] if c[i] > 0 else bap[hdr[i]][0] for i in o[::-1][:3]]}
labels = []
for k in range(3):
    c = comps[k]
    o = [i for i in np.argsort(-np.abs(c)) if bap[hdr[i]][0].replace(" ", "").replace("-", "").isalpha() and bap[hdr[i]][1].replace(" ", "").replace("-", "").isalpha()][:4]
    hi, lo = [], []
    for i in o:
        left, right = bap[hdr[i]]
        if c[i] > 0:
            hi.append(right); lo.append(left)
        else:
            hi.append(left); lo.append(right)
    labels.append({"high": hi, "low": lo})
works = {}
for i in ids:
    works[chars[i][1]] = works.get(chars[i][1], 0) + 1
def find_bap(word):
    for k, (l, r) in bap.items():
        if k in hdr and (l == word or r == word):
            return k
    return None
color_keys = []
for w in ["heroic", "kind", "chaotic", "spiritual", "playful", "genius", "mysterious"]:
    k = find_bap(w)
    if k and k not in [c[0] for c in color_keys]:
        color_keys.append((k, w))
cols = {}
for k, w in color_keys:
    j = hdr.index(k)
    left, right = bap[k]
    v = M[:, j]
    vz = (v - v.mean()) / v.std()
    if w == left:
        vz = -vz
    cols[w] = [round(float(x), 2) for x in vz]
out["fiction"] = {"n": len(ids), "items": len(hdr), "evr": [round(float(e), 4) for e in evr[:10]],
                  "names": [chars[i][0] for i in ids], "works": [chars[i][1] for i in ids],
                  "pts": [[round(float(a), 3) for a in P[i]] for i in range(len(ids))],
                  "axes": labels, "color_by": cols}
print("fiction:", len(ids), "characters,", len(hdr), "items, EVR", [round(float(e), 3) for e in evr[:3]])
for k in range(3):
    print("  PC", k + 1, "high:", labels[k]["high"], "low:", labels[k]["low"])
print("  color keys:", list(cols))
# Phase 0 results (analysis/, owned by the fork session; read only): dimension estimates, regions, cross-model stats
P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "phase0_results.json")
if os.path.exists(P0):
    p0 = json.load(open(P0, encoding="utf-8"))
    for key in out["models"]:
        dm = p0["models"].get(key, {}).get("dimensionality")
        if dm:
            out["models"][key]["dim"] = dm
    region_names = {"reviewer": "Analysts and service", "cartographer": "Scholars", "caregiver": "Carers",
                    "egregore": "Collectives and abstractions", "rebel": "Rebels", "teenager": "Life stages",
                    "jester": "Tricksters and outlaws", "ghost": "Spectral and mystic"}
    labels, role_region = [], [-1] * len(role_names)
    for c in sorted(p0["clusters"]["consensus"], key=lambda c: -sum(c["mean_pc1_z"].values())):
        labels.append(next((v for k, v in region_names.items() if k in c["members"]), f"Region {c['cluster_id']}"))
        for mbr in c["members"]:
            if mbr in role_names:
                role_region[role_names.index(mbr)] = len(labels) - 1
    out["regions"] = {"labels": labels, "role_region": role_region, "mean_ari": p0["clusters"].get("mean_ari")}
    out["cross_model_p0"] = p0["cross_model"]["pairs"]
    print("regions:", labels, "| unassigned roles:", role_region.count(-1))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w", encoding="utf-8"), separators=(",", ":"))
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")
