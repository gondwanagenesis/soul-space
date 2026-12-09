"""Which unlabelled directions recur across three models (2B, 4B, 9B), span sources, and are not carried by the text alone?
Local CPU only. Data: prompt-side states of 12,466 personas in each model; mpnet embeddings of the same prompts.
"""
import json, os, sys, collections, warnings
import numpy as np
from sklearn.decomposition import PCA, FastICA
warnings.filterwarnings("ignore")

R = r"."
pids = json.load(open(os.path.join(R, "analysis", "nulls", "census_pids.json"), encoding="utf-8"))
src = np.array([p.split(":")[0] for p in pids])
names = {}
for l in open(os.path.join(R, "catalogue", "personas.jsonl"), encoding="utf-8"):
    r = json.loads(l); names[r["pid"]] = r["name"]
P = json.load(open(os.path.join(R, "site", "public", "data", "points.json"), encoding="utf-8"))
names.update({p: n for p, n in zip(P["ids"], P["names"])})

def load(m):
    z = np.load(os.path.join(R, "analysis", f"q35-{m}-abl__r2", "vectors", "vectors", "s00.npz"), allow_pickle=True)
    nm = [str(x) for x in z["last_names"]]
    row = {n.split("|")[0]: i for i, n in enumerate(nm) if n.endswith("|canon")}
    return z["last"][[row[p] for p in pids], 0, :].astype(np.float32)

def centre(X):
    X = X.copy()
    for s in set(src):
        m = src == s
        X[m] -= X[m].mean(0)
    return X

def comps(X, k, seed=0):
    Z = PCA(50, random_state=0).fit_transform(centre(X))
    S = FastICA(n_components=k, whiten="unit-variance", random_state=seed, max_iter=600, tol=1e-4).fit_transform(Z)
    S = (S - S.mean(0)) / S.std(0)
    sk = (S ** 3).mean(0)
    return S * np.sign(sk)          # heavy tail on the positive side: a pole

def top(S, j, n=200):
    return np.argsort(-S[:, j])[:n]

def cross_source(idx):
    c = collections.Counter(src[idx])
    return sum(1 for v in c.values() if v >= 10) >= 3 and max(c.values()) <= 0.8 * len(idx)

data = {m: load(m) for m in ("2b", "4b", "9b")}
T = np.load(os.path.join(R, "analysis", "nulls", "canon_emb_mpnet.npz"), allow_pickle=True)["sentence-transformers__all-mpnet-base-v2"].astype(np.float32)
KS = [3, 4, 5, 6, 7, 8]
found = []          # (k, j, loadings on 9B)
curve = []
for k in KS:
    S9, S4, S2, ST = comps(data["9b"], k), comps(data["4b"], k), comps(data["2b"], k), comps(T, k)
    c94 = np.abs(np.corrcoef(S9.T, S4.T)[:k, k:]); c92 = np.abs(np.corrcoef(S9.T, S2.T)[:k, k:])
    tsets = [set(top(ST, j)) for j in range(k)]
    n_rep = n_cs = n_nt = 0
    for j in range(k):
        rep = c94[j].max() >= 0.7 and c92[j].max() >= 0.7
        if not rep: continue
        n_rep += 1
        idx = top(S9, j)
        if not cross_source(idx): continue
        n_cs += 1
        jac = max(len(set(idx) & t) / len(set(idx) | t) for t in tsets)
        if jac >= 0.3: continue
        n_nt += 1
        found.append((k, j, S9[:, j].copy(), float(min(c94[j].max(), c92[j].max())), float(jac)))
    curve.append((k, n_rep, n_cs, n_nt))
    print(f"k={k:2d}: replicate in all 3 models {n_rep:2d} | and span sources {n_cs:2d} | and not text-borne {n_nt:2d}")

# group the survivors across k into distinct directions
groups = []
for k, j, s, rmin, jac in found:
    for g in groups:
        if abs(np.corrcoef(s, g["s"])[0, 1]) >= 0.8:
            g["ks"].add(k); g["members"].append((k, rmin, jac)); break
    else:
        groups.append({"s": s, "ks": {k}, "members": [(k, rmin, jac)]})
groups.sort(key=lambda g: -len(g["ks"]))
print(f"\ndistinct surviving directions: {len(groups)}; recurring in >=3 of {len(KS)} settings: {sum(1 for g in groups if len(g['ks'])>=3)}; in >=5: {sum(1 for g in groups if len(g['ks'])>=5)}")
out = []
for gi, g in enumerate(groups):
    if len(g["ks"]) < 2: continue
    idx = np.argsort(-g["s"])[:200]
    mem = {}
    for s in ("role", "pan", "fic", "people", "self", "ph", "occ", "trait", "agent"):
        ii = [i for i in idx if src[i] == s][:6]
        if ii: mem[s] = [names.get(pids[i], pids[i])[:26] for i in ii]
    share = collections.Counter(src[idx]).most_common(4)
    print(f"\n# direction {gi+1}: in {len(g['ks'])}/{len(KS)} settings; cross-model |r| >= {min(m[1] for m in g['members']):.2f}; text overlap <= {max(m[2] for m in g['members']):.2f}; top-200 sources {share}")
    for s, v in mem.items(): print(f"   {s:6s}: " + "; ".join(v))
    out.append({"settings": sorted(g["ks"]), "members": mem, "sources": share})
json.dump({"curve": curve, "directions": out}, open("natural_poles.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# How many dimensions are shared between models, and how many of those does the text alone explain?
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
def pcs(X, n=50): return PCA(n, random_state=0).fit_transform(centre(X))
Z9, Z4, Z2, ZT = pcs(data["9b"]), pcs(data["4b"]), pcs(data["2b"]), pcs(T)
kf = KFold(5, shuffle=True, random_state=0)
def r2(Xp, y):
    p = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 10)), Xp, y, cv=kf)
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
rows = []
for j in range(30):
    y = Z9[:, j]
    rows.append((j + 1, r2(Z4, y), r2(Z2, y), r2(ZT, y)))
print("9B direction: predicted from the 4B / from the 2B / from the text embedding (cross-validated R2)")
for j, a, b, c in rows:
    if j <= 12 or j % 5 == 0: print(f"  PC{j:2d}: {a:.2f} / {b:.2f} / {c:.2f}")
both = [min(a, b) for _, a, b, _ in rows]; txt = [c for *_, c in rows]
for th in (0.8, 0.5):
    print(f"  shared with both other models at R2>={th}: {sum(1 for v in both if v>=th)} of 30; of those, text explains >= {th}: {sum(1 for v,t in zip(both,txt) if v>=th and t>=th)}")
print("  mean over PC1-10: models %.2f, text %.2f; PC11-30: models %.2f, text %.2f" % (np.mean(both[:10]), np.mean(txt[:10]), np.mean(both[10:]), np.mean(txt[10:])))
