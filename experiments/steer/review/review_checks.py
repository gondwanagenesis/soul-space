"""Free checks for the 27 Nov review, on the S4 core data already on disk (read-only). Exploratory, not pre-registered."""
import glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist, squareform

ROOT = r"."
V = ROOT + "/analysis/q35-9b-abl__s4core/vectors"
rng = np.random.default_rng(0)
out = {}

keys, vecs = [], []
for f in sorted(glob.glob(V + "/vectors/s0*_resp.npz")):
    z = np.load(f, allow_pickle=True)
    keys += [str(k) for k in z["keys"]]
    vecs.append(z["vecs"].astype(np.float32))
vecs = np.concatenate(vecs)                     # [n, 2, 4096]: reply@16, last@16
parts = [k.split("|") for k in keys]
pid = np.array([p[0] for p in parts]); cond = np.array([p[1] for p in parts]); qid = np.array([p[3] for p in parts])
qs = sorted(set(qid), key=lambda s: int(s))
half = {q: i % 2 for i, q in enumerate(qs)}
print("replies", len(keys), "conds", {c: int((cond == c).sum()) for c in sorted(set(cond))}, "questions", len(qs))


def means(c, sel, halves=False):
    """persona -> mean vector (and per-half means) for condition c, readout sel (0 reply, 1 last)."""
    m = cond == c
    P = sorted(set(pid[m]))
    ix = {p: i for i, p in enumerate(P)}
    A = np.zeros((len(P), 2, vecs.shape[2]), np.float64); n = np.zeros((len(P), 2))
    for k in np.where(m)[0]:
        h = half[qid[k]]; A[ix[pid[k]], h] += vecs[k, sel]; n[ix[pid[k]], h] += 1
    H = A / np.maximum(n[..., None], 1)
    return P, (H if halves else A.sum(1) / n.sum(1)[:, None])


def twonn(X):
    D = squareform(pdist(X)); np.fill_diagonal(D, np.inf)
    s = np.sort(D, 1)[:, :2]
    mu = s[:, 1] / np.maximum(s[:, 0], 1e-12)
    return len(X) / np.log(mu).sum()


def pcs(X, k):
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:k].T, S, Vt


P, M = means("frame", 0)
P = np.array(P); src = np.array([p.split(":")[0] for p in P])
keep = src != "default"
Z, S, Vt = pcs(M[keep], 100)
srck = src[keep]

# 1. local dimension against sample size, and against a Gaussian with the same spectrum
res = {}
for name, X in (("all", Z), ("roles", Z[srck == "role"]), ("gods", Z[srck == "pan"])):
    row = {}
    for N in (50, 100, 200, 275, 400, 550):
        if N > len(X): continue
        row[N] = round(float(np.median([twonn(X[rng.choice(len(X), N, replace=False)]) for _ in range(15)])), 1)
    res[name] = row
ev = (S ** 2) / (len(Z) - 1)
G = rng.standard_normal((len(Z), 100)) * np.sqrt(ev[:100])
res["gaussian_same_spectrum"] = {N: round(float(np.median([twonn(G[rng.choice(len(G), N, replace=False)]) for _ in range(15)])), 1) for N in (50, 100, 200, 400, 550)}
big = rng.standard_normal((4000, 100)) * np.sqrt(ev[:100])
res["gaussian_same_spectrum"][4000] = round(float(twonn(big)), 1)
out["twonn_vs_N"] = res
print("1 TwoNN vs N:", json.dumps(res))

# 2. identification against number of coordinates (half A fits the directions; B is identified among A)
r2 = {}
for label, sel in (("reply", 0), ("last", 1)):
    Pp, H = means("frame", sel, halves=True)
    A, B = H[:, 0], H[:, 1]
    mu = A.mean(0)
    _, _, VtA = np.linalg.svd(A - mu, full_matrices=False)
    row = {}
    for k in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100, 200, 400):
        a, b = (A - mu) @ VtA[:k].T, (B - mu) @ VtA[:k].T
        d = ((b[:, None, :] - a[None, :, :]) ** 2).sum(-1)
        row[k] = round(float((d.argmin(1) == np.arange(len(a))).mean()), 3)
    r2[label] = row
out["identification_vs_k"] = r2
print("2 identification vs k (576 personas, chance 0.002):", json.dumps(r2))

# 3. source confound: how much of the spread is roles-against-gods, by the gods' prompt form
Pr, Mr = means("frame", 0); Pr = np.array(Pr)
roles = Mr[[p.startswith("role:") for p in Pr]]
r3 = {}
god = {}
for c in ("frame", "desc", "name", "twin"):
    Pg, Mg = means(c, 0); Pg = np.array(Pg)
    g = Mg[[p.startswith("pan:") for p in Pg]]; god[c] = (Pg[[p.startswith("pan:") for p in Pg]], g)
    X = np.concatenate([roles, g]); lab = np.r_[np.zeros(len(roles)), np.ones(len(g))]
    tot = ((X - X.mean(0)) ** 2).sum()
    btw = sum(n * ((m - X.mean(0)) ** 2).sum() for n, m in ((len(roles), roles.mean(0)), (len(g), g.mean(0))))
    z1 = pcs(X, 1)[0][:, 0]
    r3[c] = {"between_source_share": round(float(btw / tot), 3), "r_pc1_source": round(float(abs(np.corrcoef(z1, lab)[0, 1])), 3)}
out["source_share_by_god_prompt_form"] = r3
print("3 roles vs gods:", json.dumps(r3))
gf, gd, gt, gn = god["frame"][1], god["desc"][1], god["twin"][1], god["name"][1]
cosm = lambda a, b: float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
name_shift, twin_shift = (gf - gd).mean(0), (gt - gd).mean(0)
r3b = {"cos(mean real-name shift, mean invented-name shift)": round(cosm(name_shift, twin_shift), 3),
       "share of the real-name shift that is common to all gods": round(float((np.linalg.norm(name_shift) ** 2) / ((gf - gd) ** 2).sum(1).mean()), 3),
       "cos(roles-to-gods direction with description only, with name)": round(cosm(gd.mean(0) - roles.mean(0), gf.mean(0) - roles.mean(0)), 3)}
out["name_shift"] = r3b
print("3b:", json.dumps(r3b))

# 4. do the two readouts agree on who is near whom?  5. how much is the replies' wording?
_, ML = means("frame", 1)
rsa = lambda a, b: float(spearmanr(pdist(a, "cosine"), pdist(b, "cosine"))[0])
c0 = lambda X: X - X.mean(0)
texts = {}
for f in sorted(glob.glob(V + "/responses/*.jsonl")):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if "|frame|" in r.get("key", "") and r.get("text"):
            texts.setdefault(r["key"].split("|")[0], []).append(r["text"])
from sklearn.feature_extraction.text import TfidfVectorizer
docs = [" ".join(texts.get(p, [""])) for p in P]
T = TfidfVectorizer(max_features=20000, sublinear_tf=True, stop_words="english").fit_transform(docs).toarray()
r4 = {}
for name, m in (("all", keep), ("roles", src == "role"), ("gods", src == "pan")):
    r4[name] = {"reply_vs_last": round(rsa(c0(M[m]), c0(ML[m])), 3), "reply_vs_words": round(rsa(c0(M[m]), T[m]), 3),
                "last_vs_words": round(rsa(c0(ML[m]), T[m]), 3)}
out["rsa"] = r4
print("4/5 RSA:", json.dumps(r4))

# 6. are the 8 role regions (found in three other models) there in the 9B? cross-validated
p0 = json.load(open(ROOT + "/atlas/persona-space-data.json", encoding="utf-8"))
reg = {"role:" + r: p0["regions"]["role_region"][i] for i, r in enumerate(p0["roles"])}
mr = src == "role"
y = np.array([reg[p] for p in P[mr]])
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.model_selection import StratifiedKFold, cross_val_score
r6 = {}
for label, X in (("reply", pcs(M[mr], 30)[0]), ("last", pcs(ML[mr], 30)[0])):
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    acc = {"lda": float(cross_val_score(LDA(solver="lsqr", shrinkage="auto"), X, y, cv=cv).mean()),
           "knn5": float(cross_val_score(KNN(5), X, y, cv=cv).mean())}
    perm = [float(cross_val_score(LDA(solver="lsqr", shrinkage="auto"), X, rng.permutation(y), cv=cv).mean()) for _ in range(20)]
    lda_fit = float(LDA(solver="lsqr", shrinkage="auto").fit(X, y).score(X, y))
    r6[label] = {k: round(v, 3) for k, v in acc.items()} | {"shuffled_labels": round(float(np.mean(perm)), 3), "lda_on_its_own_training_points": round(lda_fit, 3)}
r6["majority_class"] = round(float(np.bincount(y).max() / len(y)), 3)
out["regions_cv"] = r6
print("6 regions, cross-validated:", json.dumps(r6))
# 7. one question at a time: is the persona identified from a single question's state by another single question's?
r7 = {}
m = cond == "frame"
Pq = sorted(set(pid[m])); ixp = {p: i for i, p in enumerate(Pq)}; ixq = {q: i for i, q in enumerate(qs)}
for label, sel in (("reply", 0), ("last", 1)):
    X = np.zeros((len(Pq), len(qs), vecs.shape[2]), np.float32); n = np.zeros((len(Pq), len(qs)), np.float32)
    for k in np.where(m)[0]:
        X[ixp[pid[k]], ixq[qid[k]]] += vecs[k, sel]; n[ixp[pid[k]], ixq[qid[k]]] += 1
    full = (n > 0).all(1)
    X = X[full] / n[full][..., None]
    X -= X.mean(0, keepdims=True)                      # take out each question's own mean
    pm = X.mean(1)
    share = float(len(qs) * (pm ** 2).sum() / (X ** 2).sum())
    hits = []
    for a in range(len(qs)):
        for b in range(len(qs)):
            if a == b: continue
            A, B = X[:, a], X[:, b]
            d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
            hits.append(float((d.argmin(1) == np.arange(len(A))).mean()))
    r7[label] = {"personas": int(full.sum()), "one_question_identifies_from_another": round(float(np.mean(hits)), 3),
                 "persona_share_of_variance": round(share, 3)}
out["single_question"] = r7
print("7 single question:", json.dumps(r7))
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/review_checks.json", "w"), indent=1)
