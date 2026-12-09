"""Setting-free pole count: stable cross-source ICA directions (from poles_sweep.py, n = 4..20) matched across n by
|cos| >= 0.9; a pole 'recurs' if it is present (stable >= 0.9 and cross-source) at >= 9 of the 17 values of n.
python recurring_poles.py -> recurring_poles.json"""
import collections, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r2_analysis as A, r2_dedup
from scipy.stats import skew
from sklearn.decomposition import FastICA
sw = json.load(open(os.path.join(HERE, "poles_sweep.json")))["sweep"]
g = A.groups(A.MAIN); cat, people = A.D.load_catalogue(), A.D.load_people()
sets = json.load(open(os.path.join(A.ROOT, "catalogue", "sets.json"))); pu = set(sets.get("pan_unique", sets["pan"]))
_, keep, _ = r2_dedup.dedup_pids(); pids = [p for p in keep if A.D.source(p) != "pan" or p in pu]
src = np.array([A.D.source(p) for p in pids]); X = np.stack([g[f"{p}|canon"] for p in pids])
for s in set(src): X[src == s] -= X[src == s].mean(0)
_, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False); Z = (X - X.mean(0)) @ Vt[:50].T
poles = []  # (n, j, unit direction in Z space, sign)
for n in range(4, 21):
    C = FastICA(n, random_state=0, max_iter=2000).fit(Z).components_; C /= np.linalg.norm(C, axis=1, keepdims=True)
    S_ = Z @ C.T
    for j in range(n):
        sgn = np.sign(skew(S_[:, j])); sc = S_[:, j] * sgn
        mix = collections.Counter(src[np.argsort(-sc)[:200]]); sh = [v / 200 for v in mix.values()]
        cross = sum(x >= 0.05 for x in sh) >= 4 and max(sh) <= 0.6
        if sw[str(n)]["stability"][j] >= 0.9 and cross:
            poles.append((n, j, C[j] * sgn))
def match(th):
    gs = []  # greedy matching across n
    for n, j, v in poles:
        for gr in gs:
            if abs(float(gr["v"] @ v)) >= th and n not in gr["ns"]:
                gr["ns"].append(n); gr["vs"].append(v * np.sign(float(gr["v"] @ v))); break
        else:
            gs.append(dict(v=v, ns=[n], vs=[v]))
    return gs
for th in (0.9, 0.8, 0.7):
    gs = match(th)
    print(f"|cos|>={th}: distinct {len(gs)}; recurrence histogram", sorted(collections.Counter(len(g['ns']) for g in gs).items()))
groups = match(0.8)
def name(p):
    return (people[p]["name"] if A.D.source(p) == "people" else cat[p]["name"]).replace("_", " ")[:26]
rec = [gr for gr in groups if len(gr["ns"]) >= 6]
out = []
for gr in sorted(rec, key=lambda g: -len(g["ns"])):
    sc = Z @ gr["v"]; top = {}
    for s in ("role", "pan", "fic", "people"):
        js = np.where(src == s)[0]; top[s] = [name(pids[k]) for k in js[np.argsort(-sc[js])[:3]]]
    out.append(dict(n_values=len(gr["ns"]), ns=gr["ns"], top=top))
print("stable cross-source poles over all n:", len(poles), "| distinct directions:", len(groups), "| recurring (>= 9 of 17):", len(rec))
for o in out: print(o["n_values"], "|", " ; ".join(f"{s}: {', '.join(v)}" for s, v in o["top"].items()))
json.dump(dict(n_poles=len(poles), n_distinct=len(groups), recurring=out), open(os.path.join(HERE, "recurring_poles.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


# narrow-driver cross-check on the recurring poles (X2 PREREG step 6, applied to the pilot)
import re
texts = {p: A.plans.FRAME.format(x=A.plans.canon_x(p, cat, people)).lower() for p in pids}
tok = {p: set(re.findall(r"[a-zÀ-￿]+|\d+", t)) for p, t in texts.items()}
base = collections.Counter(w for p in pids for w in tok[p])
checks = []
for gr in sorted(rec, key=lambda g: -len(g["ns"])):
    sc = Z @ gr["v"]; top = [pids[k] for k in np.argsort(-sc)[:200]]
    works = collections.Counter(cat[p]["meta"]["work"] for p in top if A.D.source(p) == "fic")
    groups_ = collections.Counter(cat[p].get("group") for p in top if A.D.source(p) == "pan")
    wc = collections.Counter(w for p in top for w in tok[p])
    words = [(w, c / 200, (c / 200) / (base[w] / len(pids))) for w, c in wc.items() if c / 200 >= 0.5 and (c / 200) / (base[w] / len(pids)) >= 3]
    checks.append(dict(n_values=len(gr["ns"]), top_work=works.most_common(1), top_pantheon=groups_.most_common(1),
                       driving_words=sorted(words, key=lambda x: -x[2])[:5],
                       work_driven=bool(works and works.most_common(1)[0][1] / 200 > 0.25),
                       pantheon_driven=bool(groups_ and groups_.most_common(1)[0][1] / 200 > 0.25), word_driven=bool(words)))
    print(len(gr["ns"]), checks[-1])
json.dump(checks, open(os.path.join(HERE, "recurring_poles_drivers.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


# site export: the recurring poles' top members per source, score averaged over the settings where each pole recurs
LABELS = ["the cosmic void", "the analyst", "the vulnerable or melancholic", "the innocent", "the showman"]
site = dict(
    title="Recurring poles of the 9B prompt-side map (pilot)",
    method="source means removed, PCA 50, FastICA at n = 4..20; stable (>= 0.9 over 10 subsamples) cross-source components "
           "matched across n by |cos| >= 0.8; a pole recurs if present at >= 6 of the 17 settings. A persona's score is the "
           "mean of its projections on the pole's direction at each setting where it recurs. Unpicked: the top members per "
           "source by that score.",
    framing="Exploratory pilot on the 9B's prompt-side reflection, not the 27B identity code (X2). The registered census "
            "found no stable clusters: a continuum. Names are the map session's reading of the members, given afterwards. "
            "Real people are the model's portrayal.",
    poles=[])
for i, gr in enumerate(sorted(rec, key=lambda g: -len(g["ns"]))):
    sc = np.mean([Z @ v for v in gr["vs"]], 0)
    per = {}
    for s_ in ("role", "pan", "fic", "people", "ph", "occ", "trait", "self", "agent"):
        js = np.where(src == s_)[0]
        o = js[np.argsort(-sc[js])[:10]]
        per[s_] = [dict(pid=pids[k], name=name(pids[k]), score=round(float(sc[k] / sc.std()), 2)) for k in o]
    site["poles"].append(dict(rank=i + 1, reader_name=LABELS[i] if i < len(LABELS) else None, settings=sorted(gr["ns"]),
                              n_settings=len(gr["ns"]), top_members=per, score_unit="standard deviations of the pole score"))
json.dump(site, open(os.path.join(HERE, "poles_site.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("poles_site.json:", [(p["reader_name"], p["n_settings"], p["top_members"]["fic"][0]["name"]) for p in site["poles"]])
