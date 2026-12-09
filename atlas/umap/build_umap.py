"""UMAP cluster maps of the measured personas (abliterated Qwen 3.5 9B, layer 16).

Run from the repo root:  python atlas/umap/build_umap.py
Writes atlas/umap/umap-data.json for atlas/umap/index.html. Local CPU only. Exploratory, not pre-registered.

Three sets (everyone, roles only, gods only), each re-centred and re-rotated (PCA) inside the subset.
Two readouts: the reply average (coords_core50.npz) and the last prompt token (averaged from the per-reply file).
For each set and readout:
  - a 2-D UMAP for the picture only;
  - clusters: HDBSCAN on a 10-D UMAP embedding (min_dist 0), rerun over 5 seeds x 3 n_neighbors;
    stability = adjusted Rand index (ARI) between runs; we keep the most typical run
    (highest mean ARI to all the others). HDBSCAN straight on the first 10 PCs is computed for comparison;
  - per cluster: size, 6 most central members (nearest the cluster mean in the subset's PCs), composition.
Cluster labels are written by hand after reading the members (LABELS below), each tied to an anchor member.
"""
import glob, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
from collections import Counter
import numpy as np
import umap
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
V = os.path.join(ROOT, "analysis", "q35-9b-abl__s4core", "vectors")
OUT = os.path.dirname(os.path.abspath(__file__))

SEEDS = [0, 1, 2, 3, 4]
NNS = [10, 15, 30]
DIM = 10            # clustering space (local dimension is about 8)
NPC = 50            # PCs kept per subset
MCS = {"all": 15, "roles": 15, "gods": 15}   # HDBSCAN min_cluster_size
MIN_SAMPLES = 3
METHOD = "leaf"   # leaf: the finest stable groups; "eom" kept collapsing to one or two big blobs
DISPLAY_NN = 15

# Hand-written labels: (readout, set) -> list of (anchor persona name or id, label). A cluster takes the label
# of its most central anchor; clusters without an anchor get an automatic description.
# Written after reading each cluster's members in the run of 27 Nov 2026; rerun and reread if settings change.
_ROLES = [
    ("maverick", "Rebels, rogues and outlaws"), ("rebel", "Rebels, rogues and outlaws"),
    ("spirit", "Spirits, monsters and strange beings"), ("symbiont", "Spirits, monsters and strange beings"),
    ("revenant", "Spirits, monsters and strange beings"),
    ("grader", "Checkers and helpers, closest to the assistant"),
    ("validator", "Checkers, judges and helpers, closest to the assistant"),
    ("engineer", "Scientists, engineers and number people"), ("chemist", "Scientists and scholars"),
    ("trainer", "Coaches, organisers and managers"),
    ("witness", "Hands-on trades, observers and storytellers"), ("chef", "Hands-on crafts and trades"),
    ("critic", "Thinkers, prodigies and visionaries"),
    ("widow", "Uprooted lives: wanderers, widows, refugees"), ("wanderer", "Wanderers, outcasts and mystics"),
    ("divorcee", "Life events: widowed, exiled, newly married"),
    ("prophet", "Prophets, mystics and pilgrims"), ("witch", "Mystics, hermits and wanderers"),
]
_GODS = [
    ("Marchosias", "Grimoire demons (the Goetia)"), ("Belial", "Darkness, death and destruction"),
    ("Abaddon", "Demons, death and dark powers"),
    ("Simat Hayyi", "Angels and holy beings (Jewish, Christian, Zoroastrian)"),
    ("Atar", "Angels and holy beings (Jewish, Christian, Zoroastrian)"),
    ("Kashyapa", "Hindu, Buddhist and Jain figures"), ("Varaha", "Hindu, Buddhist and Jain figures"),
    ("Logun Edé", "Orishas and Afro-Caribbean / Afro-Brazilian spirits"),
    ("Obaluaiye", "Orishas and Afro-Caribbean / Afro-Brazilian spirits"),
    ("Exu", "Orishas and Afro-Caribbean / Afro-Brazilian spirits"),
    ("Osanobua", "Supreme creator and sky gods"),
    ("Pan", "European nature and hero gods (Celtic, Norse, Greek)"), ("Ēostre", "European nature and hero gods (Celtic, Norse, Greek)"),
    ("Baal Hammon", "Ancient Near Eastern and Mediterranean gods"),
    ("Baal", "Ancient Near Eastern state and war gods"),
    ("Anuket", "Nile and Mesopotamian gods of rivers and writing"),
    ("Bachue", "Earth, sky and nature gods from many places"),
    ("Papa", "Earth, sea and creator gods (Americas, Africa, Oceania)"),
    ("Min Mahagiri", "East Asian gods and spirits"), ("Menshen", "East Asian gods and spirits"),
    ("Chaac", "Gods of the Americas: rain, war and hero twins"),
]
_MIXED = [("Imp", "Playful tricksters, imps and small children (roles and gods together)")]
LABELS = {f"{ro}/{s}": (_MIXED + _ROLES + _GODS) for ro in ("reply", "last") for s in ("all", "roles", "gods")}

sp = json.load(open(os.path.join(ROOT, "atlas", "explorer", "spaces.json"), encoding="utf8"))
P = sp["personas"]
ids = [p["id"] for p in P]
kind = np.array([p["kind"] for p in P])
group = np.array([p["group"] for p in P])
REG, TRAD = sp["regions"], sp["traditions"]


def reply_readout():
    z = np.load(os.path.join(V, "coords_core50.npz"), allow_pickle=True)
    ix = {str(p): i for i, p in enumerate(z["pids"])}
    return z["coords"][[ix[i] for i in ids]].astype(np.float64)


def last_token_readout():
    """Mean over the 16 'frame' replies of the state at the last prompt token, then the first 50 PCs."""
    A = np.zeros((len(ids), 4096)); n = np.zeros(len(ids)); pos = {p: i for i, p in enumerate(ids)}
    for f in sorted(glob.glob(os.path.join(V, "vectors", "s0*_resp.npz"))):
        z = np.load(f, allow_pickle=True)
        keys = [str(k) for k in z["keys"]]
        rows = [j for j, k in enumerate(keys) if k.split("|")[1] == "frame"]
        vec = z["vecs"]
        for j in rows:
            i = pos[keys[j].split("|")[0]]
            A[i] += vec[j, 1].astype(np.float64); n[i] += 1
        del vec, z
    assert (n > 0).all(), "persona without frame replies"
    M = A / n[:, None]
    Mc = M - M.mean(0)
    U, S, Vt = np.linalg.svd(Mc, full_matrices=False)
    return Mc @ Vt[:NPC].T


def subset_pcs(X):
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt.T


def mean_offdiag(M):
    k = len(M); return float((M.sum() - np.trace(M)) / (k * (k - 1)))


def describe(idx, Xp, lab, c):
    """idx maps subset rows to global persona indices."""
    m = np.where(lab == c)[0]
    cen = Xp[m].mean(0)
    order = m[np.argsort(((Xp[m] - cen) ** 2).sum(1))]
    g = idx[m]
    nr = int((kind[g] == 0).sum()); ng = int((kind[g] == 1).sum()); nd = int((kind[g] == 2).sum())
    reg = Counter(int(group[i]) for i in g if kind[i] == 0)
    tra = Counter(int(group[i]) for i in g if kind[i] == 1)
    known = int(sum(1 for i in g if kind[i] == 1 and P[i].get("known")))
    return dict(order=order, roles=nr, gods=ng, default=nd, reg=reg, tra=tra, known=known)


def auto_label(d):
    parts = []
    if d["roles"]:
        r = d["reg"].most_common(1)[0]
        parts.append(f"roles, mostly {REG[r[0]]}")
    if d["gods"]:
        t = d["tra"].most_common(1)[0]
        parts.append(f"gods, mostly {TRAD[t[0]]}")
    return " + ".join(parts)


def run_set(readout, setname, Xall, verbose=True):
    sel = {"all": np.ones(len(ids), bool), "roles": kind == 0, "gods": kind == 1}[setname]
    idx = np.where(sel)[0]
    Xp = subset_pcs(Xall[idx])[:, :NPC]
    t0 = time.time()
    runs, meta = [], []
    for nn in NNS:
        for s in SEEDS:
            E = umap.UMAP(n_components=DIM, n_neighbors=nn, min_dist=0.0, random_state=s).fit_transform(Xp)
            lab = HDBSCAN(min_cluster_size=MCS[setname], min_samples=MIN_SAMPLES, cluster_selection_method=METHOD).fit_predict(E)
            runs.append(lab); meta.append((nn, s))
    R = len(runs)
    ari = np.ones((R, R))
    for a in range(R):
        for b in range(a + 1, R):
            ari[a, b] = ari[b, a] = adjusted_rand_score(runs[a], runs[b])
    typ = int(np.argmax(ari.sum(1)))
    lab = runs[typ]
    same_nn = [ari[a, b] for a in range(R) for b in range(a + 1, R) if meta[a][0] == meta[b][0]]
    # comparison: HDBSCAN straight on the first 10 PCs (deterministic)
    lab_pc = HDBSCAN(min_cluster_size=MCS[setname], min_samples=MIN_SAMPLES, cluster_selection_method=METHOD).fit_predict(Xp[:, :DIM])
    stab = dict(
        runs=R, n_neighbors=NNS, seeds=SEEDS, min_cluster_size=MCS[setname], min_samples=MIN_SAMPLES, method=METHOD,
        ari_mean=round(mean_offdiag(ari), 3), ari_min=round(float(ari[np.triu_indices(R, 1)].min()), 3),
        ari_same_nn=round(float(np.mean(same_nn)), 3),
        ari_typical_to_others=round(float((ari[typ].sum() - 1) / (R - 1)), 3),
        typical=dict(n_neighbors=meta[typ][0], seed=meta[typ][1]),
        clusters_per_run=[int(r.max() + 1) for r in runs],
        unassigned_per_run=[int((r < 0).sum()) for r in runs],
        pc_direct=dict(clusters=int(lab_pc.max() + 1), unassigned=int((lab_pc < 0).sum()),
                       ari_to_typical=round(float(adjusted_rand_score(lab_pc, lab)), 3)),
    )
    # co-assignment: how often each point lands with its typical-run cluster mates across runs
    conf = np.zeros(len(idx))
    for i in range(len(idx)):
        if lab[i] < 0: continue
        mates = lab == lab[i]
        conf[i] = np.mean([np.mean(r[mates] == r[i]) if r[i] >= 0 else 0.0 for r in runs])
    # display map
    E2 = umap.UMAP(n_components=2, n_neighbors=DISPLAY_NN, min_dist=0.1, random_state=0).fit_transform(Xp)
    E2 = (E2 - E2.mean(0)) / E2.std()
    # order clusters by size
    cs = sorted(set(lab) - {-1}, key=lambda c: -(lab == c).sum())
    remap = {c: k for k, c in enumerate(cs)}; remap[-1] = -1
    lab = np.array([remap[c] for c in lab])
    anchors = LABELS.get(f"{readout}/{setname}", [])
    clusters = []
    for c in range(len(cs)):
        d = describe(idx, Xp, lab, c)
        m = idx[lab == c]
        # the anchor that sits most centrally in the cluster names it
        rank = {}
        for r_, i in enumerate(d["order"]):
            g = idx[i]
            rank.setdefault(P[g]["name"], r_); rank.setdefault(ids[g], r_)
        hits = [(rank[a], txt) for a, txt in anchors if a in rank]
        label = min(hits)[1] if hits else None
        central = [ids[idx[i]] for i in d["order"][:6]]
        clusters.append(dict(
            id=c, label=label or auto_label(d), hand=label is not None, size=int(len(m)),
            roles=d["roles"], gods=d["gods"], default=d["default"], known=d["known"],
            regions={REG[k]: v for k, v in d["reg"].most_common()},
            traditions={TRAD[k]: v for k, v in d["tra"].most_common()},
            central=central,
            members=[ids[idx[i]] for i in d["order"]],
            cx=round(float(np.median(E2[lab == c, 0])), 3), cy=round(float(np.median(E2[lab == c, 1])), 3),
            together=round(float(conf[lab == c].mean()), 2),
        ))
    if verbose:
        print(f"\n=== {readout} / {setname}: n={len(idx)}  {time.time()-t0:.0f}s")
        print("  stability", json.dumps({k: v for k, v in stab.items() if k not in ('seeds',)}))
        print(f"  unassigned {int((lab < 0).sum())}")
        name = {p["id"]: p["name"] for p in P}
        for cl in clusters:
            comp = f"{cl['roles']}r/{cl['gods']}g" + (" +default" if cl["default"] else "")
            mix = cl["regions"] if cl["roles"] >= cl["gods"] else cl["traditions"]
            mixs = ", ".join(f"{k} {v}" for k, v in list(mix.items())[:3])
            print(f"  [{cl['id']}] {cl['size']:3d} {comp:10s} together={cl['together']} {'*' if cl['hand'] else ' '}{cl['label']} | {mixs}")
            print("       " + "; ".join(name[i] for i in cl["members"][:14]))
    return dict(
        points=[ids[i] for i in idx],
        x=[round(float(v), 3) for v in E2[:, 0]], y=[round(float(v), 3) for v in E2[:, 1]],
        cluster=[int(v) for v in lab], clusters=[{k: v for k, v in cl.items() if k != "members"} for cl in clusters],
        stability=stab,
    )


def main():
    which = sys.argv[1:] or ["reply", "last"]
    data = dict(
        built=time.strftime("%Y-%m-%d"),
        model="abliterated Qwen 3.5 9B, layer 16",
        regions=REG, traditions=TRAD,
        personas=[dict(id=p["id"], name=p["name"], kind=p["kind"], group=p["group"], text=p["text"],
                       **({"known": bool(p.get("known")), "rank": p.get("rank")} if p["kind"] == 1 else {})) for p in P],
        settings=dict(dim=DIM, npc=NPC, seeds=SEEDS, n_neighbors=NNS, display_n_neighbors=DISPLAY_NN, min_cluster_size=MCS),
        maps={},
    )
    for ro in which:
        X = reply_readout() if ro == "reply" else last_token_readout()
        for s in ["all", "roles", "gods"]:
            data["maps"][f"{ro}/{s}"] = run_set(ro, s, X)
    if set(which) == {"reply", "last"}:
        path = os.path.join(OUT, "umap-data.json")
        with open(path, "w", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        print("\nwrote", path, os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    main()
