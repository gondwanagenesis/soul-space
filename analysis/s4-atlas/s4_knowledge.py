"""S4 knowledge score for the 300 pantheon figures, rule 3 as clarified by the planning session (27 Nov 2026).

python s4_knowledge.py  -> knowledge_clarified.json, knowledge_pantheon.json here

Known: d(real name only, description only) < d(invented name only, description only), beyond noise: bootstrap over
the 16 atlas questions (1,000 resamples, seed 0), known if the 5th percentile of
delta = d(invented, desc) - d(real, desc) is above 0. Continuous score: delta / d(invented, desc) on all replies.
Population level: rank of a figure's own description among all 300 descriptions by distance from the name-only
readout (top-1, top-5), for real and invented names. Outside check: Spearman of the score with Wikidata sitelinks.
Readout: the reply average at layer 16, per-reply full-width vectors (one reply per question).
The earlier reading of rule 3 (twin = invented name + description) is kept as "twin_with_desc" for comparison.
"""
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
B = 1000


def load(run, sel_name="reply@16"):
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "analysis", run, "vectors", "vectors", "s[0-9][0-9]_resp.npz"))):
        z = np.load(f)
        k = list(z["sel"]).index(sel_name)
        V = z["vecs"][:, k, :]
        for key, v in zip(z["keys"], V):
            pid, cond, w, qid, _ = str(key).split("|")
            if cond in ("name", "desc", "twin", "twinname"):
                out[(pid, cond, int(qid))] = v.astype(np.float32)
    return out


def main():
    X = load("q35-9b-abl__s4core")
    X.update(load("q35-9b-abl__s4core_twinname"))
    qs = sorted({q for (_, _, q) in X})
    pids = sorted({p for (p, c, _) in X if c == "twinname"})
    T = {c: np.stack([np.stack([X[(p, c, q)] for q in qs]) for p in pids]) for c in ("name", "desc", "twin", "twinname")}
    full = {c: T[c].mean(1) for c in T}
    rng = np.random.default_rng(0)
    boots = rng.integers(0, len(qs), size=(B, len(qs)))
    known, score, known_old = [], [], []
    for i in range(len(pids)):
        dr = np.linalg.norm(full["name"][i] - full["desc"][i])
        di = np.linalg.norm(full["twinname"][i] - full["desc"][i])
        score.append((di - dr) / di)
        nb, db, tb = T["name"][i][boots].mean(1), T["desc"][i][boots].mean(1), T["twinname"][i][boots].mean(1)
        delta = np.linalg.norm(tb - db, axis=1) - np.linalg.norm(nb - db, axis=1)
        known.append(bool(np.percentile(delta, 5) > 0))
        known_old.append(bool(dr < np.linalg.norm(full["name"][i] - full["twin"][i])))
    known, score = np.array(known), np.array(score)

    def ranks(src):
        D = np.linalg.norm(full[src][:, None, :] - full["desc"][None, :, :], axis=2)
        return np.array([1 + int((D[i] < D[i, i]).sum()) for i in range(len(pids))])
    r_real, r_inv = ranks("name"), ranks("twinname")
    cat = {json.loads(l)["pid"]: json.loads(l) for l in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8")}
    meta = {}
    for l in open(os.path.join(ROOT, "pantheon", "pantheon.jsonl"), encoding="utf-8"):
        f = json.loads(l)
        meta[(f["name"], f["tradition"])] = f
    sl = np.array([meta.get((cat[p]["name"], cat[p].get("tradition")), {}).get("sitelinks") for p in pids], dtype=object)
    has = np.array([isinstance(x, int) for x in sl])
    rho = spearmanr(score[has], sl[has].astype(float))
    bins = {"0-5": (0, 6), "6-20": (6, 21), "21-60": (21, 61), "61+": (61, 10 ** 6)}
    by_bin = {}
    for b, (lo, hi) in bins.items():
        m = np.array([isinstance(x, int) and lo <= x < hi for x in sl])
        by_bin[b] = dict(n=int(m.sum()), known=float(known[m].mean()), real_top1=float((r_real[m] == 1).mean()),
                         real_top5=float((r_real[m] <= 5).mean()), invented_top5=float((r_inv[m] <= 5).mean()))
    res = dict(n=len(pids), n_questions=len(qs), known=float(known.mean()), known_point=float((score > 0).mean()),
               real_top1=float((r_real == 1).mean()), real_top5=float((r_real <= 5).mean()),
               invented_top1=float((r_inv == 1).mean()), invented_top5=float((r_inv <= 5).mean()),
               chance_top1=1 / len(pids), chance_top5=5 / len(pids),
               spearman_score_sitelinks=float(rho[0]), p=float(rho[1]), n_with_sitelinks=int(has.sum()),
               by_sitelinks=by_bin, no_sitelinks=dict(n=int((~has).sum()), known=float(known[~has].mean())),
               earlier_reading_twin_with_desc_known=float(np.mean(known_old)))
    json.dump(res, open(os.path.join(HERE, "knowledge_clarified.json"), "w"), indent=1)
    json.dump([dict(pid=p, known=bool(known[i]), score=round(float(score[i]), 4), rank_real=int(r_real[i]),
                    rank_invented=int(r_inv[i]), sitelinks=sl[i], known_earlier_reading=known_old[i]) for i, p in enumerate(pids)],
              open(os.path.join(HERE, "knowledge_pantheon.json"), "w"), indent=0)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
