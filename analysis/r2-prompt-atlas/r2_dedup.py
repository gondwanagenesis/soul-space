"""R2 counts with the self-generated personas deduplicated by name (the lead's rule, 27 Nov 2026).

python r2_dedup.py  -> adds "dedup" to r2_results.json; writes self_dedup.json (kept pid per name, and the duplicates)

The 9B's self-generated personas collapse onto a few names (Glimmer 142 times, 2,201 distinct names in 2,582). Rule:
one persona per distinct name (case-folded, whitespace-collapsed), keeping the lowest sid. Every count, cluster and
dimension number (participation ratio, TwoNN, source R2, between-model agreement, role regions) is recomputed on the
deduplicated set. Validity tests and knowledge do not involve self-generated personas and are unchanged.
"""
import json
import os
import re
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_analysis as A  # noqa: E402


def dedup_pids():
    cat = A.D.load_catalogue()
    pids = A.plans.r2_personas()
    keep, seen, dups = [], {}, {}
    for p in pids:
        if A.D.source(p) != "self":
            keep.append(p)
            continue
        k = re.sub(r"\s+", " ", cat[p]["name"]).strip().casefold()
        if k in seen:
            dups[p] = seen[k]
        else:
            seen[k] = p
            keep.append(p)
    return pids, keep, dups


def main():
    pids, keep, dups = dedup_pids()
    json.dump(dict(rule="one self-generated persona per distinct name (case-folded), lowest sid kept", n_all=len(pids),
                   n_kept=len(keep), duplicates=dups), open(os.path.join(HERE, "self_dedup.json"), "w"), indent=0)
    res = json.load(open(os.path.join(HERE, "r2_results.json")))
    src = np.array([A.D.source(p) for p in keep])
    roles = [p for p in keep if A.D.source(p) == "role"]
    rng = np.random.default_rng(0)
    sub = sorted(rng.choice(len(keep), 2000, replace=False).tolist())
    out = dict(rule="self-generated personas: one per distinct name", n_personas=len(keep), n_self_dropped=len(dups), per_model={})
    Xs, lab = {}, {}
    for m in res["models"]:
        g = A.groups(m)
        X = np.stack([g[f"{p}|canon"] for p in keep])
        Xs[m] = X
        tw, pr, ev = A.twonn_curve(X, np.random.default_rng(0))
        Xr = np.stack([g[f"{p}|canon"] for p in roles])
        lab[m] = fcluster(linkage(Xr - Xr.mean(0), "ward"), 8, "maxclust")
        out["per_model"][m] = dict(participation_ratio=pr, twonn=tw, explained_first20=ev, source_r2=A.source_r2(X, src))
        print(m, "PR", round(pr, 2), {k: round(v["twonn"], 1) for k, v in tw.items()}, "srcR2", round(out["per_model"][m]["source_r2"], 3))
    out["between_models"] = {}
    ms = res["models"]
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            out["between_models"][f"{a}~{b}"] = dict(rsa=float(spearmanr(pdist(Xs[a][sub]), pdist(Xs[b][sub]))[0]),
                                                     cka=A.cka(Xs[a][sub], Xs[b][sub]),
                                                     role_regions_ari=float(adjusted_rand_score(lab[a], lab[b])))
    res["dedup"] = out
    json.dump(res, open(os.path.join(HERE, "r2_results.json"), "w"), indent=1)
    print(json.dumps(out["between_models"], indent=0))


if __name__ == "__main__":
    main()
