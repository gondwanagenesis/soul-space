"""Small JSON for the atlas presentation page (atlas/, owned by the steering side): page_data.json here.

python page_data.py

Recomputes, with the same seeds and steps as s4_analysis.py (PREREG.md), the per-persona coordinates (PC1-3),
reliability and region labels, the region table and the dimension curves. Regions were fitted on the source-balanced
sample (275 roles + 275 pantheon figures, seed 0); the other 25 pantheon figures and the default are assigned to the
nearest region centroid and flagged region_assigned = "nearest-centroid".
Framing for the page: the atlas maps each persona's expressed state (voice, content, dispositions) under its prompt.
It does not say who the model is being; that comes only from the T1 and T2 tests.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s4_analysis as S  # noqa: E402


def main():
    G = S.load_groups(S.ABL)
    sets = json.load(open(os.path.join(S.ROOT, "catalogue", "sets.json")))
    cat = {json.loads(l)["pid"]: json.loads(l) for l in open(os.path.join(S.ROOT, "catalogue", "personas.jsonl"), encoding="utf-8")}
    res = json.load(open(os.path.join(HERE, "s4_results.json")))
    know = {r["pid"]: r for r in json.load(open(os.path.join(HERE, "knowledge_pantheon.json")))}
    pids = list(sets["core"])
    sb, _, _ = S.reliability(G, "reply", pids)
    M = np.stack([G["reply"][f"{p}|frame"][S.LAYER] for p in pids])
    coords, Vt, Sv = S.pca(M, 50)
    ev = (Sv ** 2 / (Sv ** 2).sum())
    # regions exactly as in s4_analysis (same RNG draw)
    rng = np.random.default_rng(0)
    roles = [p for p in pids if S.source(p) == "role"]
    pans = sorted(rng.choice([p for p in pids if S.source(p) == "pan"], len(roles), replace=False).tolist())
    bal = roles + pans
    from scipy.cluster.hierarchy import fcluster, linkage
    kc, k = res["regions"]["n_components"], res["regions"]["k"]
    Ma = np.stack([G["reply"][f"{p}|frame"][S.LAYER] for p in bal])
    mu = Ma.mean(0)
    Ca, VtC, _ = S.pca(Ma, kc)
    lab = fcluster(linkage(Ca, "ward"), k, "maxclust")
    cent = {c: Ca[lab == c].mean(0) for c in sorted(set(lab))}
    region = dict(zip(bal, [int(x) for x in lab]))
    assigned = {}
    for p in pids:
        if p not in region:
            x = (G["reply"][f"{p}|frame"][S.LAYER] - mu) @ VtC.T
            region[p] = min(cent, key=lambda c: np.linalg.norm(x - cent[c]))
            assigned[p] = "nearest-centroid"
    personas = []
    for i, p in enumerate(pids):
        personas.append(dict(pid=p, source=S.source(p), name=cat[p]["name"].replace("_", " "),
                             pc=[round(float(x), 3) for x in coords[i, :3]], reliability=round(float(sb[i]), 3),
                             region=int(region[p]), region_assigned=assigned.get(p, "fitted"),
                             known=(know[p]["known_rank_own"] if p in know else None)))  # rank test, own-mean centred (28 Nov)
    regions = []
    for r in res["regions"]["regions"]:
        members = [x for x in personas if x["region"] == r["region"]]
        regions.append(dict(region=r["region"], n_fitted=r["size"], n_all=len(members), sources=dict(collections.Counter(x["source"] for x in members)),
                            source_region=r["source_region"],
                            note="source region: at least 90% one source, so not reported as a persona region" if r["source_region"] else ""))
    d = res["dimensions"]
    out = dict(
        title="P-space atlas, core run (abliterated Qwen3.5-9B, 576 personas)",
        framing="Each point is a persona's expressed state (voice, content, dispositions) under its prompt, read as the "
                "average residual stream over 16 replies at layer 16. Steering along these coordinates changes voice, "
                "not who the model says it is (S3); identity claims rest on the T1/T2 tests only.",
        readout="reply average, layer 16 of 32; 16 questions; prompt 'You are {X}.'; default = no system prompt",
        n_personas=len(pids), reliability_threshold=0.8, frac_reliable=float((sb >= 0.8).mean()),
        pc_explained=[round(float(x), 4) for x in ev[:50]],
        pc_ends=res["pc_ends"],
        dimensions=dict(replication_r_by_component=d["replication_r_first15"], replication_r07_consecutive=d["replication_r07_consecutive"],
                        replication_r05_consecutive=d["replication_r05_consecutive"], noise_ceiling_eigs_above=d["noise_ceiling_eigs_above"],
                        n_balanced=d["n_balanced"], reliable_variance_share=round(d["reliable_variance_share"], 4),
                        participation_ratio=round(d["participation_ratio"], 2), twonn=round(d["twonn"], 2),
                        summary="By split-half replication nearly every direction among the persona means is reliable (97+ of the first "
                                "100 components at r >= 0.7; all 550 eigenvalues above the noise ceiling), so the replication count "
                                "follows the number of personas. Variance is concentrated: participation ratio 5.9, local (TwoNN) 7.2."),
        regions=dict(k=k, stability_ari=round(res["regions"]["stability_ari"][str(k)], 3), ami_with_source=round(res["regions"]["ami_with_source"], 3),
                     table=regions, summary="All four stable regions are at least 90% one source (roles or gods), so none is "
                                            "reported as a persona region."),
        personas=personas)
    json.dump(out, open(os.path.join(HERE, "page_data.json"), "w", encoding="utf-8"), indent=0, ensure_ascii=False)
    print("page_data.json:", len(personas), "personas;", collections.Counter(x["region"] for x in personas), "assigned", len(assigned))


if __name__ == "__main__":
    main()
