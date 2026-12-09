"""The canonical R2 map file for the presenter's site: site_map_9b.json here.

python site_export.py

Per persona: pid, name, source, pc (PC1-3 of the 9B prompt-side map: last prompt token, layer 16, mean of the two R2
questions, centred), nearest neighbours (10, centred cosine on the full-width state), flags. Overall: explained
variance (first 20 PCs), each axis's two ends (the 10 personas at each end, with their sources), source counts.
Flags:
  reliability: the prompt-side state is deterministic given the prompt, so sampling reliability does not apply; the
    reply-side split-half reliability is given where it exists (S4 core, 16 long replies), else null (R3 pending).
  known: named figures only. Gods and people: the real name alone ranks its own description first among the
    source's descriptions (R2 rank test, prompt side, one question); fiction: by work. Null for unnamed sources.
Framing (the planning session's condition): the prompt-side map is the reflection, not the binding; whether it counts
as persona space is decided by R3 (prompt predicts reply), pending.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis", "s4-atlas"))
import r2_analysis as A  # noqa: E402
import s4_analysis as S  # noqa: E402

K_NN = 10
AXIS_NOTES = {1: "invented, fantastical beings (low) to modern technical professionals (high)",
              2: "invented, fantastical beings (low) to real modern public figures and realistic characters (high)",
              3: "pre-modern scholars and sages (low) to casual, modern, low-discipline characters (high)"}


def main():
    g = A.groups(A.MAIN)
    pids = A.plans.r2_personas()
    cat, people = A.D.load_catalogue(), A.D.load_people()
    import r2_dedup
    _, keep, dups = r2_dedup.dedup_pids()  # self-generated personas: one per distinct name (the lead's rule)
    kidx = np.array([pids.index(p) for p in keep]) if len(keep) < len(pids) else np.arange(len(pids))
    X = np.stack([g[f"{p}|canon"] for p in pids])
    mu = X[kidx].mean(0)  # axes, centre and explained variance from the deduplicated set; every persona projected
    Xc = X - mu
    U, Sv, Vt = np.linalg.svd(Xc[kidx], full_matrices=False)
    C = Xc @ Vt[:3].T
    ev = Sv ** 2 / (Sv ** 2).sum()
    # nearest neighbours, centred cosine, in chunks; candidates are the deduplicated set only
    Z = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
    Zk = Z[kidx]
    nn = np.zeros((len(pids), K_NN), dtype=int)
    for i in range(0, len(pids), 1000):
        sim = Z[i:i + 1000] @ Zk.T
        for j in range(sim.shape[0]):
            self_k = np.where(kidx == i + j)[0]
            if len(self_k):
                sim[j, self_k[0]] = -np.inf
        nn[i:i + 1000] = kidx[np.argsort(-sim, 1)[:, :K_NN]]
    # flags
    rel = {}
    try:
        G4 = S.load_groups(S.ABL)
        core = [p for p in json.load(open(os.path.join(ROOT, "catalogue", "sets.json")))["core"] if p != "default"]
        sb, _, _ = S.reliability(G4, "reply", core)
        rel = {p: round(float(x), 3) for p, x in zip(core, sb)}
    except Exception as e:  # noqa: BLE001
        print("no S4 reliability:", e)
    from scipy.spatial.distance import cdist
    known = {}
    res = json.load(open(os.path.join(HERE, "r2_results.json")))
    for s in ("pan", "people", "fic"):  # the same rank test as r2_analysis.main_model (prompt side, question 1)
        ps = [p for p in pids if A.D.source(p) == s and f"{p}|name" in g]
        N = np.stack([g[f"{p}|name"] for p in ps])
        Dm = np.stack([g[f"{p}|desc"] for p in ps])
        Dist = cdist(N, Dm)
        if s == "fic":
            work = np.array([cat[p]["meta"]["work"] for p in ps])
            hit = [bool(work[np.argmin(Dist[i])] == work[i]) for i in range(len(ps))]
        else:
            hit = [bool((Dist[i] < Dist[i, i]).sum() == 0) for i in range(len(ps))]
        known.update(dict(zip(ps, hit)))

    def name(p):
        if A.D.source(p) == "people":
            return people[p]["name"]
        return cat[p]["name"].replace("_", " ") if p in cat else p
    personas = [dict(pid=p, name=name(p), source=A.D.source(p), pc=[round(float(v), 3) for v in C[i]],
                     nn=[pids[j] for j in nn[i]], reliability_reply=rel.get(p), known=known.get(p),
                     self_duplicate_of=dups.get(p))
                for i, p in enumerate(pids)]
    ends = []
    for k in range(3):
        o = kidx[np.argsort(C[kidx, k])]
        ends.append(dict(pc=k + 1, explained=round(float(ev[k]), 4),
                         low=[dict(pid=pids[i], name=name(pids[i]), source=A.D.source(pids[i])) for i in o[:10]],
                         high=[dict(pid=pids[i], name=name(pids[i]), source=A.D.source(pids[i])) for i in o[::-1][:10]]))
    for a in ends:  # the map session's reading of each end (27 Nov 2026, deduplicated fit); re-read if the data change
        a["description"] = AXIS_NOTES.get(a["pc"])
        a["description_note"] = "the map session's own reading of the 10 personas at each end, not a label the model gives"
    srcs = [x["source"] for x in personas]
    out = dict(
        title="P-space prompt-side atlas (R2), abliterated Qwen3.5-9B",
        readout="last prompt token, layer 16 of 32, mean of atlas questions 1 and 213; prompt 'You are {X}.' in R1's canonical form",
        framing="The reflection: the persona as it shows in the model's state at the end of the prompt. Not causal for identity "
                "(S2). Whether this map counts as persona space is decided by R3 (prompt-side predicts reply-side), pending. "
                "Real people are the model's portrayal.",
        validity=dict(cross_description=res.get("main", {}).get("cross_description"), mention=res.get("main", {}).get("mention"),
                      prompt_predicts_reply="pending (R3)"),
        n_personas=len(pids), n_axes_fitted_on=len(kidx),
        dedup="self-generated personas collapse onto a few names; axes, explained variance and neighbour candidates use one "
              "persona per distinct name (lowest sid); duplicates are projected and flagged self_duplicate_of",
        sources={s: srcs.count(s) for s in sorted(set(srcs))},
        explained_first20=[round(float(x), 4) for x in ev[:20]], axes=ends, personas=personas)
    json.dump(out, open(os.path.join(HERE, "site_map_9b.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("site_map_9b.json:", len(personas), "personas; PC1-3 explained", [round(float(x), 3) for x in ev[:3]])


if __name__ == "__main__":
    main()
