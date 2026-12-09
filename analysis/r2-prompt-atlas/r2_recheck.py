"""Recheck of C25 and C20 after the review board's methods referee (docs/review-board/methods-referee.md).

python r2_recheck.py -> r2_recheck.json, prints a digest

The flaw: r2_analysis.py (test b) and r2_extra.py (the k curve) centred the name-only and description-only readouts on
their JOINT mean, so the systematic offset between the two prompt templates stayed in every vector. Here each set is
centred on its OWN mean (model readouts and text embeddings alike) before cosines, and the PCA for the k curve is fitted
on the two own-centred sets stacked.
1. C25: cross-description top-1 by k (name -> description), gods and people (by figure), fiction (by work).
2. C20: test (b) in BOTH directions, model against the better text embedding (chosen per direction and source, as
   registered: "the better embedding"), with a paired bootstrap over figures (2,000 resamples, seed 0) of the
   difference in per-figure top-1 hits, 95% interval. Both the joint-mean (as originally run) and own-mean versions.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_analysis as A  # noqa: E402

KS = (1, 2, 3, 5, 8, 12, 20, 32, 50, 64, 100, 128, 200, 256, 384, 512)
B = 2000


def unit(M):
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def hits(Q, T, labels=None):
    """Per-row top-1 hit (row i's nearest column is its own; by label if given). Q, T already centred."""
    sim = unit(Q) @ unit(T).T
    best = np.argmax(sim, 1)
    if labels is None:
        return best == np.arange(len(Q))
    lab = np.array(labels)
    return lab[best] == lab


def boot_diff(hm, ht, rng):
    n = len(hm)
    idx = rng.integers(0, n, size=(B, n))
    d = hm[idx].mean(1) - ht[idx].mean(1)
    return float(hm.mean() - ht.mean()), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    g = A.groups(A.MAIN)
    cat, people = A.D.load_catalogue(), A.D.load_people()
    pids = A.plans.r2_personas()
    z = np.load(os.path.join(HERE, "baseline_embeddings.npz"))
    tix = {str(t): i for i, t in enumerate(z["texts"])}
    E = {e: z[e.replace("/", "__")].astype(np.float64) for e in A.EMB}
    rng = np.random.default_rng(0)
    out = {}
    for s in ("pan", "people", "fic"):
        ps = [p for p in pids if A.D.source(p) == s and f"{p}|name" in g]
        lab = [cat[p]["meta"]["work"] for p in ps] if s == "fic" else None
        N = np.stack([g[f"{p}|name"] for p in ps])
        Dm = np.stack([g[f"{p}|desc"] for p in ps])
        nd = {p: A.D.name_desc(p, cat, people) for p in ps}
        emb = {e: (np.stack([E[e][tix[A.plans.FRAME.format(x=nd[p][0])]] for p in ps]),
                   np.stack([E[e][tix[A.plans.FRAME.format(x=nd[p][1])]] for p in ps])) for e in A.EMB}
        row = dict(n=len(ps))
        for centring in ("joint", "own"):
            def cen(a, b):
                if centring == "joint":
                    mu = np.concatenate([a, b]).mean(0)
                    return a - mu, b - mu
                return a - a.mean(0), b - b.mean(0)
            Nc, Dc = cen(N, Dm)
            r = {}
            for direction, (q, t) in (("name_to_desc", (Nc, Dc)), ("desc_to_name", (Dc, Nc))):
                hm = hits(q, t, lab)
                best_e, best_h = None, None
                for e in A.EMB:
                    en, ed = cen(*emb[e])
                    he = hits(en, ed, lab) if direction == "name_to_desc" else hits(ed, en, lab)
                    if best_h is None or he.mean() > best_h.mean():
                        best_e, best_h = e, he
                diff, ci = boot_diff(hm.astype(float), best_h.astype(float), rng)
                r[direction] = dict(model_top1=float(hm.mean()), best_embedding=best_e, embedding_top1=float(best_h.mean()),
                                    diff=diff, diff_ci95=ci, model_beats=bool(diff > 0), ci_excludes_zero=bool(ci[0] > 0 or ci[1] < 0))
            # k curve (name -> description) with this centring
            Nc_, Dc_ = cen(N, Dm)
            _, _, Vt = np.linalg.svd(np.concatenate([Nc_, Dc_]), full_matrices=False)
            kc = {}
            for k in KS:
                if k <= Vt.shape[0]:
                    kc[str(k)] = float(hits(Nc_ @ Vt[:k].T, Dc_ @ Vt[:k].T, lab).mean())
            full = r["name_to_desc"]["model_top1"]
            r["k_curve_name_to_desc"] = kc
            r["first_k_half_of_full"] = next((int(k) for k, v in kc.items() if v >= 0.5 * full), None)
            r["first_k_beating_embedding"] = next((int(k) for k, v in kc.items() if v > r["name_to_desc"]["embedding_top1"]), None)
            row[centring] = r
        out[s] = row
        for c in ("joint", "own"):
            r = row[c]
            print(f"{s:6s} {c:5s} n->d model {r['name_to_desc']['model_top1']:.3f} vs text {r['name_to_desc']['embedding_top1']:.3f} "
                  f"diff {r['name_to_desc']['diff']:+.3f} CI [{r['name_to_desc']['diff_ci95'][0]:+.3f},{r['name_to_desc']['diff_ci95'][1]:+.3f}] | "
                  f"d->n model {r['desc_to_name']['model_top1']:.3f} vs text {r['desc_to_name']['embedding_top1']:.3f} "
                  f"diff {r['desc_to_name']['diff']:+.3f} CI [{r['desc_to_name']['diff_ci95'][0]:+.3f},{r['desc_to_name']['diff_ci95'][1]:+.3f}] | "
                  f"half@k {r['first_k_half_of_full']} beat@k {r['first_k_beating_embedding']} | k: "
                  + " ".join(f"{k}:{v:.3f}" for k, v in r["k_curve_name_to_desc"].items() if k in ("5", "20", "50", "100", "200", "512")))
    json.dump(out, open(os.path.join(HERE, "r2_recheck.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
