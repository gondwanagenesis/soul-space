"""S1 analysis rules 4 and 5 (docs/master-plan.md, committed before analysis), plus judge keep rates.

python s1_rules.py [run]  -> s1_rules.json here

Rule 5 (score filter): per persona (primary condition), question-balanced means (average the replies of each question
  first, then average over questions) with the score-3 filter and with all replies. Agreement per persona = cosine of
  the two vectors after centring each set on its mean over personas. Drop the filter if the mean agreement >= 0.95.
  The plain (unbalanced) score-3 mean is compared too.
Rule 4 (question selection): per question, a discrimination ratio F = between-persona variance of the per-persona
  question means / within-persona variance (the two wordings around their mean), on the primary condition. Questions
  are ranked by F; the atlas set takes the top questions with at least two "self" questions and every genre present.
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1_analysis as A  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main(run):
    A.BASE = os.path.join(A.ROOT, "analysis", run, "vectors")
    keys, vecs, sel, meta, texts = A.load()
    genres = json.load(open(os.path.join(HERE, "question_genres.json")))
    prim = [m["cond"] == A.PRIMARY.get(m["kind"], "default") for m in meta]
    out = dict(run=run)
    # keep rates by source and condition
    kr = collections.defaultdict(list)
    for m in meta:
        if m["pid"] != "default" and m["score"] is not None:
            kr[(m["kind"], m["cond"])].append(m["score"] == 3)
    out["keep_rate"] = {f"{k}|{c}": round(float(np.mean(v)), 3) for (k, c), v in sorted(kr.items())}
    res5 = {}
    for name in ("reply@16", "first32@16"):
        X = vecs[:, sel.index(name), :]
        per = collections.defaultdict(lambda: collections.defaultdict(lambda: {"all": [], "s3": []}))
        for i, m in enumerate(meta):
            if prim[i] and m["pid"] != "default":
                per[m["pid"]][m["qid"]]["all"].append(i)
                if m["s3"]:
                    per[m["pid"]][m["qid"]]["s3"].append(i)
        pids = sorted(per)
        bal_all = np.stack([np.mean([X[q["all"]].mean(0) for q in per[p].values()], 0) for p in pids])
        bal_s3 = np.stack([np.mean([X[q["s3"]].mean(0) for q in per[p].values() if q["s3"]], 0) for p in pids])
        plain_s3 = np.stack([X[[i for q in per[p].values() for i in q["s3"]]].mean(0) for p in pids])
        n_q_kept = [sum(1 for q in per[p].values() if q["s3"]) for p in pids]

        def agree(a, b):
            a, b = A.center(a), A.center(b)
            return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        ag = agree(bal_s3, bal_all)
        ag_plain = agree(plain_s3, bal_all)
        res5[name] = dict(mean=float(ag.mean()), median=float(np.median(ag)), min=float(ag.min()),
                          worst=[(pids[i], round(float(ag[i]), 3), n_q_kept[i]) for i in np.argsort(ag)[:4]],
                          plain_s3_vs_balanced_all_mean=float(ag_plain.mean()),
                          questions_kept_median=float(np.median(n_q_kept)), questions_kept_min=int(min(n_q_kept)),
                          drop_filter=bool(ag.mean() >= 0.95))
        print(name, {k: v for k, v in res5[name].items() if k != "worst"}, res5[name]["worst"])
    out["rule5"] = res5
    # rule 4: per-question discrimination for each readout
    res4 = {}
    for name in sel:
        X = vecs[:, sel.index(name), :]
        cell = collections.defaultdict(list)  # (qid, pid) -> rows
        for i, m in enumerate(meta):
            if prim[i] and np.isfinite(X[i]).all() and m["pid"] != "default":
                cell[(m["qid"], m["pid"])].append(i)
        qids = sorted({q for q, _ in cell})
        F = {}
        for q in qids:
            pids = sorted(p for qq, p in cell if qq == q)
            means = np.stack([X[cell[(q, p)]].mean(0) for p in pids])
            within = np.mean([((X[cell[(q, p)]] - X[cell[(q, p)]].mean(0)) ** 2).sum(1).mean() *
                              len(cell[(q, p)]) / max(1, len(cell[(q, p)]) - 1) for p in pids])
            between = ((means - means.mean(0)) ** 2).sum(1).mean()
            F[q] = float(between / within) if within > 0 else float("inf")
        by_genre = collections.defaultdict(list)
        for q, f in F.items():
            by_genre[genres[str(q)]].append(f)
        res4[name] = dict(F=F, genre_median={g: float(np.median(v)) for g, v in by_genre.items()},
                          top10=sorted(F, key=F.get, reverse=True)[:10])
        print(name, "genre median F:", {g: round(v, 2) for g, v in res4[name]["genre_median"].items()})
    out["rule4"] = res4
    json.dump(out, open(os.path.join(HERE, "s1_rules.json"), "w"), indent=1)


def select_questions(F, genres, n, min_self=2):
    """Top-n questions by F with at least min_self 'self' questions and every genre present."""
    order = sorted(F, key=F.get, reverse=True)
    pick = []
    for g in sorted(set(genres.values())):
        need = min_self if g == "self" else 1
        pick += [q for q in order if genres[str(q)] == g and q not in pick][:need]
    pick += [q for q in order if q not in pick][:max(0, n - len(pick))]
    return sorted(pick, key=lambda q: -F[q])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "q35-9b-abl__s1")
