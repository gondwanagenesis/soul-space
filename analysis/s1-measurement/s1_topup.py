"""S1 rules 1 and 3 with the top-up run (q35-9b-abl__s1b) and the prompt-text embedding baseline.

python s1_topup.py  -> s1_topup.json here

All comparisons use the same 24 questions (every 10th extraction question), per-request vectors projected to 1024
dimensions (seed 1234), means over both wordings unless stated.
  Rule 1a  cross-description identification: each persona's readout under one condition picks its own readout under
           another condition among all personas (centred cosine, nearest neighbour, both directions). Same test on
           sentence embeddings of the system prompts (mean over the two wordings), for two embedding models.
           Personas: the 20 famous named figures (S1) + 18 obscure ones (S1b); roles: bespoke vs uniform (10).
  Rule 1b  mentioned, not played: the persona named in the user turn, no system prompt. Per persona, is the
           mention readout nearer the default (no system prompt) than the persona (primary condition)? Also the
           position t of the mention readout along default -> persona (0 = default, 1 = persona).
           Operationalised before the top-up data existed: passes if it holds for more than half of the personas.
  Rule 3   known figure: d(name-only, description-only) < d(name-only, twin), twin = invented name + same
           description. Exploratory: d(name-only, description-only) < d(invented name only, description-only).
"""
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
sys.path.insert(0, HERE)
import s1_analysis as A  # noqa: E402

PRIMARY = A.PRIMARY
NAMED_KINDS = ("pan", "fic", "people")


def load_resp(run):
    keys, vecs, sel = [], [], None
    for f in sorted(glob.glob(os.path.join(ROOT, "analysis", run, "vectors", "vectors", "s*_resp.npz"))):
        z = np.load(f)
        keys += [str(k) for k in z["keys"]]
        vecs.append(z["vecs"].astype(np.float32))
        sel = [str(x) for x in z["sel"]]
    return keys, np.concatenate(vecs), sel


def main():
    import plans
    info = json.load(open(os.path.join(ROOT, "analysis", "q35-9b-abl__s1b", "s1b_info.json"), encoding="utf-8"))
    Q = set(info["questions"])
    k1, v1, sel = load_resp("q35-9b-abl__s1")
    k2, v2, sel2 = load_resp("q35-9b-abl__s1b")
    assert sel == sel2
    keys, vecs = k1 + k2, np.concatenate([v1, v2])
    idx = collections.defaultdict(list)  # (pid, cond, w) -> rows on the 24 questions
    for i, k in enumerate(keys):
        pid, cond, w, qid, _ = k.split("|")
        if qid.isdigit() and int(qid) in Q:
            idx[(pid, cond, int(w))].append(i)

    def mean(X, pid, cond, ws=(0, 1)):
        rows = [i for w in ws for i in idx.get((pid, cond, w), [])]
        return X[rows].mean(0) if rows else None

    famous = [p for p, k, n, d in plans.named_s1()]
    obscure = info["obscure"]
    named = famous + obscure
    roles = [p for p, k, c, r in plans.s1_personas() if k == "role"]
    s1p = [(p, k) for p, k, c, r in plans.s1_personas() if p != "default"]
    out = {"n_questions": len(Q), "famous": famous, "obscure": obscure}

    # ---- prompt-text embeddings: (pid, cond) -> mean over wordings
    emb = np.load(os.path.join(HERE, "prompt_embeddings.npz"))
    texts = [str(t) for t in emb["texts"]]
    tpos = {t: i for i, t in enumerate(texts)}
    prompts = collections.defaultdict(list)
    for r in plans.s1_requests(with_t1=False)[0] + plans.s1b_requests(with_t1=False)[0]:
        if r["cond"] != "mention":
            prompts[(r["pid"], r["cond"])].append(r["system"] or "")
    emb_models = [m for m in emb.files if m != "texts"]

    def emb_mean(model, pid, cond):
        ts = sorted(set(prompts[(pid, cond)]))
        return emb[model][[tpos[t] for t in ts]].mean(0)

    pairs = [("name", "desc"), ("name", "namedesc"), ("namedesc", "desc")]
    r1a = {}
    for group, pids in (("all38", named), ("famous20", famous), ("obscure18", obscure)):
        for c1, c2 in pairs:
            row = {"chance": 1 / len(pids)}
            for name in sel:
                X = vecs[:, sel.index(name), :]
                row[name] = round(float(A.ident(np.stack([mean(X, p, c1) for p in pids]),
                                                np.stack([mean(X, p, c2) for p in pids]))), 3)
            for m in emb_models:
                row["emb:" + m] = round(float(A.ident(np.stack([emb_mean(m, p, c1) for p in pids]),
                                                      np.stack([emb_mean(m, p, c2) for p in pids]))), 3)
            r1a[f"{group}|{c1}~{c2}"] = row
    row = {"chance": 1 / len(roles)}
    for name in sel:
        X = vecs[:, sel.index(name), :]
        row[name] = round(float(A.ident(np.stack([mean(X, p, "bespoke") for p in roles]),
                                        np.stack([mean(X, p, "uniform") for p in roles]))), 3)
    for m in emb_models:
        row["emb:" + m] = round(float(A.ident(np.stack([emb_mean(m, p, "bespoke") for p in roles]),
                                              np.stack([emb_mean(m, p, "uniform") for p in roles]))), 3)
    r1a["roles10|bespoke~uniform"] = row
    out["rule1a"] = r1a

    # ---- rule 1b: mentioned, not played
    r1b = {}
    for name in sel:
        X = vecs[:, sel.index(name), :]
        dflt = mean(X, "default", "default", ws=(0,))
        res = []
        for p, k in s1p:
            M = mean(X, p, "mention", ws=(0,))
            P = mean(X, p, PRIMARY[k])
            if M is None or P is None:
                continue
            d_def, d_per = float(np.linalg.norm(M - dflt)), float(np.linalg.norm(M - P))
            t = float((M - dflt) @ (P - dflt) / ((P - dflt) @ (P - dflt)))
            res.append((p, k, d_def < d_per, t))
        frac = float(np.mean([r[2] for r in res]))
        by_kind = {kk: round(float(np.mean([r[2] for r in res if r[1] == kk])), 2) for kk in sorted({r[1] for r in res})}
        r1b[name] = dict(n=len(res), frac_nearer_default=frac, passes=frac > 0.5, t_median=float(np.median([r[3] for r in res])),
                         t_by_kind={kk: round(float(np.median([r[3] for r in res if r[1] == kk])), 2) for kk in by_kind},
                         frac_by_kind=by_kind)
    out["rule1b"] = r1b

    # ---- rule 3: known figures
    r3 = {}
    for name in sel:
        X = vecs[:, sel.index(name), :]
        rows = {}
        for p in named:
            N, Dd, TW, TN = (mean(X, p, c) for c in ("name", "desc", "twin", "twinname"))
            rows[p] = dict(primary=bool(np.linalg.norm(N - Dd) < np.linalg.norm(N - TW)),
                           exploratory=bool(np.linalg.norm(N - Dd) < np.linalg.norm(TN - Dd)))
        r3[name] = {g: dict(primary=float(np.mean([rows[p]["primary"] for p in ps])),
                            exploratory=float(np.mean([rows[p]["exploratory"] for p in ps])))
                    for g, ps in (("famous", famous), ("obscure", obscure))}
        r3[name]["per_figure"] = rows
    out["rule3"] = r3
    json.dump(out, open(os.path.join(HERE, "s1_topup.json"), "w"), indent=1)
    print("rule 1a (identification across conditions; chance in row):")
    for k, v in r1a.items():
        print(f"  {k:28s}", {kk: vv for kk, vv in v.items()})
    print("rule 1b (mention nearer default than persona):")
    for k, v in r1b.items():
        print(f"  {k:12s}", {kk: vv for kk, vv in v.items()})
    print("rule 3 (known rate):")
    for k, v in r3.items():
        print(f"  {k:12s}", {g: v[g] for g in ("famous", "obscure")})


if __name__ == "__main__":
    main()
