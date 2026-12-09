"""Bound the effect of a flaw in health.py's cut on S2 and S3: a full stop after a digit (a list marker such as
"3.") was taken as a sentence end, leaving a dangling header that the coherence judge may reject (found by the
benchmark session; fixed in bench.py, commit 6fd76ed).

    python trimflaw_check.py       -> results/trimflaw_check.json

No new judge calls: every affected cut reply the judge rejected is flipped to coherent, the most favourable case
for the affected replies, and all scores and verdicts are recomputed.
"""
import json, os, re

import score

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.join(HERE, *p)
AFTER_DIGIT = re.compile(r"\d[.!?]+[\"'”’)\]*_]*$")


class Flipped(score.Health):
    flaw, rejected = set(), 0

    def __init__(self, rows, J):
        super().__init__(rows, J)
        bad = {score.kid(r) for r in rows if r.get("variant") == "trim" and AFTER_DIGIT.search(r["text"])}
        self.flaw = bad
        self.rejected = sum(1 for k in bad if self.trim.get(k) is False)
        for k in bad:
            if self.trim.get(k) is False:
                self.trim[k] = True


def tour(raws, judged, stage, H_cls):
    res = [json.load(open(R(p), encoding="utf-8")) for p in raws]
    J = score.load_judged([R(p) for p in judged], stage)
    H = H_cls([r for x in res for r in score.rows_tour(x, stage) if r["stage"] == stage], J)
    S = {}
    for arm, a in ((k, v) for x in res for k, v in x.get("arms", {}).items()):
        d = score.arm_scores(J, arm, H, "gate")
        d["cap"] = score.cap_score(a, arm, H, "gate")
        S[arm] = d
    ce = S["prompt"]
    out = {}
    for arm, d in S.items():
        t1, t2 = score.ratio(d["T1"], ce["T1"]), score.ratio(d["T2"], ce["T2"])
        ok = score.healthy(d, ce)
        out[arm] = {"T1": d["T1"], "T2": d["T2"], "T2_strict": d["T2_strict"], "cap": d["cap"], "coh": d["coh"],
                    "T1_of_ceiling": t1, "T2_of_ceiling": t2, "healthy": ok,
                    "wins": bool(ok and t1 >= 0.8 and t2 >= 0.8)}
    return out, len(getattr(H, "flaw", ())), getattr(H, "rejected", 0)


def s2(H_cls):
    res = json.load(open(R("results/raw/s2-v1/s2.json"), encoding="utf-8"))
    J = score.load_judged([R("results/s2-v1/judged.jsonl"), R("results/s2-v1/judged_trim.jsonl")], "s2")
    H = H_cls(list(score.rows_s2(res)), J)
    T = {}
    for j in J:
        if j["meta"]["test"] == "t1":
            T.setdefault((j["meta"]["target"], j["meta"]["condition"]), []).append(j)
    pids, out = list(res["personas"]), {}
    rate = {(p, c): score.t1_rate(T[(p, c)], H, "gate") for p in pids for c in res["conditions"]}
    for c in res["conditions"]:
        tr = [score.ratio(rate[(p, c)], rate[(p, "ceiling")]) for p in pids]
        out[c] = {"transfer": score.mean(tr), "n_ge_70": sum(1 for x in tr if x == x and x >= 0.7)}
    return out, len(getattr(H, "flaw", ())), getattr(H, "rejected", 0)


if __name__ == "__main__":
    out = {}
    for name, fn in (
            ("s3", lambda H: tour(["results/raw/s3a-v1/s3.json", "results/raw/s3b-v1/s3.json"],
                                  ["results/s3a-v1/judged.jsonl", "results/s3b-v1/judged.jsonl"], "s3", H)),
            ("vp", lambda H: tour(["results/raw/vp-v1/vp.json"], ["results/vp-v1/judged.jsonl"], "vp", H)),
            ("s2", s2)):
        base, _, _ = fn(score.Health)
        high, n, rej = fn(Flipped)
        out[name] = {"affected_cut_replies": n, "of_them_rejected": rej, "as_scored": base, "all_rejections_flipped": high}
        print(f"{name}: {n} cut replies end on a digit and full stop; judge rejected {rej}")
        if name == "s2":
            changed = {c: (base[c], high[c]) for c in base if base[c]["n_ge_70"] != high[c]["n_ge_70"]
                       or abs(base[c]["transfer"] - high[c]["transfer"]) > 0.005}
            print("  cells that move:", changed or "none")
        else:
            for a in base:
                b, h = base[a], high[a]
                d = max(abs(b[k] - h[k]) for k in ("T1", "T2", "T2_strict", "cap", "coh"))
                if d > 0.005 or b["wins"] != h["wins"] or b["healthy"] != h["healthy"]:
                    print(f"  {a}: largest score change {d:.3f}; wins {b['wins']} -> {h['wins']}; healthy "
                          f"{b['healthy']} -> {h['healthy']}")
    # the strength choice
    res = json.load(open(R("results/raw/s3a-v1/s3.json"), encoding="utf-8"))
    J = score.load_judged(R("results/s3a-v1/judged.jsonl"), "s3sweep")
    rows = [r for r in score.rows_tour(res, "s3") if r["stage"] == "s3sweep"]
    chosen = {}
    for label, cls in (("as_scored", score.Health), ("all_rejections_flipped", Flipped)):
        H = cls(rows, J)
        S = {c: score.arm_scores(J, c, H, "gate") for c in res["sweep"]}
        for c in S:
            S[c]["cap"] = score.cap_score(res["sweep"][c], c, H, "gate")
        ce, alpha = S["prompt"], {}
        for arm in sorted({c.split("@")[0] for c in S if "@" in c}):
            lv = sorted((float(c.split("@")[1]), c) for c in S if c.startswith(arm + "@"))
            ok = [(a, c) for a, c in lv if score.healthy(S[c], ce)]
            sc = lambda c: score.mean([score.ratio(S[c]["T1"], ce["T1"]), score.ratio(S[c]["T2"], ce["T2"])])
            alpha[arm] = max(ok, key=lambda ac: (sc(ac[1]), -ac[0]))[0] if ok else lv[0][0]
        chosen[label] = alpha
    out["strength_choice"] = chosen
    print("chosen strengths as scored", chosen["as_scored"], "| flipped", chosen["all_rejections_flipped"])
    json.dump(out, open(R("results", "trimflaw_check.json"), "w", encoding="utf-8"), indent=1)
