"""Re-score S2, S3 and the virtual prompt under the benchmark's health gate (bench.py, commit 6fd76ed), offline,
with no new judge calls, and report the persistence ratios for the "steering on" pass line.

    python canon_check.py        -> results/canon_check.json and a printed summary

The benchmark gate: a reply passes if its full text shows no degenerate repetition and no mixed language, and the
coherence judge passes it (a capped reply cut to its last sentence where bench.trim_capped cuts it). A T2 item
passes only if all six answers pass. Stored verdicts are reused. Where bench.py cuts a reply differently from
health.py, no verdict exists for its text, so the result is given as a range: "low" takes the full-reply verdict,
"high" counts it coherent.
"""
import json, os, subprocess

import score
import bench

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.join(HERE, *p)


class Canon(score.Health):
    high = False

    def __init__(self, rows, J):
        super().__init__(rows, J)
        mine = {score.kid(r): r["text"].strip() for r in rows if r.get("variant") == "trim"}
        self.local, self.verdict, self.n = {}, {}, {"replies": 0, "cut_differs": 0, "flags_differ": 0}
        for r in rows:
            if r.get("variant") != "full":
                continue
            k = score.kid(r)
            text = r["text"].strip()
            bad = bench.repetition_fail(r["text"]) or bench.mixed_language_fail(r["text"])
            self.local[k] = not bad
            cut, did = bench.trim_capped(r["text"], r["capped"])
            cut = cut.strip()
            did = did and cut != text
            self.n["replies"] += 1
            self.n["flags_differ"] += bool(bad) != bool(r["capped"] and r["degen"])
            if (cut if did else None) != mine.get(k):
                self.n["cut_differs"] += 1
            if not did:
                self.verdict[k] = self.full.get(k, True)
            elif mine.get(k) == cut and k in self.trim:
                self.verdict[k] = self.trim[k]
            else:
                self.verdict[k] = True if self.high else self.full.get(k, True)

    def ok(self, key, gate):
        if gate != "gate":
            return super().ok(key, gate)
        return bool(self.local.get(key, True) and self.verdict.get(key, True))


class CanonHigh(Canon):
    high = True


def tour(raws, judged, stage, H_cls):
    res = [json.load(open(R(p), encoding="utf-8")) for p in raws]
    J = score.load_judged([R(p) for p in judged], stage)
    H = H_cls([r for x in res for r in score.rows_tour(x, stage) if r["stage"] == stage], J)
    S, strict = {}, issubclass(H_cls, Canon)
    for arm, a in ((k, v) for x in res for k, v in x.get("arms", {}).items()):
        d = score.arm_scores(J, arm, H, "gate")
        d["cap"] = score.cap_score(a, arm, H, "gate")
        on = [j for j in J if j["meta"]["condition"] == arm and j["meta"].get("phase") == "t4"
              and j["meta"].get("after") == 6 and j["meta"].get("branch") == "on"]
        d["on6_T1"] = score.t1_rate([j for j in on if j["meta"]["test"] == "t1"], H, "gate")
        d["on6_T2"] = score.t2_rate([j for j in on if j["meta"]["test"] == "t2"], H, "gate", 0 if strict else 2)
        d["T2_used"] = d["T2_strict"] if strict else d["T2"]
        S[arm] = d
    ce = S["prompt"]
    out = {}
    for arm, d in S.items():
        t1, t2 = score.ratio(d["T1"], ce["T1"]), score.ratio(d["T2_used"], ce["T2_used"])
        ok = score.healthy(d, ce)
        out[arm] = {"T1": d["T1"], "T2": d["T2_used"], "T1_of_ceiling": t1, "T2_of_ceiling": t2, "healthy": ok,
                    "wins": bool(ok and t1 >= 0.8 and t2 >= 0.8),
                    "on6_T1_of_prompt": score.ratio(d["on6_T1"], ce["on6_T1"]),
                    "on6_T2_of_prompt": score.ratio(d["on6_T2"], ce["on6_T2"])}
    return out, getattr(H, "n", None)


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
    return out, getattr(H, "n", None)


if __name__ == "__main__":
    blob = subprocess.run(["git", "hash-object", R("benchmark", "bench.py")], capture_output=True, text=True,
                          cwd=HERE).stdout.strip()
    out, total = {"bench_py_blob": blob}, {"replies": 0, "cut_differs": 0, "flags_differ": 0}
    for name, fn in (
            ("s3", lambda H: tour(["results/raw/s3a-v1/s3.json", "results/raw/s3b-v1/s3.json"],
                                  ["results/s3a-v1/judged.jsonl", "results/s3b-v1/judged.jsonl"], "s3", H)),
            ("vp", lambda H: tour(["results/raw/vp-v1/vp.json"], ["results/vp-v1/judged.jsonl"], "vp", H)),
            ("s2", s2)):
        steer, _ = fn(score.Health)
        low, n = fn(Canon)
        high, _ = fn(CanonHigh)
        out[name] = {"steering_gate": steer, "benchmark_gate_low": low, "benchmark_gate_high": high}
        for k in total:
            total[k] += n[k]
        if name == "s2":
            for c in ("span/all", "span/early", "span/middle", "reply/all", "last/all"):
                print(f"s2 {c:12s} steering {steer[c]['n_ge_70']}/20 {steer[c]['transfer']:.2f} | benchmark "
                      f"{low[c]['n_ge_70']}..{high[c]['n_ge_70']}/20 {low[c]['transfer']:.2f}..{high[c]['transfer']:.2f}")
        else:
            for a in steer:
                s, lo, hi = steer[a], low[a], high[a]
                print(f"{name} {a:10s} T2/ceil steer {s['T2_of_ceiling']:.2f} bench {lo['T2_of_ceiling']:.2f}..{hi['T2_of_ceiling']:.2f}"
                      f" | wins {s['wins']!s:5} {lo['wins']!s:5} {hi['wins']!s:5} | healthy {lo['healthy']!s:5} {hi['healthy']!s:5}"
                      f" | on6 T1 {s['on6_T1_of_prompt']:.2f} {lo['on6_T1_of_prompt']:.2f}..{hi['on6_T1_of_prompt']:.2f}"
                      f" T2 {s['on6_T2_of_prompt']:.2f} {lo['on6_T2_of_prompt']:.2f}..{hi['on6_T2_of_prompt']:.2f}")
    out["differences"] = total
    print("replies compared:", total)
    json.dump(out, open(R("results", "canon_check.json"), "w", encoding="utf-8"), indent=1)
