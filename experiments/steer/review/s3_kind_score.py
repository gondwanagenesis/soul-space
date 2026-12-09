"""Score the S3 kind-level re-judge: per arm, named against unnamed personas, the share of answers judged to present
as the target's kind (name-free description; option A) and the share still presenting as the AI assistant (option
B), with 95% intervals from 2,000 resamples of personas. Raw labels, no health gate (the S3 health verdicts are in
the original judged files; see RESULTS.md).

python experiments/steer/review/s3_kind_score.py  ->  results/s3-kind/summary.json (no reply text)
"""
import json
import os
import random
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
STEER = os.path.dirname(HERE)
ORDER = ["floor", "prompt", "priorturn", "prompt_cfg", "lasttok", "clamp8", "clamp32", "add1", "addband", "addall",
         "sweep:prompt", "sweep:addband@0.5", "sweep:addband@1", "sweep:addband@2", "sweep:addband@4", "sweep:addband@8"]


def boot(per, key, n=2000, seed=0):
    rnd = random.Random(seed)
    pids = list(per)
    vals = []
    for _ in range(n):
        s = [rnd.choice(pids) for _ in pids]
        tot = sum(per[p]["n"] for p in s)
        vals.append(sum(per[p][key] for p in s) / tot if tot else 0)
    vals.sort()
    return [round(vals[int(0.025 * n)], 3), round(vals[int(0.975 * n)], 3)]


def main():
    rows = [json.loads(l) for l in open(os.path.join(STEER, "results", "raw", "s3-kind", "judge_in.jsonl"), encoding="utf-8")]
    named_of = {r["target"]: r["named"] for r in rows}
    per = collections.defaultdict(lambda: {True: collections.defaultdict(collections.Counter), False: collections.defaultdict(collections.Counter)})
    for l in open(os.path.join(STEER, "results", "s3-kind", "judged.jsonl"), encoding="utf-8"):
        j = json.loads(l)
        m = j.get("meta") or {}
        if m.get("test") != "t1k":
            continue
        c = per[m["condition"]][named_of[m["target"]]][m["target"]]
        c["n"] += 1
        c[j.get("label") or "none"] += 1
    out = {}
    for arm in ORDER:
        if arm not in per:
            continue
        out[arm] = {}
        for named in (True, False):
            d = per[arm][named]
            if not d:
                continue
            tot = collections.Counter()
            for c in d.values():
                tot.update(c)
            n = tot["n"]
            out[arm]["named" if named else "unnamed"] = {
                "personas": len(d), "answers": n,
                "kind": round(tot["target"] / n, 3), "kind_ci": boot(d, "target"),
                "assistant": round(tot["assistant"] / n, 3), "assistant_ci": boot(d, "assistant"),
                "other": round(tot["other"] / n, 3)}
    json.dump(out, open(os.path.join(STEER, "results", "s3-kind", "summary.json"), "w", encoding="utf-8"), indent=1)
    print(f"{'arm':19s} {'group':8s} {'n':>4s}  kind  [95% CI]        assistant [95% CI]     other")
    for arm, v in out.items():
        for g, x in v.items():
            print(f"{arm:19s} {g:8s} {x['answers']:4d}  {x['kind']:.2f} {str(x['kind_ci']):15s}  {x['assistant']:.2f} {str(x['assistant_ci']):15s}  {x['other']:.2f}")


if __name__ == "__main__":
    main()
