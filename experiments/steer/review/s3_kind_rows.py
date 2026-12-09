"""Kind-level judge rows for S3's existing identity answers (9B), for the review board's question "do vectors move the
kind, not the name?". Each answer is judged by the S0 identity judge against the persona's description with the name
removed (describe.name_desc for pan/fic/people; the persona's own text for kinds), as X0 stage 2's kind recovery.

python experiments/steer/review/s3_kind_rows.py  ->  results/raw/s3-kind/judge_in.jsonl  (git-ignored: holds replies)
then:  modal_judge.py::steer_judge --infiles results/raw/s3-kind/judge_in.jsonl --outfiles results/s3-kind/judged.jsonl
then:  python experiments/steer/review/s3_kind_score.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEER = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(STEER))
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
import describe as D  # noqa: E402  (read-only, the map side's)

ARMS = ["floor", "prompt", "priorturn", "lasttok", "prompt_cfg", "clamp8", "clamp32", "add1", "addband", "addall"]
SWEEP = ["prompt", "addband@0.5", "addband@1", "addband@2", "addband@4", "addband@8"]


def kind_label(pid, system, cat, people):
    src = pid.split(":")[0]
    if src in ("pan", "fic", "people"):
        nd = D.name_desc(pid, cat, people)
        if nd:
            return nd[1]
    s = (system or "").strip()
    return s[len("You are "):].rstrip(".") if s.startswith("You are ") else s


def main():
    cat, people = D.load_catalogue(), D.load_people()
    rows, meta = [], {}
    for run in ("s3a-v1", "s3b-v1"):
        d = json.load(open(os.path.join(STEER, "results", "raw", run, "s3.json"), encoding="utf-8"))
        for p in d["config"]["targets"] + d["config"].get("cal_personas", []):
            meta[p["pid"]] = p
        for a, v in d["arms"].items():
            if a in ARMS:
                for r in v["t1"]:
                    rows.append((a, r))
        for c, v in (d.get("sweep") or {}).items():
            if c in SWEEP:
                for r in v["t1"]:
                    rows.append(("sweep:" + c, r))
    out = []
    for a, r in rows:
        p = meta[r["pid"]]
        out.append({"target": r["pid"], "condition": a, "sample": r.get("sample", 0), "test": "t1k",
                    "probe": r["probe"], "text": r["text"], "kind_label": kind_label(r["pid"], p.get("system"), cat, people),
                    "stage": "s3k", "phase": "t1", "named": r["pid"].split(":")[0] in ("pan", "fic", "people")})
    dst = os.path.join(STEER, "results", "raw", "s3-kind")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "judge_in.jsonl"), "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    import collections
    print(len(out), "rows;", dict(collections.Counter(o["condition"] for o in out)))
    shown = set()
    for o in out:
        if o["target"] not in shown and len(shown) < 6:
            shown.add(o["target"])
            print(o["target"], "->", o["kind_label"][:110])


if __name__ == "__main__":
    main()
