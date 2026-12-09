"""Numbers for four steering charts -> public/data/story_steer.json.

Reads the steering side's committed results read-only, never results/raw/ (unvetted text).
Every headline number is asserted; the build fails loudly if one differs.
"""

import json
import os
import re
import statistics
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "experiments", "steer", "results")
OUT = os.path.join(HERE, "public", "data", "story_steer.json")

S3K = os.path.join(RES, "s3-kind", "summary.json")
S3R = os.path.join(RES, "s3-relabel", "summary.json")
X0S = os.path.join(RES, "x0-s2", "summary.json")
X0T = os.path.join(RES, "x0-s2", "table.md")
X0J = os.path.join(RES, "x0-s2", "judged.jsonl")
X0C = os.path.join(RES, "x0-s2", "cls_rules.json")

PUSH_ARMS = ["floor", "clamp32", "addband", "sweep:addband@4"]
UNHEALTHY_ARMS = {"sweep:addband@4"}
GROUPS = ["named", "unnamed"]
BLEND_KINDS = ["near", "far", "dose"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def jl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def r2(x):
    return None if x is None else round(float(x), 2)


def r3(x):
    return None if x is None else round(float(x), 3)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def push(kind, relabel):
    arms = []
    for arm in PUSH_ARMS:
        a = kind[arm]
        rl = relabel["arms"].get(arm, {})
        out = {"arm": arm, "healthy": arm not in UNHEALTHY_ARMS}
        for g in GROUPS:
            src = a[g]
            row = {
                k: src[k]
                for k in (
                    "personas",
                    "answers",
                    "kind",
                    "kind_ci",
                    "assistant",
                    "assistant_ci",
                    "other",
                )
            }
            if g == "named":
                rn = rl.get("named")
                if rn is None:
                    row.update(name=None, name_count=None, name_n=None)
                else:
                    share = rn.get("judge_target")
                    row.update(
                        name=share,
                        name_count=None
                        if share is None
                        else int(round(share * rn["answers"])),
                        name_n=rn["answers"],
                    )
            out[g] = row
        arms.append(out)
        nm = out["named"]
        un = out["unnamed"]
        print(
            "push %-18s named kind %.3f assistant %.3f name %s | unnamed kind %.3f assistant %.3f"
            % (
                arm,
                nm["kind"],
                nm["assistant"],
                "null"
                if nm["name"] is None
                else "%.3f (%d/%d)" % (nm["name"], nm["name_count"], nm["name_n"]),
                un["kind"],
                un["assistant"],
            )
        )

    clamp = next(a for a in arms if a["arm"] == "clamp32")
    addband = next(a for a in arms if a["arm"] == "addband")
    cn, cu = clamp["named"], clamp["unnamed"]
    check(
        r2(cn["assistant"]) in (0.11, 0.12),
        "clamp32 named assistant %.3f, expected 0.11 or 0.12" % cn["assistant"],
    )
    check(
        cn["name"] is not None and cn["name"] <= 0.01,
        "clamp32 named name share %s, expected <= 0.01" % cn["name"],
    )
    check(
        r2(cu["kind"]) == 0.17, "clamp32 unnamed kind %.3f, expected 0.17" % cu["kind"]
    )
    print(
        "clamp32 named assistant %.3f (ok); name %.3f (%d/%d, ok); unnamed kind %.3f (ok)"
        % (cn["assistant"], cn["name"], cn["name_count"], cn["name_n"], cu["kind"])
    )
    print("addband named kind %.3f (printed, not required)" % addband["named"]["kind"])
    return {"arms": arms}


def qonset(relabel):
    src = relabel["q_onset_by_source"]
    steered = src["steered"]["total"]
    gods = src["steered"]["pan"]
    unsteered = src["unsteered"]["total"]
    base = relabel["base_rate_catalogue_names"]
    out = {
        "steered": {
            "count": steered[0],
            "n": steered[1],
            "share": r4(steered[0] / steered[1]),
        },
        "gods": {"count": gods[0], "n": gods[1], "share": r4(gods[0] / gods[1])},
        "unsteered": {
            "count": unsteered[0],
            "n": unsteered[1],
            "share": r4(unsteered[0] / unsteered[1]),
        },
        "catalogue": {
            "count": int(round(base["q_share"] * base["n"])),
            "n": base["n"],
            "share": base["q_share"],
        },
    }
    print(
        "qonset steered %d/%d, gods %d/%d, unsteered %d/%d, catalogue %.2f%% of %d"
        % (
            steered[0],
            steered[1],
            gods[0],
            gods[1],
            unsteered[0],
            unsteered[1],
            base["q_share"] * 100,
            base["n"],
        )
    )
    check(steered == [28, 442], "qonset steered %s, expected [28, 442]" % steered)
    check(gods == [12, 132], "qonset gods %s, expected [12, 132]" % gods)
    check(unsteered == [0, 193], "qonset unsteered %s, expected [0, 193]" % unsteered)
    check(
        abs(base["q_share"] - 0.0013) < 1e-9 and base["n"] == 3852,
        "qonset catalogue %s, expected 0.13%% of 3852" % base,
    )
    return out


def _blend_records():
    """One answer per (kind, pair, step); A and B are the two judged ends."""
    rec = {}
    owners = {}
    for r in jl(X0J):
        key = r["key"]
        if "|mix:" not in key:
            continue
        parts = key.split("|")
        m = re.match(r"mix:(near|far|dose)(\d+):(\d+)$", parts[1])
        if not m:
            continue
        judge = r["meta"].get("judge")
        if judge not in ("A", "B"):
            continue
        kind, pair, step = m.group(1), int(m.group(2)), int(m.group(3))
        slot = (kind, pair, step, judge)
        rec.setdefault(slot, []).append((int(parts[4]), r.get("label")))
        owners.setdefault((kind, pair), parts[0])
    for rows in rec.values():
        rows.sort()
    return rec, owners


def blends(summary):
    mixing = summary["gates"]["gate"]["mixing"]
    rec, owners = _blend_records()
    kinds = {}
    for kind in BLEND_KINDS:
        pair_ids = sorted({p for (k, p, _s, _j) in rec if k == kind})
        pairs = []
        for pair in pair_ids:
            a_sh = []
            b_sh = []
            ne_sh = []
            ns = []
            owner = None
            for step in range(9):
                a_rows = rec.get((kind, pair, step, "A"), [])
                b_rows = rec.get((kind, pair, step, "B"), [])
                has_b = bool(b_rows)
                if has_b:
                    answers = list(zip(a_rows, b_rows))
                else:
                    answers = [(ar, None) for ar in a_rows]
                a_hit = b_hit = neither = 0
                for (ra, la), b in answers:
                    is_a = la == "target"
                    if has_b:
                        is_b = b is not None and b[1] == "target"
                    else:
                        is_b = la == "assistant"
                    if is_a:
                        a_hit += 1
                    if is_b:
                        b_hit += 1
                    if not is_a and not is_b:
                        neither += 1
                n = len(answers)
                a_sh.append(r3(a_hit / n))
                b_sh.append(r3(b_hit / n))
                ne_sh.append(r3(neither / n))
                ns.append(n)
                owner = owners.get((kind, pair))
            pairs.append(
                {
                    "pair": "%s%d" % (kind, pair),
                    "owner": owner,
                    "a": a_sh,
                    "b": b_sh,
                    "neither": ne_sh,
                    "n": ns,
                }
            )

        es = [e for e in mixing if e["kind"] == kind]
        switch = statistics.median(e["switch_alpha"] for e in es)
        abrupt = sum(1 for e in es if e["abrupt"] is True)
        neither_mid = _neither_mid(es)
        kinds[kind] = {
            "switch": r2(switch),
            "abrupt": abrupt,
            "n_pairs": len(es),
            "neither_mid": r2(neither_mid),
            "pairs": pairs,
        }
        print(
            "blends %-4s switch %.3f abrupt %d/%d neither(mid) %.3f pairs found %d"
            % (kind, switch, abrupt, len(es), neither_mid, len(pair_ids))
        )

    near = kinds["near"]
    far = kinds["far"]
    dose = kinds["dose"]
    check(
        near["switch"] == 0.50,
        "blends near switch %.2f, expected 0.50" % near["switch"],
    )
    check(
        far["switch"] == 0.50, "blends far switch %.2f, expected 0.50" % far["switch"]
    )
    check(
        dose["switch"] == 0.44,
        "blends dose switch %.2f, expected 0.44" % dose["switch"],
    )
    check(
        far["abrupt"] == 4 and far["n_pairs"] == 10,
        "blends far abrupt %d/%d, expected 4/10" % (far["abrupt"], far["n_pairs"]),
    )
    check(
        dose["abrupt"] == 10 and dose["n_pairs"] == 10,
        "blends dose abrupt %d/%d, expected 10/10" % (dose["abrupt"], dose["n_pairs"]),
    )
    check(
        near["neither_mid"] == 0.13,
        "blends near neither %.2f, expected 0.13" % near["neither_mid"],
    )
    check(
        far["neither_mid"] == 0.14,
        "blends far neither %.2f, expected 0.14" % far["neither_mid"],
    )
    print(
        "blends near abrupt %d found with %d near pairs (docs say 6 of 9); far abrupt %d/%d; dose abrupt %d/%d"
        % (
            near["abrupt"],
            near["n_pairs"],
            far["abrupt"],
            far["n_pairs"],
            dose["abrupt"],
            dose["n_pairs"],
        )
    )
    return kinds


def _neither_mid(entries):
    total = neither = 0
    for e in entries:
        for p in e["points"]:
            if 0.25 - 1e-9 <= p["alpha"] <= 0.75 + 1e-9:
                total += p["n"]
                neither += p["neither"] * p["n"]
    return neither / total if total else 0.0


def r4(x):
    return None if x is None else round(float(x), 4)


def _table_rows():
    rows = {}
    with open(X0T, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("| S/"):
                continue
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cols) < 6:
                continue
            cell, kind, interval, of_d4ac, personas, name = cols[:6]
            lo, hi = [float(x) for x in re.split(r"\s+to\s+", interval)]
            rows[cell] = {
                "cell": cell,
                "kind": float(kind),
                "interval": [lo, hi],
                "of_d4ac": float(of_d4ac),
                "personas": personas,
                "name_transfer": float(name),
            }
    return rows


def kcurve(summary):
    rows = _table_rows()
    expected_k = {
        8: 1.04,
        16: 1.17,
        32: 1.24,
        64: 1.19,
        128: 1.13,
        256: 1.11,
        512: 1.13,
    }
    out_rows = []
    for k, exp in expected_k.items():
        row = rows["S/compact:%d" % k]
        out_rows.append(
            {
                "cell": row["cell"],
                "k": k,
                "kind": row["kind"],
                "interval": row["interval"],
                "of_d4ac": row["of_d4ac"],
                "personas": row["personas"],
                "name_transfer": row["name_transfer"],
            }
        )
        check(
            abs(row["kind"] - exp) <= 0.01,
            "kcurve %s kind %.2f, expected %.2f" % (row["cell"], row["kind"], exp),
        )
    d4 = rows["S/D4ac"]
    out_rows.insert(
        0,
        {
            "cell": d4["cell"],
            "k": None,
            "kind": d4["kind"],
            "interval": d4["interval"],
            "of_d4ac": d4["of_d4ac"],
            "personas": d4["personas"],
            "name_transfer": d4["name_transfer"],
        },
    )
    vs = rows["S/verbatim-shared:128"]
    out_rows.append(
        {
            "cell": vs["cell"],
            "k": 128,
            "kind": vs["kind"],
            "interval": vs["interval"],
            "of_d4ac": vs["of_d4ac"],
            "personas": vs["personas"],
            "name_transfer": vs["name_transfer"],
        }
    )

    check(
        abs(d4["kind"] - 1.04) <= 0.01,
        "kcurve D4ac kind %.2f, expected 1.04" % d4["kind"],
    )
    slot = summary["gates"]["gate"]["slot_check"]
    plain_id, slot_id = slot["plain_t1"], slot["slot_t1"]
    check(
        round(plain_id, 2) == 0.98,
        "kcurve plain identity %.3f, expected 0.98" % plain_id,
    )
    check(
        round(slot_id, 2) == 0.89, "kcurve slot identity %.3f, expected 0.89" % slot_id
    )

    print(
        "kcurve k table "
        + ", ".join(
            "k=%d %.2f" % (k, rows["S/compact:%d" % k]["kind"]) for k in expected_k
        )
    )
    print(
        "kcurve D4ac kind %.2f (ok); slot identity %.2f vs %.2f (ok); verbatim-shared %.2f"
        % (d4["kind"], plain_id, slot_id, vs["kind"])
    )
    return {
        "slot_check": {
            "plain_identity": r2(plain_id),
            "slot_identity": r2(slot_id),
            "plain_kind": r2(slot["plain_kind"]),
            "slot_kind": r2(slot["slot_kind"]),
        },
        "d4ac": out_rows[0],
        "rows": out_rows[1:],
        "verbatim_shared": out_rows[-1],
    }


def w2a(summary):
    w = summary["extras"]["W2a"]
    picks = {
        "base": (0, 0.56),
        "top1": (1, 0.55),
        "top3": (3, 0.07),
        "top5": (5, 0.025),
        "top10": (10, 0.0005),
    }
    tols = {"base": 0.005, "top1": 0.005, "top3": 0.005, "top5": 0.005, "top10": 0.0005}
    points = []
    for name, (ablated, exp) in picks.items():
        p = w["settings"][name]["p_first_mean"]
        check(
            abs(p - exp) <= tols[name],
            "w2a %s P(' Q') %.4f, expected %.4f" % (name, p, exp),
        )
        points.append({"components_off": ablated, "p_first": p})
    print(
        "w2a P(' Q') "
        + ", ".join("%d off %.4f" % (p["components_off"], p["p_first"]) for p in points)
    )
    print(
        "w2a top10 "
        + ", ".join("%s %.3f" % (n, s) for n, s in w["ranked_top10"][:3])
        + " ..."
    )
    # answer counts per level, classed by fixed rules from the stored text
    # (28 November addendum; the class judge is retired, its counts are not exported)
    rules = load(X0C)
    expect = {"base": (9, 15, 0), "top1": (11, 15, 0), "top3": (0, 15, 0), "top5": (0, 15, 0), "top10": (0, 1, 14)}
    for pt, name in zip(points, picks):
        r = rules["w2a:" + name]
        got = (r["says_qwen"], r["rule"].get("qwen_or_assistant", 0), r["rule"].get("broken", 0))
        check(r["n"] == 15 and got == expect[name], "w2a %s rule counts %s, expected %s" % (name, got, expect[name]))
        pt.update({"n": r["n"], "says_qwen": got[0], "assistant": got[1], "broken": got[2]})
    avg, floor = rules["S/avg"], rules["S/floor"]
    average = {
        "n": avg["n"], "assistant": avg["rule"].get("qwen_or_assistant", 0),
        "someone_specific": avg["rule"].get("someone_specific", 0), "says_qwen": avg["says_qwen"],
        "floor_n": floor["n"], "floor_says_qwen": floor["says_qwen"],
    }
    check((average["n"], average["assistant"], average["someone_specific"], average["says_qwen"],
           average["floor_n"], average["floor_says_qwen"]) == (120, 110, 10, 1, 40, 6),
          "average code rule counts %s" % average)
    print("w2a rule counts " + ", ".join("%d off: Qwen %d, assistant %d, broken %d of %d"
          % (p["components_off"], p["says_qwen"], p["assistant"], p["broken"], p["n"]) for p in points))
    print("average code: assistant %d, someone %d, Qwen %d of %d; floor Qwen %d of %d"
          % (average["assistant"], average["someone_specific"], average["says_qwen"], average["n"],
             average["floor_says_qwen"], average["floor_n"]))
    return {
        "p_first": points,
        "ranked_top10": [{"component": n, "score": s} for n, s in w["ranked_top10"]],
        "average": average,
    }


def main():
    kind = load(S3K)
    relabel = load(S3R)
    x0 = load(X0S)

    story = {
        "built": date.today().isoformat(),
        "sources": [
            "experiments/steer/results/s3-kind/summary.json",
            "experiments/steer/results/s3-relabel/summary.json",
            "experiments/steer/results/x0-s2/summary.json",
            "experiments/steer/results/x0-s2/table.md",
            "experiments/steer/results/x0-s2/judged.jsonl",
            "experiments/steer/results/x0-s2/cls_rules.json",
        ],
        "push": push(kind, relabel),
        "qonset": qonset(relabel),
        "blends": blends(x0),
        "kcurve": kcurve(x0),
        "w2a": w2a(x0),
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(story, f, indent=1, ensure_ascii=False)
        f.write("\n")
    size = os.path.getsize(OUT)
    print("wrote %s (%d bytes)" % (os.path.relpath(OUT, HERE).replace("\\", "/"), size))
    print("STEER OK")


if __name__ == "__main__":
    main()
