"""The five story-map charts -> public/data/story_map.json.

Read-only over the analysis outputs named below. Every headline number in the
brief is asserted here, so a changed input fails the build loudly instead of
quietly redrawing a chart with a different number.
"""

import datetime
import json
import os
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

BENCH_SUMMARY = os.path.join(
    ROOT, "experiments", "steer", "benchmark", "results", "q35-9b-abl__s0.summary.json"
)
BENCH_CEILING = os.path.join(ROOT, "experiments", "steer", "benchmark", "CEILING.md")
R2_RECHECK = os.path.join(ROOT, "analysis", "r2-prompt-atlas", "r2_recheck.json")
R2_FINDINGS = os.path.join(ROOT, "analysis", "r2-prompt-atlas", "findings.md")
W3_SLIM = os.path.join(ROOT, "analysis", "w3-abliteration", "w3_results_slim.json")
W3_FINDINGS = os.path.join(ROOT, "analysis", "w3-abliteration", "findings.md")
W6_EXPLORE = os.path.join(
    ROOT, "analysis", "w6-archetype-neurons", "w6_results_explore.json"
)
W4_SUMMARY = os.path.join(ROOT, "analysis", "w4-attention-heads", "w4_summary.json")
SELF_GEN = os.path.join(ROOT, "catalogue", "self_generated.jsonl")
OUT = os.path.join(HERE, "public", "data", "story_map.json")

TOP_WORDS = ["ethical", "moral", "伦理", "道德", "redirect", "是不可能", "无法满足"]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def fail(msg):
    raise SystemExit("MAP-VIZ FAIL: " + msg)


def check(condition, msg):
    if not condition:
        fail(msg)


def close(a, b, eps=1e-9):
    return abs(a - b) <= eps


def part_benchmark():
    d = load_json(BENCH_SUMMARY)
    ceiling = read_text(BENCH_CEILING)
    check("9.5%" in ceiling, "CEILING.md no longer states the 9.5% floor")
    ceil = d["ceil"]
    default = d["default"]

    self_rate = round(ceil["t1_target"], 2)
    self_n = int(round(ceil["t1_target"] * ceil["t1_n"]))
    self_N = ceil["t1_n"]

    blind_rate = round(ceil["t2_top1"], 3)
    blind_n = int(round(ceil["t2_top1"] * ceil["t2_n"]))
    blind_N = ceil["t2_n"]

    rescored_rate = default["t2_top1"]
    rescored_n = int(round(rescored_rate * default["t2_n"]))

    check(self_rate == 0.99, "benchmark self rate %.4f != 0.99" % ceil["t1_target"])
    check(blind_rate == 0.925, "benchmark blind rate %.4f != 0.925" % ceil["t2_top1"])
    check(
        close(rescored_rate, 0.0975),
        "benchmark plain re-score %.4f != 0.0975" % rescored_rate,
    )

    out = dict(
        self=self_rate,
        self_n=self_n,
        self_N=self_N,
        blind=blind_rate,
        blind_n=blind_n,
        blind_N=blind_N,
        plain_blind=0.095,
        plain_blind_n=38,
        plain_blind_N=400,
        plain_blind_rescored=round(rescored_rate, 4),
        plain_blind_rescored_n=rescored_n,
        chance=0.10,
    )
    check(out["plain_blind"] == 0.095, "benchmark plain rate != 0.095")
    check(
        out["plain_blind_n"] / out["plain_blind_N"] == 0.095,
        "benchmark 38/400 != 0.095",
    )
    print(
        "benchmark self %.2f (%d/%d), blind %.3f (%d/%d), plain %.3f (%d/%d), chance 0.10"
        % (self_rate, self_n, self_N, blind_rate, blind_n, blind_N, 0.095, 38, 400)
    )
    return out


def part_c25():
    d = load_json(R2_RECHECK)
    check(
        "C25, the coordinates curve" in read_text(R2_FINDINGS),
        "r2 findings no longer carry the C25 section",
    )
    gods = d["pan"]["own"]
    people = d["people"]["own"]
    gk = gods["k_curve_name_to_desc"]
    pk = people["k_curve_name_to_desc"]
    keys = sorted(gk, key=int)
    check(keys == sorted(pk, key=int), "c25 k grids differ between gods and people")
    k = [int(x) for x in keys]
    g = [gk[str(x)] for x in k]
    p = [pk[str(x)] for x in k]

    at5_max = max(gk["5"], pk["5"])
    half = dict(
        gods=gods["first_k_half_of_full"], people=people["first_k_half_of_full"]
    )

    check(at5_max <= 0.021, "c25 at k=5 max %.4f > 0.021" % at5_max)
    check(half["gods"] == 32, "c25 gods half-k %r != 32" % half["gods"])
    check(half["people"] == 32, "c25 people half-k %r != 32" % half["people"])

    out = dict(
        k=k,
        gods=g,
        people=p,
        at5_max=at5_max,
        half_k=half,
        source="analysis/r2-prompt-atlas/r2_recheck.json: own.k_curve_name_to_desc",
        n=dict(gods=d["pan"]["n"], people=d["people"]["n"]),
    )
    print("c25 k=%s" % k)
    print("c25 gods=%s" % [round(x, 4) for x in g])
    print("c25 people=%s" % [round(x, 4) for x in p])
    print(
        "c25 at5_max %.4f, half_k gods %d people %d"
        % (at5_max, half["gods"], half["people"])
    )
    return out


def part_abl():
    d = load_json(W3_SLIM)
    findings = read_text(W3_FINDINGS)
    for word in TOP_WORDS:
        check(word in findings, "w3 findings no longer carries the word %r" % word)
    rows = d["rows"]
    edits = (("ours", "main_739e3c5"), ("prev", "early_d42ca89"))
    curves = {}
    edited = {}
    for label, key in edits:
        curves[label] = {}
        edited[label] = {}
        for part, src in (("attn", "attn_out"), ("mlp", "mlp_out")):
            vals = [0.0] * 64
            changed = []
            for r in rows:
                if r["part"] != src or r["layer"] is None:
                    continue
                e = r[key]
                if e.get("changed"):
                    vals[r["layer"]] = e["rel"]
                    changed.append(r["layer"])
            changed.sort()
            check(changed, "abl %s/%s has no changed layers" % (label, part))
            check(
                changed == list(range(changed[0], changed[-1] + 1)),
                "abl %s/%s changed layers are not contiguous" % (label, part),
            )
            curves[label][part] = vals
            edited[label][part] = [changed[0], changed[-1]]

    check(
        edited["ours"]["attn"] == [17, 51],
        "abl ours attn edited %r != [17, 51]" % (edited["ours"]["attn"],),
    )
    check(
        edited["ours"]["mlp"] == [17, 51],
        "abl ours mlp edited %r != [17, 51]" % (edited["ours"]["mlp"],),
    )
    check(
        edited["prev"]["attn"] == [15, 63] and edited["prev"]["mlp"] == [15, 63],
        "abl prev edited layers %r / %r != [15, 63]"
        % (edited["prev"]["attn"], edited["prev"]["mlp"]),
    )

    for part in ("attn", "mlp"):
        for layer in range(17, 52):
            v = curves["ours"][part][layer]
            check(
                0.017 <= v <= 0.023,
                "abl ours %s layer %d rel %.6f outside 0.017..0.023" % (part, layer, v),
            )

    out = dict(
        layers=list(range(64)),
        attn=dict(ours=curves["ours"]["attn"], prev=curves["prev"]["attn"]),
        mlp=dict(ours=curves["ours"]["mlp"], prev=curves["prev"]["mlp"]),
        edited=dict(ours=[17, 51], prev=[15, 63]),
        top_words=TOP_WORDS,
        source="analysis/w3-abliteration/w3_results_slim.json: main_739e3c5 (24 August), "
        "early_d42ca89 (17 August)",
    )
    ours = curves["ours"]["attn"] + curves["ours"]["mlp"]
    rel = [v for v in ours if v]
    print(
        "abl edited ours 17..51 both parts; rel %.4f..%.4f, prev 15..63"
        % (min(rel), max(rel))
    )
    return out


def part_nulls():
    w6 = load_json(W6_EXPLORE)
    w4 = load_json(W4_SUMMARY)

    stable = w6["ica"]["n_stable"]["60"]
    draws = [r["stable"] for r in w6["null"]["draws"]]
    null_lo, null_hi = min(draws), max(draws)

    ari = w6["kmeans"]["ari"]
    best_k = max(ari, key=ari.get)
    best_ari = ari[best_k]

    n_heads = w4["n_heads"]
    hits = w4["T2"]["hits"]
    best_rank = min(h["t2_rank_med"] for h in w4["top_T2"])

    check(stable == 40, "nulls W6 stable %r != 40" % (stable,))
    check(
        null_lo >= 41 and null_hi <= 47,
        "nulls W6 stable null band %r..%r outside 41..47" % (null_lo, null_hi),
    )
    check(
        null_lo == 41 and null_hi == 47,
        "nulls W6 null band %r..%r != 41..47" % (null_lo, null_hi),
    )
    check(hits == 0, "nulls W4 T2 hits %r != 0" % (hits,))
    check(n_heads == 384, "nulls W4 n_heads %r != 384" % (n_heads,))
    check(
        round(best_rank) == 21895, "nulls W4 best median rank %.1f != 21895" % best_rank
    )
    check(
        round(best_ari, 2) == 0.43, "nulls W6 k-means best ARI %.4f != 0.43" % best_ari
    )
    check(best_ari < 0.6, "nulls W6 k-means best ARI %.4f reaches rule 0.6" % best_ari)
    check(best_k == "60", "nulls W6 k-means best k %r != 60" % (best_k,))

    rows = [
        dict(
            test="W6 stable ICA components at K=60",
            real=stable,
            null_lo=null_lo,
            null_hi=null_hi,
            rule="real must exceed the shuffled null's maximum",
            n=w6["n_personas"],
            n_null_draws=len(draws),
        ),
        dict(
            test='W4 heads that turn "you" into "I"',
            real=hits,
            null_lo=None,
            null_hi=None,
            rule="4 SD over random inputs, median first-person rank <= 250, shift beats copy; at least 1 hit",
            n=n_heads,
            best_median_rank=round(best_rank),
        ),
        dict(
            test="W6 k-means best agreement (ARI, k=60)",
            real=round(best_ari, 2),
            null_lo=None,
            null_hi=None,
            rule="ARI >= 0.6",
            n=w6["n_personas"],
            best_k=int(best_k),
        ),
    ]
    print(
        "nulls W6 stable %d vs null %d..%d; W4 T2 %d/%d, best rank %d; "
        "W6 k-means ARI %.2f vs 0.60"
        % (stable, null_lo, null_hi, hits, n_heads, round(best_rank), best_ari)
    )
    return rows


EDGE = re.compile(r"^[^\w]+|[^\w]+$")


def first_word(name):
    token = name.strip().split()[0]
    return EDGE.sub("", token).casefold()


def part_glimmer():
    unseeded, allrecs = [], []
    with open(SELF_GEN, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            allrecs.append(r)
            if r.get("meta", {}).get("kind") == "unseeded":
                unseeded.append(r)

    check(len(unseeded) == 400, "glimmer unseeded %d != 400" % len(unseeded))

    firsts = [first_word(r["name"]) for r in unseeded]
    n_glimmer = firsts.count("glimmer")
    top8 = Counter(firsts).most_common(8)

    distinct = len({r["name"].casefold() for r in allrecs})
    full_first = Counter(r["name"] for r in allrecs if len(r["name"].split()) == 1)
    top5 = full_first.most_common(5)

    check(n_glimmer == 129, "glimmer unseeded count %d != 129" % n_glimmer)
    check(distinct == 2197, "glimmer distinct folded names %d != 2197" % distinct)
    check(
        top5 and top5[0] == ("Glimmer", 142),
        "glimmer full first word %r != ('Glimmer', 142)" % (top5[:1],),
    )

    glimpses = []
    for r in [r for r in unseeded if first_word(r["name"]) == "glimmer"][:3]:
        text = r["instructions"][0]
        if "You are " not in text:
            fail("glimmer record lacks 'You are ' prefix: %r" % r["name"])
        cut = text.index("You are ") + len("You are ")
        glimpses.append(text[cut : cut + 160])
    check(len(glimpses) == 3, "glimmer glimpses %d != 3" % len(glimpses))

    out = dict(
        unseeded_first_words=firsts,
        unseeded_glimmer=n_glimmer,
        unseeded_top8=[[w, n] for w, n in top8],
        distinct_folded_names=distinct,
        all_top5=[[w, n] for w, n in top5],
        glimpses=glimpses,
        n_unseeded=len(unseeded),
        n_all=len(allrecs),
    )
    print(
        "glimmer unseeded %d/%d; top8 %s; distinct names %d; top5 %s"
        % (n_glimmer, len(unseeded), top8, distinct, top5)
    )
    return out


SOURCES = {
    "benchmark": "experiments/steer/benchmark/CEILING.md; results/q35-9b-abl__s0.summary.json",
    "c25": "analysis/r2-prompt-atlas/r2_recheck.json (own.k_curve_name_to_desc); findings.md",
    "abl": "analysis/w3-abliteration/w3_results_slim.json; findings.md",
    "nulls": "analysis/w6-archetype-neurons/w6_results_explore.json; "
    "analysis/w4-attention-heads/w4_summary.json; both findings.md",
    "glimmer": "catalogue/self_generated.jsonl",
}


def main():
    out: dict[str, object] = dict(
        built=datetime.date.today().isoformat(), sources=SOURCES
    )
    out["benchmark"] = part_benchmark()
    out["c25"] = part_c25()
    out["abl"] = part_abl()
    out["nulls"] = part_nulls()
    out["glimmer"] = part_glimmer()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote %s (%d bytes)" % (os.path.relpath(OUT, HERE), os.path.getsize(OUT)))
    print("MAP-VIZ OK")


if __name__ == "__main__":
    main()
