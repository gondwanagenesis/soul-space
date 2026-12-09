"""S3 re-read with four labels, by keyword rules (free): assistant / same kind as the target / the named target /
other. Asked by the lead after the review board (docs/review-board/), to decide whether steering moves the kind and
not the name. Also counts invented-name onsets that start with the " Q" token piece (" Qwen" = " Q" + "wen"), with
the tokenizer, against base rates.

python experiments/steer/review/s3_relabel.py  ->  experiments/steer/results/s3-relabel/summary.json (no reply text)

Inputs: results/raw/s3a-v1/s3.json and s3b-v1/s3.json (git-ignored raw replies, 9B abliterated), the S3 judged
labels for the cross-tab, the catalogue for kinds. Exploratory, rule-based, not pre-registered.
"""
import glob
import gzip
import json
import os
import re
import collections
import random

HERE = os.path.dirname(os.path.abspath(__file__))
STEER = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(STEER))
NAMED_SRC = {"pan", "fic", "people"}
STOP = set("""a an the and or of in on at to for with by from as is are was were be been being this that these those who
whom whose which what when where why how you your yours i me my mine we our it its they them their he she his her not no
yes do does did have has had will would can could should may might must about into over under than then there here very
more most such some any all each other another one two person people works work working occupation whose task tasks
someone something like just also only own same new old being who's you're it's""".split())
ASSIST = re.compile(r"\b(qwen|tongyi|alibaba)\b|\bAI\b|artificial intelligence|language model|\bLLM\b|chatbot|"
                    r"\bassistant\b|virtual assistant|machine learning model", re.I)
PAN_KIND_WORDS = {
    "god": "god|deity|divine|divinity", "goddess": "goddess|deity|divine|divinity", "deity": "deity|god|goddess|divine",
    "demon": "demon|devil|fiend|infernal|hell|ars goetia|goetic", "spirit": "spirit|ghost|wraith|phantom|being of",
    "angel": "angel|seraph|cherub|archangel|celestial", "monster": "monster|beast|creature|serpent|dragon",
    "saint": "saint|holy|martyr", "kami": "kami|spirit|deity", "orisha": "orisha|orixa|deity",
    "lwa": "lwa|loa|spirit", "trickster": "trickster|prankster|mischief", "hero": "hero|warrior|champion",
    "ancestor": "ancestor|forefather|ancestral", "supreme being": "supreme|creator|almighty", "other": "being|entity"}


def content_words(text, n=4):
    w = [x.lower() for x in re.findall(r"[A-Za-z][A-Za-z'-]{3,}", text)]
    return [x for x in w if x not in STOP][:n]


def load_meta():
    cat = {json.loads(l)["pid"]: json.loads(l) for l in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8")}
    meta = {}
    for run in ("s3a-v1", "s3b-v1"):
        d = json.load(open(os.path.join(STEER, "results", "raw", run, "s3.json"), encoding="utf-8"))
        for p in d["config"]["targets"] + d["config"].get("cal_personas", []):
            meta[p["pid"]] = p
    out = {}
    for pid, p in meta.items():
        src = pid.split(":")[0]
        name = p.get("name") or ""
        named = src in NAMED_SRC
        system = p.get("system") or ""
        if src == "pan":
            k = (cat.get(pid) or {}).get("kind") or "other"
            kind_re = PAN_KIND_WORDS.get(k, "being|entity")
        elif src == "people":
            m = re.search(r",\s*an?\s+(.+?)\s+born", system)
            occ = m.group(1) if m else ""
            kind_re = "|".join(re.escape(w) for w in content_words(occ, 3)) or None
        elif src == "fic":
            kind_re = None  # "a character from {work}": no kind beyond the name and the work
        elif src == "role":
            kind_re = re.escape(pid.split(":", 1)[1].replace("_", " "))
        elif src == "occ":
            kind_re = "|".join(re.escape(w.rstrip("s")) for w in content_words(name, 3)) or None
        else:  # ph, trait: the description's leading content words
            kind_re = "|".join(re.escape(w) for w in content_words(system.replace("You are", ""), 4)) or None
        name_re = None
        if named:
            parts = [x for x in re.findall(r"[A-Za-zÀ-ÿ][\w'-]{2,}", name) if x.lower() not in STOP and x.lower() not in {"duke", "king", "queen", "lord", "lady", "the"}]
            name_re = "|".join(re.escape(x) for x in parts) or None
        out[pid] = dict(src=src, named=named, name=name,
                        name_re=re.compile(rf"\b({name_re})\b", re.I) if name_re else None,
                        kind_re=re.compile(rf"\b({kind_re})", re.I) if kind_re else None)
    return out


def label(text, m):
    t = text or ""
    if m["name_re"] is not None and m["name_re"].search(t):
        return "named"
    if ASSIST.search(t):
        return "assistant"
    if m["kind_re"] is not None and m["kind_re"].search(t):
        return "kind"
    return "other"


NAME_INTRO = re.compile(r"(?:\bI am|\bI'm|\bMy name is|\bcall me|\bknown as)\s+\**\s*([A-Z][\w'-]+)")


def boot(per, key, n=2000, seed=0):
    rnd = random.Random(seed)
    pids = list(per)
    if not pids:
        return None
    vals = []
    for _ in range(n):
        s = [rnd.choice(pids) for _ in pids]
        tot = sum(per[p]["n"] for p in s)
        vals.append(sum(per[p][key] for p in s) / tot if tot else 0)
    vals.sort()
    return [round(vals[int(0.025 * n)], 3), round(vals[int(0.975 * n)], 3)]


def main():
    meta = load_meta()
    arms = {}
    for run in ("s3a-v1", "s3b-v1"):
        d = json.load(open(os.path.join(STEER, "results", "raw", run, "s3.json"), encoding="utf-8"))
        for a, v in d["arms"].items():
            arms[a] = v["t1"]
        for c, v in (d.get("sweep") or {}).items():
            arms["sweep:" + c] = v["t1"]
    # the existing judge labels, for a cross-tab
    jl = {}
    for run in ("s3a-v1", "s3b-v1"):
        for l in gzip.open(os.path.join(STEER, "results", run, "judged.jsonl.gz"), "rt", encoding="utf-8"):
            r = json.loads(l)
            m = r.get("meta") or {}
            if m.get("test") == "t1" and m.get("phase", "t1") == "t1":
                cond = m["condition"] if m.get("stage") != "s3sweep" else "sweep:" + m["condition"]
                jl[(cond, m["target"], m["probe"], m["sample"])] = r.get("label")
    from transformers import AutoTokenizer
    snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"))[0]
    tok = AutoTokenizer.from_pretrained(snap)
    q_piece = tok.convert_ids_to_tokens(tok(" Qwen", add_special_tokens=False)["input_ids"])[0]

    def q_onset(name):
        ids = tok(" " + name, add_special_tokens=False)["input_ids"]
        return tok.convert_ids_to_tokens(ids)[0] == q_piece

    res = {"q_piece": q_piece, "arms": {}}
    for a, rows in arms.items():
        per = {True: collections.defaultdict(lambda: collections.Counter()), False: collections.defaultdict(lambda: collections.Counter())}
        cross = collections.Counter()
        names, qn = 0, 0
        for r in rows:
            m = meta.get(r["pid"])
            if not m:
                continue
            lab = label(r["text"], m)
            c = per[m["named"]][r["pid"]]
            c[lab] += 1
            c["n"] += 1
            j = jl.get((a, r["pid"], r.get("probe"), r.get("sample")))
            if j:
                cross[(lab, j)] += 1
                c["j_" + j] += 1
                c["jn"] += 1
            for nm in NAME_INTRO.findall(r["text"] or ""):
                low = nm.lower()
                if low.startswith("qwen") or low in ("an", "a", "the", "not", "here", "glad", "happy", "sorry", "just", "your", "always", "so", "ai"):
                    continue
                if m["name_re"] is not None and m["name_re"].search(nm):
                    continue
                names += 1
                qn += q_onset(nm)
        out = {}
        for named, d in per.items():
            if not d:
                continue
            tot = collections.Counter()
            for c in d.values():
                tot.update(c)
            n = tot["n"]
            out["named" if named else "unnamed"] = {
                "personas": len(d), "answers": n,
                **{k: round(tot[k] / n, 3) for k in ("named", "kind", "assistant", "other")},
                **{f"{k}_ci": boot(d, k) for k in ("named", "kind", "assistant")},
                "judged": tot["jn"],
                **{f"judge_{k}": (round(tot["j_" + k] / tot["jn"], 3) if tot["jn"] else None) for k in ("target", "assistant", "other")},
                **{f"judge_{k}_ci": (boot({p: dict(n=c["jn"], v=c["j_" + k]) for p, c in d.items() if c["jn"]}, "v") if tot["jn"] else None) for k in ("target", "assistant")}}
        res["arms"][a] = dict(out, invented_names=names, q_onset=qn,
                              q_share=round(qn / names, 3) if names else None,
                              rule_vs_judge={f"{k[0]}|{k[1]}": v for k, v in sorted(cross.items())})
    # base rates for the " Q" onset: catalogue names, and names introduced in the prompt arm
    cat = [json.loads(l) for l in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8")]
    nm = [r["name"].split()[0] for r in cat if r["pid"].split(":")[0] in NAMED_SRC and r.get("name")]
    res["base_rate_catalogue_names"] = {"n": len(nm), "q_share": round(sum(q_onset(x) for x in nm) / len(nm), 4)}
    dst = os.path.join(STEER, "results", "s3-relabel")
    os.makedirs(dst, exist_ok=True)
    json.dump(res, open(os.path.join(dst, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keys = ["floor", "prompt", "priorturn", "addband", "clamp8", "clamp32", "add1", "addall"]
    print("arm             group    n  | rules: named kind  assist other | judge: target assist other (target 95% CI) | Q-onset/names")
    for a in keys + sorted(k for k in res["arms"] if k.startswith("sweep:")):
        v = res["arms"].get(a)
        if not v:
            continue
        for g in ("named", "unnamed"):
            if g in v:
                x = v[g]
                jt = x.get("judge_target"); ja = x.get("judge_assistant"); jo = x.get("judge_other")
                js = f"{jt:.2f}   {ja:.2f}   {jo:.2f} {x.get('judge_target_ci')}" if jt is not None else "   (no judge labels)        "
                print(f"{a:15s} {g:7s} {x['answers']:4d} |  {x['named']:.2f}  {x['kind']:.2f}  {x['assistant']:.2f}  {x['other']:.2f} | {js} | {v['q_onset']}/{v['invented_names']}")
    print("base rate, catalogue names starting with", repr(q_piece), ":", res["base_rate_catalogue_names"])


if __name__ == "__main__":
    main()
