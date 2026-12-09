"""Adds producers' flags to the map files (run after build_map.py; idempotent).

1. Fiction that portrays a real person (catalogue/fiction_real_people.json, the steering side's hand-checked list):
   these cards lose their prompt and gain meta.real_person, and points.json lists them in `realfic`. The site then
   shows them like real people: position and neighbours only.
2. The map producer's flags, from ../analysis/r2-prompt-atlas/site_map_9b.json when it exists: knownness of named
   figures and reply-side reliability, plus validity.json.
Writes only under public/data/.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "public", "data")
SRC = os.path.join(HERE, "..", "analysis", "r2-prompt-atlas", "site_map_9b.json")
REALFIC = os.path.join(HERE, "..", "catalogue", "fiction_real_people.json")
PTS = os.path.join(DATA, "points.json")


def realfic(pts):
    rf = json.load(open(REALFIC, encoding="utf-8"))
    who = {e["pid"]: e.get("real_person") for e in rf["entries"] if e["pid"] in set(rf["pids"])}
    row = {p: i for i, p in enumerate(pts["ids"])}
    idx = sorted(row[p] for p in who if p in row)
    for f in glob.glob(os.path.join(DATA, "cards", "*.json")):
        shard = json.load(open(f, encoding="utf-8"))
        changed = False
        for k, c in shard.items():
            if c["pid"] in who:
                c.pop("prompt", None)
                c.setdefault("meta", {})["real_person"] = who[c["pid"]]
                changed = True
        if changed:
            json.dump(shard, open(f, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    pts["realfic"] = idx
    print(f"enrich: {len(idx)} fiction portrayals of real people shown like people (of {len(who)} listed)")


def flags(pts):
    if not os.path.exists(SRC):
        print("enrich: no site_map_9b.json yet; knownness flags not added")
        return
    ex = json.load(open(SRC, encoding="utf-8"))
    by = {p["pid"]: p for p in ex["personas"]}
    known, rel = [], []
    for pid in pts["ids"]:
        p = by.get(pid, {})
        k = p.get("known")
        known.append(-1 if k is None else int(bool(k)))
        r = p.get("reliability_reply")
        rel.append(None if r is None else round(float(r), 3))
    pts["known"], pts["rel_reply"] = known, rel
    # the producer's neighbour lists are canonical (ours agree at about 96%); the default keeps ours
    import numpy as np
    nnp = os.path.join(DATA, "nn.u16")
    NN = np.fromfile(nnp, dtype="<u2").reshape(len(pts["ids"]), -1)
    row = {p: i for i, p in enumerate(pts["ids"])}
    for p in ex["personas"]:
        if p["pid"] in row and all(q in row for q in p["nn"][:NN.shape[1]]):
            NN[row[p["pid"]]] = [row[q] for q in p["nn"][:NN.shape[1]]]
    NN.astype("<u2").tofile(nnp)
    pts["nn_source"] = "analysis/r2-prompt-atlas/site_map_9b.json"
    pts["flags_source"] = "analysis/r2-prompt-atlas/site_map_9b.json"
    val = dict(framing=ex.get("framing"), validity=ex.get("validity"), readout=ex.get("readout"), title=ex.get("title"))
    json.dump(val, open(os.path.join(DATA, "validity.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"enrich: known {known.count(1)}, not known {known.count(0)}, reply reliability for {sum(r is not None for r in rel)}")


def distinct_gods(pts):
    """Gods named more than once are kept and grouped by the steering side (catalogue/sets.json "pan_unique"):
    the legend counts distinct figures, every row is still drawn."""
    sets = json.load(open(os.path.join(HERE, "..", "catalogue", "sets.json"), encoding="utf-8"))
    if "pan_unique" in sets:
        for s in pts["sources"]:
            if s["key"] == "pan":
                s["distinct"] = len(set(sets["pan_unique"]))
                print(f"enrich: gods {s['count']} rows, {s['distinct']} distinct figures")


def main():
    pts = json.load(open(PTS, encoding="utf-8"))
    distinct_gods(pts)
    realfic(pts)
    flags(pts)
    json.dump(pts, open(PTS, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
