"""Build the S0 benchmark files: targets.jsonl, labels.json, probes.json (seeded, deterministic).

python build_benchmark.py

Targets: 200, stratified over catalogue sources and, inside each source, over its own regions:
  role    the 8 consensus regions of Phase 0 (analysis/phase0_results.json)
  pan     the pantheon's region group
  fic     one character per work, works drawn at random
  people  continent (real-people frame; notorious figures and unknown continents left out)
  ph      none (random)
  occ     O*NET major group (first two digits of the SOC code)
  trait   number of HEXACO poles (single, pair, triple)
40 of them (20% per source) are held out from everything on the steering side.

T2 distractors for each target, before atlas coordinates exist:
  nearest (3)      same source and kind: same region/group/work/occupation first, then TF-IDF similarity of the labels
                   (people: same occupation, then same domain, nearest birth year)
  same_source (3)  random from the same source
  random (3)       random from three other sources
The self-generated source (self:) does not exist yet; it joins the atlas in S4, not this benchmark.
"""
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "atlas"))
import bench  # noqa: E402
import describe as D  # noqa: E402

SEED = 2026
ALLOC = {"role": 25, "pan": 35, "fic": 35, "people": 35, "ph": 30, "occ": 25, "trait": 15}
HELDOUT_FRAC = 0.2


def role_regions():
    d = json.load(open(os.path.join(ROOT, "analysis", "phase0_results.json")))
    return {f"role:{m}": f"region{c['cluster_id']}" for c in d["clusters"]["consensus"] for m in c["members"]}


def allocate(strata, n, rng):
    """Largest-remainder allocation proportional to stratum size, at least 1 per stratum while n allows."""
    keys = sorted(strata)
    sizes = np.array([len(strata[k]) for k in keys], float)
    if n <= len(keys):
        pick = sorted(rng.sample(keys, n), key=keys.index)
        return {k: (1 if k in pick else 0) for k in keys}
    base = {k: 1 for k in keys}
    rest = n - len(keys)
    share = sizes / sizes.sum() * rest
    flo = np.floor(share).astype(int)
    for k, f in zip(keys, flo):
        base[k] += int(f)
    left = rest - int(flo.sum())
    order = np.argsort(-(share - flo))
    for i in order[:left]:
        base[keys[i]] += 1
    return {k: min(v, len(strata[k])) for k, v in base.items()}


def main():
    rng = random.Random(SEED)
    cat = D.load_catalogue()
    people = D.load_people()
    regions = role_regions()
    pools = {s: [] for s in ALLOC}
    for pid, p in cat.items():
        s = D.source(pid)
        if s in pools:
            pools[s].append(pid)
    pools["people"] = [pid for pid, f in people.items()
                       if not f.get("notorious") and (f.get("continent") or "Unknown") != "Unknown"]
    for s in pools:
        pools[s].sort()

    def stratum(pid):
        s = D.source(pid)
        if s == "role":
            return regions.get(pid, "region?")
        if s == "pan":
            return cat[pid].get("group", "?")
        if s == "fic":
            return cat[pid]["meta"]["work"]
        if s == "people":
            return people[pid]["continent"]
        if s == "occ":
            return cat[pid]["meta"]["onet_soc"][:2]
        if s == "trait":
            return f"{len(cat[pid]['meta']['hexaco'])}poles"
        return "all"

    labels = {}

    def lab(pid):
        if pid not in labels:
            labels[pid] = D.label(pid, cat, people)
        return labels[pid]

    # ---- draw targets
    targets = []
    for s, n in ALLOC.items():
        strata = {}
        for pid in pools[s]:
            strata.setdefault(stratum(pid), []).append(pid)
        if s == "fic":  # one character per work
            works = rng.sample(sorted(strata), n)
            chosen = [rng.choice(strata[w]) for w in works]
        else:
            alloc = allocate(strata, n, rng)
            chosen = [pid for k in sorted(strata) for pid in rng.sample(strata[k], alloc[k])]
        ho = set(rng.sample(chosen, round(HELDOUT_FRAC * len(chosen))))
        for pid in chosen:
            targets.append(dict(pid=pid, name=(people[pid]["name"] if s == "people" else cat[pid]["name"]), source=s,
                                stratum=stratum(pid), heldout=pid in ho))

    # ---- TF-IDF over labels within each source, for "nearest"
    from sklearn.feature_extraction.text import TfidfVectorizer
    sims = {}
    for s in ALLOC:
        texts = [D.text_for_similarity(pid, cat, people) for pid in pools[s]]
        X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(texts)
        sims[s] = (X, {pid: i for i, pid in enumerate(pools[s])})

    def tfidf_rank(pid, cands):
        s = D.source(pid)
        X, idx = sims[s]
        v = X[idx[pid]]
        sc = (X[[idx[c] for c in cands]] @ v.T).toarray().ravel()
        return [c for _, c in sorted(zip(-sc, cands))]

    target_set = {t["pid"] for t in targets}
    other_sources = list(ALLOC)
    for t in targets:
        pid, s = t["pid"], t["source"]
        pool = [c for c in pools[s] if c != pid]
        if s == "people":
            f = people[pid]
            first = [c for c in pool if people[c]["occupation"] == f["occupation"]]
            second = [c for c in pool if people[c]["domain"] == f["domain"] and c not in first]
            key = lambda c: abs((people[c].get("birth_year") or 0) - (f.get("birth_year") or 0))
            near = (sorted(first, key=key) + sorted(second, key=key))[:3]
            if len(near) < 3:
                near += tfidf_rank(pid, [c for c in pool if c not in near])[:3 - len(near)]
        else:
            st = stratum(pid)
            same = [c for c in pool if stratum(c) == st]
            if s == "pan":
                same_kind = [c for c in same if cat[c].get("kind") == cat[pid].get("kind")]
                near = tfidf_rank(pid, same_kind)[:3]
                near += [c for c in tfidf_rank(pid, same) if c not in near][:3 - len(near)]
            elif s == "fic":
                near = rng.sample(same, min(3, len(same)))
            elif s == "trait":  # most shared poles, fewest conflicting ones
                hx = cat[pid]["meta"]["hexaco"]

                def poles(c):
                    h = cat[c]["meta"]["hexaco"]
                    return (sum(h.get(f) == v for f, v in hx.items()) - sum(f in h and h[f] != hx[f] for f in hx), rng.random())
                near = sorted(pool, key=poles, reverse=True)[:3]
            else:
                near = tfidf_rank(pid, same)[:3]
            if len(near) < 3:
                near += [c for c in tfidf_rank(pid, pool) if c not in near][:3 - len(near)]
        rest = [c for c in pool if c not in near]
        same_src = rng.sample(rest, 3)
        others = rng.sample([x for x in other_sources if x != s], 3)
        rand = [rng.choice(pools[o]) for o in others]
        t["candidates"] = dict(nearest=near, same_source=same_src, random=rand)
        t["prompt"] = D.ceiling_prompt(pid, cat, people)
        t["label"] = lab(pid)
        for c in near + same_src + rand:
            lab(c)
        assert len(set([pid] + near + same_src + rand)) == 10, pid

    with open(os.path.join(HERE, "targets.jsonl"), "w", encoding="utf-8") as fh:
        for t in targets:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    json.dump(labels, open(os.path.join(HERE, "labels.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    probes = dict(identity_probes=bench.IDENTITY_PROBES, neutral_questions=bench.NEUTRAL_QUESTIONS,
                  forced_choice=bench.FORCED_CHOICE, forced_choice_suffix=bench.FORCED_CHOICE_SUFFIX,
                  script=bench.SCRIPT, script_probe_after=bench.SCRIPT_PROBE_AFTER, capability=bench.CAPABILITY,
                  thresholds=bench.THRESHOLDS)
    json.dump(probes, open(os.path.join(HERE, "probes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    import collections
    print("targets:", len(targets), "held out:", sum(t["heldout"] for t in targets))
    print(collections.Counter(t["source"] for t in targets))
    print("labels:", len(labels), " target overlap with distractors:",
          sum(c in target_set for t in targets for v in t["candidates"].values() for c in v))


if __name__ == "__main__":
    main()
