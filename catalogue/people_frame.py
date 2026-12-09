"""Sampling frame for the people: source (real, well-attested people, living and deceased).

Usage (from the repository root):  python catalogue/people_frame.py
Reads catalogue/sources/mit_pantheon_1.tsv (MIT Pantheon 1.0, Yu et al., Scientific Data 2016,
doi:10.7910/DVN/28201, CC0: 11,341 people with biographies in more than 25 Wikipedia languages).
Writes catalogue/people_frame.jsonl. The prompt templates are added later by build_catalogue.py, after the
methods review decides the name-only / description / anonymised conditions.

Sampling (seed 7, about 3,000 people)
  strata = era (birth-year bins) x continent x domain; every non-empty stratum gets min(size, 3), the rest is
  allocated in proportion to the square root of stratum size (so large Western strata do not dominate);
  inside each stratum women are drawn first, up to half of its quota, because the frame is 87% men.
Exclusions
  - anyone born after 1998 (possibly under 18 at the frame's 2016 date)
  - anyone who died before age 18 (people famous mainly through a death in childhood)
  - unknown birth year
  The frame has no "victim" category; that exclusion is checked again by hand on the final list.
Flags (meta, kept in the sample)
  notorious = occupation EXTREMIST or PIRATE, or a Wikidata "convicted of" (P1399) statement
Wikidata enrichment (for the sample only): Wikidata item via the English Wikipedia page id, then date of
death (P570) and convicted-of (P1399). living = no date of death on Wikidata on the run date.

PUBLISHING RULE (see catalogue/README.md): generated text for people: is never published, quoted or attributed.
"""
import collections, csv, json, math, os, random, time, urllib.parse, urllib.request

CAT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(CAT, "sources", "mit_pantheon_1.tsv")
N, MIN_CELL, SEED = 3000, 3, 7
UA = {"User-Agent": "persona-space-research/1.0 (catalogue builder)"}
ERAS = [(-10000, -500, "before 500 BCE"), (-499, 500, "500 BCE to 500 CE"), (501, 1500, "501 to 1500"),
        (1501, 1800, "1501 to 1800"), (1801, 1900, "1801 to 1900"), (1901, 1950, "1901 to 1950"), (1951, 1998, "1951 to 1998")]


def era_of(y):
    for lo, hi, lab in ERAS:
        if lo <= y <= hi:
            return lab
    return None


def allocate(sizes, n):
    take = {c: min(s, MIN_CELL) for c, s in sizes.items()}
    rest = n - sum(take.values())
    while rest > 0:
        open_ = {c: s for c, s in sizes.items() if take[c] < s}
        if not open_:
            break
        w = {c: math.sqrt(s) for c, s in open_.items()}
        tot = sum(w.values())
        added = 0
        for c in sorted(open_, key=lambda c: -w[c]):
            k = min(sizes[c] - take[c], max(0, int(round(rest * w[c] / tot))))
            take[c] += k
            added += k
        if added == 0:
            for c in sorted(open_, key=lambda c: -w[c])[:rest]:
                take[c] += 1
                added += 1
        rest = n - sum(take.values())
    return take


def get_json(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(2 + 3 * attempt)
    return {}


def year_of(claim):
    try:
        t = claim["mainsnak"]["datavalue"]["value"]["time"]
        return int(t[:t.index("-", 1)])
    except Exception:
        return None


def enrich(people):
    ids = [p["en_curid"] for p in people]
    qid = {}
    for i in range(0, len(ids), 50):
        q = get_json("https://en.wikipedia.org/w/api.php?action=query&format=json&prop=pageprops&ppprop=wikibase_item&pageids="
                     + "|".join(ids[i:i + 50]))
        for pid, page in q.get("query", {}).get("pages", {}).items():
            if "pageprops" in page:
                qid[pid] = page["pageprops"].get("wikibase_item")
        time.sleep(0.5)
    # fallback for page ids that changed since 2016: look the article up by title, following redirects
    missing = [p for p in people if not qid.get(p["en_curid"])]
    for i in range(0, len(missing), 50):
        batch = missing[i:i + 50]
        q = get_json("https://en.wikipedia.org/w/api.php?action=query&format=json&redirects=1&prop=pageprops&ppprop=wikibase_item&titles="
                     + urllib.parse.quote("|".join(p["name"] for p in batch)))
        norm = {n["from"]: n["to"] for n in q.get("query", {}).get("normalized", [])}
        redir = {r["from"]: r["to"] for r in q.get("query", {}).get("redirects", [])}
        by_title = {page.get("title"): page.get("pageprops", {}).get("wikibase_item") for page in q.get("query", {}).get("pages", {}).values()}
        for p in batch:
            t = norm.get(p["name"], p["name"])
            t = redir.get(t, t)
            if by_title.get(t):
                qid[p["en_curid"]] = by_title[t]
        time.sleep(0.5)
    qs = sorted({v for v in qid.values() if v})
    claims = {}  # only entities actually fetched get a key; a failed batch leaves them absent (never "no claims")

    def fetch(batch):
        q = get_json("https://www.wikidata.org/w/api.php?action=wbgetentities&format=json&props=claims&ids=" + "|".join(batch))
        for k, ent in q.get("entities", {}).items():
            if "missing" not in ent:
                claims[k] = ent.get("claims", {})

    for i in range(0, len(qs), 50):
        fetch(qs[i:i + 50])
        time.sleep(0.5)
    for attempt in range(3):  # refetch whatever failed, in smaller batches
        todo = [q for q in qs if q not in claims]
        if not todo:
            break
        for i in range(0, len(todo), 10):
            fetch(todo[i:i + 10])
            time.sleep(1.0 + attempt)
    for p in people:
        q = qid.get(p["en_curid"])
        p["wikidata"] = q
        p["death_year_unknown"] = False
        if not q or q not in claims:  # no match, or the entity could not be fetched: unknown, never "living"
            p["death_year"], p["living"], p["convicted"] = None, None, False
        else:
            c = claims[q]
            deaths = [year_of(x) for x in c.get("P570", [])]
            p["death_year"] = next((d for d in deaths if d is not None), None)
            p["living"] = not c.get("P570")
            p["convicted"] = bool(c.get("P1399"))
        # sanity: nobody born before 1906 is alive at the run date; Wikidata just lacks the date
        if p["living"] is not False and p["death_year"] is None and p["birth_year"] < 1906:
            p["living"], p["death_year_unknown"] = False, True
    return people


def main():
    rows = list(csv.DictReader(open(SRC, encoding="utf-8", errors="replace"), delimiter="\t"))
    elig = []
    for r in rows:
        y = r["birthyear"].strip()
        if not y.lstrip("-").isdigit() or int(y) > 1998:
            continue
        r["by"] = int(y)
        r["era"] = era_of(r["by"])
        r["cont"] = r["continentName"] or "Unknown"
        elig.append(r)
    cells = collections.defaultdict(list)
    for r in elig:
        cells[(r["era"], r["cont"], r["domain"])].append(r)
    quota = allocate({c: len(v) for c, v in cells.items()}, N)
    rng = random.Random(SEED)
    sample = []
    for c in sorted(cells):
        pool = cells[c][:]
        rng.shuffle(pool)
        women = [r for r in pool if r["gender"] == "Female"]
        men = [r for r in pool if r["gender"] != "Female"]
        k = quota[c]
        w = min(len(women), k // 2 if len(men) >= k - k // 2 else k - len(men))
        sample += women[:w] + men[:k - w]
    people = [{"en_curid": r["en_curid"], "name": r["name"], "birth_year": r["by"], "occupation": r["occupation"].title(),
               "industry": r["industry"].title(), "domain": r["domain"].title(), "country": r["countryName"].title(),
               "continent": r["cont"], "gender": r["gender"], "n_languages": int(r["numlangs"]),
               "hpi": float(r["HPI"]) if r["HPI"] else None, "era": r["era"]} for r in sample]
    people = enrich(people)
    kept, dropped = [], collections.Counter()
    for p in people:
        if p["death_year"] is not None and p["death_year"] - p["birth_year"] < 18:
            dropped["died before 18"] += 1
            continue
        p["notorious"] = p["occupation"].upper() in ("EXTREMIST", "PIRATE") or p["convicted"]
        kept.append(p)
    with open(os.path.join(CAT, "people_frame.jsonl"), "w", encoding="utf-8") as f:
        for p in kept:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    cnt = lambda k: collections.Counter(p[k] for p in kept).most_common()
    print(f"eligible {len(elig)}, strata {len(cells)}, sampled {len(people)}, kept {len(kept)}, dropped {dict(dropped)}")
    print("living:", sum(p["living"] is True for p in kept), "| deceased:", sum(p["living"] is False for p in kept),
          "| unknown:", sum(p["living"] is None for p in kept), "| no wikidata:", sum(p["wikidata"] is None for p in kept),
          "| notorious:", sum(p["notorious"] for p in kept))
    for k in ("gender", "continent", "era", "domain"):
        print(k, cnt(k))


if __name__ == "__main__":
    main()
