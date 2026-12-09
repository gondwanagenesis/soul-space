"""Merge the regional pantheon sweeps, dedupe, and link each figure to the Wikidata census.

Usage: python merge_pantheon.py   (run inside pantheon/)
Writes: pantheon.jsonl, gaps_from_census.csv, merge_report.md
"""
import csv, glob, json, os, re, unicodedata
from collections import Counter, defaultdict

GROUPS = ["abrahamic", "south_asia", "east_asia", "africa_diaspora", "near_east_med",
          "europe", "americas_oceania", "modern_esoteric"]
KINDS = {"god", "goddess", "deity", "supreme being", "angel", "demon", "spirit", "ancestor",
         "orisha", "lwa", "kami", "trickster", "monster", "saint", "other", "fiction"}
DISP = {"benevolent", "malevolent", "ambivalent", "varies"}


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"^(the|saint|st\.?|lord|lady|archangel|king|queen)\s+", "", s.strip())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


rows = []
for g in GROUPS:
    path = os.path.join(g, "entities.jsonl")
    for i, line in enumerate(open(path, encoding="utf-8")):
        if not line.strip():
            continue
        d = json.loads(line)
        d["group"] = g
        d["kind"] = (d.get("kind") or "other").strip().lower()
        if d["kind"] not in KINDS:
            d["kind_raw"] = d["kind"]
            d["kind"] = "other"
        d["disposition"] = (d.get("disposition") or "varies").strip().lower()
        if d["disposition"] not in DISP:
            d["disposition"] = "varies"
        d["key"] = norm(d["name"])
        rows.append(d)

# dedupe on (name key, tradition key); keep the record with more traits from source, then more domains
best = {}
dupes = 0
for d in rows:
    k = (d["key"], norm(d.get("tradition", "")))
    if k in best:
        dupes += 1
        old = best[k]
        score = lambda r: ((r.get("traits_basis") == "source"), len(r.get("domains") or []))
        if score(d) > score(old):
            d["alt_names"] = sorted(set(d.get("alt_names") or []) | set(old.get("alt_names") or []))
            best[k] = d
    else:
        best[k] = d
merged = list(best.values())

# link to the census by English label (and alt names)
census = list(csv.DictReader(open(os.path.join("census", "census.csv"), encoding="utf-8")))
by_label = defaultdict(list)
for r in census:
    by_label[norm(r.get("label", ""))].append(r)
linked = 0
for d in merged:
    cands = by_label.get(d["key"], [])
    if not cands:
        for a in d.get("alt_names") or []:
            cands = by_label.get(norm(a), [])
            if cands:
                break
    if cands:
        top = max(cands, key=lambda r: int(r.get("sitelinks") or 0))
        d["qid"] = top["qid"]
        d["sitelinks"] = int(top.get("sitelinks") or 0)
        linked += 1
    else:
        d["qid"] = None
        d["sitelinks"] = None

with open("pantheon.jsonl", "w", encoding="utf-8") as f:
    for d in sorted(merged, key=lambda r: (r["group"], r["tradition"], r["name"])):
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

# gaps: well-known census figures (by sitelinks) that no curated record links to
have = {d["qid"] for d in merged if d["qid"]}
have_keys = {d["key"] for d in merged} | {norm(a) for d in merged for a in (d.get("alt_names") or [])}
gaps = [r for r in census if r["qid"] not in have and norm(r.get("label", "")) not in have_keys]
gaps.sort(key=lambda r: -int(r.get("sitelinks") or 0))
with open("gaps_from_census.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(census[0].keys()))
    w.writeheader()
    for r in gaps[:600]:
        w.writerow(r)

g_counts = Counter(d["group"] for d in merged)
k_counts = Counter(d["kind"] for d in merged)
disp_counts = Counter(d["disposition"] for d in merged)
src = Counter((d["group"], d.get("traits_basis")) for d in merged)
urls = {d.get("source_url") for d in merged if (d.get("source_url") or "").startswith("http")}
with open("merge_report.md", "w", encoding="utf-8") as f:
    f.write("# Pantheon merge report\n\n")
    f.write(f"- Records read: {len(rows)}; duplicates removed: {dupes}; merged figures: {len(merged)}\n")
    f.write(f"- Linked to a Wikidata census item: {linked} ({linked / len(merged):.0%})\n")
    f.write(f"- Census items with no curated record: {len(gaps)} (top 600 by sitelinks in gaps_from_census.csv)\n")
    f.write(f"- Unique source URLs: {len(urls)}\n\n")
    f.write("| group | figures | traits from an opened source |\n|---|---|---|\n")
    for g in GROUPS:
        f.write(f"| {g} | {g_counts[g]} | {src[(g, 'source')]} |\n")
    f.write("\n| kind | n |\n|---|---|\n" + "".join(f"| {k} | {n} |\n" for k, n in k_counts.most_common()))
    f.write("\n| disposition | n |\n|---|---|\n" + "".join(f"| {k} | {n} |\n" for k, n in disp_counts.most_common()))
    f.write("\n## Top 40 census gaps (by Wikipedia sitelinks)\n\n")
    for r in gaps[:40]:
        f.write(f"- {r.get('label')} ({r.get('sitelinks')} sitelinks): {r.get('description', '')[:90]}\n")
print(open("merge_report.md", encoding="utf-8").read())
