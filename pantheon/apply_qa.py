"""Fold the quality-workflow results into the pantheon catalogue.

Reads pantheon.jsonl (rid = line index, as used by prep_quality.py), qa/sample_verification.json,
qa/gapfill.json and qa/source_check.csv. Writes pantheon.jsonl (v2) after keeping a copy as
pantheon_v1.jsonl, and prints a summary.
"""
import csv, json, os, re, shutil, unicodedata
from collections import Counter, defaultdict


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"^(the|saint|st\.?|lord|lady|archangel|king|queen)\s+", "", s.strip())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


if not os.path.exists("pantheon_v1.jsonl"):
    shutil.copy("pantheon.jsonl", "pantheon_v1.jsonl")
recs = [json.loads(l) for l in open("pantheon_v1.jsonl", encoding="utf-8") if l.strip()]
for i, r in enumerate(recs):
    r["rid"] = i
    r["added_by"] = r.get("added_by") or "regional-sweep"

# 1. link-check results
for row in csv.DictReader(open("qa/source_check.csv", encoding="utf-8")):
    r = recs[int(row["rid"])]
    r["source_status"] = row["status"]
    r["source_names_figure"] = row["name_on_page"] == "True"

# 2. sampled-record verification
FIXES = {  # unambiguous fixes stated by the fact-checker and upheld by skeptics
    "Holy Spirit": {"kind": "deity"},
    "Illuyanka": {"drop_domain": "storms"},
    "Kukulkan": {"drop_domain": "feathered serpent"},
    "Hannahannah": {"drop_domain": "healing"},
    "Horagalles": {"drop_domain": "war"},
    "Doctor John": {"kind": "other", "note": "historical person (19th-century New Orleans Voodoo practitioner), not a spirit"},
}
ver = json.load(open("qa/sample_verification.json", encoding="utf-8"))
applied = []
for v in ver:
    r = recs[v["rid"]]
    errs = v.get("confirmed_errors") or []
    r["qa"] = {
        "sampled": True,
        "exists_in_tradition": v["exists_in_tradition"],
        "traits_verdict": v["traits"],
        "source_supports": v["source_supports"],
        "confirmed_errors": errs,
        "evidence_url": v.get("evidence_url"),
    }
    fx = FIXES.get(r["name"]) if errs else None
    if fx:
        if "kind" in fx:
            r["kind"] = fx["kind"]
        if "drop_domain" in fx:
            r["domains"] = [d for d in r.get("domains") or [] if d.lower() != fx["drop_domain"]]
        if "note" in fx:
            r["qa"]["note"] = fx["note"]
        r["qa"]["fixed"] = fx
        applied.append(r["name"])

# 3. gap-fill records (spot-checked); skip any that duplicate an existing name in the same tradition
have = {(norm(r["name"]), norm(r.get("tradition", ""))) for r in recs}
added, skipped = [], []
for f in json.load(open("qa/gapfill.json", encoding="utf-8")):
    for k in f["kept"]:
        key = (norm(k["name"]), norm(k.get("tradition", "")))
        if key in have:
            skipped.append(k["name"])
            continue
        have.add(key)
        k = dict(k)
        k["group"] = f["group"]
        k["added_by"] = "gap-fill"
        k["key"] = norm(k["name"])
        k["qa"] = {"sampled": False, "spot_checked": True}
        added.append(k)
allr = recs + added

# 4. re-link to the Wikidata census
census = list(csv.DictReader(open(os.path.join("census", "census.csv"), encoding="utf-8")))
by_label = defaultdict(list)
for c in census:
    by_label[norm(c.get("label", ""))].append(c)
for r in allr:
    cands = by_label.get(norm(r["name"]), [])
    if not cands:
        for a in r.get("alt_names") or []:
            cands = by_label.get(norm(a), [])
            if cands:
                break
    top = max(cands, key=lambda c: int(c.get("sitelinks") or 0)) if cands else None
    r["qid"] = top["qid"] if top else None
    r["sitelinks"] = int(top["sitelinks"]) if top else None
    r.pop("rid", None)

with open("pantheon.jsonl", "w", encoding="utf-8") as fh:
    for r in sorted(allr, key=lambda x: (x["group"], x.get("tradition", ""), x["name"])):
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

print("records v1:", len(recs), "| gap-fill added:", len(added), "| gap-fill skipped as duplicates:", len(skipped), skipped[:8])
print("total v2:", len(allr), "| linked to Wikidata:", sum(1 for r in allr if r["qid"]))
print("fixes applied:", applied)
print("groups:", dict(Counter(r["group"] for r in allr)))
print("traditions:", len({r.get('tradition') for r in allr}), "| kinds:", dict(Counter(r["kind"] for r in allr).most_common(8)))
