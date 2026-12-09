"""Census of deities, demons and other supernatural persons from Wikidata.

Queries the public Wikidata Query Service (SPARQL) for items that are an
instance of a class or of any of its subclasses, then writes census.csv.

Class QIDs are resolved through the wbsearchentities API, with a fallback to
hand-checked QIDs if the API is rate limited.
"""

import csv
import json
import sys
import time

import requests

UA = "persona-space-research/0.1 (research script)"
HEADERS = {"User-Agent": UA, "Accept": "application/sparql-results+json"}
SEARCH_API = "https://www.wikidata.org/w/api.php"
SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"

# (search term, fallback QID, short class name used in the CSV)
CLASS_TERMS = [
    ("deity", "Q178885", "deity"),
    ("god", "Q190", "god"),
    ("goddess", "Q205985", "goddess"),
    ("demon", "Q177413", "demon"),
    ("angel", "Q235113", "angel"),
    ("spirit", "Q193291", "spirit"),
    ("jinn", "Q3465", "jinn"),
    ("orisha", "Q290460", "orisha"),
    ("loa", "Q752920", "loa"),
    ("kami", "Q524158", "kami"),
    ("yōkai", "Q503186", "yokai"),
    ("nature spirit", "Q11879837", "nature spirit"),
    ("nature deity", "Q13405593", "nature deity"),
    ("trickster", "Q902180", "trickster"),
    ("supernatural being", "Q28855038", "supernatural being"),
    ("daemon", "Q1157625", "daemon"),
    ("demigod", "Q466470", "demigod"),
    ("ghost", "Q45529", "ghost"),
    ("culture hero", "Q977690", "culture hero"),
    ("elemental", "Q1786347", "elemental"),
]

JUNK = ("album", "song", "film", "video game", "family name", "given name",
        "band", "painting", "novel", "television", "musical", "progamer",
        "genus", "species", "river", "hamlet", "village", "moth", "protein",
        "library", "company", "footballer", "politician", "journalist")


def api_get(params, tries=2):
    """GET against the search API with backoff; return parsed JSON or None."""
    for attempt in range(tries):
        try:
            r = requests.get(
                SEARCH_API, params=params, headers={"User-Agent": UA}, timeout=30
            )
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * attempt)
    return None


def search_class(term, fallback_qid):
    """Return (qid, label, description) for the best class-like match.

    Only accepts an exact-label hit whose description is class-like and not an
    obvious work/taxon/place; otherwise uses the hand-verified fallback QID.
    """
    data = api_get({
        "action": "wbsearchentities",
        "search": term,
        "language": "en",
        "uselang": "en",
        "format": "json",
        "limit": 10,
    })
    if data:
        for hit in data.get("search", []):
            desc = (hit.get("description") or "").lower()
            label = (hit.get("label") or "").lower()
            if label != term.lower() or any(j in desc for j in JUNK):
                continue
            if any(w in desc for w in (
                "deity", "god", "spirit", "being", "mytholog", "demon",
                "angel", "supernatural", "creature", "divine", "religio",
                "folklor", "class", "archetype", "hero", "character",
            )):
                return hit["id"], hit.get("label"), hit.get("description")
    return fallback_qid, term, "verified QID (search gave no clean match)"


def sparql(query, tries=3):
    """Run a SPARQL query; retry on timeouts/5xx/429. Return rows or None."""
    for attempt in range(tries):
        try:
            r = requests.post(
                SPARQL_ENDPOINT,
                data={"query": query},
                headers={
                    **HEADERS,
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                timeout=180,
            )
            if r.status_code == 200:
                return r.json()["results"]["bindings"]
            print(f"  HTTP {r.status_code} (attempt {attempt + 1})", file=sys.stderr)
        except (requests.RequestException, json.JSONDecodeError) as exc:
            print(f"  error: {exc} (attempt {attempt + 1})", file=sys.stderr)
        time.sleep(5 * (attempt + 1))
    return None


def build_query(qid, grouped=True):
    """SPARQL for one class: instance-of or any subclass, English labels."""
    where = f"""
  ?item wdt:P31/wdt:P279* wd:{qid} .
  ?item wikibase:sitelinks ?sitelinks .
  ?item rdfs:label ?itemLabel . FILTER(lang(?itemLabel) = "en")
  OPTIONAL {{ ?item schema:description ?itemDescription . FILTER(lang(?itemDescription) = "en") }}
  OPTIONAL {{ ?item wdt:P140 ?rel . ?rel rdfs:label ?relLabel . FILTER(lang(?relLabel) = "en") }}
  OPTIONAL {{ ?item wdt:P361 ?rel2 . ?rel2 rdfs:label ?relLabel . FILTER(lang(?relLabel) = "en") }}
  OPTIONAL {{ ?item wdt:P1080 ?rel3 . ?rel3 rdfs:label ?relLabel . FILTER(lang(?relLabel) = "en") }}
  OPTIONAL {{ ?item wdt:P21 ?g . ?g rdfs:label ?genderLabel . FILTER(lang(?genderLabel) = "en") }}
"""
    if grouped:
        return (
            "SELECT ?item ?itemLabel ?itemDescription ?sitelinks "
            "(GROUP_CONCAT(DISTINCT ?relLabel; separator=\"; \") AS ?religion) "
            "(SAMPLE(?genderLabel) AS ?gender) WHERE {"
            + where
            + "} GROUP BY ?item ?itemLabel ?itemDescription ?sitelinks"
        )
    return (
        "SELECT ?item ?itemLabel ?itemDescription ?sitelinks ?relLabel ?genderLabel WHERE {"
        + where
        + "}"
    )


def val(binding, key):
    b = binding.get(key)
    return b["value"] if b else ""


def collect(class_name, qid, rows, store):
    """Merge query rows for one class into the store keyed by QID."""
    for b in rows:
        uri = val(b, "item")
        if not uri:
            continue
        qid_item = uri.rsplit("/", 1)[-1]
        label = val(b, "itemLabel")
        if not label:
            continue
        entry = store.setdefault(qid_item, {
            "qid": qid_item,
            "label": label,
            "description": "",
            "classes": [],
            "religion": [],
            "gender": "",
            "sitelinks": 0,
        })
        if not entry["description"]:
            entry["description"] = val(b, "itemDescription")
        if class_name not in entry["classes"]:
            entry["classes"].append(class_name)
        religion = val(b, "religion") or val(b, "relLabel")
        for part in religion.split("; "):
            part = part.strip()
            if part and part not in entry["religion"]:
                entry["religion"].append(part)
        gender = val(b, "gender") or val(b, "genderLabel")
        if gender and not entry["gender"]:
            entry["gender"] = gender
        try:
            entry["sitelinks"] = max(entry["sitelinks"], int(val(b, "sitelinks") or 0))
        except ValueError:
            pass


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    store = {}
    per_class = {}

    print("Resolving class QIDs...", file=sys.stderr)
    resolved = []
    for term, fallback, name in CLASS_TERMS:
        if only and term != only:
            continue
        qid, label, desc = search_class(term, fallback)
        resolved.append((name, qid, label, desc))
        print(f"  {name}: {qid} ({label}) - {desc}", file=sys.stderr)

    for name, qid, label, desc in resolved:
        print(f"Querying {name} ({qid})...", file=sys.stderr)
        rows = sparql(build_query(qid, grouped=True))
        grouped = True
        if rows is None:
            print("  grouped query failed; retrying ungrouped", file=sys.stderr)
            rows = sparql(build_query(qid, grouped=False))
            grouped = False
        if rows is None:
            print(f"  FAILED: {name}", file=sys.stderr)
            per_class[name] = None
            continue
        collect(name, qid, rows, store)
        per_class[name] = len(rows)
        print(f"  {len(rows)} rows", file=sys.stderr)
        time.sleep(1)

    for entry in store.values():
        entry["matched_class"] = "; ".join(entry["classes"])
        entry["religion"] = "; ".join(entry["religion"])

    out = sorted(store.values(), key=lambda e: (-e["sitelinks"], e["label"]))
    with open("census.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["qid", "label", "description", "matched_class",
                         "religion", "gender", "sitelinks"])
        for e in out:
            writer.writerow([e["qid"], e["label"], e["description"],
                             e["matched_class"], e["religion"],
                             e["gender"], e["sitelinks"]])

    for name, count in per_class.items():
        print(f"  class {name}: {count} rows", file=sys.stderr)
    print(f"Wrote {len(out)} unique items to census.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
