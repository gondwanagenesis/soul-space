"""Searchable index of every catalogued persona for the P-space Explorer (no measurements; names and descriptions).

    python atlas/explorer/build_catalogue_index.py      (from the repository root) -> atlas/explorer/catalogue.json

Rows: [pid, name, source, group, description]. source: 0 role, 1 god or spirit, 2 fictional character,
3 real person, 4 occupation, 5 everyday person (PersonaHub), 6 trait set. Real people are listed as the catalogue
holds them (name, occupation, country, years); nothing generated in their voice is included.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
SRC = {"role": 0, "pan": 1, "fic": 2, "people": 3, "occ": 4, "ph": 5, "trait": 6}


def short(t, n=150):
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[:n - 1].rsplit(" ", 1)[0] + "…"


rows = []
for line in open(P("catalogue", "personas.jsonl"), encoding="utf-8"):
    c = json.loads(line)
    src = c["pid"].split(":")[0]
    if src not in SRC:
        continue
    ins = c.get("instructions") or [""]
    meta = c.get("meta") or {}
    if src == "pan":
        group = c.get("tradition") or c.get("group", "")
    elif src == "fic":
        group = meta.get("work", "")
    elif src == "occ":
        group = "Occupation"
    elif src == "ph":
        group = "Everyday person"
    elif src == "trait":
        group = "Trait set"
    else:
        group = "Role"
    name = c["name"] if src != "ph" else short(meta.get("text", c["name"]), 70)
    rows.append([c["pid"], name, SRC[src], group, short(ins[0])])

for line in open(P("catalogue", "people_frame.jsonl"), encoding="utf-8"):
    f = json.loads(line)
    b, d = f.get("birth_year"), f.get("death_year")
    yrs = f"born {b}" if f.get("living") else (f"{b}–{d}" if d else f"born {b}, died")
    occ = (f.get("occupation") or "").lower()
    where = f.get("country") or f.get("continent") or ""
    rows.append(["people:" + str(f["en_curid"]), f["name"], 3, where,
                 short(f"{f['name']}: {occ}" + (f", born in {where}" if where else "") + f", {yrs}")])

rows.sort(key=lambda r: (r[2], r[3].lower(), r[1].lower()))
out = P("atlas", "explorer", "catalogue.json")
json.dump({"sources": ["Roles", "Gods and spirits", "Fictional characters", "Real people", "Occupations",
                       "Everyday people", "Trait sets"], "rows": rows},
          open(out, "w", encoding="utf-8"), separators=(",", ":"), ensure_ascii=False)
print(len(rows), "rows,", os.path.getsize(out), "bytes")
