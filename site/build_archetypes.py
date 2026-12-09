"""Chapter 9, the archetype census (pilot) -> public/data/archetypes.json.

Canonical source: the map producer's analysis/r2-prompt-atlas/poles_site.json (the five poles that recur across 17
ICA settings on the 9B prompt-side map, each source's mean removed; names given afterwards, in neutral words). The
earlier count of ten (one setting) is withdrawn. Members are the file's top members per source, unpicked, after one
fixed rule for malformed names. Real people appear only as members, as the model's placements.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "analysis", "r2-prompt-atlas", "poles_site.json")
OUT = os.path.join(HERE, "public", "data", "archetypes.json")

N_SETTINGS = 17          # ICA at 4 to 20 components
# the file's own gloss wins; these are the presenter's neutral glosses for poles the file has none for
GLOSS = {"the cosmic void": "vast, impersonal, beyond a self", "the analyst": "precise, technical",
         "the vulnerable or melancholic": "fragile, wistful", "the innocent": "childlike, unworldly",
         "the showman": "loud comic bravado"}
MARKUP = set("[]/<>{}")
SOURCES = [("role", "roles"), ("pan", "gods"), ("fic", "fiction"), ("people", "real people"), ("self", "invented")]
PER_SOURCE = 3


def malformed(name):
    """The one fixed filter: no letters at all, or markup characters. Nothing else is filtered."""
    return not any(ch.isalpha() for ch in name) or any(ch in MARKUP for ch in name)


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    poles, n_malformed = [], 0
    for p in sorted(d["poles"], key=lambda q: q["rank"]):
        tm = p["top_members"]
        members = []
        for key, label in SOURCES:
            rows = tm.get(key) or []
            n_malformed += sum(1 for r in rows if malformed(r["name"]))
            keep = [dict(pid=r["pid"], name=r["name"]) for r in rows if not malformed(r["name"])][:PER_SOURCE]
            if keep:
                members.append(dict(source=label, names=[k["name"] for k in keep], pids=[k["pid"] for k in keep]))
        name = p["reader_name"]
        poles.append(dict(name=name[:1].upper() + name[1:], gloss=p.get("gloss") or GLOSS.get(name), settings=p["n_settings"],
                          ns=p["settings"], members=members))
    out = dict(title=d.get("title"), method=d.get("method"), framing=d.get("framing"), naming=d.get("naming"),
               n_personas=12466, n_settings=N_SETTINGS, n_malformed=n_malformed,
               verdict=dict(text="no stable islands at this resolution"), poles=poles,
               source="analysis/r2-prompt-atlas/poles_site.json (commit 2f95c1f)")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(f"archetypes.json  {len(poles)} poles from poles_site.json; malformed dropped {n_malformed}")


if __name__ == "__main__":
    main()
