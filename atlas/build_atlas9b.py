"""Page data for the 9B atlas plate, from the atlas side's committed S4 results (no recomputation).

    python atlas/build_atlas9b.py          (from the repository root)  -> atlas/atlas9b-data.json

Inputs: analysis/s4-atlas/coords_core.csv (first 10 coordinates and reliability per persona),
analysis/s4-atlas/s4_results.json (variance, dimension counts, regions, knowledge), catalogue/personas.jsonl
(names), atlas/persona-space-data.json (the Phase 0 region of each role, from the released vectors).
"""
import csv, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)

res = json.load(open(P("analysis", "s4-atlas", "s4_results.json"), encoding="utf-8"))
names = {}
for line in open(P("catalogue", "personas.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    names[r["pid"]] = r.get("name") or r["pid"]
p0 = json.load(open(P("atlas", "persona-space-data.json"), encoding="utf-8"))
reg = p0["regions"]
role_region = {"role:" + r: reg["role_region"][i] for i, r in enumerate(p0["roles"])}

TRAD = {"abrahamic": "Abrahamic", "south_asia": "South Asia", "east_asia": "East Asia", "europe": "Europe",
        "near_east_med": "Near East and Mediterranean", "americas_oceania": "Americas and Oceania",
        "africa_diaspora": "Africa and diaspora", "modern_esoteric": "Modern and esoteric"}

pts = []
for r in csv.DictReader(open(P("analysis", "s4-atlas", "coords_core.csv"), encoding="utf-8")):
    pid = r["pid"]
    src = r["source"]
    if pid == "default":
        name, grp = "The default (no persona prompt)", ""
    elif src == "role":
        name, grp = pid.split(":", 1)[1].replace("_", " "), role_region.get(pid, -1)
    else:
        name, grp = names.get(pid, pid.split(":")[-1]), TRAD.get(pid.split(":")[1], pid.split(":")[1])
    pts.append([pid, name, src, grp, round(float(r["reliability"]), 3)] + [round(float(r[f"pc{i}"]), 3) for i in (1, 2, 3)])

d, rg = res["dimensions"], res["regions"]
out = {
    "note": "S4 core, abliterated Qwen 3.5 9B, layer 16 reply average, 16 questions; from analysis/s4-atlas (atlas side).",
    "fields": ["pid", "name", "source", "group", "reliability", "pc1", "pc2", "pc3"],
    "points": pts,
    "explained": res["pca_explained_first10"],
    "replication_first15": d["replication_r_first15"],
    "dimensions": {k: d[k] for k in ("n_balanced", "replication_r07_consecutive", "replication_r07_total",
                                     "noise_ceiling_eigs_above", "reliable_variance_share", "participation_ratio", "twonn")},
    "regions": {"k": rg["k"], "stability": rg["stability_ari"], "ami_with_source": rg["ami_with_source"],
                "list": [{"size": x["size"], "sources": x["sources"],
                          "examples": [names.get(e, e.split(":", 1)[-1].replace("_", " ")) for e in x["examples"][:6]]}
                         for x in rg["regions"]]},
    "knowledge": {k: res["knowledge"][k] for k in ("known_rate", "known_rate_by_sitelinks")},
    "abliteration": {k: res["abliteration"][k] for k in ("rsa_models", "procrustes_top1", "cos_role_minus_default_mean")},
    "role_region_labels": reg["labels"],
    "ends": [[[next((p[1] for p in pts if p[0] == x), x) for x in res["pc_ends"][f"pc{i}"][side][:4]]
              for side in ("low", "high")] for i in (1, 2, 3)],
    "traditions": sorted(set(TRAD.values())),
}
json.dump(out, open(P("atlas", "atlas9b-data.json"), "w", encoding="utf-8"), separators=(",", ":"), ensure_ascii=False)
print(len(pts), "points;", os.path.getsize(P("atlas", "atlas9b-data.json")), "bytes")
