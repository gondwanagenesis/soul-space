"""Chapter "Looking at the weights" -> public/data/weights.json.

First result on the project's model, Qwen 3.8 27B (abliterated), from its weight file only (no text run):
docs/weights_census_27b.json (scripts/weights_census.py, the lead session) and docs/weights-first-look-2026-11-27.md.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs")
OUT = os.path.join(HERE, "public", "data", "weights.json")

GROUPS = [("supernatural", "Spirits and monsters"), ("gods", "Gods"), ("first_person", "I, me, my"),
          ("assistant", "Assistant"), ("machine", "Machine"), ("human_roles", "Human roles"),
          ("rivals", "Other AIs")]
# Finding 3 (cross-validated R² of each named axis from the 27B's raw word vectors; 168 single-token role names;
# axes from the 9B prompt-side map) as given in docs/weights-first-look-2026-11-27.md
AXES_R2 = [("Wildness", 0.58, 0.64), ("Duty or defiance", 0.53, 0.58), ("Humanness", 0.46, 0.54), ("Loudness", 0.30, 0.48),
           ("Warmth", 0.31, 0.35), ("Gravity", 0.27, 0.35), ("Body or book", 0.23, 0.25), ("Rank or play", 0.13, 0.27),
           ("Grace or grit", 0.10, 0.23), ("Classic or contemporary", 0.07, 0.17)]


def clean(words, k):
    out = []
    for w in words:
        w = w.strip()
        if not w or "�" in w or w in out:
            continue
        out.append(w)
        if len(out) == k:
            break
    return out


def main():
    d = json.load(open(os.path.join(DOCS, "weights_census_27b.json"), encoding="utf-8"))
    groups = []
    for key, label in GROUPS:
        if key not in d["top"]:
            continue
        top = sorted(d["top"][key], key=lambda r: -r["score"])[:8]
        groups.append(dict(
            key=key, label=label, words=[w.strip() for w in d["used"][key]],
            profile=[row[0] for row in d["profile"][key]],
            neurons=[dict(layer=r["layer"], neuron=r["neuron"], score=round(r["score"], 3),
                          up=clean(r.get("promotes", []), 8), down=clean(r.get("demotes", []), 4)) for r in top]))
    out = dict(model="Qwen 3.8 27B (abliterated)", note="weights only, no text run", layers=64,
               groups=groups, axes_r2=[dict(axis=a, input=i, output=o) for a, i, o in AXES_R2], n_roles=168,
               source="docs/weights_census_27b.json; docs/weights-first-look-2026-11-27.md")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(f"weights.json  {os.path.getsize(OUT):,} bytes  groups {len(groups)}")


if __name__ == "__main__":
    main()
