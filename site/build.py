"""Build the site's data: python build.py [--steer-only]. Writes only under site/public/data/."""
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "public", "data")


def parse_paper():
    """docs/paper.md's claims ledger (owned by the lead) -> public/data/paper.json. Read-only."""
    md = open(os.path.join(HERE, "..", "docs", "paper.md"), encoding="utf-8").read()
    sec = md.split("## Claims ledger", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and re.fullmatch(r"C\d+", cells[0]):
            rows.append(dict(id=cells[0], claim=cells[1], status=cells[2], evidence=cells[3].replace("`", ""),
                             needed=cells[4]))
    title = re.search(r"## Working title\s+\*\*(.+?)\*\*", md)
    json.dump(dict(title=title.group(1) if title else None, rows=rows),
              open(os.path.join(OUT, "paper.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"paper.json  {len(rows)} claims from docs/paper.md")


if __name__ == "__main__":
    import build_steer
    if "--steer-only" not in sys.argv:
        import build_map
        build_map.main()
    import enrich_map
    enrich_map.main()
    import build_fold
    build_fold.main()
    import build_axes
    build_axes.main()
    build_steer.main()
    import build_weights
    build_weights.main()
    import build_archetypes
    build_archetypes.main()
    shutil.copy(os.path.join(HERE, "content", "claims.json"), os.path.join(OUT, "claims.json"))
    print("claims.json copied")
    shutil.copy(os.path.join(HERE, "content", "latest.json"), os.path.join(OUT, "latest.json"))
    print("latest.json copied")
    shutil.copy(os.path.join(HERE, "content", "latest-plain.json"), os.path.join(OUT, "latest-plain.json"))
    shutil.copy(os.path.join(HERE, "..", "docs", "natures", "trait_additivity.json"), os.path.join(OUT, "natures.json"))
    print("latest-plain.json and natures.json copied")
    parse_paper()
    shutil.copy(os.path.join(HERE, "content", "notes.json"), os.path.join(OUT, "notes.json"))
    import build_viz_steer, build_viz_map
    build_viz_steer.main() if hasattr(build_viz_steer, "main") else None
    build_viz_map.main() if hasattr(build_viz_map, "main") else None
