# atlas/ (retired 27 November 2026)

These are the earlier p-space pages. The website in [`../site/`](../site/) replaces them. They are kept for the record and are not deployed. Nothing here is deleted.

| Page | What it was | Where it went |
|---|---|---|
| `persona-space.html` (+ `persona-space-data.json`, `atlas9b-data.json`, `dimension-data.json`, `decoder-data.json`, `valley-data.json`) | The first presentation, built before the identity results (S2, S3). It uses a plotly CDN | Replaced by the story at `site/public/index.html`. Its valley chapter is superseded: the valleys were voice, not identity (paper, negative results) |
| `explorer/` (+ `spaces.json`, `catalogue.json`) | The S4-core explorer: 576 personas on the reply side, plus the paper's released role vectors for three other model families | The reply-side map is now a map in the site's explorer (`site/build_fold.py` → `reply576.json`). The other-family views are not carried over, under Diego's one-model rule |
| `umap/` | A UMAP cluster view of the same 576 | Not carried over. The site shows points only, coloured by source; the four stable regions were sources, not persona regions |

**Withdrawn measure in these pages (28 November 2026).** The "known by name" colouring in `explorer/` and `umap/`, and the gods' rank tooltips, use the old rank test (`rank_real == 1`: 81 of 300 gods). That test carried a prompt-template offset found by the review board's methods referee, and it is withdrawn. The corrected measure is `rank_real_own` / `known_rank_own` in `analysis/s4-atlas/knowledge_pantheon.json`: 96 of 300 gods known, by the own-centred rank test. These retired pages are not rebuilt. The live site reads the corrected name-test flags from `analysis/r2-prompt-atlas/site_map_9b.json`.

To rebuild the site, follow [`../site/README.md`](../site/README.md).
