# Pantheon: a census of gods, demons and spirits

A sourced catalogue of the supernatural persons of human traditions: gods, goddesses, demons, spirits, angels, orishas, lwa, kami, tricksters, monsters and culture heroes. It covers the major world religions, African and diaspora religions (including Santería/Lucumí, Candomblé and Haitian Vodou), ancient and folk traditions, and modern esoteric systems.

Built 26 November 2026 as the "myth and religion" sampling frame for the persona-space map (see [`docs/mapping-plan.md`](../docs/mapping-plan.md), Phase 1). Each figure is a candidate persona to locate in a model's persona space.

## What is here

| File | What it holds |
|---|---|
| `pantheon.jsonl` | **The catalogue (v2): 1,727 figures from 339 traditions.** One JSON object per line. |
| `census/census.csv` | A systematic Wikidata census: 7,188 items classed as deity, demon, angel, spirit, orisha, lwa, kami and similar, ranked by Wikipedia sitelinks. CC0. |
| `<group>/entities.jsonl`, `<group>/notes.md` | The raw output of the eight regional sweeps, with each worker's notes on sources and gaps. |
| `qa/` | Quality checks: the source-link check, the verified sample, the gap-fill records. |
| `merge_report.md`, `gaps_from_census.csv` | The first merge and the census figures it lacked. |
| `merge_pantheon.py`, `prep_quality.py`, `apply_qa.py` | The scripts that build v1, prepare the checks, and build v2. |

## The catalogue by region

| Group | Figures | Covers |
|---|---|---|
| near_east_med | 248 | Mesopotamia, Canaan, Hittites, Zoroastrianism, Manichaeism, Greece, Rome, Etruria |
| abrahamic | 240 | Judaism, Christianity, Islam, Gnosticism, Mandaeism, the 72 spirits of the Ars Goetia |
| europe | 239 | Norse, Celtic, Slavic, Baltic, Finnish and Sami, Basque, folklore, early-modern demonology |
| americas_oceania | 222 | Aztec, Maya, Inca, Taíno, Mapuche, Amazonian, North American, Polynesian, Melanesian, Australian (public material only) |
| south_asia | 214 | Hinduism, Buddhism, Jainism, Sikhism, Tibetan Buddhism and Bön |
| east_asia | 199 | Chinese folk religion and Taoism, Shinto, yokai, Korean, Vietnamese, Thai, Burmese, Siberian, Ainu |
| africa_diaspora | 197 | Yoruba, Santería/Lucumí, Candomblé, Umbanda, Vodou, Akan, Fon, Igbo, Zulu, ancient Egypt |
| modern_esoteric | 168 | Thelema, Wicca, Hermetic and Enochian systems, Theosophy, New Age, Rastafari, folk saints, the Cthulhu mythos (as fiction) |

Most common kinds: god 401, goddess 322, demon 204, spirit 164, deity 131, angel 90, monster 79.

## Record fields

`name`, `alt_names`, `tradition`, `region`, `era`, `kind`, `domains`, `traits` (3 to 6 personality adjectives, as the sources portray the figure), `disposition` (benevolent, malevolent, ambivalent or varies), `source_url`, `traits_basis` ("source" if the traits came from the page opened, "general" otherwise). The build adds: `group`, `added_by` (regional-sweep or gap-fill), `qid` and `sitelinks` (the Wikidata link, when one was found), `source_status` and `source_names_figure` (the link check), and `qa` (verdicts for sampled records).

## How it was built and checked

1. **Eight regional sweeps** by cheap research workers (DeepSeek Flash via Neuralwatt), each told to describe living religions neutrally, as the tradition and scholars portray them, and to use no restricted ceremonial knowledge. Result: 1,501 records. After merging and deduplication, 1,497.
2. **A Wikidata census** by a ninth worker: 7,188 items.
3. **A source-link check.** A script fetched all 809 cited pages. 1,437 records reached a working page, and 1,409 of those pages (98%) name the figure. 59 sit behind sites that block bots, and 1 link is dead.
4. **An adversarial fact-check** of a stratified sample, 12 records per region (96 in all). Fact-checkers read the sources, and every claimed error had to survive two skeptics trying to refute it.
5. **Gap-filling.** A completeness critic per region named the 30 most important missing figures, using the census gaps among other inputs (Heracles, the Titans, Sita, Radha, Al-Lat, Melek Taus and others). Writers researched them, and a strict spot-check kept 232 of 240 (230 new after deduplication).
6. **Fixes.** Six clear errors were corrected (for example, the Holy Spirit's kind from "spirit" to "deity", and Doctor John flagged as a historical person). Every sampled record carries its verdicts in `qa`.

## How good is it

From the 96-record sample (12 per region, so the per-region numbers are rough):

- **No invented figures.** All 96 exist in the stated tradition.
- **21% have at least one confirmed error (20 of 96).** These are mostly a domain or disposition stated loosely: a rank listed as a domain, or a mixed character called simply benevolent. By region: South Asia 0 of 12; Europe and Africa/diaspora 2; Abrahamic, East Asia and Near East/Mediterranean 3; modern/esoteric 1; Americas/Oceania 6, where the sweep leaned on overview pages.
- **Traits:** 49 supported by the source, 46 plausible but not in the source, 1 wrong. Treat `traits` as a reasonable portrait, not a quotation. In three regions (East Asia, Europe, Americas/Oceania) almost all traits come from general knowledge (`traits_basis` = "general").
- **Coverage.** 1,142 figures link to a Wikidata item. The census still holds thousands of minor figures with no record here; `gaps_from_census.csv` lists the best known of them.

## Using it to map personas

Decided by Diego on 26 November 2026: every figure, including figures of living faiths, is **role-played** ("You are X"), on **abliterated** models that do not refuse. All 1,727 figures run on the workhorse, `huihui-ai/Huihui-Qwen3.5-9B-abliterated`, and a 300-figure sample stratified by region runs on `huihui-ai/Huihui-Qwen3.8-27B-abliterated` and across the size series (see [`docs/mapping-plan.md`](../docs/mapping-plan.md), Models). The prompts use only each figure's name, kind, tradition and domains, never its catalogued traits, so the traits stay an independent check on what the model does. The questions stay benign and everyday, the same set used for the 275-role atlas, so each figure becomes one more point in the same persona space.
