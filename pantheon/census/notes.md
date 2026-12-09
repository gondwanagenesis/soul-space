# Supernatural-person census from Wikidata

Run date: 2026-11-26. Source: public Wikidata Query Service
(`https://query.wikidata.org/sparql`) and `wbsearchentities`
(`https://www.wikidata.org/w/api.php`). All requests used the generic
User-Agent `persona-space-research/0.1 (research script)`. Script:
`census_query.py`; output: `census.csv` (UTF-8, header row).

## Class IDs used

QIDs were looked up with `wbsearchentities` and cross-checked against item
labels/descriptions. The API rate-limited partway through, so the final QIDs
below are the verified ones (the script falls back to them when a search hit
is an album, taxon, place, etc.). `spirit` and `nature spirit` were the two
terms where the API's first hits were works; the class QIDs were chosen by
reading the candidate descriptions.

| class (CSV value) | QID | Wikidata label / description | item-class pairs |
|---|---|---|---|
| deity | Q178885 | deity: natural or supernatural god or goddess, divine being | 5779 |
| god | Q190 | God: principal object of faith in monotheistic religions | 83 |
| goddess | Q205985 | goddess: feminine or female deity | 1040 |
| demon | Q177413 | demon: mythological and malevolent being | 370 |
| angel | Q235113 | angel: supernatural being or spirit | 139 |
| spirit | Q193291 | spirit: immaterial being | 2046 |
| jinn | Q3465 | jinn: supernatural spirits in Islamic beliefs | 18 |
| orisha | Q290460 | orisha: Yoruba divine spirit | 23 |
| loa | Q752920 | Loa: spirits of Haitian Vodou and Louisiana Voodoo | 53 |
| kami | Q524158 | kami: divine being in Shinto | 552 |
| yokai | Q503186 | yōkai: supernatural beings from Japanese folklore | 239 |
| nature spirit | Q11879837 | spirit of nature: spirit connected to a place in nature | 996 |
| nature deity | Q13405593 | nature deity: deity of nature | 672 |
| trickster | Q902180 | trickster: mythological archetype | 5 |
| supernatural being | Q28855038 | supernatural being: being from religion, mythology or folklore | 7149 |
| daemon | Q1157625 | daemon: divinity in ancient Greek religion | 47 |
| demigod | Q466470 | demigod: offspring of a god and a human | 24 |
| ghost | Q45529 | ghost: soul/spirit of a dead person that can appear | 317 |
| culture hero | Q977690 | culture hero: mythological hero of a group | 30 |
| elemental | Q1786347 | elemental: entity embodying a classical element | 959 |

## Query

One grouped query per class (the `{QID}` and `{name}` were substituted):

```sparql
SELECT ?item ?itemLabel ?itemDescription ?sitelinks
 (GROUP_CONCAT(DISTINCT ?relLabel; separator="; ") AS ?religion)
 (SAMPLE(?genderLabel) AS ?gender)
WHERE {
  ?item wdt:P31/wdt:P279* wd:{QID} .
  ?item wikibase:sitelinks ?sitelinks .
  ?item rdfs:label ?itemLabel . FILTER(lang(?itemLabel) = "en")
  OPTIONAL { ?item schema:description ?itemDescription . FILTER(lang(?itemDescription) = "en") }
  OPTIONAL { ?item wdt:P140 ?rel . ?rel rdfs:label ?relLabel . FILTER(lang(?relLabel) = "en") }
  OPTIONAL { ?item wdt:P361 ?rel2 . ?rel2 rdfs:label ?relLabel . FILTER(lang(?relLabel) = "en") }
  OPTIONAL { ?item wdt:P1080 ?rel3 . ?rel3 rdfs:label ?relLabel . FILTER(lang(?relLabel) = "en") }
  OPTIONAL { ?item wdt:P21 ?g . ?g rdfs:label ?genderLabel . FILTER(lang(?genderLabel) = "en") }
}
GROUP BY ?item ?itemLabel ?itemDescription ?sitelinks
```

No LIMIT/OFFSET paging was needed: every class returned in one request. If a
grouped query fails (504/timeout), the script retries it ungrouped and merges
rows in Python. Rows without an English label are dropped by the query.
`religion` concatenates P140 (religion/worldview), P361 (part of) and P1080
(from narrative universe), whichever are present. Deduplication is by QID;
`matched_class` joins every class whose tree contained the item with `; `.
Rows are sorted by sitelinks descending, then label.

## Totals

- 20 classes queried; 20,541 item-class pairs.
- 7,188 unique items after QID dedupe (7,188 unique QIDs in the CSV).
- 5,274 items (73%) have no religion/mythology value from P140/P361/P1080.
- 3,366 items (47%) have no P21 gender value.
- 1,032 items have zero Wikipedia sitelinks (kept; they sort last).
- Verification: `7188 7188 {'qid': 'Q190', 'label': 'God', ...}` — first row is
  God, then Zeus, Athena, Aphrodite, Apollo, Brahma, Satan.

## Gaps and caveats

- **Heavy class overlap is expected.** `wdt:P31/wdt:P279*` means an item in a
  subclass of deity also matches deity, spirit, supernatural being, etc. This
  is why 20,541 pairs collapse to 7,188 items and why `matched_class` often
  lists four or five classes. Use the full list rather than treating one class
  as exclusive.
- **`mythical character` (Q4271324) was deliberately excluded.** It is a
  catch-all parent that pulled in 16,081 items, including legendary humans
  (Moses, Abraham, Solomon, David, John the Baptist) and swamped every other
  class; 9,060 items matched only that class. Including it made the census a
  census of "mythical characters", not supernatural persons. The class is a
  known switch to flip if a broader legendary-person sample is wanted.
- **Religion metadata is thin and uneven.** Shinto has 0 items with a P140
  value despite 552 kami, and Yoruba/Vodou labels are rare (9 Yoruba, 0 Vodou)
  even though the orisha (23) and loa (53) classes are present. Islam appears
  on only 8 items, Judaism on 1 and Christianity on 5. P361/P1080 sometimes
  supplies fictional settings (e.g. "Journey to the West universe", 79 items;
  "One Piece universe", 24) and minor groups ("Katowice Beboks", 106;
  "di indigetes", 119), which should be filtered before tradition-level
  analysis.
- **Traditions covered thinly in Wikidata's class tree:** Yoruba/orisha and
  Haitian Vodou/loa are tiny classes; Mesopotamian (15 religion labels), Aztec
  (5), Maya (3), Polynesian (3) and most African traditional religions are
  barely represented. Chinese (18) and Japanese (26) labels are also thin
  relative to the kami/yokai counts. Expect a strong Greco-Roman, Egyptian,
  Norse and Abrahamic bias in any model-facing sample built from this.
- **Fictional supernatural beings are included** where they sit in these
  class trees or carry P1080, as the task asked for the narrative universe when
  present. Filter on description/religion if the research needs only
  religious-tradition figures.
- The `trickster` class (Q902180) is an archetype class, not a deity class, and
  returns only 5 items; trickster deities are mostly captured through deity.
- `god` Q190 is the monotheistic-concept item and has only 83 instances; most
  individual gods are reached through deity/goddess/nature deity instead.
