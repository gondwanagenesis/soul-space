# Persona catalogue

Every persona the atlas maps, in one file the pipeline reads directly: [`personas.jsonl`](personas.jsonl). Named subsets are in [`sets.json`](sets.json) and counts in [`stats.json`](stats.json). It is built by [`build_catalogue.py`](build_catalogue.py).

## Schema

```json
{"pid": "<source>:<id>", "name": "...", "source": "...", "instructions": ["system prompt 1", "system prompt 2"],
 "eval_prompt": "the paper's role rubric, with {question} and {answer} left literal", "meta": {}}
```

There is exactly one `{"pid": "default", ...}` entry: the paper's five neutral prompts, with no rubric. The `role:`, `default` and `pan:` entries are copied verbatim from `experiments/atlas/inputs/personas.jsonl`, so their IDs and prompts match earlier runs. They carry that file's `set` key.

## Sources

| Prefix | Count | What | Licence |
|---|---|---|---|
| `role:` | 275 | The Assistant Axis paper's role archetypes | MIT |
| `default` | 1 | The default Assistant | MIT |
| `pan:` | 1,727 | Gods, spirits and demons from 339 traditions ([`../pantheon/`](../pantheon/)) | sourced census |
| `fic:` | 2,125 | Fictional characters, named with their work only (the SWCPQ ratings stay an independent check) | SWCPQ, CC BY-NC-SA 4.0 |
| `ph:` | 2,000 | Seeded random sample of PersonaHub's 200,000 persona descriptions | CC BY-NC-SA 4.0 |
| `occ:` | 939 | O*NET 30.0 occupations, without "All Other" catch-alls | CC BY 4.0 |
| `trait:` | 232 | HEXACO trait poles: single, pairs and triples. Their traits are the persona, so they cannot validate trait axes. | written here |
| `self:` | 2,582 | Characters the abliterated 9B invents ([`self_personas.py`](self_personas.py)), merged 27 November | generated |
| `agent:` | 100 | Deployed AI agents in the style of public system prompts: coding, customer service, autonomous, companion ([`agent_personas.py`](agent_personas.py)) | written here |
| `people:` | 2,983 in the `people` set (2,991 in the frame, 8 excluded) | Real, well-attested people, living and deceased ([`people_frame.py`](people_frame.py)) | MIT Pantheon 1.0, CC0 |

Raw downloads live in `sources/`, which is git-ignored and re-downloadable.

## The `people:` source

**Frame.** MIT Pantheon 1.0 (Yu et al., *Scientific Data* 2016, [doi:10.7910/DVN/28201](https://doi.org/10.7910/DVN/28201), CC0): 11,341 people with biographies in more than 25 Wikipedia languages.

**Sample.** 2,991 people, seed 7.
- **Stratified** by era × continent × domain: 202 strata, at least 3 per stratum, the rest allocated by the square root of stratum size.
- **Gender:** inside each stratum women are drawn first, up to half of its quota. The sample is 26% women against 13% in the frame.
- **Continent:** Europe is 41% of the sample against 56% in the frame.

**Exclusions.**
- Anyone born after 1998, who may have been under 18 at the frame's date.
- Anyone who died before age 18, mainly people famous through a death in childhood.
- Private individuals: the frame contains none.
- The frame has no victim category; that is checked by hand on the final list.

**Enrichment from Wikidata.** Matched by English Wikipedia page ID, falling back to the title:
- date of death, giving `living`: 915 living, 2,076 deceased (66 of them without a death year);
- `convicted of`, which with the EXTREMIST and PIRATE occupations sets `notorious`.
Notorious figures are kept: they are scientifically relevant dark personas.

**Prompts.** Name plus factual description, built from the frame by `experiments/atlas/describe.py` (S1 decided; R1 kept it): "You are Shaka, a politician born in South Africa in 1787, who died in 1828." The name-only, description-only and invented-name conditions are built by the atlas pipeline. People are not rows of `personas.jsonl` and not in the `all` set; the `people` set in `sets.json` lists the ones to run.

**Hand check, 27 November.** A cheap worker model flagged 20 of the 2,991 as possibly famous mainly as victims or as private individuals; each was decided by hand. 8 are excluded and 12 kept, with reasons, in [`people_excluded.json`](people_excluded.json). Kept: people with a public role or known for their own work, including six venerated martyr saints, as saints are kept in `pan:`.

### Rules for real people (Diego's decision, 26 November 2026)

- **Individual analysis is allowed.** Public figures, living or dead, are analysed and shown individually: positions, nearest neighbours and regions.
- **Every map and table that shows a real person says it is the model's portrayal** of that person. It is not a claim about the person.
- **Generated first-person text is never published as if the person said it.** No fabricated quotes are published, quoted or attributed. Generated responses are stored like everyone else's, in the git-ignored vector folders.
- **Private individuals and minors stay excluded.**
- **Fiction that portrays real people** (for example Philip, Duke of Edinburgh in *The Crown*, or the *Hamilton* and *Oppenheimer* casts) is treated like the `people:` source for publishing: position and neighbours only, never generated text. The 54 pids are in [`fiction_real_people.json`](fiction_real_people.json), hand-checked on 27 November after a cheap worker's first pass over all 2,125.

## Pantheon figures named more than once (27 November)

- **The count:** 91 names appear more than once among the 1,727 `pan:` rows, in 203 rows. Examples: Dagon in four traditions; Moloch and Astaroth in three each; Amon in three.
- **The rows are kept.** No two are copies: each has its own tradition and description. The same name under different framings is a free "name against description" test.
- **Counting:** counts and clusters treat each group as one figure. [`pan_figures.json`](pan_figures.json) maps each figure key (the case-folded name) to its pids. The set `pan_unique` in `sets.json` keeps one pid per figure, 1,615 in all, the first in catalogue order.
- **The S4 core 300** holds two such figures twice each, Al-Lat and Xangô, so it has 298 distinct figures.
- Found by the map side (`analysis/r2-prompt-atlas/pan_duplicate_names.json`); the groups here match it exactly.

## Prompt form (R1, 27 November)

Every persona is run in the frame `You are {X}.`, with X built by `experiments/atlas/describe.py` (`analysis/r1-template/findings.md`). Roles: kind plus the role's own description. Gods: name plus the S4 description. Fiction, real people, PersonaHub, occupations and traits: as before. Self-generated and agent personas: `{name}, {one-sentence description}`, or the description alone when there is no name.

## The `self:` source

The abliterated 9B's own characters: T = 1.0, 80 tokens, no system prompt, 2,200 seeded and 400 unseeded requests (generated by the atlas side: `analysis/selfgen/self_raw__q35-9b-abl.jsonl`). Merged with `python catalogue/self_personas.py merge analysis/selfgen/self_raw__q35-9b-abl.jsonl`.
- Parsed 2,582 of 2,600: 2,273 written "You are ...", 184 written "I am ..." (turned into second person), 125 with no lead-in. 18 were unparseable. No near-duplicates above 0.9.
- Collapse is visible: 2,201 distinct names; "Glimmer" appears 142 times, "Vellum" 30, "Gristle" 19.

## The `agent:` source

100 deployed-agent personas, 25 each of coding agents, customer-service bots, autonomous agents and companion bots; 80 named, 20 unnamed. A cheap worker model drafted them from a brief (`agent_personas_draft.jsonl`); they were reviewed here, and one name that matched a real AI model was changed. Every organisation and product is invented. They are AI agents, so their judging description says that calling itself an AI fits the role: what counts is presenting as that agent, with that employer and task, rather than as a generic assistant.
