# Notice: sources, licences and what is left out

## Licence of this repository

The code and the write-ups here are under the MIT licence ([LICENSE](LICENSE)). That licence does not cover the data taken from other projects: those files carry the terms of their sources, below.

## Data from other projects

The character catalogue (`catalogue/`, and the copies of its entries inside `analysis/`, `experiments/`, `atlas/` and `site/`) is a collection. Each entry's identifier starts with the prefix of its source, and each source keeps its own licence.

| Prefix | Source | Licence, as stated by the source |
|---|---|---|
| `role:`, `default` | The role archetypes released with "The Assistant Axis" (arXiv 2601.10387) | MIT |
| `fic:` | Open-Source Psychometrics Project, the "Statistical Which Character Personality Quiz" (SWCPQ): character names and their works | CC BY-NC-SA 4.0 |
| `ph:` | PersonaHub persona descriptions, a seeded sample of 2,000 | CC BY-NC-SA 4.0 |
| `occ:` | O*NET 30.0 occupations, U.S. Department of Labor | CC BY 4.0 |
| `people:` | MIT Pantheon 1.0 (Yu et al., Scientific Data 2016, doi:10.7910/DVN/28201) | CC0 |
| `pan:` | A census of gods, spirits and demons built here from Wikidata (CC0) and from public encyclopaedia pages, chiefly Wikipedia (CC BY-SA 4.0); see `pantheon/` | Wikidata CC0; text adapted from Wikipedia is CC BY-SA 4.0 |
| `trait:`, `agent:`, `self:` | Written or generated in this project | MIT, as this repository |

Entries from CC BY-NC-SA sources may be used only non-commercially and shared only under the same licence. The personality items are from the International Personality Item Pool (public domain).

## Real people

Public figures in the catalogue appear as a language model portrays them. Their positions on any map are the model's placements, not judgements of the people. This repository holds no generated text presented as a real person's words.

## What is left out of this public copy

- server deploy scripts and operations notes;
- one internal planning document and the sessions' hand-off notes;
- the analysis script and raw numbers for the refusal edit (the pre-registration and the findings are here);
- two data files with first-person text tied to real people, and two with local machine paths;
- a private side project.
