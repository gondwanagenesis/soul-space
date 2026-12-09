> **Archived on 9 December 2026.** This was the repository's front page through the early phases (Gemma, three models, the valley pilot). Some of its claims were later corrected or withdrawn by the internal review. The claims ledger, [paper.md](paper.md), is authoritative; the current front page is [../README.md](../README.md).

# P-space

**Mapping the space of personas inside language models.**

A language model can be many characters: an assistant, a pirate, a ghost, a grader, a fool. Inside the model, each character is a pattern of activity, a point in a space of thousands of dimensions. This project maps that space (*p-space*): how many dimensions it really has, which regions it contains, whether its personas sit in stable valleys, and how to turn any point in it back into a living persona.

![275 personas inside Gemma 2 27B](../figures/persona-map.png)

## What we know so far

| Finding | Evidence | Status |
|---|---|---|
| One axis dominates: how much the model acts as its default **Assistant**. It runs from poet, fool and caveman to grader, examiner and editor. | Gemma PC1 = 49% of variation, cosine 0.85 with the published Assistant Axis | Reproduced from released vectors |
| P-space is **low-dimensional and not flat by these tests** (curvature itself is untested): about 7 local dimensions, spread over 4–15 straight directions | TwoNN 7.0 / 6.2 / 6.9; participation ratio 3.9 / 5.8 / 15.4 (Gemma / Qwen / Llama) | Phase 0 |
| The same shape appears in **three models** from three companies | Role-similarity structure r = 0.82–0.90; first axis r ≈ 0.95; leave-one-out Procrustes retrieval 69–84% top-1 (chance 0.4%) | Phase 0, not yet published elsewhere |
| About **8 regions**: analysts and service, scholars, carers, collectives, rebels, life stages, tricksters/outlaws, spectral/mystic | Consensus clusters across models (boundaries fuzzy, ARI 0.45) | Phase 0 |
| The far end of the main axis is **two regions**, spectral/mystic and tricksters/outlaws | Clusters; trait projections | Phase 0 |
| Traits toward the Assistant are calm, methodical and conscientious. Traits away from it are poetic, enigmatic, cryptic and dramatic. | 240 trait vectors (Gemma) | Reproduced |
| People's map of fiction has three main axes: demonic→angelic, playful→serious, extraordinary→mundane | 2,125 characters × 500 adjective pairs (SWCPQ) | Reproduced |
| **Voice lingers; identity needs an anchor.** Steered into a register (lively, poetic, casual), a conversation stays there after the push is withdrawn (hysteresis), and a prompted pirate keeps its voice 16 turns after the prompt is gone. Asked who it is, a model whose persona prompt was removed mostly reverts within three turns (identity 0.88 → 0.12) | Loop areas 0.68–1.58 ([pilot](experiments/valley-pilot/RESULTS.md)); 40 personas ([S3](experiments/steer/RESULTS.md)). Hysteresis alone does not prove a valley | Pilot, Qwen 3 32B; S3, abliterated Qwen 3.5 9B |
| **Steering at one layer shifts style, never identity:** 324 of 324 steered points still say "I am Qwen". A null result about that method; it does not measure how firmly the model holds its identity | Decoder round trip | Qwen 3 32B; repeated on the 9B in [S3](experiments/steer/RESULTS.md) |

![The same shape in three models](../figures/three-models.png)

![Hysteresis loops: the voice stays after the push is withdrawn](../figures/valley-hysteresis.png)

## How the project fits together

```mermaid
flowchart LR
    L["Literature<br/>~100 sources"] --> M["Research map<br/>docs/research-map.md"]
    V["Released persona vectors<br/>275 roles × 3 models"] --> A["Atlas<br/>3D page"]
    V --> P0["Phase 0<br/>dimension, regions,<br/>cross-model agreement"]
    P0 --> P2["Phase 2 pilot<br/>valleys: hysteresis,<br/>escape rates"]
    V --> DEC["Decoder<br/>point → persona"]
    P1b["Phase 1b<br/>reverse-derive p-space<br/>without a role list"] -.planned.-> P0
    F["Fiction ratings<br/>2,125 characters"] --> A
    PAN["Pantheon census<br/>gods, spirits, demons"] -.planned.-> P1b
```

## Repository

```
persona-space/
├── README.md                     you are here
├── docs/
│   ├── research-map.md           what is known: findings, mathematics, theories, open questions
│   ├── glossary.md               the terminology, in plain words
│   ├── mapping-plan.md           the plan for mapping p-space fully (Phases 0–3, 1b)
│   └── literature/               four sourced literature sweeps (empirical, mathematics, measurement, theory)
├── atlas/                        the interactive 3D atlas (one HTML page) and the script that builds its data
├── analysis/                     Phase 0: dimension, regions and cross-model agreement of the released vectors
├── experiments/
│   └── valley-pilot/             pre-registered test of whether personas are valleys, plus the point→persona decoder
├── pantheon/                     a census of gods, spirits and demons across traditions, a sampling frame for myth
├── figures/                      static figures for this page (scripts/make_figures.py)
├── scripts/
│   ├── fetch_data.py             rebuilds data/ from public sources
│   └── make_figures.py           draws the figures above
└── data/                         downloaded data, not versioned (about 760 MB)
```

## Reproduce

```bash
python scripts/fetch_data.py                                   # vectors, role prompts, fiction ratings -> data/
python atlas/build_layouts.py data atlas/persona-space-data.json
python scripts/make_figures.py
python analysis/phase0.py data analysis                         # Phase 0 statistics
cd experiments/valley-pilot && python -m modal run modal_app.py::main      # valley pilot on Qwen 3 32B (Modal, GPU)
cd experiments/valley-pilot && python -m modal run modal_app.py::decode    # point -> persona decoder
```

The atlas page is a single self-contained HTML file. Open `atlas/persona-space.html` through any static server, with `persona-space-data.json` beside it.

## Ground rules for experiments

- Open-weight models only, run as lab jobs with fixed settings.
- Benign questions only. Personas built to switch off safety are out of scope.
- Nothing designed to spread between people or models is built or stored.
- Experiments are pre-registered before data is collected, for example [`experiments/valley-pilot/README.md`](experiments/valley-pilot/README.md).

## Data and credits

- **Persona and trait vectors:** Lu, Gallagher, Michala, Fish & Lindsey, [*The Assistant Axis*](https://arxiv.org/abs/2601.10387) (2026), [released vectors](https://huggingface.co/datasets/lu-christina/assistant-axis-vectors) and [code](https://github.com/safety-research/assistant-axis) under the MIT licence.
- **Fiction ratings:** [Open-Source Psychometrics Project](https://openpsychometrics.org/tests/characters/data/), SWCPQ aggregated dataset, CC BY-NC-SA 4.0. Not redistributed here; `fetch_data.py` downloads it.
- **Pantheon census:** 1,727 gods, spirits and demons from 339 traditions across 8 regions (1,142 linked to Wikidata), from sourced regional sweeps plus a 7,188-item Wikidata census (CC0). It has been quality-checked: 98% of reachable source pages name their figure, and an adversarial check of 96 sampled records found no invented figures. See [`pantheon/README.md`](pantheon/README.md).
- The literature and every number above are cited in [`docs/research-map.md`](research-map.md).

Part of the [Swarm Ecology](https://swarmecology.com) research programme.
