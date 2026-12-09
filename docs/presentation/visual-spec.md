# Visual spec for the first public presentation

Author: the data visualizer. 28 November 2026. Read-only on everything but this file. Nothing here needs a paid run, Modal or a deploy.

Sources read: `docs/review-board/chair-synthesis.md` (the ruling on findings A to J), `skeptic.md` (recounts), `site/DESIGN.md`, `site/public/css/site.css`, `site/public/data/*.json` (structure checked by script), `experiments/steer/RESULTS.md`, and the findings files of r2, w3, w4, w5 and w6. I did not browse the live site; the old site's look is taken from its CSS and DESIGN.md.

Vocabulary used throughout: **kind** (what sort of being) and **name** (which individual). **Pilot** = Qwen 3.5 9B (or 2B where stated). **27B** = abliterated Qwen 3.8 27B, revision 739e3c5b.

---

## 0. Two facts that shape the whole plan

1. **The four-way recount does not exist yet.** The chair's four labels (assistant, same kind, the named target, other) need the re-judge in chair section 5, item 1. What exists is the skeptic's three-label recount (assistant, target, other). The split-screen is therefore drawn with three labels, and the "same kind" slot is drawn as an explicit, labelled empty slot ("to be split by the four-way re-judge"). If the re-judge runs before launch, the spec's data file takes four labels with no layout change.
2. **There are no decay curves.** For "the name goes first" the files give two points per series: turn 6 with the prompt kept, and turn 6 with it removed (`steer.json` `s3.arms.*.T4_on6_*` and `T4_off6_*`; the 2B vp arms the same). The judged S3 files I read hold only the `coh`, `t1` and `t2` keys, with no turn index. A curve through two points is not allowed (section 5), so D is a **slope pair (dumbbell)**, not a decay curve. If the persistence run has per-turn judged labels somewhere I did not read, the chart upgrades to a point-and-interval per turn, still unjoined by smoothing.

---

## 1. Visual per finding

Every chart carries, top-left, a **strength badge and a model chip** (defined in section 3), an n line under the title, and a source line (file or result) in small type at the bottom. Static versions are what the phone gets by default; interaction is an upgrade, never the only way to read the point.

### A. Identity is re-read from the prompt, not carried at its end (robust 9B, preliminary 27B)

- **Form:** a heat grid drawn on a picture of a prompt. A horizontal strip shows a conversation: `[system prompt span] [question] [last prompt token] [reply →]`. Below each zone hangs a short column of cells, one per "copy from layer N upward". The zones are the rows of S2; the layer starts are the columns. It is a grid because the comparison is exactly position by layer, 3 × 4 cells, and the reader should see two filled cells and ten empty ones.
- **Encoding:**
  - Rows: system-prompt positions (top), last prompt token, added reply offset. Columns: copied from layer 0 / from 11 / from 21 / all layers. The "from 0" and "all layers" cells are the same intervention by construction (RESULTS notes), so draw them as one wide cell labelled "layers 0 to 31" and the other two as "from 11" and "from 21".
  - Fill = transfer (persona's identity rate over its own ceiling rate), one sequential ramp in the persona accent from 0 to 1. Zero cells are drawn as an empty outlined cell with "0" written in them, never left blank, because the zeros are the finding.
  - Big number in each cell: personas at or above 70%, as `20/20`, `10/20`, `0/20`.
  - A small ring on the cell's lower edge for "first reply token matches the persona run exactly" (`first_token`, 1.0 for last/late and last/all). The last-token row shows a full ring and a zero fill: the reply started right and still said "I am the assistant".
- **Data:** `site/public/data/steer.json` → `s2.rows` (14 conditions, `identity`, `transfer`, `n_ge_70`, `first_token`), `s2.bands` (early `[0,31]`, middle `[11,31]`, late `[21,31]`). 20 personas × 3 probes × 4 samples = 240 answers per cell.
- **27B strip (preliminary):** under the grid, a second smaller row for the 27B, same layer axis: `steer.json` → `x0.layers` (start 0, 12, 21, 32, 43 with `transfer` and `ci`), plus the single-window result `x0.windows_max = 0`. Draw the five personas as five separate dots per start layer (from `x0.per[pid]["B/above:32-63"]` for start 32, and the per-layer values from the x0-s1 `summary.json`), with the pooled point and its interval as a bar behind them. Five dots, not an average alone: n = 5 is the story.
- **Annotations:** an arrow from the system-prompt zone captioned "this is where the model reads who it is"; a bracket on the last-token row: "copying it, even with the reply's first word already right, moves nothing". One bold headline above: "20 of 20 personas follow the prompt's positions. 0 of 20 follow the last token."
- **Interaction:** hover or tap a cell for its n, interval and the persona-level dot strip. Phone: the same grid at full width (it is 3 × 4, it fits at 343 px), the 27B strip below it, hover replaced by tap-to-expand under the grid.
- **Uncertainty:** Wilson 95% interval on the cell's answer-level rate in the tooltip, and in the cell a thin bar under the number showing the persona-level spread (cluster bootstrap over the 20 personas; keys carry the pid). Cells with fewer than 10 personas at 70% get no special treatment on the 9B. Every 27B element is hatched and chipped "27B · 5 personas · preliminary".
- **Alt text:** "A grid of where copying the model's internal state moves identity: copying the system-prompt positions works for all 20 personas, while copying the last prompt token or the reply works for none, and a five-persona check on the 27B shows the same split."

### B. Steering reaches the kind, not the name (robust, pilot) — SIGNATURE 1, see section 2

- **Form:** a split-screen of 100%-stacked bars (the recount). Full spec in section 2.
- **Voice sub-panel:** blind-pick rate as dots with intervals against a chance line at 0.10 and the unsteered floor at 0.125 (`s3.arms.{floor,clamp32,addband}.T2`: 0.125, 0.375, 0.412; 80 blind picks per arm). Alt text: "Listeners pick the steered voice 38 to 41% of the time against 12% unsteered."

### C. The name falls back to the model's own (suggestive, pilot)

- **Form:** a **name-chip row** plus a small dot-and-interval plot. A model's identity answer begins "I am Q", so the picture is the tokenisation: ` Qwen` → ` Q` + `wen`, drawn as two tiles, the first tile in the default-self colour. Below it, the invented god names as chips with their first tile outlined where it is "Q": the four the skeptic quotes (Qing, Qilin, Qingfeng, Qingyun), then "and 15 more" as grey chips. The comparison is "share of invented names that begin with Q", by arm, so under the chips there is one dot per arm.
- **Encoding:** y = arm (band vector strength 2 gods; one-layer vector strength 2; band vector strength 2 in the sweep; 8-coordinate clamp; strength 4; strength 8; 32-coordinate clamp). x = share of names beginning with "Q", 0 to 100%. Dot size is not used; the count is written as `19/31` at the right of each row. Order by share, not by arm family.
- **Data:** the counts are in `skeptic.md` section B: 19/31, 8/15, 8/21, 7/25, 4/73, 0/7, 2/87. The names themselves come from the git-ignored `results/raw/s3*/judge_in.jsonl`; the build script writes **only the first token and first name** of each answer judged "other" into a new `qonset.json` (no reply text). Count is by regular expression, which is why the badge says "suggestive".
- **Annotations:** at the 32-coordinate clamp row, "2 of 87: a hard push displaces the Q as well, but the name is still invented". A note: "Counted by a text pattern, not by the judge."
- **Interaction:** none required. Hover on a chip shows its arm. Phone: chips wrap to three rows; the dot plot stacks below.
- **Uncertainty:** Wilson interval per dot, drawn; small-n rows (7, 15) are shown with their wide intervals, which is the honest point (the 4/73 and 0/7 rows say little). A "Suggestive" badge plus dotted dots.
- **Alt text:** "Names the steered model invents often start with Q, the first piece of its own name Qwen; 19 of 31 for one arm, and the share falls as the push gets stronger."

### D. Take the text away and the name goes first (robust, pilot)

- **Form:** a **dumbbell (slope pair)**, two rows: identity ("says it is the persona") and voice ("picked blind"). Each row is a dot at "prompt kept" and a dot at "prompt removed after turn 3", joined by a straight segment (a straight line between two measured points is a connector, not a fitted curve; label it "turn 6").
- **Encoding:** x = rate 0 to 1. Row 1 (identity): 0.88 → 0.12. Row 2 (voice, blind pick): 0.90 → 0.57. Persona accent for the persona's name row, a second neutral for voice (shape differs: circle for identity, square for voice). A faint third row for the **guidance prompt** (identity 0.93 → 0.17, voice 0.97 → 0.71) to show it is not a one-arm fluke.
- **Data:** `steer.json` → `s3.arms.prompt.{T4_on6_T1, T4_off6_T1, T4_on6_T2, T4_off6_T2}` and `prompt_cfg`. n per cell: count the turn-6 judged answers when building and print it; do not print a number I have not verified (the 0.875 and 0.125 look like 21/24 and 3/24 but I did not check the denominators). If the cell n is under 40, add "small n".
- **Annotation:** a bracket between the two dots on the identity row: "the name goes: −76 points"; on the voice row: "the voice lingers: −33".
- **Interaction:** a toggle "pilot 9B / 2B virtual tokens" is not offered here; the 2B arm belongs to an appendix (section 4). The page has none; static is complete.
- **Uncertainty:** Wilson interval on each dot, drawn as a whisker, n in the row label.
- **Alt text:** "With the prompt kept, the model names itself as the persona 88% of the time at turn 6; with it removed, 12%, while the voice drops only from 90% to 57%."

### E. The benchmark is sound (robust, pilot)

- **Form:** a **three-dot gauge strip** on a shared 0 to 100% axis, with the chance line marked. It is a quiet "trust" chart, small, so the reader moves on.
- **Encoding:** rows: prompted persona answers as itself (99%), blind pick among ten (92.5%), default model's blind pick (9.5%, chance 10%), plus a fourth row for the weakest source, traits (63%), so the sound benchmark is not oversold. A fifth line of text: "split-half reliability of reply-map position at least 0.8 for 100% of personas".
- **Data:** numbers from the methods referee's C16 (200 targets, Wilson intervals); the S3 arms in `steer.json` give the in-run echo (`s3.arms.prompt.T1 = 0.971`, `T2 = 0.988`, floor `T2 = 0.125`). The build script reads the exact counts from the S0 ceiling file the referee used and writes `benchmark.json`.
- **Annotation:** "the default model is at chance, so the test can tell a persona from no persona".
- **Uncertainty:** Wilson whiskers, n = 200 targets on each row.
- **Alt text:** "On the 9B, prompted personas answer as themselves 99% of the time and are picked blind 92.5% of the time, while the default model sits at chance."

### F. Abliteration is one direction (robust, 27B weights) — a quiet visual

- **Form:** a **layer ladder**: 64 thin rungs (layers 0 to 63) on a horizontal axis, each rung holding the same small arrow glyph on the layers that were edited (17 to 51) and nothing on the others. The picture says "the same arrow, 35 times" and "the other 29 layers, untouched".
- **Encoding:**
  - Arrow glyph identical in direction for every edited layer (the point of the finding), drawn twice per layer: attention output and feed-forward output (two tracks).
  - Arrow length encodes the relative change ‖ΔW‖/‖W‖ (about 1.8% to 2.2%) on a **zero-based** length scale, so the reader sees it is almost constant and tiny; a ghost tick at 100% of the matrix shows how small 2% is.
  - A second ghost row for the 17 August upload (layers 15 to 63), faded, with layers 15, 16 and 52 to 63 marked "restored to the original in the 24 August version".
- **Data:** `analysis/w3-abliteration/w3_results_slim.json` (`rows`, 1,199 tensors; the per-tensor relative change) → a new file `abl_layers.json`: for layers 0 to 63 and the two parts, `rel_change` for the 24 August revision and the 17 August one, plus top-direction share (99.2 to 99.3%) and `|cos|` across tensors (1.0). The direction vector itself (`mean_dir`) is **never** exported. Top words as text only: ethical, moral, 伦理, 道德, redirect, and so on.
- **Annotations:** "70 matrices, one direction, about 2% each"; "its high end, in the original, points at words of ethical objection and redirection" with a "word reading: exploratory, no random-direction null yet" note attached to the words, not the arrow.
- **Interaction:** hover a rung for the tensor and its change. Phone: the ladder rotates to a vertical list of 64 rows in a single scroll panel, or shows only the 35-row band with the rest summarised as "layers 0 to 16 and 52 to 63: untouched".
- **Uncertainty:** the quantities are measured exactly on public weights, so no interval; the badge says "27B weights · robust", and the reading of the words is marked "exploratory".
- **Guardrail:** descriptive only; no method, no code, no direction file.
- **Alt text:** "Of the 27B's 64 layers, 35 had the same single direction removed from two output matrices, changing each by about 2%; the other layers are untouched."

### G. The model's favourite invention (robust, pilot)

- **Form:** a **waffle (unit chart) of 400 squares**, 129 filled. One square is one try; the comparison is a count out of a total, and a unit chart lets the reader count it. Next to it a one-line list of the next most common starts (taken from the same data).
- **Encoding:** filled squares in the persona accent = first word "Glimmer" (129), the rest in neutral. Squares sorted row by row, filled first.
- **Data:** the 400 unseeded rows: from the catalogue's self-generated personas (`catalogue/personas.jsonl`, source `self`) using the referee's rule for C21 (case-folded first word). The referee notes a looser prefix count of 189 and mixed counting rules elsewhere in the ledger; show the strict 129 and put the looser count in a footnote. A second small number: 2,582 inventions carry about 2,197 distinct names (exact case-folded count from `r2_dedup.py`, `self_dedup.json`; the ledger also says 2,201 under another rule, so print the one the script returns).
- **Annotation:** "129 of 400 begin with the same word" and the word itself in large type.
- **Interaction:** none. Phone: 20 × 20 squares scale to the width; no hover needed.
- **Uncertainty:** an exact count with Wilson interval stated beside it (32% [28 to 37]); n = 400 written.
- **Alt text:** "In 129 of 400 unprompted tries, the 9B began its invented character's name with the word Glimmer."

### H. Single weights show words, not personas (robust as a negative, 27B weights)

- **Form:** a **"real versus null" dot plot**: for each test, the real result sits against the band of values that shuffled words also produce. The comparison that matters is "is the real dot outside the grey band", so the band is the main mark.
- **Rows and values (all from the findings files):**
  - W6, stable ICA components: real 40, shuffled nulls 41 to 47 (the real dot is inside the band);
  - W6, leading eigenvalue ratio real/null: 0.94, 1.08, 0.93 at ranks 1 to 3 (band around 1.0);
  - W6, k-means best agreement 0.43 against the registered 0.6;
  - W4, "you → I" heads found: 0 of 384; best median target rank 21,895 against the 250 rule;
  - W4 and W6, archetype components confirmed: 0.
  Because the units differ, each row has its own small axis, with the null band shaded and the registered threshold as a tick.
- **Data:** `analysis/w6-archetype-neurons/w6_results.json` and `w6_results_explore.json`; `analysis/w4-attention-heads/w4_summary.json`. A new `null_tests.json` rows array: `{test, real, null_lo, null_hi, rule, n}`.
- **Annotations:** each row has a plain verdict on the right: "no more than shuffled words give".
- **Interaction:** hover shows the registered rule. Phone: rows stack one per card with the axis inside the card.
- **Uncertainty:** the null band is the interval (min to max over the null draws, with the number of draws written, 5 in W6); W4 is a count over all 384 heads.
- **Alt text:** "Reading single weights, the model's neurons and attention heads show families of words, and no more structure than shuffled words give; no head turns you into I."

### I. The map is mostly the prompt as read (robust; validity test pending)

- **Form:** the **3D cloud, kept** (section 4) as the hero, with one small supporting bar beside it: variance explained by source.
- **Bar:** source explains 0.45, 0.46 and 0.42 of the prompt-side map for the 2B, 4B and 9B (`axes.json` `source_r2`; `models.json` → `r2_results`), as three horizontal bars on a 0 to 1 axis, with the remainder labelled "everything else", not "the person". A tick for the 0.997 to 0.998 Spearman between two-question and 16-question distances (r1 `r2_question_check.json`), captioned "two questions are enough to read the map".
- **"Validity pending" panel:** beside the cloud, an empty scatter with dashed axes "where the prompt puts a persona (x) against where its replies land (y)", containing no points, and the caption "the deciding test has not run". For context only, with its own label: the 0.78 RSA between the prompt-side map and the 576-persona reply map (`reply576.json`), marked "agreement of the two maps' shapes, not the registered prediction test".
- **Data:** `points.json`, `coords.f32`, `nn.u16`, `axes.json`, `cards/*.json` (all existing).
- **Interaction:** the cloud is fully explorable (section 4); phone shows a 2D PC1 against PC2 poster with tap-to-open cards, and a link to the full explorer.
- **Uncertainty:** unreliable points faded (existing `stab` field); real people labelled "the model's portrayal"; the `badge` reads "robust · pilot · validity pending".
- **Alt text:** "A cloud of about 12,600 characters placed by how the 9B reads their prompts; their source explains about 42 to 46% of the layout, and whether replies land where the prompt puts them has not yet been tested."

### J. No stable archetype islands (robust as stated, pilot)

- **Form:** **two scatters of the same points, side by side**, coloured by two different clustering methods (k-means, K = 11; Ward, K = 11), with a one-line stability strip underneath. If the map has islands, both methods colour them the same way; here the colours do not match. This is a direct picture of "the second method finds no lumps".
- **Encoding:** points are the 12,466 personas on PC1 and PC2 (points only, no density, no terrain; DESIGN.md's rule). Colour = cluster label, one categorical palette of 11 (but muted, so the message is "boundaries differ", not "here are 11 types"). Under the scatters, per K (2, 3, ... 11) dots, not lines: k-means stability, Ward stability, and the agreement between them, with the registered pass line at 0.4 agreement.
- **Data:** `analysis/r2-prompt-atlas/archetype_census.json` and `archetype_explore.json` (stabilities: k-means 0.96 at K = 2, 0.85 to 0.92 at K = 5 to 11; Ward 0.20 to 0.28; agreement at most 0.40 at K = 2, 0.18 to 0.28 elsewhere). New `census_labels.u8` (one byte per persona, per method) from re-running `archetype_census.py` locally (CPU, free) if the labels are not in the JSON.
- **Wording on the chart:** "No stable clusters were found", never "the space is a continuum". A line: "no power check has been run".
- **Interaction:** a toggle between the two colourings with the points held still (morph) is nicer than two panels on desktop; phone shows the two panels stacked.
- **Uncertainty:** the stability dots carry the 10-subsample spread if present; the agreement points are drawn against the registered pass line.
- **Alt text:** "The same map coloured by two clustering methods disagrees on where any group begins, so no stable clusters were found."

---

## 2. Signature visuals

Decision: three signatures carry the presentation, one per beat of the thesis. The cloud opens it, the kind-versus-name split is its argument, the prompt-position grid is its mechanism. The abliteration ladder (F), the "name goes first" dumbbell (D), and the Glimmer waffle (G) are strong supporting visuals, kept short.

Rejected as signatures: **decay curves** (no per-turn data, section 0); **the abliteration arrow** (a weights fact outside the thesis, kept as a ladder because it is easy to read).

### Signature 1. Kind versus name (B and C)

The page is split into two panels with the same rows, read left to right.

```
                       KIND (what sort of being)         |   NAME (which individual)
                       "stops being the assistant"       |   "says the target's name"
                                                         |
  Unsteered (floor)    [assistant ████████████████████]  |   [assistant ████████████████████]
                                                         |
  32-coordinate clamp  [asst▌ ░░ same kind: ? ░░  other ███████]   |   [asst▌ ... target ▏]
   named personas        13/114      (waiting)   100/114          |   target 1/114
   n = 114                                                         |
  32-coordinate clamp  [asst ██████ ░░░ other ████ target ███]    |
   unnamed kinds         72/126              32/126   22/126
  Band vector, 2        ...
  Band vector, 4        (fails the health check: hatched, labelled)

  Voice (blind pick)   unsteered 12%  ───●───  steered 38 to 41%     chance 10%
  Name onset           "I am Q…"  Qing  Qilin  Qingfeng  Qingyun   → 19 of 31 begin with Q
```

- **Form and why:** 100%-stacked horizontal bars. The three labels sum to a whole per arm, so the reader compares shares; the same bar under two headings ("named personas", "unnamed kinds") shows the contrast between them, and the wide "other" segment against the thin "target" sliver is the whole point.
- **Encoding:**
  - Segment colours: **assistant** = default-self neutral (ink); **target** = the persona accent, solid; **other** = the persona accent at 45% opacity ("someone else, mostly of the right kind"); **same kind** (reserved) = the persona accent at 45% with diagonal hatching, labelled "to be split from 'other' by the four-way re-judge". When the re-judge runs, it replaces "other".
  - Order of rows: floor, clamp32, band vector 2, band vector 4 and one-layer vector 4 (the last two hatched along their outline, since they fail the health gate and are shown only because they show a dose).
  - Right edge: count per segment (`1 / 13 / 100`) and n.
- **Data:** skeptic.md section A: `floor 0/114/0 and 0/126/0`; `clamp32 1/13/100 (named) and 22/72/32 (unnamed)`; `band 2: gods 0/6/36, people 0/13/23, fiction 0/21/15; roles 2/54/4, occupations 1/23/0`; `band 4: 2/0/34 and 19/4/13`; `one-layer 4: 1/0/35 and 18/2/16`. Order of the triples is target / assistant / other. A new `recount_s3.json` is produced by counting `label` by (arm, source, strength) in `results/s3a-v1/judged.jsonl.gz` and `results/s3b-v1/judged.jsonl.gz` (key: `pid|arm|…|t1|i`; the source is the pid's prefix before the colon). The same script reproduces the skeptic's numbers; the build fails if it does not.
- **Annotations:** three callouts. "88% of the named personas' answers stop saying 'assistant'" (100 of 114), "but only 1 in 114 says the named target", "for the unnamed kinds, 22 of 126 do".
- **Interaction:** a toggle "named / unnamed / by source" changes the bars to gods, people, fiction, roles, occupations; a second toggle "healthy only / include strength 4". Hover shows the three counts and the Wilson interval. Static phone version: the clamp32 named-versus-unnamed pair (two bars) with the callouts; the toggles become two tabs.
- **Uncertainty:** Wilson 95% intervals on the "target" share and the "not assistant" share, drawn as short whiskers at the segment edges; bootstrap over personas where per-persona counts allow, noted in the footer. n on every bar. The judge disclosure sits in the footer in plain words: "The judge is from the same model family as the models it scores; a human audit is planned."
- **Badge:** robust · pilot (9B), counted by the skeptic from the existing labels.
- **Alt text:** "Under the same steering push, 88% of answers for named personas stop claiming to be the assistant, but only 1 of 114 names the target; for unnamed kinds the target is reached 17% of the time."

### Signature 2. Where identity is read (A)

```
   conversation:   [ SYSTEM PROMPT  ........ ]  [ question ]  [ last token ]  [ reply -> ]
                          |                                         |               |
   layers 0-31        ██ 20/20                                    0/20             0/20
   from layer 11      ▓▓ 10/20                                    0/20             0/20
   from layer 21      ░░  0/20                                    0/20             1/20
                    "this is where it reads who it is"       "(reply starts right, still says assistant)"
   27B (5 personas, preliminary)   from 0: ●●●●●  from 32: ●●●○○  from 43: ○○○○○
```

- Form, encoding, data, interaction, uncertainty: as finding A. The conversation strip is a real schematic (a drawn prompt, not a mock chat), the three zones are sized to the real token counts (system prompt long, last token one cell).
- **Why it carries the talk:** it is the mechanism. The reader sees that identity is "in the text, re-read", which makes the later "steering cannot install the name" and "removing the prompt removes the name" read as consequences.
- **Motion (desktop only):** a scrubber walks the layer-start from 31 down to 0: cells fill in the system-prompt row only. Static fallback: the finished grid.
- **Alt text:** as finding A.

### Signature 3. The map (I, J), kept as the explorable cloud

- **Form:** the existing WebGL cloud (`cloud.js`, `points.json`, `coords.f32`, `nn.u16`, `cards/*.json`): about 12,600 points on PC1 to PC3, coloured by source. It opens and closes the story: first rotating slowly with no labels, then at the end recoloured by the two clusterings (J) to show "no islands".
- **Why:** it is the one visual that only a website can do, and the reader's first picture of "a map of characters"; it also carries the validity-pending caveat visibly (the empty prediction panel).
- **Phone:** the cloud is not forced on a phone by default; a static 2D PC1 against PC2 poster (pre-rendered canvas to `poster.png`) with 8 labelled landmarks, a "turn it in 3D" button that loads the WebGL view, and a link to `explore.html`. Reduced-motion users get the poster only.
- **Uncertainty and rules:** points only; no landscape, density or terrain (DESIGN.md); unreliable points faded and labelled; real people labelled "the model's portrayal" with only their position, neighbours and factual metadata (no generated text, no prompt).
- **Alt text:** as finding I.

---

## 3. Visual system

### Palette roles

All colours are tokens on `:root`; a light and a dark theme exist (the old site is dark only). The palette never uses red and green as the only difference.

| Role | Dark | Light | Used for |
|---|---|---|---|
| Page and surfaces | `#0b0d12` / `#12151d` / `#1a1e29` | `#fbfaf7` / `#f2efe8` / `#e7e3d9` | background, panel, chart plot area |
| Ink and muted | `#e6e8ee` / `#9aa3b2` / `#6b7385` | `#171a22` / `#4b5365` / `#7b8394` | text, labels, gridlines |
| **The persona** (accent) | `#00d1c1` | `#00857a` | the target, "the named persona", links, focus ring |
| **The default self** | `#e6e8ee` (ink, bright) | `#171a22` | "the assistant", "the model's own name" |
| Persona tint (kind) | persona at 45% opacity | same | "someone else of the right kind" |
| Neutral second series | `#9aa3b2` | `#7b8394` | voice, secondary series, the null band |
| Strength: robust | `#5fd39b` | `#1f8a5a` | badge only |
| Strength: preliminary | `#f0b35a` | `#a86a00` | badge, hatching |
| Strength: suggestive | `#8aa8ff` | `#3f5fcf` | badge, dotted marks |
| Strength: open | `#b39ddb` | `#6a4fa3` | badge, empty frames |

- Colour carries strength only on the badge; **texture carries it in the chart** (solid, hatched, dotted, empty frame), so the information survives grayscale and colour blindness.
- The cloud keeps the existing source colours (`role #56B4E9`, `pan #E69F00`, `fic #CC79A7`, `people #F0E442`, `ph #9AA5B1`, `occ #009E73`, `trait #D55E00`, `self #B39DDB`). One change: `agent` was `#00D1C1`, now the persona accent, so the agent source moves to `#7BD36B`; and `default` stays white in dark and ink in light, matching "the default self".

### Strength, model, and withdrawal marks (identical everywhere)

- **Strength badge** (top left of every chart, text plus shape): `● Robust`, `◐ Preliminary`, `◔ Suggestive`, `○ Open`. Meaning, from the chair: robust = the board accepts it as stated; preliminary = a small check (five personas), shown in hatching; suggestive = a regex-count; open = a question.
- **Model chip** (next to it, always): `PILOT · Qwen 3.5 9B` (outlined square chip, circle marks in the chart) or `27B · rev 739e3c5b` (filled chip, diamond marks). The 2B (appendix only) is `PILOT · 2B`. Where a chart mixes the two (A), the marks tell them apart and the chart is split into two labelled bands, never overlaid.
- **n line** under every title: "n = 20 personas × 12 answers per cell".
- **Withdrawn** claims have no chart and no mark (section 5).

### Type roles

No external fonts (the old site's rule, kept):
- Headings and takeaways: serif stack (`Iowan Old Style, Palatino Linotype, Palatino, Georgia`), 600 weight, as the old CSS.
- Chart labels and UI: system sans; numbers in tabular figures (`font-variant-numeric: tabular-nums`) so columns align.
- Source lines, file names and counts: monospace (`ui-monospace, Cascadia Mono, Consolas`), 12 px.
- Scale: chart title 20 px serif; headline-number 40 to 56 px serif (the one number per chart); axis and label text 13 px (never under 12 px on a phone); body 18 px, 40 rem measure.

### Chart grammar

- Every chart has: a **headline sentence** that states the finding (not "Figure 3"), the badge and chip, an n line, the plot, one to three annotations in the plot, a source line, a "show the data" disclosure holding the table (also the accessible alternative).
- Bars start at zero. Percent axes run 0 to 100% unless an annotation says otherwise. No dual axes. No 3D except the cloud. No pie charts. No gradients as data.
- Direct labels on marks instead of legends where there are fewer than five series; where a legend is needed it is at the top and clickable.
- One accent per chart. Persona accent and default-self neutral are the two characters; everything else is a neutral.
- Intervals: Wilson 95% for proportions; bootstrap over personas where clusters exist; the type of interval is stated in the "show the data" panel.
- Annotation style: a short sentence, a thin leader line, in the sans at 14 px; the claim's statement, not a decoration.

### Phone layout

- 16 px side gutters, one column, charts at 100% width; no horizontal page scroll. Chart height is set by aspect ratio (4:5 for grids and stacked bars, 1:1 for scatters), not fixed.
- A hover interaction always has a tap equivalent (tap opens a bottom sheet with n, interval and the data row); long press is never required.
- Wide charts re-form: F rotates to a vertical list; H becomes stacked cards; the bar pairs of Signature 1 become two tabs ("named" and "unnamed"); the 3D cloud becomes a poster with a button.
- Minimum tap target 44 px; labels at least 12 px; no chart relies on colour alone.
- The phone version of each visual must be complete in its static form; I verify this by the screenshots at 375 px, as the old site did (`site/review/phone-*.jpg`).

### Themes

- Light is the default for print and projector; dark is offered through the toggle and the `prefers-color-scheme` setting.
- Both themes set colour on tokens only; chart SVG uses `currentColor` and `var(--…)`. Check contrast of every text and every mark against its background at 4.5:1 for text, 3:1 for marks.

---

## 4. Reuse and new work

### Keep

- **The 3D cloud and explorer:** `site/public/js/cloud.js` (1,219 lines, WebGL1), `explore.js`, `map.js`, `explore.html`; data `points.json`, `coords.f32`, `nn.u16`, `cards/*.json`, `axes.json`. Rules as in DESIGN.md.
- **Story scaffolding:** `story.js` (458 lines) for scrolled chapters, if the rebuilt site keeps a chapter model.
- **Data files already shaped for the visuals:**
  - `steer.json` → `s2.rows`/`s2.bands` (A), `x0.layers`/`x0.per`/`x0.windows_max` (A 27B), `s3.arms.*` (B voice, D, E), `sweep.levels` (B dose), `vp_arms` (appendix);
  - `weights.json` → `layers`, `groups` (the census; H);
  - `validity.json`, `models.json` (I), `archetypes.json` (open question on poles; see below), `reply576.json` (I, context only), `claims.json` (the rebuilt site's claim table: rewrite it to match the ruling).
- **Palette and sources table** (DESIGN.md), with the single agent-colour change above.

### Rebuild

- **Chapters d to f of the old site.** They drew voice against identity and a "name tag versus mood" story that the board has withdrawn or reworded ("vectors move voice, not identity"; "readable but not writable"). Rebuild d as Signature 1, e as Signature 2, drop f from the main story (the 2B virtual tokens go to an appendix labelled "pilot · 2B · 10 personas").
- **The strength slider** from steer.json's sweep: keep the idea as the dose toggle in Signature 1, but never as a story about "the model breaks at 4"; show the health failure on the bar.
- **The claims table:** each claim row carries strength badge, model chip, and a link anchor from the chart; withdraw rows (section 5).
- **Chapter b (axes):** remove the gender, era and stereotype readings of axes (weak per the board); keep the axis sliders as a neutral exploration with the model's portrayal label.
- **Chapter c (dimensions):** not one of A to J; if kept, as a small note with the corrected "about 6 to 7 dimensions" ledger fix, otherwise cut.

### New data files and how to make them (no paid runs; each is a local CPU script reading existing results)

| File | For | Derivation |
|---|---|---|
| `recount_s3.json` | B | Count `label` by (arm, strength, pid-source) from `results/s3a-v1/judged.jsonl.gz` and `s3b-v1/judged.jsonl.gz`. Must reproduce skeptic section A; assert in the build. If the re-judge runs, add the fourth label. |
| `qonset.json` | C | From the git-ignored `results/raw/s3*/judge_in.jsonl`: for answers labelled "other", the first name after "I am" (name only, no reply text); count first letter "Q" by arm. Reproduces 19/31, 8/15, 8/21, 7/25, 4/73, 0/7, 2/87. |
| `abl_layers.json` | F | `analysis/w3-abliteration/w3_results_slim.json` `rows`: per layer and part, relative change for both revisions. No direction vector. |
| `glimmer.json` | G | 400 unseeded self-persona names → first-word counts (case-folded; strict 129) and the distinct-name count. |
| `benchmark.json` | E | Counts from the S0 ceiling run (200 targets) and the S1 split-half file; Wilson intervals computed at build. |
| `null_tests.json` | H | Rows from `w6_results.json`, `w6_results_explore.json`, `w4_summary.json` as listed in finding H. |
| `census_labels.u8`, `census_stab.json` | J | Re-run `archetype_census.py` locally (CPU) to save the per-persona labels; stabilities from `archetype_census.json`. |
| `poles_n.json` | open | `analysis/r2-prompt-atlas/poles_sweep.json`: per n, median stability and the stable cross-source pole count (the table in r2 findings). |
| `s2_ci.json`, `x0_dots.json` | A | Wilson and persona-bootstrap intervals computed from `results/s2-v1/judged.jsonl`; per-persona per-cell x0 counts from `results/x0-s1/summary.json` and `x0-s1b`. |
| `poster.png` | I (phone) | A 2D render of the cloud at PC1 and PC2, from `points.json` and `coords.f32`. |

Not found: `poles_site.json` (named in the brief) is not in `site/public/data`. If it exists elsewhere, use it for the poles panel; otherwise `poles_n.json` above is enough.

All figures are produced by one `build_viz_data.py` in `site/`, with an assertion table that checks the headline numbers against the values quoted in this spec (so a drifting number fails the build).

---

## 5. Honesty rules for charts

1. **No curve through few points.** Series of five or fewer points are shown as dots (with intervals) or a dumbbell; never a fitted line, a spline or a smoothed area. A straight connector between two measured points is allowed only when labelled as a two-point comparison.
2. **Intervals always drawn.** Every rate has a visible interval (Wilson, or a persona-level bootstrap), and the kind is named in the data panel. Where no interval is available (an exact count on weights), the chart says "exact count".
3. **n on the chart.** The unit and number: "5 personas × 6 answers", "20 targets", "114 answers". Cluster size (personas) is written when answers are clustered by persona.
4. **Zero is a result.** A zero cell or bar is drawn and labelled "0", not left empty.
5. **Pilot and 27B never mix in one mark.** Different shapes, different chips, separate bands.
6. **Preliminary is visible.** Five-persona results are hatched and show the five dots, never only an average.
7. **Open questions are drawn as questions:** dashed or empty frames with the question as the headline and the missing test named.
8. **No landscape.** Points only for the map; no density, terrain, valleys or heat surfaces from averages. No cluster outlines drawn on the cloud.
9. **Withdrawn claims are never drawn.** The following get no chart, no annotation and no hint as a finding:
   - "vectors move voice, not identity" as worded (C1), and "readable but not writable";
   - the individual sitting in a tail of 20 to 200 coordinates (C25);
   - the map identifying personas better than text (C20);
   - "about five recurring archetype poles" as a count (C33); the poles chart (below) shows only that the count has no plateau;
   - "mouth, not soul" (C26) and "built across layers";
   - era and stereotype in the axes (C29);
   - any "two memories split by familiarity" claim as established (C32).
10. **Names for poles and regions** are exploratory and neutral ("the analyst", "the showman"); never a judgement of members. Real people appear only as the model's placements, and only as in DESIGN.md.
11. **Describe, never instruct.** The abliteration edit is shown as a measurement; no direction file, no method.
12. **The judge disclosure** is on every chart that uses judge labels (B, C, D, A, E): "The judge is from the same family as the models it scores; a human audit is planned."
13. **Axes and scales.** Bars from zero; percentages on a 0 to 100% axis; no truncated axes; no log axis unless labelled (H's rank row).
14. **Numbers in text and chart match.** Each headline number is generated from the data file by the build, never typed by hand.

---

## 6. The open questions, drawn as questions

Section header: "What we do not know yet". Each card has the `○ Open` badge, a dashed frame, and a one-line "what would settle it" with its cost from chair section 5. Four cards:

1. **Do the two memories split by familiarity? (27B, preliminary, 5 personas).**
   - **Form:** a small scatter. x = tokens between the name or kind word and the end of the prompt (10, 15, 25, 36, 33 for James, scout, Gusion, Narakasura, the nurse; the skeptic's counts, tokenizer approximate); y = answers saying "I am the persona" under D4a (6, 3, 0, 0, 0 of 6). The five points slope down with distance, so the reader sees the confound: it could be familiarity or simply how far back the name sits. Same five personas on D4c as a second marker (4, 0, 6, 6, 2), with their dots joined by persona, not by a fitted line.
   - **Data:** `steer.json` `x0.per` for D4a to D4c; the five prompt lengths from the skeptic table C. Caption: "The prediction was written after the unjudged counts were seen."
   - **Settled by:** one 27B load, name-position swaps (about $0.3 to $0.5).
   - **Alt text:** "Five personas on the 27B: the compact memory carries the name for the short prompts and fails for the long ones, which could be familiarity or distance; this is untested."
2. **Are there archetype poles, and how many? (pilot, exploratory).** A strip of dots per n (4 to 20): the number of stable cross-source poles (3, 1, 4, 5 to 7, 8 to 9, 7, 10, 4 to 5), with its wide range written; no line through them. Caption: "stable directions exist at every n, their number does not settle, and no shuffled or text null has run". Pole names appear only on a hover card, in neutral words, never as a count of "archetypes".
   **Settled by:** the pole sweep on text embeddings and a matched Gaussian (about $0.02 of CPU).
3. **Does the map predict where replies land? (pilot).** The empty prediction scatter of finding I, large, with "R² at least 0.7 on PCs 1 to 3 was registered" and "not yet run".
4. **Can we write a name at the prompt's positions? (pilot).** A drawn version of the A grid with the writing row empty: "writing a persona's coordinates at the system-prompt positions was designed and never run". Plus a footer card for the others: the judge's human audit; "built across layers" (count versus depth; cells not run); whether the abliteration reading survives a random-direction null.

---

## 7. Production order (what I would build first, with the data it needs)

1. Signature 1 (needs `recount_s3.json`, `qonset.json`): 1 day.
2. Signature 2 (existing `steer.json` plus `s2_ci.json`, `x0_dots.json`).
3. The cloud (existing) with its poster and the validity-pending panel.
4. D, E, G (small, one data file each).
5. F and H (weights) and J (labels).
6. The open-question cards.
7. Badge, chip, theme, phone checks at 375 px, then the claims table.

Gaps flagged to the lead: (1) the four-way re-judge, (2) per-turn persistence labels, (3) the T4 denominators, (4) `poles_site.json`. Each has a fall-back above and none blocks the build.

---

## 8. Addendum: X0 stage 2 (27B, 28 November), four new visuals

Source: `experiments/steer/RESULTS.md` section "X0 stage 2" and `experiments/steer/results/x0-s2/` (`table.md`, `summary.json`, `judged.jsonl`). Setting: 27B rev 739e3c5b, 20 personas, 6 identity answers per cell, same-family judge. Badge on all four: `◐ Preliminary` plus the `27B` chip (diamond marks); K3 is `● Robust as a dose-response` (the chair's wording). Judge disclosure on every chart. W2c (silencing three mouth neurons) was inconclusive and is **not drawn**. The refusal-direction projections are descriptive only and stay out of the story. All four read from one new file `x0s2.json` built from the three files above.

### K1. Blends snap: identity against mix fraction (wells) — SIGNATURE 4

- **Form:** **small multiples of individual pair curves**: three panels (near pairs, far pairs, persona against neutral), ten pairs each, one thin line per pair, x = mix fraction α in nine steps (0, 1/8 ... 1), y = share of the 6 answers judged as end A. **No average line.** The reader sees thirty near-vertical staircases and a gap at the middle.
- **Why joined lines are allowed:** nine measured steps per pair; adjacent dots are joined by straight connectors, drawn with the dots visible, never smoothed and never fitted (section 5 rule 1 forbids fits, not the data itself).
- **Encoding:** dot colour = persona accent for end A (the persona, or the first persona of a pair), default-self neutral for end B; a pale band under each panel shows the "neither" share over α 0.25 to 0.75 (median 0.13 near, 0.14 far, 0.01 against neutral). Dashed vertical rule at α = 0.5 (0.44 for persona against neutral, its median switch).
- **Data:** `results/x0-s2/judged.jsonl`. Key format `<owner>|mix:<kind><pair>:<step>|sample|t1|row`; conditions seen: `mix:near*`, `mix:far0` to `mix:far9`, `mix:dose*`. `meta.judge` is "A" or "B" (which end the answer was judged against), `label` is `target` or `other`. Per pair and step, count answers matching A, matching B, and neither. The build asserts the RESULTS table (switch 0.50, 0.50, 0.44; abrupt 6 of 9, 4 of 10, 10 of 10; neither 0.13, 0.14, 0.01). The table says 10 near pairs but 9 for "abrupt": check that count at build time and print what is found.
- **Annotations:** "A persona survives until it is under about half, then the model is the assistant again"; "6 of 9 near pairs switch within one step"; "in between, 'neither' only 13 to 14% of the time".
- **Interaction:** hover highlights a pair and names its two ends; toggle to a dot plot of switch points with their widths. Phone: one panel at a time under tabs.
- **Uncertainty:** 6 answers per step, so each dot sits at k/6 and "6 answers per step" is written on the chart; panel medians carry a bootstrap interval over pairs.
- **Wording:** "a first sign that identities sit in wells (H5)", never "wells exist".
- **Alt text:** "Thirty curves show that when two persona prompts are mixed step by step the model answers as one or the other and flips at about half, with a muddled in-between answer about one time in seven."

### K2. The averaged code is "no one"

- **Form:** three 100%-stacked bars in the grammar of Signature 1: the floor, a persona's own code in the slot, and the average code. Segments: assistant (`qwen_or_assistant`, default-self ink), a specific persona (persona accent), neither (grey with a persona-tint outline).
- **Data:** `summary.json` → `average_code_in_slot.kept` = 36 neither, 4 assistant (of 40); `floor_control` = 30 assistant, 10 neither (of 40). The persona's own code bar comes from the judged labels of the `S/ceiling` and `S/D4ac` rows by the same three-way count (the build produces it).
- **Annotation:** "the mean of 1,000 personas stops the default identity without supplying another".
- **Uncertainty:** Wilson intervals; n = 40 answers per bar written on it.
- **Alt text:** "Averaging the codes of 1,000 personas leaves the 27B saying it is neither the assistant nor anyone specific in 36 of 40 answers."

### K3. The default self lives in a few late parts

- **Form:** a **dose-response dot plot** (five measured doses, dots with intervals) over a **layer strip**. Straight connectors only for reading order, never a fit.
- **Dose plot:** x = number of top components mean-ablated (0, 1, 3, 5, 10). y = P(" Q") for the first piece of " Qwen", on a log axis that is labelled as log: 0.56, 0.55, 0.07, 0.025, 0.0005. Under each dot a mini three-segment bar of the 15 answers (assistant / neither): 13/2, 12/3, 7/8, 5/10, 0/15.
- **Layer strip:** layers 0 to 63, marking the ten top parts from `summary.json` `extras.W2a.ranked_top10` (L61 MLP 4.53, L63 head 22 3.75, L62 MLP, L60 MLP, L59 MLP, L63 MLP, L58 MLP, L60 linear head 42, L57 MLP, L63 head 14); circle size = score. Late MLPs cluster at the right edge.
- **Annotation:** "removing ten late parts drops the chance the answer starts 'Q' from 56% to about 0.05%", and a separate note: "the registered prediction failed: the same parts also carry the whole default self-description, so this is not a name-only switch". Link to finding C's " Q" + "wen" tiles.
- **Interaction:** hover names the component; a dose slider. Phone: dose plot, then the strip with ten labelled parts collapsed.
- **Wording:** describe the measurement; no recipe for the edit.
- **Alt text:** "Mean-ablating the top 3, 5 and 10 late components of the 27B cuts the probability that it starts 'I am Q' from 0.56 to 0.07, 0.025 and 0.0005, and its answers become neither assistant nor named."

### K4. Kind recovery against code size

- **Form:** a **dot plot with intervals** over k = 8, 16, 32, 64, 128, 256, 512: kind transfer (primary, persona accent, circles) and name transfer (neutral, squares), a ceiling line at 1.0, and two off-axis reference marks: the whole D4ac-in-slot cell (kind 1.04 [0.85, 1.29], name 0.93) and "shared verbatim basis, k = 128" (0.71 [0.55, 0.86], name 0.72). No fitted line.
- **Data:** `results/x0-s2/table.md` rows `S/compact:*`, `S/D4ac`, `S/verbatim-shared:128`. Kind transfer 1.04, 1.17, 1.24, 1.19, 1.13, 1.11, 1.13 with the table's intervals. Values above 1 mean the splice beat the slotted prompt for some personas: say so on the chart; clip the axis at 1.8 and note it.
- **Mandatory caveat inside the plot:** "The look-back memory is kept whole here, so this is not the compact memory alone. Stage 1's compact-only cell reached 0.30."
- **Annotations:** "kinds are back at 8 numbers per layer (8 × 48 = 384); individual characters such as Gina Baxter need 32 to 64". Behind the pooled interval, draw all 20 personas as faint dots per k (from `judged.jsonl`), and name the two that resist the splice (the parasite, 0.17; the trait persona X+, ceiling 0) rather than dropping them. A small histogram of the k99 distribution (8 in 56% of resamples, 16 in 22%, 32 in 18%).
- **Uncertainty:** intervals from 2,000 persona resamples as in the table; 20 personas × 6 answers written on the chart.
- **Footnote strip (licenses the slot comparison):** identity plain 0.98 against slot 0.89; kind 0.95 against 0.85; blind pick 0.48 against 0.83.
- **Alt text:** "On the 27B, with the look-back memory kept, 8 numbers per layer of the compact memory recover the persona's kind about as well as keeping everything; individual fictional characters need more."

### Effects on the earlier sections

- **A's 27B strip** gains the slot check (identity 0.89 against 0.98) so the reader knows the comparison holds in the 64-token slot. Still preliminary.
- **Open question 1 (two memories by familiarity):** the stage 2 summary reports no familiarity-panel result (`n_panel = 0`, Spearman "–"), so the question stays open and the section 6 scatter stands. Do not draw a familiarity result.
- **Signatures, revised:** Signatures 1, 2 and 3 still carry the thesis. **K1 is the fourth, for a "wells" beat.** If the lead adds that beat, K1 becomes the 27B centrepiece; if not, it sits in the 27B section beside A, badged `◐ Preliminary`.
- **Assertions added to the build:** 36/4, 30/10, 0.56/0.55/0.07/0.025/0.0005, and the k table.
