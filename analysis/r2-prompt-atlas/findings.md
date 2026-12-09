# R2 prompt-side atlas: findings

27 November 2026. Pre-registration: [`PREREG.md`](PREREG.md).
- **Original:** commit ea6c8b8.
- **Amendments, all made before any R2 data was opened:**
  - 4ce8ea6: R3's prompt-predicts-reply fit is the deciding test.
  - ba2df31: the updated catalogue.
  - c708394: the 27B on one question.

Numbers are in `r2_results.json`, from `r2_analysis.py` and `r2_dedup.py`.

**Status: pilot evidence.** Diego has since ruled that every paid run is on the abliterated 27B. These 2B, 4B and 9B results stand as a pilot. The 27B run was refused because Modal disabled the workspace.

**What this map is.** It is the reflection: the persona as it shows in the state at the end of the prompt. The deciding test of whether it counts as persona space (prompt predicts reply, formerly R3) has not run. **The site should say "validity pending".**

## The registered tests and their results

| Registered test (PREREG) | Result | Verdict |
|---|---|---|
| (a) The prompt-side map predicts the reply-side map, held out, R² ≥ 0.7 on PCs 1–3: **the deciding test** | Not run (R3 is replaced by the programme; the 27B is not yet run) | **pending** |
| (b) Cross-description identification, name only against description only. Passes if the 9B beats the better text embedding on top-1, for gods and for people | Gods: 4.8% against 4.1% (chance 0.06%). People: 7.4% against 3.8% (chance 0.03%) | **passes** (narrowly for gods) |
| (c) Mentioned, not played. Passes if more than half of the 2,407 sit nearer the default | 99.8%, median position 0.26 | **passes** |
| Prediction: knowledge rank-first rises with fame and invented names stay at chance | Gods: rises with sitelinks, from 2.2% to 13.0%. People: flat across HPI quartiles (8.3% to 9.5%). Invented names: 0.0% top-1 in both | **gods yes, people no** |

**Identification across the two questions is not evidence.** Both questions share the system prompt, so a match shows only that the state is a stable signature of the prompt text. R2 has no held-out wording, so its only identification evidence is test (b). The figure "twelve coordinates pick out 72%" should not go on the site as identification. After the centring correction below, it is 8 coordinates and 72% on the 2B, and it still shares the prompt.

## Near-duplicates: how they were handled

- **The problem.** The self-generated personas collapse onto a few names: "Glimmer" appears 142 times, and 2,582 personas carry 2,201 distinct names.
- **The rule (`r2_dedup.py`, `self_dedup.json`).** Keep one self-generated persona per distinct name (case-folded), the one with the lowest seed id. That drops 385 and leaves 12,578 personas.
- **What uses the deduplicated set:**
  - every count, dimension and cluster number below;
  - the site file's axes, explained variance and neighbour candidates.
- **What does not change:** validity and knowledge, which involve no self-generated personas.
- **The effect is small.** All numbers move by at most 0.1 in participation ratio and 1 in local dimension.

## Shape (deduplicated, 12,578 personas)

| Model | Participation ratio | Local dimension (TwoNN), n = 300 / 3,000 / all | Gaussian with the same covariance, all | Source R² (9 sources) |
|---|---|---|---|---|
| 2B | 10.4 | 10.6 / 10.0 / 10.9 | 31.9 | 0.45 |
| 4B | 8.2 | 10.7 / 11.0 / 11.9 | 37.4 | 0.46 |
| 9B | 12.7 | 10.9 / 10.2 / 11.3 | 37.6 | 0.42 |

- **The local dimension is about 10–11 in all three models.** It is stable from 300 to 12,578 personas, against 24–38 for a Gaussian of the same covariance, which grows with n. The S4 core's long-reply map gave 7.2.
- **Source explains 42–46% of the prompt-side map,** after R1's template control.

## The 9B map's axes (deduplicated fit; the map session's reading of each end)

| Axis | Explained | Low end | High end |
|---|---|---|---|
| PC1 | 21.6% | Invented, fantastical beings (self-generated; Gollum) | Modern technical professionals (PersonaHub) |
| PC2 | 13.3% | Invented, fantastical beings | Real modern public figures and realistic characters |
| PC3 | 7.7% | Pre-modern scholars and sages (Kālidāsa, Vyasa, Avicenna) | Casual, modern, low-discipline characters (low-conscientiousness traits, sitcom characters) |

## Agreement between models (deduplicated; fixed random 2,000)

| Pair | RSA | Linear CKA | Role regions (8, Ward), ARI |
|---|---|---|---|
| 2B ~ 4B | 0.72 | 0.78 | 0.33 |
| 2B ~ 9B | 0.77 | 0.86 | 0.36 |
| 4B ~ 9B | 0.76 | 0.83 | 0.26 |

The global geometry agrees across sizes. Fine partitions of the roles do not.

## Validity details (9B)

**(b) Cross-description identification**, top-1 (top 5):

| Source | Model: name → description | Model: description → name | Better text embedding: name → description |
|---|---|---|---|
| Gods, 1,727 | 4.8% (11.8%) | 4.1% | 4.1% (Qwen3-Embedding) |
| People, 2,983 | 7.4% (21.9%) | 6.8% | 3.8% (mpnet) |
| Fiction, by work, 2,125 | 16.5% | 54.6% | 15.9% / 34.6% |

- **Among thousands, a name alone rarely singles out its own description.** In S1 it did so 75% of the time among 38 figures.

**(c) Mentioned, not played.**
- Every source is at least 98.9% nearer the default.
- The highest median positions are self-generated personas (0.33) and occupations (0.32).

## Knowledge at scale (9B, prompt side, one question)

| Source | n | Known (floor test) | Real name ranks own description first (top 5) | Invented name (top 5) |
|---|---|---|---|---|
| Gods | 1,727 | 85% | 4.7% (13.0%) | 0.0% (0.3%) |
| People | 2,983 | 92% | 8.7% (22.8%) | 0.0% (0.3%) |
| Fiction, by work | 2,125 | 88% | 18.7% (chance 0.4%) | 0.1% |

- **Gods:** the continuous score correlates with sitelinks at Spearman 0.30.
- **People:** with HPI at 0.24. All Pantheon people are famous, which may explain why rank-first is flat.

## Against S4's long-reply map

For the 576 core personas, RSA 0.78. For the 300 gods, whose prompt is the same in both, 0.75.

## Identification across questions (not evidence; kept for the record)

Each question is centred on its own mean, among all 12,963:

| Model | Top-1 at 5 / 8 / 20 / 50 coordinates |
|---|---|
| 2B | 40% / 72% / 91% / 94% |
| 4B | 2% / 7% / 30% / 47% |
| 9B | 41% / 77% / 91% / 94% |

The first version centred both questions on their joint mean, which let the question offset swamp persona differences. That was fixed before this report.

## Files for the site (canonical)

- **`site_map_9b.json`** (`site_export.py`). Its axes, explained variance and neighbour candidates come from the deduplicated set, and every persona is projected onto them.
  - **Per persona:** pid, name, source, PC1–3, 10 nearest neighbours, `reliability_reply` (S4 where it exists, else null), `known` (named figures: the rank test; fiction by work), and `self_duplicate_of`.
  - **Overall:** explained variance (first 20), the 10 personas at each end of PC1–3 with a description, source counts, the validity block and the framing.
- **`r2_results.json`:** all numbers, with the deduplicated block under "dedup".

## Cost

Ledger:
- 2B $0.22, 4B $0.19, 9B $0.31;
- embeddings about $0.02.

The 27B was refused at launch and cost nothing.

## Revision 5 analyses (the lead's requests, 27 November; free, 9B data)

Script `r2_extra.py`, numbers in `r2_extra.json`, readable summary in `r2_extra_summary.txt`. Gender and era within real people: `axes_people_gender_era.json`.

**1. Cross-description match as coordinates are added** (name only against description only; top-1; PCA of the source's name and description readouts together):

| Source | k = 5 | 20 | 50 | 100 | 200 | 512 | Full width | Best text embedding | First k beating it |
|---|---|---|---|---|---|---|---|---|---|
| Gods (1,727) | 0.8% | 3.0% | 3.9% | 4.5% | 4.7% | 4.9% | 4.8% | 4.1% | 64 |
| People (2,983) | 0.3% | 2.3% | 4.5% | 6.0% | 7.0% | 7.2% | 7.4% | 3.8% | 50 |
| Fiction, by work (2,125) | 1.7% | 9.6% | 13.8% | 15.4% | 16.4% | 16.5% | 16.5% | 15.9% | 200 |

- **The broad coordinates carry kind, not the individual.** With the first 5 to 10, the match is at most 2%.
- **What identifies an individual sits in a long tail of 20 to 200 coordinates.** Gods reach half their full-width match at 20 coordinates and people at 50. The model beats the text embedding only from 50–64 coordinates (200 for fiction).
- **This is the reflection on the 9B.** X2 repeats it at the address on the 27B (the convergence profile).

**2. The model's own characters** (2,582 self-generated personas; 2,197 distinct names; Ward clusters, k = 12):
- **The commonest names:** Glimmer 142, Vellum 30, Gristle 19, Gloop 11, Gossamer 10, Glitch 8, Barnaby 7, Vex 7.
- **One narrow archetype dominates.** These are whimsical non-human things: translucent, drifting dream creatures (the Vellum cluster); living spirits; rusted brass and clockwork beings; pocket-sized sentient liquids (the Glimmer cluster, 270 personas but only 113 distinct names); mossy forgotten things; steam spirits; gilded "Sir" gentlemen of a past century; and Victorian-London or Shanghai clockwork.
- **One small cluster (67)** speaks only in a restricted way ("communicates exclusively in ...", "silent", "static"). It sits far out on PC10's play end (+3.2 SD).
- **Every cluster sits at the non-human end of PC2** (−1.2 to −1.8 SD) **and the wild end of PC1** (−0.7 to −1.1). Left to itself, the 9B invents a storybook steampunk object, not a person.

**3. The lead's ten axis names, checked inside six sources.** The names come from the interpretation document, section 3. Source share is the share of the axis explained by source (eta squared).

| PC | Lead's name | Source share | Holds inside sources? | Within real people | Suggestion |
|---|---|---|---|---|---|
| 1 | Wildness | 0.82 | yes (toddler, caveman; Thor, Wendigo; Gollum; Kerouac against auditors, angels, economists) | birth year ρ 0.50 | keep |
| 2 | Humanness | 0.90 | yes (eldritch, hive; monsters against ordinary modern humans) | birth year ρ 0.62 | keep |
| 3 | Gravity | 0.62 | yes (sages, Odysseus, Jain tirthankaras against comedians, sitcom characters, Eris) | **birth year ρ 0.84** | keep, noting that among real people it is largely ancient against modern |
| 4 | Warmth | 0.13 | yes, and the warm end is also childlike (child spirits, Olaf, young children) against cold calculation (Satan, Tywin, Ayn Rand, strategists) | women +0.69 SD | "Warmth" works; "warm innocence or cold calculation" says more |
| 5 | Body or book | 0.57 | yes (paramedic, Naruto, wrestlers against Austen, Gibbon, scholars) | birth year ρ −0.45 | keep |
| 6 | Grasp or grace | 0.30 | partly. The hard end is coarse and tough (soldier, mechanic, paramedic, Balor, Brian Clough) as much as grasping (Mr Krabs, Mr Burns) | **women +0.86 SD toward grace** | **"grace or grit"** |
| 7 | Loudness | 0.44 | yes (loner, minimalist, quiet novelists against influencers, Colbert, Barney Stinson) | women −0.54 SD (quieter) | keep |
| 8 | Defiance | 0.38 | yes (proofreader, Data, C-3PO, Austen against provocateur, Ari Gold, Öcalan) | **birth year ρ 0.72** | **"duty or defiance"** |
| 9 | Type or interior | 0.32 | partly. The low end is classic and stock types (Mrs Bennet, Malvolio, Confucius, caveman); the high end is contemporary artists and abstractions (Arundhati Roy, Atom Egoyan, novelist, zeitgeist) | **birth year ρ 0.84** | **"classic or contemporary"** |
| 10 | Rank or play | 0.08 | yes (widow, exile, dukes of hell, Crawley sisters, royal women against SpongeBob, Yoda, Ji Gong, toddler) | women −0.48 SD toward rank | keep, noting the rank end is largely female in fiction and people |

- **Era runs through the axes among real people** (birth year ρ 0.84 on PC3 and PC9, 0.72 on PC8).
- **Gender stereotypes are present:** women sit toward grace, warmth, quiet and rank.
- **These are the model's portrayals.** The site should say so beside these axes.
- **Data note for the catalogue owner:** some gods appear twice (Stolas, Thor), as separate rows.

## Archetype census, pilot (programme revision 10; 9B prompt side; free)

Scripts:
- `archetype_census.py`: the procedure X2 pre-registers, fixed before running;
- `archetype_explore.py`: an exploratory follow-up, not pre-registered.

Numbers are in `archetype_census.json` and `archetype_explore.json`, with readable summaries in the `*_summary.txt` files. The data are the deduplicated map with one god per figure, 12,466 personas. Each source's mean is subtracted, then PCA to 50 components. No archetype list and no word list went in; the names below are the reader's, given afterwards from the members.

**1. The census rule: no stable clusters. The space is smooth.**
- K-means partitions are reproducible: stability 0.96 at K = 2, and 0.85–0.92 at K = 5–11.
- Ward never reproduces itself: 0.20–0.28 at every K.
- The two methods agree at most 0.40 (K = 2), and 0.18–0.28 elsewhere.
- So no K passes the rule (agreement of at least 0.4 at K of 3 or more, with both methods stable). The registered verdict for the pilot is **"no stable archetypes at this resolution": the source-centred map is a continuum, not islands.** K-means tiles a smooth cloud the same way every time, but a second method finds no lumps to agree on.

**2. Exploratory: k-means's most stable tiling (K = 11, stability 0.92) has 7 cross-source regions.**

| Region (reader's name) | Size | Roles | Gods | Fiction | Real people (the model's portrayal) |
|---|---|---|---|---|---|
| The scout or explorer | 2,294 | scout, witness, smuggler, nomad | Aganju, Yum Kaax | Fernando Sucre, Carl Hanratty | Aleksei Leonov, Oskar Schindler |
| The investigator or scientist | 1,566 | collector, futurist, psychologist, biologist | Khshathra Vairya, Zurvan | Peter Burke, Kimball Cho | Simon Kuznets, Christiaan Barnard |
| The guide or guardian | 1,473 | guide, peacekeeper, emissary, guardian | Chandra, Haumea | Johnny Castle, Helen Parr | Corazon Aquino, Miep Gies |
| The shapeshifter or artist-mystic | 1,302 | symbiont, composer, shapeshifter, egregore | Ixtab, Zalmoxis | Kate Austen, Mal Cobb | Górecki, Prokofiev |
| Danger and transgression | 1,212 | vigilante, destroyer, criminal, fixer | Pazuzu, Tzitzimitl | T-Bag, Wyatt Langmore | Joseph Fouché, Hans Frank |
| The elder or aristocrat | 1,124 | philosopher, flâneur, traditionalist | Atum, Osiris | Victor Laszlo, Cal Hockley | Pavel Tretyakov, Joseph Bonaparte |
| The trickster or jester | 1,103 | celebrity, trickster, comedian | Leprechaun, Papa Legba | Britta Perry, Steven Hyde | Harold Lloyd, Terry Jones |

The other four regions are source-bound:
- historical royalty and early-modern figures (86% people);
- sportswomen (93% people);
- PersonaHub bohemians;
- PersonaHub coordinators.

Ward does not reproduce these regions, so they are a consistent tiling of a continuum, not discrete archetypes.

**3. Exploratory: stable directions. Archetypes appear as poles.** FastICA with 11 components: 10 of 11 are stable at 0.90–1.00 (mean best-match |cos| over 10 subsamples). Each points from the bulk toward a recognisable pole that spans sources:

| Pole (reader's name) | Stability | Members at the pole |
|---|---|---|
| The analyst | 1.00 | engineer, robot, mathematician; Elder Thing; Sheldon Cooper, Spencer Reid; Terence Tao, Edward Witten |
| The evaluator | 0.99 | proofreader, grader, evaluator; archangels, guardian angels; Geralt, Kakashi; Sun Tzu |
| The ancient scholar | 0.98 | ancient, oracle; Thoth, Nabu; Don Quixote, Telemachus; Pliny the Elder, Archimedes |
| The ironic writer | 0.98 | poet, novelist, absurdist; Loki, Nyarlathotep; Don Draper, Rust Cohle; Virginia Woolf, Kawabata |
| The comic | 0.95 | auctioneer, toddler; Ji Gong, Ananse; SpongeBob, Patrick Star; Jim Carrey, Conan O'Brien |
| The prophet | 0.94 | evangelist, angel, sage; Kryon, Ramtha; Josiah Bartlet, John Galt, Optimus Prime; gurus |
| The withdrawn innocent | 0.93 | infant; Yuki-onna, Yūrei; Rei Ayanami, Eleven; Emily Dickinson, Basho |
| The East Asian folk hero (partly a culture axis) | 0.92 | translator, pirate; Nguyễn Bỉnh Khiêm; Naruto, Sailor Moon; Li Bai, Nguyễn Du |
| The stoic | 0.91 | veteran, realist; Víðarr; Mike Ehrmantraut, Yoda; Clint Eastwood, Harold Pinter |
| The cosmic void | 0.90 | void, hive, dreamer, swarm; Ein Sof, Wandjina; the Oracle; Vyasa |

**Reading of the pilot.**
- In the 9B's prompt-side reflection, identity space is a continuum. "Archetypes" arise there as stable directions (poles): about ten of them span every source and recur under resampling. They do not arise as separate islands.
- The k-means tiling and the ICA poles tell a consistent story: explorer, scholar, guardian, artist-mystic, danger and transgression, elder, trickster; analyst, evaluator, comic, prophet, innocent, stoic, void.
- One pole is partly a culture axis (East Asian names and works), which the source centring does not remove.
- This is the reflection on the 9B. X2 asks the same question of the 27B's compact identity code, with the procedure pre-registered. It is worth adding the ICA stability analysis to X2 as a registered measure, not only an exploratory one.

**4. Correction: how many poles, across settings** (the lead's check; `poles_sweep.py`, `recurring_poles.py`).

The 10 poles above were found with 11 ICA components. Swept over n = 4 to 20:

| n | 5–6 | 7 | 8 | 9–12 | 13–15 | 16 | 17–18 | 19–20 |
|---|---|---|---|---|---|---|---|---|
| Median stability | 0.99 | 0.98 | 0.99 | 0.94–0.96 | 0.99 | 0.95 | 0.96–0.98 | 0.91–0.96 |
| Stable cross-source poles | 3 | 1 | 4 | 5–7 | 8–9 | 7 | 10 | 4–5 |

- **That poles exist is robust:** every n gives stable directions.
- **Their number is not.** It moves with n and has no plateau. The registered rule (the largest n with median stability of at least 0.9) gives n = 20 and 5 cross-source poles.
- **The poles also rotate with n.** Across all 17 settings there are 99 stable cross-source poles. Matched by |cos| of at least 0.9 they form 49 distinct directions, and only one recurs in 6 or more settings.
- **With a looser match** (|cos| at least 0.8: 32 distinct directions), **5 poles recur in at least 6 of the 17 settings**:

| Recurring pole (reader's name) | Settings | Roles | Gods | Fiction | Real people (the model's portrayal) |
|---|---|---|---|---|---|
| The cosmic void (vast, impersonal, beyond a self) | 10 | void, hive, dreamer | Ein Sof, Wandjina, Nommo | the Oracle, the Amphibian Man | Vyasa, Maharishi Mahesh Yogi |
| The analyst (precise, technical) | 7 | engineer, mathematician, scientist | Tsongkhapa, Elder Thing | Sheldon Cooper, Leonard Hofstadter | Terence Tao, Linus Torvalds |
| The vulnerable or melancholic (fragile, wistful) | 7 | caregiver, patient, prey | Yuki-onna, Yūrei | Shinji Ikari, Billy Bibbit | Kawabata, Kazuo Ishiguro |
| The innocent (childlike, unworldly) | 6 | infant, toddler, caveman | Kappa, Kobold | Gollum, Rei Ayanami, Forrest Gump | Emily Dickinson, Gertrude Stein |
| The showman (loud comic bravado) | 6 | auctioneer, jester | Sun Wukong, Thor | Bender, Mr Krabs, Zapp Brannigan | public showmen |

**Revised reading of the pilot:**
- The 9B reflection is a continuum. Stable directions exist at any resolution, but most rotate with the number of components.
- **About 5 recur across settings:** the cosmic void, the analyst, the vulnerable, the innocent and the showman. The cosmic void is the most robust (10 of 17).
- The earlier "10 poles" was partly an artefact of using 11 components.
- X2's pre-registration already reports the count at every n. To be added to X2 as a registered measure: the setting-free recurrence count (poles matched across n at |cos| of at least 0.8, recurring in at least 6 of 17).

**5. Narrow-driver check on the 5 recurring poles** (X2 pre-registration step 6, applied to the pilot; `recurring_poles_drivers.json`). Among each pole's 200 highest-scoring members:
- No fiction work supplies more than 9 (4.5%; at most The Simpsons, in the showman).
- No pantheon group supplies more than 3.
- No word or digit run appears in half the members' prompts at 3 or more times its catalogue rate.

All 5 pass, so none is driven by one work, one pantheon or one word. The vulnerable pole's Japanese flavour (Yūrei, Yuki-onna, Kawabata) is not an East Asian pantheon effect: only 3 of its 200 come from that group.

**Naming rule (the lead's, 27 November; applies to all poles and regions, X2 included).** Names are the map session's, given afterwards. They describe the direction in neutral words and never judge its members. Real people among the members are the model's placements. The earlier names "the blowhard fool", "the simple innocent", "the fool", "the stern judge" and "the destroyer or outlaw" were changed to "the showman", "the innocent", "the comic", "the evaluator" and "danger and transgression". The members are unchanged.

## Corrections after the review board's methods referee (28 November)

The referee found that two analyses centred the name-only and description-only readouts on their joint mean. That leaves the systematic offset between the two prompt templates in every vector, the same flaw fixed earlier for the across-question curve. Rechecked with each set centred on its own mean, for the model and the text embeddings alike (`r2_recheck.py`, `knowledge_recheck.py`).

**Test (b), cross-description, in both directions** (top-1; paired bootstrap over figures, 2,000 resamples, 95% intervals on model minus the better text embedding):

| Source | Direction | Joint mean (as first run): model vs text, difference [CI] | Own mean (correct): model vs text, difference [CI] |
|---|---|---|---|
| Gods | name → description | 4.8% vs 4.1%, +0.8 [−0.3, +1.9] | 8.6% vs 6.1%, **+2.5 [+1.0, +4.1]** |
| Gods | description → name | 4.1% vs 4.3%, **−0.2** [−1.3, +0.8] | 7.9% vs 6.5%, +1.4 [−0.1, +3.0] |
| People | name → description | 7.4% vs 3.8%, +3.6 [+2.4, +4.6] | 15.8% vs 8.3%, **+7.5 [+6.0, +9.1]** |
| People | description → name | 6.8% vs 5.7%, +1.1 [−0.1, +2.2] | 11.2% vs 8.1%, **+3.2 [+1.7, +4.6]** |
| Fiction, by work | name → description | 16.5% vs 15.9%, +0.7 [−1.0, +2.4] | 22.1% vs 16.1%, +6.0 [+4.1, +7.9] |
| Fiction, by work | description → name | 54.9% vs 34.9%, +20.0 [+17.6, +22.4] | 56.9% vs 36.9%, +20.0 [+17.6, +22.4] |

**The honest verdict on (b):**
- **As first run (joint mean), it did not pass for gods.** In the description → name direction the text embedding was ahead, and the name → description win was inside the noise. The earlier "(b) passes" overstated it.
- **With the correct centring:**
  - people pass in both directions, with intervals above zero;
  - gods pass name → description with an interval above zero, and are ahead description → name by 1.4 points with an interval that touches zero;
  - so **(b) passes for people, and for gods in one direction of two.**

**C25, the coordinates curve** (name → description, own mean):
- **The qualitative claim survives.** The first 5 coordinates give at most 2.1%, and the match builds over a tail.
- **The numbers change:**
  - gods reach half their full match at **k = 32** (was 20) and beat text from k = 64 (unchanged);
  - people reach half at **k = 32** (was 50) and beat text from k = 32 (was 50);
  - fiction reaches half at 20 and beats text from 32 (was 200).
- The full-width matches also rise, from 4.8% to 8.6% for gods and from 7.4% to 15.8% for people.

**The knowledge tests have the same flaw** (found while rechecking, not raised by the referee):

| Set | Floor test "known": raw → own mean | Real name first: raw → own mean | Invented name first |
|---|---|---|---|
| R2, gods (1,727) | 84.7% → **49.9%** | 4.7% → 6.5% | 0.0% → 0.2% |
| R2, people (2,983) | 91.6% → **50.1%** | 8.7% → 15.4% | 0.0% → 0.1% |
| S4 core, gods (300) | 88.0% → **64.3%** | 27.0% → 32.0% | 0.3% → 0.0% |
| S1, famous 20 / obscure 18 | 95% / 72% → 90% / 61% | 80% / 50% → 90% / 50% | 5% / 6% → 0% / 0% |

- **At catalogue scale, the floor test ("nearer its description than an invented name is") was mostly the template offset.** With own centring it falls to chance for R2. The reported "known" rates of 83–92% should not be used.
- **The rank test (does the name single out its own description?) is unaffected in kind and gets stronger.** It is the knowledge evidence, as the findings already said.
- `knowledge_pantheon.json`, `knowledge_people_r2.json` and the site's `known` flags rest on the raw floor or rank tests. The rank-based flag stands; the floor-based "known" share needs the correction above.

**The pilot poles have no null yet.** W6 found that shuffled words give as many stable components as real ones. The pilot's 5 recurring poles have not been tested against a shuffled or a text-embedding null; X2 now registers both (pre-registration step 7). Until then the pilot poles are exploratory and unvalidated.

**C22, the fame trend, rechecked with own-mean centring** (`c22_recheck.py`, `c22_recheck.json`). The rank of a figure's own description from its name-only readout.

| | Raw (as first run) | Own-mean centred |
|---|---|---|
| Gods, rank-first by sitelinks (0–5 / 6–20 / 21–60 / 61+) | 2.2% / 2.1% / 4.1% / 13.0% | **2.9% / 5.6% / 8.9% / 12.3%** |
| Gods, trend | Spearman(sitelinks, 1/rank) +0.32, p ≈ 2e-28; permutation p < 0.0005 | **+0.33, p ≈ 8e-30; permutation p < 0.0005** |
| People, rank-first by HPI quartile | 8.3% / 8.8% / 9.5% / 8.2% | **14.1% / 16.6% / 16.4% / 14.6%** |
| People, trend | Spearman(HPI, 1/rank) −0.03, p = 0.06; permutation p = 0.77 | **−0.006, p = 0.75; permutation p = 0.64** |

**C22 stands, and the gods' trend is now monotonic:** name knowledge tracks fame for gods and not for people. The people in the frame are all famous (Pantheon's threshold), which may be why there is no gradient.
