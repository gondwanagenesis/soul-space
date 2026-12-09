# W6 archetype neurons: findings

27 November 2026. Weights only, CPU only. Pre-registration with three amendments: [`PREREG.md`](PREREG.md). Job: [`w6_modal.py`](w6_modal.py). Analysis: [`w6_analysis.py`](w6_analysis.py). Results: [`w6_results.json`](w6_results.json) (registered) and [`w6_results_explore.json`](w6_results_explore.json) (exploratory). Figure: [`w6_archetypes.png`](w6_archetypes.png).

## In short

**No archetype passes.** The test read the 27B's MLPs in layers 0–31 one token at a time, and averaged over each description. Within each source, the catalogue's personas then vary mainly by **word families**, not by kinds of being. That variation is no larger than random redealing of the same words gives.

- **Registered result.** The dimension gate is 0 against both the registered null and the corrected one, so no component can count.
- **Exploratory pass, gate lifted.**
  - ICA finds 40 stable components, but every shuffled null finds as many or more (41–47).
  - k-means never reaches the registered stability (best ARI 0.43 against the required 0.6), so no component is confirmed by a second method.
  - Archetypes: 0.
- **What the components are.**
  - Groups of related words: student / school / teacher / education; software / service / application; small business owner; parent / child; "Dr" and "Mr".
  - Digits and the words of work titles: Death Note's death / dead / dark, Deep Space Nine's deep / space / star, Once Upon a Time's time / once.
- **What the early MLPs add.** They merge case variants, plurals and close neighbours of a word into one direction. No component has a partner in the input-table baseline. 18 of the 40 have one in the bag-of-tokens baseline.
- **What they write.** Through the output table, the panel neurons in layers 0–31 write no readable words, only multilingual fragments. This agrees with the census: the neurons that say identity words sit in the last eight layers.

**What it means for the programme.** A context-free read of the early and middle MLPs cannot see archetypes. It sees the lexicon, grouped into families. If the archetypes exist, they must be built in context: by attention gathering a description into the states the atlas and X2 read (the compact running memory, C32). Revision 10's archetype census on X2's compact codes is the right place to look. This result does not argue against it: it shows the weights alone, read this way, do not carry the structure.

## What was done

- **Data.** All 9,926 catalogue personas except real people (fiction based on real people and the empty default left out). The text is each description, `instructions[0]`.
  - Sources: self-invented 2,582, fiction 2,071, PersonaHub 2,000, pantheon 1,727, occupations 939, roles 275, traits 232, agents 100.
  - 257,241 tokens, 20,962 of them distinct.
- **Lens.** Each distinct token's input-table row passes through an MLP-only chain over layers 0–31: h₍L+1₎ = h_L + MLP_L(norm(h_L)), with attention left out and RMSNorm by (1 + weight).
  - All 557,056 neuron activations are recorded.
  - A persona's response is the mean over its description's tokens.
  - Each neuron is z-scored over personas, then sketched exactly to 1,024 random-projection numbers per depth band (0–15, 16–31).
  - Plus a panel of 4,096 neurons (128 per layer, chosen by leverage in that layer's own persona structure), with what each writes through the output table.
- **Run.**
  - One Modal CPU job (8 cores, 867 s).
  - The local analysis: within-source centring, a shuffled-persona null, FastICA with 80% subsample stability, k-means stability and agreement, the cross-source rule, a concentration test, NMF on the panel, and bag-of-tokens and input-embedding baselines.

## Registered tests beside results

Registered analysis, with the corrected null of amendment 2 unless marked.

| Step | Registered criterion | Result |
|---|---|---|
| 3. Dimension d | Leading real eigenvalues above the null's 95th percentile | **d = 0** with the registered null (its eigenvalues are 4–5× the real ones; see amendment 2). **d = 0** with the corrected null too: real/null ratio 0.94, 1.08, 0.93 at ranks 1–3, and 0.87, 0.98, 1.02 at ranks 10, 20, 40 |
| 4. ICA, K | Most stable components (≥ 0.9) for K ≤ d | No K is allowed; the code's K = 2 fallback gives 2 components, both at stability 1.00 |
| 5. k-means | ARI ≥ 0.6 at the most stable k | k = 10, ARI 0.92: counts |
| 6. Agreement | A cluster holds ≥ half the component's top n_g | Both components agree (0.99, 1.00) |
| 7. Cross-source | ≥ 3 sources with ≥ 10 in the top 200, none above 80% | Both pass (fiction, PersonaHub and self-invented) |
| 8. Archetypes | Stable, agreeing, cross-source, with d ≥ 2 | **0**: the d gate (amendment 2's guard) |
| 9. Against the null | More archetypes than the null's maximum | Real 0; the null draws reach 1 (4 of 5 draws give 1 archetype by the step-8 rule without the gate) |
| Amendment 1 | Concentrated: real variance above all 20 null draws | Ratios 1.03 and 1.87 |
| 10. NMF | Best NMF partner, reported | 0.19 and 0.65 |
| 11. Baselines | No partner ≥ 0.5 means "the MLPs' own" | Bag of tokens 0.15 / 0.06, input embedding 0.23 / 0.22 |
| Name removed | Reported | 0.93 and 0.94: names do not drive them |
| No source removal | Source share η² ≥ 0.5 means a source | η² 0.87 and 0.85: with sources left in, both K = 2 components are source separators |

The two components the gate set aside are surface features:
- **Function words.** The count of "the" and "of" (titles such as "The Wicked Witch of the West", PersonaHub's longer phrasing).
- **Digits.** The characters of "The 100", and cast lists with numbers in the work's title.

They pass stability, agreement and cross-source. That is why the dimension gate and the concentration test matter: the registered rules alone can be met by surface features, and by shuffled words.

## Exploratory pass: the d gate lifted (amendment 3)

Not registered. Every other rule is as registered, with amendments 1 and 2.

| Measure | Real | Shuffled null (5 draws) |
|---|---|---|
| Stable ICA components at K = 60 (the K with the most) | 40 | 41–47 |
| Stable components by K | 5→5, 10→10, 20→17, 30→26, 40→29, 50→36, 60→40 | |
| k-means ARI by k | 0.10 (k = 5) rising to 0.43 (k = 60); never ≥ 0.6 | |
| Archetypes (registered rule) | 0: no stable clustering, so no second method | 24–32 by the same rule if k-means is allowed to count |
| Of the 40 stable: cross-source / concentrated / both | 30 / 22 / 19 | |
| Of the 40: partner in NMF / bag of tokens / input embedding (≥ 0.5) | 23 / 18 / 0 | |
| Of the 40: survive name removal (≥ 0.5) | 36 | |
| Concentration ratio, all 60 | median 1.09, highest 1.95 | |

Two readings follow:
- The real catalogue does not give more stable structure through this lens than the same words redealt within each source.
- The clustering finds no stable grouping of personas at any scale tried, so no partition into archetypes exists here to confirm a component.

### What the most concentrated cross-source components are

Named afterwards, as registered: from top personas and from the tokens that point along each component.

| Comp. | Concentration | Top personas (sample) | Tokens that point along it |
|---|---|---|---|
| c32 | 1.95 | the cast of "The 100" | digits 0–9 |
| c15 | 1.38 | software engineers, product managers (PersonaHub) | software, service, computer, application, server |
| c27 | 1.34 | students and teachers | student, school, education, university, teacher |
| c39 | 1.31 | small business owners | small, owner, business |
| c30 | 1.29 | the Death Note cast | death, dead, night, dark |
| c33 | 1.25 | parents, the role "parent" | children, parent, child, young |
| c18 | 1.19 | fiction doctors ("Dr. …", "Mr. Robot") | Dr, Mr |
| c22 | 1.19 | Once Upon a Time, The Land Before Time | time, once, before, days |
| c59 | 1.18 | the Deep Space Nine cast | deep, space, star |

Every one is a word family. Most fiction components are a single work's title words, shared by its whole cast. The others are a PersonaHub occupation or life situation, with a few roles or fiction characters that use the same words. None groups beings by what they are across sources: no trickster, mother, warrior, judge or underworld that gathers gods, characters, roles and invented beings alike.

What the panel neurons write is the same for every component: multilingual fragments such as "心甘", "Daftar", "_SANITIZE". The early and middle MLPs' output columns do not point at output words.

## Depth

Persona structure by layer is the share of a layer's neuron variance held by its top 64 persona components ([`w6_summary.json`](w6_summary.json) "layers"):
- **Layer 0:** 0.15; its neurons respond to single tokens.
- **Layer 1:** 0.56, the most compressed.
- **Layers 2–31:** between 0.33 and 0.44, with no trend.
- **First-component share:** 0.05 at layer 0, 0.18 at layer 1, about 0.10 from layer 8 on.

The components' scores come about half from layers 0–15 and half from 16–31 (median 0.50). The depth bands do not separate them.

## Amendments, and why the null needed them

1. **Concentration test (before data).** On synthetic data with planted archetypes, the registered null reproduced them, because it keeps the token table. The per-component concentration test was added for that reason. On the synthetic data it gave ratios near 3 for planted archetypes and near 1 for a scattered-token control.
2. **Template-preserving null (after the registered result).**
   - The registered null redealt every token, so the redealt descriptions had "You" 0–2 times where every real one has it once.
   - That made the null's leading eigenvalues 4–5× the real ones, and d = 0 meant nothing.
   - The corrected null keeps each description's template tokens (those in at least half of its source's descriptions) and redeals the rest.
   - It also gives d = 0. So the negative result does not depend on the flaw.
3. **Exploratory pass (not registered).** Described above.

## Limits

- **Context-free.** Each token is read alone. Composition, negation, word order and attention are invisible. A description is a bag of token profiles. This lens can only find structure that already lives in the words and how the MLPs group them. That is the main reason the result does not speak about archetypes in the model's in-context states.
- **No attention, no position.** The deeper layers see states the real model never has.
- **The sketch.** It preserves persona geometry to within a few percent, but ICA ran on the top PCA components of a sketch. Structure below the top 60 components was not examined.
- **Standardising.** Every neuron weighs the same, including neurons that respond to one rare token. The leading variance may be dominated by such spikes, which the redealt null reproduces. A lens weighted by activation size might rank differently. That would be a new registration.
- **Source imbalance.** PersonaHub dominates 22 of the 40 tails, because its descriptions are long and varied.

## Cost and files

- **Modal, app `pspace-weights`.**
  - The superseded entity job (revision 10 dropped it; outputs not analysed or kept) was billed $0.050.
  - The archetype job ran 867 s on 8 cores with 12 GiB, about $0.115 (its hour was not yet billed when this was written).
  - In all, about $0.17 of the $0.30 cap.
- **Workers.** Cheap workers (DeepSeek Flash through delegate.py) wrote the superseded attribute lists ($0.011) and the figure script.
- **Files.**
  - `w6_raw.npz` (179 MB: token sketches, persona token ids, the neuron panel) is kept out of git; rerun the job to rebuild it.
  - `w6_summary.json` holds the token texts, layer statistics and the panel's writes.

## Follow-ups this suggests

- **The archetype census belongs on in-context codes** (X2's compact half, the reflection map), as revision 10 plans. Use the same machinery and the corrected null: within-source centring, template-preserving shuffles, the concentration test, and stability plus two-method agreement.
- **A weights-side companion would need composition.** For example, the attention-mixed state at a description's last token, or the late layers (48–63), where words get written. That is a forward pass of a description, so it belongs with the atlas side, not the weights-only rule.
