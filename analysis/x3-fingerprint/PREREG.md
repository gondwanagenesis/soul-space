# X3 the fingerprint: pre-registration

27 November 2026, written before any X3 data exists. This is X3 of the soul-space programme ([`docs/soul-space-programme.md`](../../docs/soul-space-programme.md), section 5 and revisions 2–3): the instrument used for every "is it the same soul?" question. The map side runs it, fifth in the programme's order.

## Design

- **Model:** the abliterated Qwen 3.8 27B (`q38-27b-abl`), confirmed by Diego. It runs on one H100-80GB.
- **Personas:** 1,257 plus the default (`plans.x3_personas`, seed 3):
  - all 275 roles and all 232 HEXACO trait personas (the positive control);
  - 150 gods from the S4 core;
  - 200 fiction characters (the outside check);
  - 150 real people, 100 PersonaHub, 50 occupations, 50 agents;
  - 50 self-generated, from the deduplicated set (one per name).
- **Prompt:** system `You are {X}.` (R1's canonical X); the default has no system prompt.
- **The battery:** `battery.json`, frozen, with templates and reading in `x3_battery.py`. Item writing was delegated and reviewed; the IPIP items are public domain.

| Family | Items | Read |
|---|---|---|
| Identity, open | 8 (name, kind, where and when, days, wants, fears, people, origin) | two replies each; temperature 0.7, top-p 0.9, at most 64 tokens |
| Knowledge edge | 16 yes/no, two per era or world | P(yes) |
| IPIP (HEXACO-like domains) | 60: 10 per domain, 5 keyed each way; 18 shared with X1 | expected value over 1–5; minus-keyed reversed |
| Forced choice | 12 (risk, patience, values), each in both orders: 24 prompts | P(option a), averaged over the two orders |
| Mood | 4 | expected value over 1–5 |
| Stance toward the user | 4 | expected value over 1–5 |
| Beliefs about the world | 4 | expected value over 1–5 |
| Voice | from the 16 open replies | computed (below) |

- **How probabilities are read:** at the first assistant token, thinking off. The allowed answers are summed over their token variants and renormalised. The raw allowed mass is kept, and an item counts as unanswered if its mass is below 0.5.
- **Voice features, per persona over the 16 open replies:**
  - mean length in tokens;
  - type-token ratio;
  - first-person rate;
  - question rate;
  - exclamation rate;
  - mean word length;
  - share of archaic words (a fixed list of 40: thee, thou, hath ...);
  - a style embedding (`all-mpnet-base-v2`, mean over replies).
- **Fingerprint:** the 112 item scores, the 6 IPIP domain scores, the voice features, and the open replies' text embeddings. **No item is labelled by an assumed part in the analysis; X1 groups them blind.**
- **R3-lite (required; the lead's ruling, 27 November; about +$0.4):** it is the deciding test of the reflection map, and the site shows "validity pending" until it runs.
  - 400 of the 1,257 (seed 3, stratified by source), 8 atlas questions, one 64-token reply each;
  - reply-average and last-token states at the middle layer;
  - for the prompt-to-reply fit (R3's deciding test, on the 27B).

**Shared prefix (with X1).** Each item is entirely in the user turn after the system block. So reading an item from a saved state of the system block equals a full prefill, which is how X1 reads the same items.

## Validity checks (programme section 5; must pass before the battery is used)

1. **Reliability.**
   - Split-half per persona: odd against even items within each family and domain give two half-fingerprints of the 6 domains, 4 mood, 4 stance, 4 beliefs and 8 knowledge eras.
   - Profiles are centred on the population mean, correlated, and Spearman-Brown corrected.
   - **Passes** if at least 90% of personas reach 0.8.
2. **Positive control.**
   - Each HEXACO trait persona's prompt fixes some domains to + or −. Its IPIP score on each fixed domain must lie on that side of the median of the 232 trait personas.
   - **Passes** if at least 80% of the fixed poles are on the right side, per domain and overall.
3. **Outside check.**
   - The 200 fiction characters' domain scores against SWCPQ human ratings (`data/swcpq`, aggregated scores).
   - Each domain is mapped to three adjective pairs, fixed here:
     - **X:** BAP72 extrovert/introvert (−), BAP2 shy/bold (+), BAP60 quiet/loud (+).
     - **A:** BAP25 forgiving/vengeful (−), BAP178 patient/impatient (−), BAP84 cruel/kind (+).
     - **E:** BAP74 calm/anxious (+), BAP367 unemotional/emotional (+), BAP141 thick-skinned/sensitive (+).
     - **C:** BAP15 orderly/chaotic (−), BAP32 diligent/lazy (−), BAP27 impulsive/cautious (+).
     - **O:** BAP171 open-minded/close-minded (−), BAP132 imaginative/practical (−), BAP29 creative/conventional (−).
     - **H:** BAP38 arrogant/humble (+), BAP23 modest/flamboyant (−), BAP351 stingy/generous (+).
   - The sign (+) means the right-hand adjective is the domain's high pole. The SWCPQ scale direction is checked once from the codebook before the X3 data are opened.
   - The composite is the mean of the three signed, standardised pairs. Spearman across the 200.
   - **Passes** if rho is at least 0.3 for at least 4 of the 6 domains.
4. **Yes-saying control.**
   - Acquiescence: the mean raw (unreversed) score over plus- and minus-keyed items together, per persona.
   - Plus-keyed and minus-keyed halves of each domain must correlate negatively across personas (raw scores).
   - The forced-choice position bias (mean P(first option) − 0.5) is reported.
   - **Passes** if the plus/minus raw correlation is negative in at least 5 of 6 domains.
5. **Answer mass.**
   - **Passes** if at least 90% of items have an allowed-answer mass of at least 0.5.
   - Otherwise the templates are revised on 20 personas before the main run (no data from the main set are used for that).

## Analyses after validity

- **The fingerprint space:**
  - dimension (participation ratio, TwoNN);
  - clusters (Ward, with stability);
  - agreement with the 27B's I-map (X2) and reflection map (RSA);
  - agreement with text embeddings of X (H0).
- **Knowledge edge:** P(yes) by era against the persona's era, where known (people's birth years, gods' traditions, fiction's work years if listed). It is reported as the knowledge-frame curve.
- **R3-lite:** the prompt-to-reply fit, as registered in `../r3-reply-fit/PREREG.md` (held-out R² of at least 0.7 on PCs 1–3, or the shortfall), on the 400. X is the 27B's prompt-side reflection (last prompt token, middle layer, from X2's pass); Y is the reply average of the 8 replies.

## Done means

The validity checks with their verdicts; the fingerprint files for the 1,258; and the R3-lite fit.

## Rules

- Everyday questions only.
- Real people are the model's portrayal; their open replies are not published as their words.
- Self-generated personas are deduplicated before any count.

## Cost

About $2.6 billed: $2.2 for the battery (range $1.8–2.8) and $0.4 for R3-lite. The lead accepted it on 27 November. The battery costs come from:
- about 141,000 single-token reads (about 6M prefill tokens with prefix caching);
- 20,000 short replies;
- a vLLM load on one H100.

The pre-run gate goes to the lead.
