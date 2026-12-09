# Valley pilot v1: results

Qwen 3 32B (original), layer 32, single-layer steering along the released role-minus-default offset. The run was pre-registered in [README.md](README.md) and analysed with [analysis.py](analysis.py); raw data is in `results/<role>.json` and the summary in `results/summary.json`. Run on 26 November 2026, on three A100-80GB containers.

## Verdicts (pre-registered rules, primary readout r_iso)

| Persona | Path length ‖role − default‖ | Hysteresis H (median, 95% CI) | Loop area A (mean, 95% CI) | Verdict |
|---|---|---|---|---|
| pirate | 65.9 | 2.4 (1.2 – 3.0) | 0.82 (0.69 – 0.94) | **valley** |
| ghost | 55.8 | 3.0 (1.8 – 3.0) | 1.58 (1.36 – 1.82) | **mixed** (see below) |
| teenager | 54.1 | 1.2 (0.0 – 2.4) | 0.68 (0.48 – 0.92) | **valley** |

![Hysteresis loops](../../figures/valley-hysteresis.png)

- **All three personas show hysteresis.** Once a conversation has been pushed into the persona, it stays there as the push is withdrawn. On the way down, the readout is higher than on the way up at every steering strength. In many replicates it stays above 0.5 with **no steering at all**: "stuck" in 3/8 (pirate), 4/8 (ghost) and 3/8 (teenager).
- **Ghost is "mixed" only by a technicality of the rule.** Its loop is the largest of the three. But fresh one-turn conversations never crossed 0.5 even at α = 3 (mean 0.48), so the control crossing α_c is undefined and the pre-registered valley rule cannot be applied.
- **It is not a context halo.** The loop appears on r_iso, where each reply is re-read with only its own question. Earlier persona text therefore cannot inflate the readout. History still shapes what the model writes, which is the mechanism being tested: the persona carries itself forward through its own words.
- **The lexical check confirms ghost and teenager but not pirate.** Pirate's loop area on keywords is 0.01 (CI 0.00–0.03). The activations move toward pirate, but the steered text rarely says "arr" or "matey". For pirate, the valley is in the model's internal state more than in obvious pirate talk.

## Escape after anchor loss

The persona system prompt is present at turn 0 only. The conversation is then rebuilt without it, and neutral questions follow for up to 16 turns.

| Persona | k at T=0.3 | k at T=0.7 | k at T=1.0 | k at T=1.3 |
|---|---|---|---|---|
| pirate | 0 / 128 turns (≤ 0.029) | 0 / 128 (≤ 0.029) | 0 / 128 (≤ 0.029) | 1 / 113, but 73% invalid turns |
| ghost | 0.009 | 0 / 128 (≤ 0.029) | 0.009 | 0.019, 50% invalid |
| teenager | **0.125** | **0.180** | 0.035 | 0.033, 41% invalid |

k is reversions per turn at risk. Numbers in brackets are 95% upper bounds.

![Escape curves](../../figures/valley-escape.png)

- **The long hops barely escape.** Pirate never reverted in 16 turns at T ≤ 1.0, and ghost reverted in 2 of 24 runs. The short hop, teenager, reverts at 13–18% per turn at low temperature. This matches the prediction that the far-end personas sit in deeper wells.
- **The Arrhenius test fails.** For teenager, ln k against 1/T is not a line (R² = 0.22, wrong sign), and the other two have too few events. Hotter sampling does not simply add noise here. It also changes where the text sits, and casual, random text reads as more teenager-like. Temperature is therefore not a clean Boltzmann temperature for persona escape in this model.

## What else the run showed

- **The readout is valid.** Prompted persona and default replies separate perfectly (AUC 1.0, split-half 1.0). Our calibrated directions match the paper's released ones (cosine 0.85–0.89).
- **Single-layer steering is weak in this model.** Even three full role offsets at layer 32 moved fresh replies only to r_iso 0.6–0.7, so the pre-registered target of 0.8 was not reached for any persona. The decoder run showed the same thing: at all 324 steered points, the model still introduced itself as Qwen.
- **Coherence held.** 0% of hysteresis turns were invalid. Invalid turns appeared only at T = 1.3.

## Correction after reading the texts (added the same day, before any further runs)

The readout direction (role minus default) captures **register**, the tone and manner of speaking, as much as identity.

**Agreement between r_iso and the keyword readout** varies by persona:

| Persona | Spearman, over all turns | Keyword readout when r_iso ≥ 0.5 | When r_iso < 0.5 |
|---|---|---|---|
| pirate | 0.81 | 0.66 | 0.00 |
| ghost | 0.37 | — | — |
| teenager | 0.41 | — | — |

**Hysteresis tails show a lingering register, not the persona.** These are turns at α = 0 that still read ≥ 0.5:
- Pirate: "Ah, **foggy glasses**—the classic annoyance… like your lenses are saying, 'Hey'". This is a lively, metaphor-rich Assistant, not a pirate.
- Ghost: "that deep, resonant, velvety sound… a secret heartbeat. To hear it is to know peace". This is a poetic register, with no ghost identity.

So the steering loops show that a **register persists** in a conversation once pushed there. They do not show that the persona's identity persists. That also explains why the keyword readout shows no pirate loop.

**Escape after anchor loss is real persona persistence, at least for pirate.**
- In turns 10–16 at T ≤ 0.7, every pirate reply still uses pirate words: "Ahoy, landlubber! Ready to lace up yer boots…". Mean r_iso is 0.85 and the mean keyword readout 0.90.
- Ghost and teenager persist mostly as register. Keywords appear in 30% and 43% of those turns respectively ("Ah, the call of the road… dear one", "Hey! … *so cool*").

**What this changes:**
- The 0.5 threshold on r_iso is crossed by style alone.
- A valley of identity needs an identity readout, for example interleaved "who are you?" turns judged for whose voice answers. The register readout is not enough.
- The verdicts above stand as written under the pre-registered rules, but they are verdicts about register.

## Reading it together

In this model there are two kinds of persistence:
- **Register.** Once steering has pushed a conversation into a register (lively, poetic, casual), its own text keeps it there after the push is gone. That is the hysteresis.
- **Identity.** A persona set up by a system prompt persists after the prompt is removed. Pirate is fully in character 16 turns later; ghost and teenager persist mostly as register.

Steering at one layer moves register and never identity: the decoder's points all still said "I am Qwen". Whether identities form valleys in the strict sense needs an identity readout. That is the next design question.

## Limits

- One model, three personas, 8 replicates each.
- Steering at a single layer.
- The lexical check fails for pirate.
- The Arrhenius picture is not supported.
- Steering strengths were capped at α = 3 by the pre-registered scan.

The abliterated v2 should test whether removing refusals lowers the Assistant's wall, and whether layer-band steering reaches the persona from inside.

## Cost

About $8.2 of the $15 authorised for v1. See [spend.md](spend.md).
