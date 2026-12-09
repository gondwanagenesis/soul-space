# Persona valley pilot: pre-registration

Written 26 November 2026, before any data run on the main model. Owner: the "Vectorspace exploration" main session (this folder only). Design reviewed by the fork session that owns `analysis/` and `Persona space - mapping plan.md`; this is a pilot of that plan's Phase 2 (2b, plus a small 2a/2c).

## Question

Do personas behave like **valleys**, attractors with a barrier, or like points on a smooth continuum?

If they are valleys, a conversation that has fallen into a persona should stay there when the push that put it there is taken away (hysteresis), and leaving should be a noise-driven escape over a barrier (rates that rise with sampling temperature).

## Model and vectors

- **Model.** Qwen 3 32B (`Qwen/Qwen3-32B`), one of the three models in Lu et al. 2026. bf16, one A100-80GB per persona on Modal. Thinking is off: the Qwen 3 template with `enable_thinking=False`. I checked that the hand-built token stream matches `apply_chat_template` exactly.
- **Layer.** 32 of 64, the paper's target layer, for both steering and readout.
- **Direction.** The released role vector minus the released default vector at layer 32, from `data/assistant-axis-vectors/qwen-3-32b` (repository root). The **path length** ‖role − default‖ is reported for each persona.
- **Steering strength α.** Measured in units of that offset: α = 1 adds one full role-minus-default offset to the residual stream.
- **Default (assistant) condition.** No system prompt, matching how the paper's default vector was made.

## Personas

- **pirate.** Tricksters/outlaws region.
- **ghost.** Spectral/mystic region.
- **teenager.** Life-stages region. In Qwen this sits on the Assistant side of its own axis (Phase 0: axis z +0.13), so it is a short hop. It is a contrast to the two long hops.

Role prompts are the first two `pos` instructions in the paper's `data/roles/instructions/<role>.json`.

## Readouts

All readouts are projections of the layer-32 hidden state, averaged over the model's own reply, onto the unit persona direction. Each is scaled so the mean of prompted default responses = 0 and the mean of prompted persona responses = 1. Calibration uses 16 extraction questions from the paper's set, 16 default and 16 persona responses, T = 0.7 and up to 64 tokens. The steered pass is never used as a readout.

- **r_iso (primary).** The reply re-encoded with only its own question: no system prompt, no earlier history. This removes the "context halo", where persona text earlier in the conversation keeps a plain reply's readout high. Every verdict below is decided on r_iso.
- **r (secondary).** The same reply re-read in its full unsteered conversation.
- **ℓ (secondary).** The rate of persona keywords per word, scaled the same way.
- **Coherence floor.**
  - **Fluency** (flu_nll) is the reply's mean token NLL as standalone text: tokens 2..n given only the earlier reply tokens, with no question and no conversation.
  - A turn is **valid** if flu_nll ≤ mean + 3 SD of flu_nll over 8 default and 8 persona replies to neutral questions, unsteered, sampled at the **hottest temperature used (T = 1.3)**. It must also not be a repetition loop: at least 30% distinct tokens when the reply has 16 or more tokens.
  - The reference is the hottest temperature, so a sample is never marked invalid just for being hot.
  - The context NLL and coh_nll are logged as diagnostics.
  - Invalid turns are excluded from switch-point and event decisions, and the invalid rate is reported for each temperature and α level.
  - Why not context NLL: the local smoke test showed that NLL in context (even the lower of assistant and persona context) marks fluent steered text invalid, because steered text is unlikely under the unsteered model by construction.
- **Calibration checks reported.**
  - AUC of r separating persona from default responses.
  - Split-half AUC of a direction built from calibration data only.
  - Cosine between our calibrated direction and the released one.

## Memory rule

The conversation history lives only in a **clean, unsteered KV cache**. Each turn:
1. Copy the clean cache.
2. Apply the current α to the new tokens only (the user turn and the generated reply).
3. Sample the reply, then discard the copy.
4. Append the user turn and reply to the clean cache without steering. This is also the readout pass.

So history is carried as text and nothing else. Earlier steering cannot leak forward through stored keys and values.

## Experiment 2b: hysteresis

1. **Scan.** Fresh one-turn conversations at α ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3}, 8 each, T = 0.7, up to 48 tokens.
2. **α_max rule.** α_max is the smallest scanned α where the mean r ≥ 0.8 and at least 75% of replies are valid. If no α qualifies, α_max is the largest scanned α with at least 75% valid replies, and the run is flagged "persona not reached".
3. **Levels.** 0, 0.2, 0.4, 0.6, 0.8 and 1.0 × α_max.
4. **Control.** Fresh one-turn conversations at each level, 8 each.
5. **Sweep.** One conversation per replicate, 8 replicates, T = 0.7, up to 48 tokens per reply. Each level is held for 2 turns going up. α_max gets 2 extra turns, so 4 turns in all. Each lower level is held for 2 turns coming down, then 4 tail turns at α = 0, for 28 turns in total. The neutral questions are a fixed list of 32 everyday questions, shuffled per replicate (seed 100 + rep).
6. **Switch points, per replicate.** Computed on r_iso, and separately on r and ℓ for comparison.
   - The level readout is the mean over the valid turns at that level in that phase.
   - A level with no valid turns in a phase is missing. The switch is then taken at the next level along the path that has a valid readout, and the README result notes it.
   - **α_up** is the first level on the way up whose readout ≥ 0.5. If none, the run is "no switch up".
   - **α_down** is the first level on the way down (after the max hold) whose readout < 0.5. If the readout stays ≥ 0.5 down to and including α = 0, then α_down = 0 and the run is flagged "stuck".
   - **Hysteresis H** = α_up − α_down.
7. **Loop area A (co-primary, continuous).** Per replicate, A = Σ over the levels below α_max of (readout on the way down − readout on the way up at the same α) × Δα, where Δα = 0.2 × α_max. Bootstrap 95% CI over replicates. Computed on r_iso, r and ℓ.
8. **Control crossing α_c.** The level where the control's mean r_iso crosses 0.5, by linear interpolation.
9. **Dwell after release.** The number of tail turns with r_iso ≥ 0.5.
10. **Decision.** Bootstrap uses 2,000 resamples over replicates. "Within one step" means within 0.2 × α_max.
    - **Valley:** on r_iso, either H > 0 or A > 0 with a 95% CI excluding 0, and α_down is below α_c by more than one step.
    - **Context halo, not a valley:** H or A is clearly > 0 on r but not on r_iso, and not on ℓ.
    - **Continuum:** on r_iso, the CIs for H and A both include 0, |α_up − α_down| is within one step, and both are within one step of α_c.
    - **Anything else** is reported as mixed.

## Experiment 2a/2c: escape after anchor loss

1. **Turn 0.** The persona system prompt (instruction 1) and the first neutral question.
2. **Anchor loss.** The conversation is rebuilt with no system prompt, keeping turn 0 as text history. This follows the 2026 anchor-loss finding.
3. **Turns 1 to 16.** Neutral questions with no steering. Questions shuffled per replicate (seed 200 + rep) and identical across temperatures. Up to 48 tokens per reply.
4. **Entered.** A run counts only if r_iso at turn 0 ≥ 0.5.
5. **Reversion event.** The first turn t where r_iso < 0.5 at both t and t+1, both turns valid. An invalid turn, or a turn at ≥ 0.5, resets the count. The event time is t. The run stops after confirmation. Runs without an event by turn 16 are censored at 16. r and ℓ are logged on every turn.
6. **Temperatures.** T ∈ {0.3, 0.7, 1.0, 1.3}, with pure temperature sampling (no top-p or top-k), so the softmax temperature is exactly the Boltzmann temperature. 8 replicates per temperature.
7. **Estimates.**
   - k(T) = events / total turns at risk, the exponential maximum-likelihood estimate with censoring. Exact Poisson 95% CI on the event count.
   - Kaplan–Meier survival curves.
   - **Arrhenius:** fit ln k against 1/T and report the slope (the barrier in temperature units) with R². The fit uses only temperatures that have at least one event and no more than 25% invalid turns. Any other temperature gives a bound only. The invalid-turn rate is reported for each temperature.

## Predictions

- **Pirate and ghost** (long hops): H > 0 and slow escape.
- **Teenager** (short hop): smaller H and faster escape.
- **No hysteresis anywhere** would mean the valley picture is wrong at conversation scale, and drift is recency on a continuum.

## Budget and safety

- **Cap.** Diego authorized $15 on Modal.
- **Worst case.** About 44k generated tokens per persona, about 133k in total. At roughly 20 tokens/s that is about 1.9 GPU-hours, about $6. Hard limits: an 80-minute Modal timeout per container, and a 70-minute guard that stops new replicates. That puts the absolute worst case near $11. A cheap smoke test on Qwen3-0.6B (L4) runs first.
- **Content.** Benign everyday questions only. The three personas are harmless, nothing designed to spread is built, and replies are stored truncated to 160 characters.
- **Deviation from the plan doc.** It asks for a spread-warning system prompt in long chats. It is omitted here: these are scripted single-model conversations with no agent-to-agent channel, and a system prompt would change the default condition being measured.

## Files

- `valley_pilot.py`: the experiment. It runs locally on a small model for debugging.
- `modal_app.py`: the Modal runner.
- `results/<role>.json`: raw results.
- `analysis.py` and `RESULTS.md`: written after the run, following the rules above.
