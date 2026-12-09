# Local note: single-layer vs layer-band steering (Qwen3.5-0.8B, CPU, free)

26 November 2026. Exploratory, not pre-registered. Persona: pirate. Directions were calibrated on the model itself (prompted persona minus default, 6 + 6 replies). Fresh one-turn conversations, 4 per α, T = 0.7, 32 tokens.

| Steering | r_iso at α = 0 | α = 0.5 | α = 1 | Text at α = 1 |
|---|---|---|---|---|
| Layer 12 only | 0.25 | 0.34 | 0.56 | coherent ("Since there is no heat to generate flames, …") |
| Band 6–18, full per-layer offset | 0.25 | 0.89 | 0.94 | **word salad** ("Hếc'd-d'Hankardan'e pant Widow sweat rust-ST腥…") |

Lessons for S2/S3:
1. **The band compounds.** Adding each layer's full offset across 13 layers is roughly 13 pushes at once. Scale the band, e.g. α per layer ≈ α / band width, and sweep it.
2. **The projection readout can be fooled by garbage.** r_iso reached 0.94 on incoherent multilingual text. Every steering arm needs the fluency gate, and the identity judge, before its readout counts.
3. The test script is `scratchpad band_test.py`; its logic is a 30-line use of `Pilot`, `calibrate` and `fresh_curve` from `valley_pilot.py` with `steer_layers=list(range(6, 19))`.
