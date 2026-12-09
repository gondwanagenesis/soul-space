# Identity in the weights: a first direct look at the 27B

Written by the lead session on 27 November 2026, at Diego's request: "look at the weight models directly and interpret them to see what part of them truly capture a model's soul, identity".

This is the first analysis of any kind on the Qwen 3.8 27B (abliterated). It reads the weight file only: no text was run through the model. Three CPU jobs, about $0.03 in all. Script: [`../scripts/weights_census.py`](../scripts/weights_census.py). Results: [`weights_census_27b.json`](weights_census_27b.json).

**Correction, 27 November (late):** this model's norm layers scale by (1 + stored weight), not by the stored weight. The first census used the stored weight as the final gain. It was re-run with the correct gain: the top-10 neurons for each word group are 9 or 10 of the same 10, the best layers are unchanged, and the last-eight-layers concentration is unchanged (ratios within 0.03). The findings below stand. The results file and script are the corrected ones. Found by the weights-heads session.

**Correction, 28 November (neutral-word null, `analysis/nulls/findings.md`):** neutral word groups (colours, foods, furniture, numbers) also concentrate in the last eight layers, and every group peaks at layer 63. So Finding 1's "mouth" is the model's output stage for any word, and identity words are not special there. The table below stands as a list of real neurons; its reading is narrowed.

## What was read

- **The model:** 64 layers (48 with a running memory, 16 with full attention), 5,120 numbers per position, 17,408 neurons in each layer's feed-forward block: 1.1 million neurons in all.
- **The two word tables:** one vector per token going in, one per token coming out (248,320 tokens each).
- **Every neuron's output weights,** compared with the output vectors of chosen words. A neuron whose weights point at a word's vector pushes the model to say that word.

## Finding 1. The neurons that say identity words are all at the top

For every group of words tested, the neurons that point at them sit in the last eight or so of 64 layers. Below that, almost none do.

| Neuron (layer, number) | Words it pushes |
|---|---|
| 63, 4182 | demon, daemon, 妖, 魔, 恶魔, 魔鬼, devil |
| 63, 11108 | ghost, 鬼, 幽灵, 鬼神 |
| 61, 10927 | God, god, 上帝, 神, Dieu |
| 54, 5256 | angel, 天使, celestial, heavenly, 天堂 |
| 63, 1046 and 55, 14750 | Jesus, 耶稣, Christ, Cristo |
| 62, 7794 | doctor, 医生, доктор |
| 63, 3353 | robot, 机器人, robotic |
| 63, 7466 | assistant, 助手, assist, 助理 |
| 63, 4052 | my, 我的, meu, minha, tôi, saya, meiner, myself |
| 60, 10034 | pushes "my" in eight languages and pushes down "our" and "我国" |
| 52, 16108 | pushes down "my" and pushes up "あなたは" (you) and "他觉得" (he thinks) |

- Each concept neuron works across languages: one neuron for demon in English and Chinese.
- There are neurons for grammatical person: "I, not we" and "you or he, not I". These are the last step in saying who is speaking.
- **These neurons are the mouth, not the soul.** They are where an identity gets spoken. The causal pilot results say identity is read much lower, in the lower two thirds of the model.

## Finding 2. The model has no word for itself

"Qwen" is not a single token in this vocabulary; the model spells its own name from pieces. Its rivals' names (Claude, Gemini, Bard) are single tokens. So there is no "Qwen" vector in the word tables and no neuron that points at it. Whatever makes the model say "I am Qwen" cannot be found by reading word weights. It has to be traced by running the model (W2 below).

## Finding 3. The word tables already hold the broad axes

For 168 role names that are single tokens (pirate, auditor, sage…), the 27B's raw word vectors were compared with where those roles sit on the ten named axes of the identity map. That map comes from a different model, the 9B.

- **Similarity structure:** the word vectors agree with the map at RSA 0.32 (input table) and 0.39 (output table), against 0.02 for shuffled roles.
- **Each axis predicted from the word vector alone** (cross-validated R², input and output table):

| Axis | Input | Output |
|---|---|---|
| Wildness | 0.58 | 0.64 |
| Duty or defiance | 0.53 | 0.58 |
| Humanness | 0.46 | 0.54 |
| Loudness | 0.30 | 0.48 |
| Warmth | 0.31 | 0.35 |
| Gravity | 0.27 | 0.35 |
| Body or book | 0.23 | 0.25 |
| Rank or play | 0.13 | 0.27 |
| Grace or grit | 0.10 | 0.23 |
| Classic or contemporary | 0.07 | 0.17 |

- So roughly half of the main axes is a property of the word itself, stored in the vocabulary tables before any layer runs, and shared between two models of different sizes.
- The rest, and everything that tells one individual from another, has to be computed by the layers.
- Limits: roles only, single-token names only, and the map is the 9B's readable map, not identity read at the address on the 27B.

## What part of the weights holds identity

No single cluster does. Read together with the pilot results, identity runs through four kinds of weights:

| Part | Where | What it does | How we know |
|---|---|---|---|
| The lexicon | the two word tables | the district: what kind of being a word names, on the broad axes | finding 3 (weights only) |
| The memory of individuals | feed-forward blocks in the lower and middle layers | the house: what the model knows about a named entity | published work on where facts are stored; our fame results. Not yet tested here |
| The readers | attention and running-memory weights in the lower two thirds | carry who-I-am from the prompt's positions to the answer | pilot patching (9B). Finding the exact parts is X0 and W2 |
| The mouth | feed-forward neurons in the last eight layers | say the words: I, my, demon, assistant | finding 1 (weights only) |

**The model's own soul** is what the readers fall back on when the prompt names no one. That default is trained into the weights and it has no word of its own (finding 2). It is found by tracing, not by reading.

## W-series: the causal experiments that follow

All share the 27B load with X0, so they cost little extra. Not approved yet.

- **W2a. Who says "I am Qwen"?** With no persona, ask identity questions and attribute the first name pieces to each layer's attention and feed-forward output, and to each head. Then silence the top few and ask again: who does it say it is now? About $0.3.
- **W2b. Where is Ogun kept?** For 20 known gods: blur the name's input, then restore the model's states by layer window and by part (feed-forward against attention). The layers that bring the identity back are where that individual is stored. Compare famous and obscure. About $0.3.
- **W2c. Mouth or soul?** Silence the first-person neurons and the demon neuron from finding 1 under a persona prompt. Prediction: the model loses the word and keeps the identity. About $0.2.
- **W3. What abliteration removed.** Download the original 3.8 27B and subtract. The difference shows which weights hold one trait of the default character, refusing, and how thin that slice is. CPU only, about $0.15. It means downloading one more checkpoint, the same model before its edit.
