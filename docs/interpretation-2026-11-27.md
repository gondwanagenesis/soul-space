# What the data say so far, and what follows

Written by the lead session on 27 November 2026, at Diego's request: "interpret all our data now", with names for "the important axes of identity" and the aim "to capture 99% of identity". Everything here is pilot evidence from the smaller Qwen 3.5 models (2B, 4B, 9B). Nothing has run on the Qwen 3.8 27B yet. Claims are tracked in [`paper.md`](paper.md); the plan is [`soul-space-programme.md`](soul-space-programme.md).

## 1. What we have learned

1. **A persona enters the model as something read at a place, not as a direction of travel.**
   - Copying the states at the persona prompt's positions moved identity for 20 of 20 personas (9B).
   - Directions added to the running state reached 2% to 10% of the prompt's identity rate, while moving voice strongly.
   - 16 learned tokens at the prompt's place reached 92% (2B).
2. **The reading happens in the lower two thirds of the model.** Copying all layers: 20 of 20. From layer 11 up: 10 of 20. From layer 21 up (of 32): none. So what later tokens need is read from the prompt's positions before about layer 21.
3. **The cheap map is readable, not writable.** A persona's place on the reflection map tells you who it is (from one reply, 72% against 17% for the words alone). Steering the model to that place lands on the map correctly (r = 0.95 to 0.97) and still leaves it saying "I am Qwen".
4. **The map is thin and shared.** About 10 to 11 dimensions locally in all three models, against 24 to 38 for a random cloud. The models agree with each other (RSA 0.72 to 0.77). About 44% of the map is which kind of thing the persona is (its source).
5. **Identity needs a standing anchor.** Remove the prompt and identity falls from 88% to 12% in three turns. Voice lingers.
6. **The model has favourite characters.** Asked to invent a character with no hints, the 9B named it "Glimmer" 129 times in 400. These are wells in what the model imagines, found for free. The census (map side): 2,197 distinct names, led by Glimmer 142, Vellum 30, Gristle 19, Gloop 11 and Gossamer 10. All twelve clusters of them sit at the non-human end of humanness and the wild end of wildness. (An earlier wording here gave them a label; per Diego's rule that archetypes must arise from the data and be named only by their members, the label is withdrawn.)
7. **Knowing a name is a pointer, and it depends on the model's knowledge.** Famous figures are known 85% of the time from the name, obscure ones 39%, invented names never. Recognition rises with fame for gods (2.2% to 13.0%) and not for people.
8. **Being is different from mentioning.** A persona only mentioned stays near the default for 99.8% of 2,407.

## 2. New: the anatomy of a learned spell

Analysis of the nine trained 16-token spells on the 2B (three CPU lookups, about $0.02; files listed in section 7).

| Observation | Number |
|---|---|
| Read by nearest word, every spell is its starting sentence | cosine 0.6 to 0.84 per token |
| How far training moved the tokens | shift energy 6.0, against 6.9 for the starting sentence itself |
| Share of the shift common to all nine personas | 27% |
| Share specific to the persona | 73% |
| Independent directions used within one spell | 14 to 15 of a possible 16 |
| Each spell's specific shift matches its own prompt's words best | 9 of 9 personas |
| Size of that match | cosine 0.04, against −0.005 for other personas' words |
| Most similar pair of spells | the two demons, Narakasura and Iya |

What this means:
- **A spell is mostly between words.** The echo of the description's words is real (9 of 9) but faint. Most of a spell lies in directions no word occupies. Rounded to its nearest words, a spell loses the persona entirely.
- **The persona is spread over all 16 slots,** each carrying its own direction. It is not one concept vector repeated.
- **About a quarter of every spell is the same.** Its nearest words include "refuses", "obey", "performs", "mythology". The working guess is a general "stop being the assistant, be a character" part, separate from which character.
- **Spells of similar personas are more alike,** which is what a decoder from map coordinates needs. With nine personas this is a hint, not a result.
- **Text and spell are two different inputs with one effect.** That supports defining the soul by behaviour, and it predicts that the two routes meet inside the model, at the address. Checking that is the cheapest strong test we have (section 5, idea 1).

## 3. The axes: names for the ten leading directions

From the 9B prompt-side map of 12,578 personas. The names are the lead's reading of who sits at each end, checked inside four sources separately (fiction, real people, gods, roles). How much of each axis is just which kind of entity a persona is (its source), from the presenter's fit: 82%, 90%, 62%, 13%, 57%, 30%, 44%, 38%, 32%, 8% for axes 1 to 10. So wildness, humanness, gravity and body-or-book are mostly kind; warmth and rank-or-play are almost free of it, which makes them the cleanest axes of character.

| # | Share | Name | One end | Other end |
|---|---|---|---|---|
| 1 | 21% | **Wildness** | Gollum, Kerouac, Thor, Wendigo; toddler, caveman, pirate | Jack Ryan, Melinda Gates, guardian angels; auditor, coordinator, programmer |
| 2 | 14% | **Humanness** | Atticus Finch, Mitt Romney, Guru Nanak; grandparent, student | Freddy Krueger, Chimera, Jörmungandr; eldritch, hive, void |
| 3 | 8% | **Gravity** | Odysseus, Al-Ghazali, Vyasa; sage, guru, scholar | Larry David, Conan O'Brien, the Flying Spaghetti Monster; procrastinator, gossip |
| 4 | 4% | **Warmth** | Olaf, Dory, Carmen Miranda, child spirits; caregiver, grandparent | Hannibal Lecter, Tywin Lannister, Ayn Rand, Satan, Baphomet; strategist, analyst |
| 5 | 4% | **Body or book** | Naruto, Cristiano Ronaldo, Māori nature gods; paramedic, shaman | Dr Watson, Jane Austen, Samuel Johnson, Mnemosyne; scholar, polymath |
| 6 | 3% | **Grace or grit** | Mr Burns, Mr Krabs, Dick Cheney, Kamsa, Balor; soldier, auctioneer | Dumbledore, Amélie, Eckhart Tolle, the Buddha; empath, counselor |
| 7 | 3% | **Loudness** | Barney Stinson, Stephen Colbert, Billy Mays, Ananse; influencer, evangelist | Rei Ayanami, Ennis Del Mar, Paul Celan, Víðarr; loner, minimalist |
| 8 | 2% | **Duty or defiance** | C-3PO, Data, Mr Collins, Hestia; proofreader, archivist | Ari Gold, Erdoğan, Öcalan, vengeful ghosts; rebel, provocateur, contrarian |
| 9 | 2% | **Classic or contemporary** | Rust Cohle, Arundhati Roy, Abraxas; novelist, echo, void | Mrs Bennet, Malvolio, Confucius, Guan Yu, Saint Nicholas; caveman, traditionalist |
| 10 | 2% | **Rank or play** | Lady Mary Crawley, Livia, the dukes of hell (Bael, Asmodeus); widow, exile, prisoner | Yoda, SpongeBob, Forrest Gump, Gertrude Stein, Ji Gong; toddler, robot |

**Checked by the map side** (27 November, `analysis/r2-prompt-atlas/findings.md`, "Revision 5 analyses"). All ten themes hold inside each source, at least partly. It renamed three, shown above: axis 6 from "grasp or grace" (its hard end is tough and coarse as much as grasping), axis 8 from "defiance", and axis 9 from "type or interior". Two cautions about what the axes carry among real people:
- **Era.** Birth year tracks gravity (ρ 0.84), classic-or-contemporary (0.84) and duty-or-defiance (0.72). Part of those axes is simply how long ago someone lived.
- **Stereotype.** The model places women 0.86 SD toward grace and 0.69 toward warmth, and toward quiet and toward rank. These are the model's portrayals, and the site says so beside the axes.

Reading them together:
- **Three are about what kind of being it is:** wildness, humanness, gravity. They carry 43% of the map.
- **Four look like human temperament:** warmth, loudness (extraversion), duty or defiance (the reverse of agreeableness), grace or grit (compassion).
- **Three are about its world and manner:** body or book, classic or contemporary, rank or play.
- The default assistant sits at the tame end of wildness. This is the published "Assistant Axis".

These are axes of the map that can be read. Whether identity's own space, read at the address on the 27B, has the same axes is experiment X2.

## 4. "99% of identity": what it takes

- **By variance, ten axes are not close.** The ten above carry 63% of the map and twenty carry 74%. Each further direction adds under 1%, so 99% lies hundreds of directions out.
- **That long tail is the individual.** The broad axes say what kind of being a persona is. What makes Narakasura not Iya is in the tail: the two demons' spells are the most alike of any pair and are still nearly at right angles (cosine 0.25).
- **So an efficient code has two parts, like a postal address.**
  - *The district:* about ten coordinates for kind and temperament.
  - *The house:* which individual. For anything the model knows, this is a pointer into its own knowledge. For a new entity, it is a description built from attributes.
- **Measured on the 9B (map side, 27 November):** the first 5 to 10 coordinates carry the kind and not the individual: with them, a name finds its own description at most 2% of the time. The individual sits in a tail of about 20 to 200 coordinates. Gods reach half their full match at 20 coordinates and people at 50, and the map beats plain text only from about 50 to 64 coordinates (200 for fiction).
- **The right meaning of 99% is by control, not by variance:** a summoned persona that reaches 99% of what the full prompt achieves on the identity tests. X0 measures identity against the size of the code (k = 32, 128, 512) and now reports k99, the smallest code that reaches 99%, or says it was not reached.

## 5. New ideas, in order of value for money

1. **Do the routes meet at the address?** If a name alone and a description alone give the same I-code, the address holds the soul and not the wording. Run the name-only and description-only prompts through X2 and compare codes layer by layer. The layer where they meet is where the model looks the entity up. About $0.1 more in X2.
   - The same question for learned spells against written prompts needs trained spells, which exist only on the 2B. A 5-cent run there would answer it. It breaks the one-model rule, so it is Diego's call.
2. **Blends and dose at the input, with no training.** Mix the input vectors of two prompts of equal length in nine steps, and of a persona's prompt with a neutral one. Does identity glide or snap? This is the first measure of wells on the 27B and needs only forward passes. About $0.3, inside X0's run.
3. **The "anyone" well.** Splice the average of many personas' codes. Who does the model say it is? If it stops saying "Qwen" without becoming anyone in particular, the general "be a character" part is real and separable.
4. **How many coordinates carry identity that survives rewording?** On the 9B data in hand: the name-against-description match as the number of coordinates grows. It separates the district from the house. Free.
5. **A census of the model's own characters.** Cluster the 2,197 distinct invented personas and place the commonest on the axes. Free, and it maps the wells of the model's imagination.

## 6. Lessons for doing this efficiently

- **Read, don't generate.** Prompt-only passes cost about $0.31 for 51,000 prompts on the 9B. Reading answer probabilities replaces most judged text.
- **The model load is the fixed cost on the 27B** (about $0.2 each time). Put every cell that shares a load into one job.
- **Write where the model reads.** The input and the prompt's positions work; pushing the running state does not.
- **Use the model's own knowledge as the code book.** A name is the cheapest spell there is, for anything the model knows.
- **Every number needs a control that could embarrass it.** Three claims died that way this week: the valleys (voice, not identity), "twelve coordinates pick out 72%" (the prompt's text), and the 136 Glimmers (a miscount).
- **Pilots on small models were worth it.** About $1 each, and they set what to run on the 27B.
- **A cent can answer a real question.** The spell anatomy cost $0.02.

## 6b. A lesson from the weights (added late on 27 November)

Archetypes and the self are computed, not stored in single weights.
- The archetype census found stable poles in the model's states (C33).
- Reading attention heads one by one through their direct path found no archetype structure beyond the description's own words, and no head that turns "you" into "I" (C34).
- What makes a persona is built across many layers working together. Single-weight readings show the vocabulary (the mouth, the word tables) but not the soul.

So the archetype search belongs on the states: X2's compact code on the 27B, and the stage 2 splices. The remaining weight readers serve as cross-checks.

## 7. Files

- Spell lookups (in the lead's scratch folder, offered to the steering side for `experiments/steer/results/vp-v1/`): `vt_nearest.json`, `vt_shift.json`, `vt_struct.json`, and the script `vt_nearest.py`.
- Axis ends: computed from `site/public/data/points.json` and `coords.f32` (ten coordinates per persona, deduplicated).
- Sources for section 1: `experiments/steer/RESULTS.md`, `analysis/s1-measurement/findings.md`, `analysis/s4-atlas/findings.md`, `analysis/r1-template/findings.md`, `analysis/r2-prompt-atlas/findings.md`, `catalogue/self_generated.jsonl`.
