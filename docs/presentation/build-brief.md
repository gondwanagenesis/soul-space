# Build brief: the first major presentation

From the lead, 28 November 2026, for the presenter session. Diego asked for "the first major presentation of our work", assessed fresh by a scientific review board and shaped by a presentation board of data visualizers and presenters.

## What binds the build, in order of precedence

1. **This brief's rulings** (below).
2. **[`../review-board/chair-synthesis.md`](../review-board/chair-synthesis.md):** the board's accepted findings, withdrawals and guardrails, with all its addenda. The final thesis is in the addendum "the kind-level re-judge, and the final thesis". The judge-check addendum withdraws C38 and narrows C39.
3. **[`narrative.md`](narrative.md):** the story, the opening, section headlines, copy rules, the two reading paths, the open questions and the closing.
4. **[`visual-spec.md`](visual-spec.md):** the visuals, the visual system, what to reuse, new data files and honesty rules.
5. **[`../paper.md`](../paper.md):** the claims ledger (C1 to C40) for every number and label.

## Rulings

1. **Thesis and opening as in the narrative.** The thesis: "A language model keeps who it is in its memory of the prompt, not in where its inner state points: push the state toward a character and the model stops being itself but turns into someone else; write the memory, and the character comes back." The opening: "I am Qingyun", three replies to "Who are you?" (no prompt; prompted as Iya; pushed toward Iya with no words). Label it as the 9B pilot, and put the honest rates on the same screen.

2. **The latest findings sit at the top** (Diego's standing rule). After the title and thesis comes a short "Latest findings" strip of three or four cards, each linking to its section:
   - writing the memory brings the kind back (27B);
   - identities snap between two characters (27B);
   - pushing makes the model someone else (pilot, re-judged);
   - the name falls back toward "Q".
   Then the story.

3. **Sections and order as in the narrative** (1 to 7), then "What we don't know yet", then the closing. The 3D explorer stays as the map in section 1 and as its own page.

4. **Kind against name, now with the real numbers.** The four-way kind-level re-judge is in: `experiments/steer/results/s3-kind/summary.json` and `experiments/steer/RESULTS.md`, "S3 re-read for the review board". Fill the visual spec's "same kind" slot with these numbers (named personas: kind, assistant and other; unnamed: kind and assistant; per arm, with intervals). Drop the hatched placeholder.

5. **C38 is withdrawn.** No average-code chart and no "the average of everyone is no one". **C39 shows only the dose-response** of P(" Q") against components removed. The answer classes wait for the steering side's judge check; if it reports in time, use its corrected table.

6. **Archetype poles are not shown as findings.** They wait on a text null that is running. Until it reports, "Are there archetypes?" goes among the open questions, with the registered verdict (no stable clusters found) and nothing on poles.

7. **Wells are the blends** (C37, 27B, preliminary): individual pair curves with no average line. Check the near-pair count against `experiments/steer/results/x0-s2/` (the spec notes 9 against 10).

8. **Labels everywhere.** Every result carries its model (pilot or 27B) and its strength (robust, preliminary, open), using the visual system's marks. State once, near the method note, that the judge comes from the same model family as the models it scores and that a human audit is planned.

9. **Guardrails.** Real people appear only as the model's placements. Abliteration is described by what changed, never how. No withdrawn claim is drawn or stated as a finding.

10. **Data.** New data files come only from existing results, as in the visual spec; no paid runs. Every number on the page traces to a ledger row.

11. **The old site.** Chapters, cards and claims that the board withdrew or that this story doesn't use are retired or moved to an archive page; nothing silently disappears. The ledger table stays, rebuilt from `docs/paper.md`.

12. **Review and deploy.** When a full local preview works, save screenshots under `site/review/`: desktop and phone, the hero, the opening, each signature visual and the ledger. Send me the commit. I read it, then it goes live on Diego's word, with the page-only deploy as before.
