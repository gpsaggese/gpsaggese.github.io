# What the results show

**Read this as a smoke test.** One repository, 16 questions, and labels and grades drafted by Claude, which also built the system. Nobody else has reviewed them. The numbers show the prototype works end to end and where to look next. They are not evidence for the research questions yet.

## Main findings

- **Decision records matter most.** Mean grade rises from 0.56 (B0, no records) to 1.44 (B1, records as plain documents). B1 is a strong baseline: on its own it handles most "why" questions.
- **Links add what plain RAG can't do.** B1 scores 0.00 on "which decisions govern this file?" and B2's graph lookup scores 2.00, with no LLM call.
- **Decision awareness adds the warnings.** Only B3 and B4 warn about `ParticipantProfileResolver` and show "no linked code" on R3. B3 also fixes S2. But B3's perfect 2.00 reflects an easy rubric and a small question set, so it shouldn't be read as "solved".
- **The verifier made answers worse.** B4 scored 1.69 against B3's 2.00. It rejected 13 of 48 sentences, all of them accurate on our reading, and caught nothing false. Its citation-ID check never fired either. Changing the threshold doesn't fix this: 0.3 still rejects 11, and 0.7 rejects 21. The NLI model struggles with causal sentences ("removed because…") and with long sentences combining several source passages.
- **One cause of the verifier's removals was fixable, and was fixed afterwards.** The model is shown each record's title and date, but the verifier only checked sentences against the record's text. So a sentence about a date or title could never pass. Found with an extra question ("Which of these decisions is the most recent?"): the correct headline sentence scored 0.002 and was deleted, leaving an answer with a dangling "It…". The title and date are now extra passages for the verifier, so that sentence scores 0.60 and the answer reads correctly. **On the 16 test questions above, B4 is unchanged** (still 13 of 48 removed), so the 1.69 figure stands, and the remaining removals are the other causes. A first version that *prefixed* the title and date to every passage helped four questions but made two worse (M2 and D1 lost sentences they used to keep), so I switched to extra passages, which can only raise a score. Files from before the change are in `eval/before_verifier_fix/`.
- **The verifier still can't check comparisons.** "The most recent decision is the 2026-09-24 decision…" passed at 0.60 because the date and title match, not because anything verified "most recent". It would pass with the same score if some other decision were newer. Questions about newest, oldest or how many need a different mechanism.
- **The verifier isn't what produced abstention.** All five configs abstained on U1–U3, including B0, because the prompt told the model to and `gpt-5.6-terra` obeyed. So this test set can't show whether the verifier would catch an invented answer.

## RQ findings

- **RQ1:** extraction is perfect, but all 10 records share one template. That says little about messier repositories.
- **RQ2:** the commit that adds a record finds no usable code here (precision and recall 0.00). Matching references to code gets recall 0.96 but precision 0.56, because it can't read negation ("remain unchanged") and counts passing mentions.
- **RQ3:** see the tables below. `status` handling was not tested, because no record has one.
- **RQ4:** no config invented an answer. B0 wrongly abstained on 6 of 13 answerable questions. It had no records, so this is defensible.

## Predictions that were wrong

- **S2 was expected to fail everywhere,** as the implicit supersede isn't in the graph. B1, B3 and B4 scored 2 on it: the model worked it out from the record text.
- **False abstentions under B4 were expected, and didn't happen.** The harm was quieter: at least one sentence always survived, so B4 returned thinner answers without saying "no rationale". On M2 it removed 6 of 13 sentences. That's harder to notice than an abstention.

## Why to be careful

- **Three changes were made after seeing real answers:** the code route also retrieves record chunks, warnings cover the top-ranked record, and short lead-ins such as "Yes." are kept. T1's pass under B3 and B4 depends on the first two, so T1 is not an independent result.
- **Grading was only partly blind.** Config labels were hidden, but warnings and "(N sentences removed)" notes reveal the config.
- **Staleness and gaps weren't scored.** The staleness warning threshold (15) is untested, and the gap report mostly reflects having indexed only 10 of 113 records.
- **Cost wasn't measured.** Check the OpenAI dashboard for the actual spend.

## Suggested next steps

1. **Have a teammate review the gold labels and grades.** Grades are in `eval/grades.csv`.
2. **Change the verifier to flag sentences rather than delete them.** It costs answer quality and has shown no benefit so far.
3. **Add harder unanswerable questions,** so the verifier can actually be tested against invented answers.
4. **Add negation handling to the linker,** which is the clearest cause of its low precision.
5. **Run on a second repository with a different template.** Only that can test RQ1 and RQ2 properly.
