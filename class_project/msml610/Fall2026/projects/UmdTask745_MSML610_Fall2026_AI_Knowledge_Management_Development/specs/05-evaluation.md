# 05. Evaluation

**Status:** draft for review. Lane 3 of `workflow.drawio`. Run by `python -m adrqa eval`.

**Read this first.** All gold labels are drafts, written by the same author as the system (Claude), from the same reading of the records. Until a teammate has reviewed them, results count as a **smoke test**. Sixteen questions also can't support claims about small differences between configs.

The draft-label warning above applies to the original **development experiment (10 ADRs, 16 questions)**. The final 30-ADR index also supports a separate, frozen 20-question held-out experiment with 40 answer outputs graded by two human annotators. See [held-out results](../eval/heldout/RESULTS.md), [annotation evidence](../eval/heldout/ANNOTATION.md), and the [corpus summary](../eval/corpus_summary.json).

## Ablation ladder (`b0`–`b4`, `be1`–`be4`)

Hybrid retrieval, chunking of code, and the prompt stay the same throughout.

| Config | `use_adrs` | `use_links` | `decision_aware` | `verify` |
|---|---|---|---|---|
| **B0** plain RAG over README and code | off | off | off | off |
| **B1** + records as ordinary documents | on | off | off | off |
| **B2** + linked files as context, graph route | on | on | off | off |
| **B3** + decision awareness | on | on | on | off |
| **B4** full system | on | on | on | on |

The diagram says each step is one flag. **`decision_aware` is a deliberate bundle** of field chunking, Rationale weighting, supersedes and references expansion, and staleness warnings. Sixteen questions can't separate these anyway, and splitting them would add five more configs. **B3 also cannot test status handling**, because no record has a status.

## Gold sets (`gold`, `m2`)

| File | Size | Used for |
|---|---|---|
| `gold/extraction.json` | 10 records | RQ1 |
| `gold/linking.json` | 10 records | RQ2 |
| `gold/qa.json` | 16 questions | RQ3, RQ4 |

Questions by type:

| Type | IDs | What it tests |
|---|---|---|
| Rationale | R1, R2, R3 | Plain "why". R3 is on an unlinked record, so it must show no score |
| Superseded | S1, S2 | S1 explicit, S2 implicit (expected to be hard) |
| Code → decision | C1, C2, C3 | Graph lookup |
| Multi-hop | M1, M2 | `references` edges |
| Design intent | D1, D2 | Search by intent, not keywords |
| Stale | T1 | Real drift. Added beyond the planned 15 because the corpus contains a real case |
| Unanswerable | U1, U2, U3 | U1 and U2 are near-misses where the word appears; U3 has a false premise |

U1–U3 are unanswerable within these 10 records and the code. Records outside the set are not indexed.

## Metrics (`metrics`, `m1`)

| RQ | Metric |
|---|---|
| RQ1 extraction | Field-level precision, recall and F1. Title, date, references and supersedes compare exactly. Decision, Rationale and Approach compare by anchor |
| RQ2 linking | Precision and recall of files per record, for each signal and combined. Directory labels expand to non-test code files. An empty gold list with an empty result counts as correct |
| RQ3 answers | Rubric (0 wrong, 1 partial, 2 correct) using `must_include` and `must_not`. Citation precision and recall. Retrieval recall@8 of gold sources. Per config and per question type |
| RQ4 grounding | On U1–U3: abstained or invented. On the other 13: false abstentions. Per config |
| Warnings | Did T1 show the dead-identifier warning? Did R3 show `no_linked_code` and no score? |
| Gap report | Not scored. Inspected by eye |

**Grading:** the team grades answers by hand, as the rubric requires judgement. A script prepares a sheet with answers shuffled and config labels hidden, to reduce bias. The prototype can also output a keyword pre-check, labelled as not being the final grade.

## Linker baseline, already measured

Applying the rules in `03-offline-pipeline.md` to the draft labels, using `tools/verify_specs.py`:

<!-- LINK_BASELINE -->
| Record | Linked | Gold | Precision | Recall |
|---|---|---|---|---|
| `2024-10-10-daps-deprecation` | 0 | 0 | n/a (correct: none linked) | n/a |
| `2025-02-07-http-proxy-data-plane-deprecation` | 0 | 0 | n/a (correct: none linked) | n/a |
| `2025-05-28-dataspace-profile-context` | 3 | 2 | 0.67 | 1.00 |
| `2025-07-25-multiple-participant-identifiers` | 16 | 9 | 0.56 | 1.00 |
| `2025-08-26-participant-context` | 15 | 15 | 1.00 | 1.00 |
| `2025-10-15-participant-context-config` | 6 | 3 | 0.50 | 1.00 |
| `2025-10-29-participant-identifiers` | 4 | 4 | 1.00 | 1.00 |
| `2026-05-11-multi-profile-virtual-connector` | 49 | 17 | 0.35 | 1.00 |
| `2026-09-22-per-participant-resource-ids` | 21 | 17 | 0.67 | 0.82 |
| `2026-09-24-remove-atomikos` | 14 | 8 | 0.57 | 1.00 |
| **All** | 128 | 75 | **0.56** | **0.96** |

## Expected to fail, and why that's fine

Saying this in advance keeps us honest about what the results show:

- **S2** under every config: the implicit supersede is not in the graph.
- **B0** on nearly all questions: it has no records. This is the point of the baseline.
- **Linker precision** on 2026-05-11 and 2026-09-24: no negation handling.
- **Linker recall** on 2026-09-22: SQL tables do not resolve.
- **False abstentions under B4:** the NLI model may reject correct technical paraphrases.

## Output

`prototype/eval/results.md`: a table per RQ, per-question answers for all configs, and a list of failures with a likely cause for each.
