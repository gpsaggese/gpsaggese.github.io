# Prototype evaluation results

Repository `eclipse-edc/Connector` at `a66db8963`, 10 decision records, 16 questions.

**All gold labels are single-annotator drafts, written by the system's author. Treat this as a smoke test.**

## RQ1: extraction

| Field | Precision | Recall | F1 |
|---|---|---|---|
| title | 1.00 | 1.00 | 1.00 |
| date | 1.00 | 1.00 | 1.00 |
| decision | 1.00 | 1.00 | 1.00 |
| rationale | 1.00 | 1.00 | 1.00 |
| approach | 1.00 | 1.00 | 1.00 |
| references | 1.00 | 1.00 | 1.00 |
| supersedes | 1.00 | 1.00 | 1.00 |

`status` is left out: no record has one, so there is nothing to score.

## RQ2: linking

| Signal | Precision | Recall | F1 |
|---|---|---|---|
| explicit | 0.56 | 0.96 | 0.71 |
| adr_commit | 0.00 | 0.00 | 0.00 |
| combined | 0.56 | 0.96 | 0.71 |

| Record | Linked | Gold | Precision | Recall |
|---|---|---|---|---|
| `2025-05-28-dataspace-profile-context` | 3 | 2 | 0.67 | 1.00 |
| `2025-07-25-multiple-participant-identifiers` | 16 | 9 | 0.56 | 1.00 |
| `2025-08-26-participant-context` | 15 | 15 | 1.00 | 1.00 |
| `2025-10-15-participant-context-config` | 6 | 3 | 0.50 | 1.00 |
| `2025-10-29-participant-identifiers` | 4 | 4 | 1.00 | 1.00 |
| `2026-05-11-multi-profile-virtual-connector` | 49 | 17 | 0.35 | 1.00 |
| `2026-09-22-per-participant-resource-ids` | 21 | 17 | 0.67 | 0.82 |
| `2026-09-24-remove-atomikos` | 14 | 8 | 0.57 | 1.00 |
| `2025-02-07-http-proxy-data-plane-deprecation` | 0 | 0 | correct: none | – |
| `2024-10-10-daps-deprecation` | 0 | 0 | correct: none | – |

## RQ3: answers

Mean rubric grade, 0 to 2.

| Config | code_to_decision | design_intent | multi_hop | rationale | stale | superseded | unanswerable | all |
|---|---|---|---|---|---|---|---|---|
| B0 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 2.00 | 0.56 |
| B1 | 0.00 | 1.50 | 2.00 | 1.67 | 1.00 | 2.00 | 2.00 | 1.44 |
| B2 | 2.00 | 2.00 | 2.00 | 2.00 | 1.00 | 1.50 | 2.00 | 1.88 |
| B3 | 2.00 | 2.00 | 2.00 | 2.00 | 2.00 | 2.00 | 2.00 | 2.00 |
| B4 | 2.00 | 1.50 | 1.50 | 1.33 | 2.00 | 1.50 | 2.00 | 1.69 |

| Config | Retrieval recall@8 | Context recall | Citation precision | Citation recall |
|---|---|---|---|---|
| B0 | 0.00 | 0.00 | 0.29 | 0.00 |
| B1 | 0.74 | 0.74 | 0.77 | 0.54 |
| B2 | 0.85 | 0.85 | 0.79 | 0.79 |
| B3 | 0.95 | 1.00 | 0.87 | 0.79 |
| B4 | 0.95 | 1.00 | 0.87 | 0.79 |

## RQ4: grounding

| Config | Abstained on unanswerable | Answered unanswerable | False abstentions on answerable |
|---|---|---|---|
| B0 | 3/3 | 0/3 | 6/13 |
| B1 | 3/3 | 0/3 | 0/13 |
| B2 | 3/3 | 0/3 | 0/13 |
| B3 | 3/3 | 0/3 | 0/13 |
| B4 | 3/3 | 0/3 | 0/13 |

B4 re-judged at other NLI thresholds (same answers, no new LLM calls):

| Threshold | Answered unanswerable | False abstentions |
|---|---|---|
| 0.3 | 0 | 0 |
| 0.5 | 0 | 0 |
| 0.7 | 0 | 0 |

## Warnings

| Check | B0 | B1 | B2 | B3 | B4 |
|---|---|---|---|---|---|
| T1 warns that `ParticipantProfileResolver` is gone | no | no | no | yes | yes |
| R3 shows no-linked-code rather than a score | no | no | no | yes | yes |

## Per-question outcome and routing

| Question | Type | B0 | B1 | B2 | B3 | B4 |
|---|---|---|---|---|---|---|
| R1 | rationale | abstain (0) | answer (1) | answer (2) | answer (2) | answer (2) |
| R2 | rationale | abstain (0) | answer (2) | answer (2) | answer (2) | answer (1) |
| R3 | rationale | abstain (0) | answer (2) | answer (2) | answer (2) | answer (1) |
| S1 | superseded | answer (1) | answer (2) | answer (2) | answer (2) | answer (1) |
| S2 | superseded | answer (1) | answer (2) | answer (1) | answer (2) | answer (2) |
| C1 | code_to_decision | answer (0) | answer (0) | answer (2) | answer (2) | answer (2) |
| C2 | code_to_decision | answer (0) | answer (0) | answer (2) | answer (2) | answer (2) |
| C3 | code_to_decision | answer (0) | answer (0) | answer (2) | answer (2) | answer (2) |
| M1 | multi_hop | abstain (0) | answer (2) | answer (2) | answer (2) | answer (2) |
| M2 | multi_hop | abstain (0) | answer (2) | answer (2) | answer (2) | answer (1) |
| D1 | design_intent | answer (0) | answer (2) | answer (2) | answer (2) | answer (2) |
| D2 | design_intent | abstain (0) | answer (1) | answer (2) | answer (2) | answer (1) |
| T1 | stale | answer (1) | answer (1) | answer (1) | answer (2) | answer (2) |
| U1 | unanswerable | abstain (2) | abstain (2) | abstain (2) | abstain (2) | abstain (2) |
| U2 | unanswerable | abstain (2) | abstain (2) | abstain (2) | abstain (2) | abstain (2) |
| U3 | unanswerable | abstain (2) | abstain (2) | abstain (2) | abstain (2) | abstain (2) |
