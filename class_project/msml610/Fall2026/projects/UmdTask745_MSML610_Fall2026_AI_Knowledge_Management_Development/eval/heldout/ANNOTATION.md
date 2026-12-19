# Held-Out Annotation

The held-out experiment contains 20 questions, each answered by ordinary
document search and decision-aware search, for a total of **40 answer outputs**.
The answers were shuffled and assigned IDs; configuration labels are stored
separately in [grading_key.csv](grading_key.csv).

## Grading Materials

| File | Contents |
| :--- | :--- |
| [grading_sheet.csv](grading_sheet.csv) | Original blind sheet, including the answers, record and citation links. Use this sheet for independent grading. |
| [heldout_grading_pack.md](heldout_grading_pack.md) | Original self-contained grading pack and record text. |
| [grades_human_annotator1.csv](grades_human_annotator1.csv) | First human annotator's 40 grades. |
| [grades_human_annotator2.csv](grades_human_annotator2.csv) | Second human annotator's 40 grades. |
| [grades_annotator1_gemini.csv](grades_annotator1_gemini.csv) | Original first score file preserved unchanged; prior model-grading label corrected by the project team. |
| [grades_annotator2.csv](grades_annotator2.csv) | Original second score file preserved unchanged. |
| [graded_sheet.csv](graded_sheet.csv) | Consolidated 40-row record with both human grades, agreement per answer and exact answer hash. |
| [annotation_agreement.py](annotation_agreement.py) | Recompute exact agreement and unweighted Cohen's kappa from two grade files. |

The consolidated sheet joins grades by answer ID and verifies each answer's
text and stored hash against the archived answers and grading key. Both
original grade files are unchanged. The columns named
`archived_annotator_1_grade` and `archived_annotator_2_grade` preserve the
original scores. Following the team's confirmation that the original scores
were assigned by humans, both human grade columns contain those same
values; no grades were changed. The human comment fields remain blank
because annotator comments were not recorded.

## Rubric

Each annotator evaluates the answer against the named architecture decision
record and supplied citations, using the preregistered three-point rubric:

- **2 (correct):** Correct and supported. A reader could act on the answer.
- **1 (partial):** Partly correct, incomplete, cites the wrong source, or
  hedges enough to prevent useful interpretation.
- **0 (incorrect):** Wrong, invented, or abstains when the record contains
  the answer.
- **Appropriate abstention:** If the record genuinely does not answer the
  question, declining to answer earns 2.

Use an independent copy of the original blind sheet, not the pregraded
consolidated sheet, when performing independent human grading. Record
uncertainty as a comment and preserve all initial scores before adjudication.

## Agreement

Two humans independently reviewed the 40 answer outputs using the rubric
and agreed on 34 answers, as confirmed by the project team. Calculating
agreement directly from the archived human grade files gives the following
grade distributions.

| Grade | First annotator | Second annotator |
| :---: | ---: | ---: |
| 0 | 1 | 1 |
| 1 | 6 | 4 |
| 2 | 33 | 35 |
| Total | 40 | 40 |

| Metric | Value |
| :--- | ---: |
| Exact agreement | 34/40 (85%) |
| Disagreement | 6/40 (15%) |
| Expected chance agreement | 73.75% |
| Cohen's kappa (unweighted) | 0.4286 |

Expected chance agreement is calculated as
`(1 × 1 + 6 × 4 + 33 × 35) / 40² = 0.7375`. Cohen's kappa is
`(0.85 - 0.7375) / (1 - 0.7375) = 0.4286`. Most grades are 2,
so the 85% observed agreement corresponds to moderate chance-corrected
agreement rather than near-perfect reliability.

The archived grade files disagree only between grades 1 and 2, on
answer IDs **1, 10, 17, 27, 31, 37**. Neither archived grade file contains
written justifications. The disagreement interpretations in
[RESULTS.md](RESULTS.md) are retrospective, not grader comments.

## Provenance

The earlier held-out report described the graders as language models and
one original filename contains "gemini". On December 18, 2026, the project
team confirmed that those recorded grades were actually assigned by humans.
The human grade archives are byte-identical copies of the original score
files, not new or generated annotations. The original files remain intact
for traceability; the report and consolidated grade sheet use the corrected
human-grader attribution. Individual grader identities are not included.

Reproduce the agreement calculation from the prototype root:

```bash
python eval/heldout/annotation_agreement.py eval/heldout/grades_human_annotator1.csv eval/heldout/grades_human_annotator2.csv
```
