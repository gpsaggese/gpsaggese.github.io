# Held-out evaluation

A second evaluation, built to answer the objection that the original one was not independent:
the system's author selected the corpus, wrote the questions, graded the answers, and changed
the system after seeing those answers.

## Design

| | Development set (original) | Held-out set (this) |
|---|---|---|
| Records | 10, hand-picked (`specs/01-corpus.md`) | 20, drawn at random, seed 745, from the 101 unused |
| Questions | 16, written against the chosen records | 20, one per record, written from record **titles only** |
| Graders | draft author/model grades | two independent human annotators |
| Tuned on it? | yes — three changes made after seeing answers | no; one run, no retries |

Corpus for this run: 30 records (the original 10 plus the 20 drawn). Configurations compared:
**B1** (records as plain documents) and **B3** (full decision-aware system).
Grading was blind to configuration and rows were shuffled. Pre-registered in `../../heldout_questions.json`.

## Result

| | B1 | B3 | Gap |
|---|---|---|---|
| Human annotator 1 | 1.75 | 1.85 | +0.10 |
| Human annotator 2 | 1.75 | 1.95 | +0.20 |
| **Averaged** | **1.75** | **1.90** | **+0.15** |
| *Development set, for comparison* | *1.44* | *2.00* | *+0.56* |

Inter-annotator agreement: **34/40 (85%)**.

Expected chance agreement is 73.75%; unweighted Cohen's kappa is
**0.4286**. Both human annotators' grades are archived in the
[first](grades_human_annotator1.csv) and [second](grades_human_annotator2.csv)
grade files and [graded_sheet.csv](graded_sheet.csv).
[ANNOTATION.md](ANNOTATION.md) documents the team's correction of the earlier
model-grading labels and the unchanged score provenance.
Paired sign test, averaged grades: B3 better on 5 questions, B1 on 2, 13 tied. **p = 0.45, not significant.**

**The development-set advantage did not replicate.** On unseen records with independent graders,
B3's edge over the plain-document baseline is +0.15 and indistinguishable from noise at n=20.
The baseline scored higher than the development set suggested (1.44 to 1.75) and B3 scored lower
(2.00 to 1.90).

## What the system got right, with a mechanism

- **Q13** - "Which policy scope applies to contract agreements?" B1 answered from a *code* file
  (`ApprovalContractNegotiationPolicyContext.java`) and gave `approval.contract.negotiation`.
  The record states `contract.agreement`. B3 routed to the record and answered correctly.
  Both annotators found this independently. A documented case of routing preventing a
  confidently wrong answer sourced from code.
- **Q17** - "What alternatives to CEL were considered?" Both configurations abstained, and both
  annotators confirmed the record records no rejected alternatives, so abstaining was correct.
  The development set could not show this: every configuration abstained there, B0 included,
  and B0 has no verifier.

## Grader disagreements are systematic

The following are retrospective interpretations of the six splits; the
annotators' original files contain scores but no written reasons:
- rows 1, 31: annotator 2 penalised claims cited to *code* that are absent from the named record;
  annotator 1 accepted them.
- rows 10, 17, 27, 37: annotator 1 penalised incompleteness; annotator 2 accepted it.

The rubric does not settle whether an extra-record citation, or a correct but incomplete answer,
is a 1 or a 2. A future rubric should.

## Limits

- **Grading reliability is moderate.** The two human graders assigned mostly
  full credit (means 1.80 and 1.85); part of the raw agreement is expected by
  chance. Cohen's kappa is 0.4286, and the rubric leaves ambiguity around
  partial credit. Individual reasons were not recorded.
- **n = 20 questions.** One question moves a mean by 0.05. No result here is significant.
- **Questions were still written by the system's author**, though from titles only and before any
  answer existed.
- **The development/held-out comparison confounds three changes at once**: corpus, questions and
  grader. The shrinking gap cannot be attributed to any one of them. The held-out figures stand
  on their own; the comparison is directional only.
- Three of the 20 drawn records (`embed-data-plane-selector`, `lib-module-consolidation`,
  `remove-dispatcher-registry`) carry 438, 325 and 256 links, 84% of all links in the corpus.
  `specs/01-corpus.md` records that `remove-dispatcher-registry` was *deliberately excluded* from
  the original corpus for exactly this reason. Random sampling drew it straight back, which is
  direct evidence the original corpus was not representative.

## Files

- `../../heldout_questions.json` - pre-registered draw, questions and rubric
- `answers.json` - 40 answers with an immutable hash per answer
- `grading_sheet.csv`, `grading_key.csv` - blind sheet and its key
- `grades_human_annotator1.csv`, `grades_human_annotator2.csv` - archived human grades
- `grades_annotator1_gemini.csv`, `grades_annotator2.csv` - original files kept
  unchanged (earlier grader labels corrected by the project team)
- `heldout_grading_pack.md` - the self-contained pack given to each grader
- `graded_sheet.csv` - all 40 answers and both human grade columns
- `ANNOTATION.md` - rubric, agreement calculation and grader provenance
- `../../heldout_eval.py` - generates a new run under `reproduction/` by default,
  preserving the original graded results
