# How We Work

- Goal: the working agreements of this project, so that a new reader can tell
  what is a rule from what is a habit, and why a result is reported the way it
  is
- The decisions themselves are in [`03-decisions.md`](03-decisions.md), one
  `D<N>` per decision; the plan is in [`04-plan.md`](04-plan.md); what is done
  is in [`07-progress.md`](07-progress.md)

# Who Owns What

| Milestone | Owner | What it delivers |
| :-------- | :---- | :--------------- |
| M1 Checkpoint and resume | Linu Teresa | the store, the fork, the chess referee |
| M2 Blame profiles | Sri Ramm | repair gain per decision on chess |
| M3 Taxonomy and transfer | Linu Teresa | transfer across models and effort, Sokoban |
| M4 Cheap surrogate and feedback loop | Aahan Rembersu | the surrogate, Sokoban blame, the scaffold A/B |

- GP Saggese supervises and approves each milestone through its pull request
- The owner of a milestone writes its code, its stage reports and its section
  of the write-ups. Reviews cross over: a label set produced by one person is
  reviewed by another (see "Two Reviews" below)

# Branches and Pull Requests

- Work happens on a fork or a branch of
  [`gpsaggese/gpsaggese.github.io`](https://github.com/gpsaggese/gpsaggese.github.io),
  never on `master`
- Branch names follow the repository convention,
  `<RepoPrefix>Task<IssueNum>_<Description>`, so every branch names the issue
  it answers. This project's issue is `gpsaggese/umd_classes#677`, which is why
  branches start `UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_`
- Every commit message ends with `(gpsaggese/umd_classes#677)`
- One milestone, one pull request. The PR is the unit GP reviews, and it is
  squashed onto `master`
- Nothing large goes in a PR. See `D7` and "Artifacts" below

# Freeze the Design Before You Look

This is the rule the project is built around, and the one most worth keeping.

- A paid stage is specified, frozen and recorded **before** it runs: the job
  list, the arms, the replicate count, the model and policy, the analysis and
  the spending cap. The frozen manifest carries a design sha256, and
  `freeze.json` records it
- The analysis is fixed at freeze time too. Which test, which correction, and
  what counts as resolved are written down before any outcome is visible
- When something is decided **after** results were seen, the report says so in
  its own words, in a `Timing` line, and the earlier stage stays the primary
  record. `D19` and stage 3.3b are the worked example: 3.3b completes 3.3's
  missing continuations with 3.3's code unchanged, and its REPORT.md states
  plainly that its existence was decided with 3.3's per-decision results in
  view
- A post hoc analysis may still be reported. It is labelled exploratory, it
  carries no p-value, and it never replaces the pre-specified result. `D16` and
  3.3's amendment 6 are examples

# Report the Result You Got

- A negative or inconclusive result is written as one. M4's three headline
  results are a surrogate no better than chance, no Sokoban decision resolved
  after correction, and a scaffold A/B whose interval includes zero, and the
  write-up says exactly that
- An interval that includes zero means no effect was measured, not that there
  is no effect. An unresolved decision is not evidence of no effect
- A label describes what happened; it does not claim to have caused the
  failure. The taxonomy write-ups repeat this because it is easy to forget
- Numbers in prose come from a committed report, not from memory. Every figure
  in a milestone write-up can be traced to a `report.json` or a stage REPORT.md

# Two Reviews for Anything Judged by Reading

Solver-checked labels need no second opinion; labels that come from reading a
model's reply do.

- The first review is kept unchanged, the second is recorded beside it, and the
  agreement is reported with the disagreements listed
- M3's chess taxonomy: 44 of 48 decisions agreed, 4 disagreements kept side by
  side in `milestone3/review/REVIEW_AGREEMENT.md`
- M4's Sokoban taxonomy: 126 of 127 agreed, in
  `milestone4/experiments/m4_sokoban_taxonomy_v1/REVIEW_AGREEMENT.md`, which
  also records one item left disputed with both views written out
- Agreement between two readings says the labels are applied consistently. It
  does not make either reading correct, and both write-ups say so

# Money

- Every paid stage runs under a cap, enforced by a transactional ledger that
  reserves before each call and fails closed when the cap is reached (`D6`)
- The cap is part of the frozen design, not a runtime decision
- A stage reports what it actually settled, next to its cap
- The API key is read from a gitignored `.env`. It is never committed, never
  printed, and never passed on a command line

# Artifacts

- Checkpoint stores and ledgers stay out of git (`D7`): they are large, and the
  class rules forbid large files in a PR
- What is published instead: the frozen manifest, the results, the report, and
  the figures. Anyone can rebuild every report from those with no API calls
- The stores are archived, pinned by sha256 (`milestone4/STORE_ARCHIVES.sha256`,
  and the M1 archive's own README), and kept on the project Google Drive
- `./fetch_artifacts.sh` puts every artifact where the code expects it and
  verifies each archive against its recorded hash before unpacking. The 1.6 GB
  M4 stage stores come only with `--with-m4-stores`, because no test needs them

# Tests

- Each milestone owns its tests and its own `pytest.ini`, so pytest stops at
  the milestone directory and does not inherit the repository root
  configuration, which needs the `helpers` package (`D20`)
- `./run_all_tests.sh` runs all four suites and reports each failure's reason,
  so an absent artifact is never mistaken for a defect, and a defect is never
  hidden behind one
- A test never writes into a published stage directory. Reports written by a
  test go to a temporary directory, because a stage's own records are dated
  evidence

# Reading Order for the Docs

See [`README.md`](README.md).
