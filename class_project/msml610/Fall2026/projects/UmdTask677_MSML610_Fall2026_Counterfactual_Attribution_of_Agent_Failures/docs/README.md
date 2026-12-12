# Docs

These docs plan and record the Counterfactual Attribution of Agent Failures
project: what it must do, why it is built this way, what was run, what was
found, and how to work on it. Issue `gpsaggese/umd_classes#677`.

- **Start here**: [`09-onboarding.md`](09-onboarding.md), from a fresh clone to
  a green test run, then [`04-plan.md`](04-plan.md) for the vocabulary and the
  roadmap
- **Then**: [`07-progress.md`](07-progress.md) for what is done and what each
  milestone found, and the four milestone write-ups for the detail
- **Before changing anything**: [`08-how_we_work.md`](08-how_we_work.md), and
  [`03-decisions.md`](03-decisions.md) for why a thing is the way it is
- **Component READMEs** live with their code: `../README.md` for the project
  and the Docker and test entry points, `../milestone1/README.md` (a pointer:
  M1's code is at the project root), `../milestone2/README.md` and
  `../milestone3/README.md`. Each stage folder under
  `../milestone4/experiments/` carries its own `REPORT.md`

## Structure of the Dir

`docs/` has no subdirectories. Every doc sits at the top level, and the
numbered ones start with the slot number that gives the reading order, so
`ls docs/` lists them in the order a person reads them. A missing slot means
that doc does not exist; the other numbers do not shift.

| Subdir | Contents |
| :----- | :------- |
| (none) | all docs are at the top level of `docs/` |

## Description of Files

| File | Description | Cluster |
| :--- | :---------- | :------ |
| [`03-decisions.md`](03-decisions.md) | Why it is built this way: `D1` to `D20`, each with its reason | Specs |
| [`04-plan.md`](04-plan.md) | What to build in which order, with the definitions the whole project uses | Plans |
| [`07-progress.md`](07-progress.md) | What is done, what was found, what is next, and the history | Plans |
| [`08-how_we_work.md`](08-how_we_work.md) | Who owns what, the branch and PR flow, and the freeze-before-you-look rule | Onboarding |
| [`09-onboarding.md`](09-onboarding.md) | From a fresh clone to a green test run, and what will trip you up | Onboarding |
| [`10-glossary.md`](10-glossary.md) | The terms used in the code and the reports | Onboarding |
| [`milestone1.md`](milestone1.md) | M1: checkpoint and resume, and how to reproduce it | Reports |
| [`milestone2.md`](milestone2.md) | M2: repair gain per decision on 48 chess decisions | Reports |
| [`milestone3.md`](milestone3.md) | M3: transfer across models and effort, and the Sokoban task family | Reports |
| [`milestone4.md`](milestone4.md) | M4: the cheap surrogate, Sokoban blame profiles, the scaffold A/B | Reports |

The milestone write-ups are unnumbered, so they are listed after the numbered
docs. Their cluster is written as "Reports" because they record results, which
none of the four standard clusters covers.

Add a row here when a doc is added, and remove it when one is deleted, in the
same pull request.
