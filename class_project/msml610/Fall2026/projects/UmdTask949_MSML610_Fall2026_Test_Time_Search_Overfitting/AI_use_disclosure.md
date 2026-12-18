# AI Use Disclosure

- This file describes how AI assistants were used in the research project
  "Verifier Co-Fooling Under Test-Time Search"
- Sahil Mariwala directed the work, decided what was run and what is claimed, and is
  responsible for the content of every deliverable

## What the Assistants Did

- The assistants were used to speed up the work in these areas:
  - **Hypothesis testing**:
    - Ran author's planned analyses and computed their intervals
  - **Code development**:
    - Assisted with code creation: the `tailcofool` package, the experiment scripts,
      the harness, and the tests
  - **Deployment**:
    - Prepared, started, and monitored the generation and scoring runs on a
      machine with a GPU
  - **Writing**:
    - Assisted with paper drafts, blog post, README, and text in jupyter notebooks
  - **Grading**:
    - The second grading of the audit samples of both runs was done by an AI
      assistant, the model Claude Fable 5.2
      - `results_summary/gpu_deep_tail_audit.csv` and
        `results_summary/fresh/gpu_deep_tail_audit.csv` record each grade and its
        grader
    - The author checked a subset of the 100 answers of each audit by hand

## Checks on the Work of the Assistants

- The paper reports the predictions that failed as failed
- The numbers of the paper were checked against the tables of `results_summary/`
- The unit tests of `test/` cover the metrics and the experiment scripts
- The references of the paper were checked against their sources
