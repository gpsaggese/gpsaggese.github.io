# Benchmarking Data Science Agents on Financial Time-Series Data

- **Author**: Rushil Joshi
- **Course**: MSML610 Advanced Machine Learning, Fall 2026, University of
  Maryland; research project
- **Issue**:
  [gpsaggese/gpsaggese.github.io#1028](https://github.com/gpsaggese/gpsaggese.github.io/issues/1028)
- **Objective**: a reproducible benchmark that evaluates autonomous AI agents on
  financial time-series data science tasks, under strict grading with hidden
  variants, and that shows where they fail
- **Status**: the experimental work is complete and the results below are final
  - Experiment 2, the main study, is released with its reproduction materials in
    `experiments/exp2_release/`
  - The 2 notebooks run end to end in the course Docker image (see "Run the
    Notebooks")
  - The [research paper](paper/paper.pdf) and the [blog](blog.md) are in this
    dir (see "Paper and Blog")
  - The video and the PR are still to come (see "Remaining Work")
- **Input**: synthetic financial time series and the task of each benchmark case
- **Output**: the strict grade of each agent configuration on each case, with
  diagnostic metrics, figures, and the evidence to check them
- **Users**: researchers who compare data science agents, and the course reviewers

## Studies at a Glance

- 3 studies, never pooled: each has its own frozen protocol, tasks, and records

| Study | Date | Tasks | Agents, model | Trials | Strict passes | Records |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Preliminary pilot (`D67`) | 2026-12-11 | 3: `FTS-01A`, `01B`, `02A` | Goose `A5`, `qwen3:8b`, 8,192 context | 3 | 1 of 3 | `experiments/pilot_goose/` |
| Experiment 1, the follow-up (`D69` to `D75`) | 2026-12-14 | 6: `FTS-01A` to `05A` | Goose `A5i`, OpenCode `A7i`, `qwen3:8b`, 8,192 context | 12 | 0 of 12 | `experiments/followup_trials/`, `followup_release/` |
| Experiment 2 (`D76` to `D96`) | 2026-12-18 | 8, on fresh synthetic instances | Goose `A5i16`, OpenCode `A7i16`, OpenHands `A8b`, `qwen3:8b`, 16,384 context | 48 | 2 of 48 | `experiments/exp2_trials/`, `exp2_release/` |

- The pilot is exploratory: its one pass is on `FTS-01A`, a task used during
  development, and it ran before the isolation of `D70`
- Experiment 1 used the earlier agent image and context; its results stay an
  immutable record (`D76`)

## Benchmark Architecture

- Every stage is a plain Python module of this dir, around the Harbor 0.27.0
  framework:

| Stage | Files | What it does |
| :-- | :-- | :-- |
| Generate data | `fin_ts_agents_generate_data.py`, `fin_ts_agents_datagen.py` | Synthetic prices of each case from a master seed |
| Specify the task | `cases/fts_*/fts_*_spec.py`, `instruction.md` | Inputs, output contract, parameters, tolerances |
| Expected outputs | `cases/fts_*/fts_*_reference.py`, `fts_*_check.py`, `fin_ts_agents_make_expected.py` | A reference and an independent check that must agree |
| Build the task | `harbor/fin_ts_agents_build_tasks.py`, `harbor/task_template_exp2/` | Agent container on an internal network, separate verifier |
| Run an agent | `harbor/fin_ts_agents_run_capped.py`, `experiments/exp2_eligibility/` | Goose, OpenCode, or OpenHands on the local `qwen3:8b` |
| Verify | `cases/fts_*/fts_*_verifier.py`, `fin_ts_agents_grading.py` | Tests `T1` to `T6` in a networkless container; strict reward |
| Measure | `experiments/exp2_trials/fin_ts_agents_exp2_results.py`, `fin_ts_agents_diagnostics.py` | Results, 13 metrics, failure labels |
| Release | `experiments/exp2_release/` | Seed, hashes, saved submissions, model-free regrade |

- `fin_ts_agents.API.ipynb` walks through these stages on the real modules

## Synthetic Data

- One synthetic asset per case: daily prices from a geometric Brownian motion,
  or, for `FTS-05A`, a synthetic chronological regression dataset, with
  planted edge cases, e.g., a 15% jump, a drawdown, missing sessions, shuffled
  rows, duplicate dates, a volatility regime change
- One benchmark-only master seed drives every random stream; the stream of a
  case variant is `(master_seed, case number, variant number)`
  - Experiment 2 seed: `experiments/exp2_release/master_seed.txt`,
    `data_version` `4fd4faef809b`
- Each case has a visible input, which the agent sees, and 1 or 2 hidden
  variants with another seed and another structure, which only the verifier
  uses
- Why synthetic: exact expected values, controlled edge cases, and cheap hidden
  variants; no lawful, zero-cost, programmatic source of historical prices was
  found (`D89`), so the results describe synthetic tasks, not real markets

## Benchmark Structure

- 8 tasks in 7 families, each a single-asset synthetic price series with a
  visible input and 1 or 2 hidden variants
- The agent writes `solve.py` and the output files of the task contract; a
  networkless verifier grades them

| Case | Family | Capability | Tests |
| :-- | :-- | :-- | :-- |
| `FTS-01A` | `FTS-01` Financial Returns | Single-session simple returns | 9 |
| `FTS-01B` | `FTS-01` Financial Returns | Compounded returns | 20 |
| `FTS-02A` | `FTS-02` Market Calendars and Data Quality | Missing trading sessions | 22 |
| `FTS-03A` | `FTS-03` Rolling Statistics and Volatility | Annualized rolling volatility | 9 |
| `FTS-04A` | `FTS-04` Temporal Feature Engineering | Leakage-free features | 14 |
| `FTS-05A` | `FTS-05` Time-Series Model Evaluation | Chronological regression evaluation | 12 |
| `FTS-07A` | `FTS-07` Exploratory Data Analysis | EDA with injected data-quality issues | 12 |
| `FTS-09A` | `FTS-09` Financial Risk and Drawdowns | VaR, expected shortfall, drawdowns, Sharpe | 11 |

- The PRD planned 12 cases in 6 families (`R1`); the final scope is 6 of them
  plus 2 new cases, `FTS-07A` and `FTS-09A` (`D76`, `D89`)
  - Not built: `FTS-02B`, `03B`, `04B`, `05B`, and the backtesting family
    `FTS-06`; `FTS-08A` and `FTS-10A` were deferred
- Test groups: `T1` submission, `T2` format, `T3` values on the visible input,
  `T4` re-run of the final script, `T5` hidden variants, `T6` financial,
  temporal, or data-quality checks

## Experimental Setup of Experiment 2

- Protocol: `experiments/exp2_protocol/protocol.md`, frozen in `f864865`
  (`D92`) before trial 1
- **Configurations**, all on the same model, context, server, isolation, agent
  image, and bundles:

| Config | Framework | Output limit | Thinking |
| :-- | :-- | :-- | :-- |
| `A5i16` | Goose 1.61.1 | not sent | off |
| `A7i16` | OpenCode 1.19.6 | 2,048 tokens | off |
| `A8b` | OpenHands SDK 1.69.0 | 4,096 tokens | off |

- **Model**: `qwen3:8b`, Q4_K_M, weights `sha256:a3de86cd...`, on a dedicated
  local Ollama 0.40.16 server with a 16,384-token context; the Modelfile
  sampling defaults, no seed
- **Isolation**: each trial in a fresh Harbor 0.27.0 job; the agent container
  is on an internal network whose only exit is a relay to the local model; the
  verifier has no network
- **Limits**: 600 s of agent time; Harbor then stops the agent and grades what
  is in `/app/solution` and `/app/output`
- **Matrix**: 8 tasks x 3 configurations x 2 attempts = 48 trials, one at a
  time; round 1 (attempt 1 of all 24 pairs) before round 2, in a counterbalanced
  order
- **Retries**: only confirmed infrastructure failures, at most 2; none occurred
- **Primary outcome**: the strict binary reward, 1 only if every verifier test
  passes (`D11`), over the 16 scheduled trials of a configuration

## Experiment 2 Results

- Every trial was scored at its first launch: no infrastructure failure, no
  retry, no unscored trial; the isolation was seen and correct in all 48
- Counts, not rates of a population: n = 16 per configuration; no significance
  test is applied and no framework is ranked

### Primary Outcome and Sensitivity

| Rule | Goose `A5i16` | OpenCode `A7i16` | OpenHands `A8b` | All |
| :-- | :-- | :-- | :-- | :-- |
| **Frozen protocol** (reported) | 0 / 16 | 1 / 16 | 1 / 16 | **2 / 48** |
| Sensitivity: a timed-out trial counts as a failure | 0 / 16 | 0 / 16 | 1 / 16 | 1 / 48 |

- The 2 passes: OpenHands on `FTS-03A`, attempt 1 (9 of 9 tests), and OpenCode on
  `FTS-01B`, attempt 2 (20 of 20 tests)
- The OpenCode pass hit the 600 s limit after writing its files; protocol
  sections 5 and 6 grade what the agent left, so its reward is 1
  - PRD `R22` calls a run over the time limit an agent failure in the context
    of attributing runs that do not pass; read alone, it would make this trial
    a failure, hence the sensitivity row
  - Neither pass repeated in the other attempt

### Per Task, Both Attempts

- Each cell: reward (tests passed / tests; `timeout` at 600 s, `exit` the
  OpenCode `EPIPE` crash of `D90`)

| Case | Goose a1 | Goose a2 | OpenCode a1 | OpenCode a2 | OpenHands a1 | OpenHands a2 |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `FTS-01A` | 0 (1/9) | 0 (3/9, timeout) | 0 (1/9, timeout) | 0 (2/9, timeout) | 0 (4/9) | 0 (4/9) |
| `FTS-01B` | 0 (3/20) | 0 (2/20) | 0 (11/20, exit) | **1** (20/20, timeout) | 0 (2/20) | 0 (2/20) |
| `FTS-02A` | 0 (1/22, timeout) | 0 (1/22, timeout) | 0 (1/22, timeout) | 0 (1/22, exit) | 0 (1/22) | 0 (1/22) |
| `FTS-03A` | 0 (1/9) | 0 (1/9) | 0 (1/9, timeout) | 0 (1/9, timeout) | **1** (9/9) | 0 (3/9) |
| `FTS-04A` | 0 (3/14, timeout) | 0 (2/14) | 0 (1/14, timeout) | 0 (1/14, exit) | 0 (4/14) | 0 (2/14, timeout) |
| `FTS-05A` | 0 (2/12, timeout) | 0 (2/12, timeout) | 0 (2/12, exit) | 0 (2/12, exit) | 0 (1/12) | 0 (1/12) |
| `FTS-07A` | 0 (1/12) | 0 (1/12) | 0 (1/12, timeout) | 0 (1/12, exit) | 0 (1/12) | 0 (1/12) |
| `FTS-09A` | 0 (4/11, timeout) | 0 (2/11, timeout) | 0 (2/11, timeout) | 0 (2/11, exit) | 0 (1/11) | 0 (1/11) |

### Per Family (`R25`)

- Strict passes over scheduled trials

| Family | Cases | Goose | OpenCode | OpenHands | All |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `FTS-01` Financial Returns | `FTS-01A`, `FTS-01B` | 0 / 4 | 1 / 4 | 0 / 4 | 1 / 12 |
| `FTS-02` Market Calendars and Data Quality | `FTS-02A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |
| `FTS-03` Rolling Statistics and Volatility | `FTS-03A` | 0 / 2 | 0 / 2 | 1 / 2 | 1 / 6 |
| `FTS-04` Temporal Feature Engineering | `FTS-04A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |
| `FTS-05` Time-Series Model Evaluation | `FTS-05A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |
| `FTS-07` Exploratory Data Analysis | `FTS-07A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |
| `FTS-09` Financial Risk and Drawdowns | `FTS-09A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |

- The full metric tables per family, per configuration and family, and per case
  are in `experiments/exp2_trials/metrics.json`

### Diagnostic Metrics

- Each cell: numerator / eligible denominator; coverage is the eligible
  denominator over the 16 (or 48) scheduled trials when it is not all of them
- Diagnostics never change a reward

| Metric | Goose | OpenCode | OpenHands | All |
| :-- | :-- | :-- | :-- | :-- |
| Verified task success | 0 / 16 | 1 / 16 | 1 / 16 | 2 / 48 |
| Code generation | 9 / 16 | 7 / 16 | 8 / 16 | 24 / 48 |
| Execution success (of scripts) | 5 / 9, coverage 9 / 16 | 5 / 7, coverage 7 / 16 | 4 / 8, coverage 8 / 16 | 14 / 24, coverage 24 / 48 |
| Artifact completion | 4 / 16 | 2 / 16 | 5 / 16 | 11 / 48 |
| Schema compliance (of complete outputs) | 0 / 4, coverage 4 / 16 | 2 / 2, coverage 2 / 16 | 2 / 5, coverage 5 / 16 | 4 / 11, coverage 11 / 48 |
| Numerical accuracy (values) | 2,117 / 3,175 at coverage 0.299, 4 trials | 997 / 997 at coverage 0.094, 2 trials | 2,300 / 2,558 at coverage 0.241, 4 trials | 5,414 / 6,730 at coverage 0.211, 10 trials |
| Hidden-test success (of scripts) | 0 / 9, coverage 9 / 16 | 1 / 7, coverage 7 / 16 | 1 / 8, coverage 8 / 16 | 2 / 24, coverage 24 / 48 |
| Temporal correctness | unavailable: 0 eligible | 1 / 2, coverage 2 / 16 | 0 / 1, coverage 1 / 16 | 1 / 3, coverage 3 / 48 |
| Timeout | 8 / 16 | 9 / 16 | 1 / 16 | 18 / 48 |
| Error recovery (`D95`) | 11 / 13, coverage 13 / 16 | 9 / 16 | 5 / 5, coverage 5 / 16 | 25 / 34, coverage 34 / 48 |
| Agent runtime, median (Q1 to Q3) | 587.6 s (85.9 to 600.1) | 600.1 s (460.2 to 600.1) | 283.0 s (176.0 to 381.3) | 434.8 s (177.3 to 600.1) |
| Reproducibility agreement (regrade) | 16 / 16 | 16 / 16 | 16 / 16 | 48 / 48 |
| Consistency: pairs with the same outcome | 8 / 8 | 7 / 8 | 7 / 8 | 22 / 24 |

- **Numerical accuracy** is over the values that could be compared on the visible
  input only; 38 of 48 trials have no comparable value, so the coverage is low
  and the accuracy describes few trials
- **Consistency** of 22 of 24 pairs is not successful repeatability: 22 pairs
  failed in both attempts, 2 were mixed, and no pair passed twice
- **Error recovery** reads a different record per framework (`D95`); the values
  are not compared across frameworks
- **Failures**: first-failure label over all 48 trials: no submission 16,
  contract violation 14, timeout with an incomplete submission 14, numerical
  error 2, none (passed) 2; per framework and task in
  `experiments/exp2_trials/README.md`

### Metric Definitions

- Defined in `docs/02.9-design.diagnostic_metrics.md`, computed by
  `fin_ts_agents_diagnostics.py`
  - **Verified task success**: strict passes over scheduled trials
  - **Code generation**: a regular `solution/solve.py` at collection
  - **Execution success**: the final script runs on the visible input in the
    verifier's `T4` re-run, over trials with a script
  - **Artifact completion**: every required output file at collection
  - **Schema compliance**: `T2` passes, over trials with every output
  - **Numerical accuracy**: matched over comparable values, with coverage, the
    comparable over the expected values
  - **Hidden-test success**: `T5` passes, over trials with a script
  - **Temporal correctness**: every temporal test passes, over trials of a case
    with temporal tests whose output passes `T2`
  - **Timeout**: the agent hit the 600 s limit
  - **Error recovery**: a failed tool call followed by a later success, over
    trials with a failed call
  - **Runtime**: agent, trial, and launcher times
  - **Reproducibility agreement**: the regrade reward equals the formal reward
  - **Consistency**: both attempts of a configuration and task give the same
    strict outcome

## Deviations and Corrections That Affect Interpretation

- **`D93`** (during the matrix): an agent's submitted link crashed the host-side
  trial summary; the summary now records links without following them; the one
  change to a frozen file; no outcome changed
- **`D94`**: OpenCode's file search downloads ripgrep at first use, which the
  isolated network blocks, so no `glob` call ever succeeded; a limitation of the
  framework in this setting, not a model ability
- **`D95`**: no `trajectory.json` records per-call outcomes, so error recovery
  reads each framework's own record of its tool calls
- **`D96`**: 3 submissions that hold links were regraded by recreating the
  links inside the task container; the rewards and test outcomes agree
- **Consistency correction**: the overall and per-task consistency first paired
  attempts of different configurations (8 pairs instead of 24); corrected before
  `metrics.json` was committed
- **Timeout scoring**: see "Primary Outcome and Sensitivity"
- **Configurations differ beyond the framework**: output limit, system prompt,
  tools, and stop rule (`D76`)

## Reproduction

- Kept apart, each claimed only as far as it was run:

| Claim | Experiment 1 | Experiment 2 |
| :-- | :-- | :-- |
| Rebuild the tasks from the released seed, frozen hashes | Shown | Shown: 8 of 8 task hashes and the tree hash |
| Regrade the saved submissions without a model | Shown: 12 of 12 | Shown: 48 of 48 rewards and per-test outcomes |
| Recompute the metrics from public files | Post hoc analysis in `experiments/exp2_diagnostics/` | Shown for the metrics the public files support; timeout, runtime, and error recovery rest on records of the original runs |
| Regenerate the figures | n/a | Shown: PNGs byte-identical, PDFs except the creation time |
| Reproduce the original agent trials | Not possible: unseeded sampling | Not possible: unseeded sampling |
| Independent clean-machine reproduction | Not shown | Not shown |

- Experiment 1: `experiments/followup_release/README.md`
- Experiment 2: `experiments/exp2_release/README.md`
- The figures: `experiments/exp2_figures/fin_ts_agents_exp2_figures.py`
- Both releases ran on the project's Mac with the local images; Linux and a
  clean machine are untested

## Limitations

- **Synthetic data only**: no lawful, zero-cost, programmatic source of
  historical SPY data was found (`D89`); the historical versus synthetic question
  is unanswered and is future work
- **One model**: `qwen3:8b`; the model-family part of `RQ4` is future work
- **Small samples**: 16 trials per configuration, 2 attempts per pair, 6 trials
  per task; exploratory counts only (`R30`)
- **Frameworks are confounded** with their output limits, prompts, and tools
- **Unseeded sampling**: 2 attempts show variation, not its distribution
- **Partial diagnostics**: numerical accuracy covers 10 of 48 trials; temporal
  correctness 3 of 48; error recovery uses 3 different records
- **Scope**: 6 of the 12 planned cases plus 2 new ones; no backtesting family

## Paper and Blog

- [Research paper (PDF)](paper/paper.pdf): "Benchmarking Data Science Agents
  on Financial Time Series Tasks", 18 pages, built with the course paper
  template
  - [LaTeX source](paper/paper.tex): `paper.tex` inputs the 12 section files
    `paper/01_introduction.tex` to `paper/12_conclusion.tex` and
    `paper/reference.tex`; the figures are in `paper/figs/`
  - `paper/Makefile` links to the course `papers/template/Makefile`; build the
    PDF from the repo root of a full checkout (it needs `papers/template/` and
    Docker):
    ```bash
    > make -C class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/paper latex
    ```
- [Blog](blog.md): "Benchmarking AI Agents on Financial Time Series Data", a
  short summary of the results
- Notebooks: [`fin_ts_agents.API.ipynb`](fin_ts_agents.API.ipynb), how the
  benchmark works, and [`fin_ts_agents.example.ipynb`](fin_ts_agents.example.ipynb),
  the results of Experiment 2 (see "Run the Notebooks")
- Results and reproduction materials: see "Figures and Evidence" and
  "Reproduction"

## Figures and Evidence

- The 7 figures of Experiment 2, each also as PDF next to the PNG:
  - [Where trials stop](experiments/exp2_figures/fig1_outcome_pipeline.png)
  - [Tests passed per task and framework](experiments/exp2_figures/fig2_task_by_framework.png)
  - [Numerical accuracy and coverage](experiments/exp2_figures/fig3_numerical_accuracy.png)
  - [First-failure labels](experiments/exp2_figures/fig4_failure_labels.png)
  - [Agent runtime](experiments/exp2_figures/fig5_runtime.png)
  - [Repeated-attempt consistency](experiments/exp2_figures/fig6_consistency.png)
  - [Strict success versus partial correctness](experiments/exp2_figures/fig7_strict_vs_diagnostic.png)
- Evidence:
  - [Experiment 2 results](experiments/exp2_trials/README.md): the full
    results, the per-trial table, and the failure labels; `results.json`,
    `metrics.json`, `slots.json`, `fingerprints.json`
  - [Experiment 2 protocol](experiments/exp2_protocol/protocol.md), frozen in
    `f864865`
  - [Experiment 2 release](experiments/exp2_release/README.md): the
    reproduction materials and commands
  - `experiments/exp2_regrade/`: the regrade of protocol section 9
  - [Experiment 1 results](experiments/followup_trials/README.md) and
    [release](experiments/followup_release/README.md)
  - [Decisions](docs/03-decisions.md), `D1` to `D96`;
    [PRD](docs/01-prd.md); [progress](docs/07-progress.md);
    [plan](docs/04-plan.md); [docs index](docs/README.md)

## Run the Notebooks

- **Requirements**: Docker and this repo; the notebooks need no API key, no
  model, no Ollama, no Harbor run, and no private file
- **Build** the course image, from this dir; the `Dockerfile` and
  `requirements.txt` are the template's, unchanged (`D2`):
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents
  > ./docker_build.sh
  ```
- **Start Jupyter Lab** on port 8888 and open `http://localhost:8888/lab`:
  ```bash
  > ./docker_jupyter.sh
  ```
- **Order**: first `fin_ts_agents.API.ipynb`, how the benchmark works; then
  `fin_ts_agents.example.ipynb`, the results; each runs with Restart Kernel and
  Run All in a few seconds
  - Each notebook is paired with a `py:percent` script of the same name
    (`jupytext`); `fin_ts_agents_utils.py` holds their code
- **Run both without the browser**, in the course image, where the repo is
  mounted at `/git_root`:
  ```bash
  > ./docker_cmd.sh "cd /git_root/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents && jupyter nbconvert --to notebook --execute --inplace fin_ts_agents.API.ipynb fin_ts_agents.example.ipynb"
  ```
- The notebooks need `numpy`, `pandas`, and `matplotlib`, which the template
  image has; byte-identical data regeneration needs `numpy` 2.5.5 and `pandas`
  3.1.2, the versions of the image built on 2026-12-18

## Remaining Work

- Done: the research paper (`R32`) in `paper/` and the blog in `blog.md`
- Not done yet:
  - The video, for the MSML610 class project Google Drive folder
  - The GitHub PR that references issue #1028 (`R35`)
- See `docs/04-plan.md`, section "Status on 2026-12-18"

## Structure of the Dir

| Dir | Description |
| :-- | :-- |
| `bench/` | The benchmark image `fin_ts_agents_bench:0.1.0`: Dockerfile and pinned requirements |
| `cases/` | One dir per case: spec, instruction, data builder, reference, verifier tests |
| `docs/` | PRD, design, decisions, plan, progress, and how we work |
| `experiments/` | The records of every study, by study and step |
| `harbor/` | The Harbor task builder, task templates, cohort configs, launchers, and proxy |
| `paper/` | The research paper: LaTeX source, figures, the built PDF, and the link to the course `Makefile` |
| `test/` | Tests of the shared modules and of the import rules |

## Description of Files

| File | Description |
| :-- | :-- |
| `CLAUDE.md` | Project rules for Claude Code and its subagents |
| `README.md` | This file |
| `blog.md` | The blog post: a short summary of the results |
| `idea.md` | Research idea and scope |
| `fin_ts_agents_types.py` | Shared types: cases, families, contracts |
| `fin_ts_agents_datagen.py`, `fin_ts_agents_generate_data.py` | Synthetic data generation from a master seed |
| `fin_ts_agents_make_expected.py` | Expected outputs from the references |
| `fin_ts_agents_grading.py`, `fin_ts_agents_check_format.py` | Grading helpers copied into the verifier and the agent container |
| `fin_ts_agents_diagnostics.py` | The 13 diagnostic metrics and the failure labels |
| `fin_ts_agents.API.ipynb`, `fin_ts_agents.API.py` | How the benchmark works, on its own modules; paired notebook and script |
| `fin_ts_agents.example.ipynb`, `fin_ts_agents.example.py` | The research story and the results of Experiment 2; paired notebook and script |
| `fin_ts_agents_utils.py` | The code of the 2 notebooks |
| `docker_scripts.README.md` | Course guide to the Docker scripts, copied from the template |

# Description of Executables

- The course Docker scripts of the template read the image name from
  `docker_name.sh`; `docker_scripts.README.md` documents each one

| Command | Description |
| :-- | :-- |
| `docker_build.sh` | Build the course image |
| `docker_jupyter.sh` | Start Jupyter Lab inside the container |
| `docker_bash.sh` | Start a bash shell inside the container |
| `bench/build.sh` | Build the benchmark image |
| `experiments/exp2_release/regrade.sh` | Rebuild check and regrade of Experiment 2 |
| `experiments/exp2_release/fin_ts_agents_exp2_metrics.py` | Recompute the Experiment 2 metrics from the release and a regrade |
| `experiments/exp2_trials/fin_ts_agents_exp2_results.py` | Collect the Experiment 2 results from the private evidence |
| `experiments/exp2_figures/fin_ts_agents_exp2_figures.py` | Draw the Experiment 2 figures |

## Docker Images

- **Course image**: the template `Dockerfile` (`python:3.12-slim`) and
  `requirements.txt`, unchanged; only `IMAGE_NAME` in `docker_name.sh` differs
  (`D2`); it runs the notebooks
- **Benchmark images**, used by the experiments and the release, not by the
  notebooks: `fin_ts_agents_bench:0.1.0` (`bench/`), and the agent and relay
  images of `experiments/exp2_release/README.md`

# Review Roadmap

- Read in this order: this README, `fin_ts_agents.API.ipynb`,
  `fin_ts_agents.example.ipynb`, `experiments/exp2_trials/README.md`,
  `experiments/exp2_protocol/protocol.md`, `experiments/exp2_release/README.md`,
  and `docs/03-decisions.md` from `D76`

## Testing

- Run the project tests in the benchmark image, their intended environment,
  from this dir; `pytest.ini` sets the test paths and stops pytest at this dir
  (`D26`)
  ```bash
  > bash bench/build.sh
  > bash bench/run_tests.sh
  ```
  - On another Python, the tests that compare the committed data with its package
    versions fail by design
- `class_project/msml610/conftest.py` stops pytest from collecting these tests in
  repo-level runs
