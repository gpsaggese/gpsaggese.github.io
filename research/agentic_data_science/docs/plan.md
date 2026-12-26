# Agentic Data Science Implementation Plan

## Goal

- Automate data science with agents, the way coding agents automated
  programming: given a dataset and a goal, an agent explores the data, tests
  hypotheses, and reports what it found and how far to trust it
- The hard part is verification: real data has no test suite, so we build
  harnesses that score agents against something checkable
  - The **Bake-off** runs many EDA agents on the same datasets and scores them
    side by side
  - The **RL-for-EDA benchmark** generates data from a known causal graph, so an
    agent's answer is scored exactly
- Background:
  - Vision and roadmap:
    [Google Doc](https://docs.google.com/document/d/1fAao18l5oqeGvmGq4V4S0RGvXggXAFtsiv9gMIt0UlU)
  - Paper: `papers/RL_for_Automated_EDA/`
  - Specs: `research/ideas/Comparison_of_Data_Science_Agents.md`,
    `research/ideas/RL_for_auto_EDA.md`
  - SOTA: `../RL_for_auto_EDA_sota_review.md`,
    `../RL_for_auto_EDA_benchmark_scoping.md`, `../sota_eda.md`

## Research Outputs

What the project delivers, agreed with GP on 2026-12-12:

1. **A benchmark and a method for evaluating data-science agents**: one runner
   and one scorecard over known-answer, prediction and causal tasks, with
   confidence intervals and a fixed task sample (the Bake-off)
2. **A scorecard of the main agents and models**: accuracy, cost per task,
   cost per correct answer, and time, for each agent on the same model and
   across models
3. **What data-science agents lack**: a failure analysis of where and why they
   fail, so that we know what to improve (and what our own agent should fix)

Every run and PR is logged as it happens in `progress.md` (findings, history)
and in the project Gdoc, so the docs stay a running record of the work.

## Horizons

- **Short term, to 2026-12-19**: finish Milestone 1 (`v0.2`)
  - Merge the runner and the two new agents, run all four agents on the 160
    tasks, and finish the paper
  - Report what each agent costs, not only how accurate it is: tokens and
    dollars per task, and dollars per correct answer
  - Until free tokens are in place, develop on cheap models (Qwen, DeepSeek
    through OpenRouter) with small runs: 2 tasks, then 10, then the full sample
- **Medium to long term**: the Bake-off is split into three task groups, so
  each group can be given to different people
  - Task group 1: questions with known answers (Milestone 1, mostly done)
  - Task group 2: prediction and robustness on real data (`v0.3`)
  - Task group 3: causal structure, using Tukey's environment (`v0.4`)
  - Then: quality of open-ended analyses (`v0.5`) and the Bake-off paper across
    the three groups (`v1.0`)
- How each output grows:
  - Output 1: task group 1 now; task groups 2 and 3 add prediction and causal
    tasks
  - Output 2: three agents on one free model now; next one paid model, then
    more models and agents (AutoML, CrewAI, Tukey)
  - Output 3: failures read from the logs now; next counted by category on the
    full sample (`PR_M5`, #1006)
- Who works on what, the class teams, and the meeting notes are in the
  [project Gdoc](https://docs.google.com/document/d/12W5HbAlpj_r0DE7mwtEkDFExL_ufapGzECJJ9MJ4axM);
  each PR below names its owner

## Plan Hierarchy

- This file: what to build and in which order
  - It replaces `../track_plan.md`
- `progress.md`: what is done and learned
- `decisions.md`: why it is built this way
- `- [ ]` is an unmerged PR and `- [x]` is a merged PR
- PR ids are in `gpsaggese.github.io`, except `PR_B1`, which was merged in
  `gpsaggese/tutorials` before that repo was archived

## Roadmap

- `v0.1`: two harnesses run end to end: the Bake-off with a dummy agent on four
  datasets, and the RL-for-EDA benchmark scoring a scripted agent against PC and
  GES
  - [x] `PR_R1`
  - [x] `PR_R2`
  - [x] `PR_B1`
- `v0.2` (Milestone 1): four state-of-the-art data-science agents compared on four
  tabular benchmarks with known answers, written up as a paper
  - [x] `PR_M1`
  - [ ] `PR_M2`
  - [ ] `PR_M3`
  - [ ] `PR_M4`
  - [ ] `PR_M5`
  - [ ] `PR_M6`
  - [ ] `PR_M7`
- Milestone 2: fix what Milestone 1 shows is not done properly; scoped from the
  failure analysis of `PR_M5`
- `v0.3`: task group 2, prediction and robustness on real data
  - [ ] `PR_P1`
  - [ ] `PR_P2`
  - [ ] `PR_P3`
  - [ ] `PR_P4`
- `v0.4`: task group 3, causal structure
  - [ ] `PR_C1`
  - [ ] `PR_C2`
  - [ ] `PR_C3`
- `v0.5`: open-ended analyses are scored for quality, not only "did it run"
  - [ ] `PR_Q1`
- `v1.0`: Bake-off paper across the three task groups, and a tutorial
  - [ ] `PR_B10`
- Releases are cumulative: a version also needs the PRs of the versions before it

# Component Specs

## Bake-off Harness

### Goal

- Run every registered agent on every registered dataset, time it, record
  failures without stopping, and write one scorecard
- Code: `research/agentic_data_science/bakeoff/` (`datasets.py`, `agents.py`,
  `scoring.py`, `run_bakeoff.py`)

### Open Questions

1. Resolved: the Bake-off moved to `research/agentic_data_science/bakeoff/`, see
   `decisions.md` D-3
2. Resolved: the class project #850 builds task group 2 inside the Bake-off
   (`PR_P1`, `PR_P2`) instead of a second harness
3. How large a sample of NYC Taxi and Amazon Reviews keeps a full run under a few
   minutes and the API cost low?

## Agent Entrants

### Goal

- Wrap each agent behind `Agent.run(dataset) -> AgentResult`, without changing
  the agent itself
- In-house: `research/agentic_data_science/schema_agent/`,
  `tutorials/agentic_eda/intermediate_v0_timeseries_agent/`, `research/AgenTUI/`,
  the Claude Code agent in `../RL_for_auto_EDA_prototype.py`
- External baseline: PandasAI or Data Interpreter

### Open Questions

1. How do we turn each agent's output (JSON profile, notebook, free text) into a
   list of insights in the same shape?
2. What API budget per full run is acceptable?

## Scoring

### Goal

- Fill the `insight_quality` and `code_quality` columns of the scorecard, which
  are blank since `PR_B1`

### Open Questions

1. LLM judge, or a task set with known answers (InsightBench, DABStep style)? A
   task set may need its own project -> Project
2. On synthetic data from a known graph, insight quality is checkable: does a
   claimed relation match an edge of the graph? This reuses the RL-for-EDA
   scoring, see `PR_C1`

## RL-for-EDA Benchmark

### Goal

- Sample a causal graph, generate data from it, hide the graph, and score an
  agent's recovered graph with SHD and out-of-sample prediction
- Code: `../RL_for_auto_EDA_prototype.py`, `../RL_for_auto_EDA_benchmark.py`
- The trained RL policy is built by the Tukey class project (#628, PR #865) on top
  of this prototype; this project does not duplicate it, see `decisions.md` D-7

### Open Questions

1. Score against the CPDAG (linear-Gaussian data) or generate non-Gaussian data
   and score the raw DAG? See `decisions.md` D-6
2. Should the environment and the scoring move into one module that both the
   Bake-off and Tukey import?
3. Does a policy trained on synthetic graphs transfer to real data? -> Project

## Benchmark Meta-Dataset

### Goal

- Turn the prose surveys into one verified, queryable table of published results
  on data-science agent benchmarks (DataSciBench, DSBench, MLE-Bench, GAIA,
  InsightBench, ...)

### Open Questions

1. Is this one project, or part of AutoEDA EPIC 9 (benchmarking)? -> Project

# PRs

## v0.1: Two Harnesses Run End to End

### `PR_R1`: [x] RL-for-EDA prototype

- Repo: `gpsaggese.github.io`, PR #527
- Synthetic environment, SHD scoring, a scripted agent, and a Claude Code agent
  driven by `cc_lib.PromptSequencer`

### `PR_R2`: [x] Benchmark against PC and GES

- Repo: `gpsaggese.github.io`, PR #587
- `RL_for_auto_EDA_benchmark.py` compares random, scripted, PC, and GES on CPDAG
  SHD over 10 graphs for each of four graph sizes

### `PR_B1`: [x] Bake-off harness skeleton

- Repo: `gpsaggese/tutorials`, PR `gpsaggese/tutorials#706`
- Dataset registry with offline samples, `Agent` interface with `DummyAgent`,
  `Scorecard`, `run_bakeoff.py --list/--run`, 12 unit tests

## v0.2: Milestone 1, Comparison of Data-Science Agents

- Goal: understand and try the state of the art; set by GP on 2026-11-10
- Problem: tabular data analysis, since almost every data-agent benchmark is tabular
- Benchmarks (50 tasks each, fixed sample in `../bakeoff/benchmark_sample.json`):
  InfiAgent-DABench, QRData, DA-Code (text-answer tasks), DABstep (10 dev tasks)
- Agents, all on the same model (`BAKEOFF_MODEL`): A1 smolagents `CodeAgent`,
  A2 DA-Agent, A3 Claude Code, A4 OpenDsStar
- Output: a paper with the methodology and the results
- Dependencies: `PR_M2` needs `PR_M1`; `PR_M3` and `PR_M4` need `PR_M2`; `PR_M5`
  needs `PR_M2` (and `PR_M3`, `PR_M4` for all four agents); `PR_M6` needs `PR_M5`

### `PR_M1`: [x] Benchmark loaders and scorers

- Owner: Dev; merged in #941
- Move the Bake-off from the archived `tutorials` repo (D-3)
- `benchmarks.py`: load each benchmark as tasks (question, data files, gold
  answer) and score answers with the benchmark's own rules; vendor the official
  DABstep scorer
- `download_benchmarks.py`: download the data, write the fixed sample, check that
  every gold answer scores 1 and an empty answer scores 0
- Result: all four benchmarks pass the check (160 tasks)

### `PR_M2`: [ ] Benchmark runner with Claude Code and smolagents

- Owner: Dev
- `task_agents.py`: `TaskAgent` interface; Claude Code (A3) through the Agent SDK,
  smolagents (A1) through LiteLLM, and an oracle agent to test the pipeline
- `run_benchmarks.py`: run agents on the sample in fresh working directories, score
  each answer, log tokens, cost and time, resume after an interruption, summarize
  accuracy with 95% bootstrap confidence intervals
- `--retry-errors` reruns failed tasks; a run stops after 5 failures in a row
- Result: the oracle scores 1 on every benchmark; Claude Code runs on all 160
  tasks (see `progress.md`, Findings)

### `PR_M3`: [ ] DA-Agent wrapper

- Owner: Dev
- Wrap DA-Agent (ships with DA-Code, `yiyihum/da-code`, `da_agent/`) as a
  `TaskAgent` in `task_agents.py`, on the model from `BAKEOFF_MODEL`
- Unit tests with the LLM call mocked; one live run on 2 tasks
- Result: `run_benchmarks.py --agents da_agent` runs on all four benchmarks

### `PR_M4`: [ ] OpenDsStar wrapper

- Owner: Dev
- Wrap OpenDsStar (IBM's open DS-STAR, `pip install OpenDsStar`) as a `TaskAgent`,
  on the model from `BAKEOFF_MODEL`
- Unit tests with the LLM call mocked; one live run on 2 tasks
- Result: `run_benchmarks.py --agents open_ds_star` runs on all four benchmarks

### `PR_M5`: [ ] Full runs and analysis

- Owner: Dev
- Runs grow in steps: 2 tasks per agent, then 10, then the 160 sampled tasks;
  each step is checked before the next one
- Develop on a cheap model; the full runs on Claude wait for free tokens
- Re-run crashes once
- Commit the summary (not the working dirs): accuracy per agent and benchmark
  with 95% confidence intervals, cost per task (see `PR_M7`), time, and error
  counts
- Failure analysis of about 20 wrong answers, grouped by cause; it scopes
  Milestone 2
- Result: `results/` summary table and a findings section in `progress.md`

### `PR_M6`: [ ] Milestone 1 paper

- Owner: Dev
- Draft with the method and the Claude Code results merged in #955
  (`papers/Comparison_of_Data_Science_Agents/`); the final version adds the
  other three agents and the failure analysis
- Paper in `papers/`: problem, benchmarks and why, agents, setup (same model,
  same prompt, fixed sample), results, failure analysis, limits (DABstep dev
  only, DA-Code text tasks only)
- Result: paper reviewed by GP

### `PR_M7`: [ ] Cost per task

- Owner: Dev
- Goal: compare agents on what they cost, not only on accuracy; two agents with
  the same accuracy can differ by 10x in tokens
- The runner already logs tokens in and out, dollars and time for each task;
  `--summary` adds, for each agent and model:
  - mean tokens and mean dollars per task
  - dollars per correct answer
- Run each agent on more than one model (e.g. Qwen3 Coder, DeepSeek, Claude), so
  the cost of the agent is separated from the cost of the model
- Plot accuracy against cost per task for the paper; the agents that are not
  beaten on both are the ones to recommend
- Unit tests: the summary on a small fixture of runs
- Result: a cost table and an accuracy-cost plot in the paper

## v0.3: Task Group 2, Prediction and Robustness

- Goal: score agents on what a data scientist is paid for, a model that works on
  unseen rows, and on whether they notice broken data
- Datasets: the four in `../bakeoff/datasets.py` (UCI Heart, NYC Taxi, OpenAQ,
  Amazon Reviews), plus a finance dataset (Group 14) and Airbnb prices (Group 37)

### `PR_P1`: [ ] Prediction tasks with held-out scoring

- Owner: Group 16 (#850), with Group 14 for the finance tasks
- Background: the Spring 2026 project UmdTask403 defines 18 tasks in
  `configs/tasks.yaml`, with the same prompt for every agent; only its PandasAI
  runner exists
- Load the prediction tasks as `benchmarks.Task`: the agent sees the training
  rows and returns predictions for the test rows; the gold is the hidden test
  target, scored with F1 (classification) or RMSE (regression)
- Unit tests: scoring on a small fixture; the agent never sees the test target
- Result: `run_benchmarks.py --benchmarks predict` runs every agent

### `PR_P2`: [ ] Robustness to broken data

- Owner: Group 16 (#850), with Group 8
- Inject one error per task variant: missing values, duplicate rows, the target
  leaked into a feature, train rows copied into the test rows
- Score two things: did the agent report the error, and is its held-out score
  close to the score on clean data
- Result: a robustness column in the scorecard

### `PR_P3`: [ ] AutoML entrants

- Owner: Dev (#673), with Group 37
- AutoGluon and PyCaret as `TaskAgent`s for task group 2; no LLM, no token cost
- Result: the no-LLM baseline that LLM agents must beat on prediction

### `PR_P4`: [ ] Multi-agent entrant

- Owner: Group 13 (#802)
- Adapt their three-agent CrewAI crew from FRED briefings to a general
  `TaskAgent` with code-running tools
- Result: tells whether a multi-agent design helps over a single agent

## v0.4: Task Group 3, Causal Structure

- Goal: score agents on recovering the process that generated the data, which
  has an exact answer on synthetic data

### `PR_C1`: [ ] Causal-structure tasks from Tukey's environment

- Owner: Dev, with Group 31 (#628)
- Use `tukey_env.py`, `tukey_sets.py` and `tukey_scoring.py` from the Tukey
  project as a Bake-off task group: the agent gets the table and returns a
  graph, scored against the true graph
- Supersedes `PR_R5` and the old `PR_B5`

### `PR_C2`: [ ] Tukey and classic baselines as entrants

- Owner: Group 31 (#628)
- The trained Tukey policy, its scripted rule, and PC and GES as `TaskAgent`s

### `PR_C3`: [ ] LLM agents on causal structure

- Owner: Dev
- The four LLM agents asked to return a graph in a fixed format

## v0.5: Quality of Open-Ended Analyses

- `PR_Q1`: score open-ended analyses (EDA reports, explanations) with a
  required-claims checklist, the method of the CrewAI project (#802), plus a
  rubric; fills the `insight_quality` column

## v1.0: Results and Tutorial

- `PR_B10`: results across the three task groups, written up as a paper, and a
  "Bake-off in 60 minutes" tutorial

## Unscheduled: RL-for-EDA Benchmark

- `PR_R4`: add NOTEARS and DirectLiNGAM to `RL_for_auto_EDA_benchmark.py`, and
  report TPR and FDR next to SHD
- `PR_R5`: superseded by `PR_C1`

## Unscheduled: Benchmark Meta-Dataset

- `PR_D1`: schema and store, with two benchmarks loaded by hand
- `PR_D2`: the remaining benchmarks, with a source for each row
- `PR_D3`: cross-benchmark correlation of the models on two or more leaderboards
- `PR_D4`: reproducibility audit of 10 to 20 tasks from one benchmark

## Conventions

- Coding rules: `helpers_root/.claude/rules.md`, `.claude/skills/coding.rules.md`
- Testing rules: `.claude/skills/testing.rules.md`
- Process: `docs/planning/all.plan_work.how_to_guide.md` in `helpers`
