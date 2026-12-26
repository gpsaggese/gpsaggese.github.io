# Benchmarking Data Science Agents on Financial Time-Series Data

- Written by hand at project initialization
- Input of `.claude/skills/project.write_prd/SKILL.md`, which turns it into
  `docs/01-prd.md`
  - The PRD is the authoritative scope: when this file and the PRD differ, the PRD
    wins

## Status

- **Status**: specified in
  [`01-prd.md`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md)
- **Issue**: `gpsaggese/gpsaggese.github.io#1028`
- **Parent idea**:
  [`draft.Benchmarking_Data_Science_Agents.md`](/research/ideas/draft.Benchmarking_Data_Science_Agents.md)
  - This project expands its research topic "Design your own mini-benchmark" to
    financial time-series data
- **Timeline**: a complete benchmark in 10 days this semester, extended next semester

## Core Idea

- Build a complete, reproducible benchmark that evaluates autonomous AI agents on
  financial time-series data science tasks
- Each benchmark case gives an agent a task and synthetic data
  - The agent submits solution code and output files
  - Automatic tests grade both, also on hidden input variants
  - The agent never sees the reference solution or the hidden verification data
- Financial time series have pitfalls that generic data science benchmarks rarely
  test
  - E.g., look-ahead bias, calendar misalignment, incomplete rolling windows, and the
    timing of trades and costs

## Benchmark Scope

- 12 benchmark cases in 6 families, 2 cases per family:

  | ID       | Family                            |
  | :------- | :-------------------------------- |
  | `FTS-01` | Financial Returns                 |
  | `FTS-02` | Market Calendars and Data Quality |
  | `FTS-03` | Rolling Statistics and Volatility |
  | `FTS-04` | Temporal Feature Engineering      |
  | `FTS-05` | Time-Series Model Evaluation      |
  | `FTS-06` | Financial Strategy Backtesting    |

- The cases of each family are in the PRD, section "Benchmark Cases"
- 6 target agent configurations across 5 frameworks:
  - Gemini CLI, OpenCode, Cline, Goose, Aider
  - OpenHands is an optional 7th configuration or a substitute
  - The PRD, section "Target Agent Cohort", lists the configurations
- Every evaluated configuration must be validated for zero additional API charges

## Technology

- **Harness**: Harbor, to run each agent on each case in a container
- **Containers**: Docker
- **Cases and grading**: Python, `pandas`, `numpy`, `scikit-learn`, `pytest`
- **Analysis and walkthrough**: Jupyter notebooks and Matplotlib in the course
  Docker container

## Research Questions

1. `RQ1`: How accurately and reliably can autonomous AI agents perform financial
   time-series analysis tasks?
2. `RQ2`: Which financial capabilities are most challenging for agents?
3. `RQ3`: How frequently do agents introduce temporal errors, data leakage, and
   look-ahead bias?
4. `RQ4`: How does performance differ across agent frameworks and model families?
5. `RQ5`: How consistent are results across repeated attempts?

## Constraints

- No additional paid API usage
- No fabricated results: every number comes from a recorded run
- Reproducible runs: versioned datasets, dependencies, and experiment configs
