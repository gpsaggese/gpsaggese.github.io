# Benchmarking Data Science Agents on Financial Time-Series Data

- Written by hand at project initialization
- Input of `.claude/skills/project.write_prd/SKILL.md`, which turns it into
  `docs/01-prd.md`

## Status

- **Status**: draft
- **Issue**: `gpsaggese/gpsaggese.github.io#1028`
- **Parent idea**:
  [`draft.Benchmarking_Data_Science_Agents.md`](/research/ideas/draft.Benchmarking_Data_Science_Agents.md)
  - This project expands its research topic "Design your own mini-benchmark" to
    financial time-series data
- **Timeline**: a complete benchmark in 10 days this semester, extended next semester

## Core Idea

- Build a complete, reproducible benchmark that evaluates autonomous AI agents on
  financial time-series data science tasks
- Each benchmark case gives an agent a task and data, then grades the output with
  automatic tests
  - The agent never sees the reference solution or the hidden verification data
- Financial time series have pitfalls that generic data science benchmarks rarely test
  - E.g., look-ahead bias, calendar misalignment, and survivorship in the data

## Benchmark Scope

- 12 benchmark cases in 6 categories, 2 cases per category:

  | ID       | Category                          |
  | :------- | :-------------------------------- |
  | `FTS-01` | Financial returns                 |
  | `FTS-02` | Market calendars and data quality |
  | `FTS-03` | Rolling volatility                |
  | `FTS-04` | Temporal feature engineering      |
  | `FTS-05` | Time-series model evaluation      |
  | `FTS-06` | Financial strategy backtesting    |

- 6 agent configurations across 5 frameworks:
  - Gemini CLI, OpenCode, Cline, Goose, Aider
  - The exact configurations are chosen in the design phase
- Every evaluated configuration must be validated for zero additional API charges

## Technology

- **Harness**: Harbor, to run each agent on each case in a container
- **Containers**: Docker
- **Cases and grading**: Python, `pandas`, `numpy`, `scikit-learn`, `pytest`
- **Analysis and walkthrough**: Jupyter notebooks in the course Docker container

## Questions

1. Which categories of financial time-series tasks do the agents fail most often?
2. Do the agents make finance-specific errors, e.g., look-ahead bias, more often than
   generic coding errors?
3. Are agent rankings stable across the 6 categories?

## Constraints

- No additional paid API usage
- No fabricated results: every number comes from a recorded run
- Reproducible runs: versioned datasets, dependencies, and experiment configs
