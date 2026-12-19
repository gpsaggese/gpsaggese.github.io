# Semantic Kernel Housing Price Analyzer: Technical Guide

<!-- toc -->

- [Architecture](#architecture)
- [Dataset](#dataset)
- [Data Loading, Validation, and Preprocessing](#data-loading-validation-and-preprocessing)
- [Exploratory and Correlation Analysis](#exploratory-and-correlation-analysis)
- [Model Training, Evaluation, and Explanation](#model-training-evaluation-and-explanation)
- [Semantic Kernel Plugin](#semantic-kernel-plugin)
- [Natural-Language Agent](#natural-language-agent)
- [LLM Providers](#llm-providers)
- [Execution Trace](#execution-trace)
- [Metric and Explanation Checks](#metric-and-explanation-checks)
- [Notebooks](#notebooks)
- [Notebook Skills](#notebook-skills)
- [Semantic Kernel Compared with LangChain and LangGraph](#semantic-kernel-compared-with-langchain-and-langgraph)
- [Project Files](#project-files)
- [Running the Project](#running-the-project)
- [Testing](#testing)
- [Verified Results](#verified-results)
- [Live Agent Runs](#live-agent-runs)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)

<!-- tocstop -->

The [README](README.md) has the quick start. The [technical report](REPORT.md)
discusses the methodology and the results.

## Architecture

- The project separates two responsibilities:
  - **Computation** (Part A): data loading, exploration, correlation
    analysis, model training, evaluation, and explanation are ordinary
    Python functions that do not depend on Semantic Kernel or a language
    model
  - **Orchestration** (Part B): Semantic Kernel registers thin wrappers
    around these functions as plugin functions, and the agent decides which
    of them to call for each request
- All numbers come from the Python functions, with fixed random seeds, so
  the function results in the trace come from deterministic code

  ```text
  *.API.ipynb             notebooks, paired with *.py files by Jupytext
  *.example.ipynb
     |-- *_utils.py           notebook helpers, offline scripted model,
     |                        recorded answers, run_async()
     v
  housing_agent.py        ChatCompletionAgent with FunctionChoiceBehavior.Auto():
     |                    the model chooses functions; Semantic Kernel invokes them
     |-- housing_llm.py       chat service: Ollama (default) or Groq
     |-- housing_trace.py     execution trace of invoked and rejected calls
     |-- housing_verify.py    check of the numbers in the answer
     v
  housing_kernel.py       Kernel with the HousingAnalysis plugin registered
     v
  housing_plugins/        HousingAnalysisPlugin: six kernel functions that
    housing_plugin.py     return the JSON of Part A functions; caches results
     v
  housing_eda.py          EDA, outliers, Pearson/Spearman correlations, plots
  housing_models.py       split, training, cross-validation, residuals,
     |                    split stability, coefficients, importances, plots
     v
  housing_data.py         download + cache, validation, preprocessing
  ```

## Dataset

- Source:
  [UCI Real Estate Valuation](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set)
  (UCI dataset id 477)
- 414 real-estate transactions from Sindian District, New Taipei City,
  Taiwan, 2012-2013
- Input features:

  | Column | Description                                          |
  | ------ | ---------------------------------------------------- |
  | X1     | Transaction date (as a fractional year)              |
  | X2     | House age (years)                                    |
  | X3     | Distance to the nearest MRT station (meters)         |
  | X4     | Number of convenience stores within walking distance |
  | X5     | Latitude (degrees)                                   |
  | X6     | Longitude (degrees)                                  |

- Target: `Y`, house price per unit area, in 10,000 New Taiwan Dollars per
  ping (1 ping ≈ 3.3 m²)
- Verified properties: 414 rows, 6 numeric features, no missing values. 20
  rows repeat another row's feature values with a different price; no record
  is fully duplicated
- The first load downloads the data with `ucimlrepo` and stores a CSV copy
  at `data/real_estate_valuation.csv`. The `data/` directory is ignored by
  Git, so no copy of the data is committed

## Data Loading, Validation, and Preprocessing

- `housing_data.load_housing_data(cache_path=None, *, use_cache=True,
  missing_strategy="error", duplicate_strategy="keep")`:
  - Reads the CSV cache if it exists; otherwise downloads the dataset and
    writes the cache. `HOUSING_DATA_CACHE` overrides the cache location; an
    empty value disables the cache
  - Removes the transaction identifier `No`
  - Applies `preprocess_housing_data()` and `validate_housing_data()`
  - Raises `RuntimeError` with instructions when the download fails and no
    cache exists
- `validate_housing_data(X, y, required_features=None)` raises `TypeError`
  for wrong input types and `ValueError` for empty data, mismatched rows or
  indexes, repeated column names, missing required features, and
  non-numeric, missing, or infinite values. It returns a report with the
  counts, missing values per column, and duplicate counts
- `preprocess_housing_data(X, y, missing_strategy, duplicate_strategy)`
  drops rows with missing values (`"drop"`) or raises (`"error"`), and keeps
  (`"keep"`) or drops (`"drop"`) fully duplicated records. The defaults keep
  the 414 rows unchanged

## Exploratory and Correlation Analysis

- `housing_eda.py` (all functions take `X` and `y` and validate them):

  | Function | Result |
  | --- | --- |
  | `describe_data` | Count, mean, std, quartiles, skewness, and kurtosis per column |
  | `dataset_overview` | Size, missing values, duplicates, target summary (JSON) |
  | `detect_outliers`, `outlier_rows` | Tukey fences (1.5 × IQR), outlier counts, and the outlying rows |
  | `exploration_summary` | Overview, statistics, and outlier counts for the agent (JSON) |
  | `correlation_matrix` | Pearson or Spearman matrix of the features and target |
  | `target_correlations` | Pearson and Spearman coefficients with p-values, strongest first |
  | `strongest_relationships` | Strongest positive and negative feature-target correlations |
  | `feature_pair_correlations` | Feature pairs with \|Pearson\| ≥ 0.5 (collinearity) |
  | `correlation_summary` | All of the above plus interpretation notes for the agent (JSON) |
  | `plot_*` | Price distribution, feature histograms, feature vs. price, map, heatmap |

- Spearman complements Pearson because MRT distance is strongly skewed and
  its relationship with price is monotonic but not linear
- Outliers are reported, not removed: they are plausible sales (remote
  houses, one very expensive sale)

## Model Training, Evaluation, and Explanation

- Models (`get_models()`): `LinearRegression` and
  `RandomForestRegressor(n_estimators=100, random_state=42)`
- Protocol, the same for both models:
  - `split_data()`: one 80/20 split with `random_state=42` (331 training,
    83 test rows)
  - `fit_and_evaluate(X, y)` trains both models and returns a `ModelRun`
    with the models, the test scores, and the split. `train_models()`,
    `train_linear_regression()`, and `train_random_forest()` keep their
    earlier interfaces
  - The test set is used only for the final scores, residuals, and
    permutation importance. No hyperparameters are tuned
- Evaluation:

  | Function | Result |
  | --- | --- |
  | `evaluate_model` | MAE, RMSE, R² on the test set |
  | `cross_validate_models` | 5-fold shuffled CV on the training split: mean and std of each metric |
  | `split_stability`, `stability_summary` | Test metrics over 10 train/test splits (seeds 0-9) |
  | `prediction_frame`, `residual_summary` | Test predictions and residual statistics (bias, spread, share within 5 units) |
  | `plot_actual_vs_predicted`, `plot_residuals` | Diagnostic plots |
  | `evaluation_summary` | CV, residuals, and split stability for the agent (JSON) |

- Explanations:

  | Function | Result |
  | --- | --- |
  | `linear_coefficients` | Raw coefficients and standardized coefficients (coefficient × training std) |
  | `forest_importances` | Impurity-based importances (training data) |
  | `permutation_importances` | Mean drop in test R² when a feature is shuffled (20 repeats) |
  | `explain_features`, `plot_feature_importances` | All explanations; impurity vs. permutation plot |

- Coefficients versus importance: a coefficient is a signed, unit-dependent
  marginal effect in a linear model; an importance is an unsigned measure of
  how much a fitted model relies on a feature. Neither shows causation

## Semantic Kernel Plugin

- `HousingAnalysisPlugin` exposes six functions without parameters. Each
  returns the JSON of a Part A function:

  | Kernel function | Part A source | Output (JSON) |
  | --- | --- | --- |
  | `dataset_summary` | `load_housing_data()` | `rows`, `features`, `target`, `missing_values` |
  | `explore_data` | `housing_eda.exploration_summary()` | `overview`, `statistics`, `outliers`, `notes` |
  | `analyze_correlations` | `housing_eda.correlation_summary()` | `feature_target_correlations`, `strongest_positive`, `strongest_negative`, `correlated_feature_pairs`, `notes` |
  | `compare_models` | `housing_models.train_models()` | `MAE`, `RMSE`, `R2` per model |
  | `evaluate_models` | `housing_models.evaluation_summary()` | `cross_validation`, `test_residuals`, `split_stability`, `notes` |
  | `explain_models` | fitted models, `permutation_importances()` | `target`, `linear_regression`, `random_forest` (impurity and permutation importances), `notes` |

- Results are cached per plugin instance: the data is loaded once, the models
  are trained once, and each summary is computed once. Failed loads are not
  cached
- `data_loader` replaces the data source (e.g., synthetic data in tests)
- Summaries are rounded to 4 decimals to keep tool results short for the
  model's token limit
- Mapping to the contracts in the project plan: `train_linear_regression`
  and `train_random_forest` are Python functions in `housing_models`; the
  agent uses `compare_models`, which trains both on the same split, so that
  the two models are always compared consistently. `explain_features` in the
  plan corresponds to `explain_models`

## Natural-Language Agent

- `housing_agent.create_agent()` builds a `ChatCompletionAgent` with
  `FunctionChoiceBehavior.Auto()`. The model decides which functions a
  request needs; Semantic Kernel invokes them and returns the results
- Only the `HousingAnalysis` plugin is offered. At most 8 model requests per
  run may call functions (`MAX_AUTO_INVOKE_ATTEMPTS`): a complete analysis
  needs six calls, and Groq's `openai/gpt-oss-120b` makes one call per
  request
- The instructions require the model to call only the functions it needs,
  report numbers exactly, ground dataset facts in `dataset_summary`, rank
  features only by importance, name the correlation method, say that
  correlation and importance are not causation, use `evaluate_models` for
  reliability questions, call all six functions for a complete analysis, and
  report function errors
- `run_agent(prompt)` returns the answer, the trace, and the metric check
- `python housing_agent.py "<question>" ...` answers questions from the
  command line and shares one plugin across them

## LLM Providers

  | Provider          | `HOUSING_LLM_PROVIDER` | Default model         | Endpoint                               | Credentials      |
  | ----------------- | ---------------------- | --------------------- | -------------------------------------- | ---------------- |
  | Ollama (local)    | `ollama` (default)     | `qwen3:4b`            | `http://host.docker.internal:11434/v1` | none             |
  | GroqCloud         | `groq`                 | `openai/gpt-oss-120b` | `https://api.groq.com/openai/v1`       | `GROQ_API_KEY`   |
  | OpenAI (optional) | `openai`               | must be set           | OpenAI API                             | `OPENAI_API_KEY` |

- All providers use the Semantic Kernel OpenAI connector. The Groq service
  removes the `name` field that Groq rejects
- Failed requests (e.g., HTTP 429) are retried (`HOUSING_LLM_MAX_RETRIES`,
  default 2). Other settings: `HOUSING_LLM_MODEL`, `HOUSING_LLM_BASE_URL`,
  `HOUSING_LLM_TIMEOUT`
- Keys are read from the environment or `.env` (ignored by Git) and are
  never printed

## Execution Trace

- `housing_trace.ExecutionTrace` records, per agent run:
  - **Executed calls**: step, model request, function, arguments, status
    (`ok` or `error`), duration, full result, and error message
  - **Requested calls**: every call the model asked for, `executed` or
    `rejected` (e.g., unknown function or invalid arguments), with the reason
    returned to the model
- `format()` prints the trace; `to_json()` and `attempts_to_dicts()` export
  it

## Metric and Explanation Checks

- `housing_verify.check_reported_metrics(answer, trace)` compares labeled
  numbers in the answer with the function results in the trace:
  - Rows, features, and missing values from `dataset_summary`
  - MAE, RMSE, and R² per model from `compare_models`
  - Linear Regression coefficients, Random Forest impurity importances, and
    values labeled "permutation importance" from `explain_models`
- A value matches when it equals the result rounded to the decimals used in
  the answer; R² and importances may be percentages. Statuses: `verified`,
  `mismatch`, `not_reported`, `magnitude_only` (unsigned negative
  coefficient), plus issues for values without a supporting result
- Sentences and table cells about cross-validation, folds, or repeated
  splits are skipped: these scores come from `evaluate_models` and are not
  test scores
- In a sentence that names both models, each value belongs to the model
  named between it and the previous value; after "vs" or "than", to the
  other model; otherwise, to the model named last. So "Linear Regression has
  RMSE 5.6705 and Random Forest has RMSE 7.3148" is a mismatch. Values stay
  unattributed and are checked against both models only when both models are
  named together (e.g., "respectively")
- The row count is checked as the dataset size. Counts of a subset, such as
  "the test set has 83 rows", are not compared with it
- Values are read from sentences (first value within 40 characters after a
  label), markdown tables, and list items under a heading that names one
  kind
- Not checked: correlations, CV and residual statistics, reasoning, wording,
  causal claims, ranking claims, and features named in other words (e.g.,
  "MRT distance")

## Notebooks

- Both notebooks are paired with `.py` files (Jupytext percent format) and
  use the shared utils module. They call the project modules and do not
  reimplement them
- **API notebook** (`*.API.ipynb`): teaches the Semantic Kernel API with the
  housing plugin: kernel and plugin registration, `kernel.invoke()`,
  caching, `ChatCompletionAgent` with automatic function calling, the trace
  and rejected calls, and provider configuration. It runs offline with
  synthetic data and a scripted model
- **Example notebook** (`*.example.ipynb`) on the UCI data:

  | Part | Content |
  | --- | --- |
  | 1 | Load (cached), validate, preprocessing strategies |
  | 2 | EDA: statistics, price distribution, MRT distance and house age vs. price, map, outliers |
  | 3 | Correlations: Pearson/Spearman table, heatmap, collinear pairs |
  | 4 | Models: test scores, cross-validation, split stability, actual vs. predicted, residuals |
  | 5 | Explanations: standardized coefficients, impurity vs. permutation importance |
  | 6 | Agent setup: plugin and the six registered functions |
  | 7 | Questions: dataset, model comparison, top feature, complete six-step analysis with its trace |
  | 8 | Explanations through the plugin |
  | 9 | Verification of the answers, including a wrong number and the complete analysis |
  | 10-11 | Limitations and conclusions |

- By default the questions in Part 7 replay recorded live Groq answers with
  the same function calls. The complete analysis is replayed with an answer
  that code writes from the six function results, labeled as such. Set
  `RUN_LIVE = True` in Cell 6.2 to use the model configured in `.env`
- Conventions: `# Part N:` / `## Cell N.M:` headings, one result per cell
  with an `# Outcome:` comment, helpers named after their cell, Jupytext
  pairing, execution from a fresh kernel in Docker
- The notebooks call Semantic Kernel through `utils.run_async()` instead of
  top-level `await`. It runs coroutines on one background event loop, so the
  cells work in Jupyter and the `.py` files are valid Python (`check-ast`,
  Ruff, `py_compile`) that also run as scripts
- Example figures are saved as JPEG at 72 dpi so that the notebook stays
  under the repository's 500 KB file limit

## Notebook Skills

- The conventions above come from `.claude/skills/notebook.rules.md`. After
  writing the notebooks, we applied three course skills by following their
  `SKILL.md` files:
  - `notebook.lint_numbered_cells`: the cell numbers were already in order;
    we renamed two helpers to match their cells (`cell3_1_answer_best_model()`
    and the helper now named `example_cell7_1_create_service()`)
  - `notebook.split_cells`: split one cell in each notebook that did two tasks
  - `notebook.fix_logging`: checked the logging setup against the course
    template; nothing needed to change

## Semantic Kernel Compared with LangChain and LangGraph

  | Aspect       | Semantic Kernel                                                     | LangChain                                              | LangGraph                                           |
  | ------------ | ------------------------------------------------------------------- | ------------------------------------------------------ | --------------------------------------------------- |
  | Tools        | Methods with `@kernel_function`, grouped into plugins on a `Kernel` | Functions with `@tool`, passed to a model or an agent  | Tools run inside graph nodes (e.g., `ToolNode`)     |
  | Control flow | The model picks functions, and the agent loop runs them             | Chains (`prompt \| model \| parser`) and prebuilt agents | An explicit graph of nodes, edges, and shared state |
  | Hooks        | Filters around each function call                                   | Callbacks                                              | State and checkpoints at each step                  |
  | Languages    | Python, C#, Java                                                    | Python, JavaScript                                     | Python, JavaScript                                  |

- Semantic Kernel is the technology assigned for this project. Automatic
  function calling fits a short loop over a few analysis functions, and
  function filters record the trace without changing the plugin. A workflow
  with fixed branches or human approval steps would be easier to express as
  a LangGraph graph

## Project Files

  | File | Purpose |
  | --- | --- |
  | `housing_data.py` | Download and cache, validation, preprocessing |
  | `housing_eda.py` | Exploratory and correlation analysis, plots |
  | `housing_models.py` | Training, evaluation, explanations, plots |
  | `housing_plugins/housing_plugin.py` | Semantic Kernel plugin (six functions) |
  | `housing_kernel.py` | Kernel creation and fixed-order demonstration |
  | `housing_llm.py` | LLM provider configuration |
  | `housing_agent.py` | Agent and command-line interface |
  | `housing_trace.py` | Execution trace |
  | `housing_verify.py` | Check of the numbers in agent answers |
  | `*_utils.py` | Notebook helpers, scripted model, recorded answers, `run_async()` |
  | `*.API.ipynb` / `.py` | Semantic Kernel API notebook |
  | `*.example.ipynb` / `.py` | Housing Price Analyzer example notebook |
  | `test/test_housing_*.py` | Project tests (see [Testing](#testing)) |
  | `REPORT.md` | Technical report |
  | `.env.example` | Template for the LLM configuration (no secrets) |
  | `requirements.txt` | Pinned Python dependencies |

- `Dockerfile`, `docker_*.sh`, `utils.sh`, `version.sh`, `run_jupyter.sh`,
  `docker_scripts.README.md`, and `test/test_docker_template.py` come from
  the course project template

## Running the Project

- Inside the container (`./docker_bash.sh`), from the project directory
  (`/git_root/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer`):

  ```bash
  > python housing_data.py      # load, cache, and validate the data
  > python housing_models.py    # train and compare the models
  > python housing_kernel.py    # call plugin functions without a model
  > python housing_agent.py "Give me a complete housing analysis."
  ```

- Example requests for the agent:
  - "Analyze housing prices."
  - "Which features have the strongest relationship with housing prices?"
  - "Show me the correlation between distance to MRT and house price."
  - "Compare Linear Regression and Random Forest."
  - "Explain why Random Forest performs better."
  - "Explain the most important housing price factors."
  - "Give me a complete housing analysis."

- Notebooks from a fresh kernel, without the browser:

  ```bash
  > jupyter nbconvert --to notebook --execute --output /tmp/example.ipynb UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.example.ipynb
  ```

- After editing a paired `.py` file, update the notebook with an absolute
  path: `jupytext --sync $PWD/<notebook>.py`

## Testing

- Project test suite (inside the container, from the project directory):

  ```bash
  > python -m pytest test/test_housing_data.py test/test_housing_models.py test/test_housing_eda.py test/test_housing_kernel.py test/test_housing_llm.py test/test_housing_agent.py test/test_housing_verify.py test/test_housing_eval.py
  ```

- Expected result: `196 passed`. Without network access and without the
  `data/` cache, `test_kernel_invocation` fails because it downloads the
  UCI dataset
- No test calls a language model or needs an API key. The agent tests use a
  scripted chat service; everything else (agent, automatic function
  invocation, plugin, models, trace, checks) is real code
- Network: only `test_kernel_invocation` uses the UCI dataset; with the
  `data/` cache present it reads the cache, otherwise it downloads once

  | Test file | Tests | Verifies |
  | --- | ---: | --- |
  | `test_housing_data.py` | 15 | Validation, missing values, duplicates, preprocessing, cache, download failure |
  | `test_housing_eda.py` | 18 | Statistics, outliers, Pearson/Spearman, strongest relationships, collinearity, JSON, plots, invalid input |
  | `test_housing_models.py` | 17 | Training, metrics, reproducibility, CV, split stability, residuals, coefficients, importances, plots |
  | `test_housing_kernel.py` | 2 | Registration of the six functions, invocation on the UCI data |
  | `test_housing_llm.py` | 17 | Provider configuration, credentials, hidden keys, Groq request format |
  | `test_housing_agent.py` | 46 | Tool selection, multi-step and parallel calls, complete analysis, errors, rejected calls, limits, caching, Part A grounding, full Groq tool names |
  | `test_housing_verify.py` | 74 | Metric, explanation, permutation, and CV checks on real and synthetic answers, model attribution in sentences that name both models, subset row counts |
  | `test_housing_eval.py` | 7 | Replay of recorded live Groq answers |

- `test/test_docker_template.py` builds the image and runs both notebooks
  from the host; it skips where `docker` is not available

## Verified Results

- Docker image: Python 3.12.16 with the versions in `requirements.txt`
- Fixed split (`random_state=42`, 83 test rows); MAE and RMSE in 10,000 NTD
  per ping

  | Model             |    MAE |   RMSE |     R² |
  | ----------------- | -----: | -----: | -----: |
  | Linear Regression | 5.3054 | 7.3148 | 0.6811 |
  | Random Forest     | 3.9652 | 5.6705 | 0.8083 |

- 5-fold cross-validation on the training split (mean ± std):

  | Model             | MAE           | RMSE          | R²            |
  | ----------------- | ------------- | ------------- | ------------- |
  | Linear Regression | 6.545 ± 0.872 | 9.111 ± 2.517 | 0.548 ± 0.111 |
  | Random Forest     | 5.177 ± 0.654 | 7.924 ± 2.285 | 0.657 ± 0.099 |

- Split stability (10 splits): test RMSE 8.69 ± 1.67 (Linear Regression)
  and 7.65 ± 1.53 (Random Forest); Random Forest is better in 9 of 10 splits
- Feature-target correlations (Pearson / Spearman): MRT distance
  -0.674 / -0.776, convenience stores 0.571 / 0.617, latitude
  0.546 / 0.578, longitude 0.523 / 0.438, house age -0.211 / -0.282,
  transaction date 0.088 / 0.067 (p = 0.075)
- Random Forest importances (impurity / permutation, mean R² drop): MRT
  distance 0.566 / 0.922, house age 0.169 / 0.161, latitude 0.125 / 0.123,
  longitude 0.070 / 0.059, transaction date 0.043 / 0.024, convenience
  stores 0.027 / 0.003
- Linear Regression coefficients: transaction date 5.4407, house age
  -0.2708, MRT distance -0.0048, convenience stores 1.0914, latitude
  229.0431, longitude -29.4926 (standardized: MRT distance -5.80 is the
  largest)

## Live Agent Runs

- Earlier runs (three functions, before the Part A extension), one per
  prompt with Groq and two with Ollama: all answers to the dataset, model
  comparison, and overview prompts were correct, and all metrics matched
  the function results. Groq used 734-1,229 input tokens per prompt and
  occasionally sent invalid arguments (`{"": {}}`), which Semantic Kernel
  rejected and the model corrected in the next request
- Live runs with the six-function agent are recorded in the
  [technical report](REPORT.md#agent-evaluation)

## Limitations

- See the [technical report](REPORT.md#limitations). In short: 414 rows and
  83 test rows, one district and period, correlation and importance are not
  causation, collinear location features, no hyperparameter tuning, and the
  answer check covers labeled numbers only
- Groq Free plan: 8,000 tokens per minute for `openai/gpt-oss-120b`. A
  complete analysis sends six tool results back to the model, so it may
  wait for rate-limit retries

## Troubleshooting

- **Import errors** (`No module named 'housing_data'`): run from the project
  directory inside the container
- **`ValueError: GROQ_API_KEY is required`**: add the key to `.env`
- **Ollama connection errors**: start `ollama serve` on the host and check
  `ollama list`
- **HTTP 429 with Groq**: wait a minute, or raise `HOUSING_LLM_MAX_RETRIES`
- **`RuntimeError: Could not download UCI dataset`**: check the network; the
  UCI server sometimes returns HTTP 502 for a short time. After one
  successful download, the cache in `data/` removes the dependency
- **`jupytext` cannot find the `.py` file**: pass an absolute path
- **Windows hosts (Git Bash)**:
  - The Docker scripts do not quote paths: clone into a path without spaces
  - Set `MSYS_NO_PATHCONV=1` when calling `docker_cmd.sh` or
    `docker_jupyter.sh`, otherwise Git Bash rewrites `/git_root` paths in
    `PYTHONPATH`
  - Check out with LF line endings (`git config core.autocrlf false` before
    checkout), otherwise the shell scripts fail in the container
  - The repository-level `pyproject.toml` and `conftest.py` are symlinks into
    the `helpers_root` submodule; Windows checks them out as plain text. Run
    `git submodule update --init helpers_root`, and run pytest with
    `-c /dev/null --rootdir=. --noconftest` and Jupytext with
    `JUPYTEXT_CEILING_DIRECTORIES=$PWD`
