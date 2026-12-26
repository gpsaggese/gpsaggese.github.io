# Semantic Kernel Housing Price Analyzer: Technical Report

MSML610 Fall 2026, Project 2, group 15: Tejarsha Chappidi and Muazuddin
Syed. All numbers below were produced by the project code in the course
Docker image (Python 3.12.16, pinned versions in `requirements.txt`) and
appear in the executed example notebook.

<!-- toc -->

- [1. Problem Statement and Objective](#1-problem-statement-and-objective)
- [2. Dataset](#2-dataset)
- [3. Preprocessing](#3-preprocessing)
- [4. Exploratory Analysis](#4-exploratory-analysis)
- [5. Correlation Analysis](#5-correlation-analysis)
- [6. Machine-Learning Methodology](#6-machine-learning-methodology)
- [7. Evaluation Results](#7-evaluation-results)
- [8. Feature Interpretation](#8-feature-interpretation)
- [9. Semantic Kernel Architecture](#9-semantic-kernel-architecture)
- [10. Agent Orchestration](#10-agent-orchestration)
- [Agent Evaluation](#agent-evaluation)
- [Limitations](#limitations)
- [Conclusion](#conclusion)
- [Future Improvements](#future-improvements)
- [References](#references)
- [AI Tools Used](#ai-tools-used)

<!-- tocstop -->

## 1. Problem Statement and Objective

- House prices depend on location, age, and access to services. We want to
  measure these relationships on real transactions and explain them in
  plain language
- A language model alone can invent statistics. The objective is an
  analyzer in which Python and scikit-learn compute every number and a
  Microsoft Semantic Kernel agent only selects, runs, and explains those
  computations
- Success criteria: reproducible analysis, two regression models compared
  with a consistent protocol, an agent that chooses tools from
  natural-language requests, and answers whose numbers can be checked
  against the tool outputs

## 2. Dataset

- UCI Real Estate Valuation (id 477) [1], [2]: 414 transactions in Sindian
  District, New Taipei City, from August 2012 to July 2013
- Six features: transaction date (X1), house age (X2), distance to the
  nearest MRT station (X3), number of convenience stores (X4), latitude (X5),
  longitude (X6). Target: price per unit area (Y) in 10,000 New Taiwan
  Dollars per ping (3.3 m²)
- Validation found no missing or infinite values and no fully duplicated
  records. 20 rows repeat another row's features with a different price

## 3. Preprocessing

- `load_housing_data()` downloads the data once, caches it as CSV, removes
  the transaction ID, and applies `preprocess_housing_data()` and
  `validate_housing_data()`
- Missing values are handled explicitly (`error` or `drop`), as are
  duplicate records (`keep` or `drop`). With the defaults (`error`, `keep`)
  all 414 rows are kept: there are no missing values, and the 20 repeated
  feature rows are real sales of similar houses with different prices
- No scaling is needed: Linear Regression is invariant to feature scaling
  in its predictions, and trees split on raw values. Standardized
  coefficients are computed only for interpretation
- Preprocessing has no fitted parameters, so it cannot leak test
  information. All fitted steps (the models) see the training split only

## 4. Exploratory Analysis

- Price: median 38.45, mean 37.98, standard deviation 13.61, range
  7.6-117.5, right-skewed (skew 0.60). One sale at 117.5 is far above the
  rest (next highest about 78); 3 prices are IQR outliers
- MRT distance is strongly right-skewed (skew 1.89; 23 m to 6,488 m). Price
  falls with distance roughly linearly on a log scale, i.e., non-linearly in
  meters
- House age has a weak negative relationship with price; the newest houses
  sell for the most
- Geography: expensive sales form one dense cluster; the cheapest are on
  the western and southern outskirts
- Outliers (1.5 × IQR): MRT distance 37, longitude 35, latitude 8, price 3.
  They are plausible remote or premium sales and are kept

## 5. Correlation Analysis

| Feature            | Pearson | Spearman | Pearson p-value |
| ------------------ | ------: | -------: | --------------: |
| MRT distance (X3)  | -0.6736 |  -0.7759 |         < 0.001 |
| Conv. stores (X4)  |  0.5710 |   0.6173 |         < 0.001 |
| Latitude (X5)      |  0.5463 |   0.5784 |         < 0.001 |
| Longitude (X6)     |  0.5233 |   0.4377 |         < 0.001 |
| House age (X2)     | -0.2106 |  -0.2818 |         < 0.001 |
| Trans. date (X1)   |  0.0875 |   0.0669 |           0.075 |

- Strongest negative relationship: MRT distance. Strongest positive:
  number of convenience stores. Transaction date is not significant at 5%
- Spearman is stronger than Pearson for MRT distance (-0.78 vs. -0.67),
  which confirms a monotonic but non-linear relationship
- The location features are collinear: MRT distance correlates with
  longitude (-0.81), convenience stores (-0.60), and latitude (-0.59)
- Correlation is association, not causation: houses near stations are also
  in denser, more central neighborhoods

## 6. Machine-Learning Methodology

- Models: Linear Regression (baseline, interpretable) and Random Forest
  (100 trees, `random_state=42`; captures non-linearity and interactions),
  both from scikit-learn [3]
- Protocol applied identically to both models:
  - One 80/20 split with `random_state=42` (331 training, 83 test rows).
    The test set is used only for final scores, residuals, and permutation
    importance
  - 5-fold shuffled cross-validation on the training split only
  - Split stability: the whole split is repeated with seeds 0-9
- No hyperparameter tuning, so no model selection uses the test set.
  Default settings make the comparison a baseline comparison
- Metrics: MAE (average absolute error), RMSE (penalizes large errors), both
  in 10,000 NTD per ping, and R² (share of test variance explained)

## 7. Evaluation Results

| Model             | Test MAE | Test RMSE | Test R² | CV RMSE (mean ± std) | CV R² (mean ± std) |
| ----------------- | -------: | --------: | ------: | -------------------: | -----------------: |
| Linear Regression |   5.3054 |    7.3148 |  0.6811 |        9.111 ± 2.517 |      0.548 ± 0.111 |
| Random Forest     |   3.9652 |    5.6705 |  0.8083 |        7.924 ± 2.285 |      0.657 ± 0.099 |

- Random Forest is better on every metric on the fixed test split. The
  original baseline results reproduce exactly
- Cross-validation confirms the ranking, but both models score clearly lower
  than on the fixed test split, and the fold-to-fold spread is large
  (R² std ≈ 0.1). The fixed split is a favorable one
- Split stability: over 10 splits the test RMSE is 8.69 ± 1.67 (Linear
  Regression) and 7.65 ± 1.53 (Random Forest); Random Forest wins in 9 of 10
- Residuals on the test set: both models are nearly unbiased (mean residual
  0.12 and -0.19). Random Forest predicts 75% of prices within 5 units,
  Linear Regression 58%. The largest residuals (about +26 to +28) are
  expensive sales that both models underpredict

## 8. Feature Interpretation

| Feature      | LR coefficient | Standardized | RF impurity | RF permutation (R² drop) |
| ------------ | -------------: | -----------: | ----------: | -----------------------: |
| MRT distance |        -0.0048 |        -5.80 |       0.566 |                    0.922 |
| House age    |        -0.2708 |        -3.07 |       0.169 |                    0.161 |
| Latitude     |       229.0431 |         2.86 |       0.125 |                    0.123 |
| Longitude    |       -29.4926 |        -0.44 |       0.070 |                    0.059 |
| Trans. date  |         5.4407 |         1.53 |       0.043 |                    0.024 |
| Conv. stores |         1.0914 |         3.22 |       0.027 |                    0.003 |

- **Coefficients** are signed marginal effects in the linear model, in the
  units of each feature: e.g., each additional convenience store is
  associated with +1.09 price units, holding the other features fixed. Raw
  sizes cannot be compared (latitude's 229 reflects that one degree is
  about 111 km). Standardized coefficients (per standard deviation) make
  them comparable: MRT distance has the largest effect
- **Impurity importance** measures how much the trees use a feature on the
  training data; it favors continuous features [4]. **Permutation
  importance** measures the drop in test R² when a feature is shuffled [4]
- Both importance measures rank MRT distance first by a wide margin
- Convenience stores correlate with price (0.57) and have a sizable linear
  coefficient, but almost no Random Forest importance: the forest gets the
  same information from MRT distance and location. Importance is shared
  among collinear features, so a low importance does not mean "irrelevant"
- None of these measures shows causation

## 9. Semantic Kernel Architecture

- Part A modules (`housing_data`, `housing_eda`, `housing_models`) do all
  computation and have no dependency on Semantic Kernel
- `HousingAnalysisPlugin` exposes six `@kernel_function`s [5] that return
  the JSON of Part A functions: `dataset_summary`, `explore_data`,
  `analyze_correlations`, `compare_models`, `evaluate_models`,
  `explain_models`. The plugin caches data, models, and summaries per
  instance
- `housing_agent` creates a `ChatCompletionAgent` [7] with
  `FunctionChoiceBehavior.Auto()` [6] restricted to this plugin; the chat
  service is Groq or Ollama through the OpenAI connector (`housing_llm`)
- A function invocation filter records every call in an `ExecutionTrace`;
  rejected calls are read from the conversation
- `housing_verify` compares the labeled numbers in the final answer with
  the function results in the trace

## 10. Agent Orchestration

- The language model selects the functions. The code never hard-codes a
  sequence: for "Give me a complete housing analysis" the instructions name
  the six functions, and the model issues the calls; Semantic Kernel's
  automatic invocation loop [6] executes each call and returns its result
- A complete analysis therefore runs: dataset inspection → exploration
  (including validation results such as duplicates) → correlations → model
  training and test scores → evaluation (CV, residuals, stability) →
  feature explanation → final answer
- With Groq's `openai/gpt-oss-120b` [8], which makes one call per request,
  this takes six tool-calling requests plus one answer, within the limit of 8
- Errors: a failing function (e.g., dataset download) is returned to the
  model as an error and recorded with status `error`; invalid calls are
  rejected and recorded; an empty prompt raises `ValueError`; LLM errors are
  retried and then reported by the command-line interface
- The deterministic tests replay these workflows with a scripted model:
  sequential and parallel complete analyses, load failures in each new
  function, and the check of the final answer

## Agent Evaluation

- Offline (deterministic, in the test suite): recorded live Groq answers
  for the dataset, model-comparison, feature, and explanation questions are
  replayed through the real agent loop; the complete analysis is replayed
  with an answer written from the six function results. The numbers in the
  recorded answers verify, except that one Groq answer truncated the
  latitude importance 0.12495 to 0.1249, which the check flags as a
  mismatch. Copies of the answers with a deliberately wrong number are
  flagged as well
- Live evaluation of the six-function agent: **pending**. It requires a
  `GROQ_API_KEY` (or a local Ollama server) and has not yet been run with
  the final code. The procedure is
  `python housing_agent.py "<request>"` for the example requests in the
  technical guide, recording for each request the functions called, the check
  statuses, and token use

## Limitations

- **Small sample**: 414 sales and 83 test rows. Test RMSE varies from 5.8 to
  10.7 across splits for the same Random Forest, so small differences are
  not meaningful
- **One market and period**: results do not transfer to other cities or
  years
- **Correlation and importance are not causation**; location quality is an
  unobserved confounder of MRT distance
- **Collinear location features** make coefficients unstable and split
  importance
- **Impurity importance** is biased toward continuous features [4]; permutation
  importance on 83 rows is noisy (MRT distance: 0.92 ± 0.12)
- **No tuning**: both models are baselines
- **Agent**: answers depend on the model and vary between runs; the check
  covers labeled dataset facts, test metrics, coefficients, and
  importances, not correlations, CV statistics, reasoning, or causal
  wording. The Groq free plan (8,000 tokens per minute [9]) can slow a
  complete analysis

## Conclusion

- Distance to the nearest MRT station is the dominant signal: the strongest
  correlation with price and the highest importance in both measures
- Random Forest outperforms Linear Regression on the fixed test split, in
  cross-validation, and in 9 of 10 alternative splits, consistent with the
  non-linear price-distance relationship found in the exploration
- Separating computation (Python) from orchestration (Semantic Kernel)
  makes every function result visible in the execution trace, and the
  dataset facts, test metrics, coefficients, and importances in an answer
  are checked automatically

## Future Improvements

- Nested cross-validation for tuning the Random Forest (depth, leaves)
  without touching the test set
- A log-distance feature for Linear Regression, motivated by the
  exploration
- Grouped permutation importance for the collinear location features
- Extend the answer check to correlations and cross-validation scores
- A larger live evaluation of tool selection across models and repeated
  runs

## References

1. Yeh, I.-C. (2018). Real Estate Valuation [Dataset]. UCI Machine Learning
   Repository. <https://doi.org/10.24432/C5J30W>
2. Yeh, I.-C., and Hsu, T.-K. (2018). Building real estate valuation models
   with comparative approach through case-based reasoning. _Applied Soft
   Computing_, 65, 260-271. <https://doi.org/10.1016/j.asoc.2018.01.029>
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python.
   _Journal of Machine Learning Research_, 12, 2825-2830.
   <https://www.jmlr.org/papers/v12/pedregosa11a.html>
4. scikit-learn. Permutation feature importance.
   <https://scikit-learn.org/stable/modules/permutation_importance.html>
5. Microsoft. Semantic Kernel: plugins.
   <https://learn.microsoft.com/en-us/semantic-kernel/concepts/plugins/>
6. Microsoft. Semantic Kernel: function calling with chat completion.
   <https://learn.microsoft.com/en-us/semantic-kernel/concepts/ai-services/chat-completion/function-calling/>
7. Microsoft. Semantic Kernel: `ChatCompletionAgent`.
   <https://learn.microsoft.com/en-us/semantic-kernel/frameworks/agent/agent-types/chat-completion-agent>
8. Groq. GPT-OSS 120B model.
   <https://console.groq.com/docs/model/openai/gpt-oss-120b>
9. Groq. Rate limits. <https://console.groq.com/docs/rate-limits>

## AI Tools Used

We used ChatGPT (OpenAI) and Claude Code (Anthropic) to assist with debugging and verification. We reviewed the suggestions and validated our results through testing and notebook execution.
