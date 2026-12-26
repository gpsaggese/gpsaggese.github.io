# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Semantic Kernel: Housing Price Analyzer
#
# - This notebook analyzes the UCI Real Estate Valuation dataset with Python
#   and scikit-learn, and then lets a Semantic Kernel agent answer questions
#   about the same analysis. Every number in an agent answer should come
#   from a Python function. Part 9 checks the dataset facts, test metrics,
#   coefficients, and importances against the function results.
# - The pedagogical arc:
#   - Load, validate, and preprocess the UCI dataset
#   - Explore the data and its correlations
#   - Train, evaluate, and explain Linear Regression and Random Forest
#   - Register the analysis functions as a Semantic Kernel plugin
#   - Ask the agent questions, including a complete multi-step analysis
#   - Inspect the execution trace and verify the numbers in the answers
#   - Discuss the limitations

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
import helpers.hnotebook as hnotebook

import UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer_utils as utils
import housing_agent
import housing_data
import housing_eda
import housing_kernel
import housing_models
import housing_verify
from housing_plugins.housing_plugin import HousingAnalysisPlugin

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)
# Save figures as JPEG: the scatter plots compress poorly as PNG, and the
# repository limits files to 500 KB.
try:
    from matplotlib_inline.backend_inline import set_matplotlib_formats

    set_matplotlib_formats("jpeg")
except ImportError:
    pass
plt.rcParams["figure.dpi"] = 72

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # Part 1: Load, Validate, and Preprocess the Data
#
# - The dataset has 414 house sales from 2012 and 2013 in Sindian District,
#   New Taipei City, Taiwan.
# - The target is the house price per unit area, in 10,000 New Taiwan
#   Dollars per ping. One ping is 3.3 square meters.
# - The first run downloads the data from the UCI repository and stores a
#   CSV copy in `data/`. Later runs read the copy and need no network.

# %% [markdown]
# ## Cell 1.1: Load the dataset

# %%
# Load the data (from the local cache after the first download) and drop
# the transaction ID column.
X, y = housing_data.load_housing_data()
print("X.shape=", X.shape)
print("y.name=", y.name)
# Outcome: 414 rows and 6 numeric features.

# %% [markdown]
# ## Cell 1.2: Validate the dataset

# %%
# Run the same checks that `load_housing_data()` applies before returning.
report = housing_data.validate_housing_data(X, y)
display(utils.example_cell1_2_validation_frame(report))
# Outcome: the data is valid and has no missing values. 20 rows repeat the
# feature values of another row, but no full record (features and price) is
# duplicated.

# %% [markdown]
# ## Cell 1.3: Choose the preprocessing strategy
#
# - `preprocess_housing_data()` handles missing values (`error` or `drop`)
#   and duplicate records (`keep` or `drop`) explicitly.
# - Rows with the same features but different prices are real sales of
#   similar houses, so they are kept.

# %%
# Dropping duplicate records changes nothing because none exist.
X_dedup, y_dedup = housing_data.preprocess_housing_data(
    X, y, missing_strategy="error", duplicate_strategy="drop"
)
print("rows before=", len(X), "rows after=", len(X_dedup))
# Outcome: 414 rows before and after. The analysis uses the default
# strategies (`error`, `keep`), which leave the data unchanged.

# %% [markdown]
# # Part 2: Explore the Data
#
# - The functions in `housing_eda` return tables and figures, so the same
#   code runs here, in the plugin, and in the tests.

# %% [markdown]
# ## Cell 2.1: Descriptive statistics

# %%
display(housing_eda.describe_data(X, y).round(3))
# Outcome: the features use very different units. Distance to the MRT
# station has a long right tail (skew about 1.9), while latitude varies by
# less than 0.1 degree.

# %% [markdown]
# ## Cell 2.2: Distribution of the house price

# %%
fig = housing_eda.plot_target_distribution(y)
plt.show()
# Outcome: prices are centered near 38 with a right tail. One sale at 117.5
# is far above all others.

# %% [markdown]
# ## Cell 2.3: Distance to the MRT station versus price

# %%
mrt = housing_eda.find_feature(X, "MRT")
fig = housing_eda.plot_feature_vs_target(X, y, mrt, log_x=True)
plt.show()
# Outcome: price falls steadily as the distance grows. On a log scale the
# relationship is close to linear, which hints that a straight line in the
# raw distance fits poorly.

# %% [markdown]
# ## Cell 2.4: House age versus price

# %%
age = housing_eda.find_feature(X, "age")
fig = housing_eda.plot_feature_vs_target(X, y, age)
plt.show()
# Outcome: a weak negative relationship (Spearman -0.28) with a lot of
# spread. The newest houses sell for the most.

# %% [markdown]
# ## Cell 2.5: Where the sales happened

# %%
fig = housing_eda.plot_geography(X, y)
plt.show()
# Outcome: the expensive sales form one dense cluster; the cheapest sales
# are spread over the outskirts to the west and south.

# %% [markdown]
# ## Cell 2.6: Outliers

# %%
# Count values outside the 1.5 x IQR fences. Outliers are kept.
display(housing_eda.detect_outliers(X, y).round(3))
# Outcome: distance to the MRT station (37) and longitude (35) have the most
# outliers: they are the remote sales. Only 3 prices are outliers.

# %% [markdown]
# # Part 3: Correlation Analysis
#
# - Pearson measures linear association. Spearman measures monotonic
#   association on ranks, which suits the skewed MRT distance.
# - Correlation is association, not causation.

# %% [markdown]
# ## Cell 3.1: Feature-target correlations

# %%
display(housing_eda.target_correlations(X, y).round(4))
# Outcome: distance to the MRT station has the strongest (negative)
# correlation, -0.67 Pearson. The number of convenience stores has the
# strongest positive one, 0.57. Transaction date is not significant at the
# 5% level.

# %% [markdown]
# ## Cell 3.2: Correlation matrix

# %%
fig = housing_eda.plot_correlation_heatmap(X, y, method="spearman")
plt.show()
# Outcome: the location features (X3, X4, X5, X6) are strongly correlated
# with each other, so they carry overlapping information.

# %% [markdown]
# ## Cell 3.3: Correlated feature pairs

# %%
display(pd.DataFrame(housing_eda.feature_pair_correlations(X, y)).round(4))
# Outcome: MRT distance and longitude have a Pearson correlation of -0.81.
# This collinearity makes individual Linear Regression coefficients less
# reliable and splits importance between the two features.

# %% [markdown]
# # Part 4: Train and Evaluate the Models in Python
#
# - Before asking the agent anything, we compute the answers directly.
# - Both models use the same 80/20 split (seed 42). The test set is used
#   only for the final scores, residuals, and permutation importance, never
#   for choosing a model.
# - These results are the ground truth for the checks in Part 9.

# %% [markdown]
# ## Cell 4.1: Train and score both models

# %%
run = housing_models.fit_and_evaluate(X, y)
reference_models, reference_scores = run.models, run.comparison
display(reference_scores.round(4))
# Outcome: Random Forest has lower MAE and RMSE and a higher R2.

# %% [markdown]
# ## Cell 4.2: Read the scores
#
# - MAE and RMSE are in the target unit. The Random Forest MAE of 3.97 means
#   predictions are off by about 39,700 NTD per ping on average.
# - The RMSE of 5.67 (about 56,700 NTD per ping) is higher than the MAE
#   because squaring the errors gives large errors more weight.
# - R2 is the share of price variance the model explains. Random Forest
#   explains about 81% on the test set and Linear Regression about 68%.

# %% [markdown]
# ## Cell 4.3: Cross-validation on the training split

# %%
cv_scores = housing_models.cross_validate_models(run.X_train, run.y_train)
display(cv_scores.round(4))
# Outcome: Random Forest is better in cross-validation too (R2 0.66 vs
# 0.55), but both R2 values are lower than on the test set, and the fold
# standard deviation is about 0.1. The fixed test split is a favorable one.

# %% [markdown]
# ## Cell 4.4: Stability across train/test splits

# %%
stability = housing_models.split_stability(X, y)
display(housing_models.stability_summary(stability)["RMSE"].round(4))
# Outcome: over 10 splits the test RMSE ranges from about 5.8 to 10.7 for
# Random Forest. Random Forest has the lower RMSE in 9 of the 10 splits.

# %% [markdown]
# ## Cell 4.5: Actual versus predicted prices

# %%
predictions = housing_models.prediction_frame(
    run.models, run.X_test, run.y_test
)
fig = housing_models.plot_actual_vs_predicted(predictions)
plt.show()
# Outcome: Random Forest points lie closer to the diagonal. Both models
# underpredict the most expensive sales.

# %% [markdown]
# ## Cell 4.6: Residuals

# %%
display(housing_models.residual_summary(predictions).round(4))
# Outcome: both models are nearly unbiased (mean residual near 0). Random
# Forest predicts 75% of test prices within 5 units, Linear Regression 58%.

# %%
fig = housing_models.plot_residuals(predictions)
plt.show()
# Outcome: the largest residuals are positive (prices above the
# prediction), so a few expensive sales are hard for both models.

# %% [markdown]
# # Part 5: Explain the Models in Python
#
# - A Linear Regression coefficient is the price change for one unit of a
#   feature, holding the others fixed. Units differ, so raw coefficients
#   cannot rank features.
# - Random Forest impurity importance shows how much the trees use a
#   feature on the training data. Permutation importance shows how much the
#   test R2 drops when a feature is shuffled.
# - Neither measure shows that a feature causes price changes.

# %% [markdown]
# ## Cell 5.1: Raw and standardized coefficients

# %%
explanations = housing_models.explain_features(run)
display(explanations["linear_coefficients"].round(4))
# Outcome: latitude has the largest raw coefficient (229) only because one
# degree is a long distance. Per standard deviation, MRT distance has the
# largest effect (-5.8), then convenience stores and house age.

# %% [markdown]
# ## Cell 5.2: Impurity versus permutation importance

# %%
fig = housing_models.plot_feature_importances(
    explanations["forest_importances"],
    explanations["permutation_importances"]["Random Forest"],
)
plt.show()
# Outcome: both measures rank MRT distance first by a wide margin. The
# number of convenience stores has almost no permutation importance,
# although it correlates with price at 0.57: the forest gets the same
# information from MRT distance.

# %% [markdown]
# # Part 6: Agent Setup
#
# - The agent uses the `HousingAnalysis` plugin with the data loaded in
#   Part 1. Each plugin function returns the JSON of a Part A function.
# - By default, a scripted model replays answers recorded from live Groq
#   runs. It makes the same function calls that Groq made, and Semantic
#   Kernel runs those calls for real.
# - Set `RUN_LIVE = True` to send the same questions to the model configured
#   in `.env`. Live answers change between runs.

# %% [markdown]
# ## Cell 6.1: Create the plugin

# %%
# Give the plugin the data that is already loaded.
plugin = HousingAnalysisPlugin(data_loader=lambda: (X, y))
kernel = housing_kernel.create_kernel(plugin)
display(utils.cell1_3_functions_frame(kernel, housing_kernel.PLUGIN_NAME))
# Outcome: six functions without parameters. The plugin computes each
# result on first use and reuses it.

# %% [markdown]
# ## Cell 6.2: Choose the chat model

# %%
RUN_LIVE = False
print("RUN_LIVE=", RUN_LIVE)
# Outcome: answers come from the offline replay.

# %% [markdown]
# # Part 7: Ask Questions About Housing Prices
#
# - Each question runs through `housing_agent.run_agent()`.
# - The answer is printed with its source, followed by the trace of the
#   functions that ran.

# %% [markdown]
# ## Cell 7.1: Ask about the dataset

# %%
question = utils.EXAMPLE_QUESTIONS["dataset"]["question"]
service, source = utils.example_cell7_1_create_service("dataset", RUN_LIVE)
dataset_run = utils.run_async(
    housing_agent.run_agent(
        question, service=service, kernel=housing_kernel.create_kernel(plugin)
    )
)
print("question=", question)
print("source=", source)
print("answer=", dataset_run.answer)
# Outcome: 414 rows and 6 features.

# %%
# The model called one function to get these numbers.
display(utils.cell4_2_trace_frame(dataset_run.trace))
# Outcome: `dataset_summary` ran once and succeeded.

# %% [markdown]
# ## Cell 7.2: Ask which model performs better

# %%
question = utils.EXAMPLE_QUESTIONS["models"]["question"]
service, source = utils.example_cell7_1_create_service("models", RUN_LIVE)
models_run = utils.run_async(
    housing_agent.run_agent(
        question, service=service, kernel=housing_kernel.create_kernel(plugin)
    )
)
print("question=", question)
print("source=", source)
print("answer=", models_run.answer)
# Outcome: Random Forest wins on all three metrics.

# %%
display(utils.cell4_2_trace_frame(models_run.trace))
# Outcome: `compare_models` ran once. This first call trained both models.

# %% [markdown]
# ## Cell 7.3: Ask which feature matters most

# %%
question = utils.EXAMPLE_QUESTIONS["features"]["question"]
service, source = utils.example_cell7_1_create_service("features", RUN_LIVE)
features_run = utils.run_async(
    housing_agent.run_agent(
        question, service=service, kernel=housing_kernel.create_kernel(plugin)
    )
)
print("question=", question)
print("source=", source)
print("answer=", features_run.answer)
# Outcome: the answer names distance to the MRT station, based on Random
# Forest importance.

# %%
display(utils.cell4_2_trace_frame(features_run.trace))
# Outcome: the model called `compare_models` and then `explain_models`. The
# plugin reused the trained models, so the second call was fast.

# %% [markdown]
# ## Cell 7.4: Ask for a complete analysis
#
# - A complete analysis needs all six functions. Groq's
#   `openai/gpt-oss-120b` calls one function per request, so the replay
#   makes six requests with one call each.
# - Offline, the final answer is written by code from the six function
#   results, so it shows the workflow without a language model. With
#   `RUN_LIVE = True`, the model chooses the calls and writes the answer.

# %%
question = utils.EXAMPLE_QUESTIONS["complete"]["question"]
service, source = utils.example_cell7_1_create_service("complete", RUN_LIVE)
complete_run = utils.run_async(
    housing_agent.run_agent(
        question, service=service, kernel=housing_kernel.create_kernel(plugin)
    )
)
print("question=", question)
print("source=", source)
print(complete_run.answer)
# Outcome: one answer that covers the data, correlations, test scores,
# reliability, and feature importance.

# %% [markdown]
# ## Cell 7.5: Execution trace of the complete analysis

# %%
print("order=", utils.example_cell7_4_trace_order(complete_run.trace))
display(utils.cell4_2_trace_frame(complete_run.trace))
# Outcome: six steps in six requests, all with status `ok`. The data and
# the models came from the cache of the earlier questions.

# %% [markdown]
# # Part 8: Explain the Models Through the Plugin
#
# - `explain_models` returns Linear Regression coefficients with their
#   units, and Random Forest impurity and permutation importances.

# %% [markdown]
# ## Cell 8.1: Linear Regression coefficients

# %%
result = utils.run_async(
    kernel.invoke(
        plugin_name=housing_kernel.PLUGIN_NAME, function_name="explain_models"
    )
)
explanation = str(result)
display(utils.cell2_3_coefficients_frame(explanation).round(4))
# Outcome: the same coefficients as Cell 5.1, now with their units.

# %% [markdown]
# ## Cell 8.2: Random Forest feature importance

# %%
display(utils.cell2_3_importances_frame(explanation).round(4))
# Outcome: distance to the MRT station has about 57% of the total importance.

# %%
utils.example_cell8_2_plot_importances(explanation)
# Outcome: one feature dominates. House age and latitude come next. The
# chart shows what the model relies on, not what causes price changes.

# %% [markdown]
# # Part 9: Verify the Answers
#
# - A language model can copy a number wrongly or invent one.
# - `housing_verify` compares the labeled numbers in an answer with the
#   function results in the trace.
# - We also check that the function results match the Python results from
#   Part 4.

# %% [markdown]
# ## Cell 9.1: Check the dataset answer

# %%
# `run_agent()` already ran the check and stored it with the answer.
display(utils.example_cell9_1_metric_check_frame(dataset_run.metric_check))
print("dataset_run.metric_check.ok=", dataset_run.metric_check.ok)
# Outcome: rows and features are verified. The answer does not mention
# missing values, so that check is `not_reported`.

# %% [markdown]
# ## Cell 9.2: Check the model comparison answer

# %%
display(utils.example_cell9_1_metric_check_frame(models_run.metric_check))
print("models_run.metric_check.ok=", models_run.metric_check.ok)
# Outcome: all six metrics are verified at 4 decimal places.

# %% [markdown]
# ## Cell 9.3: Catch a wrong number

# %%
# Change the Random Forest RMSE from 5.6705 to 5.1705 and check again.
wrong_answer = "Random Forest is better, with RMSE 5.1705 and R2 0.8083."
wrong_report = housing_verify.check_reported_metrics(
    wrong_answer, models_run.trace
)
display(utils.example_cell9_1_metric_check_frame(wrong_report))
print("wrong_report.ok=", wrong_report.ok)
# Outcome: the RMSE is flagged as a mismatch, while R2 is still verified.

# %% [markdown]
# ## Cell 9.4: Compare the plugin with Python

# %%
# The plugin and Part 4 train the same models on the same split.
result = utils.run_async(
    kernel.invoke(
        plugin_name=housing_kernel.PLUGIN_NAME, function_name="compare_models"
    )
)
plugin_scores = utils.cell2_2_comparison_frame(str(result))
display(
    pd.concat({"python": reference_scores, "plugin": plugin_scores}, axis=1)
    .round(6)
)
# Outcome: the Python and plugin columns show the same values.

# %%
# Compare with a relative tolerance of 1e-12, after aligning rows and columns.
matches = np.allclose(
    plugin_scores.loc[reference_scores.index, reference_scores.columns],
    reference_scores,
    rtol=1e-12,
    atol=0,
)
print("all values match=", matches)
# Outcome: every value matches within a relative tolerance of 1e-12. Random
# Forest scores can differ in the last digit between runs because the trees
# run in parallel.

# %% [markdown]
# ## Cell 9.5: Check the feature importance answer

# %%
# Check the quoted importances against the Random Forest trained in Part 4.
claims = utils.example_cell9_5_check_importance_claims(
    features_run.answer, reference_models["Random Forest"]
)
display(claims)
# Outcome: 0.5663 matches distance to the MRT station, and the answer names
# the top-ranked feature.

# %% [markdown]
# ## Cell 9.6: Check the complete analysis

# %%
display(utils.example_cell9_1_metric_check_frame(complete_run.metric_check))
print("complete_run.metric_check.ok=", complete_run.metric_check.ok)
# Outcome: the row count, the test metrics, and the importances quoted in
# the complete analysis are verified.

# %% [markdown]
# ## Cell 9.7: What the checks do not cover
#
# - The checks confirm numbers, not reasoning. The feature answer says
#   "greatest effect on the predicted price". That wording sounds causal,
#   even though the answer later says importance is not a causal effect.
# - Correlations, cross-validation scores, and residual statistics quoted in
#   an answer are not checked automatically.
# - With `RUN_LIVE = True`, the checks run on new answers and can find real
#   mistakes.

# %% [markdown]
# # Part 10: Limitations
#
# - **Small sample**: 414 sales and a test set of 83 rows. Test scores move
#   by several RMSE units between splits (Cell 4.4), so small differences
#   between models are not meaningful.
# - **One market and period**: one district of New Taipei City in
#   2012-2013. The models do not transfer to other cities or years.
# - **Correlation and importance are not causation**: MRT distance is
#   associated with price, but location quality and other unobserved
#   factors move together with it.
# - **Collinear location features**: MRT distance, longitude, and the number
#   of convenience stores overlap, which makes coefficients unstable and
#   splits permutation importance.
# - **Impurity importance** is computed on the training data and favors
#   continuous features. Permutation importance on 83 test rows is noisy.
# - **No hyperparameter tuning**: both models use default settings, so the
#   comparison is between baselines.
# - **The agent** only reports what the functions return. The checks cover
#   labeled numbers, not the reasoning, and live answers vary between runs.

# %% [markdown]
# # Part 11: Conclusions
#
# - Distance to the nearest MRT station is the strongest single signal: the
#   largest correlation with price and the largest importance in both
#   measures.
# - Random Forest beats Linear Regression on the fixed test split, in
#   cross-validation, and in 9 of 10 alternative splits, because the price
#   falls non-linearly with distance.
# - Semantic Kernel lets the model call Python functions instead of
#   recalling numbers. The trace shows which functions produced each
#   answer, and the checks compare the numbers with the function results.
