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
# - This notebook applies the Semantic Kernel agent to the UCI Real Estate
#   Valuation dataset. The agent answers questions about the data and two
#   regression models, and every number is checked against Python.
# - The pedagogical arc:
#   - Load and validate the UCI dataset
#   - Compute reference results with the ML pipeline in plain Python
#   - Ask the agent about the dataset, the models, and feature importance
#   - Inspect which functions the agent called
#   - Explain the models and plot the feature importances
#   - Verify the numbers in the answers against the Python results

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import numpy as np
import pandas as pd

# %%
import helpers.hnotebook as hnotebook

import UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer_utils as utils
import housing_agent
import housing_data
import housing_kernel
import housing_models
import housing_verify
from housing_plugins.housing_plugin import HousingAnalysisPlugin

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # Part 1: Load and Validate the Data
#
# - The dataset has 414 house sales from 2012 and 2013 in Sindian District,
#   New Taipei City, Taiwan.
# - The target is the house price per unit area, in 10,000 New Taiwan
#   Dollars per ping. One ping is 3.3 square meters.
# - The data is downloaded from the UCI repository, so this part needs
#   internet access. All later parts reuse the loaded data.

# %% [markdown]
# ## Cell 1.1: Download the dataset

# %%
# Download the data and drop the transaction ID column.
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
# ## Cell 1.3: Look at the feature ranges

# %%
# Summary statistics show that the features use different units and scales.
display(X.describe().T.round(2))
# Outcome: distance to the MRT station goes up to about 6,500 meters, while
# latitude varies by less than 0.1 degree. This matters when reading the
# regression coefficients in Part 5.

# %% [markdown]
# # Part 2: Reference Results in Python
#
# - Before asking the agent anything, we compute the answers directly.
# - `train_models()` trains Linear Regression and Random Forest on the same
#   80/20 split and scores them on the test set.
# - These results are the ground truth for the checks in Part 6.

# %% [markdown]
# ## Cell 2.1: Train and score both models

# %%
reference_models, reference_scores = housing_models.train_models(X, y)
display(reference_scores.round(4))
# Outcome: Random Forest has lower MAE and RMSE and a higher R2.

# %% [markdown]
# ## Cell 2.2: Read the scores
#
# - MAE and RMSE are in the target unit. The Random Forest MAE of 3.97 means
#   predictions are off by about 39,700 NTD per ping on average.
# - The RMSE of 5.67 (about 56,700 NTD per ping) is higher than the MAE
#   because squaring the errors gives large errors more weight.
# - R2 is the share of price variance the model explains. Random Forest
#   explains about 81% on the test set and Linear Regression about 68%.
# - Random Forest can model non-linear effects and interactions between
#   features. Linear Regression fits one straight-line effect per feature.

# %% [markdown]
# # Part 3: Agent Setup
#
# - The agent uses the `HousingAnalysis` plugin with the data loaded in
#   Part 1, so nothing is downloaded again.
# - By default, a scripted model replays answers recorded from live Groq
#   runs. It makes the same function calls that Groq made, and Semantic
#   Kernel runs those calls for real.
# - Set `RUN_LIVE = True` to send the same questions to the model configured
#   in `.env`. Live answers change between runs.

# %% [markdown]
# ## Cell 3.1: Create the plugin

# %%
# Give the plugin the data that is already loaded.
plugin = HousingAnalysisPlugin(data_loader=lambda: (X, y))
print("type(plugin)=", type(plugin).__name__)
# Outcome: the plugin trains the models on first use and reuses them.

# %% [markdown]
# ## Cell 3.2: Choose the chat model

# %%
RUN_LIVE = False
print("RUN_LIVE=", RUN_LIVE)
# Outcome: answers come from the offline replay of recorded Groq answers.

# %% [markdown]
# # Part 4: Ask Questions About Housing Prices
#
# - Each question runs through `housing_agent.run_agent()`.
# - The answer is printed with its source, followed by the trace of the
#   functions that ran.

# %% [markdown]
# ## Cell 4.1: Ask about the dataset

# %%
question = utils.EXAMPLE_QUESTIONS["dataset"]["question"]
service, source = utils.example_cell4_1_create_service("dataset", RUN_LIVE)
dataset_run = await housing_agent.run_agent(
    question, service=service, kernel=housing_kernel.create_kernel(plugin)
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
# ## Cell 4.2: Ask which model performs better

# %%
question = utils.EXAMPLE_QUESTIONS["models"]["question"]
service, source = utils.example_cell4_1_create_service("models", RUN_LIVE)
models_run = await housing_agent.run_agent(
    question, service=service, kernel=housing_kernel.create_kernel(plugin)
)
print("question=", question)
print("source=", source)
print("answer=", models_run.answer)
# Outcome: Random Forest wins on all three metrics.

# %%
display(utils.cell4_2_trace_frame(models_run.trace))
# Outcome: `compare_models` ran once. This first call trained both models.

# %% [markdown]
# ## Cell 4.3: Ask which feature matters most

# %%
question = utils.EXAMPLE_QUESTIONS["features"]["question"]
service, source = utils.example_cell4_1_create_service("features", RUN_LIVE)
features_run = await housing_agent.run_agent(
    question, service=service, kernel=housing_kernel.create_kernel(plugin)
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
# # Part 5: Explain the Models
#
# - `explain_models` returns Linear Regression coefficients with their units
#   and Random Forest importances ranked from highest to lowest.
# - The two measures answer different questions, so we look at them
#   separately.

# %% [markdown]
# ## Cell 5.1: Linear Regression coefficients

# %%
kernel = housing_kernel.create_kernel(plugin)
result = await kernel.invoke(
    plugin_name=housing_kernel.PLUGIN_NAME, function_name="explain_models"
)
explanation = str(result)
display(utils.cell2_3_coefficients_frame(explanation).round(4))
# Outcome: each coefficient is the price change for one unit of the feature.
# Latitude has a large coefficient because one degree is a long distance,
# not because it matters most. Raw coefficients cannot rank features.

# %% [markdown]
# ## Cell 5.2: Random Forest feature importance

# %%
display(utils.cell2_3_importances_frame(explanation).round(4))
# Outcome: distance to the MRT station has about 57% of the total importance.

# %%
utils.example_cell5_2_plot_importances(explanation)
# Outcome: one feature dominates. House age and latitude come next. The
# chart shows what the model relies on, not what causes price changes.

# %% [markdown]
# # Part 6: Verify the Answers
#
# - A language model can copy a number wrongly or invent one.
# - `housing_verify` compares the labeled numbers in an answer with the
#   function results in the trace.
# - We also check that the function results match the Python results from
#   Part 2.

# %% [markdown]
# ## Cell 6.1: Check the dataset answer

# %%
# `run_agent()` already ran the check and stored it with the answer.
display(utils.example_cell6_1_metric_check_frame(dataset_run.metric_check))
print("dataset_run.metric_check.ok=", dataset_run.metric_check.ok)
# Outcome: rows and features are verified. The answer does not mention
# missing values, so that check is `not_reported`.

# %% [markdown]
# ## Cell 6.2: Check the model comparison answer

# %%
display(utils.example_cell6_1_metric_check_frame(models_run.metric_check))
print("models_run.metric_check.ok=", models_run.metric_check.ok)
# Outcome: all six metrics are verified at 4 decimal places.

# %% [markdown]
# ## Cell 6.3: Catch a wrong number

# %%
# Change the Random Forest RMSE from 5.6705 to 5.1705 and check again.
wrong_answer = "Random Forest is better, with RMSE 5.1705 and R2 0.8083."
wrong_report = housing_verify.check_reported_metrics(
    wrong_answer, models_run.trace
)
display(utils.example_cell6_1_metric_check_frame(wrong_report))
print("wrong_report.ok=", wrong_report.ok)
# Outcome: the RMSE is flagged as a mismatch, while R2 is still verified.

# %% [markdown]
# ## Cell 6.4: Compare the plugin with Python

# %%
# The plugin and Part 2 call the same `train_models()` on the same data.
result = await kernel.invoke(
    plugin_name=housing_kernel.PLUGIN_NAME, function_name="compare_models"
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
# ## Cell 6.5: Check the feature importance answer

# %%
# `housing_verify` does not cover importances, so check them directly
# against the Random Forest trained in Part 2.
claims = utils.example_cell6_5_check_importance_claims(
    features_run.answer, reference_models["Random Forest"]
)
display(claims)
# Outcome: 0.5663 matches distance to the MRT station, and the answer names
# the top-ranked feature.

# %% [markdown]
# ## Cell 6.6: What the checks do not cover
#
# - The checks confirm numbers, not reasoning. The feature answer says
#   "greatest effect on the predicted price". That wording sounds causal,
#   even though the answer later says importance is not a causal effect.
# - Coefficients quoted in an answer are not checked automatically.
# - With `RUN_LIVE = True`, the checks run on new answers and can find real
#   mistakes.

# %% [markdown]
# # Part 7: Takeaways
#
# - Semantic Kernel lets the model call Python functions instead of
#   recalling numbers from memory.
# - The trace shows which functions produced each answer.
# - On this dataset, Random Forest outperforms Linear Regression, and
#   distance to the MRT station is its most important feature.
# - Every number in an answer should be checked against the function
#   results, and the function results against an independent Python run.
