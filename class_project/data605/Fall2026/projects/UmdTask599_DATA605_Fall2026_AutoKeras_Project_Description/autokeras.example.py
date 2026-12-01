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
# # Description
#
# This notebook examines ...
#
# The name of this notebook should follow the format: `<tool>.example.ipynb` (e.g., `pycaret.example.ipynb` for a pycaret example).
#
# References:
# - Add description of what the notebook does.
# - Point to references, e.g. (tool.example.md)
# - Add citations.
# - Keep the notebook flow clear.
# - Comments should be imperative and have a period at the end.
# - Your code should be well commented.
#
# Guide: https://github.com/causify-ai/helpers/blob/master/docs/coding/all.jupyter_notebook.how_to_guide.md
#
# New link: https://github.com/causify-ai/helpers/blob/master/docs/tools/notebooks/all.jupyter_notebook.how_to_guide.md

# %% [markdown]
# # 1. Import Packages and Load Financial Data
#
# ## 1.1. Import Packages

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import os
import logging
import shutil

# Third-party libraries.
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt

# Following lines ensure inline plots render properly with installed version of matplotlib
if not hasattr(matplotlib.rcParams, "_get"):
    matplotlib.rcParams._get = matplotlib.rcParams.get

# Core packages installed for project.

import yfinance as yf
import tensorflow as tf
import autokeras as ak

# Import local functions:
import autokeras_utils as utils

# Use this for most notebooks.
import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebook

_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
hdbg.init_logger(verbosity=logging.INFO)
hnotebook.config_notebook()

# Set plots to default style:
plt.style.use("default")

# Convert `display` into `print()`.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

print("TF: ", tf.__version__, "AK: ", ak.__version__, "YF: ", yf.__version__)

# %%
# # To install additional packages, use:
# import helpers.hmodule as hmodule
# hmodule.install_module_if_not_present(
#     ["pycaret"],
#     use_activate=True,
#     use_sudo=False,
#     venv_path="/opt/venv",
# )

# %% [markdown]
# ## 1.2. Load Financial Data

# %%
# Load SPY dataframe from CSV file using function:

spy_df = utils.load_volatility_timeseries()
spy_df

# %% [markdown]
# # 2. Prepare Data for `TimeSeriesForecaster`
#
# ## 2.1. Create feature dataframe X and target series y

# %%
# Create log_GK_variance column to scale GK_variance on tighter range; clip small values of GK_variance to prevent NaN/infinity values in log 
spy_df["log_GK_variance"] = np.log(spy_df["GK_variance"].clip(lower=1e-12))

# Define features X and target variable y:
feature_cols = ["Log_return", "log_GK_variance"]
target_col = "log_GK_variance"

# Split out X and y:
X = spy_df[feature_cols].astype("float64")
y = spy_df[target_col].astype("float64")



# %% [markdown]
# ## 2.2. Split the data by time to build the fold datasets.
#
# In this section, we split the data by time, and build datasets for three expanding walk-forward folds. The folds are designed so we can test on 2020-2021, 2022-2023, and 2024-2025 data. 
#
# An `autokeras_utils.py` function builds a dictionary that contains the following data for each fold:
# - X_train: training data containing the 2 feature columns standardized on the training data only
# - X_val: validation data containing the 2 feature columns standardized on the training data only
# - y_test_raw: test data for *log_GK_variance* that is not standardized
#
#

# %% [markdown]
#
# We first define the test windows within a Python list, with dictionaries for each fold.

# %%
# 1. Define the 3 expanding walk-forward test windows
folds = [
    {"name": "Fold 1 (2020-2021)", "test_start": "2020-01-01", "test_end": "2021-12-31"},
    {"name": "Fold 2 (2022-2023)", "test_start": "2022-01-01", "test_end": "2023-12-31"},
    {"name": "Fold 3 (2024-2025)", "test_start": "2024-01-01", "test_end": "2025-12-31"},
]


# %% [markdown]
# In the next cell, we build the fold datasets and print the number of rows for training, validation, and test data, as well as the dates covered by each set of data. Validation data is taken as the last 20% of training data, but can be varied using the function parameter *val_ratio*, which defaults to 0.20.
#

# %%
# Build the fold datasets.

fold_datasets = utils.build_fold_datasets(folds, X, y)

for name, data in fold_datasets.items():
    x_tr, x_va, y_te = data["X_train"], data["X_val"], data["y_test_raw"]
    print(
        f"{name} | Train: {len(x_tr)} ({x_tr.index.min().date()}..{x_tr.index.max().date()}) | "
        f"Val: {len(x_va)} | Test: {len(y_te)} ({y_te.index.min().date()}..{y_te.index.max().date()})"
    )


# %% [markdown]
# ## 2.3. Define the baselines.
#
# In this section, we use the function `evaluate_baseline_models` in `autokeras_utils.py` to create and evaluate the following baselines:
# - persistence forecast
# - 22-day moving average
# - HAR regression on the daily, weekly, and monthly average volatility
#
# Persistence ...
#
# The 22-day moving average ... 
#
# The HAR regression model fits today's daily, weekly (5-day), and monthly (22-day) lagged values of `log_GK_variance` as predictors for tomorrow's value. In fitting the model, we strictly use only pre-test values to ensure *no data leakage*.
#
# For each baseline, `evaluate_baseline_models` returns ... 
#

# %%
baseline_metrics_df, baseline_preds = utils.evaluate_baseline_models(folds, fold_datasets, y)
display(baseline_metrics_df)

# Example: inspect Fold 1 predictions DataFrame (ready for plotting or .to_csv())
for fold in folds:
    name = fold["name"]
    display(baseline_preds[name].head())


# %% [markdown]
# ## 2.4. Search the Forecaster.
#
# In this section, we search the forecaster in accordance with two different experiments explained in the two subsections below.
#

# %% [markdown]
# ### 2.4.1. Experiment A. Evaluate the forecasts.
#
# Here, we report the mean and standard deviation across the seeds of the test RMSE of the log volatility and of the QLIKE loss for each fold, next to the baselines.
#
# We use 5 random seeds (1, 6, 7, 9, and 42), and set max trials to 10, with an epoch_cap of 20.
#
# The function `evaluate_autokeras_folds` in `autokeras_utils.py` ... note default inputs, provided inputs, etc.
#
# The function returns ...

# %%
seeds = [1, 6, 7, 9, 42]
output_dir = "time_series_forecaster_ex"
os.makedirs(output_dir, exist_ok=True)

ak_runs_df, ak_summary_df, ak_preds = utils.evaluate_autokeras_folds(
    folds=folds,
    fold_datasets=fold_datasets,
    seeds=seeds,
    max_trials=10,
    epoch_cap=20,
    project_dir=output_dir,
)

# Send Experiment A tables immediately to disk
ak_runs_df.to_csv(f"{output_dir}/expA_ak_runs.csv", index=False)
ak_summary_df.to_csv(f"{output_dir}/expA_ak_summary.csv", index=False)
for fold_name, pred_df in ak_preds.items():
    safe_name = fold_name.replace(" ", "_").replace("(", "").replace(")", "")
    pred_df.to_csv(f"{output_dir}/expA_preds_{safe_name}.csv")

print("\n=== Experiment A Complete ===")
display(ak_summary_df)



# %% [markdown]
# ### Items to add:
#
# Next, we take a closer look at our results ...
#
# - Table comparing to baselines
# - Time-series prediction plots for each fold comparing autokeras predictions and baseline predictions to y_true.

# %% [markdown]
# ### Add write-up of results for this section

# %% [markdown]
# ### 2.4.2. Experiment B. Analyze the trade-offs.
#
# Here, we plot the RMSE vs. search time for max_trials of 5, 10, and 20 on the final fold 3 only.
#
# We again use 5 random seeds (1, 6, 7, 9, and 42) with an epoch_cap of 20. We reuse data from experiment A to evaluate max_trials = 10. In the following code cell, we run the experiment for max_trials of 5 and 20.
#
# Here, we again use the function `evaluate_autokeras_folds` in `autokeras_utils.py` ... 
#

# %%
last_fold = folds[-1:]

runs_t5_df, summary_t5_df, preds_t5 = utils.evaluate_autokeras_folds(
    folds=last_fold,
    fold_datasets=fold_datasets,
    seeds=seeds,
    max_trials=5,
    epoch_cap=20,
    project_dir=output_dir,
)

runs_t20_df, summary_t20_df, preds_t20 = utils.evaluate_autokeras_folds(
    folds=last_fold,
    fold_datasets=fold_datasets,
    seeds=seeds,
    max_trials=20,
    epoch_cap=20,
    project_dir=output_dir,
)

# Combine Fold 3 results across max_trials = [5, 10, 20]
fold3_name = last_fold[0]["name"]
runs_t10_fold3 = ak_runs_df[ak_runs_df["Fold"] == fold3_name]
summary_t10_fold3 = ak_summary_df[ak_summary_df["Fold"] == fold3_name]

tradeoff_runs_df = pd.concat([runs_t5_df, runs_t10_fold3, runs_t20_df], ignore_index=True)
tradeoff_summary_df = pd.concat([summary_t5_df, summary_t10_fold3, summary_t20_df], ignore_index=True)

# Checkpoint Experiment B tables immediately to disk
tradeoff_runs_df.to_csv(f"{output_dir}/expB_tradeoff_runs.csv", index=False)
tradeoff_summary_df.to_csv(f"{output_dir}/expB_tradeoff_summary.csv", index=False)
preds_t5[fold3_name].to_csv(f"{output_dir}/expB_preds_Fold3_trials5.csv")
preds_t20[fold3_name].to_csv(f"{output_dir}/expB_preds_Fold3_trials20.csv")

print("\n=== Experiment B Complete ===")
display(tradeoff_summary_df)



# %% [markdown]
# ### Items to add:
#
# Next, we take a closer look at our results ...
#
# - Table comparing to baselines
# - Time-series prediction plots for each value of max_trials comparing autokeras predictions and baseline predictions to y_true.

# %% [markdown]
# ### Add write-up of results for this section.

# %% [markdown]
# ## Add overall Summary/Conclusion?

# %%

# %%

# %% [markdown]
# ## Make the notebook flow clear
#
# Each notebook needs to follow a clear and logical flow, e.g:
# - Load data
# - Compute stats
# - Clean data
# - Compute stats
# - Do analysis
# - Show results


# %%
class Template:
    """
    Brief imperative description of what the class does in one line, if needed.
    """

    def __init__(self) -> None:
        """
        Initialize the Template class.
        """
        pass

    def method1(self, arg1: int) -> None:
        """
        Brief imperative description of what the method does in one line.

        You can elaborate more in the method docstring in this section, for e.g. explaining
        the formula/algorithm. Every method/function should have a docstring, typehints and include the
        parameters and return as follows:

        :param arg1: description of arg1
        :return: description of return
        """
        # Code blocks go here.
        # Make sure to include comments to explain what the code is doing.
        # No empty lines between code blocks.
        pass


def template_function(arg1: int) -> None:
    """
    Brief imperative description of what the function does in one line.

    You can elaborate more in the function docstring in this section, for e.g. explaining
    the formula/algorithm. Every function should have a docstring, typehints and include the
    parameters and return as follows:

    :param arg1: description of arg1
    :return: description of return
    """
    # Code blocks go here.
    # Make sure to include comments to explain what the code is doing.
    # No empty lines between code blocks.
    pass


# %% [markdown]
# ## The flow should be highlighted using headings in markdown
# ```
# # Level 1
# ## Level 2
# ### Level 3
# ```

# %% [markdown]
# # References
#
# - AutoKeras version 1.1.0 Github Repository: https://github.com/keras-team/autokeras/tree/1.1.0
# - AutoKeras Issue #1554 workaround: https://github.com/keras-team/autokeras/issues/1554
# - HAR volatility model: F. Corsi, "A Simple Approximate Long-Memory Model of Realized Volatility," *Journal of Financial Econometrics*, vol. 7, no. 2, pp. 174–196, 2009, doi: 10.1093/jjfinec/nbp001.
# - Jin, H., Chollet, F., Song, Q., & Hu, X. (2023). AutoKeras: An AutoML Library for Deep Learning. *Journal of Machine Learning Research*, *24*(6), 1–6. https://www.jmlr.org/papers/volume24/20-1355/20-1355.pdf
# - Keras CSV Logger:
#   - https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/CSVLogger
#   - https://keras.io/api/callbacks/csv_logger/
# - Numpy Linear Least Squares Function:  https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
# - Pandas Select Functions:
#   - clip(): https://pandas.pydata.org/docs/reference/api/pandas.Series.clip.html
#   - rolling(): https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.rolling.html
#   - shift(): https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.shift.html
# - Portfolio Optimizer. (2023, September 20). *Range-Based Volatility Estimators: Overview and Examples of Usage*. https://portfoliooptimizer.io/blog/range-based-volatility-estimators-overview-and-examples-of-usage/#garman-klass-volatility-estimator 
# - QLIKE Loss Function: Patton, A. J. (2011). "Volatility forecast comparison using imperfect volatility proxies." *Journal of Econometrics*, 160(1), 246–256. https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf
# - Volatility Loss Functions (MSE vs. QLIKE): Risk Hub, [*Loss Functions for Volatility Forecast Evaluation*](https://riskhub.org/blogs/loss-functions-for-volatility-forecast-evaluation) (Sept. 25, 2026); theoretical foundation in Patton, A. J. (2011), *Journal of Econometrics*, 160(1), 246–256, [PDF](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf).
# - TensorFlow/Keras `Model.fit` (called under the hood by `TimeseriesForecaster.fit`): https://www.geeksforgeeks.org/deep-learning/model-fit-in-tensorflow/
# - YouTube videos:
#   - HAR model explained: https://www.youtube.com/watch?v=9YZfto555Cg&t=23s
#   - Moving averages: https://www.youtube.com/watch?v=Myx83FkrQXY&t=575s
#   - Timing Python Execution: https://www.youtube.com/watch?v=FblABqaKz_U
#
#

# %%
