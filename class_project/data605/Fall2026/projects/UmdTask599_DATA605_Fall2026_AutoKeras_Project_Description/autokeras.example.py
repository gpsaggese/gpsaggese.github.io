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
# An `autokeras_utils.py` function builds a dictionary that contains the following data for each fold:
# - X_train: training data containing the 2 feature columns standardized on the training data only
# - X_val: validation data containing the 2 feature columns standardized on the training data only
# - y_test_raw: test data for *log_GK_variance* that is not standardized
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
# Here, we report the mean and standard deviation across the seeds of the test Root Mean Square Error (RMSE) of the log volatility and of the QLIKE loss for each fold, next to the baselines.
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
# ### Experiment A Results.
#
# Next, we take a closer look at our results. First, for each fold, we report the mean and standard deviation of the test RMSE of the log volatility and of the QLIKE loss across the 5 random seeds (1, 6, 7, 9, and 42), and compare them to the baselines.
#
# Then we create a summary table showing the RMSE of log volatility and QLIKE loss for all 3 folds and all 5 seeds, and compared them to the baselines. 
#
# Finally, we produce time-series prediction plots for each fold comparing AutoKeras predictions and baseline predictions to y_true.
#

# %% [markdown]
# #### Optionally, run the next cell to load the results from Experiment A. Set `print_stats = True` to print summary statistics of the loaded data.

# %%
ak_runs_df, ak_summary_df, ak_preds = utils.load_experimentA_results(print_stats = True)


# %% [markdown]
# #### In the next code cell, we prepare to join the dataframes `baseline_metrics_df` and `ak_summary_df`. Then we use Pandas `join`, with "fold" as the index column. 
#

# %%
# First pivot baseline_metrics_df on "Model" column, indexing on "Fold"
base_df = baseline_metrics_df.pivot(
    index="Fold", # reset index to "Fold"
    columns="Model", # Makes separate columns for persistence, 22-day moving average, & HAR 
    values=["RMSE (log vol)","QLIKE"], # evaluation metrics
)

# Flatten the 2-level MultiIndex headers into single strings
base_df.columns = [f"{model} {metric}" for metric, model in base_df.columns]

# Reorder columns:
base_df = base_df[["Persistence RMSE (log vol)", "22-Day Moving Avg RMSE (log vol)",
                   "HAR Regression RMSE (log vol)", "Persistence QLIKE",
                   "22-Day Moving Avg QLIKE", "HAR Regression QLIKE"]]

# Select AutoKeras RMSE and QLIKE columns, setting "Fold" as index:
ak_cols = ["RMSE_mean", "RMSE_std", "QLIKE_mean", "QLIKE_std"]
ak_foldidx_df = ak_summary_df.set_index("Fold")[ak_cols]

# Rename AutoKeras columns more clearly for comparison:
ak_foldidx_df = ak_foldidx_df.rename(
    columns={
        "RMSE_mean": "AutoKeras RMSE (mean)",
        "RMSE_std": "AutoKeras RMSE (std)",
        "QLIKE_mean": "AutoKeras QLIKE (mean)",
        "QLIKE_std": "AutoKeras QLIKE (std)",
    }
)

# Join ak_foldidx_df side-by-side with base_df on the "Fold" index:
comparison_df = ak_foldidx_df.join(base_df)

# Round to 4-significant figures:
comparison_df = comparison_df.round(4)


# %% [markdown]
# #### Finally, we report the results averaging across all seeds, and compare to the baselines.

# %%
comparison_df

# %% [markdown]
# #### In the next code cell, we prepare to join the dataframes `base_df` (indexed on "fold") with a subset of columns from `ak_runs_df`. Then we use Pandas `join`, with "fold" as the index column.

# %%
# First select applicable columns in ak_runs_df
runs_cols = ["Fold", "Seed", "RMSE (log vol)", "QLIKE"]

# Create dataframe with subset of columns, and rename those columns:
runs_sub_df = ak_runs_df[runs_cols].rename(
    columns={
        "RMSE (log vol)": "AutoKeras RMSE (log vol)",
        "QLIKE": "AutoKeras QLIKE",
    }
)

# Join base_df (indexed by "Fold" onto runs_sub_df using on="Fold"
seed_comparison_df = runs_sub_df.join(base_df, on="Fold")

# Group all RMSE columns together and all QLIKE columns together
ordered_seed_cols = [
    "Fold",
    "Seed",
    "AutoKeras RMSE (log vol)",
    "Persistence RMSE (log vol)",
    "22-Day Moving Avg RMSE (log vol)",
    "HAR Regression RMSE (log vol)",
    "AutoKeras QLIKE",
    "Persistence QLIKE",
    "22-Day Moving Avg QLIKE",
    "HAR Regression QLIKE",
]

seed_comparison_df = seed_comparison_df[ordered_seed_cols]

# Display all 15 rows rounded to 4 decimal places; set_index to fold/seed, so that each fold is listed once, then 5 seeds
seed_comparison_df = seed_comparison_df.round(4).set_index(["Fold","Seed"])


# %% [markdown]
# #### Finally, we report the results for all 3 folds and all 5 seeds, and compare to the baselines.
#

# %%
seed_comparison_df

# %% [markdown]
# #### Summary Comments on results for previous section

# %% [markdown]
# #### In the next cell, we call the function `plot_forecast_comparison` from `autokeras_utils.py` to produce a plot for each fold, which shows predictions on test data for the best model from each fold, compared to the baseline predictions.

# %%
for fold_name, fold_df in ak_preds.items():
    # Identify the lowest-RMSE seed for this fold in expA_ak_runs.csv file
    # Look at 5 rows corresponding to each seed in this fold:
    fold_runs = ak_runs_df[ak_runs_df["Fold"] == fold_name]
    # Choose row with minimum value of RMSE (log vol):
    best_row = fold_runs.loc[fold_runs["RMSE (log vol)"].idxmin()]
    # Read value of seed in that row:
    best_seed = int(best_row["Seed"])
    # Column name in predictions CSV file saved for this fold:
    raw_col = f"AK_trials10_seed{best_seed}"

    # Create display column name for legend:
    legend_label = f"AutoKeras Best Model (Seed {best_seed})"
    plot_df = fold_df[["y_true",raw_col]].rename(columns={raw_col:legend_label})

    safe_fold = fold_name.replace(" ", "_").replace("(", "").replace(")", "")
    # Call function from autokeras_utils.py:
    utils.plot_forecast_comparison(
        preds_df=plot_df,
        pred_cols=[legend_label],
        title=f"Experiment A: {fold_name} Actual vs. Forecast",
        baseline_df=baseline_preds[fold_name],
        plot_baselines=True,
        save_plot=True,
        plot_path=f"plots/ex_ExperimentA_Forecast_{safe_fold}.png",
    )
    
    

# %% [markdown]
# #### Summary Comments on plots for previous section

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
# ### Experiment B Results.
#
# Next, we take a closer look at our results. We produce a table examining the ...
#
# Then we plot the RMSE vs. the search time for max_trials of 5, 10, and 20 on the last fold.
#

# %% [markdown]
# #### Run the next cell to load the results from Experiment B. Set `print_stats = True` to print summary statistics of the loaded data.

# %%
tradeoff_runs_df, tradeoff_summary_df, tradeoff_preds = utils.load_experimentB_results(
    print_stats=True
)


# %% [markdown]
# #### In the next cell, we produce a clean summary table indexed by max_trials

# %%
# Format clean summary table indexed by max_trials:
expB_table_df = tradeoff_summary_df.set_index("max_trials")[[
    "Search_Time_mean_s",
    "Search_Time_std_s",
    "RMSE_mean",
    "RMSE_std",
    "QLIKE_mean",
    "QLIKE_std",
]].rename(
    columns={
        "Search_Time_mean_s":"Search Time Mean (s)",
        "Search_Time_std_s":"Search Time Std (s)",
        "RMSE_maen":"AutoKeras RMSE (mean)",
        "RMSE_std":"AutoKeras RMSE (std)",
        "QLIKE_mean":"AutoKeras QLIKE (mean)",
        "QLIKE_std":"AutoKeras QLIKE (std)",
    }
)

# Display results to 4 decimals:
expB_table_df.round(4)


# %% [markdown]
# #### In the next cell, we call the function `plot_search_budget_tradeoff` from `autokeras_utils.py`, which plots mean RMSE versus search time for all 3 values of max_trials. Error bars show ± 1 standard deviation for both mean RMSE and search time, with data points for all 5 seeds for each value of max_trial plotted in the background with transparency alpha = 0.35.

# %%
har_rmse_f3 = base_df.loc["Fold 3 (2024-2025)", "HAR Regression RMSE (log vol)"]
utils.plot_search_budget_tradeoff(
    tradeoff_runs_df=tradeoff_runs_df,
    tradeoff_summary_df=tradeoff_summary_df,
    har_rmse_baseline=har_rmse_f3,
    save_plot=True,
    plot_path="plots/ex_ExperimentB_RMSEvsSearchTime_MaxTrials5_10_20.png",
)


# %% [markdown]
# #### In the next cell, we call the function `plot_forecast_comparison` from `autokeras_utils.py` to produce a plot showing predictions on test data for the best model for each value of max_trials = 5, 10, and 20, compared to the true values.

# %%
fold3_name = "Fold 3 (2024-2025)"
# Create new dataframe to hold predictions for each max_trial value.
# Start by making the index the "date" column
# tradeoff_preds[5] is loaded from expB_preds_Fold3_trials5.csv
expB_plot_df = pd.DataFrame(index=tradeoff_preds[5].index)
# Column "y_true" originally also from expB_preds_Fold3_trials5.csv 
expB_plot_df["y_true"] = tradeoff_preds[5]["y_true"]

trial_cols = []
for trials in [5, 10, 20]:
    # Filter 15 row table down to the 5 seed rows matching current trial:
    sub_runs = tradeoff_runs_df[tradeoff_runs_df["max_trials"] == trials]
    # Gets row with minimum test RMSE amongst those seeds:
    best_seed = int(sub_runs.loc[sub_runs["RMSE (log vol)"].idxmin(), "Seed"])
    # Column name for best seed in saved prediction CSV:
    raw_col = f"AK_trials{trials}_seed{best_seed}"
    # Rename column for plot legend:
    clean_col = f"AutoKeras max_trials={trials} (Best Seed {best_seed})"
    # Add column to predictions dataframe:
    expB_plot_df[clean_col] = tradeoff_preds[trials][raw_col]
    trial_cols.append(clean_col)

utils.plot_forecast_comparison(
    preds_df=expB_plot_df,
    pred_cols=trial_cols,
    title="Experiment B: Fold 3 (2024-2025) Forecasts Across max_trials = 5, 10, 20",
    baseline_df = baseline_preds[fold3_name],
    plot_baselines=False, # Set to True to overplot baselines
    save_plot=True,
    plot_path="plots/ex_ExperimentB_Forecast_MaxTrials5_10_20.png",
)


# %%

# %%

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
# - Matplotlib annotate: https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.annotate.html
# - Numpy Linear Least Squares Function:  https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
# - Pandas Select Functions:
#   - clip: https://pandas.pydata.org/docs/reference/api/pandas.Series.clip.html
#   - iterrows: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.iterrows.html
#   - join: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.join.html
#   - rolling: https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.rolling.html
#   - pivot: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot.html
#   - shift: https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.shift.html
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
