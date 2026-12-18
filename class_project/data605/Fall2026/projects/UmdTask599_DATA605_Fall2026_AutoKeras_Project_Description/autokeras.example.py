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
# # AutoKeras Example: Volatility Forecasting with a Time-Series Search
#
# This notebook applies the [AutoKeras](https://autokeras.com/) [version 1.1.0](https://github.com/keras-team/autokeras/releases#release-1.1.0) `TimeseriesForecaster` API to predict next-day volatility of the S&P 500. In this application, we first split the data by time, using three expanding walk-forward folds that test on 2020-2021, 2022-2023, and 2024-2025, validate on the last 20% of each training window, and fit the scalers on the training window only. We measure if the search beats standard volatility baseline models, and we analyze trade-offs by comparing root mean square error (RMSE) and search time for `max_trials` of 5, 10, and 20.
#
# ## Contents of this notebook:
#
# - [1. Import Packages, Configure Notebook, and Load Financial Data](#sec-1)
#   - [1.1. Import Packages and Configure Notebook](#sec-1-1)
#   - [1.2. Load Financial Data](#sec-1-2)
# - [2. Prepare Data for `TimeseriesForecaster`](#sec-2)
#   - [2.1. Create feature dataframe `X` and target series `y`](#sec-2-1)
#   - [2.2. Split the data by time to build the fold datasets](#sec-2-2)
#   - [2.3. Define the baselines](#sec-2-3)
# - [3. Search the Forecaster](#sec-3)
#   - [3.1. Experiment A: Evaluate the forecasts](#sec-3-1)
#   - [3.2. Experiment A Results](#sec-3-2)
#   - [3.3. Experiment B: Analyze the trade-offs](#sec-3-3)
#   - [3.4. Experiment B Results](#sec-3-4)
# - [4. Conclusions and Future Work](#sec-4)
# - [References](#ref)

# %% [markdown]
# <a id="sec-1"></a>
# # 1. Import Packages, Configure Notebook, and Load Financial Data
#
# <a id="sec-1-1"></a>
# ## 1.1. Import Packages and Configure Notebook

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

# Core packages installed for project.
import yfinance as yf
import tensorflow as tf
import autokeras as ak

# Import local functions:
import autokeras_utils as utils

# Use this for most notebooks.
import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebook

print("TF: ", tf.__version__, "AK: ", ak.__version__, "YF: ", yf.__version__)

# %%
# Following lines ensure inline plots render properly with installed version of matplotlib
if not hasattr(matplotlib.rcParams, "_get"):
    matplotlib.rcParams._get = matplotlib.rcParams.get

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

# %% [markdown]
# <a id="sec-1-2"></a>
# ## 1.2. Load Financial Data
#
# The `autokeras_utils.py` function `build_volatility_timeseries()` was created to download SPY ETF financial data from 2005-2025, add columns for `Log_return` and `GK_variance`, and save to CSV.
#
# In the next cell, the `autokeras_utils.py` function `load_volatility_timeseries()` loads the data into a Pandas data frame and prints summary statistics. `spy_df.head()` prints the first 5 rows of the data frame.
#

# %%
# Load SPY dataframe from CSV file using function:
spy_df = utils.load_volatility_timeseries()

spy_df.head()

# %% [markdown]
# <a id="sec-2"></a>
# # 2. Prepare Data for `TimeseriesForecaster`
#

# %% [markdown]
# <a id="sec-2-1"></a>
# ## 2.1. Create feature dataframe `X` and target series `y`
#
# Since raw `GK_variance` spans several orders of magnitude, the next cell first creates a new column by taking the log of `GK_variance`. This puts `GK_variance` onto a tighter scale for comparison between market highs and lows. Additionally, the minimum value allowed is `1e-12`, to prevent `inf` or `NaN` values when taking the logarithm.
#

# %%
# Create log_GK_variance column to scale GK_variance on tighter range; clip small values of GK_variance to prevent NaN/infinity values in log 
spy_df["log_GK_variance"] = np.log(spy_df["GK_variance"].clip(lower=1e-12))


# %% [markdown]
# The next cell defines the feature matrix `X` and target variable `y` for the AutoKeras machine learning task. We wish to forecast next day `log_GK_variance` using values of both daily `Log_return` and `log_GK_variance` from previous days.
#

# %%
# Define features X and target variable y:
feature_cols = ["Log_return", "log_GK_variance"]
target_col = "log_GK_variance"

# Split out X and y:
X = spy_df[feature_cols].astype("float64")
y = spy_df[target_col].astype("float64")


# %% [markdown]
# <a id="sec-2-2"></a>
# ## 2.2. Split the data by time to build the fold datasets
#
# In this section, we split the data chronologically and build standardized datasets for three expanding walk-forward folds. The folds are designed to test on 2020-2021, 2022-2023, and 2024-2025 data. 
#
#

# %% [markdown]
#
# We first define the test windows within a Python list, with dictionaries for each fold.

# %%
# Define the 3 expanding walk-forward test windows
folds = [
    {"name": "Fold 1 (2020-2021)", "test_start": "2020-01-01", "test_end": "2021-12-31"},
    {"name": "Fold 2 (2022-2023)", "test_start": "2022-01-01", "test_end": "2023-12-31"},
    {"name": "Fold 3 (2024-2025)", "test_start": "2024-01-01", "test_end": "2025-12-31"},
]


# %% [markdown]
# In the next cell, we use the `autokeras_utils.py` function `build_fold_datasets()` to build standardized train, validation, and test splits for the expanding walk-forward folds.
#
# Validation data is held out as the last 20% of each fold's pre-test window, which can be adjusted using the `val_ratio` parameter (defaulting to `0.20`). The mean and standard deviation scalers are fit strictly on the training split to prevent data leakage.
#
# The function returns a nested dictionary mapping each fold name to its standardized `X` feature matrices and `y` target vectors (`X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`), along with `y_test_raw` (the unscaled test target vector) and `y_mean` and `y_std` (computed on `y_train_raw` to inverse-transform predictions).
#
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
# <a id="sec-2-3"></a>
# ## 2.3. Define the baselines
#
# In this section, we use the function `evaluate_baseline_models()` in `autokeras_utils.py` to create and evaluate the following baselines for each fold dictionary within the `folds` list. In addition to `folds`, `evaluate_baseline_models()` takes as input the `fold_datasets` produced in the previous cell, as well as the full `y` target vector.
#
# - **Persistence**: Naive benchmark assuming tomorrow's volatility is the same as today's.
# - **22-day Moving Average**: Standard rolling-window smoothing estimator over the past 22 days (~1 month) that incorporates recent historical information into tomorrow's volatility estimate.
# - **HAR Regression (Heterogeneous Autoregressive model)**: Corsi's (2009) industry-standard benchmark for volatility, incorporating 1-day, 5-day (~1 week), and 22-day (~1 month) volatility values.
#
# The `evaluate_baseline_models()` function returns a metrics summary DataFrame reporting the root mean square error (RMSE) and QLIKE loss for each baseline model within each walk-forward fold. Additionally, the function returns a dictionary of date-indexed prediction DataFrames per fold.
#

# %%
baseline_metrics_df, baseline_preds = utils.evaluate_baseline_models(folds, fold_datasets, y)

display(baseline_metrics_df)

# Example: inspect Fold 1 predictions DataFrame (ready for plotting or .to_csv())
for fold in folds:
    name = fold["name"]
    display(baseline_preds[name].head())



# %% [markdown]
# <a id="sec-3"></a>
# # 3. Search the Forecaster
#
# In this section, we run and evaluate `TimeseriesForecaster` across two experiments, **Experiment A** (walk-forward forecast accuracy against baselines) and **Experiment B** (search budget vs. accuracy trade-offs), detailed in the subsections below.
#

# %% [markdown]
# <a id="sec-3-1"></a>
# ## 3.1. Experiment A: Evaluate the forecasts
#
# Here, we call the `autokeras_utils.py` function `evaluate_autokeras_folds()`, which fits `TimeseriesForecaster` on the standardized train/validation splits for each fold in `fold_datasets` using the following configuration:
#
# - **Search & training budget:** 5 random seeds (`[1, 6, 7, 9, 42]`), `max_trials = 10`, and `epoch_cap = 20`.
# - **Window & batching defaults:** `lookback = 22` trading days and `batch_size = 11` (evenly dividing `lookback`).
# - **Early stopping (`patience = 4`, `min_delta = 1e-4`, `restore_best_weights = True`):** Stops training early if validation loss does not improve by at least `1e-4` over 4 consecutive epochs, and restores the model weights from the best validation epoch.
# - **Output directory (`time_series_forecaster_ex/`):** Saves KerasTuner trial checkpoints, terminal output logs, training history CSVs, and the exported best Keras model (`.keras`) for each fold and seed.
#
# The function returns a tuple containing two DataFrames and a dictionary:
# 1. **`ak_runs_df`:** One row per `(fold, seed)` combination, with columns for `Fold`, `max_trials`, `Seed`, `RMSE (log vol)`, `QLIKE`, `Search Time (s)`, and `Model Path`.
# 2. **`ak_summary_df`:** One summary row per fold, reporting `max_trials` along with the mean and standard deviation of RMSE, QLIKE, and search time across the 5 seeds.
# 3. **`ak_preds`:** A dictionary mapping each fold name to a date-indexed DataFrame containing `y_true`, the unscaled next-day log-variance predictions for each seed (`AK_trials10_seed*`), and the cross-seed ensemble mean (`AK_trials10_mean`).
#
# In the code cell below, these returned results are immediately saved as CSV files in `time_series_forecaster_ex/` so downstream tables and plots can be reproduced without re-running the search.
#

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
# <a id="sec-3-2"></a>
# ## 3.2. Experiment A Results
#
# Next, we take a closer look at our Experiment A results. First, for each fold, we report the mean and standard deviation of the test RMSE (log volatility) and QLIKE loss across the 5 random seeds (`[1, 6, 7, 9, 42]`), and compare them against the three deterministic baselines.
#
# Then, we build a detailed 15-row summary table showing the test RMSE (log volatility) and QLIKE loss for every `(fold, seed)` combination alongside the corresponding baseline scores.
#
# Finally, we produce time-series forecast comparison plots for each fold comparing AutoKeras predictions and baseline forecasts against `y_true`.
#

# %% [markdown]
# Optionally, run the next cell to load the saved Experiment A CSV results from disk via `utils.load_experimentA_results()` without re-running the search in Section 3.1. Set `print_stats = True` to print the loaded run and summary tables.
#

# %%
ak_runs_df, ak_summary_df, ak_preds = utils.load_experimentA_results(print_stats = True)



# %% [markdown]
# In the next code cell, we pivot `baseline_metrics_df` and index both `baseline_metrics_df` and `ak_summary_df` by `"Fold"`, then join them side-by-side via Pandas `.join()` into `comparison_df` to compare AutoKeras's cross-seed mean and standard deviation against each baseline.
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

# Round to 4 decimal places:
comparison_df = comparison_df.round(4)



# %% [markdown]
# In the next cell, we display `comparison_df`, summarizing the cross-seed mean and standard deviation of AutoKeras's test RMSE and QLIKE alongside the three baseline models for each walk-forward fold.
#
# On Folds 2 (2022–2023) and 3 (2024–2025), AutoKeras's cross-seed mean outperforms Persistence on both RMSE and QLIKE. On Fold 3, AutoKeras outperforms the 22-Day Moving Average on RMSE and QLIKE as well. Across all three folds, HAR Regression achieves the lowest RMSE and lowest QLIKE. On Fold 1 (2020–2021), which includes the March 2020 COVID-19 volatility shock, AutoKeras shows higher cross-seed variance (larger values of standard deviation).
#

# %%
comparison_df


# %% [markdown]
# In the next code cell, we select the per-seed evaluation columns from `ak_runs_df` and join them with `base_df` on `"Fold"` via Pandas `.join()`. We then group the RMSE and QLIKE columns side-by-side, round to 4 decimal places, and index `seed_comparison_df` by `["Fold", "Seed"]` so each fold groups its 5 seed runs cleanly.
#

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
# Next, we display `seed_comparison_df` to report the test RMSE and QLIKE across all 3 folds and all 5 random seeds alongside the three baseline models.
#
# In comparing performance amongst the seeds, we see that individual seeds consistently beat Persistence and frequently outperform 22-Day Moving Average benchmarks (especially evident when comparing QLIKE values), with the best seeds (e.g. seed 9 on Fold 3) approaching HAR Regression. However, the random initialization introduces noticeable run-to-run variability, which is especially evident in Fold 1 results, which include the COVID-19 volatility spike.
#

# %%
seed_comparison_df


# %% [markdown]
# In the next cell, we call the function `plot_forecast_comparison()` from `autokeras_utils.py` to generate a time-series comparison plot for each fold, showing the test-set predictions from that fold's best-performing AutoKeras seed alongside the baseline forecasts and actual log volatility (`y_true`).
#
# In the plots, we see that the AutoKeras best model captures general trends in actual volatility, including moderate short-term spikes. However, the model underpredicts extreme "black swan" volatility shocks, such as the March 2020 COVID-19 spike in Fold 1 and the April 2025 spike in Fold 3.
#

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
# <a id="sec-3-3"></a>
# ## 3.3. Experiment B: Analyze the trade-offs
#
# Here, we evaluate the trade-off between forecast accuracy (RMSE and QLIKE) and search time for `max_trials` of 5, 10, and 20 on the final fold (Fold 3: 2024–2025) only.
#
# We again use 5 random seeds (`[1, 6, 7, 9, 42]`) with an `epoch_cap` of `20`, reusing the Fold 3 results from Experiment A for `max_trials = 10`. In the following code cell, we run the search for `max_trials` of `5` and `20` via `evaluate_autokeras_folds()` in `autokeras_utils.py`.
#
# We combine the Fold 3 results across `max_trials` in `[5, 10, 20]` into `tradeoff_runs_df` (reporting test RMSE, QLIKE, search time, and model path for all 15 `(max_trials, seed)` combinations), and `tradeoff_summary_df` (reporting the cross-seed mean and standard deviation of RMSE, QLIKE, and search time for each `max_trials` budget), and save all Experiment B outputs to disk.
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
# <a id="sec-3-4"></a>
# ## 3.4. Experiment B Results
#
# Next, we take a closer look at our Experiment B results. We first produce a clean DataFrame indexed by `max_trials`, which summarizes the mean and standard deviation across seeds of search time, RMSE, and QLIKE.
#
# To better visualize these results, we use the `autokeras_utils.py` function `plot_search_budget_tradeoff()` to plot RMSE versus search time for values of `max_trials` in `[5, 10, 20]`.
#
# Finally, we use the `autokeras_utils.py` function `plot_forecast_comparison()` to produce a time-series forecast plot comparing AutoKeras predictions for each value of `max_trials` to `y_true`.
#

# %% [markdown]
# Run the next cell to load the saved Experiment B CSV results from disk via `utils.load_experimentB_results()` without re-running the search in Section 3.3. Set `print_stats = True` to print the loaded run and summary tables.
#

# %%
tradeoff_runs_df, tradeoff_summary_df, tradeoff_preds = utils.load_experimentB_results(
    print_stats=True
)


# %% [markdown]
# In the next cell, we produce a clean summary table indexed by `max_trials`.
#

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
        "RMSE_mean":"AutoKeras RMSE (mean)",
        "RMSE_std":"AutoKeras RMSE (std)",
        "QLIKE_mean":"AutoKeras QLIKE (mean)",
        "QLIKE_std":"AutoKeras QLIKE (std)",
    }
)

# Display results to 4 decimals:
expB_table_df.round(4)



# %% [markdown]
# In the next cell, we call the function `plot_search_budget_tradeoff()` from `autokeras_utils.py`, which plots mean RMSE versus search time for all 3 values of `max_trials`. Error bars show ± 1 standard deviation for both mean RMSE and search time, with data points for all 5 seeds for each value of `max_trials` plotted in the background with transparency alpha = 0.35.
#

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
# We note the following features evident from the table and plot:
#
# - Mean forecast accuracy yields **worse results** as `max_trials` increases: RMSE increases from `0.9070` for 5 trials to `0.9328` for 20 trials, and QLIKE increases from `0.5420` for 5 trials to `0.5676` for 20 trials.
# - Mean search time scales roughly linearly with `max_trials`, while the horizontal error bars widen with larger trial budgets. This spread likely reflects variation in the number of training epochs completed per trial (due to early stopping) as well as differences in sampled architecture complexity.
# - Cross-seed standard deviation in RMSE narrows substantially with larger values of `max_trials` (dropping from `0.0385` at 5 trials to `0.0061` at 20 trials), yielding more consistent results across runs.
# - The individual seed points (`alpha = 0.35`) show why `max_trials = 5` and `10` have wider error bars: a few seeds achieve notably lower test RMSE (`~0.863–0.880`), whereas all 5 seeds at `max_trials = 20` cluster tightly around `~0.933`.
# - None of the AutoKeras configurations beat the Fold 3 HAR Regression baseline RMSE (`0.8181`).
#
# Why do the RMSE results worsen with a higher number of `max_trials`?
#
# - Early stopping prevents overtraining **within** an individual ***trial*** by halting training based on that trial's validation loss and restoring its best weights.
# - However, when comparing **across** many candidate models (when `max_trials` is set to a higher value), AutoKeras selects the architecture with the lowest validation loss. Searching over more candidates increases the chance of picking an architecture that overfits to the specific validation window rather than generalizing to the unseen test set.
#
#

# %% [markdown]
# In the next cell, we call the function `plot_forecast_comparison()` from `autokeras_utils.py` to produce a plot showing predictions on test data for the best-performing seed (`Seed 9`) for each value of `max_trials` in `[5, 10, 20]` compared to the true values.
#
# The plot shows that AutoKeras's forecast trajectories are nearly indistinguishable across all three `max_trials` budgets and match Experiment A's behavior across folds: the models track general trends and moderate short-term fluctuations in actual volatility, but consistently underpredict the sharp April 2025 tariff-driven volatility spike.
#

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


# %% [markdown]
# <a id="sec-4"></a>
# # 4. Conclusions and Future Work
#
# **Conclusions:**
#
# - Our comparison of RMSE versus runtime in Experiment B shows that moderate search budgets (`max_trials = 5` or `10`) offer a better accuracy-to-runtime balance than `max_trials = 20`, which roughly doubles or triples runtime while converging on a slightly higher test RMSE due to validation overfitting during architecture search.
# - The Experiment B visualization of AutoKeras's forecast trajectories across all three `max_trials` budgets shows the same general predictive performance observed in Experiment A across all 3 folds. The models track broader trends and moderate short-term fluctuations in actual volatility, but consistently underpredict sharp volatility spikes.
#
# **Future Work:**
#
# Experiment B results indicated that searching over more candidates increases the chance of picking an architecture that overfits to the specific validation window rather than generalizing to the unseen test set. Future work could address this limitation through the following steps:
#
# - Compare each candidate trial's validation loss against its out-of-sample RMSE and QLIKE to directly measure architecture-selection overfitting across `max_trials`.
# - Evaluate training AutoKeras with a custom QLIKE loss function, leveraging Patton's (2011) result that QLIKE is one of the few robust loss functions for volatility forecasting.
# - Explore using ensemble methods, where multiple architectures are combined to yield better results.
#
#

# %% [markdown]
# <a id="ref"></a>
# # References
#
# - AutoKeras version 1.1.0 GitHub Repository: https://github.com/keras-team/autokeras/tree/1.1.0
# - AutoKeras Issue #1554 workaround: https://github.com/keras-team/autokeras/issues/1554
# - HAR volatility model: F. Corsi, "A Simple Approximate Long-Memory Model of Realized Volatility," *Journal of Financial Econometrics*, vol. 7, no. 2, pp. 174–196, 2009, doi: 10.1093/jjfinec/nbp001.
# - Jin, H., Chollet, F., Song, Q., & Hu, X. (2023). AutoKeras: An AutoML Library for Deep Learning. *Journal of Machine Learning Research*, *24*(6), 1–6. https://www.jmlr.org/papers/volume24/20-1355/20-1355.pdf
# - Keras CSV Logger:
#   - https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/CSVLogger
#   - https://keras.io/api/callbacks/csv_logger/
# - Matplotlib annotate: https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.annotate.html
# - NumPy Linear Least Squares Function: https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
# - Pandas Select Functions:
#   - clip: https://pandas.pydata.org/docs/reference/api/pandas.Series.clip.html
#   - iterrows: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.iterrows.html
#   - join: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.join.html
#   - rolling: https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.rolling.html
#   - pivot: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot.html
#   - shift: https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.shift.html
# - Portfolio Optimizer. (2023, September 20). *Range-Based Volatility Estimators: Overview and Examples of Usage*. https://portfoliooptimizer.io/blog/range-based-volatility-estimators-overview-and-examples-of-usage/#garman-klass-volatility-estimator
# - QLIKE Loss Function & Volatility Forecast Evaluation:
#   - Patton, A. J. (2011). "Volatility forecast comparison using imperfect volatility proxies." *Journal of Econometrics*, 160(1), 246–256. https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf
#   - Risk Hub. (2026, September 25). *Loss Functions for Volatility Forecast Evaluation*. https://riskhub.org/blogs/loss-functions-for-volatility-forecast-evaluation
# - TensorFlow/Keras `Model.fit` (called under the hood by `TimeseriesForecaster.fit`): https://www.geeksforgeeks.org/deep-learning/model-fit-in-tensorflow/
# - YouTube videos:
#   - HAR model explained: https://www.youtube.com/watch?v=9YZfto555Cg&t=23s
#   - Moving averages: https://www.youtube.com/watch?v=Myx83FkrQXY&t=575s
#   - Timing Python Execution: https://www.youtube.com/watch?v=FblABqaKz_U
#
#

# %%
