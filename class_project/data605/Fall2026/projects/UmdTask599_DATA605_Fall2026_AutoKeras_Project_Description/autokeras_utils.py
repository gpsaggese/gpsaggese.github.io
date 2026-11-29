"""
template_utils.py

This file contains utility functions that support the tutorial notebooks.

- Notebooks should call these functions instead of writing raw logic inline.
- This helps keep the notebooks clean, modular, and easier to debug.
- Students should implement functions here for data preprocessing,
  model setup, evaluation, or any reusable logic.

Import as:

import class_project.project_template.template_utils as utils
"""

import logging
import os
import sys
import time

from typing import Any, Optional, Tuple

import ipywidgets
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import scipy.stats
import yfinance as yf
import tensorflow as tf
import autokeras as ak

from IPython.display import clear_output, display

import helpers.hnotebook as hnotebo
import helpers.htutorial as htutori


_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    global _LOG
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)

# #############################################################################
# Function: download SPY data, compute volatility estimators, save to CSV
# #############################################################################

def build_volatility_timeseries(csv_path="data/spy_volatility_timeseries_2005_2025.csv"):
    """ Function performs the following tasks:
        - Downloads 2005-2025 SPY Open, High, Low, Close data as Pandas dataframe using yfinance
        - Computes Daily Log Return and adds corresponding column to dataframe
        - Computes Garman-Klass Variance Volatility estimator and adds column to dataframe
        - Creates "data" directory if it doesn't already exist
        - Saves file to default csv_path indicated
        Website References for this function (in order used):
        - makedirs: https://docs.python.org/3/library/os.html
        - yfinance download: 
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html#yfinance.download
        - Daily Log Return: https://365financialanalyst.com/knowledge-hub/corporate-finance/log-return/
        - Pandas .shift(): https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.shift.html
        - Garman-Klass variance equation: 
          https://portfoliooptimizer.io/blog/range-based-volatility-estimators-overview-and-examples-of-usage/#garman-klass-volatility-estimator

        
    """
    # Create target directory if it doesn't already exist
    parent_dir = os.path.dirname(csv_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    # Download 2005-2025 daily prices of SPY ETF; start set to 2004-12-31 so January has prior close date:
    raw_df = yf.download("SPY", 
                         start = "2004-12-31", 
                         end = "2026-01-01", 
                         auto_adjust=True, 
                         multi_level_index=False)

    # Copy open, high, low, and close values required for analysis:
    spy_df = raw_df[['Open', 'High', 'Low', 'Close']].copy()

    # Compute Daily Log Return and add as dataframe column
    spy_df['Log_return'] = np.log(spy_df['Close'] / spy_df['Close'].shift(1))

    # Compute Garman-Klass (GK) daily variance estimator and add as dataframe column
    ln_hl = np.log(spy_df['High'] / spy_df['Low'])
    ln_co = np.log(spy_df['Close'] / spy_df['Open'])
    spy_df['GK_variance'] = 0.5 * (ln_hl ** 2) - (2 * np.log(2) - 1) * (ln_co ** 2)

    # Drop initial 2004-12-31 row, where Log_return is NaN due the shift(1).
    spy_df = spy_df.dropna()

    # Save to CSV file in data_dir, and print summary statistics.
    spy_df.to_csv(csv_path)

    print(f"Saved {spy_df.shape[0]} rows and {spy_df.shape[1]} columns to: {csv_path}.\n") 
    print("\nSummary Statistics:")
    print(spy_df.describe())

    return spy_df

# #############################################################################
# Function: Load volatility timeseries data from CSV & print summary statistics.
# #############################################################################

def load_volatility_timeseries(csv_path="data/spy_volatility_timeseries_2005_2025.csv"):
    """ Loads 2005-2025 SPY volatility timeseries data and prints summary statistics.
    """
    # Check to ensure file exists at path.
    if not os.path.exists(csv_path): 
        raise FileNotFoundError(f"File not found: {csv_path}.") 
    
    spy_df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
    
    print(f"Loaded {spy_df.shape[0]} rows and {spy_df.shape[1]} columns from: {csv_path}.") 
    print("\nSummary Statistics:")
    print(spy_df.describe())

    return spy_df

# #############################################################################
# Function: Read CSVLogger history; plot training/validation loss over epochs
# #############################################################################

def plot_train_val_loss(csv_path,num_epoch,test_mse=None,title="Loss over Epochs",save_plot=False,save_filename=None):
    """Read CSV logger epoch history and plot training & validation loss over epochs."""
    hist_df = pd.read_csv(csv_path).tail(num_epoch).reset_index(drop=True)
    epochs = hist_df["epoch"]+1 # List of epochs
    
    plt.figure(figsize=(8,5.5))
    plt.plot(epochs,hist_df["loss"],marker='o',label="Training MSE",color='darkviolet')
    plt.plot(epochs,hist_df["val_loss"],marker='s',label="Validation MSE",color='darkgreen')
    if test_mse is not None:
        plt.axhline(
            test_mse,
            color = 'darkgoldenrod',
            linestyle = '--',
            linewidth = 3,
            label=f"Test MSE: {test_mse:.4f}",
        )
    plt.xlabel("Epoch",fontweight='bold',fontsize=14)
    plt.ylabel("Mean Squared Error \n[Target: Log(Garman-Klass variance)]",fontweight='bold',fontsize=14)
    plt.title(title,fontweight='bold',fontsize=14)
    plt.xticks(epochs)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_plot and save_filename:
        parent_dir = os.path.dirname(save_filename)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        plt.savefig(save_filename,dpi=300)
    plt.show()

# #############################################################################
# Function: Compute Root Mean Squared Error (RMSE) between true/predicted values.
# #############################################################################

def compute_rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """
    Compute the Root Mean Squared Error (RMSE) between true and predicted values.

    Calculates sqrt(mean((y_true - y_pred)^2)) in original units of the target.

    :param y_true: ground-truth target values
    :param y_pred: predicted target values
    :return: scalar RMSE value
    """
    # Compute element-wise squared forecast errors.
    squared_errors = (np.asarray(y_true) - np.asarray(y_pred)) ** 2
    # Return the square root of the mean squared error as a Python float.
    return float(np.sqrt(np.mean(squared_errors)))

# #############################################################################
# Function: Compute the QLIKE loss when inputs are log-variances.
# #############################################################################

def compute_qlike(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """
    Compute the QLIKE loss when inputs are log-variances.

    Converts log-variance inputs to variance ratios via exp(y_true - y_pred) and 
    evaluates Patton's (2011) normalized QLIKE formula: mean(ratio - log(ratio) - 1).

    :param y_true: ground-truth log-variance values
    :param y_pred: predicted log-variance values
    :return: scalar QLIKE loss value
    """
    # Compute the log-variance forecast error (log(sigma^2/h)).
    diff = np.asarray(y_true) - np.asarray(y_pred)
    # Return the mean normalized QLIKE loss as a Python float.
    return float(np.mean(np.exp(diff) - diff - 1.0))

# #############################################################################
# Function: Build train/validation/test splits for expanding walk-forward folds  
# #############################################################################

def build_fold_datasets(
    folds: list[dict[str,str]],
    X: pd.DataFrame,
    y: pd.Series,
    val_ratio: float = 0.20,
) -> dict[str, dict[str, pd.DataFrame | pd.Series | float]]:
    """
    Build standardized train, validation, and test splits for expanding walk-forward folds.

    Splits pre-test history chronologically into training and validation windows,
    fits mean and standard deviation scalers on training window only, and returns
    a nested dictionary of scaled and unscaled splits per fold.

    :param folds: list of fold dicts with 'name', 'test_start', and 'test_end' keys
    :param X: 2D feature matrix indexed by date
    :param y: 1D target series indexed by date
    :param val_ratio: fraction of the pre-test window held out for validation
    :return: dictionary mapping fold names to dictionaries of split datasets and scalers
    """
    # Initialize dictionary for all folds.
    fold_datasets = {}
    for fold in folds:
        name = fold["name"]
        t_start = fold["test_start"]
        t_end = fold["test_end"]
        # Create boolean masks for pre-test history and the fold's test window.
        pre_test_mask = X.index < t_start
        test_mask = (X.index >= t_start) & (X.index <= t_end)
        X_pre, y_pre = X.loc[pre_test_mask], y.loc[pre_test_mask]
        X_test_raw, y_test_raw = X.loc[test_mask], y.loc[test_mask]
        # Hold out the final val_ratio of the pre-test window for validation
        val_split_idx = int(len(X_pre) * (1.0 - val_ratio))
        X_train_raw, y_train_raw = X_pre.iloc[:val_split_idx], y_pre.iloc[:val_split_idx]
        X_val_raw, y_val_raw = X_pre.iloc[val_split_idx:], y_pre.iloc[val_split_idx:]
        # Fit scalers (mean & population std) on training window only.
        X_mean = X_train_raw.mean()
        X_std = X_train_raw.std(ddof=0)
        y_mean = float(y_train_raw.mean())
        y_std = float(y_train_raw.std(ddof=0)) 
        # Standardize train, val, and test feature matrices and target values.
        X_train = (X_train_raw - X_mean) / X_std
        X_val = (X_val_raw - X_mean) / X_std
        X_test = (X_test_raw - X_mean) / X_std
        y_train = (y_train_raw - y_mean) / y_std
        y_val = (y_val_raw - y_mean) / y_std
        y_test = (y_test_raw - y_mean) / y_std
        # Store scaled & raw splits (plus y_mean/y_std to inverse-transform AutoKeras predictions)
        fold_datasets[name] = {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "y_test_raw": y_test_raw,
            "y_mean": y_mean,
            "y_std": y_std,
        }
    return fold_datasets

# #############################################################################
# Function: Evaluate Persistence, 22-Day Moving Avg, and HAR baseline models  
# #############################################################################

def evaluate_baseline_models(
    folds: list[dict[str, str]],
    fold_datasets: dict[str, dict[str, pd.DataFrame | pd.Series | float]],
    y: pd.Series,
    lookback: int = 22,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Evaluate Persistence, 22-Day Moving Average, and HAR baselines across folds.

    Constructs daily, weekly, and monthly log-variance predictors from past data, 
    fits OLS HAR regression strictly on pre-test target dates per fold, and
    returns both summary metrics and date-indexed forecast DataFrames per fold.

    :param folds: list of fold dicts with 'name', 'test_start', and 'test_end' keys
    :param fold_datasets: dictionary of fold splits produced by build_fold_datasets
    :param y: full 1D log-variance target series indexed by date
    :param lookback: number of initial test days skipped to match sliding-window models
    :return: tuple of (metrics summary DataFrame, dict of dat-indexed prediction 
             DataFrames per fold)
    """
    baseline_rows = []
    baseline_preds = {}
    # Copy entire y vector to construct HAR predictors and next-day target.
    y_full = y.copy()
    # Create DataFrame with next-day target (t+1) and daily/weekly/monthly predictors (<= t).
    har_df = pd.DataFrame({
        "y_next": y_full.shift(-1),                  # Target: tomorrow's log-variance (t+1)
        "d": y_full,                                 # Daily log-variance (t)
        "w": y_full.rolling(window=5).mean(),        # Weekly 5-day mean (t-4 .. t)
        "m": y_full.rolling(window=22).mean(),       # Monthly 22-day mean (t-21 .. t)
    })
    # Shift index by +1 trading day so each row is indexed by the forecast target date (t+1)
    har_df["target_date"] = har_df.index.to_series().shift(-1)
    har_df = har_df.dropna().set_index("target_date")
    # Fold-dependent: evaluate baselines on unscaled log_GK_variance per expanding walk-forward fold
    for fold in folds:
        name = fold["name"]
        t_start = fold["test_start"]
        y_test_raw = fold_datasets[name]["y_test_raw"]
        # Align evaluation dates with AutoKeras sliding-window test targets: 
        eval_dates = y_test_raw.index[lookback:]
        y_true_eval = y_test_raw.loc[eval_dates].values
        # Fit HAR ordinary least squares regression strictly on pre-test target dates (< t_start):
        har_train = har_df.loc[har_df.index < t_start]
        har_test = har_df.loc[eval_dates]
        # Create coefficient matrix X_har_train in form required by np.linalg.lstsq:
        X_har_train = np.column_stack([np.ones(len(har_train)), har_train[["d", "w", "m"]].values])
        y_har_train = har_train["y_next"].values
        # Solve for linear least squares regression coefficients beta via np.linalg.lstsq:
        beta_har, _, _, _ = np.linalg.lstsq(X_har_train, y_har_train, rcond=None)
        # Create matrix X_har_test in form required to apply regression model:
        X_har_test = np.column_stack([np.ones(len(har_test)), har_test[["d", "w", "m"]].values])
        # Multiply returned regression coeff to test data; get HAR next-day log-variance predictions:
        y_pred_har = np.matmul(X_har_test, beta_har)
        # Persistence (yesterday's log volatility) & 22-day Moving Average on exact same target dates
        y_pred_pers = har_test["d"].values
        y_pred_ma22 = har_test["m"].values
        # Store date-indexed predictions for plotting and CSV export.
        baseline_preds[name] = pd.DataFrame(
            {"y_true": y_true_eval,
             "Persistence": y_pred_pers,
             "22-Day Moving Avg": y_pred_ma22,
             "HAR Regression": y_pred_har,
            },
            index=eval_dates,
        )     
        # Record test RMSE and QLIKE for all three baselines 
        for model_name, y_pred in [
            ("Persistence", y_pred_pers),
            ("22-Day Moving Avg", y_pred_ma22),
            ("HAR Regression", y_pred_har),
        ]:
            baseline_rows.append({
                "Fold": name,
                "Model": model_name,
                "RMSE (log vol)": compute_rmse(y_true_eval, y_pred),
                "QLIKE": compute_qlike(y_true_eval, y_pred),
            })
    return pd.DataFrame(baseline_rows), baseline_preds  

# #############################################################################
# Function: Train and evaluate AutoKeras TimeseriesForecaster across folds/seeds.
# #############################################################################

def evaluate_autokeras_folds(
    folds: list[dict[str, str]],
    fold_datasets: dict[str, dict[str, pd.DataFrame | pd.Series | float]],
    seeds: list[int],
    max_trials: int = 10,
    epoch_cap: int = 20,
    lookback: int = 22,
    batch_size: int = 11,
    project_dir: str = "time_series_forecaster_ex",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Train and evaluate AutoKeras TimeseriesForecaster across folds and random seeds.

    Fits TimeseriesForecaster on standardized train/validation splits with early 
    stopping, exports the best Keras model, generates unscaled next-day 
    log-variance test forecasts, and computes RMSE, QLIKE, and search runtime.

    :param folds: list of fold dicts with 'name', 'test_start', and 'test_end' keys
    :param fold_datasets: dictionary of fold splits produced by build_fold_datasets
    :param seeds: list of integer random seeds for repeated runs
    :param max_trials: maximum number of candidate architectures per search
    :param epoch_cap: maximum training epochs per trial
    :param lookback: number of past trading days in each input window
    :param batch_size: mini-batch size dividing lookback evenly
    :param project_dir: output directory for AutoKeras search artifacts and logs
    :return: tuple of (per-seed runs DataFrame, per-fold summary DataFrame, 
              dict of date-indexed forecast DataFrames per fold)
    """
    os.makedirs(project_dir, exist_ok=True)
    run_rows = []
    ak_preds = {}
    for fold in folds:
        name = fold["name"]
        fold_data = fold_datasets[name]
        X_train, y_train = fold_data["X_train"], fold_data["y_train"]
        X_val, y_val = fold_data["X_val"], fold_data["y_val"]
        X_test = fold_data["X_test"]
        y_test_raw = fold_data["y_test_raw"]
        y_mean, y_std = float(fold_data["y_mean"]), float(fold_data["y_std"])
        # Align evalutaion dates and ground-truth log-variance after lookback window.
        eval_dates = y_test_raw.index[lookback:]
        y_true_eval = y_test_raw.loc[eval_dates].values
        # Pre-build 22-day sliding windows across X_test once per fold.
        X_test_windows = np.array([
            X_test.values[i - lookback + 1 : i + 1]
            for i in range(lookback - 1, len(X_test))
		])
        fold_pred_dict = {"y_true": y_true_eval}
        # The following will be used as part of "run_tag"
        safe_fold = name.replace(" ", "_").replace("(", "").replace(")", "")
        for seed in seeds:
            run_tag = f"{safe_fold}_trials{max_trials}_seed{seed}"
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            with TeeOutput(f"{project_dir}/{run_tag}_output.txt"):
                csv_path = f"{project_dir}/{run_tag}_history.csv"
                csv_logger = tf.keras.callbacks.CSVLogger(csv_path, append=False)
                early_stop = tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=4,
                    min_delta=1e-4,
                    restore_best_weights=True,
                )
                forecaster = ak.TimeseriesForecaster(
                    lookback=lookback,
                    predict_from=1,
                    predict_until=1,
                    max_trials=max_trials,
                    directory=project_dir,
                    project_name=run_tag,
                    overwrite=True,
                    seed=seed,
                )
                # Measure wall-clock architecture search and training duration in seconds.
                start_time = time.perf_counter()
                forecaster.fit(
                    x=X_train,
                    y=y_train,
                    validation_data=(X_val, y_val),
                    epochs=epoch_cap,
                    batch_size=batch_size,
                    callbacks=[csv_logger, early_stop],
                )
                search_time_sec = time.perf_counter() - start_time
                # Export the best Keras model found during the search.
                best_model = forecaster.export_model()
                export_path = f"{project_dir}/{run_tag}_best_model.keras"
                best_model.save(export_path)
                # Predict next-day scaled volatility and inverse-transform to log-variance.
                y_pred_scaled = best_model.predict(X_test_windows[:-1],verbose=0).ravel()
                y_pred_log_var = y_pred_scaled * y_std + y_mean
                rmse = compute_rmse(y_true_eval, y_pred_log_var)
                qlike = compute_qlike(y_true_eval, y_pred_log_var)
                print(
                    f"{run_tag} | Time: {search_time_sec:.1f}s | "
                    f"Test RMSE: {rmse:.6f} | Test QLIKE: {qlike:.6f}"
                )
                fold_pred_dict[f"AK_trials{max_trials}_seed{seed}"] = y_pred_log_var
                run_rows.append({
                    "Fold":name,
                    "max_trials": max_trials,
                    "Seed":seed,
                    "RMSE (log vol)":rmse,
                    "QLIKE":qlike,
                    "Search Time (s)":search_time_sec,
                    "Model Path":export_path,
                })
        # Store date-indexed seed predictions and cross-seed ensemble mean for this fold.
        pred_df = pd.DataFrame(fold_pred_dict, index=eval_dates)
        seed_cols = [f"AK_trials{max_trials}_seed{s}" for s in seeds]
        pred_df[f"AK_trials{max_trials}_mean"] = pred_df[seed_cols].mean(axis=1)
        ak_preds[name] = pred_df
    runs_df = pd.DataFrame(run_rows)
    # Aggregate mean and sample standard deviation across seeds per fold.
    summary_df = (
        runs_df.groupby(["Fold", "max_trials"], sort=False)
        .agg(
            RMSE_mean=("RMSE (log vol)", "mean"),
            RMSE_std=("RMSE (log vol)", "std"),
            QLIKE_mean=("QLIKE", "mean"),
            QLIKE_std=("QLIKE", "std"),
            Search_Time_mean_s=("Search Time (s)", "mean"),
            Search_Time_std_s=("Search Time (s)", "std"),
        )
        .reset_index()
    )
    return runs_df, summary_df, ak_preds
    

# #############################################################################
# Class to allow saving Jupyter notebook output to file while displaying in notebook
# This code was created by Google AI 
# #############################################################################

class TeeOutput:
    """Write stdout to both the notebook display and a log file simultaneously."""

    def __init__(self, filepath):
        self.filepath = filepath
        self.terminal = sys.stdout
        self.log = None

    def __enter__(self):
        self.terminal = sys.stdout
        self.log = open(self.filepath, "w")
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self.terminal
        if self.log is not None:
            self.log.close()

    def write(self, message):
        self.terminal.write(message)
        if self.log is not None:
            self.log.write(message)

    def flush(self):
        self.terminal.flush()
        if self.log is not None:
            self.log.flush()



# #############################################################################
# Cell 1: Interactive Distribution Explorer with Plot Type Selection
# #############################################################################


# def cell1_interactive_distribution_explorer(
#     *,
#     figsize: Optional[Tuple[float, float]] = None,
# ) -> None:
#     """
#     Create interactive widget to explore Beta and Normal distributions.
# 
#     Demonstrates:
#     - Slider widgets for continuous parameters via build_widget_control()
#     - Dropdown for selecting distribution type
#     - Real-time plot updates using observe() callbacks
#     - Multiple synchronized plots (1x3 layout)
# 
#     :param figsize: Optional figure size (width, height). Defaults to
#         plt.rcParams["figure.figsize"]
#     """


# #############################################################################
# Cell 2: Interactive Sampling Visualization
# #############################################################################


# def cell2_interactive_sample_generator(
#     *,
#     figsize: Optional[Tuple[float, float]] = None,
# ) -> None:
#     """
#     Create interactive widget to generate and visualize random samples.
# 
#     Demonstrates:
#     - Multiple linked slider widgets via build_widget_control()
#     - Logarithmic scale slider for sample count via build_log_widget_control()
#     - Histogram visualization with theoretical overlay
#     - Sample statistics display
# 
#     :param figsize: Optional figure size (width, height). Defaults to
#         plt.rcParams["figure.figsize"]
#     """
