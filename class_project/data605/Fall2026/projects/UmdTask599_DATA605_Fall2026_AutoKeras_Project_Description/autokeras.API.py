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
# # AutoKeras API Notebook (Tool Demo)
#
# This notebook demonstrates basic functionality of the [AutoKeras](https://autokeras.com/) [version 1.1.0](https://github.com/keras-team/autokeras/releases#release-1.1.0) `TimeseriesForecaster` API to predict next-day volatility of the S&P 500.
#
# ## Contents of this notebook:
#
# - [1. Import Packages, Configure Notebook, and Load Financial Data](#sec-1)
#   - [1.1. Import Packages and Configure Notebook](#sec-1-1)
#   - [1.2. Load Financial Data](#sec-1-2)
# - [2. Prepare Data for `TimeseriesForecaster`](#sec-2)
# - [3. Run AutoKeras `TimeseriesForecaster`](#sec-3)
# - [4. Examine Results of AutoKeras `TimeseriesForecaster` Search](#sec-4)
#   - [4.1. Validation and Test Mean-Squared Error (MSE) across seeds](#sec-4-1)
#   - [4.2. Training and Validation Loss across Epochs](#sec-4-2)
#   - [4.3. Test Set Actual versus Predicted Volatility for Best Seed](#sec-4-3)
# - [References](#ref)
#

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
# In the next cell, the `autokeras_utils.py` function `load_volatility_timeseries()` loads the saved data into a Pandas data frame and prints summary statistics. `spy_df.head()` prints the first 5 rows of the data frame.
#

# %%
# Load SPY dataframe from CSV file using function:
spy_df = utils.load_volatility_timeseries()

spy_df.head()

# %% [markdown]
# <a id="sec-2"></a>
# # 2. Prepare Data for `TimeseriesForecaster`
#
# Since raw GK_variance spans several orders of magnitude, the next cell first creates a new column by taking the log of GK_variance. This puts GK_variance onto a tighter scale for comparison between market highs and lows. Additionally, the minimum value allowed is 1e-12, to prevent `inf` or `NaN` values when taking the logarithm.

# %%
# Create log_GK_variance column to scale GK_variance on tighter range; clip small values of GK_variance to prevent NaN/infinity values in log 
spy_df["log_GK_variance"] = np.log(spy_df["GK_variance"].clip(lower=1e-12))


# %% [markdown]
# The next cell defines the feature matrix `X` and target variable `y` for the `AutoKeras` machine learning task. We wish to forecast next day log_GK_variance using values of both daily Log_return and log_GK_variance from previous days.
#
# For this demonstration notebook, `X` and `y` are then split chronologically into train/validation/test percentages of 70% / 15% / 15%.

# %%
# Define features X and target variable y:
feature_cols = ["Log_return", "log_GK_variance"]
target_col = "log_GK_variance"

# Split out X and y:
X = spy_df[feature_cols].astype("float64")
y = spy_df[target_col].astype("float64")

# Define chronological train/validation/test split to be 70% / 15% / 15%:
n = spy_df.shape[0]
train_end = int(n * 0.7)
val_end = int(n * 0.85)

# Define train, validation, test datasets:
x_train, y_train = X[:train_end], y[:train_end]
x_val, y_val = X[train_end:val_end], y[train_end:val_end]
x_test, y_test = X[val_end:], y[val_end:]

print(x_train.shape)  # (3698, 2)
print(y_train.shape)  # (3698,)
print(x_val.shape)  # (792, 2)
print(y_val.shape)  # (792,)
print(x_test.shape)  # (793, 2)
print(y_test.shape)  # (793,)


# %% [markdown]
# <a id="sec-3"></a>
# # 3. Run AutoKeras `TimeseriesForecaster`
#
# The next cell demonstrates `TimeseriesForecaster` to search for and fit a forecasting model using the following specifications:
#
# - **Lookback of 22 days (~1 trading month):** Past `X` values over a 22-day sliding window are used to forecast next-day volatility.
# - **`batch_size = 11`:** Chosen so `lookback` (`22`) is evenly divisible by `batch_size`, avoiding a known shape-mismatch crash in AutoKeras.
# - **Fixed `max_trials = 2`:** Number of candidate neural network architectures evaluated per seed.
# - **`epoch_cap = 5`:** Maximum number of training epochs per candidate trial.
# - **Five random seeds (`[1, 6, 7, 9, 42]`):** Evaluates search stability across five independent runs.
# - **Output directory (`time_series_forecaster_api/`):** Saves AutoKeras trial artifacts, terminal logs, and training history CSVs for each seed.
#
# After each seed finishes searching, the model is evaluated on the validation and test sets using mean squared error (MSE), and the best Keras model for that seed is exported (`forecaster.export_model()`). Once all five seeds complete, the single best overall model across seeds (lowest validation MSE) is exported as best_overall_model for downstream inspection. Additionally, the validation and test MSEs for each seed are recorded in `results` for downstream summary and plotting.
#

# %%
# Search through 5 random seeds in a loop; save best model for each seed.

lookback = 22
batch_size = 11 # Divides lookback=22 evenly, matching Issue #1554 workaround
trial_max = 2
epoch_cap = 5
seeds = [1,6,7,9,42]
best_val_mse = float("inf")
best_forecaster = None
best_seed = None
results = []
project_dir = "time_series_forecaster_api"
os.makedirs(project_dir, exist_ok=True)

for seed in seeds:
    tf.keras.backend.clear_session() 
    with utils.TeeOutput(f"{project_dir}/seed_{seed}_output.txt"): 
        csv_path = f"{project_dir}/seed_{seed}_history.csv"
        csv_logger = tf.keras.callbacks.CSVLogger(csv_path, append=False)

        # Initialize the TimeseriesForecaster:
        forecaster = ak.TimeseriesForecaster(
            lookback=lookback,
            predict_from=1,
            predict_until=1,
            max_trials=trial_max,
            directory=project_dir,
            project_name=f"seed_{seed}",
            overwrite=True,
            seed=seed,
        )
    
        # Search and train using Epoch cap and explicitly defined validation data:
        forecaster.fit(
            x=x_train,
            y=y_train,
            validation_data=(x_val,y_val),
            epochs=epoch_cap,
            batch_size=batch_size,
            callbacks=[csv_logger],
        )
    
        # Evaluate on validation data; returns [loss, mean_squared_error]:
        val_loss, val_mse = forecaster.evaluate(x_val, y_val, batch_size=batch_size, verbose=0)
    
        # Evaluate on test data; returns [loss, mean_squared_error]:
        test_loss, test_mse = forecaster.evaluate(x_test, y_test, batch_size=batch_size, verbose=0)
        
        # Output validation and test results:
        results.append({"seed": seed, "val_mse": val_mse, "test_mse": test_mse})
        print(f"Seed {seed} | Val MSE: {val_mse:.6f} | Test MSE: {test_mse:.6f}")
    
        # Check to see if this is best overall model; if so, save
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_forecaster = forecaster
            best_seed = seed
            best_test_mse = test_mse
            best_csv_path = csv_path
    
        # Export best keras model for this seed:
        best_model = forecaster.export_model()
        best_model.summary()

# Export best overall model:
print(f"\nBest seed: {best_seed} (Val MSE: {best_val_mse:.6f}) ")
best_overall_model = best_forecaster.export_model()
best_overall_model.summary()


# %% [markdown]
# <a id="sec-4"></a>
# # 4. Examine Results of AutoKeras TimeseriesForecaster Search
#
# <a id="sec-4-1"></a>
# ## 4.1. Validation and Test Mean-Squared Error (MSE) across seeds
#
# The MSE is computed using the natural logarithm of the Garman-Klass variance as the target variable. Loss is equivalent to MSE.
#
# The next cell prints out the saved validation and test MSE/loss for each seed.
#
# Seed 9 produced the model with the lowest validation and test MSE/loss values.
#

# %%
# Output Validation and Test Mean-Squared Error (MSE) for each seed:

pd.DataFrame(results)

# %% [markdown]
# <a id="sec-4-2"></a>
# ## 4.2 Training and Validation Loss across Epochs 
#
# In the next cell, the `autokeras_utils.py` function `plot_train_val_loss()` produces a plot to visualize training and validation loss, or MSE, across epochs for seed 9, and compare it to the test MSE value.
#

# %%
# Plot comparison of training and validation loss across epochs for best seed:

utils.plot_train_val_loss(best_csv_path,epoch_cap,best_test_mse,title=f"Loss Over Epochs for Best Seed {best_seed}",
                    save_plot=True,save_filename=f"plots/api_TrainVal_LossOverEpochs_BestSeed_{best_seed}.png")



# %% [markdown]
# <a id="sec-4-3"></a>
# ## 4.3 Test Set Actual versus Predicted Volatility for Best Seed
#
# In this section, we build a 22-day sliding window across `x_test` and use the exported best overall Keras model's `predict()` method to generate next-day volatility forecasts (excluding the final window whose next-day target lies beyond the test set). Because the first 22-day window spans indices `0` through `21`, its next-day forecast aligns with `y_test` starting at index `22`. Therefore, `y_test_aligned` is sliced starting at index `22` to match the forecast dates one-to-one.
#

# %%
# Build 22-day sliding window across x_test for best_overall_model:

X_test_windows = np.array([
    x_test.values[i - lookback + 1:i + 1]
    for i in range(lookback - 1, len(x_test))
])

# Generate next-day predictions and align y test dates:
# Add .ravel() to change shape from (771,1) to (771,); values remain same.
y_pred_test = best_overall_model.predict(X_test_windows[:-1], verbose=0).ravel()
# y_test is Pandas series; use iloc to get rows aligned by date with y_pred_test
y_test_aligned = y_test.iloc[lookback:]

print("Aligned shapes: ",y_test_aligned.shape,y_pred_test.shape)

y_test_aligned


# %% [markdown]
# The next code cell produces a plot comparing actual and predicted log volatilities (`y_test_aligned` and `y_pred_test`) for the best overall seed (`9`). A generalized version of this plotting logic is implemented in `autokeras_utils.py` and used in `autokeras.example.ipynb`.
#
# In this demonstration notebook, seed `9` predictions stay close to the mean value of `log_GK_variance` across the test period due to the small search budget (`trial_max = 2`, `epoch_cap = 5`). In `autokeras.example.ipynb`, we will see that running `TimeseriesForecaster` with larger `max_trials` and more training epochs yields substantially improved predictive power.
#

# %%
# Plot actual versus predicted Log(Garman-Klass variance)
save_plot = True
save_filename = f"plots/api_TestActualVPredVolatility_BestSeed_{best_seed}.png"

plt.figure(figsize=(10,5))
plt.plot(y_test_aligned.index,y_test_aligned.values,label="Actual",
         color="darkgreen",linewidth=1.2)
plt.plot(y_test_aligned.index,y_pred_test,label=f"AutoKeras Predicted (Seed {best_seed})",
         color="darkviolet",alpha=0.85,linewidth=1.2)
plt.xlabel("Date",fontweight="bold",fontsize=14)
plt.ylabel("Log Garman-Klass Variance",fontweight="bold",fontsize=14)
plt.title(f"Test Set Actual vs. Predicted Volatility (Seed {best_seed})",
          fontweight="bold",fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
if save_plot and save_filename:
    parent_dir = os.path.dirname(save_filename)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    plt.savefig(save_filename,dpi=300)
plt.show()


# %% [markdown]
# <a id="ref"></a>
# # References
#
# - AutoKeras version 1.1.0 Github Repository: https://github.com/keras-team/autokeras/tree/1.1.0
# - AutoKeras Issue #1554 workaround: https://github.com/keras-team/autokeras/issues/1554
# - Jin, H., Chollet, F., Song, Q., & Hu, X. (2023). AutoKeras: An AutoML Library for Deep Learning. *Journal of Machine Learning Research*, *24*(6), 1–6. https://www.jmlr.org/papers/volume24/20-1355/20-1355.pdf
# - Keras CSV Logger:
#   - https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/CSVLogger
#   - https://keras.io/api/callbacks/csv_logger/
# - Pandas Series clip(): https://pandas.pydata.org/docs/reference/api/pandas.Series.clip.html
# - Portfolio Optimizer. (2023, September 20). *Range-Based Volatility Estimators: Overview and Examples of Usage*. https://portfoliooptimizer.io/blog/range-based-volatility-estimators-overview-and-examples-of-usage/#garman-klass-volatility-estimator
# - TensorFlow/Keras `Model.fit` (called under the hood by `TimeseriesForecaster.fit`): https://www.geeksforgeeks.org/deep-learning/model-fit-in-tensorflow/
#
#

# %%
