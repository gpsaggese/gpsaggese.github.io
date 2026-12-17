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

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# # MLflow: Volatility Forecasting with Walk-Forward Model Comparison
#
# - This notebook forecasts the volatility of the S&P 500 over the next week
#   with 5 models, compares them with walk-forward validation, and uses MLflow
#   to track every fold, register the best model, and rerun the pipeline
#   - Data: the last 10 years of daily closes of the S&P 500 and of the VIX,
#     from FRED
#   - The MLflow API used here is introduced in `mlflow.API.ipynb`
# - The pedagogical arc:
#   - Data: daily log returns, realized volatility features, and the
#     5-day-ahead target, built only from past data
#   - Baseline: the persistence forecast and the walk-forward folds
#   - Tracking: one parent run per model and one nested run per fold
#   - Registry: rank the models by RMSE and QLIKE, and register the best one
#     with the alias `champion`
#   - Errors: forecasts against the realized volatility, in calm and crisis
#     periods
#   - Projects: rerun the pipeline with the `MLproject` file

# %%
# !pip install -q mlflow==3.18.1 arch==9.0.0 scikit-learn==1.10.0

import arch
import mlflow
import sklearn

print("mlflow version: ", mlflow.__version__)
print("arch version: ", arch.__version__)
print("scikit-learn version: ", sklearn.__version__)

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import os
import time

import matplotlib.pyplot as plt
import mlflow.projects
import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient

# %%
import helpers.hnotebook as hnotebook

import mlflow_utils as utils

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
# # Part 1: Data

# %% [markdown]
# ## Cell 1.1: Create the experiment and start the UI
#
# - The notebook uses the same tracking store as `mlflow.API.ipynb`, in a new
#   experiment `sp500_volatility`
# - The UI starts after the store exists, and is reused if it is already
#   running

# %%
# Create or reuse the experiment, then start the UI.
os.makedirs("mlruns", exist_ok=True)
TRACKING_URI = "sqlite:///mlruns/mlflow.db"
mlflow.set_tracking_uri(TRACKING_URI)
EXPERIMENT = "sp500_volatility"
experiment = mlflow.set_experiment(EXPERIMENT)
ui = utils.start_mlflow_ui(TRACKING_URI)

print("experiment.experiment_id=", experiment.experiment_id)
# Outcome: the id of the experiment, and the UI at http://localhost:5000.

# %% [markdown]
# ## Cell 1.2: Download the S&P 500 and the VIX from FRED
#
# - FRED publishes 10 years of daily closes for both series:
#   - `SP500`: the S&P 500 index
#   - `VIXCLS`: the CBOE Volatility Index, the volatility of the S&P 500 over
#     the next 30 days implied by option prices, in annualized percent
# - `load_fred_series()` caches each series in `data/`, which is not committed
#   - Delete `data/` to download the latest values

# %%
# Load both series, downloading them the first time.
sp500 = utils.load_fred_series("SP500")
vix = utils.load_fred_series("VIXCLS")

for name, srs in [("sp500", sp500), ("vix", vix)]:
    first, last = srs.index[0].date(), srs.index[-1].date()
    print(name, len(srs), "days from", first, "to", last)
# Outcome: about 2,500 trading days for each series, ending with the last
# trading day published by FRED.

# %% [markdown]
# ## Cell 1.3: Build the features and the target
#
# - For each trading day $t$, with $r_t = \log(P_t / P_{t-1})$:
#   - Realized volatility over the last $n$ days, in annualized percent:
#     $$RV_t^{(n)} = 100 \sqrt{\frac{252}{n} \sum_{i=0}^{n-1} r_{t-i}^2}$$
#   - Features (HAR): `rv_d` $= RV^{(1)}$, `rv_w` $= RV^{(5)}$,
#     `rv_m` $= RV^{(22)}$, and `vix`, the VIX close of day $t$
#   - `target`: the realized volatility of days $t+1$ to $t+5$, i.e.,
#     $RV_{t+5}^{(5)}$
# - The features use data up to day $t$ and the target data after day $t$, so
#   no future information leaks into the features

# %%
# Build one row per day with the features and the target.
df = utils.build_vol_dataset(sp500, vix)

print("df.shape=", df.shape)
display(df.tail())
# Outcome: the last row is 5 trading days before the last FRED date, since
# the target needs the 5 following days.

# %% [markdown]
# ## Cell 1.4: Describe the volatility
#
# - The realized volatility is skewed: low most of the time, with short
#   bursts of high volatility
# - The VIX is usually above the realized volatility: investors pay a premium
#   to insure against volatility

# %%
# Summarize the target, the weekly volatility, and the VIX.
display(df[["target", "rv_w", "vix"]].describe().round(2))
# Outcome: the mean of `vix` above the mean of `target`, and a maximum of
# `target` several times its median.

# %% [markdown]
# ## Cell 1.5: Plot the target and the VIX

# %%
# Plot the next-week realized volatility and the VIX over 10 years.
_ = utils.plot_target_and_vix(
    df, title="S&P 500: next-week realized vol and VIX"
)
# Outcome: calm periods with volatility around 10-15%, and spikes when the
# market falls, the largest in March 2020.

# %% [markdown]
# # Part 2: Forecasting problem and baseline

# %% [markdown]
# ## Cell 2.1: Define the walk-forward folds and the baseline
#
# - The baseline is the persistence forecast: the volatility of the next week
#   equals the volatility of the last week, `rv_w`
#   - A model is useful only if it beats this baseline
# - The walk-forward validation uses an expanding `TimeSeriesSplit` with 5 folds
#   - Each fold trains on all the days before its test period
#   - A gap of 5 days drops the train days whose target overlaps the test
#     period
# - The models are compared with 2 losses:
#   - RMSE, in volatility points
#   - QLIKE, the standard loss for volatility forecasts, which penalizes an
#     under-prediction more than an over-prediction of the same size

# %%
# Evaluate the baseline on the folds, without MLflow.
folds, _ = utils.walk_forward(utils.get_model("persistence"), df)

display(folds.round(3))
# Outcome: 5 test periods of about 400 days each; the errors are larger in the
# folds with a crisis.

# %% [markdown]
# # Part 3: Track the walk-forward runs

# %% [markdown]
# ## Cell 3.1: Log the walk-forward of the 5 models
#
# - The models:
#   - `persistence`: the baseline
#   - `har`: linear regression on `rv_d`, `rv_w`, `rv_m`, and `vix`, the HAR
#     model of Corsi (2009) extended with the VIX
#   - `gbr`: `GradientBoostingRegressor` on the same features, to capture
#     non-linear effects
#   - `garch`: GARCH(1,1) of the daily returns from `arch`, forecasting the
#     variance of the next 5 days
#   - `gjr_garch`: GJR-GARCH(1,1,1), where falling markets raise the variance
#     more than rising ones (bonus of the project spec)
# - `utils.log_walk_forward()` logs, for each model:
#   - A parent run with the mean RMSE and QLIKE, the fold metrics with `step`,
#     the Mincer-Zarnowitz regression, and a plot of the forecasts
#   - A nested run per fold, with the fold dates and metrics
#   - The model fit on all the days: scikit-learn models with their flavor,
#     GARCH models and the baseline as custom `pyfunc` models

# %%
# Run and log the walk-forward of each model.
run_ids = {}
preds = {}
for model_name in utils.MODEL_NAMES:
    start = time.time()
    run_ids[model_name], preds[model_name] = utils.log_walk_forward(
        model_name, df, n_splits=5, data_name="sp500"
    )
    _LOG.info("Logged '%s' in %.1f secs", model_name, time.time() - start)

print("run_ids=", run_ids)
# Outcome: one parent run id per model; in the UI, the experiment
# `sp500_volatility` shows 5 parent runs with 5 folds each.

# %% [markdown]
# ## Cell 3.2: Inspect the folds of one model
#
# - The nested runs of a model share its parent run id in the tag
#   `mlflow.parentRunId`

# %%
# Find the folds of the GARCH model.
garch_folds = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    filter_string=f"tags.mlflow.parentRunId = '{run_ids['garch']}'",
    order_by=["params.fold ASC"],
)
cols = [
    "params.fold",
    "params.test_start",
    "params.test_end",
    "metrics.rmse",
    "metrics.qlike",
]

display(garch_folds[cols])
# Outcome: 5 rows, one per test period, with the GARCH errors of each.

# %% [markdown]
# # Part 4: Compare and register the models

# %% [markdown]
# ## Cell 4.1: Rank the models with `search_runs()`
#
# - The parent runs of this notebook have the tags `level = 'parent'` and
#   `data = 'sp500'`
# - The table has, for each model:
#   - `mean_rmse` and `mean_qlike`: the mean losses over the 5 folds
#   - `mz_b` and `mz_r2`: slope and $R^2$ of the Mincer-Zarnowitz regression
#     $RV = a + b \cdot \widehat{RV}$, with $b$ close to 1 for unbiased
#     forecasts (bonus of the project spec)

# %%
# Query the parent runs, ranked by mean QLIKE.
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    filter_string="tags.level = 'parent' and tags.data = 'sp500'",
    order_by=["metrics.mean_qlike ASC"],
)
# Keep the latest run of each model, in case the notebook ran more than once.
runs = runs.sort_values("start_time").groupby("tags.model").tail(1)
ranking = runs.set_index("tags.model")[
    ["metrics.mean_rmse", "metrics.mean_qlike", "metrics.mz_b", "metrics.mz_r2"]
].sort_values("metrics.mean_qlike")
ranking["rank_rmse"] = ranking["metrics.mean_rmse"].rank().astype(int)
ranking["rank_qlike"] = ranking["metrics.mean_qlike"].rank().astype(int)

display(ranking.round(3))
# Outcome: the 5 models sorted by QLIKE, with their rank under both losses.

# %% [markdown]
# ## Cell 4.2: Register the best model as `champion`
#
# - The best model is the one with the lowest mean QLIKE
#   - QLIKE is robust to the noise of the realized volatility, so it ranks
#     volatility models more reliably than RMSE (Patton, 2011)
# - Each parent run saved the URI of its final model in the tag `model_uri`
# - `register_model()` adds it as a new version of `sp500_vol_forecaster`, and
#   the alias `champion` points to that version

# %%
# Register the model with the lowest mean QLIKE, and point the alias to it.
REGISTERED_MODEL = "sp500_vol_forecaster"
best_model = ranking.index[0]
best_uri = runs.set_index("tags.model").loc[best_model, "tags.model_uri"]
version = mlflow.register_model(best_uri, REGISTERED_MODEL)
client = MlflowClient()
client.set_registered_model_alias(REGISTERED_MODEL, "champion", version.version)
client.set_model_version_tag(REGISTERED_MODEL, version.version, "model", best_model)

print("best_model=", best_model)
print("champion -> version", version.version)
# Outcome: the name of the best model, now the `champion` version.

# %% [markdown]
# ## Cell 4.3: Forecast the next week with the champion
#
# - A consumer of the model only knows `models:/sp500_vol_forecaster@champion`
#   - The input columns come from the model signature, since a GARCH model
#     needs the returns and a regression needs the features
# - `keep_last_days=True` keeps the last days, which have features but no
#   target yet

# %%
# Load the champion and forecast the volatility after the last FRED day.
champion = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@champion")
input_cols = champion.metadata.get_input_schema().input_names()
df_last = utils.build_vol_dataset(sp500, vix, keep_last_days=True)
forecast = champion.predict(df_last[input_cols])[-1]

print("input_cols=", input_cols)
print("last day=", df_last.index[-1].date())
print("forecast of the next-week vol (%)=", round(float(forecast), 2))
print("VIX on the last day=", df_last["vix"].iloc[-1])
# Outcome: a volatility forecast for the next 5 trading days, in the same unit
# as the VIX.

# %% [markdown]
# # Part 5: Visualize the errors

# %% [markdown]
# ## Cell 5.1: Plot the forecasts of the champion
#
# - The plot covers the 5 test periods, out of sample
# - The same plot is logged in the parent run of each model, under
#   "Artifacts"

# %%
# Plot the out-of-sample forecasts of the best model.
y_pred = preds[best_model]["y_pred"]
_ = utils.plot_forecasts(
    df.loc[y_pred.index, "target"],
    y_pred,
    label=f"{best_model} forecast",
    title=f"S&P 500: out-of-sample forecasts of {best_model}",
)
# Outcome: the forecasts follow the realized volatility, and lag it at the
# start of a spike.

# %% [markdown]
# ## Cell 5.2: Compare the errors in calm and crisis periods
#
# - A day is a "crisis" day if the VIX closes at 25 or above, and "calm"
#   otherwise
#   - The VIX is known at the forecast day, so the regime could choose the
#     model in real time
# - The table averages the errors over the folds

# %%
# Compute the errors by model, fold, and regime.
VIX_THRESHOLD = 25
errors = utils.compute_regime_errors(df, preds, vix_threshold=VIX_THRESHOLD)
regime_table = errors.pivot_table(
    index="model", columns="regime", values=["rmse", "qlike"], aggfunc="mean"
)

display(regime_table.round(3))
# Outcome: all the models have larger RMSE on crisis days, and the ranking of
# the models can change between the 2 regimes.

# %% [markdown]
# ## Cell 5.3: Plot and log the errors by fold and regime
#
# - One panel per regime, one group of bars per fold, one bar per model
# - `mlflow.log_figure()` and `mlflow.log_table()` save the plot and the table
#   in a run of the experiment

# %%
# Plot the RMSE by fold and regime, and log the plot and the table.
fig = utils.plot_regime_errors(errors, metric="rmse")
with mlflow.start_run(run_name="regime_analysis"):
    mlflow.set_tags({"data": "sp500", "level": "analysis"})
    mlflow.log_param("vix_threshold", VIX_THRESHOLD)
    mlflow.log_figure(fig, "regime_errors.png")
    mlflow.log_table(errors, artifact_file="regime_errors.json")
plt.show()
# Outcome: the fold with the 2020 crisis has the largest errors for every
# model.

# %% [markdown]
# # Part 6: Rerun the pipeline as an MLflow Project

# %% [markdown]
# ## Cell 6.1: Run the HAR walk-forward with `mlflow.projects.run()`
#
# - The `MLproject` file runs `mlflow_walk_forward.py` with the parameters
#   `model`, `data`, and `n_splits`
# - The same run from a terminal in this dir is:
#   ```bash
#   > mlflow run . -e main -P model=har -P data=sp500 --env-manager local
#   ```

# %%
# Run the HAR walk-forward on the S&P 500 data as an MLflow Project.
submitted = mlflow.projects.run(
    uri=".",
    entry_point="main",
    parameters={"model": "har", "data": "sp500"},
    env_manager="local",
    experiment_id=experiment.experiment_id,
)

print("submitted.get_status()=", submitted.get_status())
# Outcome: "FINISHED".

# %% [markdown]
# ## Cell 6.2: Check that the project reproduces the notebook
#
# - The project run and the notebook run of `har` used the same data and code
# - Their metrics must be identical

# %%
# Compare the metrics of the project run with the notebook run.
project_metrics = mlflow.get_run(submitted.run_id).data.metrics
notebook_metrics = mlflow.get_run(run_ids["har"]).data.metrics
comparison = pd.DataFrame(
    {"notebook": notebook_metrics, "project": project_metrics}
).loc[["mean_rmse", "mean_qlike", "mz_r2"]]

display(comparison)
# Outcome: the 2 columns are equal.

# %% [markdown]
# ## Summary
#
# - Results on the S&P 500, with data up to 2026-12-15 and 5 walk-forward folds:
#   - The 2 losses disagree on the best model
#     - QLIKE ranks HAR first (0.467), just ahead of GARCH (0.472)
#     - RMSE ranks GJR-GARCH first (8.72), then GARCH (8.85) and HAR (9.34)
#   - HAR, GARCH, and GJR-GARCH beat the persistence baseline under both losses
#   - Gradient boosting is worse than the baseline by RMSE (11.12 vs 9.63)
#     - On crisis days its QLIKE is 2.37, against about 0.5 for the other models:
#       trees can't forecast above the highest volatility seen in training
#   - The Mincer-Zarnowitz slope is below 1 for every model (0.48 to 0.88): high
#     forecasts overshoot the realized volatility
#   - The errors on crisis days (VIX at 25 or above) are 2.4 to 3.6 times larger
#     than on calm days
#   - The champion, HAR, forecasts 21.3% for the week after 2026-12-15, below
#     the VIX of 24.6%, consistent with the volatility risk premium
# - What MLflow added:
#   - 5 models x 5 folds became a searchable record: every number, plot, and
#     model of this notebook is in the experiment `sp500_volatility`
#   - The registry separates the choice of the model from its use: the forecast
#     code loads `models:/sp500_vol_forecaster@champion`
#   - The `MLproject` file reruns the pipeline with one command, with the same
#     results

# %%
