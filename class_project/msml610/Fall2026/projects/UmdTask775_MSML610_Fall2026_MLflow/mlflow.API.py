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
# # MLflow API Overview
#
# - This notebook explores the MLflow APIs to track, package, register, and
#   rerun machine learning experiments, on a synthetic market whose volatility
#   follows a GARCH(1,1) process
#   - The task is the one of `mlflow.example.ipynb`: forecast the realized
#     volatility of the next 5 trading days
#   - The data is simulated, so every cell runs in seconds
# - The pedagogical arc:
#   - Tracking: experiments, runs, parameters, and metrics
#   - Walk-forward validation: metrics with `step` and nested runs
#   - Artifacts and models: figures, scikit-learn models with a signature, and
#     custom `pyfunc` models
#   - Search and registry: `search_runs()`, model versions, and aliases
#   - Projects: a reproducible pipeline with `MLproject` and `mlflow run`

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

import mlflow.projects
import mlflow.pyfunc
import mlflow.sklearn
import pandas as pd
import sklearn.linear_model
import sklearn.model_selection
from mlflow.models import infer_signature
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
# # Part 1: Library Overview

# %% [markdown]
# ## Library Overview
#
# - **What problem it solves**:
#   - Without a tool, the results of experiments live in notebook outputs,
#     file names, and memory, so they can't be compared or reproduced
#   - MLflow records every run in one place: the inputs, the results, the
#     plots, and the model itself
# - **Key abstraction**: a **run**, one execution of some code, which logs
#   parameters, metrics, and artifacts into a tracking store
# - **Mental model**:
#
# | Object | Description | Comments |
# | :--- | :--- | :--- |
# | Tracking store | Database with every experiment and run | Here SQLite: `mlruns/mlflow.db` |
# | Experiment | Named group of related runs | `mlflow.set_experiment()` |
# | Run | One execution, opened with `mlflow.start_run()` | Can be nested in a parent run |
# | Parameter | Input of a run, logged once | `mlflow.log_params()` |
# | Metric | Result of a run, can be a series over steps | `mlflow.log_metric(..., step=...)` |
# | Artifact | File attached to a run (plot, model) | `mlflow.log_figure()`, `log_model()` |
# | Model | Saved model with a standard `predict()` | Flavors (e.g., sklearn) or custom `pyfunc` |
# | Registered model | Named model with versions and aliases | `models:/<name>@champion` |
# | Project | Code with declared entry points and parameters | `MLproject` file, run with `mlflow run` |
#
# - **Key classes**:
#   - `mlflow.ActiveRun`: the run opened by `mlflow.start_run()`
#   - `mlflow.pyfunc.PythonModel`: base class to package any model
#   - `mlflow.tracking.MlflowClient`: lower-level client, e.g., to set aliases

# %% [markdown]
# # Part 2: Tracking store and data

# %% [markdown]
# ## Cell 2.1: Create the tracking store and the experiment
#
# - The tracking store is a SQLite database in `mlruns/`
#   - The Model Registry needs a database, it doesn't work with plain files
#   - `mlruns/` is in the repo `.gitignore`, so nothing here is committed
# - An experiment groups the runs of one task
#   - `set_experiment()` creates it the first time, and reuses it later

# %%
# Store runs and artifacts under `mlruns/`.
os.makedirs("mlruns", exist_ok=True)
TRACKING_URI = "sqlite:///mlruns/mlflow.db"
mlflow.set_tracking_uri(TRACKING_URI)

# Create or reuse the experiment of this notebook.
EXPERIMENT = "api_tutorial"
experiment = mlflow.set_experiment(EXPERIMENT)

print("experiment.experiment_id=", experiment.experiment_id)
# Outcome: the id of the experiment, e.g., "1" the first time.

# %% [markdown]
# ## Cell 2.2: Start the MLflow UI
#
# - The UI reads the same tracking store as the notebook
#   - Start it after Cell 2.1 has created the store: if both create the database
#     at the same time, the UI fails
#   - If a UI is already running on port 5000, it is reused
# - Open http://localhost:5000 and switch to the "Model training" view

# %%
# Start the UI in the background, it runs until the kernel is restarted.
ui = utils.start_mlflow_ui(TRACKING_URI)
# Outcome: "MLflow UI running at http://localhost:5000".

# %% [markdown]
# ## Cell 2.3: Simulate the market and build the dataset
#
# - `simulate_vol_market()` simulates daily returns whose volatility follows a
#   GARCH(1,1) process, with calm and turbulent periods
#   - A noisy copy of the true volatility plays the role of the VIX
# - `build_vol_dataset()` builds one row per day $t$
#   - Features, using only data up to day $t$: the realized volatility of the
#     last 1, 5, and 22 days (`rv_d`, `rv_w`, `rv_m`) and the VIX
#   - `target`: the realized volatility of days $t+1$ to $t+5$
#   - All volatilities are annualized, in percent, like the VIX

# %%
# Simulate 1500 trading days and build the features and the target.
prices, vix = utils.simulate_vol_market(n_days=1500, seed=0)
df = utils.build_vol_dataset(prices, vix)

print("df.shape=", df.shape)
display(df.head())
# Outcome: about 1470 rows, since the first 22 days have no monthly volatility
# and the last 5 days have no target.

# %% [markdown]
# ## Cell 2.4: Plot the target and the VIX
#
# - The volatility clusters: calm periods alternate with turbulent ones
# - The VIX moves with the realized volatility and is usually above it

# %%
# Plot the target and the VIX over time.
_ = utils.plot_target_and_vix(df, title="Synthetic market")

# %% [markdown]
# # Part 3: Runs, parameters, and metrics

# %% [markdown]
# ## Cell 3.1: Log a run
#
# - `with mlflow.start_run():` opens a run and closes it at the end of the
#   block, even if the code fails
# - In the run we log:
#   - Parameters: the inputs, with `mlflow.log_params()`
#   - Metrics: the results, with `mlflow.log_metrics()`
#   - Tags: labels to organize and filter runs, with `mlflow.set_tag()`
# - The model is a linear regression fit on the first 80% of the days and
#   tested on the last 20%

# %%
# Split the days in train and test, in time order.
split = int(0.8 * len(df))
train, test = df.iloc[:split], df.iloc[split:]

with mlflow.start_run(run_name="first_run") as run:
    # Log the inputs.
    mlflow.log_params({"model": "linear_regression", "train_frac": 0.8})
    mlflow.set_tag("section", "runs_params_metrics")
    # Fit the model and evaluate it on the test days.
    reg = sklearn.linear_model.LinearRegression()
    reg.fit(train[utils.FEATURES], train["target"])
    y_pred = pd.Series(reg.predict(test[utils.FEATURES]), index=test.index)
    # Log the results.
    mlflow.log_metrics(
        {
            "rmse": utils.rmse(test["target"], y_pred),
            "qlike": utils.qlike(test["target"], y_pred),
        }
    )

print("run.info.run_id=", run.info.run_id)
# Outcome: a 32-character hexadecimal id.

# %% [markdown]
# ## Cell 3.2: Read the run back
#
# - `mlflow.get_run()` reads a run from the tracking store
# - The parameters are stored as strings, the metrics as floats

# %%
# Read the run from the store.
logged = mlflow.get_run(run.info.run_id)

print("logged.data.params=", logged.data.params)
print("logged.data.metrics=", logged.data.metrics)
# Outcome: the 2 parameters and the 2 metrics logged in Cell 3.1.

# %% [markdown]
# # Part 4: Walk-forward validation with nested runs

# %% [markdown]
# ## Cell 4.1: Log the walk-forward of 2 models
#
# - One train/test split is not enough for time series: a model can be lucky
#   on one period
# - Walk-forward validation repeats the evaluation on several periods
#   - `TimeSeriesSplit` trains each fold on all the days before the test
#     period, so the model never sees the future
#   - `gap=5` drops the train days whose 5-day target overlaps the test period
# - MLflow organizes this with:
#   - Nested runs: one parent run per model, one child run per fold, opened with
#     `mlflow.start_run(nested=True)` inside the parent
#   - `step`: `mlflow.log_metric(key, value, step=fold)` logs a series of
#     values, which the UI plots as a curve
# - We compare the persistence baseline (next week = last week) with the HAR
#   linear regression

# %%
# Evaluate each model on 5 expanding folds, with one parent run per model.
splitter = sklearn.model_selection.TimeSeriesSplit(n_splits=5, gap=5)
mean_rmses = {}
for model_name in ["persistence", "har"]:
    model = utils.get_model(model_name)
    fold_rmses = []
    with mlflow.start_run(run_name=f"wf_{model_name}"):
        mlflow.log_params({"model": model_name, "n_splits": 5})
        mlflow.set_tag("section", "nested_runs")
        for fold, (train_pos, test_pos) in enumerate(splitter.split(df)):
            test_idx = df.index[test_pos]
            # Log each fold in its own child run.
            with mlflow.start_run(run_name=f"{model_name}_fold{fold}", nested=True):
                model.fit(df.iloc[train_pos])
                y_pred = model.predict(df, test_idx)
                fold_rmse = utils.rmse(df.loc[test_idx, "target"], y_pred)
                mlflow.log_param("fold", fold)
                mlflow.log_metric("rmse", fold_rmse)
            # Log the same metric in the parent, as a curve over the folds.
            mlflow.log_metric("fold_rmse", fold_rmse, step=fold)
            fold_rmses.append(fold_rmse)
        mean_rmses[model_name] = sum(fold_rmses) / len(fold_rmses)
        mlflow.log_metric("mean_rmse", mean_rmses[model_name])

print("mean_rmses=", mean_rmses)
# Outcome: the HAR model has a lower mean RMSE than the persistence baseline.

# %% [markdown]
# - In the UI, each parent run has a `+` to expand its 5 fold runs
# - The chart of `fold_rmse` in a parent run shows the error fold by fold
# - `utils.log_walk_forward()` wraps this same loop, adding QLIKE, so that
#   `mlflow.example.ipynb` doesn't repeat it

# %% [markdown]
# ## Cell 4.2: Find the child runs of a parent
#
# - MLflow tags each child run with the id of its parent:
#   `tags.mlflow.parentRunId`
# - This is how the UI groups the folds under their model

# %%
# Find the parent run of the HAR model, then its folds.
parent = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    filter_string="tags.mlflow.runName = 'wf_har'",
).iloc[0]
folds = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    filter_string=f"tags.mlflow.parentRunId = '{parent['run_id']}'",
    order_by=["params.fold ASC"],
)

display(folds[["tags.mlflow.runName", "params.fold", "metrics.rmse"]])
# Outcome: 5 rows, one per fold of the HAR model.

# %% [markdown]
# # Part 5: Artifacts and models

# %% [markdown]
# ## Cell 5.1: Log a figure
#
# - `mlflow.log_figure()` saves a matplotlib figure as an artifact of the run
#   - The plot is stored next to the numbers it explains
#   - It is in the "Artifacts" tab of the run in the UI

# %%
# Compute the out-of-sample forecasts of the HAR model on all the folds.
_, y_pred_all = utils.walk_forward(utils.get_model("har"), df)

with mlflow.start_run(run_name="har_figure"):
    fig = utils.plot_forecasts(
        df.loc[y_pred_all.index, "target"],
        y_pred_all,
        label="HAR forecast",
        title="Out-of-sample forecasts of the HAR model",
    )
    mlflow.log_figure(fig, "har_forecast.png")
# Outcome: the plot below, also saved as `har_forecast.png` in the run.

# %% [markdown]
# ## Cell 5.2: Log a scikit-learn model with a signature
#
# - MLflow has a **flavor** for each common library (scikit-learn, PyTorch,
#   XGBoost, ...), which knows how to save and load its models
# - `mlflow.sklearn.log_model()` saves the fitted model with:
#   - A **signature**: names and types of the inputs and outputs, inferred from
#     example data by `infer_signature()`
#   - An **input example**, which documents how to call the model

# %%
# Fit the HAR model on the train days.
reg = sklearn.linear_model.LinearRegression()
reg.fit(train[utils.FEATURES], train["target"])
signature = infer_signature(
    train[utils.FEATURES], reg.predict(train[utils.FEATURES])
)

with mlflow.start_run(run_name="har_model"):
    mlflow.log_params({"model": "har", "features": ",".join(utils.FEATURES)})
    mlflow.log_metric(
        "rmse", utils.rmse(test["target"], reg.predict(test[utils.FEATURES]))
    )
    har_info = mlflow.sklearn.log_model(
        reg,
        name="model",
        signature=signature,
        input_example=train[utils.FEATURES].head(3),
    )

print("har_info.model_uri=", har_info.model_uri)
print("signature=", signature)
# Outcome: a `models:/...` URI, and the 4 input columns with their types.

# %% [markdown]
# ## Cell 5.3: Load the model back as `pyfunc`
#
# - Any logged model can be loaded as a generic `pyfunc` model
#   - It has the same `predict()` for every library
#   - The code that uses the model doesn't need to know it is scikit-learn

# %%
# Load the model without its flavor, and forecast the first test days.
loaded = mlflow.pyfunc.load_model(har_info.model_uri)
y_loaded = loaded.predict(test[utils.FEATURES].head())

print("y_loaded=", y_loaded)
# Outcome: 5 forecasts, the same as `reg.predict()` on these rows.

# %% [markdown]
# ## Cell 5.4: Fit a GARCH(1,1) model
#
# - GARCH models the daily variance as
#   $\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$
#   - $\alpha$: how much yesterday's shock moves today's variance
#   - $\beta$: how persistent the variance is
# - The `arch` package fits it, but MLflow has no flavor for `arch`

# %%
# Estimate the GARCH parameters on the train days.
garch = utils.get_model("garch").fit(train)

print("garch.params_=", garch.params_.round(4).to_dict())
# Outcome: alpha[1] + beta[1] close to 1, i.e., a persistent volatility.

# %% [markdown]
# ## Cell 5.5: Log the GARCH model as a custom `pyfunc`
#
# - `utils.GarchPyfunc` subclasses `mlflow.pyfunc.PythonModel`
#   - `__init__()` stores the fitted GARCH parameters
#   - `predict()` takes the daily returns and returns the volatility forecasts
# - `mlflow.pyfunc.log_model()` saves the object with:
#   - `code_paths=["mlflow_utils.py"]`: a copy of the module that defines the
#     class, so the model loads where `mlflow_utils.py` is not available

# %%
# Wrap the fitted parameters and log them as a model.
with mlflow.start_run(run_name="garch_model"):
    mlflow.log_params(garch.get_params())
    garch_info = mlflow.pyfunc.log_model(
        name="model",
        python_model=utils.GarchPyfunc(garch.params_.to_dict()),
        code_paths=["mlflow_utils.py"],
        input_example=df[["log_ret"]].head(30),
    )

print("garch_info.model_uri=", garch_info.model_uri)
# Outcome: a `models:/...` URI, like the scikit-learn model.

# %% [markdown]
# ## Cell 5.6: Load the GARCH model and forecast
#
# - The loaded model has the same `predict()` as the scikit-learn one
# - Each forecast uses only the returns up to its day

# %%
# Forecast the volatility for every day of the dataset.
garch_loaded = mlflow.pyfunc.load_model(garch_info.model_uri)
df_garch = pd.DataFrame(
    {"garch_pyfunc": garch_loaded.predict(df[["log_ret"]]), "target": df["target"]},
    index=df.index,
)

display(df_garch.tail())
# Outcome: forecasts close to the realized volatility of the next week.

# %% [markdown]
# # Part 6: Search and registry

# %% [markdown]
# ## Cell 6.1: Rank runs with `search_runs()`
#
# - `mlflow.search_runs()` returns runs as a DataFrame
#   - One column per parameter (`params.*`), metric (`metrics.*`), and tag
#     (`tags.*`)
#   - `filter_string` selects runs with a SQL-like syntax
#   - `order_by` sorts them

# %%
# Rank the parent runs of Cell 4.1 by mean RMSE.
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    filter_string="tags.section = 'nested_runs' and metrics.mean_rmse > 0",
    order_by=["metrics.mean_rmse ASC"],
)

display(runs[["tags.mlflow.runName", "params.model", "metrics.mean_rmse"]])
# Outcome: `wf_har` first, since it has the lowest mean RMSE.

# %% [markdown]
# ## Cell 6.2: Register the models
#
# - The **Model Registry** keeps named models with numbered versions
#   - `mlflow.register_model()` adds a logged model as the next version
# - We register the HAR and the GARCH models as 2 versions of the same name

# %%
# Register both logged models under one name.
REGISTERED_MODEL = "vol_forecaster_api"
har_version = mlflow.register_model(har_info.model_uri, REGISTERED_MODEL)
garch_version = mlflow.register_model(garch_info.model_uri, REGISTERED_MODEL)

print("har_version.version=", har_version.version)
print("garch_version.version=", garch_version.version)
# Outcome: 2 consecutive versions, e.g., 1 and 2 the first time.

# %% [markdown]
# ## Cell 6.3: Point the `champion` alias to the best version
#
# - An **alias** is a name that points to one version
#   - The code that uses the model loads `models:/<name>@champion`
#   - Promoting a better version only moves the alias: the code doesn't change
# - `MlflowClient` is the lower-level API, used here to set the alias

# %%
# Compare the 2 versions on the test days.
har_rmse = utils.rmse(test["target"], reg.predict(test[utils.FEATURES]))
garch_rmse = utils.rmse(test["target"], df_garch.loc[test.index, "garch_pyfunc"])
best = har_version if har_rmse <= garch_rmse else garch_version

# Point the alias to the version with the lowest test RMSE.
client = MlflowClient()
client.set_registered_model_alias(REGISTERED_MODEL, "champion", best.version)

print("har_rmse=", round(har_rmse, 3), "garch_rmse=", round(garch_rmse, 3))
print("champion -> version", best.version)
# Outcome: the alias points to the model with the lower test RMSE.

# %% [markdown]
# ## Cell 6.4: Load the model by its alias
#
# - `models:/<name>@<alias>` resolves the alias to a version when loading
# - The flavor is `python_function` for both models, so the caller doesn't
#   need to know which model won

# %%
# Load the current champion.
champion = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@champion")

print("champion.metadata.run_id=", champion.metadata.run_id)
# Outcome: the id of the run that logged the winning model.

# %% [markdown]
# # Part 7: Projects

# %% [markdown]
# ## Cell 7.1: Inspect the `MLproject` file
#
# - An **MLflow Project** packages code so that anyone runs it the same way
# - The `MLproject` file of this dir declares:
#   - An entry point `main`, which runs `mlflow_walk_forward.py`
#   - Its parameters `model`, `data`, and `n_splits`, with defaults

# %%
# Show the project file.
with open("MLproject") as f:
    print(f.read())
# Outcome: the entry point `main`, its 3 parameters, and its command.

# %% [markdown]
# ## Cell 7.2: Run the project with `mlflow.projects.run()`
#
# - `mlflow.projects.run()` starts a run, passes the parameters to the script,
#   and the script logs the walk-forward into that run
#   - `env_manager="local"` uses the current Python environment, since the
#     container already has every package
# - The same run from a terminal in this dir is:
#   ```bash
#   > mlflow run . -e main -P model=garch -P data=synthetic --env-manager local
#   ```

# %%
# Run the GARCH walk-forward on the synthetic data as an MLflow Project.
submitted = mlflow.projects.run(
    uri=".",
    entry_point="main",
    parameters={"model": "garch", "data": "synthetic"},
    env_manager="local",
    experiment_id=experiment.experiment_id,
)

print("submitted.run_id=", submitted.run_id)
print("submitted.get_status()=", submitted.get_status())
# Outcome: the id of the new run, with status "FINISHED".

# %% [markdown]
# ## Cell 7.3: Find the project run
#
# - The project run is in the experiment like any other run
# - MLflow tags it with the entry point that produced it

# %%
# Find the GARCH runs launched by `mlflow run`.
project_runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    filter_string="tags.model = 'garch' and tags.level = 'parent'",
)

display(
    project_runs[
        [
            "tags.mlflow.runName",
            "tags.mlflow.project.entryPoint",
            "metrics.mean_rmse",
            "metrics.mean_qlike",
        ]
    ]
)
# Outcome: one row per run of the project, with entry point `main`.

# %% [markdown]
# ## Summary: The Mental Model
#
# - A run is the unit of tracking: parameters in, metrics and artifacts out,
#   all saved in the tracking store
# - Nested runs and `step` turn a walk-forward validation into one parent run
#   per model, with the folds as children and as a curve
# - Any model becomes an MLflow model with a flavor or a custom `pyfunc`, and
#   loads back with the same `predict()`
# - The registry decouples the code from the model: the code loads
#   `models:/<name>@champion`, and promoting a model only moves the alias
