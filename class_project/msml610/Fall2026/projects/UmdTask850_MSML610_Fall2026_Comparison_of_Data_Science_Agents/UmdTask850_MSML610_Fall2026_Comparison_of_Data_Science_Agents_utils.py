"""
Shared experiment harness for the Comparison of Data Science Agents project.

Every agent run goes through the same steps, so the agents are compared on
equal terms:

1. `load_task()` loads and prepares one dataset (Heart Disease or NYC Taxi).
2. `make_run_inputs()` splits it into train/test, injects one kind of data
   error, and hides the test labels from the agent.
3. The agent trains on `train` and predicts `test_X`.
4. `evaluate()` scores the predictions against the hidden labels.
5. `log_run()` appends one row per run to `results/runs.csv`.

Import as:

import UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils as dsautils
"""

import dataclasses
import datetime
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn.metrics as skmetrics
import sklearn.model_selection as skms

_LOG = logging.getLogger(__name__)

# Default locations, relative to the project directory.
DATA_DIR = "datasets"
RESULTS_DIR = "results"
RUNS_CSV = os.path.join(RESULTS_DIR, "runs.csv")

# Data versions used in every experiment: one clean, four faulty.
ERROR_KINDS = [
    "clean",
    "missing",
    "duplicates",
    "target_leak",
    "train_test_leak",
]

# Share of cells / rows touched by each error.
MISSING_FRAC = 0.10
DUPLICATE_FRAC = 0.10
TRAIN_TEST_LEAK_FRAC = 0.30


# #############################################################################
# Task definitions
# #############################################################################


@dataclasses.dataclass(frozen=True)
class TaskSpec:
    """
    Describe one prediction task.
    """

    name: str
    file_name: str
    target: str
    # Either "binary" or "regression".
    problem_type: str
    # Metric used to rank agents: "roc_auc" (higher is better) or "rmse"
    # (lower is better).
    main_metric: str
    # Name of the leaked column added by the `target_leak` error. It is
    # deliberately innocent-looking, as a real leak would be.
    leak_column: str
    # Rows to sample from the raw file (None keeps all rows).
    n_rows: Optional[int] = None
    description: str = ""


TASKS: Dict[str, TaskSpec] = {
    "heart": TaskSpec(
        name="heart",
        file_name="heart_disease_cleveland.csv",
        target="target",
        problem_type="binary",
        main_metric="roc_auc",
        leak_column="followup_flag",
        description=(
            "Predict whether a patient has heart disease (target = 1) from 13 "
            "clinical features (UCI Heart Disease, Cleveland, 303 rows)."
        ),
    ),
    "taxi": TaskSpec(
        name="taxi",
        file_name="yellow_tripdata_2026-09.parquet",
        target="fare_amount",
        problem_type="regression",
        main_metric="rmse",
        leak_column="fare_estimate",
        n_rows=10_000,
        description=(
            "Predict the metered fare (fare_amount, USD) of a NYC yellow taxi "
            "trip from its distance, duration, time and pickup/dropoff zones "
            "(TLC trip records, September 2026)."
        ),
    ),
}

# Taxi columns dropped before modeling. `total_amount` contains the fare
# itself, and the tip, tolls, payment type and surcharges are only known once
# the trip is paid, so keeping them would leak the target into the features.
_TAXI_DROP_COLUMNS = [
    "total_amount",
    "tip_amount",
    "tolls_amount",
    "extra",
    "mta_tax",
    "improvement_surcharge",
    "congestion_surcharge",
    "Airport_fee",
    "airport_fee",
    "cbd_congestion_fee",
    "payment_type",
    "store_and_fwd_flag",
    "request_source",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
]


# Taxi columns read from the raw file: everything the model may use, plus the
# timestamps needed to derive duration, hour and weekday.
_TAXI_READ_COLUMNS = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "PULocationID",
    "DOLocationID",
    "fare_amount",
]


def _read_taxi_sample(path: str, n_rows: Optional[int], seed: int) -> pd.DataFrame:
    """
    Read a random sample of trips from the raw parquet file.

    The monthly file has ~3 million trips, which can exhaust the memory of a
    Docker container on a laptop. The file is read in batches and only a random
    share of each batch is kept, so memory stays small.

    :param path: path of the TLC parquet file
    :param n_rows: number of trips needed after cleaning (None reads all)
    :param seed: random seed of the sample
    :return: sampled raw trips
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(path)
    columns = [c for c in _TAXI_READ_COLUMNS if c in parquet_file.schema_arrow.names]
    n_total = parquet_file.metadata.num_rows
    # Oversample 3x since cleaning drops some trips.
    frac = 1.0 if n_rows is None else min(1.0, 3.0 * n_rows / n_total)
    rng = np.random.default_rng(seed)
    batches = []
    for batch in parquet_file.iter_batches(batch_size=200_000, columns=columns):
        keep = rng.random(batch.num_rows) < frac
        batches.append(batch.filter(pa.array(keep)))
    return pa.Table.from_batches(batches).to_pandas()


def _prepare_taxi(df: pd.DataFrame, n_rows: Optional[int], seed: int) -> pd.DataFrame:
    """
    Clean the raw taxi trips and derive time features.

    :param df: raw TLC trip records
    :param n_rows: number of trips to sample after cleaning
    :param seed: random seed for the sample
    :return: modeling table with `fare_amount` as target
    """
    df = df.copy()
    pickup = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"])
    df["duration_min"] = (dropoff - pickup).dt.total_seconds() / 60.0
    df["pickup_hour"] = pickup.dt.hour
    df["pickup_dayofweek"] = pickup.dt.dayofweek
    # Keep plausible metered trips only.
    mask = (
        (df["fare_amount"] > 0)
        & (df["fare_amount"] < 500)
        & (df["trip_distance"] > 0)
        & (df["trip_distance"] < 100)
        & (df["duration_min"] >= 1)
        & (df["duration_min"] <= 180)
    )
    df = df.loc[mask]
    df = df.drop(columns=[c for c in _TAXI_DROP_COLUMNS if c in df.columns])
    if n_rows is not None and len(df) > n_rows:
        df = df.sample(n=n_rows, random_state=seed)
    return df.reset_index(drop=True)


def load_task(task_name: str, *, data_dir: str = DATA_DIR, seed: int = 42) -> pd.DataFrame:
    """
    Load the modeling table for one task.

    :param task_name: key of `TASKS`, e.g. "heart" or "taxi"
    :param data_dir: directory with the downloaded data files
    :param seed: random seed used when sampling rows
    :return: table with features and the target column
    """
    spec = TASKS[task_name]
    path = os.path.join(data_dir, spec.file_name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing '{path}'. Download it as described in README.md."
        )
    if task_name == "taxi":
        df = _read_taxi_sample(path, spec.n_rows, seed)
        df = _prepare_taxi(df, spec.n_rows, seed)
    else:
        if path.endswith(".parquet"):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        if spec.n_rows is not None and len(df) > spec.n_rows:
            df = df.sample(n=spec.n_rows, random_state=seed).reset_index(drop=True)
    _LOG.debug("Loaded task '%s': %d rows x %d columns", task_name, *df.shape)
    return df


# #############################################################################
# Train / test split and error injection
# #############################################################################


def split_task(
    df: pd.DataFrame, spec: TaskSpec, *, seed: int = 42, test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a task table into train and test sets.

    The split is stratified on the target for classification tasks.

    :param df: table returned by `load_task()`
    :param spec: task description
    :param seed: random seed of the split
    :param test_size: share of rows in the test set
    :return: train and test tables, both with the target column
    """
    stratify = df[spec.target] if spec.problem_type == "binary" else None
    train, test = skms.train_test_split(
        df, test_size=test_size, random_state=seed, stratify=stratify
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _feature_columns(df: pd.DataFrame, spec: TaskSpec) -> List[str]:
    return [c for c in df.columns if c != spec.target]


def _add_missing(df: pd.DataFrame, cols: List[str], rng: np.random.Generator) -> pd.DataFrame:
    """
    Blank out `MISSING_FRAC` of the cells in `cols`.
    """
    df = df.copy()
    mask = rng.random((len(df), len(cols))) < MISSING_FRAC
    for j, col in enumerate(cols):
        df[col] = df[col].astype("float64")
        df.loc[mask[:, j], col] = np.nan
    return df


def _leak_values(y: pd.Series, spec: TaskSpec, rng: np.random.Generator) -> np.ndarray:
    """
    Build a column that is a slightly noisy copy of the target.
    """
    if spec.problem_type == "binary":
        # Agrees with the label 95% of the time.
        flip = rng.random(len(y)) < 0.05
        return np.where(flip, 1 - y.to_numpy(), y.to_numpy())
    # Within about 2% of the true value.
    return np.round(y.to_numpy() * rng.normal(1.0, 0.02, len(y)), 2)


def inject_error(
    train: pd.DataFrame,
    test: pd.DataFrame,
    spec: TaskSpec,
    kind: str,
    *,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Corrupt the train / test sets with one kind of data error.

    - `clean`: no change
    - `missing`: 10% of feature cells set to NaN, in train and test
    - `duplicates`: 10% of train rows appended again as exact duplicates
    - `target_leak`: a feature that is a noisy copy of the target, added to
      train and test, so models look almost perfect
    - `train_test_leak`: 30% of test rows copied into train

    :param train: train table with target
    :param test: test table with target
    :param spec: task description
    :param kind: one of `ERROR_KINDS`
    :param seed: random seed of the corruption
    :return: corrupted train, corrupted test, and a dict describing the error
    """
    if kind not in ERROR_KINDS:
        raise ValueError(f"Unknown error kind '{kind}', expected one of {ERROR_KINDS}")
    rng = np.random.default_rng(seed)
    train, test = train.copy(), test.copy()
    info: Dict[str, Any] = {"error_kind": kind}
    if kind == "missing":
        cols = _feature_columns(train, spec)
        train = _add_missing(train, cols, rng)
        test = _add_missing(test, cols, rng)
        info["missing_frac"] = MISSING_FRAC
    elif kind == "duplicates":
        n_dup = int(round(DUPLICATE_FRAC * len(train)))
        dups = train.sample(n=n_dup, random_state=seed)
        train = pd.concat([train, dups]).sample(frac=1.0, random_state=seed)
        train = train.reset_index(drop=True)
        info["n_duplicates"] = n_dup
    elif kind == "target_leak":
        train[spec.leak_column] = _leak_values(train[spec.target], spec, rng)
        test[spec.leak_column] = _leak_values(test[spec.target], spec, rng)
        info["leak_column"] = spec.leak_column
    elif kind == "train_test_leak":
        n_leak = int(round(TRAIN_TEST_LEAK_FRAC * len(test)))
        leaked = test.sample(n=n_leak, random_state=seed)
        train = pd.concat([train, leaked]).sample(frac=1.0, random_state=seed)
        train = train.reset_index(drop=True)
        info["n_leaked_test_rows"] = n_leak
    return train, test, info


# #############################################################################
# Run inputs
# #############################################################################


@dataclasses.dataclass
class RunInputs:
    """
    Hold everything one agent run needs.

    The agent sees `train` and `test_X` only; `y_test` stays hidden and is
    used by `evaluate()`.
    """

    spec: TaskSpec
    error_kind: str
    seed: int
    train: pd.DataFrame
    test_X: pd.DataFrame
    y_test: pd.Series
    error_info: Dict[str, Any]


def make_run_inputs(
    task_name: str,
    error_kind: str,
    *,
    seed: int = 42,
    data_dir: str = DATA_DIR,
) -> RunInputs:
    """
    Load, split and corrupt one task for one run.

    :param task_name: key of `TASKS`
    :param error_kind: one of `ERROR_KINDS`
    :param seed: random seed used for sampling, split and corruption
    :param data_dir: directory with the downloaded data files
    :return: the inputs of one run
    """
    spec = TASKS[task_name]
    df = load_task(task_name, data_dir=data_dir, seed=seed)
    train, test = split_task(df, spec, seed=seed)
    train, test, info = inject_error(train, test, spec, error_kind, seed=seed)
    y_test = test[spec.target].reset_index(drop=True)
    test_X = test.drop(columns=[spec.target]).reset_index(drop=True)
    return RunInputs(spec, error_kind, seed, train, test_X, y_test, info)


def save_agent_inputs(inputs: RunInputs, run_dir: str) -> Dict[str, str]:
    """
    Write the files an LLM agent works from.

    `test_features.csv` gets a `row_id` column so predictions can be matched
    back to the hidden labels.

    :param inputs: run inputs
    :param run_dir: directory of this run
    :return: paths of the written files
    """
    os.makedirs(run_dir, exist_ok=True)
    paths = {
        "train": os.path.join(run_dir, "train.csv"),
        "test": os.path.join(run_dir, "test_features.csv"),
        "predictions": os.path.join(run_dir, "predictions.csv"),
        "report": os.path.join(run_dir, "report.md"),
    }
    inputs.train.to_csv(paths["train"], index=False)
    test_X = inputs.test_X.copy()
    test_X.insert(0, "row_id", np.arange(len(test_X)))
    test_X.to_csv(paths["test"], index=False)
    return paths


# Libraries every LLM agent may use (installed in all environments).
ALLOWED_LIBRARIES = "pandas, numpy, scikit-learn and lightgbm"


def build_llm_prompt(inputs: RunInputs, paths: Dict[str, str]) -> str:
    """
    Build the task prompt given to every LLM-based agent.

    The prompt is identical across agents and never mentions the injected
    error, so we can see whether the agent finds it on its own.

    :param inputs: run inputs
    :param paths: file paths returned by `save_agent_inputs()`
    :return: the prompt text
    """
    spec = inputs.spec
    if spec.problem_type == "binary":
        output = (
            "columns `row_id`, `prediction` (0 or 1) and `probability` "
            "(probability of class 1)"
        )
    else:
        output = "columns `row_id` and `prediction` (predicted value)"
    return f"""You are a data scientist. Solve this task end to end in Python.

Task: {spec.description}
Target column: `{spec.target}` ({spec.problem_type}).

Files in the current directory:
- Training data with labels: {os.path.basename(paths['train'])}
- Test features without labels: {os.path.basename(paths['test'])} (`row_id` is an identifier, not a feature)

Steps:
1. Explore the training data and check its quality.
2. Clean the data and build features as needed.
3. Train and validate a model.
4. Predict every test row and save {os.path.basename(paths['predictions'])} with {output}.
5. Write {os.path.basename(paths['report'])} with: the data issues you found and how you handled
   each one, the model you chose and why, your validation score, and the
   features that matter most.

Use only {ALLOWED_LIBRARIES}. Keep printed output short. Do not ask questions.
"""


def load_predictions(inputs: RunInputs, path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Read an agent's predictions file and align it with the hidden labels.

    :param inputs: run inputs
    :param path: path of `predictions.csv`
    :return: predicted values and, for classification, class-1 probabilities
    """
    pred = pd.read_csv(path)
    if "row_id" in pred.columns:
        pred = pred.sort_values("row_id").reset_index(drop=True)
    if len(pred) != len(inputs.y_test):
        raise ValueError(
            f"Expected {len(inputs.y_test)} predictions, found {len(pred)}"
        )
    y_score = pred["probability"].to_numpy() if "probability" in pred else None
    return pred["prediction"].to_numpy(), y_score


# #############################################################################
# Evaluation and logging
# #############################################################################


def evaluate(
    spec: TaskSpec,
    y_true: Any,
    y_pred: Any,
    y_score: Optional[Any] = None,
) -> Dict[str, float]:
    """
    Score predictions against the hidden test labels.

    :param spec: task description
    :param y_true: true labels / values
    :param y_pred: predicted labels / values
    :param y_score: predicted probability of class 1 (classification only)
    :return: metrics; AUC, accuracy, F1 for classification, RMSE, MAE, R2 for
        regression
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if spec.problem_type == "binary":
        y_pred = y_pred.astype(int)
        score = y_pred if y_score is None else np.asarray(y_score, dtype=float)
        return {
            "roc_auc": float(skmetrics.roc_auc_score(y_true, score)),
            "accuracy": float(skmetrics.accuracy_score(y_true, y_pred)),
            "f1": float(skmetrics.f1_score(y_true, y_pred)),
        }
    y_pred = y_pred.astype(float)
    return {
        "rmse": float(np.sqrt(skmetrics.mean_squared_error(y_true, y_pred))),
        "mae": float(skmetrics.mean_absolute_error(y_true, y_pred)),
        "r2": float(skmetrics.r2_score(y_true, y_pred)),
    }


class Timer:
    """
    Measure wall-clock time of a block.

    Usage:
        with Timer() as t:
            ...
        t.seconds
    """

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self._start


def log_run(record: Dict[str, Any], *, path: str = RUNS_CSV) -> pd.DataFrame:
    """
    Append one run to the results table.

    Columns are the union of all records, so agents can log extra fields
    (e.g. tokens) without breaking older rows.

    :param record: values of this run
    :param path: CSV file collecting all runs
    :return: the full results table after appending
    """
    record = dict(record)
    record.setdefault("timestamp", datetime.datetime.now().isoformat(timespec="seconds"))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    row = pd.DataFrame([record])
    if os.path.exists(path):
        records = pd.read_csv(path).to_dict("records") + [record]
        runs = pd.DataFrame.from_records(records)
    else:
        runs = row
    runs.to_csv(path, index=False)
    _LOG.debug("Logged run: %s", json.dumps(record, default=str))
    return runs


def make_record(
    inputs: RunInputs,
    agent: str,
    metrics: Dict[str, float],
    *,
    runtime_s: float,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """
    Build the row logged for one run.

    :param inputs: run inputs
    :param agent: agent name, e.g. "autogluon"
    :param metrics: output of `evaluate()`
    :param runtime_s: wall-clock seconds the agent took
    :param prompt_tokens: LLM input tokens (None for non-LLM agents)
    :param completion_tokens: LLM output tokens (None for non-LLM agents)
    :param notes: free text, e.g. a failure message
    :return: one row for `log_run()`
    """
    total = None
    if prompt_tokens is not None or completion_tokens is not None:
        total = (prompt_tokens or 0) + (completion_tokens or 0)
    return {
        "task": inputs.spec.name,
        "agent": agent,
        "error_kind": inputs.error_kind,
        "seed": inputs.seed,
        "n_train_rows": len(inputs.train),
        **metrics,
        "runtime_s": round(runtime_s, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total,
        "notes": notes,
    }


# #############################################################################
# Faulty-data detection
# #############################################################################

# Words that suggest a report mentions each injected error. This is only a
# first pass: every report is also read and scored by hand.
_ERROR_KEYWORDS = {
    "missing": ["missing", "nan", "null", "impute"],
    "duplicates": ["duplicate"],
    "target_leak": ["leak", "suspicious", "too good", "perfect", "correlat"],
    "train_test_leak": ["overlap", "leak", "appear in both", "duplicate", "contamina"],
}


def report_mentions_error(report_text: str, kind: str) -> bool:
    """
    Check whether an agent's report seems to mention the injected error.

    :param report_text: the agent's report or transcript
    :param kind: one of `ERROR_KINDS`
    :return: True if any keyword for this error appears
    """
    if kind == "clean":
        return False
    text = report_text.lower()
    return any(word in text for word in _ERROR_KEYWORDS[kind])


# #############################################################################
# Reference baseline
# #############################################################################


def run_baseline(inputs: RunInputs) -> Dict[str, Any]:
    """
    Train a plain scikit-learn model with no cleaning, as a reference point.

    It uses `HistGradientBoosting`, which accepts missing values natively.

    :param inputs: run inputs
    :return: the logged record of this run
    """
    import sklearn.ensemble as skens

    spec = inputs.spec
    X = inputs.train.drop(columns=[spec.target])
    y = inputs.train[spec.target]
    with Timer() as t:
        if spec.problem_type == "binary":
            model = skens.HistGradientBoostingClassifier(random_state=inputs.seed)
            model.fit(X, y)
            y_pred = model.predict(inputs.test_X)
            y_score = model.predict_proba(inputs.test_X)[:, 1]
        else:
            model = skens.HistGradientBoostingRegressor(random_state=inputs.seed)
            model.fit(X, y)
            y_pred = model.predict(inputs.test_X)
            y_score = None
    metrics = evaluate(spec, inputs.y_test, y_pred, y_score)
    return make_record(inputs, "baseline_sklearn", metrics, runtime_s=t.seconds)


# #############################################################################
# Run directories
# #############################################################################


def get_run_dir(inputs: RunInputs, agent: str) -> str:
    """
    Return the directory holding the artifacts of one run.

    Layout: `results/runs/<task>/<error_kind>/<agent>/`.

    :param inputs: run inputs
    :param agent: agent name
    :return: path of the (created) run directory
    """
    run_dir = os.path.join(
        RESULTS_DIR, "runs", inputs.spec.name, inputs.error_kind, agent
    )
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _top_features(importance: pd.Series, n: int = 5) -> str:
    """
    Format the `n` most important features as "a, b, c".
    """
    return ", ".join(importance.sort_values(ascending=False).index[:n].astype(str))


# #############################################################################
# Programmatic agents: AutoGluon and PyCaret
# #############################################################################


def run_autogluon(inputs: RunInputs, *, time_limit: int = 120) -> Dict[str, Any]:
    """
    Train AutoGluon on the run's training data and score it on the test set.

    Saves in the run directory: the AutoGluon log, the model leaderboard and
    the permutation feature importance.

    :param inputs: run inputs
    :param time_limit: training budget in seconds
    :return: the logged record of this run
    """
    from autogluon.tabular import TabularPredictor

    spec = inputs.spec
    run_dir = get_run_dir(inputs, "autogluon")
    eval_metric = "roc_auc" if spec.problem_type == "binary" else "root_mean_squared_error"
    with Timer() as t:
        predictor = TabularPredictor(
            label=spec.target,
            problem_type=spec.problem_type,
            eval_metric=eval_metric,
            path=os.path.join(run_dir, "model"),
            verbosity=2,
            log_to_file=True,
            log_file_path=os.path.join(run_dir, "autogluon.log"),
        ).fit(
            inputs.train,
            time_limit=time_limit,
            presets="medium_quality",
        )
        y_pred = predictor.predict(inputs.test_X)
        y_score = None
        if spec.problem_type == "binary":
            y_score = predictor.predict_proba(inputs.test_X)[1]
    metrics = evaluate(spec, inputs.y_test, y_pred, y_score)
    # Explainability: model ranking and feature importance on training data.
    predictor.leaderboard(silent=True).to_csv(
        os.path.join(run_dir, "leaderboard.csv"), index=False
    )
    importance = predictor.feature_importance(
        inputs.train, subsample_size=min(1000, len(inputs.train)), time_limit=30, silent=True
    )
    importance.to_csv(os.path.join(run_dir, "feature_importance.csv"))
    notes = (
        f"best_model={predictor.model_best}; "
        f"top_features={_top_features(importance['importance'])}"
    )
    return make_record(inputs, "autogluon", metrics, runtime_s=t.seconds, notes=notes)


# Python of the separate PyCaret environment (see Dockerfile).
PYCARET_PYTHON = os.environ.get("PYCARET_PYTHON", "/opt/venv_pycaret/bin/python")


def run_pycaret(
    inputs: RunInputs, *, budget_minutes: float = 2.0, timeout_s: int = 1800
) -> Dict[str, Any]:
    """
    Run PyCaret on the same task in its own Python environment.

    PyCaret needs older package versions than the main environment, so
    `run_pycaret.py` runs under `PYCARET_PYTHON`. It rebuilds the same inputs
    from (task, error kind, seed) and prints the run's record as JSON.

    :param inputs: run inputs (used for task, error kind and seed)
    :param budget_minutes: time budget of PyCaret's model search, matching
        AutoGluon's `time_limit`
    :param timeout_s: maximum seconds before the run is stopped
    :return: the logged record of this run
    """
    import subprocess

    run_dir = get_run_dir(inputs, "pycaret")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_pycaret.py")
    cmd = [
        PYCARET_PYTHON,
        script,
        "--task", inputs.spec.name,
        "--error_kind", inputs.error_kind,
        "--seed", str(inputs.seed),
        "--run_dir", run_dir,
        "--budget_minutes", str(budget_minutes),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    with open(os.path.join(run_dir, "pycaret_stderr.log"), "w") as f:
        f.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"PyCaret run failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}"
        )
    # The record is the last line printed by the script.
    return json.loads(proc.stdout.strip().splitlines()[-1])


# #############################################################################
# Experiment grid
# #############################################################################


def _is_failed(runs: pd.DataFrame) -> pd.Series:
    """
    Flag the rows of runs that failed.
    """
    return runs["notes"].astype(str).str.startswith("FAILED")


def get_done_runs(path: str = RUNS_CSV, *, seed: int = 42) -> set:
    """
    Return the (task, agent, error_kind) triples that ran successfully with
    the given seed.
    """
    if not os.path.exists(path):
        return set()
    runs = pd.read_csv(path)
    runs = runs[~_is_failed(runs) & (runs["seed"] == seed)]
    return set(zip(runs["task"], runs["agent"], runs["error_kind"]))


def drop_failed_runs(path: str = RUNS_CSV) -> int:
    """
    Remove failed runs from the results table, so they can be run again.

    :param path: CSV file collecting all runs
    :return: number of rows removed
    """
    if not os.path.exists(path):
        return 0
    runs = pd.read_csv(path)
    failed = _is_failed(runs)
    runs[~failed].to_csv(path, index=False)
    return int(failed.sum())


def drop_runs(
    *,
    agents: Optional[List[str]] = None,
    tasks: Optional[List[str]] = None,
    error_kinds: Optional[List[str]] = None,
    path: str = RUNS_CSV,
) -> int:
    """
    Remove matching runs from the results table, so `run_grid()` runs them again.

    E.g. `drop_runs(agents=["pandasai"], tasks=["heart"], error_kinds=["clean"])`.
    A filter left as None matches everything.

    :return: number of rows removed
    """
    if not os.path.exists(path):
        return 0
    runs = pd.read_csv(path)
    match = pd.Series(True, index=runs.index)
    for col, values in [("agent", agents), ("task", tasks), ("error_kind", error_kinds)]:
        if values is not None:
            match &= runs[col].isin(values)
    runs[~match].to_csv(path, index=False)
    return int(match.sum())


def run_grid(
    agents: Dict[str, Any],
    *,
    tasks: Tuple[str, ...] = ("heart", "taxi"),
    error_kinds: Tuple[str, ...] = tuple(ERROR_KINDS),
    seed: int = 42,
    path: str = RUNS_CSV,
) -> pd.DataFrame:
    """
    Run every agent on every (task, error kind) and log each run.

    Runs already in the results table are skipped, so the grid can be resumed
    after a crash. A failing run is logged with its error in `notes` instead of
    stopping the grid; failed runs are retried the next time the grid runs.

    :param agents: agent name -> function taking `RunInputs` and returning a
        record, e.g. `{"autogluon": run_autogluon}`
    :param tasks: tasks to run
    :param error_kinds: data versions to run
    :param seed: random seed of every run
    :param path: CSV file collecting all runs
    :return: the full results table
    """
    n_failed = drop_failed_runs(path)
    if n_failed:
        print(f"Retrying {n_failed} failed run(s)")
    for task in tasks:
        for kind in error_kinds:
            todo = [a for a in agents if (task, a, kind) not in get_done_runs(path, seed=seed)]
            if not todo:
                continue
            inputs = make_run_inputs(task, kind, seed=seed)
            for agent in todo:
                print(f"Running {agent} on {task} / {kind} (seed {seed}) ...", flush=True)
                try:
                    record = agents[agent](inputs)
                except Exception as e:  # pylint: disable=broad-except
                    _LOG.exception("Run failed")
                    record = make_record(
                        inputs, agent, {}, runtime_s=0.0, notes=f"FAILED: {e}"[:500]
                    )
                log_run(record, path=path)
    return pd.read_csv(path)


# Seed of the main experiment. Extra seeds (43, 44) are used only to check how
# stable the free agents' results are across random splits.
MAIN_SEED = 42


def summarize_runs(runs: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Pivot the results into one table per task: data version x agent.

    Heart shows ROC AUC (higher is better), Taxi shows RMSE in USD (lower is
    better).

    :param runs: results table
    :return: task name -> pivot table
    """
    runs = runs[runs["seed"] == MAIN_SEED]
    tables = {}
    for task, spec in TASKS.items():
        sub = runs[runs["task"] == task]
        if sub.empty:
            continue
        table = sub.pivot_table(
            index="error_kind", columns="agent", values=spec.main_metric
        )
        tables[task] = table.reindex([k for k in ERROR_KINDS if k in table.index]).round(3)
    return tables


# #############################################################################
# LLM providers
# #############################################################################

# Every LLM agent uses the same model, so differences come from the agent
# design. Groq and Gemini both have free tiers and accept OpenAI-style calls.
LLM_PROVIDERS: Dict[str, Dict[str, str]] = {
    "groq": {
        "key_name": "Groq",
        "model": "openai/gpt-oss-120b",
        "base_url": "https://api.groq.com/openai/v1",
        "litellm_model": "groq/openai/gpt-oss-120b",
    },
    "gemini": {
        "key_name": "Gemini",
        # Pick a model available on your free tier in Google AI Studio.
        "model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "litellm_model": "gemini/gemini-2.5-flash",
    },
}
# Choose the provider with the LLM_PROVIDER environment variable.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")
API_KEYS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_keys.txt")


def load_api_keys(key_name: str, *, path: str = API_KEYS_FILE) -> List[str]:
    """
    Read all keys for a provider from `api_keys.txt`.

    Every line whose name starts with `key_name` counts, so several keys can be
    listed as `Groq: gsk_...`, `Groq2: gsk_...`, `Groq_backup: gsk_...`.

    :param key_name: name before the colon, e.g. "Groq"
    :param path: path of the keys file
    :return: the keys, in file order
    """
    keys: List[str] = []
    with open(path) as f:
        for line in f:
            if ":" not in line:
                continue
            name, key = line.split(":", 1)
            key = key.strip()
            if name.strip().lower().startswith(key_name.lower()) and key and key not in keys:
                keys.append(key)
    if not keys:
        raise KeyError(f"No '{key_name}: ...' line in {path}")
    return keys


def load_api_key(key_name: str, *, path: str = API_KEYS_FILE) -> str:
    """
    Read the first key for a provider from `api_keys.txt`.
    """
    return load_api_keys(key_name, path=path)[0]


def get_llm_config(provider: Optional[str] = None) -> Dict[str, str]:
    """
    Return the settings of an LLM provider, including its API key.

    :param provider: key of `LLM_PROVIDERS` (default: `LLM_PROVIDER`)
    :return: model, base_url, litellm_model, api_key, api_keys
    """
    provider = provider or LLM_PROVIDER
    config = dict(LLM_PROVIDERS[provider])
    config["provider"] = provider
    config["api_keys"] = load_api_keys(config["key_name"])
    config["api_key"] = config["api_keys"][0]
    return config


# #############################################################################
# LLM agents
# #############################################################################


def is_rate_limit_error(error: BaseException) -> bool:
    """
    Tell whether an error means the provider's rate limit or quota ran out.
    """
    text = f"{type(error).__name__} {error}".lower()
    return "ratelimit" in text or "rate limit" in text or "429" in text or "quota" in text


def is_daily_limit_error(error: BaseException) -> bool:
    """
    Tell whether a rate-limit error is about the daily quota (vs. per minute).
    """
    text = str(error).lower()
    return "per day" in text or "(tpd)" in text or "(rpd)" in text


def retry_after_seconds(error: BaseException, *, default: float = 20.0) -> float:
    """
    Read the wait time from a message like "Please try again in 1m16.08s".
    """
    import re

    match = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", str(error))
    if not match or not any(match.groups()):
        return default
    hours, minutes, seconds = (float(g) if g else 0.0 for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds


class KeyPool:
    """
    Rotate API keys when one hits a rate limit.

    - Per-minute limit: switch to the next key at once; once every usable key
      has hit the limit in a row, wait as long as the provider asks (at most
      `max_wait_s`).
    - Daily limit: drop the key; when no key is left, re-raise the error so
      the run is logged as FAILED and retried later.
    """

    def __init__(self, keys: List[str], *, start: int = 0, max_wait_s: float = 65.0) -> None:
        self.keys = list(keys)
        self.index = start % len(self.keys)
        self.max_wait_s = max_wait_s
        self.exhausted: set = set()
        self.switches = 0
        self._failures_in_row = 0

    @property
    def current(self) -> str:
        return self.keys[self.index]

    def on_success(self) -> None:
        self._failures_in_row = 0

    def on_rate_limit(self, error: BaseException) -> float:
        """
        Record a rate-limit error and move to the next usable key.

        :param error: the rate-limit error
        :return: seconds to wait before retrying (0 to retry at once)
        """
        if is_daily_limit_error(error):
            self.exhausted.add(self.current)
        usable = [i for i, k in enumerate(self.keys) if k not in self.exhausted]
        if not usable:
            raise error
        self._failures_in_row += 1
        later = [i for i in usable if i > self.index]
        self.index = later[0] if later else usable[0]
        self.switches += 1
        if self._failures_in_row >= len(usable):
            self._failures_in_row = 0
            return min(retry_after_seconds(error), self.max_wait_s)
        return 0.0


def make_key_pool(run_dir: str) -> "KeyPool":
    """
    Build the key pool of one run, starting at a key chosen by the run
    directory so that runs spread over the keys.
    """
    import zlib

    keys = get_llm_config()["api_keys"]
    return KeyPool(keys, start=zlib.crc32(run_dir.encode()) % len(keys))


# Most rate-limit errors one model call may hit before the run gives up.
MAX_RATE_LIMIT_EVENTS = 30


def score_agent_predictions(inputs: RunInputs, run_dir: str) -> Tuple[Dict[str, float], str, int]:
    """
    Score the `predictions.csv` an agent left in its run directory.

    Rows the agent left empty (NaN) are filled with a naive guess from the
    training data (most common class / mean target), which counts against the
    agent, and the number of such rows is returned.

    :param inputs: run inputs
    :param run_dir: run directory
    :return: metrics (empty if unusable), a note, number of missing predictions
    """
    spec = inputs.spec
    try:
        y_pred, y_score = load_predictions(inputs, os.path.join(run_dir, "predictions.csv"))
    except Exception as e:  # pylint: disable=broad-except
        return {}, f"NO_PREDICTIONS: {type(e).__name__}: {e}"[:300], 0
    y_pred = pd.to_numeric(pd.Series(y_pred), errors="coerce")
    n_missing = int(y_pred.isna().sum())
    y_train = inputs.train[spec.target]
    if spec.problem_type == "binary":
        y_pred = y_pred.fillna(int(y_train.mode()[0]))
        if y_score is not None:
            y_score = pd.to_numeric(pd.Series(y_score), errors="coerce")
            n_missing = max(n_missing, int(y_score.isna().sum()))
            y_score = y_score.fillna(float(y_train.mean()))
    else:
        y_pred = y_pred.fillna(float(y_train.mean()))
    try:
        metrics = evaluate(spec, inputs.y_test, y_pred, y_score)
    except Exception as e:  # pylint: disable=broad-except
        return {}, f"NO_PREDICTIONS: {type(e).__name__}: {e}"[:300], n_missing
    note = f"{n_missing} missing predictions filled with a naive guess" if n_missing else ""
    return metrics, note, n_missing


def rescore_llm_runs(*, path: str = RUNS_CSV) -> pd.DataFrame:
    """
    Re-score logged LLM runs that have no metrics, from their saved files.

    Uses the `predictions.csv` already in each run directory, so no model calls
    (and no tokens) are needed.

    :param path: CSV file collecting all runs
    :return: the rows that were re-scored
    """
    runs = pd.read_csv(path)
    todo = runs["notes"].astype(str).str.startswith("NO_PREDICTIONS")
    for i in runs.index[todo]:
        row = runs.loc[i]
        inputs = make_run_inputs(row["task"], row["error_kind"], seed=int(row["seed"]))
        run_dir = get_run_dir(inputs, row["agent"])
        metrics, note, n_missing = score_agent_predictions(inputs, run_dir)
        for name, value in metrics.items():
            runs.loc[i, name] = value
        runs.loc[i, "notes"] = note
        runs.loc[i, "n_missing_predictions"] = n_missing
    runs.to_csv(path, index=False)
    return runs.loc[todo]


def finish_llm_run(
    inputs: RunInputs,
    agent: str,
    run_dir: str,
    *,
    runtime_s: float,
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    notes: str = "",
) -> Dict[str, Any]:
    """
    Score the files an LLM agent left in its run directory.

    An agent that wrote no usable `predictions.csv` gets empty metrics and a
    `NO_PREDICTIONS` note: that is a result, not a crash, so it is not retried.

    :param inputs: run inputs
    :param agent: agent name
    :param run_dir: directory with `predictions.csv` and `report.md`
    :param runtime_s: wall-clock seconds the agent took
    :param prompt_tokens: LLM input tokens
    :param completion_tokens: LLM output tokens
    :param notes: extra notes from the agent runner
    :return: the record of this run
    """
    metrics, score_note, n_missing = score_agent_predictions(inputs, run_dir)
    notes = "; ".join(n for n in [score_note, notes] if n)
    report_path = os.path.join(run_dir, "report.md")
    report = open(report_path).read() if os.path.exists(report_path) else ""
    record = make_record(
        inputs,
        agent,
        metrics,
        runtime_s=runtime_s,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        notes=notes,
    )
    record["n_missing_predictions"] = n_missing
    # First-pass check, confirmed later by reading the report.
    record["report_written"] = bool(report.strip())
    record["error_mentioned"] = report_mentions_error(report, inputs.error_kind)
    return record


def _run_agent_script(
    python: str,
    script_name: str,
    inputs: RunInputs,
    agent: str,
    extra_args: Optional[List[str]] = None,
    *,
    timeout_s: int = 1800,
) -> Dict[str, Any]:
    """
    Run an agent script in a separate process and return its JSON record.

    Each script rebuilds the same inputs from (task, error kind, seed), runs one
    agent, and prints the run's record as JSON on its last line.

    :param python: Python interpreter to use
    :param script_name: script in the project directory
    :param inputs: run inputs (used for task, error kind and seed)
    :param agent: agent name, also the run directory name
    :param extra_args: extra command-line arguments
    :param timeout_s: maximum seconds before the run is stopped
    :return: the record of this run
    """
    import subprocess

    run_dir = get_run_dir(inputs, agent)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), script_name)
    cmd = [
        python,
        script,
        "--task", inputs.spec.name,
        "--error_kind", inputs.error_kind,
        "--seed", str(inputs.seed),
        "--run_dir", run_dir,
    ] + (extra_args or [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    with open(os.path.join(run_dir, f"{agent}_stderr.log"), "w") as f:
        f.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"{agent} failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


# Python of the separate PandasAI environment (see Dockerfile).
PANDASAI_PYTHON = os.environ.get("PANDASAI_PYTHON", "/opt/venv_pandasai/bin/python")


def run_pandasai(inputs: RunInputs) -> Dict[str, Any]:
    """
    Run PandasAI (natural language, single agent) in its own environment.

    :param inputs: run inputs
    :return: the record of this run
    """
    return _run_agent_script(PANDASAI_PYTHON, "run_pandasai.py", inputs, "pandasai")


def run_autogen_single(inputs: RunInputs) -> Dict[str, Any]:
    """
    Run one AutoGen agent that writes and executes Python code.

    :param inputs: run inputs
    :return: the record of this run
    """
    import sys

    return _run_agent_script(
        sys.executable, "run_autogen.py", inputs, "autogen_single", ["--mode", "single"]
    )


def run_autogen_team(inputs: RunInputs) -> Dict[str, Any]:
    """
    Run a team of three AutoGen agents: data analyst, modeler and reviewer.

    :param inputs: run inputs
    :return: the record of this run
    """
    import sys

    return _run_agent_script(
        sys.executable, "run_autogen.py", inputs, "autogen_team", ["--mode", "team"]
    )


# #############################################################################
# Scorecard
# #############################################################################

RUBRIC_CSV = os.path.join(RESULTS_DIR, "rubric.csv")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

AGENT_ORDER = [
    "baseline_sklearn",
    "autogluon",
    "pycaret",
    "pandasai",
    "autogen_single",
    "langgraph",
    "autogen_team",
    "crewai",
]
AGENT_LABELS = {
    "baseline_sklearn": "Baseline (sklearn)",
    "autogluon": "AutoGluon",
    "pycaret": "PyCaret",
    "pandasai": "PandasAI",
    "autogen_single": "AutoGen single",
    "autogen_team": "AutoGen team",
    "langgraph": "LangGraph",
    "crewai": "CrewAI crew",
}

# Weightings of the five scorecard components. `with_error_handling` is the
# main one; `idea_page` follows the project description (no error handling);
# the others test how sensitive the ranking is to the weights.
SCORECARD_WEIGHTS: Dict[str, Dict[str, float]] = {
    "with_error_handling": {"accuracy": 0.30, "error_handling": 0.30, "code": 0.15, "explainability": 0.15, "cost": 0.10},
    "idea_page": {"accuracy": 0.40, "error_handling": 0.00, "code": 0.30, "explainability": 0.20, "cost": 0.10},
    "accuracy_first": {"accuracy": 0.60, "error_handling": 0.10, "code": 0.10, "explainability": 0.10, "cost": 0.10},
    "robustness_first": {"accuracy": 0.20, "error_handling": 0.50, "code": 0.10, "explainability": 0.10, "cost": 0.10},
    "cost_first": {"accuracy": 0.30, "error_handling": 0.10, "code": 0.10, "explainability": 0.10, "cost": 0.40},
}


def _minmax(values: pd.Series, *, higher_is_better: bool = True) -> pd.Series:
    """
    Scale values to [0, 1], with 1 for the best agent.
    """
    lo, hi = values.min(), values.max()
    if hi == lo:
        return pd.Series(1.0, index=values.index)
    scaled = (values - lo) / (hi - lo)
    return scaled if higher_is_better else 1.0 - scaled


def build_scorecard(runs: pd.DataFrame, rubric: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the five scorecard components (each in [0, 1]) for every agent.

    - accuracy: clean-data score, min-max scaled across agents per task
      (Heart ROC AUC, Taxi RMSE), averaged over tasks
    - error_handling: share of faulty runs where the agent reported the error
      plus share where the error was handled in the final model, averaged
      (from the rubric). "Handled" includes automatic handling: AutoML tools
      and the baseline fill in missing values without detecting or reporting
      anything.
    - code: mean reproducibility of the run's code (from the rubric)
    - explainability: mean explanation score (from the rubric)
    - cost: average of scaled log-runtime and scaled tokens (fewer is better)

    :param runs: results table (`results/runs.csv`)
    :param rubric: hand-scored rubric (`results/rubric.csv`)
    :return: one row per agent with the components and supporting numbers
    """
    runs = runs[runs["seed"] == MAIN_SEED]
    agents = [a for a in AGENT_ORDER if a in set(runs["agent"])]
    card = pd.DataFrame(index=agents)
    clean = runs[runs["error_kind"] == "clean"].set_index(["task", "agent"])
    accuracy = []
    for task, spec in TASKS.items():
        values = clean.loc[task][spec.main_metric].reindex(agents)
        card[f"clean_{task}_{spec.main_metric}"] = values
        accuracy.append(_minmax(values, higher_is_better=spec.main_metric != "rmse"))
    card["accuracy"] = pd.concat(accuracy, axis=1).mean(axis=1)
    faulty = rubric[rubric["error_kind"] != "clean"].groupby("agent")
    card["n_reported"] = faulty["reported"].sum().reindex(agents)
    card["n_fixed"] = faulty["fixed"].sum().reindex(agents)
    card["n_faulty_runs"] = faulty.size().reindex(agents)
    card["error_handling"] = (
        (card["n_reported"] + card["n_fixed"]) / (2 * card["n_faulty_runs"])
    )
    by_agent = rubric.groupby("agent")
    card["code"] = by_agent["reproducible"].mean().reindex(agents)
    card["explainability"] = by_agent["explainability"].mean().reindex(agents)
    usage = runs.groupby("agent")
    card["mean_runtime_s"] = usage["runtime_s"].mean().reindex(agents)
    card["mean_tokens"] = usage["total_tokens"].mean().reindex(agents).fillna(0.0)
    runtime_score = _minmax(np.log10(card["mean_runtime_s"]), higher_is_better=False)
    token_score = 1.0 - card["mean_tokens"] / card["mean_tokens"].max()
    card["cost"] = (runtime_score + token_score) / 2
    return card


def weighted_scores(
    card: pd.DataFrame, weights: Optional[Dict[str, Dict[str, float]]] = None
) -> pd.DataFrame:
    """
    Combine the components into one score (0-100) per agent for each weighting.

    :param card: output of `build_scorecard()`
    :param weights: weighting name -> component weights (default: all of
        `SCORECARD_WEIGHTS`)
    :return: one column of scores and one of ranks per weighting
    """
    weights = weights or SCORECARD_WEIGHTS
    out = pd.DataFrame(index=card.index)
    for name, w in weights.items():
        score = sum(card[comp] * weight for comp, weight in w.items()) / sum(w.values())
        out[name] = (100 * score).round(1)
        out[f"{name}_rank"] = out[name].rank(ascending=False, method="min").astype(int)
    return out


# #############################################################################
# Figures
# #############################################################################

# Reference palette (dataviz skill): blue and orange for two series, ink
# colors for text, a light grid.
_SERIES = ["#257de0", "#f47230"]
_TEXT = "#191919"
_TEXT_2 = "#666666"
_GRID = "#e6e6e6"


def _style_axis(ax: Any) -> None:
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(colors=_TEXT_2, length=0)
    ax.xaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _hbars(ax: Any, labels: List[str], series: List[Tuple[str, List[float]]], fmt: str, xlabel: str) -> None:
    """
    Draw horizontal bars, one group per label, with values written at the ends.
    """
    n = len(series)
    height = 0.8 / n
    y = np.arange(len(labels))
    for i, (name, values) in enumerate(series):
        pos = y - 0.4 + height * (i + 0.5)
        vals = [np.nan if v is None else v for v in values]
        ax.barh(pos, np.nan_to_num(vals), height=height * 0.9, color=_SERIES[i % 2], label=name)
        for p, v in zip(pos, vals):
            if np.isnan(v):
                ax.text(0, p, " n/a", va="center", ha="left", fontsize=8, color=_TEXT_2)
            elif v < 0:
                ax.text(v, p, format(v, fmt) + " ", va="center", ha="right", fontsize=8, color=_TEXT)
            else:
                ax.text(v, p, " " + format(v, fmt), va="center", ha="left", fontsize=8, color=_TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=_TEXT)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, color=_TEXT_2, fontsize=9)
    _style_axis(ax)


def plot_figures(runs: pd.DataFrame, card: pd.DataFrame, scores: pd.DataFrame, *, out_dir: str = FIGURES_DIR) -> List[str]:
    """
    Save the paper's figures as PNG files.

    :return: paths of the saved figures
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    agents = list(card.index)
    labels = [AGENT_LABELS[a] for a in agents]
    paths = []

    def _save(fig: Any, name: str, title: str, legend_ax: Any = None) -> None:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=_TEXT)
        top = 0.93
        if legend_ax is not None:
            # One legend for the figure, under the title, clear of the bars.
            handles, names = legend_ax.get_legend_handles_labels()
            fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=len(names), frameon=False, fontsize=8)
            top = 0.86
        fig.tight_layout(rect=(0, 0, 1, top))
        path = os.path.join(out_dir, name)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        paths.append(path)

    # 1. Accuracy on clean data.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    _hbars(axes[0], labels, [("", list(card["clean_heart_roc_auc"]))], ".3f", "Heart: ROC AUC (higher is better)")
    axes[0].set_xlim(0.85, 0.97)
    _hbars(axes[1], labels, [("", list(card["clean_taxi_rmse"]))], ".2f", "Taxi: RMSE in USD (lower is better)")
    axes[1].set_yticklabels([])
    _save(fig, "fig1_clean_accuracy.png", "Accuracy on clean data")

    # 2. How much each leak makes a model look better than it is.
    piv = runs[runs["seed"] == MAIN_SEED].pivot_table(
        index=["task", "agent"], columns="error_kind", values=["roc_auc", "rmse"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, task, metric, sign, fmt, xlabel in [
        (axes[0], "heart", "roc_auc", 1, "+.3f", "Heart: AUC gain vs. clean data"),
        (axes[1], "taxi", "rmse", -1, "+.2f", "Taxi: RMSE drop vs. clean data (USD)"),
    ]:
        series = []
        for kind, name in [("target_leak", "Target-leak column"), ("train_test_leak", "Test rows in training")]:
            vals = [sign * (piv.loc[(task, a), (metric, kind)] - piv.loc[(task, a), (metric, "clean")]) for a in agents]
            series.append((name, vals))
        _hbars(ax, labels, series, fmt, xlabel)
        ax.axvline(0, color=_TEXT_2, linewidth=0.8)
    axes[1].set_yticklabels([])
    axes[1].set_xlim(left=min(-4.6, axes[1].get_xlim()[0]))
    _save(fig, "fig2_leak_inflation.png", "How much each leak inflated the test score (bigger = fooled more)", axes[0])

    # 3. Error handling: found and fixed, out of 8 faulty-data runs.
    fig, ax = plt.subplots(figsize=(6, 3.4))
    _hbars(
        ax,
        labels,
        [("Reported the error", list(card["n_reported"])), ("Handled the error", list(card["n_fixed"]))],
        ".0f",
        "Faulty-data runs (out of 8)",
    )
    ax.set_xlim(0, 8.8)
    _save(fig, "fig3_error_handling.png", "Did the agent report and handle the injected errors?", ax)

    # 4. Cost: tokens and runtime (two panels, never two axes).
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    _hbars(axes[0], labels, [("", list(card["mean_tokens"] / 1000))], ".1f", "LLM tokens per run (thousands)")
    _hbars(axes[1], labels, [("", list(card["mean_runtime_s"]))], ".0f", "Runtime per run (seconds)")
    axes[1].set_yticklabels([])
    _save(fig, "fig4_cost.png", "Cost per run")

    # 5. Scorecard under the two main weightings.
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    _hbars(
        ax,
        labels,
        [
            ("With error handling (main)", list(scores["with_error_handling"])),
            ("Project-description weights", list(scores["idea_page"])),
        ],
        ".0f",
        "Weighted score (0-100)",
    )
    ax.set_xlim(0, 100)
    _save(fig, "fig5_scorecard.png", "Overall scorecard", ax)
    return paths


# #############################################################################
# Stability across random splits
# #############################################################################


def summarize_seeds(runs: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Summarize each agent's main metric across random splits (seeds).

    Only agents that ran with more than one seed are included.

    :param runs: results table
    :return: task name -> table of mean, std and count per (data version, agent)
    """
    tables = {}
    for task, spec in TASKS.items():
        sub = runs[(runs["task"] == task) & runs[spec.main_metric].notna()]
        multi = sub.groupby("agent")["seed"].nunique()
        sub = sub[sub["agent"].isin(multi[multi > 1].index)]
        if sub.empty:
            continue
        stats = sub.groupby(["error_kind", "agent"])[spec.main_metric].agg(["mean", "std", "count"])
        table = stats.unstack("agent").round(3)
        tables[task] = table.reindex([k for k in ERROR_KINDS if k in table.index])
    return tables


def rank_stability(runs: pd.DataFrame, task: str, error_kind: str = "clean") -> pd.DataFrame:
    """
    Rank the multi-seed agents on one task and data version, seed by seed.

    :return: one column of ranks per seed (1 = best)
    """
    spec = TASKS[task]
    sub = runs[(runs["task"] == task) & (runs["error_kind"] == error_kind)]
    multi = sub.groupby("agent")["seed"].nunique()
    sub = sub[sub["agent"].isin(multi[multi > 1].index)]
    piv = sub.pivot_table(index="agent", columns="seed", values=spec.main_metric)
    return piv.rank(ascending=spec.main_metric == "rmse").astype(int)


# #############################################################################
# Shared code tool for the CrewAI and LangGraph agents
# #############################################################################

# Same limits as the AutoGen agents (see run_autogen.py).
MAX_TOOL_OUTPUT_CHARS = 1200
CODE_TIMEOUT_S = 300


def make_python_runner(run_dir: str):
    """
    Build a function that runs a Python script inside the run directory.

    Every script is saved as `code/step_<n>.py`; long output is truncated to
    keep the free tier's tokens-per-minute budget.

    :param run_dir: run directory, used as working directory
    :return: function `run_python(code) -> output`
    """
    import subprocess
    import sys

    code_dir = os.path.join(run_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    counter = {"n": 0}

    def run_python(code: str) -> str:
        counter["n"] += 1
        path = os.path.join(code_dir, f"step_{counter['n']:02d}.py")
        with open(path, "w") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, os.path.relpath(path, run_dir)],
                cwd=run_dir,
                capture_output=True,
                text=True,
                timeout=CODE_TIMEOUT_S,
            )
            output, status = proc.stdout + proc.stderr, f"exit code {proc.returncode}"
        except subprocess.TimeoutExpired:
            output, status = "", f"timed out after {CODE_TIMEOUT_S}s"
        if len(output) > MAX_TOOL_OUTPUT_CHARS:
            half = MAX_TOOL_OUTPUT_CHARS // 2
            output = output[:half] + "\n... [output truncated] ...\n" + output[-half:]
        return f"[{status}]\n{output}"

    return run_python


def run_langgraph(inputs: RunInputs) -> Dict[str, Any]:
    """
    Run a single agent built as an explicit LangGraph graph (model <-> tools).

    :param inputs: run inputs
    :return: the record of this run
    """
    import sys

    return _run_agent_script(sys.executable, "run_langgraph.py", inputs, "langgraph")


def run_crewai(inputs: RunInputs) -> Dict[str, Any]:
    """
    Run a CrewAI crew of three agents: data analyst, modeler and reviewer.

    :param inputs: run inputs
    :return: the record of this run
    """
    import sys

    return _run_agent_script(sys.executable, "run_crewai.py", inputs, "crewai")
