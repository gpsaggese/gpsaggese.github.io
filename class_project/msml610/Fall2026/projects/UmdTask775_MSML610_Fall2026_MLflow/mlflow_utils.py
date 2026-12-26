"""
Utility functions for the MLflow tutorial notebooks.

- `mlflow.API.ipynb` and `mlflow.example.ipynb` share this module, since both
  notebooks forecast the volatility of the next week with the same data,
  models, and walk-forward validation
- The notebooks keep the MLflow calls visible and call this module for the
  data, the models, and the plots
- `mlflow_walk_forward.py`, the entry point of the `MLproject` file, also uses
  this module

Import as:

import mlflow_utils as utils
"""

import logging
import os
import socket
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import arch
import matplotlib.pyplot as plt
import mlflow
import mlflow.models
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn.ensemble
import sklearn.linear_model
import sklearn.model_selection

import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebo

_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Data: download and prepare the S&P 500 and VIX series
# #############################################################################

# Number of trading days in a year, used to annualize volatility.
_TRADING_DAYS = 252


def load_fred_series(
    series_id: str, *, cache_dir: str = "data", start: str = "2015-01-01"
) -> pd.Series:
    """
    Download a daily series from FRED, caching it as a CSV file.

    FRED marks the days without a value (e.g., market holidays) as missing, so
    these rows are dropped.

    :param series_id: FRED series id (e.g., "SP500" or "VIXCLS")
    :param cache_dir: dir where the downloaded CSV is saved and reused
    :param start: first date to keep
    :return: series indexed by date, named after `series_id`
    """
    os.makedirs(cache_dir, exist_ok=True)
    file_name = os.path.join(cache_dir, f"{series_id}.csv")
    if not os.path.exists(file_name):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        _LOG.info("Downloading '%s' from '%s'", series_id, url)
        pd.read_csv(url).to_csv(file_name, index=False)
    df = pd.read_csv(file_name)
    # The first column holds the date and the second one the value.
    hdbg.dassert_eq(len(df.columns), 2, "Unexpected FRED columns: %s", df.columns)
    date_col, value_col = df.columns[0], df.columns[1]
    srs = pd.Series(
        pd.to_numeric(df[value_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(df[date_col]),
        name=series_id,
    )
    srs.index.name = "date"
    srs = srs.dropna()
    srs = srs[srs.index >= pd.Timestamp(start)]
    return srs


def compute_realized_vol(log_ret: pd.Series, window: int) -> pd.Series:
    """
    Compute the annualized realized volatility over a trailing window.

    The realized volatility at day `t` uses the returns of days `t-window+1`
    to `t`:

        rv_t = 100 * sqrt(252 / window * sum(r_i ** 2))

    It is in percent per year, the same unit as the VIX.

    :param log_ret: daily log returns
    :param window: number of trading days in the window
    :return: realized volatility, NaN for the first `window - 1` days
    """
    sum_sq = (log_ret**2).rolling(window).sum()
    rv = 100 * np.sqrt(_TRADING_DAYS / window * sum_sq)
    return rv


def build_vol_dataset(
    prices: pd.Series,
    vix: pd.Series,
    *,
    horizon: int = 5,
    keep_last_days: bool = False,
) -> pd.DataFrame:
    """
    Build the table of features and target to forecast next-week volatility.

    Each row is a trading day `t`:
    - `log_ret`: log return of day `t`
    - `rv_d`, `rv_w`, `rv_m`: realized volatility of the last 1, 5, and 22
      days, up to day `t` (the HAR features)
    - `vix`: VIX close of day `t`
    - `target`: realized volatility of the next `horizon` days, i.e., days
      `t+1` to `t+horizon`

    The features use only data up to day `t`, while the target uses only data
    after day `t`, so there is no look-ahead.

    :param prices: daily close prices of the S&P 500
    :param vix: daily close of the VIX
    :param horizon: number of days in the target window
    :param keep_last_days: keep the last `horizon` days, which have the
        features but not yet the target, e.g., to forecast the next week
    :return: table indexed by date, without missing values (except the target
        of the last days if `keep_last_days`)
    """
    df = pd.DataFrame({"price": prices})
    # Align the VIX on the S&P 500 trading days, carrying forward the last value
    # when the VIX is missing on a day.
    df["vix"] = vix.reindex(df.index).ffill()
    df["log_ret"] = np.log(df["price"]).diff()
    # HAR features: daily, weekly, and monthly realized volatility.
    df["rv_d"] = compute_realized_vol(df["log_ret"], window=1)
    df["rv_w"] = compute_realized_vol(df["log_ret"], window=5)
    df["rv_m"] = compute_realized_vol(df["log_ret"], window=22)
    # Target: the realized volatility of days t+1 .. t+horizon is the trailing
    # value at day t+horizon, shifted back to day t.
    df["target"] = compute_realized_vol(df["log_ret"], window=horizon).shift(
        -horizon
    )
    if keep_last_days:
        df = df.dropna(subset=["vix", "log_ret", "rv_d", "rv_w", "rv_m"])
    else:
        df = df.dropna()
    return df


def simulate_vol_market(
    n_days: int = 1500, *, seed: int = 0, start: str = "2015-01-02"
) -> Tuple[pd.Series, pd.Series]:
    """
    Simulate a market whose daily volatility follows a GARCH(1,1) process.

    The true daily volatility `sigma_t` changes over time, with calm and
    turbulent periods. A noisy copy of it plays the role of the VIX, so the
    synthetic data has the same shape as the real S&P 500 and VIX data.

    :param n_days: number of trading days to simulate
    :param seed: seed of the random generator, for reproducibility
    :param start: first date of the business-day index
    :return: prices and a VIX-like series, both indexed by date
    """
    rng = np.random.default_rng(seed)
    # GARCH(1,1) parameters for daily returns: high persistence (alpha + beta
    # close to 1) gives long calm and turbulent regimes, as in real markets.
    omega, alpha, beta = 2e-6, 0.09, 0.89
    var = omega / (1 - alpha - beta)
    rets = np.empty(n_days)
    sigmas = np.empty(n_days)
    for t in range(n_days):
        sigmas[t] = np.sqrt(var)
        rets[t] = sigmas[t] * rng.standard_normal()
        var = omega + alpha * rets[t] ** 2 + beta * var
    index = pd.bdate_range(start, periods=n_days, name="date")
    prices = pd.Series(100 * np.exp(np.cumsum(rets)), index=index, name="price")
    # The VIX is quoted as annualized percent volatility and is usually above
    # the realized one (the variance risk premium).
    vix = 1.15 * 100 * np.sqrt(_TRADING_DAYS) * sigmas
    vix = vix * np.exp(0.1 * rng.standard_normal(n_days))
    vix = pd.Series(vix, index=index, name="vix")
    return prices, vix


# #############################################################################
# Metrics
# #############################################################################


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """
    Compute the root mean squared error of the volatility forecasts.

    :param y_true: realized volatility
    :param y_pred: forecast volatility, aligned with `y_true`
    :return: RMSE, in the same unit as the volatility
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def qlike(y_true: pd.Series, y_pred: pd.Series) -> float:
    """
    Compute the QLIKE loss of the volatility forecasts.

    QLIKE compares variances: with `ratio = realized_var / predicted_var`, the
    loss is `mean(ratio - log(ratio) - 1)`. It is 0 for perfect forecasts and
    it penalizes under-predicting the volatility more than over-predicting it,
    which matters for risk management. It is the standard loss to rank
    volatility models (Patton, 2011).

    :param y_true: realized volatility
    :param y_pred: forecast volatility, aligned with `y_true`
    :return: mean QLIKE loss
    """
    ratio = (y_true**2) / (y_pred**2)
    return float(np.mean(ratio - np.log(ratio) - 1))


def mincer_zarnowitz(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    """
    Run the Mincer-Zarnowitz regression of the realized on the forecast vol.

    The regression is `y_true = a + b * y_pred + error`:
    - Unbiased forecasts have `a` close to 0 and `b` close to 1
    - `R^2` measures how much of the variation of the realized volatility the
      forecasts explain

    :param y_true: realized volatility
    :param y_pred: forecast volatility, aligned with `y_true`
    :return: dict with the intercept `mz_a`, the slope `mz_b`, and `mz_r2`
    """
    b, a = np.polyfit(y_pred, y_true, deg=1)
    resid = y_true - (a + b * y_pred)
    r2 = 1 - np.sum(resid**2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"mz_a": float(a), "mz_b": float(b), "mz_r2": float(r2)}


# #############################################################################
# Volatility models
# #############################################################################

# Features available at day `t`: past realized volatility and the VIX.
HAR_FEATURES = ["rv_d", "rv_w", "rv_m"]
FEATURES = HAR_FEATURES + ["vix"]


class PersistenceModel:
    """
    Baseline that forecasts next week's volatility as the last week's one.
    """

    name = "persistence"

    def fit(self, train: pd.DataFrame) -> "PersistenceModel":
        """
        Do nothing, since the baseline has no parameters.

        :param train: train rows of the table from `build_vol_dataset()`
        :return: the model itself
        """
        return self

    def predict(self, history: pd.DataFrame, test_idx: pd.Index) -> pd.Series:
        """
        Forecast the volatility of each test day as its last-week volatility.

        :param history: table from `build_vol_dataset()` up to the test days
        :param test_idx: dates to forecast
        :return: forecasts indexed by `test_idx`
        """
        return history.loc[test_idx, "rv_w"]

    def get_params(self) -> Dict[str, Any]:
        """
        Return the parameters to log in MLflow.

        :return: empty dict, since the baseline has no parameters
        """
        return {}


class SklearnVolModel:
    """
    Forecast the volatility with a scikit-learn regressor on the features.

    - With `LinearRegression` and the HAR features, this is the HAR model of
      Corsi (2009), extended with the VIX
    - With `GradientBoostingRegressor`, it is a non-linear model of the same
      features
    """

    def __init__(self, name: str, estimator: Any, features: List[str]) -> None:
        """
        Build the model.

        :param name: name of the model, used in the MLflow run names
        :param estimator: unfitted scikit-learn regressor
        :param features: columns of the table used as inputs
        """
        self.name = name
        self.estimator = estimator
        self.features = features

    def fit(self, train: pd.DataFrame) -> "SklearnVolModel":
        """
        Fit the regressor on the features and the target of the train rows.

        :param train: train rows of the table from `build_vol_dataset()`
        :return: the model itself
        """
        self.estimator.fit(train[self.features], train["target"])
        return self

    def predict(self, history: pd.DataFrame, test_idx: pd.Index) -> pd.Series:
        """
        Forecast the volatility of the test days from their features.

        :param history: table from `build_vol_dataset()` up to the test days
        :param test_idx: dates to forecast
        :return: forecasts indexed by `test_idx`
        """
        y_pred = self.estimator.predict(history.loc[test_idx, self.features])
        return pd.Series(y_pred, index=test_idx)

    def get_params(self) -> Dict[str, Any]:
        """
        Return the features and the regressor parameters to log in MLflow.

        :return: dict of parameters
        """
        params = {"features": ",".join(self.features)}
        params.update(self.estimator.get_params())
        return params


class GarchVolModel:
    """
    Forecast the volatility with a GARCH(1,1) model of the daily returns.

    With `o=1` it is the GJR-GARCH(1,1,1) model, where negative returns
    increase the variance more than positive returns of the same size (the
    leverage effect).

    - `fit()` estimates the GARCH parameters on the returns of the train period
    - `predict()` keeps these parameters fixed and filters the returns up to
      each test day `t`, then forecasts the variance of days `t+1` to
      `t+horizon` and converts it into annualized volatility, the same unit as
      the target
    """

    def __init__(self, horizon: int = 5, o: int = 0) -> None:
        """
        Build the model.

        :param horizon: number of days in the target window
        :param o: order of the asymmetric term, 0 for GARCH and 1 for GJR-GARCH
        """
        self.name = "garch" if o == 0 else "gjr_garch"
        self.horizon = horizon
        self.o = o
        self.params_: Optional[pd.Series] = None

    def fit(self, train: pd.DataFrame) -> "GarchVolModel":
        """
        Estimate the GARCH(1,1) parameters on the returns of the train rows.

        :param train: train rows of the table from `build_vol_dataset()`
        :return: the model itself
        """
        # `arch` works better with returns in percent than in fractions.
        model = arch.arch_model(
            100 * train["log_ret"],
            mean="Constant",
            vol="GARCH",
            p=1,
            o=self.o,
            q=1,
        )
        res = model.fit(disp="off")
        self.params_ = res.params
        return self

    def predict(self, history: pd.DataFrame, test_idx: pd.Index) -> pd.Series:
        """
        Forecast the volatility of the next `horizon` days for each test day.

        :param history: table from `build_vol_dataset()` up to the test days
        :param test_idx: dates to forecast
        :return: forecasts indexed by `test_idx`, in annualized percent
        """
        hdbg.dassert_is_not(self.params_, None, "Call fit() before predict()")
        rets = 100 * history.loc[: test_idx[-1], "log_ret"]
        model = arch.arch_model(
            rets, mean="Constant", vol="GARCH", p=1, o=self.o, q=1
        )
        res = model.fix(self.params_)
        # One forecast per day from the first test day, each for the next
        # `horizon` days.
        fcst = res.forecast(start=test_idx[0], horizon=self.horizon, reindex=False)
        var_sum = fcst.variance.sum(axis=1)
        # The daily variances are in percent^2, so the annualized volatility
        # over the horizon is sqrt(252 / horizon * sum of daily variances).
        vol = np.sqrt(_TRADING_DAYS / self.horizon * var_sum)
        return vol.loc[test_idx]

    def get_params(self) -> Dict[str, Any]:
        """
        Return the model order and the fitted parameters to log in MLflow.

        :return: dict of parameters
        """
        params: Dict[str, Any] = {
            "p": 1,
            "o": self.o,
            "q": 1,
            "horizon": self.horizon,
        }
        if self.params_ is not None:
            # MLflow param names can't contain brackets (e.g., "alpha[1]").
            params.update(
                {
                    k.replace("[", "").replace("]", ""): round(float(v), 6)
                    for k, v in self.params_.items()
                }
            )
        return params


def get_model(name: str) -> Any:
    """
    Build a volatility model from its name.

    :param name: one of "persistence", "har", "gbr", "garch", "gjr_garch"
    :return: an unfitted model with `fit()`, `predict()`, and `get_params()`
    """
    if name == "persistence":
        model = PersistenceModel()
    elif name == "har":
        model = SklearnVolModel(
            "har", sklearn.linear_model.LinearRegression(), FEATURES
        )
    elif name == "gbr":
        estimator = sklearn.ensemble.GradientBoostingRegressor(
            n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0
        )
        model = SklearnVolModel("gbr", estimator, FEATURES)
    elif name == "gjr_garch":
        model = GarchVolModel(o=1)
    else:
        hdbg.dassert_eq(name, "garch", "Unknown model")
        model = GarchVolModel()
    return model


MODEL_NAMES = ["persistence", "har", "gbr", "garch", "gjr_garch"]


# #############################################################################
# Walk-forward validation
# #############################################################################


def walk_forward(
    model: Any, df: pd.DataFrame, *, n_splits: int = 5, horizon: int = 5
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Evaluate a model with an expanding-window walk-forward validation.

    For each fold, the model is fit on all the days before the test period and
    evaluated on the test period, as in a real deployment where the model only
    sees the past. A gap of `horizon` days between train and test removes the
    train rows whose target overlaps the test period.

    :param model: model with `fit()` and `predict()`
    :param df: table from `build_vol_dataset()`
    :param n_splits: number of folds
    :param horizon: days in the target window, used as gap
    :return:
        - table with one row per fold: dates, sizes, RMSE, QLIKE
        - out-of-sample predictions of all the folds, indexed by date
    """
    splitter = sklearn.model_selection.TimeSeriesSplit(
        n_splits=n_splits, gap=horizon
    )
    rows = []
    preds = []
    for fold, (train_pos, test_pos) in enumerate(splitter.split(df)):
        train = df.iloc[train_pos]
        test_idx = df.index[test_pos]
        model.fit(train)
        y_pred = model.predict(df, test_idx)
        y_true = df.loc[test_idx, "target"]
        rows.append(
            {
                "fold": fold,
                "train_end": train.index[-1].date(),
                "test_start": test_idx[0].date(),
                "test_end": test_idx[-1].date(),
                "n_train": len(train),
                "n_test": len(test_idx),
                "rmse": rmse(y_true, y_pred),
                "qlike": qlike(y_true, y_pred),
            }
        )
        preds.append(y_pred)
    folds = pd.DataFrame(rows)
    y_pred_all = pd.concat(preds).rename("y_pred")
    return folds, y_pred_all


# #############################################################################
# MLflow helpers
# #############################################################################


class GarchPyfunc(mlflow.pyfunc.PythonModel):
    """
    Package a fitted GARCH(1,1) volatility model as an MLflow `pyfunc` model.

    `arch` has no MLflow flavor (unlike scikit-learn), so MLflow doesn't know
    how to save and load it. A `PythonModel` solves this: MLflow saves this
    object, and `predict()` defines how to use it.

    - Input: a DataFrame with the column `log_ret`, the daily log returns in
      date order
    - Output: for each day `t`, the forecast of the annualized volatility of
      days `t+1` to `t+horizon`
    """

    def __init__(
        self, params: Dict[str, float], horizon: int = 5, o: int = 0
    ) -> None:
        """
        Store the fitted parameters of the GARCH model.

        :param params: parameters from `GarchVolModel.params_`
        :param horizon: number of days in the forecast window
        :param o: order of the asymmetric term, 0 for GARCH and 1 for GJR-GARCH
        """
        # Store plain floats, which are easy to save.
        self.params = {k: float(v) for k, v in params.items()}
        self.horizon = horizon
        self.o = o

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: Any = None
    ) -> np.ndarray:
        """
        Forecast the volatility for each day of the input.

        :param context: MLflow context, unused since the model has no
            artifacts
        :param model_input: DataFrame with the column `log_ret`
        :param params: MLflow inference params, unused
        :return: forecasts, one per input row, in annualized percent
        """
        rets = 100 * model_input["log_ret"].reset_index(drop=True)
        model = arch.arch_model(
            rets, mean="Constant", vol="GARCH", p=1, o=self.o, q=1
        )
        res = model.fix(pd.Series(self.params))
        fcst = res.forecast(start=0, horizon=self.horizon, reindex=False)
        var_sum = fcst.variance.sum(axis=1)
        vol = np.sqrt(_TRADING_DAYS / self.horizon * var_sum)
        return vol.to_numpy()


class PersistencePyfunc(mlflow.pyfunc.PythonModel):
    """
    Package the persistence baseline as an MLflow `pyfunc` model.

    - Input: a DataFrame with the column `rv_w`, the last-week volatility
    - Output: the same values, as forecasts of the next-week volatility
    """

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: Any = None
    ) -> np.ndarray:
        """
        Forecast the next-week volatility as the last-week one.

        :param context: MLflow context, unused
        :param model_input: DataFrame with the column `rv_w`
        :param params: MLflow inference params, unused
        :return: forecasts, one per input row
        """
        return model_input["rv_w"].to_numpy()


def log_final_model(model: Any, df: pd.DataFrame) -> Any:
    """
    Fit a model on all the rows and log it as an MLflow model of the run.

    - scikit-learn models use the sklearn flavor, with a signature
    - GARCH models and the baseline have no flavor, so they are logged as
      custom `pyfunc` models, with a copy of this module in `code_paths`

    :param model: model from `get_model()`
    :param df: table from `build_vol_dataset()`
    :return: the `ModelInfo` of the logged model
    """
    model.fit(df)
    if isinstance(model, SklearnVolModel):
        X = df[model.features]
        info = mlflow.sklearn.log_model(
            model.estimator,
            name="model",
            signature=mlflow.models.infer_signature(X, model.estimator.predict(X)),
            input_example=X.head(3),
            # MLflow saves scikit-learn models with `skops`, which refuses to
            # save tree models unless their node storage is trusted: we trust it
            # since we fit the model ourselves.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    elif isinstance(model, GarchVolModel):
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=GarchPyfunc(model.params_.to_dict(), o=model.o),
            code_paths=[os.path.abspath(__file__)],
            input_example=df[["log_ret"]].head(30),
        )
    else:
        hdbg.dassert_isinstance(model, PersistenceModel)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=PersistencePyfunc(),
            code_paths=[os.path.abspath(__file__)],
            input_example=df[["rv_w"]].head(3),
        )
    return info


def _is_port_open(port: int) -> bool:
    """
    Check if a server is listening on a local port.

    :param port: port to check
    :return: True if a server accepts connections on the port
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def start_mlflow_ui(
    tracking_uri: str,
    *,
    port: int = 5000,
    artifact_root: str = "mlruns/artifacts",
    timeout_in_secs: int = 30,
) -> Optional[subprocess.Popen]:
    """
    Start the MLflow UI in the background, reading the given tracking store.

    Start it after the notebook has created the store (e.g., after
    `mlflow.set_experiment()`), otherwise the UI and the notebook may try to
    create the database tables at the same time and the UI fails.

    If a UI is already running on the port (e.g., started by another notebook
    of this dir), it is reused.

    :param tracking_uri: e.g., "sqlite:///mlruns/mlflow.db"
    :param port: port of the UI, forwarded by `docker_jupyter.sh`
    :param artifact_root: dir where the UI stores new artifacts
    :param timeout_in_secs: how long to wait for the UI to start
    :return: the process of the UI, or None if a UI was already running
    """
    if _is_port_open(port):
        _LOG.info("An MLflow UI is already running at http://localhost:%s", port)
        return None
    cmd = [
        "mlflow", "ui",
        "--host", "0.0.0.0",
        "--port", str(port),
        "--backend-store-uri", tracking_uri,
        "--default-artifact-root", artifact_root,
    ]
    proc = subprocess.Popen(cmd)
    # Wait until the server accepts connections, or fails.
    for _ in range(timeout_in_secs):
        if _is_port_open(port):
            _LOG.info("MLflow UI running at http://localhost:%s", port)
            return proc
        if proc.poll() is not None:
            break
        time.sleep(1)
    hdbg.dfatal("The MLflow UI did not start: check the output above")


def log_walk_forward(
    model_name: str,
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    data_name: str = "synthetic",
    log_model: bool = True,
) -> Tuple[str, pd.DataFrame]:
    """
    Run a walk-forward validation and log it to MLflow.

    - One parent run for the model, with:
      - The mean metrics across folds, and the Mincer-Zarnowitz regression of
        all the out-of-sample forecasts
      - The fold metrics, logged with `step=fold`, so the UI plots them as a
        curve across folds
      - A plot of the forecasts against the realized volatility
      - The model fit on all the rows, if `log_model`, with its URI in the
        tag `model_uri`
    - One nested run per fold, with the fold dates and metrics

    It is the same logic as `mlflow.API.ipynb`, wrapped in a function so that
    `mlflow.example.ipynb` and the `MLproject` entry point can reuse it.

    :param model_name: one of `MODEL_NAMES`
    :param df: table from `build_vol_dataset()`
    :param n_splits: number of walk-forward folds
    :param data_name: name of the data, logged as a tag
    :param log_model: log the model fit on all the rows
    :return:
        - id of the parent run
        - out-of-sample forecasts, with the columns `y_pred` and `fold`
    """
    model = get_model(model_name)
    splitter = sklearn.model_selection.TimeSeriesSplit(n_splits=n_splits, gap=5)
    rows = []
    preds = []
    with mlflow.start_run(run_name=model_name) as parent:
        mlflow.set_tags({"model": model_name, "data": data_name, "level": "parent"})
        mlflow.log_params({"model": model_name, "n_splits": n_splits})
        for fold, (train_pos, test_pos) in enumerate(splitter.split(df)):
            train = df.iloc[train_pos]
            test_idx = df.index[test_pos]
            with mlflow.start_run(run_name=f"{model_name}_fold{fold}", nested=True):
                mlflow.set_tags(
                    {"model": model_name, "data": data_name, "level": "fold"}
                )
                model.fit(train)
                y_pred = model.predict(df, test_idx)
                y_true = df.loc[test_idx, "target"]
                metrics = {
                    "rmse": rmse(y_true, y_pred),
                    "qlike": qlike(y_true, y_pred),
                }
                mlflow.log_params(
                    {
                        "fold": fold,
                        "train_end": str(train.index[-1].date()),
                        "test_start": str(test_idx[0].date()),
                        "test_end": str(test_idx[-1].date()),
                    }
                )
                mlflow.log_metrics(metrics)
            # Log the fold metrics in the parent run too, as a curve over folds.
            mlflow.log_metric("fold_rmse", metrics["rmse"], step=fold)
            mlflow.log_metric("fold_qlike", metrics["qlike"], step=fold)
            rows.append(metrics)
            preds.append(pd.DataFrame({"y_pred": y_pred, "fold": fold}))
        pred_df = pd.concat(preds)
        # Log the mean metrics and the forecast diagnostics of all the folds.
        mean = pd.DataFrame(rows).mean()
        mlflow.log_metrics({"mean_rmse": mean["rmse"], "mean_qlike": mean["qlike"]})
        y_true_all = df.loc[pred_df.index, "target"]
        mlflow.log_metrics(mincer_zarnowitz(y_true_all, pred_df["y_pred"]))
        fig = plot_forecasts(
            y_true_all,
            pred_df["y_pred"],
            label=f"{model_name} forecast",
            title=f"Out-of-sample forecasts of {model_name} ({data_name})",
        )
        mlflow.log_figure(fig, f"{model_name}_forecast.png")
        plt.close(fig)
        if log_model:
            info = log_final_model(model, df)
            # Save the URI of the model, used to register it later.
            mlflow.set_tag("model_uri", info.model_uri)
            # Log the parameters of the model fit on all the rows.
            mlflow.log_params(
                {f"model__{k}": v for k, v in model.get_params().items()}
            )
    return parent.info.run_id, pred_df


# #############################################################################
# Calm and crisis periods
# #############################################################################


def compute_regime_errors(
    df: pd.DataFrame, preds: Dict[str, pd.DataFrame], *, vix_threshold: float
) -> pd.DataFrame:
    """
    Compute the forecast errors by model, fold, and market regime.

    A day is in the "crisis" regime if the VIX closes at or above
    `vix_threshold`, and in the "calm" regime otherwise. The VIX is known at
    the forecast day, so the regime can be used to choose a model in real time.

    :param df: table from `build_vol_dataset()`
    :param preds: model name -> forecasts from `log_walk_forward()`
    :param vix_threshold: VIX level that separates the 2 regimes
    :return: one row per model, fold, and regime, with the number of days,
        RMSE, and QLIKE
    """
    rows = []
    for model_name, pred_df in preds.items():
        data = pred_df.join(df[["target", "vix"]])
        data["regime"] = np.where(data["vix"] >= vix_threshold, "crisis", "calm")
        for (fold, regime), grp in data.groupby(["fold", "regime"]):
            rows.append(
                {
                    "model": model_name,
                    "fold": fold,
                    "regime": regime,
                    "n_days": len(grp),
                    "rmse": rmse(grp["target"], grp["y_pred"]),
                    "qlike": qlike(grp["target"], grp["y_pred"]),
                }
            )
    return pd.DataFrame(rows)


# #############################################################################
# Plots
# #############################################################################


def plot_target_and_vix(df: pd.DataFrame, *, title: str) -> plt.Figure:
    """
    Plot the next-week realized volatility and the VIX over time.

    :param df: table from `build_vol_dataset()`
    :param title: title of the plot
    :return: the figure
    """
    fig, ax = plt.subplots(figsize=(10, 3))
    df["target"].plot(ax=ax, lw=1, label="realized vol of the next 5 days")
    df["vix"].plot(ax=ax, lw=1, alpha=0.7, label="VIX")
    ax.set_ylabel("Annualized vol (%)")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_forecasts(
    y_true: pd.Series, y_pred: pd.Series, *, label: str, title: str
) -> plt.Figure:
    """
    Plot the out-of-sample forecasts against the realized volatility.

    :param y_true: realized volatility
    :param y_pred: forecast volatility, aligned with `y_true`
    :param label: name of the model, used in the legend
    :param title: title of the plot
    :return: the figure
    """
    fig, ax = plt.subplots(figsize=(10, 3))
    y_true.plot(ax=ax, lw=1, label="realized")
    y_pred.plot(ax=ax, lw=1, label=label)
    ax.set_ylabel("Annualized vol (%)")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_regime_errors(errors: pd.DataFrame, *, metric: str = "rmse") -> plt.Figure:
    """
    Plot the error of each model by fold, in the calm and crisis regimes.

    :param errors: table from `compute_regime_errors()`
    :param metric: "rmse" or "qlike"
    :return: the figure, with one panel per regime
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=False)
    for ax, regime in zip(axes, ["calm", "crisis"]):
        table = errors[errors["regime"] == regime].pivot(
            index="fold", columns="model", values=metric
        )
        table.plot.bar(ax=ax, rot=0)
        ax.set_title(f"{metric.upper()} by fold: {regime} days")
        ax.set_xlabel("Fold")
        ax.set_ylabel(metric.upper())
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
