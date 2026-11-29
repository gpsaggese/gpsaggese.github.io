"""
Utility functions for the "Learn Kats in 60 Minutes" tutorial.

The notebooks `kats.API.ipynb` and `kats.example.ipynb` keep the Kats API calls
and the narrative in the cells. Everything that is plumbing lives here: loading
and cleaning prices, thin wrappers that give every model the same output
format, the metrics, the rolling-origin backtest, and the plots.

Import as:

import kats_utils as utils
"""

import contextlib
import importlib.metadata
import inspect
import json
import logging
import os
import warnings
from typing import Any, Dict, Iterator, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import scipy.stats
import statsmodels.tsa.stattools as stattools
import tqdm
from kats.consts import TimeSeriesData
from kats.models.arima import ARIMAModel, ARIMAParams
from kats.models.ml_ar import MLARModel, MLARParams
from kats.models.prophet import ProphetModel, ProphetParams

import helpers.hdbg as hdbg
import helpers.hintrospection as hintros
import helpers.hnotebook as hnotebo
import helpers.hprint as hprint

_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    Importing Kats leaves two traces on the root logger that this function
    cleans up: a default handler, which makes `hdbg.init_logger()` skip its own
    setup, and an `INFO` level, under which Kats logs every step it takes.

    :param notebook_log: logger owned by the notebook
    """
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)
    # The notebook and utils loggers print directly, so they are not affected.
    root_logger.setLevel(logging.WARNING)


# #############################################################################
# Constants
# #############################################################################


# Column names that `TimeSeriesData` expects.
TIME_COL = "time"
VALUE_COL = "value"

# Pandas frequency aliases: business days (Monday to Friday), weeks ending on
# Friday, and calendar months.
BUSINESS_DAY = "B"
WEEKLY = "W-FRI"
MONTHLY = "M"

# Names of the models, used as keys in dictionaries and tables.
NAIVE = "Naive"
ARIMA = "ARIMA"
PROPHET = "Prophet"

# Columns of the forecast frame that every `forecast_*()` function returns.
_FORECAST_COLS = [TIME_COL, "fcst", "fcst_lower", "fcst_upper"]


# #############################################################################
# Kats introspection
# #############################################################################


# Repository that holds the Kats source code.
_KATS_REPO_URL = "https://github.com/facebookresearch/Kats"


def get_kats_commit() -> str:
    """
    Return the git commit of the installed Kats.

    `pip` records the commit when it installs from GitHub, as the `Dockerfile`
    does. When the record is missing, fall back to the `main` branch.

    :return: commit hash, or `main` if the install does not record one
    """
    commit = "main"
    try:
        raw = importlib.metadata.distribution("kats").read_text(
            "direct_url.json"
        )
        if raw is not None:
            commit = json.loads(raw)["vcs_info"]["commit_id"]
    except (importlib.metadata.PackageNotFoundError, KeyError):
        _LOG.debug("No commit recorded for the installed Kats")
    return commit


def get_kats_source_link(obj: Any) -> str:
    """
    Return the GitHub link to the definition of a Kats class or function.

    The link points at the commit that is installed, so the line number matches
    the code that runs. `hintros.get_link_to_code()` cannot be used here because
    it needs a git checkout, while Kats is installed with `pip`.

    :param obj: class or function defined in the `kats` package
    :return: URL of the file and line where `obj` is defined
    """
    module = obj.__module__
    hdbg.dassert(
        module.startswith("kats."), "'%s' is not defined in Kats", module
    )
    _, line = inspect.getsourcelines(obj)
    path = module.replace(".", "/") + ".py"
    return f"{_KATS_REPO_URL}/blob/{get_kats_commit()}/{path}#L{line}"


def print_kats_obj_info(obj: Any) -> None:
    """
    Display the public interface of a Kats class and link to its source.

    Same output as `hintros.print_obj_info()`, with the link built by
    `get_kats_source_link()`.

    :param obj: class defined in the `kats` package
    """
    try:
        from IPython.display import Markdown, display
    except ImportError:
        display = print  # type: ignore
        Markdown = lambda x: x  # noqa: E731
    display(Markdown(hintros.get_public_methods_as_str(obj, use_markdown=True)))
    print(get_kats_source_link(obj))


# #############################################################################
# Data loading and preprocessing
# #############################################################################


def get_default_data_path() -> str:
    """
    Return the path of the Tesla prices that ship with the tutorial.

    :return: absolute path of `data/TSLA.csv`
    """
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    return os.path.join(data_dir, "TSLA.csv")


def load_prices(path: str) -> pd.DataFrame:
    """
    Load a daily price file with a `Date` column and sort it by date.

    The file is the Kaggle "Tesla Stock Data from 2010 to 2020" CSV (it
    actually runs until 2021-10-14), with columns `Date, Open, High, Low,
    Close, Adj Close, Volume`.

    :param path: path of the CSV file
    :return: prices sorted by date, with `Date` parsed as a timestamp
    """
    _LOG.debug(hprint.to_str("path"))
    hdbg.dassert_file_exists(path)
    df = pd.read_csv(path, parse_dates=["Date"])
    hdbg.dassert_is_subset(
        ["Date", "Close"], df.columns.tolist(), "Price file needs these columns"
    )
    hdbg.dassert(df["Date"].is_unique, "Each trading day must appear only once")
    df = df.sort_values("Date").reset_index(drop=True)
    _LOG.info(
        "Loaded '%d' rows from '%s' to '%s'",
        len(df),
        df["Date"].min().date(),
        df["Date"].max().date(),
    )
    return df


def to_business_day_series(
    df: pd.DataFrame, *, column: str = "Close"
) -> pd.Series:
    """
    Put a price column on a regular business-day grid.

    The market is closed on holidays, so the raw file skips some business days.
    ARIMA needs a regular grid, so every missing business day gets the last
    close carried forward (the price did not change while the market was
    closed). Observations dated on a weekend are dropped, since the grid only
    holds business days.

    :param df: prices with a `Date` column, as returned by `load_prices()`
    :param column: price column to use
    :return: series indexed by business day, without gaps
    """
    _LOG.debug(hprint.to_str("column"))
    series = df.set_index("Date")[column]
    business_days = pd.bdate_range(series.index.min(), series.index.max())
    # Reindexing introduces NaNs exactly on the days the market was closed.
    series = series.reindex(business_days)
    num_filled = int(series.isna().sum())
    _LOG.info(
        "Carried the last close forward over '%d' non-trading business days",
        num_filled,
    )
    series = series.ffill()
    series.name = column
    return series


def resample_series(series: pd.Series, freq: str) -> pd.Series:
    """
    Aggregate a business-day price series to a coarser interval.

    Each period keeps its last price, which is the closing price of the week or
    the month. The last period is dropped when the data stops before it ends,
    since its last value is not the closing price of that period.

    :param series: prices indexed by business day
    :param freq: pandas alias of the interval, e.g., `WEEKLY` or `MONTHLY`
    :return: series indexed by the end of each complete period
    """
    _LOG.debug(hprint.to_str("freq"))
    out = series.resample(freq).last()
    # The label of a period is its end, so a label after the last observation
    # means the period is incomplete.
    if out.index[-1] > series.index[-1]:
        out = out.iloc[:-1]
    _LOG.info(
        "Resampled '%d' points to '%d' points of '%s'",
        len(series),
        len(out),
        freq,
    )
    return out


def list_price_files(data_dir: str) -> Dict[str, str]:
    """
    Find the price files in a directory, one per ticker.

    The ticker is the name of the file without the extension, so `TSLA.csv`
    holds the prices of `TSLA`. To add a stock, drop its CSV in the directory.

    :param data_dir: directory with files in the format of `load_prices()`
    :return: path of each file, keyed by ticker and sorted by ticker
    """
    hdbg.dassert_dir_exists(data_dir)
    files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
    paths = {
        os.path.splitext(f)[0].upper(): os.path.join(data_dir, f) for f in files
    }
    # Sort by ticker, since the sort order of the file names depends on case.
    return dict(sorted(paths.items()))


def to_timeseries_data(series: pd.Series) -> TimeSeriesData:
    """
    Convert a pandas series with a datetime index into `TimeSeriesData`.

    :param series: values indexed by timestamp
    :return: Kats time series with columns `time` and `value`
    """
    df = pd.DataFrame({TIME_COL: series.index, VALUE_COL: series.values})
    return TimeSeriesData(df)


def split_train_test(
    series: pd.Series, horizon: int
) -> Tuple[pd.Series, pd.Series]:
    """
    Split a series chronologically, keeping the last `horizon` points as test.

    A random split would leak the future into the training set, so the test
    set is always the most recent block.

    :param series: values indexed by timestamp
    :param horizon: number of points in the test set
    :return: training series and test series
    """
    _LOG.debug(hprint.to_str("horizon"))
    hdbg.dassert_lt(0, horizon, "Horizon must be positive")
    hdbg.dassert_lt(horizon, len(series), "Horizon must leave training data")
    train = series.iloc[:-horizon]
    test = series.iloc[-horizon:]
    _LOG.info(
        "Train '%s' to '%s' (%d points), test '%s' to '%s' (%d points)",
        train.index[0].date(),
        train.index[-1].date(),
        len(train),
        test.index[0].date(),
        test.index[-1].date(),
        len(test),
    )
    return train, test


def check_stationarity(series: pd.Series) -> pd.DataFrame:
    """
    Run the augmented Dickey-Fuller test on a series and on its differences.

    A p-value below 0.05 rejects the unit root, i.e., the series is stationary.
    ARIMA needs a stationary series, and the differencing order `d` is the
    number of differences needed to get there.

    :param series: values indexed by timestamp
    :return: one row each for the level and the first difference, with the test
        statistic, the p-value, and a flag for stationarity at the 5% level
    """
    rows = []
    for name, values in [
        ("level", series),
        ("first difference", series.diff().dropna()),
    ]:
        statistic, p_value = stattools.adfuller(values)[:2]
        rows.append(
            {
                "series": name,
                "adf_statistic": statistic,
                "p_value": p_value,
                "stationary_at_5pct": p_value < 0.05,
            }
        )
    return pd.DataFrame(rows).set_index("series")


def make_synthetic_series(
    *, num_periods: int = 365, freq: str = "D", seed: int = 0
) -> pd.Series:
    """
    Generate a small series with a trend, a weekly pattern, and noise.

    The API notebook uses it so every Kats model has something to find and the
    notebook runs in seconds.

    :param num_periods: number of points
    :param freq: pandas frequency alias of the index
    :param seed: seed of the noise
    :return: series indexed by timestamp, starting on 2020-01-01
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2020-01-01", periods=num_periods, freq=freq)
    t = np.arange(num_periods)
    trend = 50 + 0.1 * t
    weekly = 3 * np.sin(2 * np.pi * t / 7)
    noise = rng.normal(0, 1, num_periods)
    return pd.Series(trend + weekly + noise, index=index, name="value")


# #############################################################################
# Forecasting wrappers
# #############################################################################


@contextlib.contextmanager
def quiet_model_logs() -> Iterator[None]:
    """
    Silence the convergence warnings and the Stan logs while a model fits.

    Both are expected during a backtest and would bury the results. Use it as
    `with utils.quiet_model_logs(): model.fit()`.
    """
    names = ["prophet", "cmdstanpy"]
    previous = {name: logging.getLogger(name).level for name in names}
    for name in names:
        logging.getLogger(name).setLevel(logging.ERROR)
    # `cmdstanpy` resets its own level to DEBUG at every fit when its logger has
    # no handler, so a no-op handler keeps the level we set.
    null_handler = logging.NullHandler()
    logging.getLogger("cmdstanpy").addHandler(null_handler)
    # Restore the log settings even if the fit raises.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.getLogger("cmdstanpy").removeHandler(null_handler)
        for name, level in previous.items():
            logging.getLogger(name).setLevel(level)


def _forecast_index(
    train: pd.Series, horizon: int, *, freq: str = BUSINESS_DAY
) -> pd.DatetimeIndex:
    """
    Return the next `horizon` periods after the end of the training set.

    :param train: training series on a regular grid
    :param horizon: number of periods to forecast
    :param freq: pandas alias of the grid
    :return: dates of the forecast
    """
    index = pd.date_range(train.index[-1], periods=horizon + 1, freq=freq)
    # Drop the first date, which is the last training day.
    return index[1:]


def forecast_naive(
    train: pd.Series,
    horizon: int,
    *,
    interval_level: float = 0.95,
    freq: str = BUSINESS_DAY,
) -> pd.DataFrame:
    """
    Forecast with the last observed value, i.e., a random walk without drift.

    Stock prices are close to a random walk, so this is the bar that any model
    has to clear. The interval widens as `sigma * sqrt(h)`, where `sigma` is the
    standard deviation of the changes between two points of the training set.

    :param train: training series on a regular grid
    :param horizon: number of periods to forecast
    :param interval_level: probability mass of the prediction interval
    :param freq: pandas alias of the grid
    :return: frame with columns `time, fcst, fcst_lower, fcst_upper`
    """
    _LOG.debug(hprint.to_str("horizon interval_level freq"))
    last_value = train.iloc[-1]
    sigma = train.diff().std()
    steps = np.arange(1, horizon + 1)
    z = scipy.stats.norm.ppf(0.5 + interval_level / 2)
    half_width = z * sigma * np.sqrt(steps)
    return pd.DataFrame(
        {
            TIME_COL: _forecast_index(train, horizon, freq=freq),
            "fcst": last_value,
            "fcst_lower": last_value - half_width,
            "fcst_upper": last_value + half_width,
        }
    )[_FORECAST_COLS]


def select_arima_order(
    train: pd.Series, *, d: int = 1, max_p: int = 2, max_q: int = 2
) -> Tuple[int, int, int]:
    """
    Pick the ARIMA order `(p, d, q)` with the lowest AIC on the training set.

    The AIC rewards fit and penalizes the number of parameters, so it guards
    against picking the biggest model. Only the training data is used, so the
    choice cannot see the test set.

    :param train: training series on a business-day grid
    :param d: differencing order, fixed (see `check_stationarity()`)
    :param max_p: largest autoregressive order to try
    :param max_q: largest moving-average order to try
    :return: the order `(p, d, q)` with the lowest AIC
    """
    _LOG.debug(hprint.to_str("d max_p max_q"))
    ts = to_timeseries_data(train)
    best_aic = np.inf
    best_order = (0, d, 0)
    with quiet_model_logs():
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                model = ARIMAModel(ts, ARIMAParams(p=p, d=d, q=q))
                model.fit()
                aic = model.model.aic
                _LOG.debug("order=%s aic=%.1f", (p, d, q), aic)
                if aic < best_aic:
                    best_aic = aic
                    best_order = (p, d, q)
    _LOG.info("Selected ARIMA order '%s' with AIC '%.1f'", best_order, best_aic)
    return best_order


def forecast_arima(
    train: pd.Series,
    horizon: int,
    *,
    order: Tuple[int, int, int],
    interval_level: float = 0.95,
    freq: str = BUSINESS_DAY,
) -> pd.DataFrame:
    """
    Fit a Kats `ARIMAModel` and forecast the next `horizon` periods.

    The point forecast comes from Kats. The prediction interval is recomputed
    from the fitted statsmodels results because Kats ignores its `alpha`
    argument and always returns a 95% interval.

    :param train: training series on a regular grid
    :param horizon: number of periods to forecast
    :param order: ARIMA order `(p, d, q)`
    :param interval_level: probability mass of the prediction interval
    :param freq: pandas alias of the grid
    :return: frame with columns `time, fcst, fcst_lower, fcst_upper`
    """
    _LOG.debug(hprint.to_str("horizon order interval_level freq"))
    p, d, q = order
    ts = to_timeseries_data(train)
    with quiet_model_logs():
        model = ARIMAModel(ts, ARIMAParams(p=p, d=d, q=q))
        model.fit()
        forecast = model.predict(steps=horizon, freq=freq)
    # `ARIMAModel.predict()` accepts `alpha` but never uses it: the interval it
    # returns is always 95%. Rebuild the bounds from the fitted statsmodels
    # results (`model.model`) so that `interval_level` is respected.
    bounds = model.model.get_forecast(horizon, signal_only=False).summary_frame(
        alpha=1 - interval_level
    )
    forecast["fcst_lower"] = bounds["mean_ci_lower"].to_numpy()
    forecast["fcst_upper"] = bounds["mean_ci_upper"].to_numpy()
    return _check_forecast(forecast, train, horizon, freq=freq)


def forecast_prophet(
    train: pd.Series,
    horizon: int,
    *,
    interval_level: float = 0.95,
    yearly_seasonality: bool = True,
    weekly_seasonality: bool = True,
    freq: str = BUSINESS_DAY,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Fit a Kats `ProphetModel` and forecast the next `horizon` periods.

    Prophet defaults to an 80% interval and ARIMA to 95%, so the level is set
    explicitly to make the two intervals comparable.

    Prophet draws its interval by simulation with the global numpy generator, so
    the bounds change from run to run unless the generator is seeded. The point
    forecast does not depend on the seed.

    :param train: training series on a regular grid
    :param horizon: number of periods to forecast
    :param interval_level: probability mass of the prediction interval
    :param yearly_seasonality: fit a yearly seasonal component
    :param weekly_seasonality: fit a weekly seasonal component, which needs
        daily data
    :param freq: pandas alias of the grid
    :param seed: seed of the numpy generator that simulates the interval
    :return: frame with columns `time, fcst, fcst_lower, fcst_upper`
    """
    _LOG.debug(
        hprint.to_str(
            "horizon interval_level yearly_seasonality weekly_seasonality freq "
            "seed"
        )
    )
    ts = to_timeseries_data(train)
    params = ProphetParams(
        interval_width=interval_level,
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
    )
    np.random.seed(seed)
    with quiet_model_logs():
        model = ProphetModel(ts, params)
        model.fit()
        forecast = model.predict(steps=horizon, freq=freq)
    return _check_forecast(forecast, train, horizon, freq=freq)


def _check_forecast(
    forecast: pd.DataFrame,
    train: pd.Series,
    horizon: int,
    *,
    freq: str = BUSINESS_DAY,
) -> pd.DataFrame:
    """
    Check that a Kats forecast covers the expected days and has the right shape.

    :param forecast: output of a Kats `predict()` call
    :param train: training series the model was fitted on
    :param horizon: number of periods that were requested
    :param freq: pandas alias of the grid
    :return: the forecast with the standard columns
    """
    hdbg.dassert_eq(len(forecast), horizon, "Forecast has the wrong length")
    expected = _forecast_index(train, horizon, freq=freq)
    hdbg.dassert(
        (forecast[TIME_COL].values == expected.values).all(),
        "Forecast dates must follow the training set on the grid",
    )
    return forecast[_FORECAST_COLS].reset_index(drop=True)


def _exp_forecast(forecast: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a forecast of log prices back to prices.

    :param forecast: frame with columns `time, fcst, fcst_lower, fcst_upper`
    :return: the same frame with the forecast columns exponentiated
    """
    out = forecast.copy()
    for col in ["fcst", "fcst_lower", "fcst_upper"]:
        out[col] = np.exp(out[col])
    return out


def forecast_all(
    train: pd.Series,
    horizon: int,
    *,
    arima_order: Tuple[int, int, int],
    interval_level: float = 0.95,
    freq: str = BUSINESS_DAY,
    log_scale: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Forecast the same horizon with the naive baseline, ARIMA, and Prophet.

    Prophet fits a weekly pattern only on daily data, so the weekly component
    is switched off for any other interval.

    :param train: training series on a regular grid
    :param horizon: number of periods to forecast
    :param arima_order: ARIMA order `(p, d, q)`
    :param interval_level: probability mass of the prediction intervals
    :param freq: pandas alias of the grid
    :param log_scale: fit the models on the log of the prices and convert the
        forecasts back to prices. The price changes of a stock grow with its
        price, which only the log removes
    :return: forecast frame of each model, keyed by model name, in prices
    """
    hdbg.dassert((train > 0).all() or not log_scale, "Log needs positive prices")
    data = np.log(train) if log_scale else train
    forecasts = {
        NAIVE: forecast_naive(
            data, horizon, interval_level=interval_level, freq=freq
        ),
        ARIMA: forecast_arima(
            data,
            horizon,
            order=arima_order,
            interval_level=interval_level,
            freq=freq,
        ),
        PROPHET: forecast_prophet(
            data,
            horizon,
            interval_level=interval_level,
            weekly_seasonality=freq == BUSINESS_DAY,
            freq=freq,
        ),
    }
    if log_scale:
        forecasts = {name: _exp_forecast(f) for name, f in forecasts.items()}
    return forecasts


def forecast_mlar(
    frame: pd.DataFrame,
    horizon: int,
    *,
    target: str = "Close",
    covariate: Optional[str] = None,
    input_window: int = 20,
    covariate_window: int = 10,
    freq: str = BUSINESS_DAY,
) -> pd.DataFrame:
    """
    Train a Kats `MLARModel` and forecast the next `horizon` periods.

    `MLARModel` is a LightGBM regressor over lagged values. Besides the lags of
    the target, it can read the lags of a covariate, such as the trading
    volume. The covariate is only read up to the end of the training set.

    :param frame: training data indexed by time, with the target column and the
        covariate column
    :param horizon: number of periods to forecast
    :param target: column to forecast
    :param covariate: column whose past values are used as features, if any
    :param input_window: number of lags of the target
    :param covariate_window: number of lags of the covariate
    :param freq: pandas alias of the grid
    :return: frame with columns `time, fcst`, with no interval since MLAR does
        not give one
    """
    _LOG.debug(hprint.to_str("horizon target covariate input_window freq"))
    columns = [target] if covariate is None else [target, covariate]
    ts = TimeSeriesData(frame[columns].rename_axis(TIME_COL).reset_index())
    kwargs = {}
    if covariate is not None:
        kwargs["cov_history_input_windows"] = {covariate: covariate_window}
    params = MLARParams(
        target_variable=target,
        horizon=horizon,
        input_window=input_window,
        freq=freq,
        **kwargs,
    )
    model = MLARModel(params)
    with quiet_model_logs():
        model.train([ts])
        output = model.predict()
    forecast = output[0].rename(columns={"forecast": "fcst"})
    forecast = forecast[[TIME_COL, "fcst"]].reset_index(drop=True)
    expected = _forecast_index(frame[target], horizon, freq=freq)
    hdbg.dassert(
        (forecast[TIME_COL].values == expected.values).all(),
        "Forecast dates must follow the training set on the grid",
    )
    return forecast


# #############################################################################
# Evaluation
# #############################################################################


def compute_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Compute the mean absolute error, in the units of the series (dollars).

    :param actual: observed values
    :param predicted: forecast values
    :return: mean of `|actual - predicted|`
    """
    hdbg.dassert_eq(len(actual), len(predicted), "Lengths must match")
    return float(np.mean(np.abs(actual - predicted)))


def compute_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Compute the root mean squared error, which punishes large misses more.

    :param actual: observed values
    :param predicted: forecast values
    :return: square root of the mean of `(actual - predicted)^2`
    """
    hdbg.dassert_eq(len(actual), len(predicted), "Lengths must match")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def compute_coverage(actual: np.ndarray, forecast: pd.DataFrame) -> float:
    """
    Compute the share of observed values that fall inside the interval.

    A well-calibrated 95% interval covers about 95% of the points.

    :param actual: observed values
    :param forecast: frame with `fcst_lower` and `fcst_upper`
    :return: fraction of points between the lower and the upper bound
    """
    inside = (actual >= forecast["fcst_lower"].values) & (
        actual <= forecast["fcst_upper"].values
    )
    return float(np.mean(inside))


def evaluate_forecasts(
    actual: pd.Series, forecasts: Dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Compare the forecasts of several models on the same test set.

    :param actual: observed test values indexed by timestamp
    :param forecasts: forecast frame of each model, keyed by model name
    :return: one row per model, sorted by MAE, with MAE, RMSE, the MAE ratio to
        the naive baseline (below 1 means better than the baseline), and the
        interval coverage
    """
    hdbg.dassert_in(NAIVE, forecasts, "The naive baseline is the reference")
    y = actual.values
    naive_mae = compute_mae(y, forecasts[NAIVE]["fcst"].values)
    rows = {}
    for name, forecast in forecasts.items():
        hdbg.dassert(
            (forecast[TIME_COL].values == actual.index.values).all(),
            "Forecast and test dates must match for '%s'",
            name,
        )
        mae = compute_mae(y, forecast["fcst"].values)
        rows[name] = {
            "MAE": mae,
            "RMSE": compute_rmse(y, forecast["fcst"].values),
            "MAE / naive MAE": mae / naive_mae,
            "interval coverage": compute_coverage(y, forecast),
        }
    return pd.DataFrame(rows).T.sort_values("MAE")


def rolling_origin_evaluation(
    series: pd.Series,
    horizon: int,
    *,
    num_origins: int,
    arima_order: Tuple[int, int, int],
    interval_level: float = 0.95,
    freq: str = BUSINESS_DAY,
    log_scale: bool = False,
) -> pd.DataFrame:
    """
    Backtest the models on consecutive test windows, refitting at each origin.

    A single test window is a coin flip: a model that extrapolates an uptrend
    wins when the price rises and loses when it falls. Walking back through
    `num_origins` non-overlapping windows of `horizon` days shows which result
    holds up. At each origin the models see only the data before it.

    :param series: values indexed by timestamp, on a regular grid
    :param horizon: number of periods in each test window
    :param num_origins: number of windows, ending at the end of the series
    :param arima_order: ARIMA order `(p, d, q)`, kept fixed across origins
    :param interval_level: probability mass of the prediction intervals
    :param freq: pandas alias of the grid
    :param log_scale: fit the models on log prices, see `forecast_all()`
    :return: one row per origin and model, with the origin, the price change
        over the window, MAE, RMSE, the MAE ratio to the naive baseline, and
        the interval coverage
    """
    _LOG.debug(hprint.to_str("horizon num_origins arima_order"))
    hdbg.dassert_lt(0, num_origins, "Need at least one origin")
    # Index of the first test point of each window, oldest first.
    first_test = [len(series) - horizon * k for k in range(num_origins, 0, -1)]
    hdbg.dassert_lt(
        0, first_test[0], "Series is too short for '%d' windows", num_origins
    )
    rows: List[Dict[str, object]] = []
    for start in tqdm.tqdm(first_test, desc="Origins"):
        train = series.iloc[:start]
        test = series.iloc[start : start + horizon]
        forecasts = forecast_all(
            train,
            horizon,
            arima_order=arima_order,
            interval_level=interval_level,
            freq=freq,
            log_scale=log_scale,
        )
        metrics = evaluate_forecasts(test, forecasts)
        change_pct = 100 * (test.iloc[-1] / train.iloc[-1] - 1)
        for name, row in metrics.iterrows():
            rows.append(
                {
                    "origin": train.index[-1],
                    "price change (%)": change_pct,
                    "model": name,
                    **row.to_dict(),
                }
            )
    return pd.DataFrame(rows)


def summarize_rolling_evaluation(results: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize a rolling-origin backtest with one row per model.

    The MAE of different origins is not comparable in dollars (Tesla moved from
    about 5 to 800), so the summary uses ratios and counts.

    :param results: output of `rolling_origin_evaluation()`
    :return: for each model, the mean MAE ratio to the naive baseline, the share
        of windows where it beats the baseline, the share of windows where it
        beats ARIMA, and the mean interval coverage
    """
    mae = results.pivot(index="origin", columns="model", values="MAE")
    summary = pd.DataFrame(
        {
            "mean MAE / naive MAE": results.groupby("model")[
                "MAE / naive MAE"
            ].mean(),
            "windows beating naive (%)": 100 * mae.lt(mae[NAIVE], axis=0).mean(),
            "windows beating ARIMA (%)": 100 * mae.lt(mae[ARIMA], axis=0).mean(),
            "mean interval coverage": results.groupby("model")[
                "interval coverage"
            ].mean(),
        }
    )
    # A model cannot beat itself, so the diagonal entries are not meaningful.
    summary.loc[NAIVE, "windows beating naive (%)"] = np.nan
    summary.loc[ARIMA, "windows beating ARIMA (%)"] = np.nan
    return summary.loc[[NAIVE, ARIMA, PROPHET]]


def rolling_origin_mlar(
    frame: pd.DataFrame,
    horizon: int,
    *,
    num_origins: int,
    covariate: str,
    target: str = "Close",
    input_window: int = 20,
    covariate_window: int = 10,
    freq: str = BUSINESS_DAY,
) -> pd.DataFrame:
    """
    Backtest `MLARModel` with and without a covariate on consecutive windows.

    The windows are the ones of `rolling_origin_evaluation()`, so the ratios are
    comparable with the ones of the other models.

    :param frame: data indexed by time, with the target and covariate columns
    :param horizon: number of periods in each test window
    :param num_origins: number of windows, ending at the end of the data
    :param covariate: column whose past values are the extra features
    :param target: column to forecast
    :param input_window: number of lags of the target
    :param covariate_window: number of lags of the covariate
    :param freq: pandas alias of the grid
    :return: one row per origin and variant, with the origin, the variant name,
        the MAE, and the MAE ratio to the naive baseline
    """
    _LOG.debug(hprint.to_str("horizon num_origins covariate target"))
    hdbg.dassert_lt(0, num_origins, "Need at least one origin")
    first_test = [len(frame) - horizon * k for k in range(num_origins, 0, -1)]
    hdbg.dassert_lt(
        0, first_test[0], "Data is too short for '%d' windows", num_origins
    )
    variants = {"MLAR": None, f"MLAR + {covariate}": covariate}
    rows: List[Dict[str, object]] = []
    for start in tqdm.tqdm(first_test, desc="Origins"):
        train = frame.iloc[:start]
        test = frame[target].iloc[start : start + horizon]
        naive = forecast_naive(train[target], horizon, freq=freq)
        naive_mae = compute_mae(test.values, naive["fcst"].values)
        for name, cov in variants.items():
            forecast = forecast_mlar(
                train,
                horizon,
                target=target,
                covariate=cov,
                input_window=input_window,
                covariate_window=covariate_window,
                freq=freq,
            )
            mae = compute_mae(test.values, forecast["fcst"].values)
            rows.append(
                {
                    "origin": train.index[-1],
                    "model": name,
                    "MAE": mae,
                    "MAE / naive MAE": mae / naive_mae,
                }
            )
    return pd.DataFrame(rows)


def backtest_prices(
    series: pd.Series,
    *,
    horizon: int,
    num_origins: int,
    freq: str = BUSINESS_DAY,
    log_scale: bool = False,
) -> pd.DataFrame:
    """
    Pick the ARIMA order, run the rolling backtest, and summarize it.

    The order is chosen on the data before the first test window, so the choice
    cannot see any of the windows.

    :param series: prices indexed by time, on a regular grid
    :param horizon: number of periods in each test window
    :param num_origins: number of windows, ending at the end of the series
    :param freq: pandas alias of the grid
    :param log_scale: fit the models on log prices, see `forecast_all()`
    :return: summary with one row per model, see
        `summarize_rolling_evaluation()`
    """
    held_out = horizon * num_origins
    hdbg.dassert_lt(held_out, len(series), "No data left to pick the order")
    order = select_arima_order(series.iloc[:-held_out])
    results = rolling_origin_evaluation(
        series,
        horizon,
        num_origins=num_origins,
        arima_order=order,
        freq=freq,
        log_scale=log_scale,
    )
    return summarize_rolling_evaluation(results)


# #############################################################################
# Plots
# #############################################################################


def plot_series(
    series: pd.Series,
    *,
    title: str = "",
    figsize: Tuple[float, float] = (12, 3.5),
) -> None:
    """
    Plot a time series as a line.

    :param series: series to plot, indexed by time
    :param title: title of the plot
    :param figsize: size of the figure
    """
    _, ax = plt.subplots(figsize=figsize)
    ax.plot(series.index, series.to_numpy(), color="tab:blue")
    ax.set_title(title)
    ax.set_ylabel(series.name if series.name is not None else "value")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_forecasts(
    train: pd.Series,
    test: pd.Series,
    forecasts: Dict[str, pd.DataFrame],
    *,
    num_history: int = 120,
    ylabel: str = "Close price ($)",
    figsize: Tuple[float, float] = (16, 4.5),
) -> None:
    """
    Plot history, actual test values, and each forecast with its interval.

    There is one panel per model, all on the same y axis so the panels can be
    compared by eye.

    :param train: training series
    :param test: observed test values
    :param forecasts: forecast frame of each model, keyed by model name
    :param num_history: number of training points to show before the forecast
    :param ylabel: label of the y axis
    :param figsize: figure size as `(width, height)`
    """
    fig, axes = plt.subplots(
        1, len(forecasts), figsize=figsize, sharey=True, squeeze=False
    )
    for ax, (name, forecast) in zip(axes[0], forecasts.items()):
        ax.plot(train.tail(num_history), color="gray", label="history")
        ax.plot(test, color="black", label="actual")
        ax.plot(forecast[TIME_COL], forecast["fcst"], label="forecast")
        ax.fill_between(
            forecast[TIME_COL],
            forecast["fcst_lower"],
            forecast["fcst_upper"],
            alpha=0.25,
            label="prediction interval",
        )
        ax.set_title(name)
        ax.tick_params(axis="x", rotation=30)
    axes[0][0].set_ylabel(ylabel)
    # One legend below all panels, so it does not cover the intervals.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    plt.tight_layout(rect=(0, 0.07, 1, 1))


def plot_rolling_evaluation(
    results: pd.DataFrame, *, figsize: Tuple[float, float] = (14, 4.5)
) -> None:
    """
    Plot the MAE ratio to the naive baseline at each origin, one line a model.

    A ratio below 1 (the dashed line) means the model beat the baseline in that
    window.

    :param results: output of `rolling_origin_evaluation()`
    :param figsize: figure size as `(width, height)`
    """
    _, ax = plt.subplots(figsize=figsize)
    for name in [ARIMA, PROPHET]:
        subset = results[results["model"] == name]
        ax.plot(
            subset["origin"], subset["MAE / naive MAE"], marker="o", label=name
        )
    ax.axhline(1.0, color="black", linestyle="--", label="naive baseline")
    ax.set_yscale("log")
    # Show plain numbers (0.6, 1, 2, 3) instead of powers of ten.
    formatter = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.set_minor_formatter(formatter)
    ax.set_xlabel("forecast origin")
    ax.set_ylabel("MAE / naive MAE (log scale)")
    ax.legend()
    plt.tight_layout()
