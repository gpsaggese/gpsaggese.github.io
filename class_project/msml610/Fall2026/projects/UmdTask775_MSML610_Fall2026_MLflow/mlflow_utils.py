"""
Utility functions for the MLflow tutorial notebooks.

- `mlflow.API.ipynb` and `mlflow.example.ipynb` call these functions, so that
  the notebooks show the MLflow calls and not the data plumbing.
- This first section prepares the data for forecasting the next-week
  volatility of the S&P 500.

Import as:

import mlflow_utils as mlfutil
"""

import logging
import os

import numpy as np
import pandas as pd

_LOG = logging.getLogger(__name__)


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
    prices: pd.Series, vix: pd.Series, *, horizon: int = 5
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
    :return: table without missing values, indexed by date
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
    df = df.dropna()
    return df