"""
Download, clean, and load the datasets as tables `unique_id | ds | y`.

Import as:

import tsshift.data as tdata
"""

import io
import logging
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import requests

import tsshift.config as tconfig

_LOG = logging.getLogger(__name__)

_EIA_URL = (
    "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
    "EIA930_BALANCE_{year}_{half}.csv"
)
_NOAA_URL = (
    "https://www.ncei.noaa.gov/data/"
    "global-historical-climatology-network-daily/access/{station}.csv"
)


def _get(url: str) -> bytes:
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=300)
            response.raise_for_status()
            return response.content
        except requests.RequestException as e:
            _LOG.warning("Attempt %s for %s failed: %s", attempt, url, e)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Can't download {url}")


def download_energy() -> pd.DataFrame:
    """
    Download the daily mean demand (GW) of US balancing authorities from EIA-930.
    """
    frames = []
    for year in range(2019, 2027):
        for half in ("Jan_Jun", "Jul_Dec"):
            raw = _get(_EIA_URL.format(year=year, half=half))
            df = pd.read_csv(
                io.BytesIO(raw),
                usecols=["Balancing Authority", "Data Date", "Demand (MW)"],
                thousands=",",
            )
            df.columns = ["unique_id", "ds", "y"]
            df = df[df["unique_id"].isin(tconfig.BALANCING_AUTHORITIES)]
            df["ds"] = pd.to_datetime(df["ds"], format="%m/%d/%Y")
            df["y"] = pd.to_numeric(df["y"], errors="coerce") / 1000
            # A non positive hourly demand is a reporting error.
            df.loc[df["y"] <= 0, "y"] = np.nan
            daily = df.groupby(["unique_id", "ds"])["y"].agg(["mean", "count"])
            # Days with many missing hours have a biased mean.
            daily.loc[daily["count"] < 20, "mean"] = np.nan
            frames.append(daily["mean"].rename("y").reset_index())
            _LOG.info("EIA %s %s done", year, half)
    return (
        pd.concat(frames)
        .groupby(["unique_id", "ds"], as_index=False)["y"]
        .mean()
    )


def download_finance() -> pd.DataFrame:
    """
    Download prices and compute the daily Parkinson volatility in percent.

    It uses only the high and the low of one day, so consecutive values do not
    overlap as with a rolling standard deviation.
    """
    import yfinance as yf

    frames = []
    for ticker in tconfig.TICKERS:
        for attempt in range(4):
            df = yf.download(
                ticker,
                start="2015-01-01",
                auto_adjust=False,
                progress=False,
                threads=False,
                multi_level_index=False,
            )
            if len(df) > 0:
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Can't download {ticker}")
        y = 100 * np.log(df["High"] / df["Low"]) / np.sqrt(4 * np.log(2))
        frames.append(
            pd.DataFrame({"unique_id": ticker, "ds": df.index, "y": y.values})
        )
    return pd.concat(frames, ignore_index=True)


def download_weather() -> pd.DataFrame:
    """
    Download the daily maximum temperature (Fahrenheit) from NOAA GHCN-Daily.
    """
    frames = []
    for name, station in tconfig.STATIONS.items():
        raw = _get(_NOAA_URL.format(station=station))
        df = pd.read_csv(
            io.BytesIO(raw), usecols=["DATE", "TMAX"], low_memory=False
        )
        df["ds"] = pd.to_datetime(df["DATE"])
        df = df[df["ds"] >= "2015-01-01"]
        # The unit of the source is a tenth of a Celsius degree.
        y = df["TMAX"].astype(float) / 10 * 9 / 5 + 32
        frames.append(
            pd.DataFrame(
                {"unique_id": name, "ds": df["ds"].values, "y": y.values}
            )
        )
    return pd.concat(frames, ignore_index=True)


def clean(
    df: pd.DataFrame, *, calendar: str
) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """
    Put each series on a regular calendar and fill the gaps.

    :param calendar: `D` for calendar days, `observed` for trading days
    :return: clean table and data-quality report
    """
    frames, report = [], []
    for uid, group in df.groupby("unique_id"):
        y = (
            group.drop_duplicates("ds")
            .set_index("ds")["y"]
            .sort_index()
            .dropna()
        )
        n_raw = len(y)
        if calendar == "D":
            y = y.asfreq("D")
        # A reading far from its local median, in a causal window, is an error.
        median = y.rolling(29, min_periods=10).median()
        spread = (y - median).abs().rolling(365, min_periods=60).median()
        n_outliers = 0
        if calendar == "D":
            bad = (y - median).abs() > 15 * spread
            n_outliers = int(bad.sum())
            y = y.mask(bad)
        n_missing = int(y.isna().sum())
        gap = y.isna().astype(int).groupby(y.notna().cumsum()).sum().max()
        # Use the last known value: an interpolation would use the future.
        y = y.ffill()
        report.append(
            {
                "unique_id": uid,
                "start": y.index[0].date(),
                "end": y.index[-1].date(),
                "n": len(y),
                "n_raw": n_raw,
                "n_outliers": n_outliers,
                "n_filled": n_missing,
                "longest_gap": int(gap),
                "min": y.min(),
                "mean": y.mean(),
                "max": y.max(),
            }
        )
        frames.append(
            pd.DataFrame({"unique_id": uid, "ds": y.index, "y": y.values})
        )
    return pd.concat(frames, ignore_index=True), pd.DataFrame(report)


def build_all() -> None:
    """
    Download and clean all the real datasets.
    """
    tconfig.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tconfig.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    reports: List[pd.DataFrame] = []
    sources = {
        "energy": (download_energy, "D"),
        "finance": (download_finance, "observed"),
        "weather": (download_weather, "D"),
    }
    for name, (download, calendar) in sources.items():
        path = tconfig.DATA_DIR / f"{name}.parquet"
        if path.exists():
            _LOG.info("%s exists: skipping", path)
            continue
        df, report = clean(download(), calendar=calendar)
        df.to_parquet(path, index=False)
        report.insert(0, "dataset", name)
        report.to_csv(
            tconfig.TABLES_DIR / f"data_quality_{name}.csv", index=False
        )
        reports.append(report)


def load(name: str) -> Dict[str, pd.Series]:
    """
    Load a real dataset as one time-indexed series for each `unique_id`.
    """
    df = pd.read_parquet(tconfig.DATA_DIR / f"{name}.parquet")
    return {
        str(uid): group.set_index("ds")["y"].sort_index()
        for uid, group in df.groupby("unique_id")
    }
