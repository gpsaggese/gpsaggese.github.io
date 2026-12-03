"""
Utility functions for the Polars vs pandas benchmark on Binance trade data.

The notebooks call these functions instead of writing raw logic inline, so
that the notebooks stay short and the logic can be tested and reused.

Import as:

import polars_utils as plutil
"""

import datetime
import gc
import logging
import os
import statistics
import time
import zipfile
from typing import Callable, Dict, List

import pandas as pd
import polars as pl
import requests

import helpers.hnotebook as hnotebo

_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Share the notebook logger with this module.

    :param notebook_log: logger of the calling notebook
    """
    global _LOG
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Binance data schema
# #############################################################################

# Base URL of the Binance public data repository.
BINANCE_URL = "https://data.binance.vision/data/spot"

# Columns of the aggregated trades files (the CSVs have no header).
# Since 2025, Binance spot timestamps are in microseconds since the epoch.
AGG_TRADES_SCHEMA = {
    "agg_trade_id": pl.Int64,
    "price": pl.Float64,
    "quantity": pl.Float64,
    "first_trade_id": pl.Int64,
    "last_trade_id": pl.Int64,
    "timestamp": pl.Int64,
    "is_buyer_maker": pl.Boolean,
    "is_best_match": pl.Boolean,
}

# Columns of the 1-minute klines (OHLCV bars) files.
KLINES_SCHEMA = {
    "open_time": pl.Int64,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
    "close_time": pl.Int64,
    "quote_volume": pl.Float64,
    "num_trades": pl.Int64,
    "taker_buy_volume": pl.Float64,
    "taker_buy_quote_volume": pl.Float64,
    "ignore": pl.Int64,
}

# Equivalent pandas dtypes, so both libraries parse the same types.
_PL_TO_PD = {pl.Int64: "int64", pl.Float64: "float64", pl.Boolean: "bool"}


def _pandas_dtypes(schema: Dict[str, pl.DataType]) -> Dict[str, str]:
    """
    Convert a Polars schema into a pandas `dtype` mapping.

    :param schema: mapping of column name to Polars dtype
    :return: mapping of column name to pandas dtype string
    """
    return {col: _PL_TO_PD[dtype] for col, dtype in schema.items()}


# #############################################################################
# Download
# #############################################################################


def get_dates(start: str, num_days: int) -> List[str]:
    """
    Return `num_days` consecutive dates starting at `start`.

    :param start: first date, e.g. "2026-10-01"
    :param num_days: number of days
    :return: list of dates as "YYYY-MM-DD" strings
    """
    first = datetime.date.fromisoformat(start)
    return [
        (first + datetime.timedelta(days=i)).isoformat() for i in range(num_days)
    ]


def _download_file(url: str, dst_path: str) -> str:
    """
    Download `url` to `dst_path`, skipping the download if the file exists.

    :param url: URL to download
    :param dst_path: local destination path
    :return: the local path
    """
    if os.path.exists(dst_path):
        _LOG.info("Found %s, skipping download", os.path.basename(dst_path))
        return dst_path
    _LOG.info("Downloading %s", url)
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    # Write to a temporary file first, so an interrupted download leaves no
    # partial file behind.
    tmp_path = dst_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(resp.content)
    os.replace(tmp_path, dst_path)
    return dst_path


def _unzip_csv(zip_path: str, dst_dir: str) -> str:
    """
    Extract the single CSV inside a Binance zip file.

    :param zip_path: path of the zip file
    :param dst_dir: directory to extract into
    :return: path of the extracted CSV
    """
    with zipfile.ZipFile(zip_path) as zf:
        name = zf.namelist()[0]
        csv_path = os.path.join(dst_dir, name)
        if not os.path.exists(csv_path):
            zf.extract(name, dst_dir)
    return csv_path


def download_agg_trades(
    symbol: str, dates: List[str], data_dir: str
) -> List[str]:
    """
    Download and unzip the daily aggregated trades of `symbol`.

    :param symbol: trading pair, e.g. "ETHUSDT"
    :param dates: list of "YYYY-MM-DD" dates
    :param data_dir: directory where zips and CSVs are stored
    :return: paths of the daily CSV files, in date order
    """
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    csv_paths = []
    for date in dates:
        file_name = f"{symbol}-aggTrades-{date}.zip"
        url = f"{BINANCE_URL}/daily/aggTrades/{symbol}/{file_name}"
        zip_path = _download_file(url, os.path.join(raw_dir, file_name))
        csv_paths.append(_unzip_csv(zip_path, raw_dir))
    return csv_paths


def download_klines_1m(symbol: str, month: str, data_dir: str) -> str:
    """
    Download and unzip the monthly 1-minute klines of `symbol`.

    These are the reference OHLCV bars computed by Binance, used to check the
    bars computed from the trades.

    :param symbol: trading pair, e.g. "ETHUSDT"
    :param month: month as "YYYY-MM"
    :param data_dir: directory where zips and CSVs are stored
    :return: path of the CSV file
    """
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    file_name = f"{symbol}-1m-{month}.zip"
    url = f"{BINANCE_URL}/monthly/klines/{symbol}/1m/{file_name}"
    zip_path = _download_file(url, os.path.join(raw_dir, file_name))
    return _unzip_csv(zip_path, raw_dir)


# #############################################################################
# Build the datasets
# #############################################################################


def build_datasets(
    daily_csvs: List[str], sizes: Dict[str, int], data_dir: str
) -> Dict[str, Dict[str, str]]:
    """
    Concatenate the first N days into one CSV and one Parquet file per size.

    For example `sizes = {"1d": 1, "7d": 7, "28d": 28}` creates three datasets
    from the first 1, 7, and 28 daily files.

    :param daily_csvs: daily CSV paths, in date order
    :param sizes: mapping of dataset name to number of days
    :param data_dir: directory where the datasets are written
    :return: mapping of dataset name to {"csv": path, "parquet": path}
    """
    out_dir = os.path.join(data_dir, "datasets")
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, num_days in sizes.items():
        if num_days > len(daily_csvs):
            raise ValueError(
                f"Dataset '{name}' needs {num_days} days, "
                f"but only {len(daily_csvs)} were downloaded"
            )
        csv_path = os.path.join(out_dir, f"trades_{name}.csv")
        parquet_path = os.path.join(out_dir, f"trades_{name}.parquet")
        if not (os.path.exists(csv_path) and os.path.exists(parquet_path)):
            _LOG.info("Building dataset '%s' from %s days", name, num_days)
            # Read lazily and concatenate, so Polars streams the files.
            df = pl.concat(
                [
                    pl.scan_csv(p, has_header=False, schema=AGG_TRADES_SCHEMA)
                    for p in daily_csvs[:num_days]
                ]
            ).collect()
            # Keep the original format: no header, same columns.
            df.write_csv(csv_path, include_header=False)
            df.write_parquet(parquet_path)
            del df
        paths[name] = {"csv": csv_path, "parquet": parquet_path}
    return paths


def describe_datasets(paths: Dict[str, Dict[str, str]]) -> pd.DataFrame:
    """
    Summarize the number of rows and the file sizes of each dataset.

    :param paths: output of `build_datasets()`
    :return: one row per dataset with rows, CSV size, and Parquet size in MB
    """
    rows = []
    for name, p in paths.items():
        num_rows = pl.scan_parquet(p["parquet"]).select(pl.len()).collect().item()
        rows.append(
            {
                "dataset": name,
                "rows": num_rows,
                "csv_mb": os.path.getsize(p["csv"]) / 1e6,
                "parquet_mb": os.path.getsize(p["parquet"]) / 1e6,
            }
        )
    df = pd.DataFrame(rows).set_index("dataset")
    df["compression_ratio"] = df["csv_mb"] / df["parquet_mb"]
    return df.round(1)


# #############################################################################
# Loaders
# #############################################################################


def load_csv_pandas(path: str) -> pd.DataFrame:
    """
    Load a headerless trades CSV with pandas.

    :param path: CSV path
    :return: pandas DataFrame
    """
    return pd.read_csv(
        path,
        header=None,
        names=list(AGG_TRADES_SCHEMA),
        dtype=_pandas_dtypes(AGG_TRADES_SCHEMA),
    )


def load_csv_polars(path: str) -> pl.DataFrame:
    """
    Load a headerless trades CSV with Polars.

    :param path: CSV path
    :return: Polars DataFrame
    """
    return pl.read_csv(path, has_header=False, schema=AGG_TRADES_SCHEMA)


def load_parquet_pandas(path: str) -> pd.DataFrame:
    """
    Load a trades Parquet file with pandas (using the pyarrow engine).

    :param path: Parquet path
    :return: pandas DataFrame
    """
    return pd.read_parquet(path)


def load_parquet_polars(path: str) -> pl.DataFrame:
    """
    Load a trades Parquet file with Polars.

    :param path: Parquet path
    :return: Polars DataFrame
    """
    return pl.read_parquet(path)


def load_klines(path: str) -> pl.DataFrame:
    """
    Load the Binance 1-minute klines with Polars.

    :param path: klines CSV path
    :return: Polars DataFrame with the klines columns
    """
    return pl.read_csv(path, has_header=False, schema=KLINES_SCHEMA)


# #############################################################################
# Timing
# #############################################################################


def time_func(func: Callable[[], object], num_runs: int = 3) -> float:
    """
    Return the median wall-clock time of `func()` over `num_runs` runs.

    The median is less sensitive than the mean to one slow run (e.g., the
    first run, when the file is not yet in the OS cache).

    :param func: function with no arguments to time
    :param num_runs: number of runs
    :return: median time in seconds
    """
    times = []
    for _ in range(num_runs):
        gc.collect()
        start = time.perf_counter()
        result = func()
        times.append(time.perf_counter() - start)
        # Free the result before the next run.
        del result
    return statistics.median(times)


def benchmark_loads(
    paths: Dict[str, Dict[str, str]], num_runs: int = 3
) -> pd.DataFrame:
    """
    Time loading every dataset from CSV and Parquet with pandas and Polars.

    :param paths: output of `build_datasets()`
    :param num_runs: number of runs per measurement
    :return: one row per (dataset, format, library) with the median seconds
    """
    loaders = {
        ("csv", "pandas"): load_csv_pandas,
        ("csv", "polars"): load_csv_polars,
        ("parquet", "pandas"): load_parquet_pandas,
        ("parquet", "polars"): load_parquet_polars,
    }
    rows = []
    for name, p in paths.items():
        for (fmt, lib), loader in loaders.items():
            secs = time_func(lambda: loader(p[fmt]), num_runs=num_runs)
            _LOG.info("%s %s %s: %.3f s", name, fmt, lib, secs)
            rows.append(
                {"dataset": name, "format": fmt, "library": lib, "seconds": secs}
            )
    return pd.DataFrame(rows)


def load_times_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot the load times into a table with the speedup of Polars over pandas.

    :param results: output of `benchmark_loads()`
    :return: one row per (dataset, format) with seconds and the speedup
    """
    table = results.pivot_table(
        index=["dataset", "format"], columns="library", values="seconds"
    )
    table["polars_speedup"] = table["pandas"] / table["polars"]
    # Keep the datasets in their original order (1d, 7d, 28d).
    order = list(dict.fromkeys(results["dataset"]))
    table = table.reindex(order, level="dataset")
    return table.round(3)


def plot_load_times(results: pd.DataFrame) -> None:
    """
    Plot the load time of each dataset by format and library.

    :param results: output of `benchmark_loads()`
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    data = results.copy()
    data["method"] = data["library"] + " / " + data["format"]
    _, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=data, x="dataset", y="seconds", hue="method", ax=ax)
    ax.set_xlabel("dataset size")
    ax.set_ylabel("median load time (s)")
    ax.set_title("Load time: pandas vs Polars, CSV vs Parquet")
