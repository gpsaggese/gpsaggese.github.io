"""
Utility functions for the pandas vs Polars benchmark on Binance trade data.

The notebooks `polars.API.ipynb` and `polars.example.ipynb` call these
functions, so that the notebooks stay short and the logic can be tested.

Import as:

import polars_utils as utils
"""

import datetime
import gc
import inspect
import json
import logging
import os
import statistics
import subprocess
import sys
import time
import zipfile
from typing import Any, Callable, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import psutil
import requests
import seaborn as sns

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
# Common: data schema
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

# A trade is "big" above this quantity of the base asset (e.g., 10 ETH, which
# is about the top 1% of ETHUSDT trades).
BIG_TRADE_QTY = 10.0

# The engines compared in the benchmark.
ENGINES = ["pandas", "polars_eager", "polars_lazy"]


def _pandas_dtypes(schema: Dict[str, Any]) -> Dict[str, str]:
    """
    Convert a Polars schema into a pandas `dtype` mapping.

    :param schema: mapping of column name to Polars dtype
    :return: mapping of column name to pandas dtype string
    """
    return {col: _PL_TO_PD[dtype] for col, dtype in schema.items()}


def get_dates(start: str, num_days: int) -> List[str]:
    """
    Return `num_days` consecutive dates starting at `start`.

    :param start: first date, e.g., "2026-10-01"
    :param num_days: number of days
    :return: list of dates as "YYYY-MM-DD" strings
    """
    hdbg.dassert_lte(1, num_days)
    first = datetime.date.fromisoformat(start)
    return [
        (first + datetime.timedelta(days=i)).isoformat() for i in range(num_days)
    ]


# #############################################################################
# Common: loaders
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


def scan_csv_polars(path: str) -> pl.LazyFrame:
    """
    Scan a headerless trades CSV lazily with Polars, without reading it.

    :param path: CSV path
    :return: Polars LazyFrame
    """
    return pl.scan_csv(path, has_header=False, schema=AGG_TRADES_SCHEMA)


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


def add_time_pandas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a `time` column with the parsed trade timestamp to a pandas frame.

    :param df: trades with the raw integer `timestamp` column
    :return: same frame with a `time` column of type datetime64[us]
    """
    df["time"] = pd.to_datetime(df["timestamp"], unit="us")
    return df


def add_time_polars(df: pl.DataFrame) -> pl.DataFrame:
    """
    Add a `time` column with the parsed trade timestamp to a Polars frame.

    The trades are in time order, so the column is flagged as sorted, which
    time-based operations such as `group_by_dynamic()` require.

    :param df: trades with the raw integer `timestamp` column
    :return: new frame with a `time` column of type Datetime("us")
    """
    return df.with_columns(
        pl.col("timestamp").cast(pl.Datetime("us")).set_sorted().alias("time")
    )


# #############################################################################
# Common: timing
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
    hdbg.dassert_lte(1, num_runs)
    times = []
    for _ in range(num_runs):
        gc.collect()
        start = time.perf_counter()
        result = func()
        times.append(time.perf_counter() - start)
        # Free the result before the next run.
        del result
    return statistics.median(times)


# #############################################################################
# Common: the benchmark workloads
# #############################################################################

# Each workload has a pandas version and a Polars version. The Polars
# version only uses the expression API, so the same function runs on a
# `DataFrame` (eager) and on a `LazyFrame` (lazy).


def pandas_parse_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload 1: convert the integer timestamps into datetimes.

    :param df: trades
    :return: one `time` column
    """
    return pd.DataFrame({"time": pd.to_datetime(df["timestamp"], unit="us")})


def polars_parse_time(df: Any) -> Any:
    """
    Workload 1: convert the integer timestamps into datetimes.

    :param df: trades, as `DataFrame` or `LazyFrame`
    :return: one `time` column
    """
    return df.select(pl.col("timestamp").cast(pl.Datetime("us")).alias("time"))


def pandas_sort_by_size(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload 2: sort the trades from the largest to the smallest.

    :param df: trades
    :return: all trades, largest first (ties broken by trade id)
    """
    return df.sort_values(
        ["quantity", "agg_trade_id"], ascending=[False, True]
    ).reset_index(drop=True)


def polars_sort_by_size(df: Any) -> Any:
    """
    Workload 2: sort the trades from the largest to the smallest.

    :param df: trades, as `DataFrame` or `LazyFrame`
    :return: all trades, largest first (ties broken by trade id)
    """
    return df.sort(["quantity", "agg_trade_id"], descending=[True, False])


def pandas_big_trades(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload 3: keep only the trades above `BIG_TRADE_QTY`.

    :param df: trades
    :return: the big trades
    """
    return df[df["quantity"] > BIG_TRADE_QTY].reset_index(drop=True)


def polars_big_trades(df: Any) -> Any:
    """
    Workload 3: keep only the trades above `BIG_TRADE_QTY`.

    :param df: trades, as `DataFrame` or `LazyFrame`
    :return: the big trades
    """
    return df.filter(pl.col("quantity") > BIG_TRADE_QTY)


def pandas_hourly_volume(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload 4: count the trades and the volume bought and sold per hour.

    A trade where the buyer is the maker is a sell (the seller crossed the
    spread), otherwise it is a buy.

    :param df: trades with a `time` column
    :return: one row per hour
    """
    buy_qty = df["quantity"].where(~df["is_buyer_maker"], 0.0)
    out = (
        pd.DataFrame(
            {
                "hour": df["time"].dt.floor("h"),
                "quantity": df["quantity"],
                "buy_qty": buy_qty,
            }
        )
        .groupby("hour")
        .agg(
            trades=("quantity", "size"),
            volume=("quantity", "sum"),
            buy_volume=("buy_qty", "sum"),
        )
        .reset_index()
    )
    out["sell_volume"] = out["volume"] - out["buy_volume"]
    return out


def polars_hourly_volume(df: Any) -> Any:
    """
    Workload 4: count the trades and the volume bought and sold per hour.

    A trade where the buyer is the maker is a sell (the seller crossed the
    spread), otherwise it is a buy.

    :param df: trades with a `time` column, as `DataFrame` or `LazyFrame`
    :return: one row per hour
    """
    buy_qty = (
        pl.when(~pl.col("is_buyer_maker"))
        .then(pl.col("quantity"))
        .otherwise(0.0)
    )
    return (
        df.group_by(pl.col("time").dt.truncate("1h").alias("hour"))
        .agg(
            pl.len().alias("trades"),
            pl.col("quantity").sum().alias("volume"),
            buy_qty.sum().alias("buy_volume"),
        )
        .with_columns(
            (pl.col("volume") - pl.col("buy_volume")).alias("sell_volume")
        )
        .sort("hour")
    )


def pandas_hourly_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload 5: compute the volume-weighted average price (VWAP) per hour.

    VWAP = sum(price * quantity) / sum(quantity), next to the plain mean price.

    :param df: trades with a `time` column
    :return: one row per hour
    """
    out = (
        pd.DataFrame(
            {
                "hour": df["time"].dt.floor("h"),
                "price": df["price"],
                "quantity": df["quantity"],
                "notional": df["price"] * df["quantity"],
            }
        )
        .groupby("hour")
        .agg(
            notional=("notional", "sum"),
            volume=("quantity", "sum"),
            mean_price=("price", "mean"),
        )
        .reset_index()
    )
    out["vwap"] = out["notional"] / out["volume"]
    return out[["hour", "vwap", "mean_price"]]


def polars_hourly_vwap(df: Any) -> Any:
    """
    Workload 5: compute the volume-weighted average price (VWAP) per hour.

    VWAP = sum(price * quantity) / sum(quantity), next to the plain mean price.

    :param df: trades with a `time` column, as `DataFrame` or `LazyFrame`
    :return: one row per hour
    """
    vwap = (pl.col("price") * pl.col("quantity")).sum() / pl.col(
        "quantity"
    ).sum()
    return (
        df.group_by(pl.col("time").dt.truncate("1h").alias("hour"))
        .agg(vwap.alias("vwap"), pl.col("price").mean().alias("mean_price"))
        .sort("hour")
    )


def pandas_bars_1m(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload 6: build 1-minute OHLCV bars (open, high, low, close, volume).

    :param df: trades with a `time` column, in time order
    :return: one row per minute with at least one trade
    """
    by_minute = df.set_index("time").resample("1min")
    out = by_minute["price"].ohlc()
    out["volume"] = by_minute["quantity"].sum()
    out["trades"] = by_minute["price"].count()
    # `resample()` creates a row for every minute, even without trades.
    out = out[out["trades"] > 0]
    return out.reset_index()


def polars_bars_1m(df: Any) -> Any:
    """
    Workload 6: build 1-minute OHLCV bars (open, high, low, close, volume).

    :param df: trades with a sorted `time` column, as `DataFrame` or
        `LazyFrame`
    :return: one row per minute with at least one trade
    """
    return df.group_by_dynamic("time", every="1m").agg(
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("quantity").sum().alias("volume"),
        pl.len().alias("trades"),
    )


def pandas_rolling_vol(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload 7: compute the 30-minute rolling volatility of 1-minute returns.

    :param df: trades with a `time` column, in time order
    :return: one row per minute with the log return and its rolling std
    """
    close = df.set_index("time")["price"].resample("1min").last().dropna()
    out = pd.DataFrame({"close": close})
    out["log_return"] = np.log(out["close"]).diff()
    out["vol_30m"] = out["log_return"].rolling(30).std()
    return out.reset_index()


def polars_rolling_vol(df: Any) -> Any:
    """
    Workload 7: compute the 30-minute rolling volatility of 1-minute returns.

    :param df: trades with a sorted `time` column, as `DataFrame` or
        `LazyFrame`
    :return: one row per minute with the log return and its rolling std
    """
    return (
        df.group_by_dynamic("time", every="1m")
        .agg(pl.col("price").last().alias("close"))
        .with_columns(pl.col("close").log().diff().alias("log_return"))
        .with_columns(pl.col("log_return").rolling_std(30).alias("vol_30m"))
    )


def pandas_asof_join(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload 8: attach to each trade the close of the last completed bar.

    This as-of join matches each trade with the most recent bar that ended at
    or before the trade, and computes how far the trade moved from it.

    :param df: trades with a `time` column, in time order
    :return: one row per trade with `prev_close` and the move in basis points
    """
    close = df.set_index("time")["price"].resample("1min").last().dropna()
    bars = pd.DataFrame(
        {"bar_end": close.index + pd.Timedelta(minutes=1), "prev_close": close}
    ).reset_index(drop=True)
    out = pd.merge_asof(
        df[["time", "price"]],
        bars,
        left_on="time",
        right_on="bar_end",
        direction="backward",
    )
    out["move_bps"] = (out["price"] / out["prev_close"] - 1) * 1e4
    return out[["time", "price", "prev_close", "move_bps"]]


def polars_asof_join(df: Any) -> Any:
    """
    Workload 8: attach to each trade the close of the last completed bar.

    This as-of join matches each trade with the most recent bar that ended at
    or before the trade, and computes how far the trade moved from it.

    :param df: trades with a sorted `time` column, as `DataFrame` or
        `LazyFrame`
    :return: one row per trade with `prev_close` and the move in basis points
    """
    bars = (
        df.group_by_dynamic("time", every="1m")
        .agg(pl.col("price").last().alias("prev_close"))
        .select(
            (pl.col("time") + pl.duration(minutes=1)).alias("bar_end"),
            "prev_close",
        )
    )
    return (
        df.select("time", "price")
        .join_asof(bars, left_on="time", right_on="bar_end", strategy="backward")
        .select(
            "time",
            "price",
            "prev_close",
            ((pl.col("price") / pl.col("prev_close") - 1) * 1e4).alias(
                "move_bps"
            ),
        )
    )


# SQL query equivalent to workload 4. The `hour` column is added with an
# expression before running the query, since Polars SQL has no `DATE_TRUNC`.
HOURLY_VOLUME_SQL = """
SELECT
    hour,
    COUNT(*) AS trades,
    SUM(quantity) AS volume,
    SUM(CASE WHEN NOT is_buyer_maker THEN quantity ELSE 0 END) AS buy_volume,
    SUM(CASE WHEN is_buyer_maker THEN quantity ELSE 0 END) AS sell_volume
FROM trades
GROUP BY hour
ORDER BY hour
"""


def polars_sql_hourly_volume(df: Any) -> Any:
    """
    Workload 4 written in SQL with `pl.SQLContext`.

    :param df: trades with a `time` column, as `DataFrame` or `LazyFrame`
    :return: one row per hour, as a `LazyFrame`
    """
    trades = df.lazy().with_columns(
        pl.col("time").dt.truncate("1h").alias("hour")
    )
    ctx = pl.SQLContext(trades=trades)
    return ctx.execute(HOURLY_VOLUME_SQL)


# Registry of the workloads, in the order of the notebook.
WORKLOADS = {
    "parse_time": (pandas_parse_time, polars_parse_time),
    "sort_by_size": (pandas_sort_by_size, polars_sort_by_size),
    "big_trades": (pandas_big_trades, polars_big_trades),
    "hourly_volume": (pandas_hourly_volume, polars_hourly_volume),
    "hourly_vwap": (pandas_hourly_vwap, polars_hourly_vwap),
    "bars_1m": (pandas_bars_1m, polars_bars_1m),
    "rolling_vol": (pandas_rolling_vol, polars_rolling_vol),
    "asof_join": (pandas_asof_join, polars_asof_join),
}


def run_workload(name: str, engine: str, df: Any) -> Any:
    """
    Run one workload with one engine.

    :param name: workload name, a key of `WORKLOADS`
    :param engine: one of `ENGINES`
    :param df: a pandas frame for "pandas", a Polars `DataFrame` otherwise
    :return: the result as a pandas or Polars `DataFrame`
    """
    hdbg.dassert_in(name, WORKLOADS)
    hdbg.dassert_in(engine, ENGINES)
    pandas_func, polars_func = WORKLOADS[name]
    if engine == "pandas":
        out = pandas_func(df)
    elif engine == "polars_eager":
        out = polars_func(df)
    else:
        # Build the query plan on a `LazyFrame`, then let the optimizer run it.
        out = polars_func(df.lazy()).collect()
    return out


def show_workload_code(name: str) -> None:
    """
    Print the pandas and Polars source code of a workload, one after another.

    :param name: workload name, a key of `WORKLOADS`
    """
    hdbg.dassert_in(name, WORKLOADS)
    for func in WORKLOADS[name]:
        source = inspect.getsource(func)
        # Drop the docstring, which repeats the notebook text.
        doc = inspect.getdoc(func)
        if doc is not None:
            start = source.find('"""')
            end = source.find('"""', start + 3)
            source = source[:start].rstrip() + source[end + 3 :]
        print(source)


def compare_results(
    pandas_out: pd.DataFrame, polars_out: pl.DataFrame, *, rtol: float = 1e-9
) -> bool:
    """
    Check that the pandas and Polars results contain the same values.

    Floating-point sums can differ in the last digits, since the libraries
    add numbers in a different order, so floats are compared with a tolerance.

    :param pandas_out: pandas result
    :param polars_out: Polars result
    :param rtol: relative tolerance for floating-point columns
    :return: whether the two results match
    """
    left = pandas_out.reset_index(drop=True)
    right = polars_out.to_pandas()
    if left.shape != right.shape or list(left.columns) != list(right.columns):
        _LOG.warning(
            "Shapes or columns differ: %s %s vs %s %s",
            left.shape,
            list(left.columns),
            right.shape,
            list(right.columns),
        )
        return False
    for col in left.columns:
        a, b = left[col].to_numpy(), right[col].to_numpy()
        if np.issubdtype(a.dtype, np.floating) or np.issubdtype(
            b.dtype, np.floating
        ):
            same = np.allclose(
                a.astype(float), b.astype(float), rtol=rtol, equal_nan=True
            )
        else:
            same = bool((a == b).all())
        if not same:
            _LOG.warning("Column '%s' differs", col)
            return False
    return True


def check_workload(
    name: str, df_pd: pd.DataFrame, df_pl: pl.DataFrame
) -> pl.DataFrame:
    """
    Run a workload with every engine, and check that the results match.

    :param name: workload name, a key of `WORKLOADS`
    :param df_pd: trades as a pandas frame with a `time` column
    :param df_pl: the same trades as a Polars frame with a `time` column
    :return: the Polars result, to display
    """
    out_pd = run_workload(name, "pandas", df_pd)
    out_eager = run_workload(name, "polars_eager", df_pl)
    out_lazy = run_workload(name, "polars_lazy", df_pl)
    same_pd = compare_results(out_pd, out_eager)
    same_lazy = compare_results(out_eager.to_pandas(), out_lazy)
    _LOG.info(
        "'%s': %s rows, pandas == Polars: %s, eager == lazy: %s",
        name,
        f"{out_eager.height:,}",
        same_pd,
        same_lazy,
    )
    hdbg.dassert(same_pd, "pandas and Polars results differ for '%s'", name)
    hdbg.dassert(same_lazy, "Eager and lazy results differ for '%s'", name)
    return out_eager


# #############################################################################
# Common: run a task in a separate process with a memory budget
# #############################################################################

# The tasks run in a child Python process, so that:
# - their peak memory can be measured without the notebook's own memory
# - a task that goes over the memory budget is stopped without killing the
#   notebook kernel


def bars_from_csv_pandas(path: str) -> pd.DataFrame:
    """
    Build 1-minute bars with VWAP from a raw trades CSV with pandas.

    :param path: CSV path
    :return: one row per minute
    """
    df = load_csv_pandas(path)
    minute = pd.to_datetime(df["timestamp"], unit="us").dt.floor("min")
    df["notional"] = df["price"] * df["quantity"]
    out = (
        df.groupby(minute)
        .agg(
            open=("price", "first"),
            high=("price", "max"),
            low=("price", "min"),
            close=("price", "last"),
            volume=("quantity", "sum"),
            notional=("notional", "sum"),
            trades=("price", "size"),
        )
        .rename_axis("time")
        .reset_index()
    )
    out["vwap"] = out["notional"] / out["volume"]
    return out.drop(columns="notional")


def bars_query(df: Any) -> Any:
    """
    Build 1-minute bars with VWAP from raw trades with Polars expressions.

    The same query runs eagerly on a `DataFrame` or lazily on a `LazyFrame`
    (in memory or with the streaming engine).

    :param df: raw trades, as `DataFrame` or `LazyFrame`
    :return: one row per minute
    """
    minute = pl.col("timestamp").cast(pl.Datetime("us")).dt.truncate("1m")
    return (
        df.group_by(minute.alias("time"))
        .agg(
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("quantity").sum().alias("volume"),
            pl.len().alias("trades"),
            (
                (pl.col("price") * pl.col("quantity")).sum()
                / pl.col("quantity").sum()
            ).alias("vwap"),
        )
        .sort("time")
    )


def _run_task(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run a task described by `spec` in the current process.

    :param spec: task description, with `kind`, `engine`, and `path`
    :return: the number of rows of the result and the elapsed seconds
    """
    start = time.perf_counter()
    kind, engine, path = spec["kind"], spec["engine"], spec["path"]
    if kind == "bars_csv":
        if engine == "pandas":
            out = bars_from_csv_pandas(path)
        elif engine == "polars_eager":
            out = bars_query(load_csv_polars(path))
        elif engine == "polars_lazy":
            out = bars_query(scan_csv_polars(path)).collect(engine="in-memory")
        elif engine == "polars_streaming":
            out = bars_query(scan_csv_polars(path)).collect(engine="streaming")
        else:
            raise ValueError(f"Unknown engine '{engine}'")
    elif kind == "workload":
        if engine == "pandas":
            df = add_time_pandas(load_parquet_pandas(path))
        else:
            df = add_time_polars(load_parquet_polars(path))
        out = run_workload(spec["workload"], engine, df)
    else:
        raise ValueError(f"Unknown task kind '{kind}'")
    return {"rows": len(out), "seconds": time.perf_counter() - start}


def _child_main() -> None:
    """
    Entry point of the child process: run the task and print the result.
    """
    spec = json.loads(sys.argv[1])
    result = _run_task(spec)
    # The parent reads the last line of the output.
    print(json.dumps(result), flush=True)


def _get_memory_mb(proc: psutil.Process) -> float:
    """
    Return the memory allocated by a process, in MB.

    On Linux this is the anonymous resident memory (`RssAnon`): the memory
    the process allocated itself. It excludes the pages of files mapped in
    memory (Polars maps the CSV file to read it), which the operating system
    can drop at any time. On other systems it falls back to the RSS.

    :param proc: process to measure
    :return: memory in MB
    """
    status_path = f"/proc/{proc.pid}/status"
    if os.path.exists(status_path):
        with open(status_path) as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024 / 1e6
    return proc.memory_info().rss / 1e6


def run_with_memory_budget(
    spec: Dict[str, Any],
    *,
    budget_mb: Optional[float] = None,
    poll_seconds: float = 0.01,
) -> Dict[str, Any]:
    """
    Run a task in a child process, track its memory, and stop it if needed.

    The memory is measured with `_get_memory_mb()`, sampled every
    `poll_seconds`. It includes about 100 MB for Python and the imported
    libraries.

    :param spec: task description passed to `_run_task()`
    :param budget_mb: stop the child when it uses more memory than this,
        or never stop it if `None`
    :param poll_seconds: how often to sample the memory
    :return: dict with `status` ("ok", "over budget", or "failed"),
        `peak_mb`, `seconds` (the time until the child was stopped, if it
        was), and `rows`
    """
    # The child runs in the directory of this module, so make the input path
    # absolute.
    spec = {**spec, "path": os.path.abspath(spec["path"])}
    module_dir = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = module_dir + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        "-c",
        "import polars_utils; polars_utils._child_main()",
        json.dumps(spec),
    ]
    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=module_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    child = psutil.Process(proc.pid)
    peak = 0.0
    status = None
    while proc.poll() is None:
        try:
            rss_mb = _get_memory_mb(child)
        except (psutil.NoSuchProcess, ProcessLookupError, FileNotFoundError):
            break
        peak = max(peak, rss_mb)
        if budget_mb is not None and rss_mb > budget_mb:
            child.kill()
            status = "over budget"
            break
        time.sleep(poll_seconds)
    stdout, stderr = proc.communicate()
    elapsed = time.perf_counter() - start
    result = {"status": status, "peak_mb": round(peak), "seconds": None}
    result["rows"] = None
    if status is None:
        if proc.returncode == 0:
            out = json.loads(stdout.strip().splitlines()[-1])
            result.update(status="ok", seconds=out["seconds"], rows=out["rows"])
        else:
            # E.g., the operating system killed the process for lack of memory.
            result["status"] = "failed"
            _LOG.warning("Task failed:\n%s", stderr[-2000:])
    else:
        result["seconds"] = elapsed
    _LOG.debug("%s -> %s", spec, result)
    return result


def run_engines_with_budget(
    kind: str,
    engines: List[str],
    path: str,
    budget_mb: Optional[float],
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Run the same task with several engines, each in its own process.

    :param kind: task kind, e.g., "bars_csv"
    :param engines: engines to run
    :param path: input file
    :param budget_mb: memory budget in MB, or `None` for no budget
    :param kwargs: other fields of the task description
    :return: one row per engine with status, peak memory, seconds, and rows
    """
    rows = []
    for engine in engines:
        spec = {"kind": kind, "engine": engine, "path": path, **kwargs}
        result = run_with_memory_budget(spec, budget_mb=budget_mb)
        rows.append({"engine": engine, **result})
    return pd.DataFrame(rows).set_index("engine")


# #############################################################################
# Cell 1.2: Download the trades and the reference bars
# #############################################################################


def _download_file(url: str, dst_path: str) -> str:
    """
    Download `url` to `dst_path`, skipping the download if the file exists.

    :param url: URL to download
    :param dst_path: local destination path
    :return: the local path
    """
    if os.path.exists(dst_path):
        _LOG.debug("Found %s, skipping download", os.path.basename(dst_path))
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
        names = zf.namelist()
        hdbg.dassert_eq(len(names), 1, "Expected one file in %s", zip_path)
        csv_path = os.path.join(dst_dir, names[0])
        if not os.path.exists(csv_path):
            zf.extract(names[0], dst_dir)
    return csv_path


def cell1_2_download_agg_trades(
    symbol: str, dates: List[str], data_dir: str
) -> List[str]:
    """
    Download and unzip the daily aggregated trades of `symbol`.

    :param symbol: trading pair, e.g., "ETHUSDT"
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


def cell1_2_download_klines_1m(symbol: str, month: str, data_dir: str) -> str:
    """
    Download and unzip the monthly 1-minute klines of `symbol`.

    These are the reference OHLCV bars computed by Binance, used to check the
    bars computed from the trades.

    :param symbol: trading pair, e.g., "ETHUSDT"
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
# Cell 1.4: Build the datasets in CSV and Parquet
# #############################################################################


def cell1_4_build_datasets(
    daily_csvs: List[str], sizes: Dict[str, int], data_dir: str
) -> Dict[str, Dict[str, str]]:
    """
    Concatenate the first N days into one CSV and one Parquet file per size.

    E.g., `sizes = {"1d": 1, "7d": 7}` creates two datasets from the first 1
    and 7 daily files. Existing datasets are not rebuilt.

    :param daily_csvs: daily CSV paths, in date order
    :param sizes: mapping of dataset name to number of days
    :param data_dir: directory where the datasets are written
    :return: mapping of dataset name to {"csv": path, "parquet": path}
    """
    out_dir = os.path.join(data_dir, "datasets")
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, num_days in sizes.items():
        hdbg.dassert_lte(
            num_days,
            len(daily_csvs),
            "Dataset '%s' needs more days than were downloaded",
            name,
        )
        csv_path = os.path.join(out_dir, f"trades_{name}.csv")
        parquet_path = os.path.join(out_dir, f"trades_{name}.parquet")
        if not (os.path.exists(csv_path) and os.path.exists(parquet_path)):
            _LOG.info("Building dataset '%s' from %s days", name, num_days)
            # Stream the daily files into the outputs, without loading all
            # the days in memory at once.
            lf = pl.concat([scan_csv_polars(p) for p in daily_csvs[:num_days]])
            lf.sink_csv(csv_path, include_header=False)
            lf.sink_parquet(parquet_path)
        paths[name] = {"csv": csv_path, "parquet": parquet_path}
    return paths


def cell1_4_describe_datasets(paths: Dict[str, Dict[str, str]]) -> pd.DataFrame:
    """
    Summarize the number of rows and the file sizes of each dataset.

    :param paths: output of `cell1_4_build_datasets()`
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
# Cell 1.5: Compare load times
# #############################################################################


def cell1_5_benchmark_loads(
    paths: Dict[str, Dict[str, str]], names: List[str], num_runs: int = 3
) -> pd.DataFrame:
    """
    Time loading datasets from CSV and Parquet with pandas and Polars.

    :param paths: output of `cell1_4_build_datasets()`
    :param names: names of the datasets to time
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
    for name in names:
        for (fmt, lib), loader in loaders.items():
            path = paths[name][fmt]
            secs = time_func(lambda: loader(path), num_runs=num_runs)
            _LOG.debug("%s %s %s: %.3f s", name, fmt, lib, secs)
            rows.append(
                {"dataset": name, "format": fmt, "library": lib, "seconds": secs}
            )
    return pd.DataFrame(rows)


def cell1_5_load_times_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot the load times into a table with the speedup of Polars over pandas.

    :param results: output of `cell1_5_benchmark_loads()`
    :return: one row per (dataset, format) with seconds and the speedup
    """
    table = results.pivot_table(
        index=["dataset", "format"], columns="library", values="seconds"
    )
    table["polars_speedup"] = table["pandas"] / table["polars"]
    # Keep the datasets in their original order (e.g., 1d, 3d, 7d).
    order = list(dict.fromkeys(results["dataset"]))
    table = table.reindex(order, level="dataset")
    return table.round(3)


def cell1_5_plot_load_times(results: pd.DataFrame) -> None:
    """
    Plot the load time of each dataset by format and library.

    :param results: output of `cell1_5_benchmark_loads()`
    """
    data = results.copy()
    data["method"] = data["library"] + " / " + data["format"]
    _, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=data, x="dataset", y="seconds", hue="method", ax=ax)
    ax.set_xlabel("dataset size")
    ax.set_ylabel("median load time (s)")
    ax.set_title("Load time: pandas vs Polars, CSV vs Parquet")
    plt.show()


# #############################################################################
# Cell 2.1: The task and the memory budget
# #############################################################################


def cell2_1_estimate_memory(path: str) -> pd.DataFrame:
    """
    Estimate the memory needed to hold a dataset fully in memory.

    The estimate uses the Parquet file next to the CSV, and the in-memory
    size of the columns (8 bytes per number, 1 byte per boolean).

    :param path: path of the Parquet dataset
    :return: one row with rows, columns, and the estimated size in MB
    """
    schema = pl.scan_parquet(path).collect_schema()
    num_rows = pl.scan_parquet(path).select(pl.len()).collect().item()
    bytes_per_row = sum(1 if dt == pl.Boolean else 8 for dt in schema.dtypes())
    return pd.DataFrame(
        {
            "rows": [num_rows],
            "columns": [len(schema)],
            "bytes_per_row": [bytes_per_row],
            "estimated_mb": [round(num_rows * bytes_per_row / 1e6)],
        }
    )


# #############################################################################
# Cell 3.1: Load the ladder datasets in memory
# #############################################################################


def cell3_1_load_ladder(
    paths: Dict[str, Dict[str, str]], names: List[str]
) -> Dict[str, Dict[str, Any]]:
    """
    Load each ladder dataset from Parquet, with pandas and with Polars.

    :param paths: output of `cell1_4_build_datasets()`
    :param names: names of the ladder datasets
    :return: mapping of dataset name to {"pandas": frame, "polars": frame}
    """
    frames = {}
    for name in names:
        path = paths[name]["parquet"]
        frames[name] = {
            "pandas": add_time_pandas(load_parquet_pandas(path)),
            "polars": add_time_polars(load_parquet_polars(path)),
        }
        _LOG.info("Loaded '%s': %s rows", name, f"{len(frames[name]['polars']):,}")
    return frames


# #############################################################################
# Cell 3.10: Check the bars against Binance
# #############################################################################


def cell3_10_compare_with_klines(
    bars: pl.DataFrame, klines: pl.DataFrame
) -> pd.DataFrame:
    """
    Compare our 1-minute bars with the bars published by Binance.

    :param bars: output of `polars_bars_1m()`
    :param klines: output of `load_klines()`
    :return: one row per column with the largest absolute difference
    """
    ref = klines.select(
        pl.col("open_time").cast(pl.Datetime("us")).alias("time"),
        "open",
        "high",
        "low",
        "close",
        "volume",
    )
    joined = bars.join(ref, on="time", how="inner", suffix="_binance")
    hdbg.dassert_lt(0, joined.height, "No common minutes with the klines")
    rows = []
    for col in ["open", "high", "low", "close", "volume"]:
        diff = (joined[col] - joined[f"{col}_binance"]).abs().max()
        rows.append({"column": col, "max_abs_diff": diff})
    out = pd.DataFrame(rows).set_index("column")
    out["minutes_compared"] = joined.height
    return out


# #############################################################################
# Cell 3.11: Time every workload
# #############################################################################


def cell3_11_benchmark_workloads(
    frames: Dict[str, Dict[str, Any]], num_runs: int = 3
) -> pd.DataFrame:
    """
    Time every workload with every engine on every ladder dataset.

    The SQL version of `hourly_volume` is timed as the engine "polars_sql".

    :param frames: output of `cell3_1_load_ladder()`
    :param num_runs: number of runs per measurement
    :return: one row per (dataset, workload, engine) with the median seconds
    """
    rows = []
    for name, frame in frames.items():
        df_pd, df_pl = frame["pandas"], frame["polars"]
        for workload in WORKLOADS:
            for engine in ENGINES:
                df = df_pd if engine == "pandas" else df_pl
                secs = time_func(
                    lambda: run_workload(workload, engine, df), num_runs=num_runs
                )
                rows.append(
                    {
                        "dataset": name,
                        "rows": len(df_pl),
                        "workload": workload,
                        "engine": engine,
                        "seconds": secs,
                    }
                )
            if workload == "hourly_volume":
                secs = time_func(
                    lambda: polars_sql_hourly_volume(df_pl).collect(),
                    num_runs=num_runs,
                )
                rows.append(
                    {
                        "dataset": name,
                        "rows": len(df_pl),
                        "workload": workload,
                        "engine": "polars_sql",
                        "seconds": secs,
                    }
                )
        _LOG.info("Timed all the workloads on '%s'", name)
    return pd.DataFrame(rows)


def cell3_11_workload_table(results: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """
    Show the times of one dataset, with the speedup of Polars over pandas.

    :param results: output of `cell3_11_benchmark_workloads()`
    :param dataset: dataset name, e.g., "7d"
    :return: one row per workload with seconds per engine and the speedups
    """
    data = results[results["dataset"] == dataset]
    table = data.pivot_table(index="workload", columns="engine", values="seconds")
    table = table.reindex(list(WORKLOADS))
    table["speedup_eager"] = table["pandas"] / table["polars_eager"]
    table["speedup_lazy"] = table["pandas"] / table["polars_lazy"]
    columns = ENGINES + ["polars_sql", "speedup_eager", "speedup_lazy"]
    return table[columns].round(3)


# #############################################################################
# Cell 3.12: Plot the ladder
# #############################################################################


def cell3_12_plot_workload_times(results: pd.DataFrame, dataset: str) -> None:
    """
    Plot the time of every workload by engine on one dataset.

    :param results: output of `cell3_11_benchmark_workloads()`
    :param dataset: dataset name, e.g., "7d"
    """
    data = results[
        (results["dataset"] == dataset) & (results["engine"].isin(ENGINES))
    ]
    _, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(
        data=data,
        x="workload",
        y="seconds",
        hue="engine",
        hue_order=ENGINES,
        order=list(WORKLOADS),
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_xlabel("workload (from simple to complex)")
    ax.set_ylabel("median time (s, log scale)")
    ax.set_title(f"Time per workload on the {dataset} dataset")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="engine", loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def cell3_12_plot_scaling(results: pd.DataFrame) -> None:
    """
    Plot how the total time of all the workloads grows with the data size.

    :param results: output of `cell3_11_benchmark_workloads()`
    """
    data = (
        results[results["engine"].isin(ENGINES)]
        .groupby(["rows", "engine"], as_index=False)["seconds"]
        .sum()
    )
    _, ax = plt.subplots(figsize=(7, 4))
    sns.lineplot(
        data=data,
        x="rows",
        y="seconds",
        hue="engine",
        hue_order=ENGINES,
        marker="o",
        ax=ax,
    )
    ax.set_xlabel("number of trades")
    ax.set_ylabel("total time of the 8 workloads (s)")
    ax.set_title("Scaling with the data size")
    plt.show()


# #############################################################################
# Cell 3.13: Peak memory per workload
# #############################################################################


def cell3_13_measure_peak_memory(path: str) -> pd.DataFrame:
    """
    Measure the peak memory of every workload and engine, in a child process.

    Each run loads the dataset and runs one workload, so the peak includes
    the data, the result, and the intermediate copies.

    :param path: Parquet path of the dataset
    :return: one row per (workload, engine) with the peak memory in MB
    """
    rows = []
    for workload in WORKLOADS:
        for engine in ENGINES:
            spec = {
                "kind": "workload",
                "engine": engine,
                "path": path,
                "workload": workload,
            }
            result = run_with_memory_budget(spec)
            rows.append(
                {
                    "workload": workload,
                    "engine": engine,
                    "peak_mb": result["peak_mb"],
                }
            )
    return pd.DataFrame(rows)


def cell3_13_plot_peak_memory(memory: pd.DataFrame) -> None:
    """
    Plot the peak memory of every workload by engine.

    :param memory: output of `cell3_13_measure_peak_memory()`
    """
    _, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(
        data=memory,
        x="workload",
        y="peak_mb",
        hue="engine",
        hue_order=ENGINES,
        order=list(WORKLOADS),
        ax=ax,
    )
    ax.set_xlabel("workload")
    ax.set_ylabel("peak process memory (MB)")
    ax.set_title("Peak memory per workload (load + compute)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="engine", loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


# #############################################################################
# Cell 4.2: Run every engine under the memory budget
# #############################################################################


def cell4_2_plot_memory_vs_budget(
    results: pd.DataFrame, budget_mb: float
) -> None:
    """
    Plot the peak memory of every engine on the large dataset vs the budget.

    :param results: output of `run_engines_with_budget()`
    :param budget_mb: memory budget in MB
    """
    data = results.reset_index()
    colors = ["tab:green" if s == "ok" else "tab:red" for s in data["status"]]
    _, ax = plt.subplots(figsize=(8, 4))
    ax.bar(data["engine"], data["peak_mb"], color=colors)
    ax.axhline(
        budget_mb,
        color="black",
        linestyle="--",
        label=f"budget {budget_mb:.0f} MB",
    )
    ax.legend(loc="center right")
    for i, row in data.iterrows():
        label = "stopped"
        if row["status"] == "ok":
            label = f"{row['seconds']:.1f} s"
        ax.text(i, row["peak_mb"], label, ha="center", va="bottom")
    ax.set_ylabel("peak memory (MB)")
    ax.set_title("1-minute bars on the large dataset (red: stopped)")
    plt.show()


# #############################################################################
# Cell 4.3: Memory vs data size
# #############################################################################


def cell4_3_memory_vs_size(
    paths: Dict[str, Dict[str, str]], names: List[str], engines: List[str]
) -> pd.DataFrame:
    """
    Measure the peak memory of the bars task for several data sizes.

    The tasks run without a memory budget, so every engine finishes.

    :param paths: output of `cell1_4_build_datasets()`
    :param names: dataset names, from the smallest to the largest
    :param engines: engines to compare
    :return: one row per (dataset, engine) with rows and peak memory
    """
    rows = []
    for name in names:
        path = paths[name]["csv"]
        num_rows = (
            pl.scan_parquet(paths[name]["parquet"])
            .select(pl.len())
            .collect()
            .item()
        )
        for engine in engines:
            spec = {"kind": "bars_csv", "engine": engine, "path": path}
            result = run_with_memory_budget(spec)
            rows.append(
                {
                    "dataset": name,
                    "rows": num_rows,
                    "engine": engine,
                    "peak_mb": result["peak_mb"],
                    "seconds": result["seconds"],
                }
            )
    return pd.DataFrame(rows)


def cell4_3_plot_memory_vs_size(
    memory: pd.DataFrame, budget_mb: Optional[float] = None
) -> None:
    """
    Plot the peak memory of each engine against the number of trades.

    :param memory: output of `cell4_3_memory_vs_size()`
    :param budget_mb: draw the memory budget as a horizontal line, if given
    """
    _, ax = plt.subplots(figsize=(7, 4))
    sns.lineplot(
        data=memory, x="rows", y="peak_mb", hue="engine", marker="o", ax=ax
    )
    if budget_mb is not None:
        ax.axhline(budget_mb, color="black", linestyle="--", label="budget")
    ax.set_xlabel("number of trades")
    ax.set_ylabel("peak memory (MB)")
    ax.set_title("Memory grows with the data, except when streaming")
    ax.legend()
    plt.show()
