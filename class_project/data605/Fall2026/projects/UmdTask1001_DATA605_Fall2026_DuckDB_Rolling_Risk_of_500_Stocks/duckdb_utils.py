"""
Utility functions for the DuckDB tutorial on the rolling risk of S&P 500 stocks.

The notebooks only orchestrate and display: data acquisition, the SQL query
builders, the cross-checks against pandas and Polars, the benchmarks, and the
plots live here.

- Data: daily bars of the current S&P 500 members from yfinance, the VIX close
  from FRED, and a synthetic market with the same schema when the network is
  not available
- SQL: one builder per query, parameterized by the source (CSV glob, Parquet
  file, native table, or data frame), so the same query can be timed on every
  source
- Engines: the heaviest query (rolling volatility and drawdown) re-implemented
  in pandas and Polars, to check the results and compare time and memory

Import as:

import class_project.data605.Fall2026.projects.UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks.duckdb_utils as cdfpddu
"""

import io
import json
import logging
import os
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns

try:
    import helpers.hdbg as hdbg
    import helpers.hnotebook as hnotebo

    _HAS_HELPERS = True
except ImportError:  # pragma: no cover
    # Allow running outside the class container, e.g., in the benchmark
    # subprocesses or on a laptop without `helpers` on the path.
    _HAS_HELPERS = False

_LOG = logging.getLogger(__name__)

# #############################################################################
# Constants
# #############################################################################

# Dir of this file, so that paths do not depend on the notebook's cwd.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_THIS_DIR, "data")
CONSTITUENTS_PATH = os.path.join(DATA_DIR, "sp500_constituents.csv")
# Period requested by the project description.
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
# Trading days per year, used to annualize the daily volatility.
TRADING_DAYS = 252
# One trading month, the window of the rolling volatility.
VOL_WINDOW = 21
# One trading quarter, the window of the rolling beta.
BETA_WINDOW = 63
# Market proxy for the beta, downloaded with the members.
MARKET_TICKER = "SPY"
# VIX buckets, in index points: calm, normal, stressed, crisis.
VIX_BUCKET_EDGES = (15.0, 20.0, 30.0)
_FRED_VIX_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    global _LOG
    if _HAS_HELPERS:
        hnotebo.init_loggers(notebook_log, utils_log=_LOG)
    else:
        _LOG = notebook_log


def _dassert(cond: bool, msg: str) -> None:
    """
    Assert with `hdbg.dassert` when `helpers` is available.

    :param cond: condition that must hold
    :param msg: message reported when it does not
    """
    if _HAS_HELPERS:
        hdbg.dassert(cond, msg)
    elif not cond:
        raise AssertionError(msg)


# #############################################################################
# Universe
# #############################################################################


def load_constituents(path: str = CONSTITUENTS_PATH) -> pd.DataFrame:
    """
    Load the current S&P 500 members with their GICS sector.

    The file is a snapshot of today's members (see `data/README.md`), which is
    the source of the survivorship bias discussed in the example notebook.

    :param path: CSV file with `ticker`, `name`, `sector`, `date_added`
    :return: one row per member
    """
    df = pd.read_csv(path)
    _dassert(
        {"ticker", "name", "sector", "date_added"} <= set(df.columns),
        f"Unexpected columns in {path}: {list(df.columns)}",
    )
    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
    return df


def to_yahoo_symbol(ticker: str) -> str:
    """
    Convert an exchange ticker to the symbol Yahoo Finance uses.

    Yahoo writes share classes with a dash, e.g., `BRK.B` is `BRK-B`.

    :param ticker: ticker as listed by S&P
    :return: Yahoo symbol
    """
    return ticker.replace(".", "-")


# #############################################################################
# Data acquisition: yfinance and FRED
# #############################################################################


def _ticker_csv_path(out_dir: str, ticker: str) -> str:
    """
    Return the path of the CSV file of one ticker.

    :param out_dir: dir with one CSV file per ticker
    :param ticker: ticker, possibly with a dot
    :return: path of the file
    """
    return os.path.join(out_dir, f"{to_yahoo_symbol(ticker)}.csv")


def _bars_from_yfinance_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Normalize the bars of one ticker returned by `yfinance.download`.

    :param raw: frame with `Open`, `High`, `Low`, `Close`, `Adj Close`,
        `Volume` indexed by date
    :param ticker: ticker to store in the `ticker` column
    :return: bars with lower-case columns and one row per trading day
    """
    df = raw.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    df = df.dropna(subset=["adj_close"])
    # A missing volume turns the column into floats, which would be written as
    # `123.0` and fail the `BIGINT` type pinned in `read_csv_glob_sql()`.
    df["volume"] = df["volume"].round().astype("Int64")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    df = df.reset_index()
    df.insert(1, "ticker", ticker)
    return df[
        ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    ]


def download_prices_yfinance(
    tickers: List[str],
    out_dir: str,
    *,
    start: str = START_DATE,
    end: str = END_DATE,
    batch_size: int = 50,
    overwrite: bool = False,
) -> List[str]:
    """
    Download daily bars from Yahoo Finance and write one CSV file per ticker.

    Files already on disk are skipped, so a second run is offline.

    :param tickers: tickers to download
    :param out_dir: dir that receives `<ticker>.csv`
    :param start: first date, inclusive
    :param end: last date, inclusive
    :param batch_size: number of tickers per `yfinance.download` call
    :param overwrite: download again the tickers already on disk
    :return: tickers that could not be downloaded
    """
    import yfinance as yf

    # `yfinance` logs one error per failed ticker; the failures are reported
    # once at the end instead.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    os.makedirs(out_dir, exist_ok=True)
    todo = [
        t
        for t in tickers
        if overwrite or not os.path.exists(_ticker_csv_path(out_dir, t))
    ]
    _LOG.info(
        "Downloading %d of %d tickers from Yahoo Finance", len(todo), len(tickers)
    )
    # `yfinance` treats `end` as exclusive.
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime(
        "%Y-%m-%d"
    )
    failed = []
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        symbols = [to_yahoo_symbol(t) for t in batch]
        raw = yf.download(
            symbols,
            start=start,
            end=end_exclusive,
            auto_adjust=False,
            group_by="ticker",
            multi_level_index=True,
            threads=True,
            progress=False,
        )
        for ticker, symbol in zip(batch, symbols):
            if symbol not in raw.columns.get_level_values(0):
                failed.append(ticker)
                continue
            bars = _bars_from_yfinance_frame(raw[symbol], ticker)
            if bars.empty:
                failed.append(ticker)
                continue
            bars.to_csv(_ticker_csv_path(out_dir, ticker), index=False)
        _LOG.info("Batch %d: %d tickers done", i // batch_size + 1, len(batch))
    if failed:
        _LOG.warning("No data for %d tickers: %s", len(failed), failed[:20])
    return failed


def download_vix(
    path: str, *, start: str = START_DATE, end: str = END_DATE
) -> pd.DataFrame:
    """
    Download the daily VIX close from FRED, falling back to Yahoo's `^VIX`.

    FRED publishes `VIXCLS` with missing values on market holidays, which are
    dropped here: the ASOF join is what fills the gaps, without look-ahead.

    :param path: CSV file that receives `date`, `vix_close`
    :param start: first date, inclusive
    :param end: last date, inclusive
    :return: the VIX series
    """
    try:
        request = urllib.request.Request(
            _FRED_VIX_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            text = response.read().decode()
        df = pd.read_csv(io.StringIO(text))
        df.columns = ["date", "vix_close"]
        _LOG.info("VIX downloaded from FRED")
    except Exception as e:  # pylint: disable=broad-except
        _LOG.warning("FRED failed (%s), using Yahoo's ^VIX", e)
        import yfinance as yf

        raw = yf.download("^VIX", start=start, end=end, progress=False)
        df = pd.DataFrame(
            {"date": raw.index, "vix_close": np.asarray(raw["Close"]).ravel()}
        )
    df["date"] = pd.to_datetime(df["date"])
    df["vix_close"] = pd.to_numeric(df["vix_close"], errors="coerce")
    df = df.dropna()
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    df.to_csv(path, index=False)
    return df


# #############################################################################
# Data acquisition: synthetic market
# #############################################################################


def generate_synthetic_market(
    constituents: pd.DataFrame,
    *,
    n_tickers: Optional[int] = None,
    start: str = START_DATE,
    end: str = END_DATE,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate daily bars and a VIX series with the schema of the real data.

    Used when Yahoo Finance is not reachable, and by the API notebook to run
    in seconds. The model is a one-factor market with sector factors:
    - The market volatility follows a mean-reverting log process with two
      crash episodes, so that rolling risk and VIX buckets vary over time
    - Each stock has a beta in [0.5, 1.5], a sector factor, and an
      idiosyncratic noise
    - Some stocks start late (IPOs) and the VIX has holes, like the real data

    :param constituents: members with `ticker` and `sector`
    :param n_tickers: number of members to simulate, all if `None`
    :param start: first date
    :param end: last date
    :param seed: seed of the random generator
    :return: bars (same columns as the yfinance CSVs, including `SPY`) and
        the VIX (`date`, `vix_close`)
    """
    rng = np.random.default_rng(seed)
    members = constituents.sort_values("ticker")
    if n_tickers is not None:
        # Spread the sample over the sectors instead of taking the first
        # tickers alphabetically.
        members = members.sample(n=n_tickers, random_state=seed).sort_values(
            "ticker"
        )
    dates = pd.bdate_range(start, end)
    n_days = len(dates)
    # Market volatility: mean-reverting log-vol around 16% annualized.
    log_vol = np.empty(n_days)
    log_vol[0] = np.log(0.16)
    for t in range(1, n_days):
        log_vol[t] = (
            log_vol[t - 1]
            + 0.02 * (np.log(0.16) - log_vol[t - 1])
            + 0.08 * rng.standard_normal()
        )
    market_vol = np.exp(log_vol)
    # Two stress episodes, one sharp and one slow, like 2020 and 2022.
    for center, width, height in ((0.52, 0.015, 0.45), (0.75, 0.06, 0.10)):
        bump = height * np.exp(
            -0.5 * ((np.arange(n_days) / n_days - center) / width) ** 2
        )
        market_vol += bump
    market_ret = 0.08 / TRADING_DAYS + market_vol / np.sqrt(
        TRADING_DAYS
    ) * rng.standard_normal(n_days)
    # Crashes come with negative drift.
    market_ret -= 0.6 * (market_vol - market_vol.mean()) / TRADING_DAYS * 3
    sectors = sorted(members["sector"].unique())
    sector_ret = {
        s: 0.10 * market_vol / np.sqrt(TRADING_DAYS) * rng.standard_normal(n_days)
        for s in sectors
    }
    frames = []

    def _bars(ticker: str, rets: np.ndarray, first_day: int) -> pd.DataFrame:
        rets = rets[first_day:]
        adj_close = 50 * np.exp(rng.uniform(0, 2)) * np.exp(np.cumsum(rets))
        # A constant dividend factor makes `close` differ from `adj_close`.
        close = adj_close * rng.uniform(1.0, 1.3)
        spread = np.abs(rng.standard_normal(len(rets))) * 0.01
        return pd.DataFrame(
            {
                "date": dates[first_day:],
                "ticker": ticker,
                "open": close * (1 + 0.3 * spread * rng.choice([-1, 1])),
                "high": close * (1 + spread),
                "low": close * (1 - spread),
                "close": close,
                "adj_close": adj_close,
                "volume": rng.integers(5e5, 5e7, len(rets)),
            }
        )

    frames.append(_bars(MARKET_TICKER, market_ret, 0))
    for _, row in members.iterrows():
        beta = rng.uniform(0.5, 1.5)
        idio_vol = rng.uniform(0.15, 0.40) / np.sqrt(TRADING_DAYS)
        rets = (
            beta * market_ret
            + sector_ret[row["sector"]]
            # Fat tails (Student t with 4 degrees of freedom, unit variance),
            # clipped so that a single draw cannot be a 10x move.
            + idio_vol
            * np.clip(rng.standard_t(df=4, size=n_days) / np.sqrt(2), -8, 8)
        )
        # About 8% of the members list during the period.
        first_day = (
            int(rng.integers(0, n_days // 2)) if rng.random() < 0.08 else 0
        )
        frames.append(_bars(row["ticker"], rets, first_day))
    prices = pd.concat(frames, ignore_index=True)
    # VIX: a noisy, lagging read of the market volatility, with ~3% of the
    # days missing like the holidays in FRED.
    vix = 100 * pd.Series(market_vol).ewm(span=5).mean().to_numpy()
    vix = vix * np.exp(0.05 * rng.standard_normal(n_days))
    keep = rng.random(n_days) > 0.03
    vix_df = pd.DataFrame({"date": dates[keep], "vix_close": vix[keep].round(2)})
    return prices, vix_df


def write_prices_per_ticker(prices: pd.DataFrame, out_dir: str) -> int:
    """
    Write one CSV file per ticker, the layout the yfinance download produces.

    :param prices: bars of all tickers
    :param out_dir: dir that receives `<ticker>.csv`
    :return: number of files written
    """
    os.makedirs(out_dir, exist_ok=True)
    n_files = 0
    for ticker, df in prices.groupby("ticker", sort=False):
        df.to_csv(_ticker_csv_path(out_dir, ticker), index=False)
        n_files += 1
    return n_files


# #############################################################################
# Data acquisition: entry point
# #############################################################################


def get_paths(data_dir: str = DATA_DIR) -> Dict[str, str]:
    """
    Return the paths of every file the tutorial reads or writes.

    :param data_dir: root of the data
    :return: map from name to path
    """
    return {
        "data_dir": data_dir,
        "csv_dir": os.path.join(data_dir, "prices_csv"),
        "csv_glob": os.path.join(data_dir, "prices_csv", "*.csv"),
        "parquet": os.path.join(data_dir, "prices.parquet"),
        "duckdb": os.path.join(data_dir, "risk.duckdb"),
        "vix": os.path.join(data_dir, "vix.csv"),
        "source": os.path.join(data_dir, "data_source.txt"),
    }


def _clear_cache(paths: Dict[str, str]) -> None:
    """
    Delete the downloaded or generated data, keeping the constituents file.

    :param paths: the paths from `get_paths()`
    """
    if os.path.isdir(paths["csv_dir"]):
        for name in os.listdir(paths["csv_dir"]):
            os.remove(os.path.join(paths["csv_dir"], name))
    for key in ("vix", "source"):
        if os.path.exists(paths[key]):
            os.remove(paths[key])


def prepare_data(
    *,
    source: str = "yfinance",
    data_dir: str = DATA_DIR,
    n_tickers: Optional[int] = None,
    start: str = START_DATE,
    end: str = END_DATE,
    seed: int = 0,
) -> Dict[str, str]:
    """
    Make sure the per-ticker CSV files and the VIX file exist on disk.

    - `source="yfinance"` downloads the members and `SPY` from Yahoo and the
      VIX from FRED, and falls back to the synthetic market if Yahoo returns
      nothing (e.g., no network)
    - `source="synthetic"` always generates the data
    The data source actually used is written to `data_source.txt`, so a
    reader of the outputs knows which one they are looking at.

    :param source: `yfinance` or `synthetic`
    :param data_dir: root of the data
    :param n_tickers: number of members, all if `None`
    :param start: first date
    :param end: last date
    :param seed: seed of the synthetic generator
    :return: the paths from `get_paths()`
    """
    _dassert(source in ("yfinance", "synthetic"), f"Invalid source={source}")
    paths = get_paths(data_dir)
    constituents = load_constituents()
    tickers = constituents["ticker"].tolist()
    if n_tickers is not None:
        tickers = tickers[:n_tickers]
    # Drop a cache produced by the other source, so that synthetic files are
    # never reported as yfinance data and vice versa.
    if os.path.exists(paths["source"]):
        with open(paths["source"]) as f:
            cached = f.read().strip()
        if cached != source:
            _LOG.info("Clearing the %s cache in %s", cached, data_dir)
            _clear_cache(paths)
    used = source
    if source == "yfinance":
        try:
            # Probe with one ticker, so that an offline run falls back in
            # seconds instead of failing 500 times.
            probe = download_prices_yfinance(
                [MARKET_TICKER], paths["csv_dir"], start=start, end=end
            )
            if probe:
                raise RuntimeError("Yahoo Finance is not reachable")
            failed = download_prices_yfinance(
                tickers + [MARKET_TICKER], paths["csv_dir"], start=start, end=end
            )
            got_data = len(failed) < 0.5 * (len(tickers) + 1)
        except Exception as e:  # pylint: disable=broad-except
            _LOG.warning("Download failed: %s", e)
            got_data = False
        if got_data and not os.path.exists(paths["vix"]):
            # Real prices with a synthetic VIX would be a silent mix, so a
            # VIX failure stops here instead of falling back.
            try:
                download_vix(paths["vix"], start=start, end=end)
            except Exception as e:  # pylint: disable=broad-except
                raise RuntimeError(
                    "Prices downloaded, but the VIX could not be fetched from "
                    f"FRED or Yahoo ({e}). Re-run, or save FRED's VIXCLS as "
                    f"{paths['vix']} with columns date,vix_close"
                ) from e
        if not got_data:
            _LOG.warning("Falling back to the synthetic market")
            used = "synthetic"
    if used == "synthetic":
        prices, vix = generate_synthetic_market(
            constituents, n_tickers=n_tickers, start=start, end=end, seed=seed
        )
        _clear_cache(paths)
        write_prices_per_ticker(prices, paths["csv_dir"])
        vix.to_csv(paths["vix"], index=False)
    with open(paths["source"], "w") as f:
        f.write(used + "\n")
    n_files = len(os.listdir(paths["csv_dir"]))
    _LOG.info(
        "Data source: %s, %d CSV files in %s", used, n_files, paths["csv_dir"]
    )
    return paths


def get_data_source(paths: Dict[str, str]) -> str:
    """
    Return the data source written by `prepare_data()`.

    :param paths: the paths from `get_paths()`
    :return: `yfinance` or `synthetic`
    """
    with open(paths["source"]) as f:
        return f.read().strip()


# #############################################################################
# DuckDB: connection and ingestion
# #############################################################################


def connect(
    database: str = ":memory:",
    *,
    threads: Optional[int] = None,
    memory_limit: Optional[str] = None,
) -> duckdb.DuckDBPyConnection:
    """
    Open a DuckDB connection and apply the resource settings.

    :param database: file of a persistent database, or `:memory:`
    :param threads: number of worker threads, DuckDB's default if `None`
    :param memory_limit: e.g., `"2GB"`, DuckDB's default (80% of RAM) if `None`
    :return: the connection
    """
    con = duckdb.connect(database)
    if threads is not None:
        con.execute(f"SET threads = {int(threads)}")
    if memory_limit is not None:
        con.execute(f"SET memory_limit = '{memory_limit}'")
    return con


def read_csv_glob_sql(csv_glob: str) -> str:
    """
    Return the table function that reads every per-ticker CSV file as one table.

    The types are pinned instead of sniffed, so that every file agrees on
    them, e.g., a ticker whose volume is always small is not read as `INT32`.

    :param csv_glob: glob pattern, e.g., `data/prices_csv/*.csv`
    :return: SQL expression usable in a `FROM` clause
    """
    columns = (
        "{'date': 'DATE', 'ticker': 'VARCHAR', 'open': 'DOUBLE', "
        "'high': 'DOUBLE', 'low': 'DOUBLE', 'close': 'DOUBLE', "
        "'adj_close': 'DOUBLE', 'volume': 'BIGINT'}"
    )
    return f"read_csv('{csv_glob}', header = true, columns = {columns})"


def csv_to_parquet(
    con: duckdb.DuckDBPyConnection, csv_glob: str, parquet_path: str
) -> int:
    """
    Convert the per-ticker CSV files into one Parquet file with `COPY`.

    Rows are sorted by ticker and date, so that the row groups of a ticker are
    contiguous and the min/max statistics let DuckDB skip the others.

    :param con: DuckDB connection
    :param csv_glob: glob pattern of the CSV files
    :param parquet_path: Parquet file to write
    :return: number of rows written
    """
    con.execute(f"""
        COPY (
            SELECT * FROM {read_csv_glob_sql(csv_glob)}
            ORDER BY ticker, date
        ) TO '{parquet_path}' (FORMAT parquet, COMPRESSION zstd)
        """)
    n_rows = con.sql(f"SELECT count(*) FROM '{parquet_path}'").fetchall()[0][0]
    _LOG.info("Wrote %d rows to %s", n_rows, parquet_path)
    return n_rows


def load_native_table(duckdb_path: str, parquet_path: str, vix_path: str) -> None:
    """
    Load the prices and the VIX into a persistent `.duckdb` file.

    :param duckdb_path: database file, re-created from scratch
    :param parquet_path: Parquet file of the prices
    :param vix_path: CSV file of the VIX
    """
    for path in (duckdb_path, duckdb_path + ".wal"):
        if os.path.exists(path):
            os.remove(path)
    with duckdb.connect(duckdb_path) as con:
        con.execute(
            f"CREATE TABLE prices AS SELECT * FROM read_parquet('{parquet_path}')"
        )
        con.execute(
            f"CREATE TABLE vix AS SELECT date::DATE AS date, vix_close "
            f"FROM read_csv('{vix_path}') ORDER BY date"
        )
        # Flush the WAL so that the file size reflects the data.
        con.execute("CHECKPOINT")


def coverage_by_ticker(
    con: duckdb.DuckDBPyConnection, source: str
) -> pd.DataFrame:
    """
    Return the number of rows and the date range of each ticker.

    :param con: DuckDB connection
    :param source: SQL expression of the prices
    :return: one row per ticker
    """
    return con.sql(f"""
        SELECT ticker,
               count(*) AS n_rows,
               min(date) AS first_date,
               max(date) AS last_date
        FROM {source}
        GROUP BY ticker
        ORDER BY ticker
        """).df()


# #############################################################################
# SQL builders
# #############################################################################


def returns_sql(source: str) -> str:
    """
    Return the query of the daily simple returns, computed with `LAG`.

    The return uses the adjusted close, so splits and dividends do not show up
    as jumps. The first day of each ticker has a `NULL` return.

    :param source: SQL expression of the prices
    :return: SQL query with `ticker`, `date`, `adj_close`, `ret`
    """
    return f"""
    SELECT ticker,
           date,
           adj_close,
           adj_close / LAG(adj_close) OVER w - 1 AS ret
    FROM {source}
    WINDOW w AS (PARTITION BY ticker ORDER BY date)
    """


def rolling_risk_sql(source: str, *, window: int = VOL_WINDOW) -> str:
    """
    Return the query of the rolling volatility and of the drawdown.

    - `vol_21d`: sample standard deviation of the last `window` returns,
      annualized with `sqrt(252)`, `NULL` until `window` returns exist
    - `drawdown`: `adj_close / running max - 1`, always <= 0

    :param source: SQL expression of the prices
    :param window: number of returns in the volatility window
    :return: SQL query with one row per ticker and date
    """
    return f"""
    WITH r AS ({returns_sql(source)})
    SELECT ticker,
           date,
           adj_close,
           ret,
           CASE WHEN count(ret) OVER w_vol = {window}
                THEN stddev_samp(ret) OVER w_vol * sqrt({TRADING_DAYS})
           END AS vol_21d,
           adj_close / max(adj_close) OVER w_all - 1 AS drawdown
    FROM r
    WINDOW
        w_vol AS (PARTITION BY ticker ORDER BY date
                  ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW),
        w_all AS (PARTITION BY ticker ORDER BY date
                  ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
    """


def monthly_vol_rank_sql(source: str) -> str:
    """
    Return the query that ranks the stocks by volatility within each month.

    The monthly volatility is the standard deviation of the daily returns of
    the month, annualized. Months with fewer than 15 returns are dropped, so a
    listing in the middle of a month does not produce a noisy estimate.

    :param source: SQL expression of the prices
    :return: SQL query with `month`, `ticker`, `n_days`, `vol`, `vol_rank`
    """
    return f"""
    WITH r AS ({returns_sql(source)}),
    m AS (
        SELECT date_trunc('month', date) AS month,
               ticker,
               count(ret) AS n_days,
               stddev_samp(ret) * sqrt({TRADING_DAYS}) AS vol
        FROM r
        WHERE ticker <> '{MARKET_TICKER}'
        GROUP BY ALL
        HAVING count(ret) >= 15
    )
    SELECT *,
           RANK() OVER (PARTITION BY month ORDER BY vol DESC) AS vol_rank
    FROM m
    """


def vix_asof_sql(prices_source: str, vix_source: str) -> str:
    """
    Return the query that attaches the previous day's VIX close to each return.

    `ASOF JOIN ... ON r.date > v.date` picks, for each row, the latest VIX
    date strictly before the trading date. The strict `>` is what prevents
    look-ahead: the VIX of day t is only known at the close of day t, so it
    cannot explain the return of day t.

    :param prices_source: SQL expression of the prices
    :param vix_source: SQL expression of the VIX (`date`, `vix_close`)
    :return: SQL query with `ticker`, `date`, `ret`, `vix_date`, `vix_prev`
    """
    return f"""
    WITH r AS ({returns_sql(prices_source)})
    SELECT r.ticker,
           r.date,
           r.ret,
           v.date AS vix_date,
           v.vix_close AS vix_prev
    FROM r
    ASOF JOIN {vix_source} AS v
        ON r.date > v.date
    WHERE r.ret IS NOT NULL
    """


def vix_bucket_sql(prices_source: str, vix_source: str) -> str:
    """
    Return the query of the mean absolute daily return by VIX bucket.

    :param prices_source: SQL expression of the prices
    :param vix_source: SQL expression of the VIX
    :return: SQL query with one row per bucket
    """
    lo, mid, hi = VIX_BUCKET_EDGES
    return f"""
    WITH j AS ({vix_asof_sql(prices_source, vix_source)})
    SELECT CASE
               WHEN vix_prev < {lo} THEN '1: < {lo:g}'
               WHEN vix_prev < {mid} THEN '2: {lo:g}-{mid:g}'
               WHEN vix_prev < {hi} THEN '3: {mid:g}-{hi:g}'
               ELSE '4: >= {hi:g}'
           END AS vix_bucket,
           count(*) AS n_obs,
           count(DISTINCT date) AS n_days,
           avg(abs(ret)) AS mean_abs_ret,
           avg(abs(ret)) * sqrt({TRADING_DAYS}) AS mean_abs_ret_ann
    FROM j
    WHERE ticker <> '{MARKET_TICKER}'
    GROUP BY vix_bucket
    ORDER BY vix_bucket
    """


def rolling_beta_sql(source: str, *, window: int = BETA_WINDOW) -> str:
    """
    Return the query of the rolling beta of each stock against `SPY`.

    `REGR_SLOPE(y, x)` over a window frame is the OLS slope of the stock
    return on the market return over the last `window` days.

    :param source: SQL expression of the prices
    :param window: number of days in the regression window
    :return: SQL query with `ticker`, `date`, `beta`
    """
    return f"""
    WITH r AS ({returns_sql(source)}),
    mkt AS (SELECT date, ret AS mkt_ret FROM r WHERE ticker = '{MARKET_TICKER}'),
    j AS (
        SELECT r.ticker, r.date, r.ret, mkt.mkt_ret
        FROM r JOIN mkt USING (date)
        WHERE r.ticker <> '{MARKET_TICKER}' AND r.ret IS NOT NULL
    )
    SELECT ticker,
           date,
           CASE WHEN count(*) OVER w = {window}
                THEN regr_slope(ret, mkt_ret) OVER w
           END AS beta
    FROM j
    WINDOW w AS (PARTITION BY ticker ORDER BY date
                 ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW)
    """


def drawdown_by_sector_year_sql(risk_source: str, sectors_source: str) -> str:
    """
    Return the query of the median drawdown by sector and year.

    :param risk_source: SQL expression with `ticker`, `date`, `drawdown`
    :param sectors_source: SQL expression with `ticker`, `sector`
    :return: SQL query with `sector`, `year`, `median_drawdown`
    """
    return f"""
    SELECT s.sector,
           year(r.date) AS year,
           median(r.drawdown) AS median_drawdown
    FROM {risk_source} AS r
    JOIN {sectors_source} AS s USING (ticker)
    GROUP BY ALL
    ORDER BY ALL
    """


# #############################################################################
# Cross-checks
# #############################################################################


def max_abs_diff_returns_vs_pandas(
    con: duckdb.DuckDBPyConnection, source: str
) -> float:
    """
    Compare the DuckDB `LAG` returns with pandas `pct_change`.

    :param con: DuckDB connection
    :param source: SQL expression of the prices
    :return: maximum absolute difference over all the non-null returns
    """
    duck = con.sql(returns_sql(source) + " ORDER BY ticker, date").df()
    prices = con.sql(
        f"SELECT ticker, date, adj_close FROM {source} ORDER BY ticker, date"
    ).df()
    pandas_ret = prices.groupby("ticker")["adj_close"].pct_change()
    _dassert(len(duck) == len(pandas_ret), "Row counts differ")
    _dassert(
        (duck["ret"].isna() == pandas_ret.isna()).all(),
        "The NULL pattern of the returns differs",
    )
    return float((duck["ret"] - pandas_ret).abs().max())


def count_lookahead_rows(joined: pd.DataFrame) -> int:
    """
    Count the rows whose VIX date is not strictly before the trading date.

    :param joined: output of `vix_asof_sql()`
    :return: number of violating rows, 0 when the join is correct
    """
    return int((joined["vix_date"] >= joined["date"]).sum())


# #############################################################################
# The heaviest query in pandas and Polars
# #############################################################################


def rolling_risk_pandas(
    prices: pd.DataFrame, *, window: int = VOL_WINDOW
) -> pd.DataFrame:
    """
    Compute the rolling volatility and the drawdown with pandas.

    Same definition as `rolling_risk_sql()`.

    :param prices: bars with `ticker`, `date`, `adj_close`
    :param window: number of returns in the volatility window
    :return: one row per ticker and date
    """
    df = prices[["ticker", "date", "adj_close"]].sort_values(["ticker", "date"])
    g = df.groupby("ticker", sort=False)
    df["ret"] = g["adj_close"].pct_change()
    df["vol_21d"] = df.groupby("ticker", sort=False)["ret"].rolling(
        window, min_periods=window
    ).std().reset_index(level=0, drop=True) * np.sqrt(TRADING_DAYS)
    df["drawdown"] = df["adj_close"] / g["adj_close"].cummax() - 1
    return df.reset_index(drop=True)


def rolling_risk_polars(
    prices: pl.DataFrame, *, window: int = VOL_WINDOW
) -> pl.DataFrame:
    """
    Compute the rolling volatility and the drawdown with Polars.

    Same definition as `rolling_risk_sql()`.

    :param prices: bars with `ticker`, `date`, `adj_close`
    :param window: number of returns in the volatility window
    :return: one row per ticker and date
    """
    ret = (pl.col("adj_close") / pl.col("adj_close").shift(1) - 1).over("ticker")
    return (
        prices.lazy()
        .select("ticker", "date", "adj_close")
        .sort("ticker", "date")
        .with_columns(ret.alias("ret"))
        .with_columns(
            (
                pl.col("ret").rolling_std(window_size=window).over("ticker")
                * np.sqrt(TRADING_DAYS)
            ).alias("vol_21d"),
            (
                pl.col("adj_close") / pl.col("adj_close").cum_max().over("ticker")
                - 1
            ).alias("drawdown"),
        )
        .collect()
    )


def max_abs_diff_risk(a: pd.DataFrame, b: pd.DataFrame) -> Dict[str, float]:
    """
    Compare two rolling-risk tables on `vol_21d` and `drawdown`.

    :param a: first table with `ticker`, `date`, `vol_21d`, `drawdown`
    :param b: second table with the same columns
    :return: maximum absolute difference per column
    """
    keys = ["ticker", "date"]
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    _dassert(len(a) == len(b), f"Row counts differ: {len(a)} vs {len(b)}")
    a_dates = pd.to_datetime(a["date"]).to_numpy()
    b_dates = pd.to_datetime(b["date"]).to_numpy()
    _dassert(
        (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all(), "Keys differ"
    )
    _dassert((a_dates == b_dates).all(), "Dates differ")
    return {
        col: float(
            np.nanmax(np.abs(a[col].to_numpy(float) - b[col].to_numpy(float)))
        )
        for col in ("vol_21d", "drawdown")
    }


# #############################################################################
# Benchmarks
# #############################################################################


def time_call(fn: Any, *, n_repeats: int = 3) -> Tuple[float, float]:
    """
    Time a callable over a few repetitions, after one warm-up call.

    The warm-up loads the OS file cache, so every source is timed warm.

    :param fn: callable without arguments
    :param n_repeats: number of timed calls
    :return: mean and standard deviation of the wall time in seconds
    """
    fn()
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times)), float(np.std(times))


def benchmark_sources(
    con: duckdb.DuckDBPyConnection,
    sources: Dict[str, str],
    *,
    n_repeats: int = 3,
) -> pd.DataFrame:
    """
    Time the rolling-risk query on each source with the same connection.

    The query result is aggregated to one row, so the time measures the
    scan and the window computation, not the transfer of the rows to Python.
    Data frames must be registered with `con.register()` first: the
    replacement scan that finds a data frame by its variable name only looks
    at the caller's frame, which is this function, not the notebook.

    :param con: DuckDB connection that can see every source
    :param sources: map from label to SQL expression of the prices
    :param n_repeats: number of timed runs per source
    :return: one row per source with `mean_s`, `std_s`
    """
    rows = []
    for label, source in sources.items():
        sql = (
            "SELECT count(*), avg(vol_21d), min(drawdown) "
            f"FROM ({rolling_risk_sql(source)})"
        )
        mean_s, std_s = time_call(
            lambda: con.sql(sql).fetchall(), n_repeats=n_repeats
        )
        rows.append({"source": label, "mean_s": mean_s, "std_s": std_s})
        _LOG.info("%-28s %.3f s +/- %.3f", label, mean_s, std_s)
    return pd.DataFrame(rows)


def file_sizes(paths: Dict[str, str]) -> pd.DataFrame:
    """
    Return the size on disk of the CSV dir, the Parquet file, and the database.

    :param paths: the paths from `get_paths()`
    :return: one row per format with the size in MB
    """
    csv_bytes = sum(
        os.path.getsize(os.path.join(paths["csv_dir"], f))
        for f in os.listdir(paths["csv_dir"])
    )
    rows = [
        ("CSV (one file per ticker)", csv_bytes),
        ("Parquet (zstd)", os.path.getsize(paths["parquet"])),
        ("DuckDB native (.duckdb)", os.path.getsize(paths["duckdb"])),
    ]
    df = pd.DataFrame(rows, columns=["format", "bytes"])
    df["size_mb"] = (df["bytes"] / 1e6).round(1)
    df["vs_csv"] = (df["bytes"] / csv_bytes).round(3)
    return df.drop(columns="bytes")


def _peak_rss_mb() -> float:
    """
    Return the peak resident memory of this process in MB.

    On Linux this is `VmHWM` from `/proc/self/status`, which starts from zero
    in a new program. `getrusage().ru_maxrss` is not used there because Linux
    carries it across `exec`, so a child started from a large Jupyter kernel
    would report the kernel's peak.

    :return: peak resident set size in MB
    """
    if sys.platform.startswith("linux"):
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1e3
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, other systems KB.
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def _run_engine_job(engine: str, parquet_path: str) -> None:
    """
    Load the prices, compute the rolling risk, and print time and peak memory.

    Runs in a fresh Python process started by `measure_engines()`, so that the
    peak resident memory belongs to one engine only. DuckDB allocates outside
    the Python heap, so `tracemalloc` would miss it, while the OS-level peak
    RSS does not.

    :param engine: `baseline`, `duckdb`, `pandas`, or `polars`
    :param parquet_path: Parquet file of the prices
    """
    t0 = time.perf_counter()
    if engine == "duckdb":
        con = duckdb.connect()
        out = con.sql(
            "SELECT count(*), avg(vol_21d), min(drawdown) "
            f"FROM ({rolling_risk_sql(f'read_parquet({chr(39)}{parquet_path}{chr(39)})')})"
        ).fetchall()
    elif engine == "pandas":
        prices = pd.read_parquet(
            parquet_path, columns=["ticker", "date", "adj_close"]
        )
        df = rolling_risk_pandas(prices)
        out = [len(df), df["vol_21d"].mean(), df["drawdown"].min()]
    elif engine == "polars":
        prices = pl.read_parquet(
            parquet_path, columns=["ticker", "date", "adj_close"]
        )
        df = rolling_risk_polars(prices)
        out = [df.height, df["vol_21d"].mean(), df["drawdown"].min()]
    elif engine == "baseline":
        out = []
    else:
        raise ValueError(f"Invalid engine={engine}")
    elapsed = time.perf_counter() - t0
    peak_mb = _peak_rss_mb()
    print(
        json.dumps(
            {
                "engine": engine,
                "time_s": elapsed,
                "peak_rss_mb": peak_mb,
                "check": str(out),
            }
        )
    )


def measure_engines(
    parquet_path: str,
    *,
    engines: Tuple[str, ...] = ("baseline", "duckdb", "polars", "pandas"),
    n_repeats: int = 3,
) -> pd.DataFrame:
    """
    Measure time and peak memory of the rolling-risk query per engine.

    Each run is a fresh process that imports the same modules, so the
    `baseline` row (imports only) is the memory every engine pays anyway.

    :param parquet_path: Parquet file of the prices
    :param engines: engines to measure
    :param n_repeats: number of processes per engine
    :return: one row per engine with the mean time and the max peak RSS
    """
    code = (
        f"import sys; sys.path.insert(0, {_THIS_DIR!r}); "
        "import duckdb_utils as u; "
        "u._run_engine_job(sys.argv[1], sys.argv[2])"
    )
    rows = []
    for engine in engines:
        for _ in range(n_repeats):
            out = subprocess.run(
                [sys.executable, "-c", code, engine, parquet_path],
                capture_output=True,
                text=True,
                check=True,
            )
            rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
    df = pd.DataFrame(rows)
    summary = df.groupby("engine", sort=False).agg(
        time_s=("time_s", "mean"),
        time_std_s=("time_s", "std"),
        peak_rss_mb=("peak_rss_mb", "max"),
    )
    base = (
        summary.loc["baseline", "peak_rss_mb"]
        if "baseline" in summary.index
        else 0.0
    )
    summary["rss_above_baseline_mb"] = summary["peak_rss_mb"] - base
    return summary.round(3).reset_index()


def describe_ranking(
    df: pd.DataFrame, *, label_col: str, value_col: str, unit: str
) -> str:
    """
    Describe a benchmark column as one sentence, from best to worst.

    :param df: benchmark results
    :param label_col: column with the names, e.g., `engine`
    :param value_col: column to rank, lower is better
    :param unit: unit printed after the best value, e.g., `s`
    :return: e.g., "polars 0.21 s, then pandas (1.4x), duckdb (2.6x)"
    """
    df = df.sort_values(value_col).reset_index(drop=True)
    best = df.loc[0, value_col]
    parts = [f"{df.loc[0, label_col]} {best:.2f} {unit}"]
    for _, row in df.iloc[1:].iterrows():
        ratio = row[value_col] / best if best > 0 else float("nan")
        parts.append(f"{row[label_col]} ({ratio:.1f}x)")
    return parts[0] + ", then " + ", ".join(parts[1:])


# #############################################################################
# Plots
# #############################################################################


def plot_coverage(coverage: pd.DataFrame) -> None:
    """
    Plot the histogram of the number of rows and of the first date per ticker.

    :param coverage: output of `coverage_by_ticker()`
    """
    _, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].hist(coverage["n_rows"], bins=40, color="#3182bd")
    axes[0].set_title("Trading days per ticker")
    axes[0].set_xlabel("rows")
    axes[0].set_ylabel("tickers")
    axes[1].hist(pd.to_datetime(coverage["first_date"]), bins=40, color="#e6550d")
    axes[1].set_title("First date per ticker (late starts = listings)")
    axes[1].set_xlabel("first date")
    plt.tight_layout()
    plt.show()


def plot_risk_examples(risk: pd.DataFrame, tickers: List[str]) -> None:
    """
    Plot the price, the rolling volatility, and the drawdown of a few tickers.

    :param risk: output of `rolling_risk_sql()` as a data frame
    :param tickers: tickers to plot
    """
    _, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ticker in tickers:
        df = risk[risk["ticker"] == ticker].sort_values("date")
        axes[0].plot(
            df["date"], df["adj_close"] / df["adj_close"].iloc[0], label=ticker
        )
        axes[1].plot(df["date"], df["vol_21d"], label=ticker)
        axes[2].plot(df["date"], df["drawdown"], label=ticker)
    axes[0].set_ylabel("growth of $1")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("21-day vol (ann.)")
    axes[2].set_ylabel("drawdown")
    axes[0].legend(ncol=len(tickers))
    plt.tight_layout()
    plt.show()


def plot_vix_buckets(buckets: pd.DataFrame) -> None:
    """
    Plot the mean absolute daily return by VIX bucket.

    :param buckets: output of `vix_bucket_sql()` as a data frame
    """
    _, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(buckets["vix_bucket"], 100 * buckets["mean_abs_ret"], color="#756bb1")
    for x, (val, n) in enumerate(zip(buckets["mean_abs_ret"], buckets["n_days"])):
        ax.text(x, 100 * val, f"{n} days", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("previous day's VIX close")
    ax.set_ylabel("mean |daily return| (%)")
    ax.set_title("Next-day move size by VIX regime (no look-ahead)")
    plt.tight_layout()
    plt.show()


def plot_benchmark(df: pd.DataFrame, *, label_col: str, title: str) -> None:
    """
    Plot a horizontal bar chart of mean times with their standard deviation.

    :param df: frame with `label_col`, `mean_s` or `time_s`, and the std
    :param label_col: column with the bar labels
    :param title: plot title
    """
    mean_col = "mean_s" if "mean_s" in df.columns else "time_s"
    std_col = "std_s" if "std_s" in df.columns else "time_std_s"
    _, ax = plt.subplots(figsize=(8, 0.5 * len(df) + 1.2))
    ax.barh(df[label_col], df[mean_col], xerr=df[std_col], color="#31a354")
    ax.invert_yaxis()
    ax.set_xlabel("seconds")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_drawdown_heatmap(df: pd.DataFrame, *, title: str) -> None:
    """
    Plot the median drawdown by sector and year as a heatmap.

    :param df: output of `drawdown_by_sector_year_sql()` as a data frame
    :param title: plot title
    """
    grid = df.pivot(index="sector", columns="year", values="median_drawdown")
    _, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(
        100 * grid,
        annot=True,
        fmt=".0f",
        cmap="Reds_r",
        cbar_kws={"label": "median drawdown (%)"},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.show()
