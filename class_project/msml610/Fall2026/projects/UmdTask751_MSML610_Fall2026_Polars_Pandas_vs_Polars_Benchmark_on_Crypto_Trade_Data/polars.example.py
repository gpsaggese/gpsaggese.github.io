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
# # Pandas vs Polars: a Benchmark on Crypto Trade Data
#
# This notebook benchmarks pandas and Polars on typical market-data
# workloads, using real ETHUSDT trades from the Binance public data
# repository.
#
# The pedagogical arc:
# - Part 1: Ingest the data, and compare loading from CSV and Parquet
# - Part 2: Define the benchmark workloads (coming next)
# - Part 3: Measure run time and memory, and plot the results (coming next)
#
# References:
# - Binance public data: https://data.binance.vision/
# - Polars user guide: https://docs.pola.rs/
# - Project spec: `class_project/project_descriptions/MSML610/Polars_Project_Description.md`

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import pandas as pd
import polars as pl

import helpers.hnotebook as hnotebook

import polars_utils as plutil

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
plutil.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

print("pandas version:", pd.__version__)
print("polars version:", pl.__version__)

# %% [markdown]
# # Part 1: Ingest the Data
#
# ## Cell 1.1: Configuration
#
# **Goal**
# - Fix the symbol, the dates, and the three dataset sizes used in the whole
#   benchmark
#
# **Explanation**
# - The data is the Binance *aggregated trades* of `ETHUSDT`: one row per
#   group of trades at the same price and time
# - The three sizes (1, 7, and 28 days) let us see how each library scales
#   with the amount of data
# - The data is stored in `data/`, which is excluded from git, since data
#   files must not be committed to the repo

# %%
SYMBOL = "ETHUSDT"
START_DATE = "2026-10-01"
# Dataset name -> number of days, starting at START_DATE.
SIZES = {"1d": 1, "7d": 7, "28d": 28}
# Month of the Binance 1-minute bars used as a reference later.
KLINES_MONTH = "2026-10"
DATA_DIR = "data"
# Number of runs per timing; the median is reported.
NUM_RUNS = 3

dates = plutil.get_dates(START_DATE, max(SIZES.values()))
print(f"{len(dates)} days: {dates[0]} .. {dates[-1]}")

# %% [markdown]
# ## Cell 1.2: Download the trades and the reference bars
#
# **Goal**
# - Download the daily zipped CSVs and the monthly 1-minute klines
#
# **Explanation**
# - Each daily file is about 15 MB zipped and 50 MB unzipped
# - Files already on disk are skipped, so re-running the cell is cheap
# - The CSVs have no header, so the column names come from
#   `plutil.AGG_TRADES_SCHEMA`

# %%
daily_csvs = plutil.download_agg_trades(SYMBOL, dates, DATA_DIR)
klines_csv = plutil.download_klines_1m(SYMBOL, KLINES_MONTH, DATA_DIR)
print(f"Downloaded {len(daily_csvs)} daily trade files")
print("Reference bars:", klines_csv)

# %% [markdown]
# ## Cell 1.3: A first look at the data
#
# **Goal**
# - Check the columns and the units before benchmarking anything
#
# **Explanation**
# - `timestamp` is in **microseconds** since the epoch (Binance switched from
#   milliseconds to microseconds for spot data in 2025)
# - `is_buyer_maker` tells whether the buyer was the passive side, i.e., the
#   trade was a sell hitting a resting buy order

# %%
trades_1d = plutil.load_csv_polars(daily_csvs[0])
display(trades_1d.head())
display(trades_1d.describe())

# %%
# Convert the first and last timestamps to dates, to check the unit.
first_last = trades_1d.select(
    pl.col("timestamp").min().cast(pl.Datetime("us")).alias("first_trade"),
    pl.col("timestamp").max().cast(pl.Datetime("us")).alias("last_trade"),
)
display(first_last)

# %% [markdown]
# ## Cell 1.4: Build the three datasets in CSV and Parquet
#
# **Goal**
# - Concatenate 1, 7, and 28 days into one file per size, in both CSV and
#   Parquet format
#
# **Explanation**
# - CSV is text: easy to read by humans, but every number must be parsed
# - Parquet is a compressed, columnar, typed binary format: it stores each
#   column together with its type, so loading is mostly a memory copy

# %%
paths = plutil.build_datasets(daily_csvs, SIZES, DATA_DIR)
display(plutil.describe_datasets(paths))

# %% [markdown]
# ## Cell 1.5: Compare load times
#
# **Goal**
# - Measure how long pandas and Polars take to load each dataset from CSV and
#   from Parquet
#
# **Explanation**
# - Each load is run `NUM_RUNS` times and the median time is reported
# - Both libraries parse the same column types, so the comparison is fair
# - `polars_speedup` is pandas time divided by Polars time

# %%
load_results = plutil.benchmark_loads(paths, num_runs=NUM_RUNS)
display(plutil.load_times_table(load_results))

# %%
plutil.plot_load_times(load_results)

# %% [markdown]
# **Key observations**
# - Parquet is about 8x smaller than CSV and loads 10-20x faster for both
#   libraries, because no text has to be parsed
# - On CSV, Polars is 4.8x faster than pandas on 1 day, 6.8x on 7 days, and
#   12.3x on 28 days (6.3 s vs 0.5 s): Polars parses in parallel on all CPU
#   cores, while pandas uses one core
# - The speedup grows with the data size: on small files fixed overheads
#   dominate, on large files the parallel parsing pays off
# - On Parquet the gap is smaller (1.1x to 2.1x), since both libraries read it
#   through Arrow and most of the time is a memory copy

# %%
