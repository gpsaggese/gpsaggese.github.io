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
# - This notebook benchmarks pandas and Polars on a month of real ETHUSDT
#   trades from the Binance public data repository (about 16.6 million rows),
#   on workloads a quant analyst runs every day
# - The pedagogical arc:
#   - Part 1, ingest: download the trades, store them as CSV and Parquet, and
#     compare load times
#   - Part 2, the wall: try to build 1-minute bars over the whole month with
#     pandas on a machine with a 1 GB memory budget, and watch it fail
#   - Part 3, the ladder: step back to 1, 3, and 7 days, and compare pandas,
#     Polars eager, and Polars lazy on 8 workloads of growing complexity
#   - Part 4, the return: go back to the full month and finish the task with
#     the Polars streaming engine, using a fraction of the budget
#
# References:
# - Binance public data: https://data.binance.vision/
# - Polars user guide: https://docs.pola.rs/
# - `polars.API.ipynb`: the Polars concepts used here, on toy data

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import pandas as pd
import polars as pl

# %%
import helpers.hintrospection as hintros
import helpers.hnotebook as hnotebook

import polars_utils as utils

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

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
# - Fix the symbol, the dates, the dataset sizes, and the memory budget used
#   in the whole notebook
#
# **Description**
# - The data is the Binance aggregated trades of `ETHUSDT`: one row per
#   group of trades at the same price and time
# - `LADDER` lists the datasets for the in-memory benchmark of Part 3: 1, 3,
#   and 7 days give three points to see how each library scales
# - `LARGE` is the full month, used in Parts 2 and 4
# - `MEMORY_BUDGET_MB` simulates a machine with 1 GB of memory for the data
#   work, e.g., a small cloud VM or a laptop busy with other applications
# - The data goes in `data/`, which is excluded from git

# %%
SYMBOL = "ETHUSDT"
START_DATE = "2026-10-01"
# Dataset name -> number of days, starting at START_DATE.
SIZES = {"1d": 1, "3d": 3, "7d": 7, "28d": 28}
LADDER = ["1d", "3d", "7d"]
LARGE = "28d"
# Month of the Binance 1-minute bars used to check our bars.
KLINES_MONTH = "2026-10"
DATA_DIR = "data"
# Number of runs per timing: the median is reported.
NUM_RUNS = 3
MEMORY_BUDGET_MB = 1000

dates = utils.get_dates(START_DATE, max(SIZES.values()))
print(f"{len(dates)} days: {dates[0]} .. {dates[-1]}")

# %% [markdown]
# ## Cell 1.2: Download the trades and the reference bars
#
# **Goal**
# - Download the daily zipped CSVs and the monthly 1-minute klines
#
# **Description**
# - Each daily file is about 15 MB zipped and 45 MB unzipped
# - Files already on disk are skipped, so re-running the cell is cheap
# - The CSVs have no header, so the column names come from
#   `utils.AGG_TRADES_SCHEMA`

# %%
daily_csvs = utils.cell1_2_download_agg_trades(SYMBOL, dates, DATA_DIR)
klines_csv = utils.cell1_2_download_klines_1m(SYMBOL, KLINES_MONTH, DATA_DIR)
print(f"Daily trade files: {len(daily_csvs)}")
print("Reference bars:", klines_csv)

# %% [markdown]
# ## Cell 1.3: A first look at the data
#
# **Goal**
# - Check the columns and the units before benchmarking anything
#
# **Description**
# - `timestamp` is in microseconds since the epoch (Binance switched from
#   milliseconds to microseconds for spot data in 2025)
# - `is_buyer_maker` is `True` when the buyer was the passive side: the trade
#   is a sell that hit a resting buy order

# %%
trades_1d = utils.load_csv_polars(daily_csvs[0])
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
# ## Cell 1.4: Build the datasets in CSV and Parquet
#
# **Goal**
# - Concatenate 1, 3, 7, and 28 days into one file per size, in both CSV and
#   Parquet format
#
# **Description**
# - CSV is text: easy to read by humans, but every number must be parsed
# - Parquet is a compressed, columnar, typed binary format: it stores each
#   column together with its type, so loading is mostly a memory copy
# - The files are written with `sink_csv()` and `sink_parquet()`, which
#   stream the daily files to disk without loading all of them in memory

# %%
paths = utils.cell1_4_build_datasets(daily_csvs, SIZES, DATA_DIR)
display(utils.cell1_4_describe_datasets(paths))

# %% [markdown]
# ## Cell 1.5: Compare load times
#
# **Goal**
# - Measure how long pandas and Polars take to load the ladder datasets from
#   CSV and from Parquet
#
# **Description**
# - Each load runs `NUM_RUNS` times and the median time is reported
# - Both libraries parse the same column types, so the comparison is fair
# - `polars_speedup` is the pandas time divided by the Polars time

# %%
load_results = utils.cell1_5_benchmark_loads(paths, LADDER, num_runs=NUM_RUNS)
display(utils.cell1_5_load_times_table(load_results))

# %%
utils.cell1_5_plot_load_times(load_results)

# %% [markdown]
# **Key observations**
# - Parquet loads much faster than CSV for both libraries: on 7 days, pandas
#   takes 1.94 s from CSV and 0.10 s from Parquet; no text is parsed and the
#   files are about 8 times smaller
# - The CSV speedup of Polars is the largest, from 6.7x on 1 day to 11.8x on
#   7 days, since Polars parses the file in parallel on all the CPU cores,
#   while pandas uses one core
# - On Parquet, Polars is still 1.8x to 2.7x faster, since both libraries
#   mostly copy memory
# - The CSV speedup grows with the size of the file: on small files the
#   fixed costs dominate
# - From now on, the benchmark loads Parquet, so it measures the computation
#   and not the parsing

# %% [markdown]
# # Part 2: The Wall
#
# ## Cell 2.1: The task and the memory budget
#
# **Goal**
# - Define the task of Parts 2 and 4, and check how much memory the data
#   needs
#
# **Description**
# - The task: build 1-minute bars for the whole month, straight from the raw
#   CSV, with
#   - Open, high, low, close: the first, highest, lowest, and last price of
#     the minute
#   - Volume and number of trades
#   - VWAP: $\sum (price \times quantity) / \sum quantity$, the average price
#     weighted by the traded quantity
# - The data has 8 columns of 8 bytes (numbers) or 1 byte (booleans), so the
#   estimate below is the memory needed just to hold the table, before any
#   computation
# - Each task runs in a separate Python process, and the notebook samples the
#   memory of that process
#   - If the process goes over `MEMORY_BUDGET_MB`, the notebook stops it,
#     like the operating system would on a machine with that much memory
#   - The notebook kernel keeps running, so we can look at the result

# %%
display(utils.cell2_1_estimate_memory(paths[LARGE]["parquet"]))

# %% [markdown]
# **Implementation** `run_with_memory_budget(spec, budget_mb, poll_seconds)`
# - Starts a child Python process that runs the task described by `spec`
# - Samples the memory allocated by the child every 10 ms with `psutil`
# - Stops the child if the memory goes over `budget_mb`, and returns the
#   status, the peak memory, and the time

# %%
hintros.print_obj_info(utils.run_with_memory_budget)

# %% [markdown]
# ## Cell 2.2: Run pandas on the full month
#
# **Goal**
# - Run the task with pandas, the way most notebooks do it: read the CSV,
#   then group by minute
#
# **Description**
# - `bars_from_csv_pandas()` loads every column with `pd.read_csv()`, then
#   computes the bars with `groupby().agg()`
# - For a stopped run, `seconds` is the time until it was stopped

# %%
wall = utils.run_engines_with_budget(
    "bars_csv", ["pandas"], paths[LARGE]["csv"], MEMORY_BUDGET_MB
)
display(wall)

# %% [markdown]
# **Key observations**
# - pandas goes over the 1000 MB budget after about 8 seconds, while still
#   reading the CSV, and is stopped before it finishes
# - The table alone needs about 830 MB, and pandas needs extra copies while
#   parsing the text and while grouping
# - pandas can read a file in chunks (`chunksize=`) or only some columns
#   (`usecols=`), but the analyst has to restructure the code by hand
# - We step back to smaller data to understand where the time and the memory
#   go, then return to this task in Part 4

# %% [markdown]
# # Part 3: The Ladder
#
# ## Cell 3.1: Load the ladder datasets in memory
#
# **Goal**
# - Load the 1, 3, and 7 day datasets with both libraries, with the trade
#   time parsed into a `time` column
#
# **Description**
# - Every workload below runs on the same data already in memory, so the
#   timings compare the computation only
# - Each workload is run three ways:
#   - `pandas`: the pandas code
#   - `polars_eager`: the Polars code on a `DataFrame`, run step by step
#   - `polars_lazy`: the same Polars code on a `LazyFrame`, optimized as a
#     whole query and run by `collect()`
# - The Polars code is the same function in both modes: only the input
#   changes from `df` to `df.lazy()`

# %%
frames = utils.cell3_1_load_ladder(paths, LADDER)
df_pd = frames["1d"]["pandas"]
df_pl = frames["1d"]["polars"]
display(df_pl.head(3))

# %% [markdown]
# **Implementation** `run_workload(name, engine, df)`
# - Looks up the pandas and Polars functions of the workload in
#   `utils.WORKLOADS`
# - For `polars_lazy`, calls the Polars function on `df.lazy()`, then
#   `collect()`

# %%
hintros.print_obj_info(utils.run_workload)

# %% [markdown]
# ## Cell 3.2: Workload 1, parse the timestamps
#
# **Goal**
# - Convert the integer microseconds into datetimes
#
# **Description**
# - pandas: `pd.to_datetime(..., unit="us")`
# - Polars: `cast(pl.Datetime("us"))`, which reinterprets the integers with
#   no parsing, since a Polars datetime is stored as an integer
# - Each workload cell prints the code of both versions, then runs it on the
#   1-day data and checks that pandas, Polars eager, and Polars lazy agree

# %%
utils.show_workload_code("parse_time")

# %%
display(utils.check_workload("parse_time", df_pd, df_pl).head(3))

# %% [markdown]
# ## Cell 3.3: Workload 2, sort the trades by size
#
# **Goal**
# - Sort all the trades from the largest to the smallest
#
# **Description**
# - The trade id breaks the ties, so the order is the same in both libraries
# - Sorting touches every row and every column, so it measures raw data
#   movement

# %%
utils.show_workload_code("sort_by_size")

# %%
display(utils.check_workload("sort_by_size", df_pd, df_pl).head(3))

# %% [markdown]
# ## Cell 3.4: Workload 3, filter the big trades
#
# **Goal**
# - Keep only the trades above `utils.BIG_TRADE_QTY` (10 ETH)
#
# **Description**
# - pandas builds a boolean mask, then selects the rows
# - Polars uses `filter()` with an expression: in lazy mode the optimizer can
#   push the filter down to the file reader

# %%
utils.show_workload_code("big_trades")

# %%
display(utils.check_workload("big_trades", df_pd, df_pl).head(3))

# %% [markdown]
# ## Cell 3.5: Workload 4, hourly volume bought and sold
#
# **Goal**
# - Count the trades and the volume per hour, split into buys and sells
#
# **Description**
# - The taker (the side that crossed the spread) gives the direction: when
#   `is_buyer_maker` is `False` the buyer was the taker, so the trade is a buy
# - Polars computes the buy volume with `pl.when().then().otherwise()`,
#   directly inside `agg()`
# - pandas needs a helper column with `where()` before the `groupby()`

# %%
utils.show_workload_code("hourly_volume")

# %%
hourly = utils.check_workload("hourly_volume", df_pd, df_pl)
display(hourly.head(5))

# %% [markdown]
# The same query in SQL, with `pl.SQLContext`:
# - Polars SQL has no `DATE_TRUNC`, so the `hour` column is added with an
#   expression first: SQL and expressions compose on the same `LazyFrame`
# - The SQL is translated into the same query plan as the expressions

# %%
print(utils.HOURLY_VOLUME_SQL)
hourly_sql = utils.polars_sql_hourly_volume(df_pl).collect()
same = utils.compare_results(hourly.to_pandas(), hourly_sql)
print("SQL == expressions:", same)

# %% [markdown]
# ## Cell 3.6: Workload 5, hourly VWAP
#
# **Goal**
# - Compute the volume-weighted average price of each hour, next to the
#   plain mean price
#
# **Description**
# - VWAP $= \sum (price \times quantity) / \sum quantity$: a big trade counts
#   more than a small one, so it is the price at which most of the volume
#   traded
# - In Polars the whole formula is one expression inside `agg()`, while
#   pandas first stores the product in a helper column

# %%
utils.show_workload_code("hourly_vwap")

# %%
display(utils.check_workload("hourly_vwap", df_pd, df_pl).head(5))

# %% [markdown]
# ## Cell 3.7: Workload 6, 1-minute OHLCV bars
#
# **Goal**
# - Build the 1-minute bars (open, high, low, close, volume) from the trades
#
# **Description**
# - pandas: `resample("1min")` on a datetime index, with the built-in
#   `ohlc()`
# - Polars: `group_by_dynamic("time", every="1m")`, which needs the `time`
#   column to be sorted
# - `resample()` creates a row for every minute, even without trades, so the
#   pandas version drops the empty minutes

# %%
utils.show_workload_code("bars_1m")

# %%
bars_1d = utils.check_workload("bars_1m", df_pd, df_pl)
display(bars_1d.head(5))

# %% [markdown]
# ## Cell 3.8: Workload 7, rolling volatility
#
# **Goal**
# - Compute the 30-minute rolling standard deviation of the 1-minute log
#   returns
#
# **Description**
# - The log return of a minute is $\log(close_t / close_{t-1})$
# - The rolling standard deviation over the last 30 minutes measures how much
#   the price moves: it rises in busy periods
# - Polars chains `group_by_dynamic()`, `diff()`, and `rolling_std()`: three
#   steps of one query

# %%
utils.show_workload_code("rolling_vol")

# %%
display(utils.check_workload("rolling_vol", df_pd, df_pl).tail(5))

# %% [markdown]
# ## Cell 3.9: Workload 8, as-of join of trades and bars
#
# **Goal**
# - Attach to each trade the close of the last completed 1-minute bar, and
#   measure how far the trade moved from it, in basis points
#
# **Description**
# - An as-of join matches each row with the most recent row of the other
#   table at or before its time, instead of requiring equal keys
# - It is the standard way to align two time series that tick at different
#   times, e.g., trades and quotes
# - pandas: `pd.merge_asof()`; Polars: `join_asof()`, both with
#   `strategy="backward"`

# %%
utils.show_workload_code("asof_join")

# %%
display(utils.check_workload("asof_join", df_pd, df_pl).tail(5))

# %% [markdown]
# ## Cell 3.10: Check the bars against Binance
#
# **Goal**
# - Make sure that the bars of workload 6 are correct, by comparing them to
#   the 1-minute klines published by Binance
#
# **Description**
# - Binance builds its klines from the same trades, so open, high, low, close,
#   and volume must match to the last digit (up to floating-point rounding)

# %%
klines = utils.load_klines(klines_csv)
display(utils.cell3_10_compare_with_klines(bars_1d, klines))

# %% [markdown]
# ## Cell 3.11: Time every workload
#
# **Goal**
# - Time the 8 workloads with the 3 engines on the 3 ladder datasets
#
# **Description**
# - Each measurement is the median of `NUM_RUNS` runs
# - The SQL version of workload 4 is timed as the engine `polars_sql`
# - The table shows the 7-day dataset; `speedup_eager` and `speedup_lazy`
#   are the pandas time divided by the Polars time
# - This cell takes a few minutes

# %%
workload_results = utils.cell3_11_benchmark_workloads(frames, num_runs=NUM_RUNS)
display(utils.cell3_11_workload_table(workload_results, LADDER[-1]))

# %% [markdown]
# ## Cell 3.12: Plot the ladder
#
# **Goal**
# - See which workloads benefit most from Polars, and how the time grows with
#   the data

# %%
utils.cell3_12_plot_workload_times(workload_results, LADDER[-1])

# %%
utils.cell3_12_plot_scaling(workload_results)

# %% [markdown]
# **Key observations**
# - Parsing is almost free in Polars (2 ms vs 0.40 s in pandas on 7 days),
#   since a Polars datetime is stored as an integer, while pandas converts
#   every value
# - The filter takes about 5 ms in both libraries: at this size the
#   difference does not matter
# - Workloads that group, sort, or join show the largest Polars speedups:
#   hourly volume 5.9x, VWAP 5.2x, and as-of join 3.4x in lazy mode, bars
#   3.2x and sort 2.8x in eager mode, since Polars runs them on all the
#   cores
# - Lazy is faster than eager when a query has several steps or uses few
#   columns (hourly volume 0.059 s to 0.022 s, as-of join 0.074 s to
#   0.030 s): the optimizer drops the unused columns and fuses the steps
# - Rolling volatility is the exception: after the first step it works on
#   one close price per minute (about 10 thousand rows), too little work to
#   gain from parallelism, and pandas is as fast as Polars
# - The SQL version of workload 4 runs as fast as the lazy expressions
#   (0.024 s vs 0.022 s), since it becomes the same query plan
# - The total time of the 8 workloads grows linearly with the rows: on 7 days
#   it is 1.54 s for pandas, 0.49 s for Polars eager, and 0.41 s for Polars
#   lazy

# %% [markdown]
# ## Cell 3.13: Peak memory per workload
#
# **Goal**
# - Measure the peak memory of each workload on the 7-day dataset
#
# **Description**
# - Each run is a separate process that loads the data and runs one
#   workload, so the peak includes the data, the result, and the
#   intermediate copies
# - No budget is set: every run finishes
# - This cell takes about a minute

# %%
memory_7d = utils.cell3_13_measure_peak_memory(paths[LADDER[-1]]["parquet"])
display(
    memory_7d.pivot(index="workload", columns="engine", values="peak_mb").loc[
        list(utils.WORKLOADS)
    ]
)

# %%
utils.cell3_13_plot_peak_memory(memory_7d)

# %% [markdown]
# **Key observations**
# - pandas needs the most memory on every workload, 900 to 1,080 MB, since
#   loading Parquet goes through Apache Arrow and is then copied into pandas
# - The data itself sets the floor of the memory: eager modes hold the whole
#   table before computing anything
# - Workloads that keep every row (sort, as-of join) need the most memory,
#   since the result is as large as the input
# - Lazy mode needs less memory when the query uses only a few columns:
#   about 330 MB for hourly volume or bars, vs 500 to 560 MB in eager mode
# - The full month has 4.7 times the rows of 7 days: scaling these numbers
#   shows why it did not fit in the 1 GB budget

# %% [markdown]
# # Part 4: The Return
#
# ## Cell 4.1: The lazy query plan
#
# **Goal**
# - Look at what Polars plans to do before running the task of Part 2
#
# **Description**
# - `scan_csv()` does not read the file: it returns a `LazyFrame`, a plan
# - `explain()` prints the optimized plan, from the bottom (the file) to the
#   top (the result)
# - Look for `PROJECT 3/8 COLUMNS`: the optimizer found that the query only
#   needs `timestamp`, `price`, and `quantity`, so the other 5 columns are
#   never parsed

# %%
lazy_bars = utils.bars_query(utils.scan_csv_polars(paths[LARGE]["csv"]))
print(lazy_bars.explain())

# %% [markdown]
# The streaming engine:
# - `collect(engine="streaming")` runs the same plan on batches of rows:
#   each batch is read, grouped by minute, and merged into the running
#   result, then dropped
# - The plan does not change: only the way it is executed does
# - The memory depends on the batch size and the size of the result (one row
#   per minute), not on the size of the file

# %% [markdown]
# ## Cell 4.2: Run every engine under the memory budget
#
# **Goal**
# - Run the task of Part 2 with pandas and with the three Polars modes, each
#   under the same `MEMORY_BUDGET_MB`
#
# **Description**
# - `polars_eager`: `pl.read_csv()` on every column, then the bars
# - `polars_lazy`: `scan_csv()` and `collect()`, with only 3 columns read,
#   but still all the rows in memory at once
# - `polars_streaming`: the same plan with `collect(engine="streaming")`

# %%
engines = ["pandas", "polars_eager", "polars_lazy", "polars_streaming"]
final = utils.run_engines_with_budget(
    "bars_csv", engines, paths[LARGE]["csv"], MEMORY_BUDGET_MB
)
display(final)

# %%
utils.cell4_2_plot_memory_vs_budget(final, MEMORY_BUDGET_MB)

# %% [markdown]
# **Key observations**
# - pandas and Polars eager both load the full table, so both go over the
#   budget
# - Polars lazy reads 3 of the 8 columns: it needs less memory, but it still
#   holds every row, so it goes over the budget too
# - Polars streaming finishes in about 0.5 s with a peak of about 250 MB, a
#   quarter of the budget, with the same code as lazy and one argument
#   changed

# %% [markdown]
# ## Cell 4.3: Memory vs data size
#
# **Goal**
# - See how the memory grows with the data, without any budget
#
# **Description**
# - Run the bars task with pandas and with Polars streaming on 3, 7, and 28
#   days, with no budget, so both finish
# - This cell takes about a minute

# %%
memory_by_size = utils.cell4_3_memory_vs_size(
    paths, ["3d", "7d", LARGE], ["pandas", "polars_streaming"]
)
display(memory_by_size)

# %%
utils.cell4_3_plot_memory_vs_size(memory_by_size, MEMORY_BUDGET_MB)

# %% [markdown]
# **Key observations**
# - pandas memory grows in proportion to the data: from 272 MB on 3 days to
#   1,770 MB on 28 days; a year of trades would need about 12 times more
# - Polars streaming memory stays flat at about 250 MB from 7 to 28 days: the
#   result has one row per minute, and the input is processed in batches
# - On the full month, streaming is also about 16 times faster than pandas
#   (0.7 s vs 11.6 s)

# %% [markdown]
# ## Cell 4.4: Stream the result to disk
#
# **Goal**
# - Write the bars to a Parquet file without ever holding the trades or the
#   bars in memory
#
# **Description**
# - `sink_parquet()` runs the plan with the streaming engine and writes the
#   result directly to a file, instead of returning a `DataFrame`
# - This is how a pipeline processes data larger than memory: scan, transform,
#   sink

# %%
bars_path = f"{DATA_DIR}/datasets/bars_1m_{LARGE}.parquet"
lazy_bars.sink_parquet(bars_path)
bars_month = pl.read_parquet(bars_path)
print(f"{bars_path}: {bars_month.height:,} bars")
display(bars_month.head(5))

# %% [markdown]
# # Conclusions
#
# - Polars is 3 to 6 times faster than pandas on the workloads that do real
#   work (grouping, sorting, joining), mostly because it uses all the CPU
#   cores; on tiny intermediate results, like one price per minute, the two
#   libraries are equal
# - Parquet is the right storage format for this data: about 8 times smaller
#   than CSV and several times faster to load with both libraries
# - Lazy mode costs nothing to adopt: the same expressions run on `df.lazy()`,
#   and the optimizer reads only the columns the query needs
# - Streaming is what moves the wall: the same lazy query built the bars of
#   16.6 million trades in about 250 MB, where pandas needed 1,770 MB, by
#   changing one argument of `collect()`
# - pandas is still a good choice for small data and for its huge ecosystem;
#   `to_pandas()` and `pl.from_pandas()` make it easy to mix both
