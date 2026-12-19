---
title: "Who Handles the Data Better? Polars vs Pandas on 16.6 Million Crypto Trades"
draft: true
authors:
    - dharmesh-12s
    - gpsaggese
date: 2026-12-18
description:
categories:
    - Data Science
    - Python
---

TL;DR: Learn Polars in 60 minutes by benchmarking it against pandas on 16.6
million real crypto trades, from simple filters to as-of joins, and by
processing data that does not fit in a 1 GB memory budget.

<!-- more -->

## Tutorial in 30 Seconds

Polars is a DataFrame library written in Rust. It covers the same ground as
pandas, but it is built differently:

- **Expressions**: you describe a computation on columns, e.g.,
  `pl.col("price") * pl.col("quantity")`, and a context such as `select()` or
  `group_by().agg()` runs it
- **Parallel by default**: Polars uses all the CPU cores, while pandas mostly
  uses one
- **Lazy queries**: a `LazyFrame` builds a query plan, and an optimizer reads
  only the columns and rows the query needs before anything runs
- **Streaming**: the same plan can run on batches of rows with
  `collect(engine="streaming")`, so the data can be larger than the memory
- **SQL**: `pl.SQLContext` translates SQL into the same query plans

This tutorial's goal is to show you in 60 minutes:

- The core Polars API, each call next to its pandas equivalent, on a toy table
  of 8 trades
- A complete benchmark on 4 weeks (28 days) of Binance ETHUSDT trades: where
  Polars is faster, where it is not, and how streaming removes the memory wall

## The Story of the Benchmark

The example notebook follows a quant analyst who wants 1-minute price bars for
a month of trades, on a machine with a 1 GB memory budget for the job.

- **The wall**: pandas reads the 1.2 GB CSV file and goes over the budget
  before it finishes
- **The ladder**: on 1, 3, and 7 days, 8 workloads of growing complexity
  (parse, sort, filter, hourly volume, VWAP, 1-minute bars, rolling volatility,
  and an as-of join) run in pandas, Polars eager, and Polars lazy
- **The return**: the same task on the full month, with the Polars streaming
  engine

The animation below shows the peak memory of the same task as the data grows.
The memory of pandas grows with the data and crosses the budget, while Polars
streaming stays flat at about 250 MB, because it processes the trades in
batches and keeps only one row per minute.

![Peak memory of pandas and Polars streaming as the data grows from 3 to 28 days](in_60_mins.Polars.figs/fig1.memory_vs_data_size.gif)

The chart below shows the time of each workload on 7 days (3.5 million
trades), on a log scale. Polars is 3 to 6 times faster on the workloads that
group or join the data, the filter takes milliseconds in both libraries, and
rolling volatility is the one workload where pandas is as fast, since it works
on only one price per minute.

![Median time of the 8 workloads on 7 days, for pandas, Polars eager, and Polars lazy](in_60_mins.Polars.figs/fig2.time_per_workload_7d.png)

Key results, measured on a 12-thread laptop in Docker:

- Polars loads the CSV files 6.7 to 11.8 times faster than pandas, and Parquet
  files are about 8 times smaller than CSV
- On the full month, pandas, Polars eager, and Polars lazy go over the 1 GB
  budget, while Polars streaming finishes in about 0.5 seconds at about 250 MB
- Every workload gives the same result in all the engines, and the 1-minute
  bars match the bars published by Binance exactly

## Official References

- [Polars user guide](https://docs.pola.rs/)
- [Polars GitHub repository](https://github.com/pola-rs/polars)
- [Binance public data](https://data.binance.vision/)

## Tutorial Content

This tutorial includes all the code, notebooks, and Docker containers in
[class_project/msml610/Fall2026/projects/UmdTask751_MSML610_Fall2026_Polars_Pandas_vs_Polars_Benchmark_on_Crypto_Trade_Data](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask751_MSML610_Fall2026_Polars_Pandas_vs_Polars_Benchmark_on_Crypto_Trade_Data)

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask751_MSML610_Fall2026_Polars_Pandas_vs_Polars_Benchmark_on_Crypto_Trade_Data/README.md):
  instructions to build the Docker image and start Jupyter
- A Docker system to build and run the environment using our standardized
  approach
- [`polars.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask751_MSML610_Fall2026_Polars_Pandas_vs_Polars_Benchmark_on_Crypto_Trade_Data/polars.API.ipynb):
  the Polars API on toy data
    - `DataFrame`, expressions, and contexts
    - Time series with `group_by_dynamic()`, `rolling_std()`, `over()`, and
      `join_asof()`
    - Lazy queries with `explain()`, the streaming engine, and SQL
- [`polars.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask751_MSML610_Fall2026_Polars_Pandas_vs_Polars_Benchmark_on_Crypto_Trade_Data/polars.example.ipynb):
  the benchmark on 16.6 million real trades
    - Ingest: download the trades and compare CSV and Parquet
    - The wall: pandas under a 1 GB memory budget
    - The ladder: 8 workloads plus SQL on 1, 3, and 7 days
    - The return: Polars lazy and streaming on the full month
- [`polars_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask751_MSML610_Fall2026_Polars_Pandas_vs_Polars_Benchmark_on_Crypto_Trade_Data/polars_utils.py):
  the workloads in pandas and Polars, and the helper that runs a task in a
  separate process under a memory budget
