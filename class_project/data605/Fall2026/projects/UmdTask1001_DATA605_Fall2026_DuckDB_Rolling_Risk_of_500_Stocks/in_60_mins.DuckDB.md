---
title: "DuckDB in 60 Minutes"
draft: true
authors:
    - amandeva04
    - gpsaggese
date: 2026-12-08
description:
categories:
    - Data Science
    - Python
---

TL;DR: I used DuckDB to compute rolling risk for about 500 S&P 500 stocks with plain SQL,
no database server needed, and this tutorial walks you through it in about an hour.

<!-- more -->

## Why DuckDB

I picked DuckDB for my DATA605 project because I wanted something that would push my
data engineering side, not just another modeling notebook. I'd used pandas a lot but
never really thought about file formats, query engines, or why some analysis is slow,
and DuckDB sits right in the middle of all that. Plus it's showing up more and more in
real data stacks, so it felt like a good thing to actually know.

## Tutorial in 30 Seconds

DuckDB is basically SQLite but built for analytics. It runs inside your Python
process, so there's no server to set up, you just `pip install duckdb` and start
writing SQL. The part that sold me is that it queries files and data frames right
where they are. You point it at a folder of CSVs or a pandas data frame and it just
works.

What I ended up using the most:

- **Querying files directly**: `read_csv('prices_csv/*.csv')` reads ~500 CSV
  files as one table, no loading step
- **pandas and Polars interop**: you can write `SELECT ... FROM my_df` and DuckDB
  finds the data frame by its variable name
- **Window functions**: `LAG`, rolling frames like `ROWS BETWEEN 20 PRECEDING AND
  CURRENT ROW`, `RANK() OVER`, and `REGR_SLOPE` for rolling betas
- **`ASOF JOIN`**: joins each row to the closest earlier row in another table,
  which is exactly what you want for time series that don't line up
- **Parquet and `.duckdb` files**: one `COPY` turns the raw CSVs into a Parquet file
  that's about a sixth of the size

What you'll get out of the hour:

- The core DuckDB API: connections, reading files, `COPY`, `SUMMARIZE`, saving to
  a `.duckdb` file, swapping data with pandas/Polars/Arrow, window functions,
  `ASOF JOIN`, and `EXPLAIN ANALYZE`
- A real project: rolling volatility, drawdowns, and betas for the S&P 500 from
  2015 to 2024, starting from raw CSVs and ending with a heatmap
- A comparison of the same query on CSV vs Parquet vs a native table vs data frames,
  and DuckDB vs pandas vs Polars on speed and memory

## A Few Things I Learned

- The VIX join was the trickiest part. The VIX closes after the stock market does,
  so using the same day's VIX to explain the same day's return is cheating. With
  `ON r.date > v.date` you get the previous day's value. When I switched it to `>=`,
  every single row picked up the same-day VIX, so one character really matters there
- Pin your column types when reading a lot of CSVs. If one file has a weird value,
  DuckDB can turn the whole column into text for every file
- The file format mattered more than I expected. CSV was the slowest source by far,
  and once the data was in Parquet the engines were all pretty close
- On my laptop Polars was the fastest, but DuckDB used the least memory. That's the
  one that matters once your data stops fitting in RAM
- Using today's S&P 500 list for 2015 data is survivorship bias. About 38% of the
  current members weren't even in the index in 2015, and companies that got dropped
  aren't in the data at all, so the past looks better than it was

## Official References

- [DuckDB Documentation](https://duckdb.org/docs/)
- [DuckDB GitHub Repository](https://github.com/duckdb/duckdb)
- [DuckDB Python API](https://duckdb.org/docs/api/python/overview)
- Raasveldt and Muhleisen,
  [DuckDB: an Embeddable Analytical Database](https://doi.org/10.1145/3299869.3320212),
  SIGMOD 2019

## Tutorial Content

Everything (code, notebooks, Docker setup) is in
[class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks)

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks/README.md):
  how to set it up and run it, plus why I made the design choices I did
- A Docker setup so it runs the same on any machine
- [`duckdb.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks/duckdb.API.ipynb):
  a quick tour of the API on a small fake market, runs offline in seconds, start
  here
- [`duckdb.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks/duckdb.example.ipynb):
  the main project
    - Download daily prices from yfinance, one CSV per stock, then convert to
      Parquet with `COPY`
    - Daily returns with `LAG`, checked against pandas
    - 21-day volatility, drawdowns, and monthly volatility rankings
    - Previous day's VIX attached with an `ASOF JOIN`, with a check that nothing
      peeks into the future
    - Benchmarks across file formats and engines
    - A drawdown heatmap by sector and year
    - Bonus: rolling 63-day betas against `SPY`
- [`duckdb_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks/duckdb_utils.py):
  all the helper code, so the notebooks stay readable
- [`test/`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks/test):
  unit tests that check the results against pandas, Polars, and NumPy
