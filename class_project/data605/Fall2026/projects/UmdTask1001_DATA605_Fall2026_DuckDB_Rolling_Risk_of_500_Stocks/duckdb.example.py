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
# # DuckDB: Rolling Risk of 500 Stocks with Window Functions
#
# - This notebook computes rolling risk metrics for the S&P 500 members over
#   2015-2024 with SQL window functions, then compares file formats and
#   engines on the same queries
# - Pipeline:
#   ```
#   yfinance ──> 500 CSV files ──read_csv(glob)──> COPY ──> prices.parquet ──> risk.duckdb
#                                                              │
#   FRED VIX ──> vix.csv ───────────── ASOF JOIN ──────────────┤
#                                                              ▼
#                        LAG returns ──> 21-day vol, drawdown, monthly rank, beta
#   ```
# - Parts:
#   1. Ingest the prices
#   2. Compute the returns, and check them against pandas
#   3. Compute the rolling risk: volatility, drawdown, monthly rank
#   4. Join the VIX without look-ahead
#   5. Compare the formats and the engines
#   6. Visualize the drawdown by sector and year
#   7. Bonus: rolling beta with `REGR_SLOPE`
# - Every query is built by a function of `duckdb_utils.py` that takes the
#   source as a parameter, so the same SQL runs on CSV, Parquet, a native
#   table, or a data frame. The notebook prints the SQL before running it
# - Read `duckdb.API.ipynb` first for the API used here

# %%
import duckdb
import pandas as pd
import polars as pl

print("duckdb version: ", duckdb.__version__)
print("pandas version: ", pd.__version__)
print("polars version: ", pl.__version__)

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import os

# %%
import helpers.hnotebook as hnotebook

import duckdb_utils as utils

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## Configuration
#
# - `DATA_SOURCE = "yfinance"` downloads ~500 tickers once (a few minutes)
#   and caches them in `data/prices_csv/`; later runs are offline
#   - If Yahoo is unreachable, `prepare_data()` falls back to a synthetic
#     market with the same schema and logs a warning, so the notebook still
#     runs end to end
#   - The comments on the results refer to the real data; on the synthetic
#     market the numbers differ, the pipeline and the checks do not
# - `N_TICKERS = None` uses every member; a small number makes a quick run

# %%
DATA_SOURCE = "yfinance"
N_TICKERS = None

# %% [markdown]
# # Part 1: Ingest the Prices

# %% [markdown]
# ## Download one CSV file per ticker
#
# - The universe is today's S&P 500 list with GICS sectors, in
#   `data/sp500_constituents.csv`, plus `SPY` as the market proxy
# - Each ticker gets its own file with the bars from Yahoo: `date`,
#   `ticker`, OHLC, `adj_close`, `volume`
#   - `adj_close` is adjusted for splits and dividends, so it is the price
#     for returns; `close` is the traded price

# %%
# Download (or reuse) the CSV files and the VIX.
paths = utils.prepare_data(source=DATA_SOURCE, n_tickers=N_TICKERS)
data_source = utils.get_data_source(paths)
print("Data source used:", data_source)

# %% [markdown]
# ## Read the 500 files with a glob, and `COPY` them to Parquet
#
# - `read_csv('prices_csv/*.csv', columns = {...})` reads every file as one
#   table in parallel, with pinned types
# - `COPY (... ORDER BY ticker, date) TO 'prices.parquet'` writes one
#   compressed, sorted file that every later query reads

# %%
# Count the rows straight from the CSV files.
con = utils.connect()
csv_src = utils.read_csv_glob_sql(paths["csv_glob"])
display(
    con.sql(
        f"SELECT count(*) AS n_rows, count(DISTINCT ticker) AS n_tickers FROM {csv_src}"
    ).df()
)

# %%
# Convert to Parquet and to a native DuckDB table.
utils.csv_to_parquet(con, paths["csv_glob"], paths["parquet"])
utils.load_native_table(paths["duckdb"], paths["parquet"], paths["vix"])
pq_src = f"read_parquet('{paths['parquet']}')"
vix_src = (
    f"(SELECT date::DATE AS date, vix_close FROM read_csv('{paths['vix']}'))"
)

# %% [markdown]
# ## Rows and date range per ticker

# %%
# Build the coverage table, and show its summary and the shortest histories.
coverage = utils.coverage_by_ticker(con, pq_src)
display(coverage.describe(include="all").loc[["count", "mean", "min", "max"]])
display(coverage.sort_values("n_rows").head(8))
utils.plot_coverage(coverage)

# %% [markdown]
# **Key observations**:
# - Most tickers have the full ~2,500 trading days of 2015-2024
# - The short histories are companies that listed or were spun off during the
#   period, e.g., `GEV`, `SOLV`, and `RDDT` (2024), and `GEHC` (Dec 2022)
# - A few current members have no data on Yahoo for 2015-2024 (recent
#   listings or renamed tickers); the download logs them and the notebook
#   continues with the rest
# - Every query below has to handle partitions of different length: the
#   window functions do this per ticker, without any alignment step

# %% [markdown]
# # Part 2: Compute the Returns

# %% [markdown]
# - The daily return is $r_t = P_t / P_{t-1} - 1$ on the adjusted close,
#   computed with `LAG` over a window partitioned by ticker
# - The check against pandas `groupby().pct_change()` must give a maximum
#   absolute difference below $10^{-9}$, and the same `NULL` pattern (one
#   per ticker, on its first day)

# %%
print(utils.returns_sql(pq_src))

# %%
# Compare the DuckDB returns with pandas.
max_diff = utils.max_abs_diff_returns_vs_pandas(con, pq_src)
print(f"max |DuckDB - pandas| = {max_diff:.2e}")
assert max_diff < 1e-9, max_diff

# %% [markdown]
# **Key observations**:
# - The two agree to machine precision: both compute the same IEEE double
#   division, so the residual is 0 or a few ulps
# - `LAG` is positional within the partition, so a holiday or a gap in a
#   ticker's history produces a multi-day return, exactly like `pct_change`

# %% [markdown]
# # Part 3: Compute the Rolling Risk

# %% [markdown]
# ## Rolling volatility and drawdown
#
# - 21-day volatility: sample standard deviation of the last 21 returns,
#   annualized by $\sqrt{252}$, with the frame
#   `ROWS BETWEEN 20 PRECEDING AND CURRENT ROW`
#   - `NULL` until the frame holds 21 returns, so new listings do not show a
#     volatility estimated from 2 or 3 days
# - Drawdown: $P_t / \max_{s \le t} P_s - 1$, with the frame
#   `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`
#   - The running maximum starts on 2015-01-02 (or at the listing), so the
#     drawdown is measured from the best price inside the sample

# %%
print(utils.rolling_risk_sql(pq_src))

# %%
# Materialize the rolling risk as a table, reused by Parts 5-6.
con.execute(f"CREATE OR REPLACE TABLE risk AS {utils.rolling_risk_sql(pq_src)}")
display(
    con.sql("SUMMARIZE SELECT vol_21d, drawdown FROM risk").df()[
        ["column_name", "min", "q25", "q50", "q75", "max", "null_percentage"]
    ]
)

# %%
# Plot the market and three large members.
examples = [
    t for t in ["SPY", "AAPL", "XOM", "NVDA"] if t in set(coverage["ticker"])
]
if len(examples) < 2:
    examples = coverage["ticker"].head(4).tolist()
utils.plot_risk_examples(con.sql("SELECT * FROM risk").df(), examples)

# %% [markdown]
# **Key observations**:
# - The volatility spikes line up across stocks: March 2020 is the largest
#   for all four tickers, because a market-wide shock moves every member at
#   once; 2022 shows a second, longer rise, strongest for `NVDA`
# - The drawdown panel shows what the volatility hides: `XOM` spends
#   2020-2021 more than 40% below its high with ordinary volatility, while
#   `NVDA` is volatile throughout and falls 60% in 2022
# - The `NULL` fraction of `vol_21d` is the first 21 days of each ticker,
#   about 1% of the rows

# %% [markdown]
# ## Rank the stocks by monthly volatility
#
# - The monthly volatility of a stock is the annualized standard deviation
#   of its daily returns in that month, from a `GROUP BY` month and ticker
# - `RANK() OVER (PARTITION BY month ORDER BY vol DESC)` ranks the members
#   inside each month
# - The ranks are stored in a table, so a plain `WHERE vol_rank <= 5` keeps
#   the top; `QUALIFY` is only needed in the query that computes the window

# %%
print(utils.monthly_vol_rank_sql(pq_src))

# %%
# Show the 5 most volatile stocks in March 2020 and in the last month.
con.execute(
    f"CREATE OR REPLACE TABLE vol_rank AS {utils.monthly_vol_rank_sql(pq_src)}"
)
display(con.sql("""
    SELECT strftime(month, '%Y-%m') AS month, vol_rank, ticker, round(vol, 2) AS vol
    FROM vol_rank
    WHERE month IN (DATE '2020-03-01', (SELECT max(month) FROM vol_rank))
      AND vol_rank <= 5
    ORDER BY month, vol_rank
    """).df())

# %%
# Count how often each stock was among the 10 most volatile of the month.
display(con.sql(f"""
    SELECT v.ticker, s.sector, count(*) AS months_in_top10
    FROM vol_rank AS v
    JOIN read_csv('{utils.CONSTITUENTS_PATH}') AS s USING (ticker)
    WHERE vol_rank <= 10
    GROUP BY ALL
    ORDER BY months_in_top10 DESC
    LIMIT 10
    """).df())

# %% [markdown]
# **Key observations**:
# - In March 2020 the top of the ranking mixes energy (`TRGP`, `APA`), a
#   cruise line (`NCLH`), and high-beta growth names (`BE`, `CVNA`): the
#   businesses the lockdowns and the oil price war hit first, and the stocks
#   that amplify any market move
# - Over ten years a small set of names keeps coming back to the top 10
#   (`CVNA` in 58 months, `BE` in 49), so the ranking is persistent: high
#   volatility is mostly a property of the company, not of the month
# - `RANK()` leaves gaps on ties (1, 2, 2, 4); with continuous volatilities
#   ties do not happen, but `ROW_NUMBER()` would be the safe choice for a
#   strict top N

# %% [markdown]
# # Part 4: Join the VIX without Look-Ahead

# %% [markdown]
# - The VIX close of day $t$ is published at 4:15 pm ET, after the stock
#   close of day $t$: it cannot be used to explain the return of day $t$
# - `ASOF JOIN vix AS v ON r.date > v.date` attaches, to each return, the
#   latest VIX close strictly before the trading date
#   - FRED's series has holes on some market holidays; the ASOF join fills
#     them with the last known value instead of dropping the rows

# %%
print(utils.vix_asof_sql(pq_src, vix_src))

# %%
# Run the join and check that no row uses a VIX from the same day or later.
joined = con.sql(utils.vix_asof_sql(pq_src, vix_src)).df()
n_bad = utils.count_lookahead_rows(joined)
print("rows with look-ahead:", n_bad)
assert n_bad == 0
gap_days = (joined["date"] - joined["vix_date"]).dt.days
display(gap_days.value_counts().sort_index().rename("rows").to_frame().T)

# %% [markdown]
# - The gap is 1 day for Tuesday-Friday and 3 days on Mondays; the 2- and
#   4-day gaps are days after a market holiday
# - For contrast, the same join with `>=` attaches the same day's VIX to
#   every row, which is the look-ahead the strict `>` removes

# %%
# Count same-day matches with the non-strict join.
leaky = con.sql(
    utils.vix_asof_sql(pq_src, vix_src).replace(
        "r.date > v.date", "r.date >= v.date"
    )
).df()
print(
    f"same-day VIX with '>=': {utils.count_lookahead_rows(leaky) / len(leaky):.1%} of rows"
)

# %% [markdown]
# ## Mean absolute return by VIX bucket

# %%
print(utils.vix_bucket_sql(pq_src, vix_src))

# %%
buckets = con.sql(utils.vix_bucket_sql(pq_src, vix_src)).df()
display(buckets)
utils.plot_vix_buckets(buckets)

# %% [markdown]
# **Key observations**:
# - The mean absolute next-day return rises with the previous close of the
#   VIX, and the top bucket (VIX >= 30) is two to three times the calm one
#   - Volatility clusters: a high-volatility day tends to be followed by
#     another, and the VIX is the market's price of that expectation
# - This is an association between a known-in-advance variable and the next
#   move size, not a causal effect: the VIX does not move stocks, both
#   reflect the same uncertainty
# - The buckets are uneven: VIX >= 30 covers few days, mostly 2020 and 2022,
#   so its mean is driven by two episodes

# %% [markdown]
# # Part 5: Compare the Formats and the Engines

# %% [markdown]
# ## Same query, five sources
#
# - The heaviest query is the rolling risk: two window passes over ~1.2M
#   rows, plus a sort by ticker and date
# - It runs on the same DuckDB connection over five sources:
#   - the 500 CSV files, parsed on every run
#   - the Parquet file
#   - the native table in `risk.duckdb`, attached to the connection
#   - a pandas data frame and a Polars data frame, scanned in place
# - The result is aggregated to one row, so the time is the engine's work
#   and not the transfer of 1.2M rows to Python

# %%
# Load the two data frames and register them on the connection.
prices_pd = pd.read_parquet(paths["parquet"])
prices_pl = pl.read_parquet(paths["parquet"])
con.register("prices_pd", prices_pd)
con.register("prices_pl", prices_pl)
_ = con.execute(f"ATTACH '{paths['duckdb']}' AS native (READ_ONLY)")
sources = {
    "CSV files (glob)": csv_src,
    "Parquet file": pq_src,
    "native .duckdb table": "native.prices",
    "pandas data frame": "prices_pd",
    "Polars data frame": "prices_pl",
}
bench = utils.benchmark_sources(con, sources, n_repeats=3)
bench["vs_parquet"] = (
    bench["mean_s"]
    / bench.loc[bench["source"] == "Parquet file", "mean_s"].iloc[0]
).round(2)
display(bench)
utils.plot_benchmark(
    bench, label_col="source", title="Rolling-risk query in DuckDB, by source"
)

# %%
# Show the size of each format on disk.
display(utils.file_sizes(paths))

# %% [markdown]
# **Key observations**:
# - The CSV files are the slowest source: every run parses text and converts
#   types before the window work starts, and the gap to Parquet is that cost
# - Parquet, the native table, and the Polars frame are within 10% of each
#   other: once the columns are binary, the time is the sort and the window
#   computation, the same for all three
# - The pandas frame is about twice as slow as Polars: its columns are
#   converted to DuckDB vectors during the scan (e.g., nanosecond timestamps),
#   while Polars columns are Arrow buffers DuckDB reads as they are
# - Parquet with zstd is about a sixth of the CSV size; the native file is
#   about twice the Parquet size, because DuckDB's own storage favors fast
#   reads over maximum compression
# - Practical rule: convert raw CSV to Parquet once with `COPY`, then query
#   the Parquet file or a native table

# %% [markdown]
# ## Same query, three engines
#
# - The rolling risk is re-implemented in pandas
#   (`groupby().rolling().std()`, `cummax()`) and in Polars
#   (`rolling_std().over()`, `cum_max().over()`)
# - First, check that the three give the same numbers

# %%
# Compare pandas and Polars with DuckDB.
risk_duck = con.sql("SELECT ticker, date, vol_21d, drawdown FROM risk").df()
risk_pd = utils.rolling_risk_pandas(prices_pd)
risk_pl = utils.rolling_risk_polars(prices_pl).to_pandas()
print("pandas vs DuckDB:", utils.max_abs_diff_risk(risk_duck, risk_pd))
print("Polars vs DuckDB:", utils.max_abs_diff_risk(risk_duck, risk_pl))

# %% [markdown]
# - Then time each engine in its own fresh Python process, reading the
#   Parquet file and computing the same three outputs
#   - Peak memory is the OS-level peak resident set size of the process:
#     DuckDB and Polars allocate outside the Python heap, so `tracemalloc`
#     would miss most of it
#   - The `baseline` row is a process that only imports the libraries; the
#     last column subtracts it

# %%
engines = utils.measure_engines(paths["parquet"], n_repeats=3)
display(engines)
ranked = engines[engines["engine"] != "baseline"]
print(f"CPU cores: {os.cpu_count()}")
print(
    "Time:",
    utils.describe_ranking(
        ranked, label_col="engine", value_col="time_s", unit="s"
    ),
)
print(
    "Memory above baseline:",
    utils.describe_ranking(
        ranked, label_col="engine", value_col="rss_above_baseline_mb", unit="MB"
    ),
)
utils.plot_benchmark(
    engines[engines["engine"] != "baseline"],
    label_col="engine",
    title="Rolling risk from Parquet, by engine (fresh process)",
)

# %% [markdown]
# **Key observations**:
# - The three engines return the same volatilities and drawdowns, to about
#   $10^{-13}$ (different summation orders in the standard deviation)
# - On time, the three are within a small factor at this size (~1.2M rows):
#   Polars is the fastest, and DuckDB and pandas tie; the order can change
#   with the machine and the data size
#   - DuckDB and Polars spread the work over the cores; pandas runs the
#     per-ticker rolling window on one core, so its relative cost grows with
#     the number of cores and the number of rows
#   - DuckDB's time includes starting its thread pool and planning the query
#     in a cold process
# - On memory, DuckDB needs the least on top of the baseline, with pandas
#   close behind and Polars at about twice as much
#   - DuckDB streams the Parquet row groups and keeps only the three columns
#     and the window state
#   - Polars trades memory for speed: its parallel execution holds more
#     intermediate columns at once
# - At this size the choice is about the interface more than the speed: SQL
#   with named windows in DuckDB, expressions with `.over()` in Polars. The
#   memory difference is what matters when the data approaches the RAM

# %% [markdown]
# # Part 6: Visualize the Drawdown by Sector and Year

# %%
# Join the sectors and compute the median drawdown per sector and year.
con.execute(
    "CREATE OR REPLACE VIEW sectors AS SELECT ticker, sector "
    f"FROM read_csv('{utils.CONSTITUENTS_PATH}')"
)
print(utils.drawdown_by_sector_year_sql("risk", "sectors"))
dd = con.sql(utils.drawdown_by_sector_year_sql("risk", "sectors")).df()
utils.plot_drawdown_heatmap(
    dd,
    title=f"Median drawdown from the running max, by sector and year ({data_source})",
)

# %% [markdown]
# **Key observations**:
# - 2022 is the darkest column for most sectors: the rate hikes produced a
#   long bear market, so stocks spent most of the year far below their highs
# - 2020 is lighter than its crash suggests: the market fell for about a
#   month and recovered by the summer, so the median day of the year is not
#   deep, except for energy, financials, and real estate
# - Energy has the deepest drawdowns of the decade, from 2016 through 2021,
#   bottoming at a median of -60% in 2020, and recovers in 2022
# - The drawdown is measured from the running maximum since 2015, so it can
#   only get deeper or recover over time; early years look shallower partly
#   because the running maximum has had less time to be set

# %% [markdown]
# ## Survivorship bias
#
# - The universe is today's member list, applied to the past: the companies
#   that were in the index in 2015 and left it (acquired, bankrupt, or
#   dropped after a collapse) are missing
# - The bias makes the past look better than it was:
#   - The worst drawdowns belong to companies that were later dropped, so
#     they are absent from the heatmap
#   - The companies added during the period mostly joined after strong
#     growth, so their early years show a market that rewarded them
# - The size of the problem is measurable from the `date_added` column

# %%
# Count the members added to the index after the start of the sample.
members = utils.load_constituents()
added_late = members[members["date_added"] > utils.START_DATE]
print(
    f"{len(added_late)} of {len(members)} current members "
    f"({len(added_late) / len(members):.0%}) joined the index after {utils.START_DATE}"
)
display(
    added_late["date_added"]
    .dt.year.value_counts()
    .sort_index()
    .rename("added")
    .to_frame()
    .T
)

# %% [markdown]
# - More than a third of today's members joined the index after the start
#   of the sample, so the "S&P 500" of this notebook is not the index any
#   investor held in 2015
# - A point-in-time study would need the historical membership (e.g., from
#   CRSP or Compustat), including the delisted names and their prices

# %% [markdown]
# # Part 7 (Bonus): Rolling Beta with `REGR_SLOPE`

# %% [markdown]
# - The beta of a stock is the OLS slope of its return on the market's:
#   $\beta = \mathrm{Cov}(r, r_m) / \mathrm{Var}(r_m)$
# - `REGR_SLOPE(ret, mkt_ret) OVER (... ROWS BETWEEN 62 PRECEDING AND
#   CURRENT ROW)` estimates it on a 63-day (one quarter) rolling window, with
#   `SPY` as the market

# %%
print(utils.rolling_beta_sql(pq_src))

# %%
# Compute the rolling betas, and check one ticker against NumPy.
con.execute(f"CREATE OR REPLACE TABLE beta AS {utils.rolling_beta_sql(pq_src)}")
check_ticker = examples[1]
chk = con.sql(f"""
    WITH r AS ({utils.returns_sql(pq_src)})
    SELECT a.ret, m.ret AS mkt_ret
    FROM r AS a JOIN r AS m USING (date)
    WHERE a.ticker = '{check_ticker}' AND m.ticker = '{utils.MARKET_TICKER}'
      AND a.ret IS NOT NULL AND m.ret IS NOT NULL
    ORDER BY date DESC
    LIMIT {utils.BETA_WINDOW}
    """).df()
cov = chk[["ret", "mkt_ret"]].cov().to_numpy()
beta_np = cov[0, 1] / cov[1, 1]
beta_sql = con.sql(
    f"SELECT beta FROM beta WHERE ticker = '{check_ticker}' ORDER BY date DESC LIMIT 1"
).fetchall()[0][0]
print(f"{check_ticker}: beta SQL = {beta_sql:.6f}, beta NumPy = {beta_np:.6f}")
assert abs(beta_sql - beta_np) < 1e-9

# %%
# Show the latest beta distribution by sector.
display(con.sql("""
    SELECT s.sector,
           count(*) AS n,
           round(median(b.beta), 2) AS median_beta,
           round(quantile_cont(b.beta, 0.1), 2) AS p10,
           round(quantile_cont(b.beta, 0.9), 2) AS p90
    FROM beta AS b JOIN sectors AS s USING (ticker)
    WHERE b.date = (SELECT max(date) FROM beta)
    GROUP BY ALL
    ORDER BY median_beta DESC
    """).df())

# %% [markdown]
# **Key observations**:
# - `REGR_SLOPE` over a window frame matches the covariance ratio computed
#   by NumPy on the same 63 days
# - Technology (1.35) and financials (1.11) have median betas above 1,
#   while utilities and consumer staples (about 0.2) sit at the defensive end
#   of the market
# - A 63-day beta is noisy: the p10-p90 spread inside a sector is wide, so a
#   single stock's quarterly beta is a weak estimate of its long-run beta

# %% [markdown]
# # Takeaways
#
# - One `pip install` and a glob pattern turned 500 CSV files into a sorted
#   Parquet file and a native table, without a server or a schema migration
# - Window functions express the whole risk pipeline as SQL: `LAG` for the
#   returns, `ROWS BETWEEN` frames for the volatility, the drawdown, and the
#   beta, and `RANK() OVER` with `QUALIFY` for the monthly ranking
# - `ASOF JOIN` with a strict `>` attaches the previous day's VIX in one
#   line, and a check proves that no row looks ahead
# - On the same query, the format matters more than the engine: CSV is the
#   bottleneck; Parquet, native tables, and in-memory frames are close
# - Across engines the times are within a small factor at 1.2M rows: Polars
#   is the fastest, and DuckDB needs the least memory, which is what decides
#   the larger-than-RAM case

# %%
con.close()
