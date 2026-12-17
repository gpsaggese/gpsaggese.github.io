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
# # DuckDB API Overview
#
# - DuckDB is an analytical SQL database that runs inside the Python process:
#   no server, no daemon, one `pip install duckdb`
#   - The engine is columnar and vectorized, i.e., it processes batches of
#     ~2,000 values of one column at a time, like ClickHouse or Snowflake
#   - It reads CSV, Parquet, and JSON files in place, and pandas, Polars,
#     and Arrow data frames in memory, without an import step
# - This notebook covers the parts of the API that `duckdb.example.ipynb`
#   uses, on a small synthetic market (20 stocks, 3 years) so that every cell
#   runs in seconds and offline:
#   1. Connections and relations
#   2. Querying CSV and JSON files in place, with glob patterns
#   3. `COPY` to Parquet, and what Parquet buys
#   4. `SUMMARIZE` and `DESCRIBE`
#   5. Persistent `.duckdb` files
#   6. Exchange with pandas, Polars, and Arrow
#   7. Window functions: `LAG`, window frames, `RANK() OVER`, `QUALIFY`
#   8. `ASOF JOIN`
#   9. `EXPLAIN ANALYZE`
#   10. Resource control with `SET`
#
# | | SQLite | pandas / Polars | ClickHouse, Postgres | DuckDB |
# |---|---|---|---|---|
# | Runs | in process | in process | as a server | in process |
# | Storage | row-oriented | in memory | columnar / row | columnar, or files in place |
# | Interface | SQL | data frame API | SQL | SQL and relational API |
# | Built for | transactions | in-memory analysis | multi-user serving | single-user analytics |
#
# References:
# - DuckDB documentation: https://duckdb.org/docs/
# - Raasveldt and Mühleisen, "DuckDB: an Embeddable Analytical Database",
#   SIGMOD 2019

# %%
import duckdb
import pandas as pd
import polars as pl
import pyarrow as pa

print("duckdb version: ", duckdb.__version__)
print("pandas version: ", pd.__version__)
print("polars version: ", pl.__version__)
print("pyarrow version: ", pa.__version__)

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
# ## Demo data
#
# - The generator writes the same layout the yfinance download of the example
#   notebook produces: one CSV file per ticker in `prices_csv/`, plus
#   `vix.csv`
# - It lives in `data/api_demo/`, separate from the data of the example

# %%
# Generate 20 stocks plus SPY for 2022-2024, and the VIX.
API_DIR = os.path.join(utils.DATA_DIR, "api_demo")
paths = utils.prepare_data(
    source="synthetic",
    data_dir=API_DIR,
    n_tickers=20,
    start="2022-01-01",
    end="2024-12-31",
)
print(sorted(os.listdir(paths["csv_dir"]))[:8], "...")

# %% [markdown]
# # 1. Connections and Relations

# %% [markdown]
# - `duckdb.sql()` runs on a default, in-memory database shared by the module
# - `duckdb.connect()` opens an explicit one, in memory or in a file
#   - Use an explicit connection in code: its settings, tables, and
#     registered data frames do not leak between notebooks or tests
# - A query returns a relation, a lazy description of the result: nothing
#   runs until it is printed or converted

# %%
# The default database answers SQL directly.
duckdb.sql("SELECT 42 AS answer, version() AS version").show()

# %%
# An explicit in-memory connection.
con = duckdb.connect()
rel = con.sql("SELECT range AS i, i * i AS square FROM range(5)")
print(type(rel).__name__)
# Each conversion runs the query again.
display(rel.df())
print(rel.fetchall())

# %% [markdown]
# - Relations also compose without writing SQL, which is the "relational API"
# - Use it for small programmatic steps; for anything with windows or joins,
#   SQL is clearer

# %%
# Filter and project a relation with the relational API.
rel.filter("square > 3").project("i, square, square - i AS diff").show()

# %% [markdown]
# # 2. Querying Files in Place

# %% [markdown]
# ## One CSV file
#
# - `read_csv` sniffs the delimiter, the header, and the column types from a
#   sample of the file
# - A quoted path in the `FROM` clause is a shortcut for the matching
#   `read_*` function

# %%
# Read one ticker's file and show the types the sniffer picked.
spy_csv = os.path.join(paths["csv_dir"], "SPY.csv")
con.sql(f"DESCRIBE SELECT * FROM '{spy_csv}'").show()
con.sql(f"SELECT * FROM '{spy_csv}' LIMIT 3").show()

# %% [markdown]
# ## Many CSV files with a glob pattern
#
# - A glob pattern reads all the matching files as one table, in parallel
# - `filename = true` adds the path of the source file as a column, useful
#   when the ticker is only in the file name
# - `union_by_name = true` aligns columns by name when the files do not share
#   the same column order or set

# %%
# Read the 21 files as one table, and count rows per file.
glob = paths["csv_glob"]
con.sql(f"""
    SELECT parse_filename(filename, true) AS file,
           count(*) AS n_rows,
           min(date) AS first_date
    FROM read_csv('{glob}', filename = true, union_by_name = true)
    GROUP BY ALL
    ORDER BY file
    LIMIT 5
    """).show()

# %% [markdown]
# - The sniffed schema is shared by all the files: a single file with an
#   `NA` in `adj_close` turns the column into `VARCHAR` for every ticker,
#   and the arithmetic of the next step fails far from the cause
# - For a dataset of many files, pin the types with `columns = {...}`, so
#   that a bad value fails the read and names the file and the line
#   - `utils.read_csv_glob_sql()` is the expression the example notebook
#     uses

# %%
# Read with pinned types.
print(utils.read_csv_glob_sql(glob))
con.sql(f"SELECT count(*) AS n_rows FROM {utils.read_csv_glob_sql(glob)}").show()

# %% [markdown]
# ## JSON
#
# - `read_json` infers a schema from newline-delimited or array JSON
# - `COPY ... (FORMAT json)` writes it, which gives a small file to read back

# %%
# Write the VIX as newline-delimited JSON, then read it back.
vix_json = os.path.join(API_DIR, "vix.json")
con.execute(
    f"COPY (SELECT * FROM '{paths['vix']}') TO '{vix_json}' (FORMAT json)"
)
with open(vix_json) as f:
    print(f.readline().strip())
con.sql(f"SELECT * FROM read_json('{vix_json}') LIMIT 3").show()

# %% [markdown]
# # 3. `COPY` to Parquet

# %% [markdown]
# - `COPY (query) TO 'file.parquet'` writes a query result as Parquet
# - Parquet stores each column compressed, with min/max statistics for each
#   row group of ~120k rows
#   - A query reads only the columns it uses (projection pushdown)
#   - A filter skips the row groups whose min/max exclude it (filter
#     pushdown); sorting by the filter column before writing makes this work

# %%
# Convert the CSV files into one Parquet file sorted by ticker and date.
n_rows = utils.csv_to_parquet(con, glob, paths["parquet"])
pq = f"read_parquet('{paths['parquet']}')"
print("rows:", n_rows)

# %%
# Show the row groups and the min/max statistics of the `ticker` column.
con.sql(f"""
    SELECT row_group_id, row_group_num_rows, stats_min, stats_max
    FROM parquet_metadata('{paths['parquet']}')
    WHERE path_in_schema = 'ticker'
    """).show()

# %% [markdown]
# - At this size the file has a single row group, so there is nothing to
#   skip; the example's 1.2M rows span about ten, one per ~50 tickers
# - `EXPLAIN` shows the pushdown: the scan lists only the projected columns
#   and carries the filter

# %%
# Show that the Parquet scan reads 2 of 8 columns and applies the filter.
plan = con.sql(
    f"EXPLAIN SELECT date, adj_close FROM {pq} WHERE ticker = 'SPY'"
).fetchall()
print(plan[0][1])

# %% [markdown]
# # 4. `SUMMARIZE` and `DESCRIBE`

# %% [markdown]
# - `DESCRIBE` returns the schema; `SUMMARIZE` computes per-column profile
#   statistics in one scan: min, max, approximate unique count, mean,
#   standard deviation, quartiles, and the null percentage

# %%
# Profile the Parquet file.
display(con.sql(f"SUMMARIZE SELECT * FROM {pq}").df())

# %% [markdown]
# # 5. Persistent `.duckdb` Files

# %% [markdown]
# - `duckdb.connect('file.duckdb')` opens or creates a database file
#   - Tables are stored in DuckDB's own columnar format, compressed, and
#     survive the process
#   - Only one process can open a file for writing at a time; many can open
#     it with `read_only=True`
# - `utils.load_native_table()` builds the file the example notebook times

# %%
# Build the database, then reopen it read-only and list its tables.
utils.load_native_table(paths["duckdb"], paths["parquet"], paths["vix"])
with duckdb.connect(paths["duckdb"], read_only=True) as db:
    db.sql("SHOW TABLES").show()
    db.sql("SELECT count(*) AS n_rows FROM prices").show()
print(f"{os.path.getsize(paths['duckdb']) / 1e6:.1f} MB")

# %% [markdown]
# - `ATTACH` mounts a database file into an existing connection, so one
#   query can join in-memory data, files, and a `.duckdb` file

# %%
# Attach the file to the in-memory connection.
_ = con.execute(f"ATTACH '{paths['duckdb']}' AS risk (READ_ONLY)")
con.sql(
    "SELECT ticker, count(*) AS n FROM risk.prices GROUP BY ALL LIMIT 3"
).show()
_ = con.execute("DETACH risk")

# %% [markdown]
# # 6. Exchange with pandas, Polars, and Arrow

# %% [markdown]
# - DuckDB finds a data frame by its Python variable name, a "replacement
#   scan", so `FROM prices_pd` works without any import step
#   - The lookup only sees the calling frame: inside a helper function,
#     register the frame explicitly with `con.register(name, df)`
# - Results come back as `.df()` (pandas), `.pl()` (Polars), or
#   `.to_arrow_table()` (Arrow)
# - Polars and Arrow share the Arrow memory layout with DuckDB, so numeric
#   columns cross without a copy; pandas columns backed by NumPy are scanned
#   in place too

# %%
# Load the same Parquet file into pandas and Polars.
prices_pd = pd.read_parquet(paths["parquet"])
prices_pl = pl.read_parquet(paths["parquet"])
# Query both by variable name.
q = "SELECT ticker, avg(adj_close) AS mean_px FROM {} GROUP BY ALL ORDER BY 1 LIMIT 3"
display(con.sql(q.format("prices_pd")).df())
display(con.sql(q.format("prices_pl")).pl())

# %%
# Register a frame under a name, and convert a result to Arrow.
con.register("prices_view", prices_pl)
tbl = con.sql("SELECT * FROM prices_view WHERE ticker = 'SPY'").to_arrow_table()
print(type(tbl).__name__, tbl.num_rows, "rows")
print(tbl.schema)

# %% [markdown]
# # 7. Window Functions

# %% [markdown]
# - A window function computes a value per row from a set of related rows,
#   without collapsing them like `GROUP BY`
#   - `PARTITION BY` splits the rows (one partition per ticker)
#   - `ORDER BY` orders them inside each partition (by date)
#   - The frame picks which rows of the partition each row sees
# - A named `WINDOW w AS (...)` avoids repeating the definition

# %% [markdown]
# ## `LAG`: daily returns

# %%
# Compute daily returns from the adjusted close.
con.sql(f"""
    SELECT ticker, date, adj_close,
           LAG(adj_close) OVER w AS prev_close,
           adj_close / LAG(adj_close) OVER w - 1 AS ret
    FROM {pq}
    WHERE ticker = 'SPY'
    WINDOW w AS (PARTITION BY ticker ORDER BY date)
    ORDER BY date
    LIMIT 4
    """).show()

# %% [markdown]
# - The first row of each ticker has no previous row, so `LAG` returns
#   `NULL` and so does the return: no value leaks across tickers
# - `LAG` is positional, so it skips weekends and holidays, which is the
#   right definition for daily returns

# %% [markdown]
# ## Window frames: rolling statistics and running maxima
#
# - `ROWS BETWEEN 20 PRECEDING AND CURRENT ROW` is the last 21 rows
# - `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` is everything so far,
#   the running maximum used by the drawdown
# - `RANGE` frames use the value of the `ORDER BY` column instead of the row
#   count, e.g., `RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND CURRENT ROW`
# - At the start of a partition the frame is short; the query reports `NULL`
#   until it holds 21 returns, instead of a noisy estimate from 2 or 3

# %%
# Print the query the example notebook uses.
print(utils.rolling_risk_sql(pq))

# %%
# Run it on the demo data.
risk = con.sql(utils.rolling_risk_sql(pq))
risk.filter("ticker = 'SPY' AND vol_21d IS NOT NULL").order("date").limit(
    3
).show()

# %% [markdown]
# ## `RANK() OVER` and `QUALIFY`
#
# - `RANK()` numbers rows by the window's `ORDER BY`; ties share a rank and
#   leave a gap, unlike `ROW_NUMBER()` and `DENSE_RANK()`
# - `QUALIFY` filters on a window function, the way `HAVING` filters on an
#   aggregate, without a subquery

# %%
# Show the top 3 most volatile stocks of the last two months.
con.sql(f"""
    {utils.monthly_vol_rank_sql(pq)}
    QUALIFY vol_rank <= 3 AND month >= DATE '2024-11-01'
    ORDER BY month, vol_rank
    """).show()

# %% [markdown]
# # 8. `ASOF JOIN`

# %% [markdown]
# - An `ASOF JOIN` matches each left row with the nearest right row by an
#   inequality, instead of an exact key
#   - `ON l.date >= r.date` picks the latest right row on or before
#   - `ON l.date > r.date` picks the latest right row strictly before
# - This is the join for time series that do not share timestamps, e.g., a
#   VIX series with holes against stock returns
# - The toy example shows why the strict inequality matters

# %%
# Five trading days, and a VIX series missing Wednesday.
days = pd.DataFrame(
    {
        "date": pd.to_datetime(
            ["2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"]
        )
    }
)
vix_toy = pd.DataFrame(
    {
        "date": pd.to_datetime(
            ["2024-03-04", "2024-03-05", "2024-03-07", "2024-03-08"]
        ),
        "vix_close": [14.0, 15.0, 22.0, 18.0],
    }
)
con.sql("""
    SELECT d.date,
           ge.date AS vix_date_ge, ge.vix_close AS vix_ge,
           gt.date AS vix_date_gt, gt.vix_close AS vix_gt
    FROM days AS d
    ASOF LEFT JOIN vix_toy AS ge ON d.date >= ge.date
    ASOF LEFT JOIN vix_toy AS gt ON d.date > gt.date
    ORDER BY d.date
    """).show()

# %% [markdown]
# - With `>=`, Thursday gets Thursday's VIX close, which is published after
#   the close: using it to explain Thursday's return is look-ahead
# - With `>`, Thursday gets Tuesday's close, the last value known before
#   Thursday's open
# - Wednesday has no VIX of its own, so both joins fall back to Tuesday:
#   the hole is filled without a separate forward-fill step
# - The first day has no earlier VIX: an `ASOF LEFT JOIN` keeps it with
#   `NULL`, an inner `ASOF JOIN` drops it

# %% [markdown]
# # 9. `EXPLAIN ANALYZE`

# %% [markdown]
# - `EXPLAIN` prints the plan; `EXPLAIN ANALYZE` runs the query and adds the
#   time and the row count of every operator
# - Use it to find which operator dominates before optimizing anything

# %%
# Profile the rolling-risk query.
profile = con.sql(f"EXPLAIN ANALYZE {utils.rolling_risk_sql(pq)}").fetchall()
print(profile[0][1])

# %% [markdown]
# - Read the tree bottom-up: the scan reads only `ticker`, `date`, and
#   `adj_close`, then two `Window` operators run
#   - The inner one computes `LAG` for the returns
#   - The outer one computes `count`, `stddev_samp`, and `max` together:
#     `w_vol` and `w_all` share the same `PARTITION BY` and `ORDER BY`, so
#     one sort serves all three expressions
# - The outer `Window` holds almost all of the time; the projections are
#   free

# %% [markdown]
# # 10. Resource Control with `SET`

# %% [markdown]
# - `threads`: worker threads, all cores by default
# - `memory_limit`: 80% of RAM by default; past it, sorts, joins, and
#   aggregates spill to `temp_directory` instead of failing
# - `utils.connect()` takes both as arguments

# %%
# Limit a connection and read the settings back.
small = utils.connect(threads=2, memory_limit="1GB")
small.sql("""
    SELECT current_setting('threads') AS threads,
           current_setting('memory_limit') AS memory_limit,
           current_setting('temp_directory') AS temp_directory
    """).show()
small.close()

# %% [markdown]
# # Summary
#
# | Concept | API | Used in the example for |
# |---|---|---|
# | Files in place | `read_csv` with a glob, `read_parquet` | ingesting 500 CSV files |
# | Conversion | `COPY ... TO ... (FORMAT parquet)` | one sorted Parquet file |
# | Persistence | `duckdb.connect('x.duckdb')`, `ATTACH` | the native-table benchmark |
# | Data frames | replacement scans, `register`, `.df()`, `.pl()` | querying pandas and Polars in place |
# | Windows | `LAG`, `ROWS BETWEEN`, `RANK() OVER`, `QUALIFY` | returns, volatility, drawdown, ranks |
# | Time joins | `ASOF JOIN ... ON a > b` | previous day's VIX |
# | Profiling | `EXPLAIN ANALYZE`, `SET threads` | the format and engine comparison |

# %%
con.close()
