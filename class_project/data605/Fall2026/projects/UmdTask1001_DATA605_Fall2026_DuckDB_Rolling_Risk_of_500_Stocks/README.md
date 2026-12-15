# Learn DuckDB in 60 Minutes: Rolling Risk of 500 Stocks

- Course: DATA605, Fall 2026
- Author: Aman Deva (@amandeva04)
- Tool: [DuckDB](https://duckdb.org/), a SQL database that runs inside Python
- Project description:
  [`DuckDB_Project_Description.md`](/class_project/project_descriptions/DATA605/DuckDB_Project_Description.md),
  Project 1 (Fall2026)

## What This Is
This is my "learn X in 60 minutes" tutorial for DuckDB. The idea is to learn
DuckDB by actually using it on real data, so the main notebook computes rolling
risk for the S&P 500 stocks from 2015 to 2024, all in SQL.

What it does:
- Daily returns with `LAG`, 21-day volatility and drawdowns with rolling window
  frames, monthly volatility rankings with `RANK() OVER`, and 63-day betas with
  `REGR_SLOPE`
- Attaches the previous day's VIX to every return with an `ASOF JOIN`, and checks
  that no row accidentally uses future data
- Runs the same heavy query on 500 CSV files, a Parquet file, a `.duckdb` table,
  and pandas / Polars data frames, then compares DuckDB vs pandas vs Polars on
  speed and memory

## How to Run It
You need Docker Desktop running. From the repo root:

1. Go to the project folder and build the image (takes a few minutes the first
   time):
   ```bash
   cd class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks
   ./docker_build.sh
   ```
2. Start Jupyter and open http://localhost:8888, then go into `git_root` and
   down to this project folder:
   ```bash
   ./docker_jupyter.sh
   ```
3. Run the notebooks in this order:
   1. [`duckdb.API.ipynb`](duckdb.API.ipynb) (~20 min): a tour of the DuckDB API
      on a small fake market. Runs offline in seconds
   2. [`duckdb.example.ipynb`](duckdb.example.ipynb) (~25 min): the actual
      project. The first run downloads ~500 stocks from Yahoo Finance and the VIX
      from FRED into `data/`, which takes a few minutes. After that it's cached
4. Run the unit tests (a few seconds, no internet needed):
   ```bash
   ./docker_cmd.sh "cd /git_root/class_project/data605/Fall2026/projects/UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks && python -m pytest -c /dev/null test/test_duckdb_utils.py"
   ```

More on the Docker scripts:
[project template README](/class_project/project_template/docker_scripts.README.md)

## Files
- `duckdb_utils.py`: all the helper code (downloading data, building the SQL,
  checks, benchmarks, plots), so the notebooks stay short
- `duckdb.API.ipynb`, `duckdb.example.ipynb`: the two notebooks, paired with
  `.py` versions through Jupytext
- `in_60_mins.DuckDB.md`: the blog post
- `data/README.md`: where the data comes from and how it's cached
- `test/test_duckdb_utils.py`: unit tests that check the results against pandas,
  Polars, and NumPy, plus the no-look-ahead check
- `test/test_docker_all.py`: runs both notebooks and the unit tests in Docker
- `Dockerfile`, `requirements.txt`, `docker_*.sh`: from the class template

## Design Decisions
- **Each query is a function that takes the source as an input**: so the exact
  same SQL runs on CSV, Parquet, a table, or a data frame, and the benchmark is a
  fair comparison
- **Column types are pinned when reading the CSVs**: otherwise one weird value in
  one of the 500 files can turn a whole column into text for every stock
- **The Parquet file is sorted by ticker and date**: that way all the rows for one
  stock sit together and DuckDB can skip the rest when filtering
- **Volatility and beta stay `NULL` until the window is full**: so a stock that
  just listed doesn't get a number based on 2 or 3 days
- **Strict `>` in the `ASOF JOIN`**: the VIX closes after the stock market, so the
  same day's VIX can't be used to explain that day's return. Switching to `>=`
  leaks it into every row, and the notebook shows that
- **Memory is measured in a separate process per engine**: DuckDB and Polars use
  memory outside of Python, so `tracemalloc` would miss most of it. Instead each
  engine runs in its own process and I read the OS peak memory
- **Offline fallback**: if Yahoo can't be reached, the notebook generates fake data
  with the same layout so it still runs, and it labels which data source it used
- **Survivorship bias**: I used today's S&P 500 list for all of 2015-2024, which
  makes the past look better than it was. The notebook measures it (38% of current
  members joined after 2015) and explains why it matters