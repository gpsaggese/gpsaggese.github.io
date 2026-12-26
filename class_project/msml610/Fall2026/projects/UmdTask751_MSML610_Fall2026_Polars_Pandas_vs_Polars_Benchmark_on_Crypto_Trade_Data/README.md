# Polars Tutorial: Pandas vs Polars on Crypto Trade Data

- Benchmark pandas and Polars on a month of Binance ETHUSDT trades (16.6M rows),
  from simple filters to as-of joins, and process data larger than the memory
  budget with the Polars streaming engine

## Quick Start

- From the root of the repository, go to this directory:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask751_MSML610_Fall2026_Polars_Pandas_vs_Polars_Benchmark_on_Crypto_Trade_Data
  ```
- Build the Docker image:
  ```bash
  > ./docker_build.sh
  ```
- Start Jupyter in the container and open the notebooks in order:
  ```bash
  > ./docker_jupyter.sh
  ```
  1. [`polars.API.ipynb`](polars.API.ipynb): expressions, contexts, time-series
     operations, lazy queries, streaming, and SQL on a toy table of 8 trades
  2. [`polars.example.ipynb`](polars.example.ipynb): the benchmark, in 4 parts:
     ingest, pandas hitting a 1 GB memory budget, 8 workloads on 1 to 7 days,
     and the full month with Polars streaming
- The example notebook downloads about 400 MB from
  [Binance public data](https://data.binance.vision/) into `data/` (not
  committed) and then runs in a few minutes
- [`polars_utils.py`](polars_utils.py): the workloads in pandas and Polars, and
  the helpers used by both notebooks
- For more information on the Docker build system refer to the
  [Project template readme](/class_project/project_template/docker_scripts.README.md)
