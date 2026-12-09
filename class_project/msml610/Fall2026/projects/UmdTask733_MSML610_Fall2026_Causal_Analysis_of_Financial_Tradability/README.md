# Causal Analysis of Financial Tradability

- Measures at which horizon, from 5 minutes to 1 day, the direction of Bitcoin
  and Ethereum can be predicted well enough to make money after trading costs
- Uses 5-minute Binance prices (2020-2026), three models, walk-forward testing
  with no look-ahead, costs from 0 to 20 bp, a split by market condition, and a
  backtest
- MSML610 Fall 2026 class project, issue #733. Authors: Renuka Oladri
  (@oladri-renuka), Sankeerth Billa (@sankeerth-billa), Srimlika Nomula
  (@srimlika)

Start with the paper, [`paper/paper.pdf`](paper/paper.pdf), or its short
summary, the blog post [`tradability.blog.md`](tradability.blog.md).

## Main Results

- A logistic regression is right 52% of the time from 5m to 4h, but it is wrong
  on the bigger moves, so it makes 0 to 2 bp per trade before costs. Nothing
  makes money at any horizon after a 10 bp cost
- The edge is only in volatile markets (about 30% of 2022-2026): 7.7 to 10.9 bp
  per trade at 4h (about 3 standard errors from zero) and 28 to 35 bp at 1d. It
  holds with four training targets
- Trading only in volatile markets at 1d makes 25.4 bp per trade on BTC and
  18.4 bp on ETH after a 10 bp cost (2022-2026). But there are only about 100
  trades a year, the best t-stat is 1.7, and 2026 lost money on both coins

## Structure of the Dir

| Dir | Description |
| :-- | :---------- |
| `data/` | Downloaded prices, cached as parquet. Not committed; the notebooks create it |
| `docs/` | Decisions, progress log, and data sources |
| `test/` | Unit tests, including checks that no feature or prediction uses future data |
| `paper/` | The paper in LaTeX (`paper.tex` and one file per section), its figures, and the PDF |
| `tradability.blog.figs/` | Figures used in the blog post |

## Description of Files

| File | Description | Cluster |
| :--- | :---------- | :------ |
| `backtest_utils.py` | Chooses the conditions to trade from earlier years only; PnL, Sharpe, drawdown of a strategy | Library |
| `data_utils.py` | Downloads 5-minute Binance bars, cleans them, finds gaps, computes features and labels | Library |
| `docs/03-decisions.md` | Every modeling and data decision (`D1` to `D22`), with the reason | Docs |
| `docs/07-progress.md` | Status of each step, findings, and history of the PRs | Docs |
| `docs/data_sources.reference.md` | Where each dataset comes from and how to get it | Docs |
| `exercise1.ipynb` | Step 0: chance of profit against the hit rate; corrected minimum hit rate p\* | Notebook |
| `exercise1_spy.ipynb` | Step 0 on SPY next to BTC, with and without the overnight bar | Notebook |
| `paper/paper.pdf` | The paper: question, data, method, experiments, related work, limitations | Docs |
| `predict_utils.py` | Walk-forward split, the three models, four training targets, hit rates, PnL, cost sweep | Library |
| `regime_utils.py` | Labels each bar as calm, normal, or volatile, and falling, flat, or rising, from past data | Library |
| `tradability.backtest.ipynb` | Step 4: backtest that trades only in volatile markets, with costs | Notebook |
| `tradability.blog.md` | Blog post: short summary of the results for a general reader | Docs |
| `tradability.data.ipynb` | Step 1: data quality, features, labels per horizon | Notebook |
| `tradability.gaps.ipynb` | The 15 Binance outages: when they happen and what data they cost | Notebook |
| `tradability.models.ipynb` | Step 2: three models per horizon, tested on 2022-2026, with costs | Notebook |
| `tradability.regimes.ipynb` | Step 3: the step 2 results split by market condition | Notebook |
| `tradability.targets.ipynb` | Robustness: the step 2 model trained on four targets | Notebook |
| `tradability_utils.py` | Loads Binance and Yahoo prices, simulates PnL for a hit rate, effective number of trades | Library |

Each notebook is paired with a `.py` file of the same name (`jupytext`).

## How to Run

On a Mac with Docker Desktop, prefix each script with `DOCKER_ENGINE=docker`.
Run the commands from this directory.

- Build the Docker image (about 2 minutes):
  ```bash
  > DOCKER_ENGINE=docker ./docker_build.sh
  ```

- Start Jupyter and open the notebooks:
  ```bash
  > DOCKER_ENGINE=docker ./docker_jupyter.sh
  ```

- Run the unit tests inside the container:
  ```bash
  > P=class_project/msml610/Fall2026/projects/UmdTask733_MSML610_Fall2026_Causal_Analysis_of_Financial_Tradability
  > DOCKER_ENGINE=docker ./docker_cmd.sh "cd /git_root/$P && python -m pytest test/test_*.py"
  ```

- Run one notebook end to end and update its paired `.py` file (inside the
  container, e.g., from a Jupyter terminal):
  ```bash
  > jupyter nbconvert --to notebook --execute --inplace tradability.models.ipynb
  > jupytext --sync tradability.models.ipynb
  ```

- Build the paper PDF (LaTeX runs in a Docker container), from the `paper` dir:
  ```bash
  > CSFY_DOCKER_ENGINE=docker PYTHONPATH=$(git rev-parse --show-toplevel)/helpers_root \
      make RUN_LATEX_ACTIONS="--skip_action open_pdf"
  ```

Data:
- The Binance data downloads on the first run and is cached in `data/`
- Yahoo only keeps 730 days of hourly bars. Before running
  `exercise1_spy.ipynb`, copy `SPY_1h_2024-11-01_2026-10-01.csv` from the
  `data` folder in the
  [project Drive folder](https://drive.google.com/drive/folders/1m7U-AzT-frDAFdCXyhcTsxOO1d78u59T)
  into `data/`

## Order of the Notebooks

1. `exercise1.ipynb`, `exercise1_spy.ipynb`: how good a guesser has to be
2. `tradability.data.ipynb`, `tradability.gaps.ipynb`: the data
3. `tradability.models.ipynb`: models per horizon, with costs
4. `tradability.regimes.ipynb`: results by market condition
5. `tradability.targets.ipynb`: other training targets
6. `tradability.backtest.ipynb`: the backtest

## Links

- Issue: #733
- Research log: [Google Doc](https://docs.google.com/document/d/1ttpZT3kWVXq5jMZn3nx1ijmtH97VfAclRmSa9Z2EYsc/edit)
- PRs: #794, #800, #820, #908, #915, #926, #931, #932, #933
