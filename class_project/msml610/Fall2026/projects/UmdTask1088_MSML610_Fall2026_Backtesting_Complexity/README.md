# Backtesting Complexity and Overfitting

Chenhongshu Yu (@Ghostbrush) · MSML610 Fall 2026 · Group 25 · [Project issue #1088](https://github.com/gpsaggese/gpsaggese.github.io/issues/1088)

## First checkpoint

The research question is how much a backtest's best Sharpe ratio increases
when a researcher tries more strategies. This first checkpoint sets up the
environment and two starter notebooks. Each notebook has one executable cell.
The API notebook prints `TRADING_DAYS`, and the example notebook prints
`SEARCH_SIZES`. Both settings come from [backtesting_utils.py](backtesting_utils.py).
The output is fixed. The synthetic experiment uses random draws and belongs
to a later checkpoint.

| Notebook | Expected output after Run All Cells |
| --- | --- |
| [backtesting.API.ipynb](backtesting.API.ipynb) | `Trading days per year = 252` |
| [backtesting.example.ipynb](backtesting.example.ipynb) | `Candidate counts = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)` |

Each notebook has a paired `.py` source. No market data or credentials are
needed to run the cells.

## References

- The course [Backtesting Complexity and Overfitting specification](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/draft.Backtesting_Complexity.md#implementation-plan)
  defines the first experiment. Select the strategy with the highest in-sample
  Sharpe ratio and evaluate that same strategy on fresh data.
- Bailey, Borwein, López de Prado, and Zhu (2014),
  [*Pseudo-Mathematics and Financial Charlatanism*](https://www.carmamaths.org/resources/jon/backtest.pdf).
  Proposition 1 explains why trying more independent strategies can raise the
  expected Sharpe ratio of the historical winner even without a true edge.

## Run locally

The project uses the course template's unchanged `Dockerfile` and
`requirements.txt`. The default `python:3.12-slim` image is sufficient for
these Python notebooks. It includes JupyterLab and Jupytext for editing the
paired files, plus NumPy, pandas and Matplotlib for the planned experiment.

Start Docker and run these commands from this project directory inside the
course repository, with its `helpers_root` submodule available. The course
launcher uses [gpsaggese/helpers](https://github.com/gpsaggese/helpers).
The course checkout records `600311d6`. If that commit is unavailable,
the version verified for this checkpoint is [`db1299cc`](https://github.com/gpsaggese/helpers/commit/db1299ccaa832d72b190c86ce24a4ca09301d87a).
For a fresh course clone with an empty `helpers_root`, run the following
from the repository root, then return to this project directory.

```bash
git clone https://github.com/gpsaggese/helpers.git helpers_root
git -C helpers_root checkout --detach db1299ccaa832d72b190c86ce24a4ca09301d87a
```

Build the image and start JupyterLab on the loopback interface.

```bash
DOCKER_ENGINE=docker ./docker_build.sh
DOCKER_ENGINE=docker ./docker_jupyter.sh -p 127.0.0.1:8888
```

Open [JupyterLab on this computer](http://127.0.0.1:8888/lab) and navigate
to `git_root/class_project/msml610/Fall2026/projects/UmdTask1088_MSML610_Fall2026_Backtesting_Complexity`.
Open each notebook, choose the Python 3 kernel if prompted, then select
**Run → Run All Cells** and compare the output with the table above.
