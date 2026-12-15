# Backtesting Complexity and Overfitting

Chenhongshu Yu (@Ghostbrush) · MSML610 Fall 2026 · Group 25 · [Project issue #1088](https://github.com/gpsaggese/gpsaggese.github.io/issues/1088)

## Milestone 1

If every strategy has zero expected excess return, how good can the best
backtest look just because we tried more strategies?

1. Start with [backtesting.API.ipynb](backtesting.API.ipynb). It generates
   independent daily returns for 10 candidates. Rank them by their annualized
   Sharpe over the first 756 trading days, keep the winner's ID, then look up
   its Sharpe over the next 252 days.
2. Run [backtesting.example.ipynb](backtesting.example.ipynb) to repeat that
   choice in 2,000 simulated experiments. Within each experiment, the pool
   expands from the first candidate to the first 10,000. For speed, the
   notebook samples the Sharpe scores directly from their exact distribution
   under the independent, zero-mean Gaussian return model.

With seed `1234` and 10,000 candidates, winners averaged 2.232 in sample
and −0.018 out of sample. Their mean gap was 2.250 Sharpe units. On the 13
pool sizes, the fit against log(N) had R² = 0.973 and the fit against
sqrt(log(N)) had R² = 0.982. These fits describe the simulated gap. The
experiment does not measure the VC dimension of a trading strategy.

The example saves its figure and two CSV tables to the local `results/`
directory. Both notebooks use [backtesting_utils.py](backtesting_utils.py)
and run without market data.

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
paired files, plus NumPy, pandas and Matplotlib for the simulation.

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
**Run → Run All Cells**. In the example notebook, the left panel shows the
winner's mean Sharpe in each period. The right panel shows their mean
difference and the two fits.
