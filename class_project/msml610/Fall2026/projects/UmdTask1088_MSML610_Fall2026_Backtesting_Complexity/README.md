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
directory. Both synthetic notebooks use [backtesting_utils.py](backtesting_utils.py)
and run without market data.

## A-share data and eligibility checks

For [backtesting.empirical.ipynb](backtesting.empirical.ipynb), sign in with your authorized UMD account.
[Project folder](https://drive.google.com/drive/folders/1a_tVm86mDw4hmH_L--R8gkSIXrTlOArf) · [Data notes](https://docs.google.com/document/d/13IHsk88p2idpTVismoNfZf8cXdCWBbX6/edit)
Create `data/` in the project directory and save these files there. Keep the CSVs compressed.

- [CSI500_2020_2025.csv.gz](https://drive.google.com/file/d/11dCJmdpxlpcmiOGvzyYqr-hao8GWD38-/view)
- [CSI1000_2020_2025.csv.gz](https://drive.google.com/file/d/1luQW7CY1YgA3nV4zBRhx6FLdmiPxc1zp/view)
- [SHA256SUMS](https://drive.google.com/file/d/1G1rSV0CuCBhMaIefKV4HStHXJ1ofVSw4/view)

Check both inputs with `(cd data && shasum -a 256 -c SHA256SUMS)`.
Each CSV has 1,454 dates (`trddt`, YYYYMMDD) and 361 columns of daily
net returns in decimal units. Portfolios rebalance monthly and include
trading costs. Docker mounts the project. Git ignores `data/` and `results/`.

The source for `pledge_ratio` uses reporting dates without checking
whether the figures were public at the time. The notebook drops this
field from both panels when loading the data. The same 360 factors
remain eligible in every period. Some other fields still lack historical
release or model version records.

## Milestone 2.1 — A-share training scores

Run the notebook from the project directory. It checks the calendar for
all three periods, then computes Sharpe ratios using only the 727 daily
returns in 2020–2022. The first 16 cash days stay in the sample. Factor
directions were estimated during training and are held fixed.

The local output `results/training_sharpe.csv` lists the 360 eligible
factors alphabetically with separate CSI500 and CSI1000 scores. The
notebook leaves 2023–2024 and 2025 unscored.

## Milestone 2.2 — How much does a wider search lift the backtest?

Continue in the empirical notebook. For each universe, draw a uniform
subset of N factors without replacement and select the highest training
Sharpe. Exact ties go to the first factor alphabetically. The notebook
uses the probability of each factor winning to average over all possible
subsets. No random draws are needed.

The training curve starts at the mean of all factor scores (N = 1) and
ends at the best score (N = 360). It rises by construction. Later periods
will show how much of the gain persists.

- `results/training_search.csv` and `results/training_search.png` show
  the expected winner's training Sharpe at ten search sizes.
- `results/training_winners.csv` records the factor and training Sharpe
  selected from all 360 eligible candidates in each universe.

**Revision history (December 13, 2026).** The audit flagged the timing
issue before the initial 361-factor run, in which `pledge_ratio` ranked
first in the CSI 500. We then applied the exclusion and reran training
before evaluating either later period in this project.

## References

- The course [Backtesting Complexity and Overfitting specification](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/draft.Backtesting_Complexity.md#implementation-plan)
  defines the first experiment. Select the strategy with the highest in-sample
  Sharpe ratio and evaluate that same strategy on fresh data.
- Bailey, Borwein, López de Prado, and Zhu (2014),
  [*Pseudo-Mathematics and Financial Charlatanism*](https://carmamaths.org/resources/jon/backtest.pdf#page=9).
  Proposition 2.1 approximates the expected maximum of N independent standard
  normal draws for large N. This motivates the comparison with sqrt(log(N)).

## Run locally

The project uses the course template's unchanged `Dockerfile` and
`requirements.txt`. The build starts from `python:3.12-slim` and installs
JupyterLab, Jupytext, NumPy, pandas and Matplotlib in the course image.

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
Open the notebook you want to run, choose the Python 3 kernel if prompted, then select
**Run → Run All Cells**. In the example notebook, the left panel shows the
winner's mean Sharpe in each period. The right panel shows their mean
difference and the two fits.
