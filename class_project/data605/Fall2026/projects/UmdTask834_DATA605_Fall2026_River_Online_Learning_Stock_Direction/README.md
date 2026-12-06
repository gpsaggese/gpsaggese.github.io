# River: Online Prediction of Next-Day Stock Direction

- Course: DATA605, Fall 2026
- Author: Brandon Wilson (@BrandonWilsonProjects)
- Tool: [River](https://riverml.xyz/), a Python library for online machine
  learning on data streams
- Project description:
  [`River_Project_Description.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/project_descriptions/DATA605/River_Project_Description.md)

## Can an online model predict tomorrow's stock moves?

This project replays 2010-2026 daily prices for SPY and seven large-cap stocks
exactly as a trader would have seen them: each model predicts at today's close
whether a stock closes higher tomorrow, and learns only once tomorrow's close
reveals the answer. River's online models are compared with simple baselines,
with batch models retrained every month, and with buy-and-hold, using tests
that account for the fact that stocks move together.

The short answer is no. Furthermore, the ways in which it fails are the most
useful part of the project.

## Findings (test period 2015-2026)

- **No model beats always predicting "up".** Always-up is right on 53.0% of
  stock-days. The best model, a logistic regression frozen after 2014,
  reaches 52.9%; models that keep learning reach at most 52.1%, and every
  model in the main comparison is significantly worse (McNemar).
- **"Down" calls carry no information.** Across 11 River models, 2 batch
  models and 5 feature sets, "down" calls are right 45-49.5% of the time, the
  same as the share of down days (about 47%). AUCs stay at 0.49-0.51.
- **Tuning helps only by learning less.** The learning rate chosen on
  2011-2014 raised the online logistic regression from 50.3% to 52.0%, mostly
  by making it say "up" more often (85% of days).
- **Adapting hurt.** A copy of the tuned model frozen at the end of 2014 beat
  the same model that kept learning (McNemar p = 0.001). The online model
  became a trend follower (48% "up" calls in the 2022 bear market, 100% in
  2024) because River's logistic regression keeps a separate, faster learning
  rate for the intercept. The drift-aware adaptive random forest did worst,
  losing to always-up in 11 of 12 years.
- **ADWIN found no drift.** No detections in the market's share of up days or
  in any model's accuracy, even at a 100x more sensitive setting: the 2022 dip
  (about 5 points for several months) is within day-to-day noise.
- **More features made things worse.** Adding feature groups one at a time
  lowered accuracy; no group helped on down days or on the largest moves.
- **No strategy beats buy-and-hold.** $1 grows to $14.00 holding all 8
  stocks, $11.70 with the frozen model, and $2.54 with the adaptive random
  forest, whose trading costs (5.9% a year at 5 bp) turn its Sharpe ratio
  negative at 20 bp. The frozen model's slight edge before costs (Sharpe 1.38
  vs. 1.30, above 98% of random strategies) does not survive adjusting for
  testing several models or realistic costs.

Overall, the only stable pattern in this data is the market's long-run upward
drift. Learning it once and stopping beat every form of continual adaptation.
Hence, online learning helps when relationships change and stay learnable;
here, adapting meant reacting to noise.

| Strategy (2015-2026, 5 bp costs) | Accuracy | $1 grows to | Sharpe | Worst drawdown |
|---|---|---|---|---|
| Always up / buy-and-hold | 53.0% | $14.00 | 1.30 | -30.8% |
| Logistic regression, frozen after 2014 | 52.9% | $11.70 | 1.30 | -24.2% |
| Logistic regression, online (tuned) | 52.0% | $8.62 | 1.25 | -23.1% |
| Logistic regression, batch (monthly refit) | 52.1% | $6.09 | 1.04 | -23.8% |
| Adaptive random forest | 50.6% | $2.54 | 0.69 | -16.7% |

## Quick Start
- From the root of the repository, go to the project directory:
  ```bash
  > cd class_project/data605/Fall2026/projects/UmdTask834_DATA605_Fall2026_River_Online_Learning_Stock_Direction
  ```
- Build the Docker image:
  ```bash
  > ./docker_build.sh
  ```
- Run the unit tests (about 20 seconds, no network):
  ```bash
  > ./docker_cmd.sh "cd /git_root/class_project/data605/Fall2026/projects/UmdTask834* && python -m pytest test/test_river_utils.py"
  ```
- Start Jupyter Lab (use `-p` to pick another port if 8888 is taken):
  ```bash
  > ./docker_jupyter.sh -p 8890
  ```
  and open
  `localhost:8890/lab/tree/git_root/class_project/data605/Fall2026/projects/UmdTask834_DATA605_Fall2026_River_Online_Learning_Stock_Direction`
- Run `river.API.ipynb`, then `river.example.ipynb` (Run All, about 12
  minutes). The first run downloads about 34k rows from Yahoo Finance and
  caches them in `data/`; later runs are offline
- No network? Set `USE_SYNTHETIC = True` in the first cell of
  `river.example.ipynb` to run the whole pipeline on simulated prices
- For details on the Docker scripts, see the
  [project template README](/class_project/project_template/docker_scripts.README.md)

## Files
- [`river.API.ipynb`](river.API.ipynb): tour of the River API on a built-in
  dataset (online contract, pipelines, metrics, progressive validation, drift
  detection)
- [`river.example.ipynb`](river.example.ipynb): the full project, in 10
  sections: data, features, first model, baselines, River model comparison,
  drift, feature ablation, trading backtest, conclusions
- [`river_utils.py`](river_utils.py): all reusable logic; the notebooks only
  call these functions
- `river.API.py`, `river.example.py`: Jupytext-paired versions of the
  notebooks for readable diffs
- [`data/README.md`](data/README.md): data source and caching
- `test/test_river_utils.py`: 26 unit tests on synthetic data, including
  look-ahead, label-delay, walk-forward and backtest checks
- `test/test_docker_all.py`: runs both notebooks inside Docker
- `Dockerfile`, `requirements.txt`, `docker_*.sh`: container setup from the
  class project template

## Design Decisions

### Why online learning for this problem
- Markets are non-stationary: relationships that held in 2015 may not hold
  in 2022. A batch model must be retrained on a chosen window; an online
  model updates continuously and can be paired with drift detection
- This project tests whether that adaptivity actually helps, by comparing
  River models with walk-forward batch models and with a frozen copy on the
  same timeline

### Problem framing
- Target: `1` if the log return from close `t` to close `t+1` is positive
  (the 0.45% of days with a return of exactly 0 count as "down")
- Universe: SPY plus 7 large caps from different sectors; SPY also provides
  market-wide features
- Data: daily bars from Yahoo Finance; the other suggested sources are
  discussed in [`data/README.md`](data/README.md)

### Avoiding look-ahead bias
- Every feature for day `t` uses only prices up to the close of `t`; a unit
  test checks that deleting all data after `t` leaves the features up to `t`
  unchanged
- Features are standardized online by `preprocessing.StandardScaler` inside
  the River pipeline, never with full-sample statistics
- Labels are delayed by one trading day: on day `t` the model predicts all
  tickers, then learns only the labels of day `t-1`. A naive row-by-row loop
  over a multi-ticker panel would learn ticker A's day-`t` label before
  predicting ticker B on day `t`, which uses tomorrow's information. A unit
  test checks the delay
- Batch models are refit on the first trading day of each month using only
  earlier rows; a unit test checks this
- Settings are chosen on 2011-2014 and every model is reported on 2015-2026,
  so tuning does not inflate the results

### Evaluation
- Prequential (test-then-train) evaluation replaces k-fold
  cross-validation, which would train on the future and test on the past
- Baseline accuracy is the majority-class rate, not 50%
- Down-call accuracy: a model can only beat always-up if its "down" calls
  are right more than half the time
- Significance: a binomial test, a moving-block bootstrap confidence
  interval (resampling blocks of days, since errors on the same day are
  correlated) and McNemar's test to compare two models
- Trading: long/flat strategies with 0-20 bp costs, compared with
  buy-and-hold and with 200 random strategies invested equally often
- Sanity checks: on a synthetic random walk every model scores about 50% and
  the skill test finds no skill; on synthetic data with built-in momentum
  the models find the signal

## Limitations
- The 8 stocks were chosen in 2026 and include some of the decade's biggest
  winners (NVDA, MSFT, AAPL). This inflates every strategy's absolute return;
  comparisons between strategies on the same stocks remain fair
- McNemar p-values are optimistic because the stocks move together on the
  same day; the block-bootstrap intervals account for this
- Single-year results carry about +/-2-3 points of noise (about 2,000
  correlated predictions per year)
- The backtest assumes cash earns 0%, a zero risk-free rate, and daily
  rebalancing to equal weights at no extra cost

## Future Work
- A point-in-time universe (for example, the S&P 500 members on each date)
- Learning the up rate quickly and then holding it fixed, the pattern that
  worked best here, as an explicit model
- Longer horizons (weekly or monthly direction), where trends may be more
  persistent than daily noise
- News sentiment as an extra feature group, the project description's
  remaining bonus idea

## Roadmap
- [x] Project scaffold from the class template, Docker setup
- [x] Data acquisition with caching and provenance metadata
- [x] Validation, cleaning, leakage-safe features and labels
- [x] Prequential evaluation with one-day label delay, significance tests
- [x] Unit tests (leakage, delay, noise/signal sanity checks)
- [x] Baselines: majority class, persistence, walk-forward batch models
- [x] River model comparison: Hoeffding (adaptive) trees, adaptive random
      forest, ensembles
- [x] Drift detection with ADWIN and adaptation across regimes
- [x] Feature ablation (returns only vs. technical indicators vs. market
      context)
- [x] Economic evaluation: long/flat strategy with transaction costs
- [ ] Final write-up and video

## Changelog
- 2026-11-01: Project scaffold, data pipeline, evaluation framework
- 2026-11-09: Baselines (online majority class, persistence, monthly
  walk-forward logistic regression and gradient boosting) and model
  comparison table
- 2026-11-21: River model comparison (tuned logistic regression, Hoeffding
  trees, adaptive random forest, bagging, naive Bayes), down-call accuracy,
  selection on 2011-2014 and test on 2015-2026
- 2026-11-24: Drift analysis: ADWIN on market and model accuracy, yearly edge
  vs always-up, frozen vs online model, intercept learning rate experiment
- 2026-12-01: Feature ablation (5 feature groups, online and batch) and
  accuracy by move size
- 2026-12-05: Trading backtest: long/flat strategies with costs vs
  buy-and-hold, cost sensitivity, random-timing skill test
- 2026-12-05: Final write-up: findings, limitations, code style
