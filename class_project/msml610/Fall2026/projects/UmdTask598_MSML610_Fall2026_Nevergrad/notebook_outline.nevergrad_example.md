# Notebook Outline: nevergrad.example.ipynb

- Blueprint for the end-to-end example notebook of the MSML610 Nevergrad project
  - Spec and design decisions: `Docs/PROJECT_PLAN.md`, sections 6-8
  - Each `## Cell` unit becomes a triplet of notebook cells:
    - Goal and Description markdown
    - One code cell
    - Guided usage and Implementation markdown
- Conventions for the implementation:
  - The notebook only orchestrates: every computation and plot lives in
    `nevergrad_utils.py`, imported as `utils`
  - Pipeline functions keep descriptive names, since `nevergrad.API.ipynb` shares
    the module
  - Plot and widget functions of this notebook use the `cellN_M_` prefix of their
    cell
  - Functions marked (new) do not exist yet; the others are in
    `nevergrad_utils.py` with unit tests
  - The optimizer runs of Parts 4-7 are too slow for live widgets:
    - A utils function runs them once with fixed seeds and caches the results in
      `data/` (git-ignored)
    - The widgets only switch between cached results
  - The notebook runs end-to-end after a kernel restart, and headless through the
    paired `nevergrad.example.py`

# Notebook Front Matter

## Title Cell

- Title: `# Nevergrad: Cost-Aware Multi-Objective Portfolio Allocation`
- Scope bullet: use the multi-objective `ask`/`tell` loop of Nevergrad to choose
  weights and a rebalancing frequency for nine ETFs, then test the chosen
  portfolios on years the optimizer never saw
- The pedagogical arc:
  - Data and walk-forward folds
  - Baselines to beat: equal weight and minimum variance
  - Cost-aware objectives and the 40% cap
  - Pareto fronts with `NGOpt` and `RandomSearch`
  - Out-of-sample evaluation against the baselines
  - Robustness across seeds and cost levels
  - Bonus objectives, and the comparison with Optuna and Ax

## Setup Cells

- No `## Imports` header and no `pip` cell: the Docker image has every package
- Third-party imports cell:
  - `%load_ext autoreload` and `%autoreload 2`
  - `logging`, `matplotlib.pyplot`, `nevergrad`, `numpy`, `pandas`
- Last setup cell:
  - Imports `helpers.hnotebook` and `nevergrad_utils as utils`
  - Calls `hnotebook.config_notebook()`, then `utils.init_loggers(_LOG)` (new)
  - Ends with the `display` fallback, so the paired `.py` file runs as a script

# Part 1: Data and Walk-Forward Folds

## Cell 1.1: Load Returns From the Checksummed Cache

**Goal**
- Load the daily simple returns of the nine ETFs, from 2006-02-07 to 2025-12-31
- Show why every result loads from a cache: Yahoo restates adjusted prices, so a
  new download never reproduces the cached file

**Plots and their descriptions**
- `Returns table`: first rows of the returns, one column per ETF, shown with
  `display()`
- `Comments`:
  - Number of rows, first and last date
  - Fetch date and checksum prefix from `data_provenance.json`
  - Largest absolute daily return and its date

**Guided usage**
- Compare the first date with the launch of DBC in February 2006
  - Observe that the data starts on 2006-02-07: the days before the first DBC
    price were dropped, so every ETF has a return on every day
- Read the largest daily move in `Comments`
  - Observe EEM +22.8% on 2008-10-13: a real crisis move, below the 25% limit
    that `check_returns()` enforces

**Implementation** `utils.load_returns("etf")`, `pandas`
- Reads `data/etf_prices.csv` with `load_data()`, which rejects a file whose
  SHA-256 does not match `data_provenance.json`
- Converts prices to simple returns with `compute_returns()`, then validates
  them with `check_returns()`

## Cell 1.2: Risk, Return, and Correlation per ETF

**Goal**
- Place each ETF on the risk-return trade-off that the optimizer searches:
  annualized return against annualized volatility
- See that correlations change over time, so diversification is not guaranteed

**Plots and their descriptions**
- `Risk-return map`: annualized volatility on the x-axis, annualized return on
  the y-axis, one labeled dot per ETF
- `Correlation heatmap`: 9 x 9 correlations of daily returns, with a diverging
  colormap centered at 0
- `Comments`:
  - Selected period
  - Return and volatility of SPY and IEF
  - Correlation between SPY and IEF

**Widgets**
- `period`: dropdown with the full window or one calendar year (2008, 2017,
  2020, 2022)

**Guided usage**
- Select the full window
  - Observe SPY at 12.2% return and 19.4% volatility, against IEF at 3.6% and
    6.9%: no ETF wins on both objectives
- Select 2008, then 2022
  - Observe the SPY-IEF correlation move from -0.47 to +0.19: in 2022 stocks
    and bonds fell together, so diversification failed

**Implementation** `cell1_2_plot_risk_return(returns, figsize=None)` (new)
- Computes each column with `annualized_return()` and `annualized_volatility()`
- Draws the correlations with `pandas.DataFrame.corr()` and `seaborn.heatmap`,
  driven by an `ipywidgets.Dropdown`

## Cell 1.3: Walk-Forward Folds Without Look-Ahead

**Goal**
- Split the data into 15 folds: 5 training years, then the next test year,
  rolled forward one year at a time
- Builds on Cell 1.1: every estimate later in the notebook sees only the
  training slice of its fold

**Plots and their descriptions**
- `Fold table`: start, end, and number of days of each training and test slice
- `Fold timeline`: one horizontal bar per fold, training years in blue and the
  test year in orange, with 2006-2025 on the x-axis
- `Comments`: number of folds, and length of the first training window

**Guided usage**
- Follow one test year down the timeline
  - Observe that it becomes the last training year of the next fold, never the
    other way around
- Look at the fold of 2011
  - Observe a training window from 2006-02-07: about 4.9 years instead of 5

**Implementation** `utils.get_fold_table(returns)`
- Builds the table from `get_test_years()` and `split_fold()`
- Draws the timeline with `cell1_3_plot_fold_timeline(fold_table)` (new), using
  `matplotlib` `barh`

# Part 2: Baselines to Beat

## Cell 2.1: Drift, Rebalancing, and Turnover

**Goal**
- Show how a fixed-weight portfolio is held through a year:
  - Weights drift as prices move
  - Rebalancing trades them back to target
  - Each trade pays `cost_bps` per unit of turnover
- Explain why a simulation replaces `returns @ w`, which hides the daily trades
  needed to hold fixed weights

**Plots and their descriptions**
- `Weights through the year`: stacked area of the daily weights of the
  equal-weight portfolio, with rebalance days marked
- `Cumulative net return`: one line for the selected year
- `Comments`: frequency, cost, total turnover, total cost paid, and net return

**Widgets**
- `test_year`: dropdown over 2011-2025
- `rebal_freq`: dropdown with monthly, quarterly, and annual
- `cost_bps`: slider over 0-50 basis points

**Guided usage**
- Switch `rebal_freq` from monthly to annual
  - Observe the weights drift further from 1/9 between trades, and turnover
    fall: 0.28 a year on average when monthly, 0.08 when annual
- Raise `cost_bps` from 0 to 50
  - Observe the net-return curve step down only on rebalance days

**Implementation** `cell2_1_plot_rebalancing(returns, figsize=None)` (new)
- Gets the test year with `split_fold()` and the targets with `equal_weights()`
- Runs `simulate_portfolio()` with the chosen frequency and cost
- Needs the daily weights path: add an option to `simulate_portfolio()` that
  returns it (new)

## Cell 2.2: Why Minimum Variance Needs a Solver

**Goal**
- Show that the closed form $w \propto \Sigma^{-1} \mathbf{1}$ goes short in
  every fold, so the long-only portfolio needs a numerical solver
- Show that clipping the shorts to 0 is not the long-only optimum
- Builds on Cell 1.2: the closed form hedges ETFs that move together

**Plots and their descriptions**
- `Weights by method`: grouped bars per ETF for three methods:
  - Closed form, where negative bars are shorts
  - Clip-and-renormalize
  - SLSQP long-only
- `Volatility by fold`: training volatility of clipping and of the solver, over
  the 15 folds
- `Comments`:
  - Number of shorts and most negative weight of the closed form
  - IEF weight of the solver
  - Volatility of both long-only methods

**Widgets**
- `test_year`: dropdown over 2011-2025

**Guided usage**
- Select 2019
  - Observe the closed form short 5 ETFs (down to -46%), and the solver reach
    3.9% training volatility against 4.3% for clipping
- Scan `Volatility by fold`
  - Observe the solver line never above clipping, and IEF taking 61-82% of the
    solver portfolio in every fold

**Implementation** `cell2_2_get_min_variance_table(returns)` (new)
- Solves the closed form with `numpy.linalg.solve`, then clips and renormalizes
- Gets the long-only weights from `utils.min_variance_weights()`: SLSQP on the
  annualized covariance with `ftol=1e-12`

## Cell 2.3: The Walk-Forward Baseline Table

**Goal**
- Score both baselines on every test year:
  - Sharpe ratio with the T-bill rate of the test year
  - Turnover, including the year-start trade from the previous holdings
- Fix the numbers that the Nevergrad portfolio must beat in Part 5

**Plots and their descriptions**
- `Baseline table`: T-bill rate, Sharpe, and turnover of each baseline per test
  year, shown with `display()`
- `Sharpe by year`: grouped bars of both baselines per test year, with the
  T-bill rate as a line
- `Comments`:
  - Mean Sharpe and turnover of each baseline
  - Number of years min variance beats equal weight

**Widgets**
- `cost_bps`: dropdown with 0, 10, and 25 basis points

**Guided usage**
- Look at 2023 and 2024
  - Observe the Sharpe of min variance near 0, then -0.60, while T-bills paid
    4.8-5.1%: a bond-heavy portfolio earned less than a riskless loan
- Move `cost_bps` from 0 to 25
  - Observe the mean Sharpe of both baselines fall by about 0.01: at these costs
    the year-to-year swings dominate

**Implementation** `utils.get_baseline_table(returns, rf_monthly, cost_bps=...)`
- Fits the weights on each training slice, simulates the test year chained from
  the previous holdings, and scores it with `sharpe_ratio()`
- Draws the bars with `cell2_3_plot_baseline_sharpe(table)` (new)

# Part 3: Cost-Aware Objectives and the 40% Cap

## Cell 3.1: Map Any Vector to Long-Only Weights

**Goal**
- Show how the optimizer searches unconstrained real vectors, and how softmax
  maps each one to long-only weights that sum to 1
- Note the caveat: softmax never reaches an exact 0 weight

**Plots and their descriptions**
- `Raw vector`: bars of the 9 unconstrained values
- `Weights`: bars of the softmax output, with the 40% cap as a dashed line
- `Comments`: sum, smallest and largest weight, and whether the cap holds

**Inputs**
- `raw_vector`: one random value per ETF, with seed 0
- `scales`: 0, 1, and 3

**Guided usage**
- Read scale 0
  - Observe equal weights of 11.11%, whatever the vector
- Read scale 3
  - Observe GLD at 61.9%, above the 40% cap, while DBC keeps 0.15%: small,
    never 0
- Read the sums
  - Observe 1.000000 at every scale

**Implementation** `utils.to_weights(x)` (new)
- Subtracts the maximum before exponentiating, for numerical stability
- Draws the bars with `cell3_1_plot_softmax(x, scales, tickers)` (new)

## Cell 3.2: Two Losses: Volatility and Net Return

**Goal**
- Compute the two losses of a portfolio on a training window:
  `[volatility, -net_return]`, both minimized
- Builds on Cell 2.1: the cost comes from the turnover of the same simulator

**Plots and their descriptions**
- `Loss table`: per portfolio and cost, the two losses, the gross return, and
  the turnover a year

**Inputs**
- `test_year`: 2023; equal weight, min variance, and 60/40 SPY/IEF, rebalanced
  monthly; costs of 10 and 50 basis points

**Guided usage**
- Compare equal weight with min variance
  - Observe the volatility loss fall from 0.1106 to 0.0576 and the return loss
    rise from -0.0394 to -0.0134: the trade-off of Cell 1.2, now as two
    numbers
- Raise the cost to 50 basis points
  - Observe only the return loss move, by 0.004 times the turnover: costs never
    change volatility

**Implementation** `utils.portfolio_losses(weights, rebal_freq, train_returns,
cost_bps)` (new)
- Computes the volatility as $\sqrt{w^T \Sigma w} \cdot \sqrt{252}$
- Computes the net return as the annualized mean of the net daily returns of
  `simulate_portfolio()`
- `cell3_2_get_loss_table()` (new) scores each portfolio at each cost

## Cell 3.3: The 40% Cap as a Cheap Constraint

**Goal**
- Express the cap the way Nevergrad expects: a function that returns a float
  `>= 0` when the constraint holds
- See which portfolios the cap rejects

**Plots and their descriptions**
- `Constraint values`: bars of `0.40 - max(weights)` for equal weight, the min
  variance portfolio of each fold, and 60/40 SPY/IEF, with a line at 0
- `Comments`: constraint value of each portfolio, and which ones are rejected

**Guided usage**
- Read the bar of equal weight
  - Observe +0.29: every weight is 1/9, far below the cap
- Read the rows of min variance
  - Observe negative values in every fold: IEF takes 61-82%, which is why the
    baseline was left uncapped

**Implementation** `utils.cap_constraint(value)` (new)
- Decodes the weights with `to_weights()` and returns `0.40 - max(weights)`
- Is registered with `register_cheap_constraint()` on the parametrization of
  Cell 4.1
- `cell3_3_get_cap_table()` (new) measures the room of each portfolio

# Part 4: Pareto Fronts With Nevergrad

## Cell 4.1: Search Space Over Weights and Rebalancing

**Goal**
- Build the search space as `ng.p.Dict` of `weights` (`ng.p.Array` of 9 values)
  and `rebal` (`ng.p.Choice` of the three frequencies)
- Fix the seed before the first use of the parametrization, so the runs
  reproduce

**Plots and their descriptions**
- `Sample candidates`: table of 5 random candidates, decoded to weights,
  frequency, and cap constraint value
- `Comments`: number of dimensions, frequency choices, and seed

**Inputs**
- Seeds 0 and 1

**Guided usage**
- Read the dimension
  - Observe 12: 9 raw weights and 3 scores of the `Choice`
- Read the candidates
  - Observe 2 of 5 over the cap: sampling ignores it; `ask()` enforces it
- Compare the seeds
  - Observe the same candidates for the same seed: the run is reproducible

**Implementation** `utils.make_parametrization(num_assets, seed)` (new)
- Seeds the parametrization's own generator with
  `random_state.seed()`, so other random draws don't change the run
- Composes `ng.p.Dict`, `ng.p.Array`, and `ng.p.Choice`, then registers
  `cap_constraint()`
- `cell4_1_get_candidates()` (new) draws and decodes the candidates

## Cell 4.2: One Fold With the ask/tell Loop

**Goal**
- Run `NGOpt` on one training window with the explicit `ask`/`tell` loop,
  telling the list of two losses, then read `optimizer.pareto_front()`
- Check convergence: the front should stop moving as the budget grows

**Plots and their descriptions**
- `Evaluated candidates`: every candidate in (volatility, net return) space, in
  gray
- `Pareto front`: the non-dominated candidates, colored by rebalancing
  frequency
- `Comments`: budget, number of front points, and volatility range of the front

**Inputs**
- `test_year` 2023, budgets of 1,000, 3,000, and 10,000 evaluations (cached
  runs)

**Guided usage**
- Read the budget table
  - Observe the front fill in, 30, 48, then 86 points, while its hypervolume
    grows by +1.2% and +1.6% per step, far less than the gap between the two
    optimizers
- Read the comments
  - Observe no candidate of 10,000 over the cap: the cheap constraint rejects
    them inside `ask()`

**Implementation** `utils.run_optimizer(name, train_returns, budget, cost_bps,
seed)` (new)
- Loops `ask()`, decodes the candidate, computes `portfolio_losses()`, and calls
  `tell()`
- Optionally sets an upper-bound reference first with
  `ng.p.MultiobjectiveReference`
- Is cached on disk by `utils.load_or_run_fronts()` (new)
- `cell4_2_get_budget_table()` and `cell4_2_plot_candidates()` (new) build the
  panels

## Cell 4.3: NGOpt Versus RandomSearch at Equal Budget

**Goal**
- Compare the fronts of `NGOpt` and `RandomSearch` at the same budget
- Measure "better front" with the hypervolume: the area the front dominates up
  to a reference point

**Plots and their descriptions**
- `Two fronts`: the fronts of both optimizers on the same axes, each with the
  area it dominates shaded
- `Hypervolume gap`: one bar per fold, the hypervolume of `NGOpt` above that of
  `RandomSearch`, in % of the latter, with the selected fold highlighted
  - The gaps are 2-10% of the area, too small to read from two bars that start
    at 0
- `Comments`: both hypervolumes and front sizes in the selected fold, and the
  number of folds `NGOpt` wins

**Inputs**
- `test_year`: one of the 15 test years, set as a variable like the cells of
  Parts 1-2

**Guided usage**
- Step through the folds
  - Observe where the `NGOpt` front dominates the `RandomSearch` front: every
    `RandomSearch` point is dominated in 13 of 15 folds
- Find any fold where `RandomSearch` wins
  - Observe none on the cached data with seed 0 at 10,000 evaluations; at 1,000
    the 2025 fold flips on re-downloaded prices, which Part 6 follows up

**Implementation** `utils.hypervolume_2d(front, reference)`
- Sorts the front by volatility and sums the rectangles it dominates
- `cell4_3_get_hypervolume_table()` scores the cached front of each optimizer
  on every fold
- Draws both panels with `cell4_3_plot_fronts()`

## Cell 4.4: How Close to the Best Possible Front

**Goal**
- Measure how far the search stops from the best possible front, not only which
  optimizer wins
- Without trading costs and the rebalancing choice, the problem has a smooth
  solution that `scipy` finds directly: the efficient frontier
- Builds on Cell 2.2: the same solver, with a minimum return added

**Plots and their descriptions**
- `Frontier and fronts`: the analytic frontier as a black line, with the fronts
  of `NGOpt` and `RandomSearch`; every return is before costs
- `Largest gaps`: a vertical line from each optimizer's worst portfolio up to the
  frontier
- `Comments`: mean and largest gap of each optimizer, in points of yearly return

**Inputs**
- `test_year` of Cell 4.3

**Guided usage**
- Read the gap table for 2023
  - Observe a mean gap of 0.19 points for `NGOpt` against 1.31 for
    `RandomSearch`, and largest gaps of 1.10 and 1.94
- Look at the low-volatility end
  - Observe the largest gaps there: the frontier is steep, so a small excess of
    volatility costs a lot of return

**Implementation** `utils.get_efficient_frontier(train_returns, num_points,
max_weight)`
- Solves for the lowest volatility at 101 target returns, under the 40% cap
- `get_frontier_gap()` interpolates the frontier at each portfolio's volatility
- What it checks: the search over weights, one training window at a time
- What it does not check: trading costs, the rebalancing choice, and the
  results on the test years

# Part 5: Out-of-Sample Evaluation

## Cell 5.1: Pick the Highest Training-Sharpe Portfolio

**Goal**
- Apply the fixed selection rule: the front point with the highest training
  Sharpe, using the T-bill rate of the training window
- Keep the chosen weights and rebalancing frequency for the test year

**Plots and their descriptions**
- `Front by training Sharpe`: front points colored by training Sharpe, with the
  selected point starred
- `Selected weights`: bars per ETF with the 40% cap as a dashed line, and the
  chosen frequency in the title
- `Pick table`: one row per test year, with the frequency, training Sharpe, and
  weights of the pick
- `Comments`: training Sharpe, training T-bill rate, and chosen frequency, and
  the turnover of the year-start trade

**Inputs**
- `test_year`: one of the 15 test years, set as a variable like the cells of
  Parts 1-2

**Guided usage**
- Step through consecutive years
  - Observe how much the selected weights change from one year to the next:
    each change is a year-start trade in Cell 5.2

**Implementation** `utils.select_max_sharpe(front, train_returns, rf_train,
cost_bps)`
- Scores each front point with `get_train_sharpes()`: `sharpe_ratio()` on its
  simulated training returns, at its own frequency and cost
- Returns the front row with the highest score, plus `train_sharpe`
- `make_front_selector()` applies it to the cached front of each fold, and
  `get_walk_forward_returns()` holds each pick through its test year, chained
  from the previous holdings; Cells 5.2 and 5.3 reuse its `daily` returns
- Draws the panels with `cell5_1_plot_selection()`

## Cell 5.2: Test-Year Metrics Versus the Baselines

**Goal**
- Run each selected portfolio through its test year, chained from the previous
  holdings like the baselines
- Compare four metrics per year and on average:
  - Cumulative net return
  - Sharpe with the T-bill rate of the test year
  - Maximum drawdown
  - Turnover

**Plots and their descriptions**
- `Metrics table`: the four metrics of the three strategies per test year, with
  a mean row, shown with `display()`
- `Sharpe by year`: grouped bars of the three strategies per test year
- `Comments`:
  - Mean Sharpe of each strategy
  - Number of years Nevergrad beats both baselines
  - Mean turnover of each strategy

**Guided usage**
- Compare the realized turnover of the Nevergrad portfolio with its training
  estimate
  - Observe the gap: the training objective never sees the year-start switch
- Find the years Nevergrad wins and loses
  - Compare them with the rate and correlation regimes of Cells 1.2 and 2.3

- `Training against test`: mean Sharpe and turnover of each strategy on its
  training windows and on its test years

**Implementation** `utils.evaluate_out_of_sample(returns, rf_monthly,
selectors, cost_bps, num_train_years)`
- Runs each strategy through `get_walk_forward_returns()`, chained through the
  end weights: `NGOpt` from `make_front_selector()`, the baselines from
  `get_baseline_selectors()`
- Scores each test year with `cumulative_return()`, `sharpe_ratio()`,
  `max_drawdown()` (the largest fall of compounded wealth below its running
  peak, starting from 1), and the summed turnover
- Re-simulates each pick on its training slice for `train_sharpe` and
  `train_turnover`
- Draws the bars with `cell5_2_plot_sharpe_by_year(metrics)`

## Cell 5.3: Cumulative Net Return Over 2011-2025

**Goal**
- Show the whole out-of-sample record of the three strategies as one curve each
- See the drawdowns behind the averages of Cell 5.2
- Teach the compound annual growth rate (CAGR): the steady yearly return that
  gives the same final wealth, below the mean of the yearly returns by about
  half their variance

**Plots and their descriptions**
- `Cumulative net return`: one line per strategy, on a log scale, with the
  final wealth and CAGR in the legend
- `Drawdown`: the fall below the previous peak of each strategy over time, with
  a dot at the worst
- `Path table`: total return, CAGR, mean yearly return, and the depth, peak,
  trough, and recovery dates of the worst drawdown, per strategy
- `Comments`: total return, worst drawdown, and its dates for each strategy

**Inputs**
- `oos_daily` of Cell 5.2

**Guided usage**
- Look at 2022
  - Compare the depth of the drawdown of the three strategies, and how long
    each took to recover
- Compare the final values
  - Check whether the strategy with the best mean Sharpe also ends highest
- Compare the CAGR with the mean yearly return of each strategy

**Implementation** `utils.compound_annual_growth_rate(net)`
- Takes the root of the compounded wealth for the number of years, `len(net)`
  / 252
- `cell5_3_plot_cumulative_returns()` compounds the chained daily net returns
  of each strategy and draws `drawdown()` below
- `cell5_3_get_path_table()` finds the worst trough, the peak before it, and
  the first day back at that peak

## Cell 5.4: Passive Benchmarks That Never Trade

**Goal**
- Compare `NGOpt` with 100% SPY and 60/40 SPY/IEF, both bought on the first
  test day and never traded again (M5-4, stretch: nothing later depends on it)
- Answer whether the optimizer beats doing nothing, which equal weight and min
  variance cannot, since they trade every month

**Plots and their descriptions**
- `Growth of $1` and `Drawdown`: as in Cell 5.3, for `NGOpt` and both
  benchmarks
- `Path table`: as in Cell 5.3
- `Yearly means`: mean cumulative return, Sharpe, maximum drawdown, and
  turnover over the 15 test years
- `Comments`: the number of years `NGOpt` has the highest Sharpe of the three,
  and the scores of the 60/40 mix reset to its weights each January 1

**Inputs**
- `oos_daily`, `metrics`, and `test_metrics` of Cell 5.2

**Guided usage**
- Compare the final values, the Sharpe ratios, and the drawdowns
- State the caveats:
  - Hindsight: SPY led 2011-2025 but ranked 8th of 9 on the first training
    window
  - The 40% cap rules out both benchmarks
  - Both are conventional defaults, fixed before any result
- Mention the 60/40 reset each January 1, which beats `NGOpt` on all three
  path metrics

**Implementation** `utils.get_passive_selectors()`
- Picks with the `"never"` frequency of `get_rebalance_days()`, so the chained
  test years form one buy-and-hold
- Reuses `evaluate_out_of_sample()` and the Cell 5.3 helpers
- `cell5_4_get_annual_reset()` scores the 60/40 selector with `"annual"` in
  place of `"never"`

# Part 6: Robustness Across Seeds and Costs

## Cell 6.1: Seeds Versus Cost Levels

**Goal**
- Repeat the whole pipeline for 5 seeds and costs of 0, 10, and 25 basis
  points, for `NGOpt` and `RandomSearch`
- Separate optimizer noise (the spread across seeds, which all see the same
  test years) from cost sensitivity (the slope across costs)
- Average twice: over the 15 test years of each run, then over the seeds

**Plots and their descriptions**
- `Robustness table`: mean ± standard deviation across seeds of the mean
  out-of-sample Sharpe, per cost; the baselines have no seed
- `Sharpe versus cost`: each optimizer as mean ± standard deviation error bars
  with a dot per seed, and both baselines as dashed lines, re-run at each cost
- `Turnover`: the mean turnover a year, per cost
- `Front comparison`: per cost and seed, the folds where the `NGOpt` front has
  the larger hypervolume, as in Cell 4.3
- `Comments`: per cost, the lead over the best baseline in seed standard
  deviations, and the same lead year by year with its standard error over the
  test years

**Guided usage**
- Compare the size of the error bars with the gap to the baselines
  - Observe the lead over min variance, 0.22 at each cost, at 9 to 16 seed
    standard deviations, with every seed above both baselines: not a lucky
    seed
  - Observe the 0.969 of Cell 5.2 as the lowest of the five seeds at 10 basis
    points
- Compare `RandomSearch`
  - Observe it below `NGOpt` with the same seed for every seed and cost, with
    about twice the spread, and its fronts smaller in 223 of 225 comparisons
- Compare the slopes from 0 to 25 basis points
  - Observe the baselines and `NGOpt` lose about 0.01 and `RandomSearch`
    about 0.02: both drops of the optimizers are below the noise of comparing
    two 5-seed means (0.014 and 0.025), and the turnover of `NGOpt` stays
    between 0.54 and 0.59 a year
- Compare the lead with the noise of the test years
  - Observe a standard error of 0.21 across the 15 test years, with `NGOpt`
    ahead in only 9: the sweep rules out a lucky seed, not lucky years

**Implementation** `utils.run_robustness_sweep(returns, rf_monthly, seeds,
costs)`
- Fills the cache first with `utils.fill_fronts_cache()`: every missing run of
  each optimizer, seed, cost, and fold, in parallel processes
- For each cost, runs the baselines once, then `NGOpt` and `RandomSearch` for
  each seed, through `make_front_selector()` and `evaluate_out_of_sample()`:
  the same cost for the search, the selection, and the test years
- Changes only the seed and the cost; returns one row per cost, seed,
  strategy, and test year, with the metrics of Part 5 (the baselines have no
  seed)
- `cell6_1_get_robustness_table()` averages each run over its test years, then
  across seeds; `cell6_1_get_paired_lead()` compares two strategies year by
  year after averaging the seeds; `cell6_1_get_hypervolume_wins()` repeats
  Cell 4.3 for each cost and seed; `cell6_1_plot_sharpe_vs_cost()` draws the
  error bars

## Cell 6.2: Weight Sensitivity of One Pick

**Goal**
- Look closely at the 2023 pick (seed 0, 10 basis points) in three ways (M6-3,
  stretch: nothing later depends on it):
  - Nudge one weight at a time by 5 points and rescale the others
  - Measure the slopes of the losses and of the training Sharpe with finite
    differences
  - Score 500 random variants of all the weights on the training window and
    the test year
- Explain the spread across seeds of Cell 6.1

**Plots and their descriptions**
- `Nudges and slopes`: per ETF, the change in volatility and net return from a
  5-point nudge up and down, and the slope of the training Sharpe
- `Nudge table` and `Slope table`: the numbers behind the panels
- `Random variants`: training against test Sharpe of 500 variants and the
  picks of all seeds, on equal scales (left) and with the training axis zoomed
  in (right)
- `Comments`: the nudges that improve both losses, and the spreads of the
  variants

**Inputs**
- `test_year`, with `cost_bps` of Cell 5.1 and `seeds` of Cell 6.1

**Guided usage**
- Read the nudges
  - Observe SPY and DBC raise both the volatility and the net return, GLD and
    the bonds lower both, and EFA, EEM, and VNQ add risk while losing return
  - Observe the only nudges that improve both losses: removing the last crumbs
    of EFA, EEM, and VNQ, by at most 0.0045 points, since the softmax never
    reaches 0
- Read the slopes
  - Observe the held SPY (+0.029) and DBC (-0.053) differ: the pick is near,
    not at, the best training Sharpe; GLD's slope is positive at the cap
- Read the random variants
  - Observe a vertical band: a training Sharpe std of 0.006 against a test
    Sharpe std of 0.140, with the picks of the other seeds inside it
  - Observe, zoomed in, the pick at the bottom of the near-ties: 74% of the
    variants within 0.003 of its training Sharpe did better in 2023

**Implementation** `utils.get_weight_sensitivity(train_returns, weights,
rebal_freq)`
- `perturb_weight()` nudges one weight, floors it at 0, and rescales; each
  nudge is scored with `portfolio_losses()`
- `get_weight_gradients()` takes central differences with a step of 1e-5, or
  forward differences for weights below the step
- `get_weight_monte_carlo()` adds normal noise to the softmax scores,
  `log(weights)`; `score_train_test()` scores each variant from its target
- Draws with `cell6_2_plot_weight_sensitivity()` and
  `cell6_2_plot_monte_carlo()`

# Part 7: Bonus Objectives and Comparison

## Cell 7.1: CVaR Instead of Volatility

**Goal**
- Replace volatility with the 95% CVaR: the average loss on the worst 5% of
  days, kept daily, with a reference point of 0.06 a day
- Check whether optimizing tail risk changes the fronts, the picks, and the
  test years (M7-1, bonus: nothing earlier depends on it)
- Rerun `NGOpt` and `RandomSearch` with seed 0, 10 basis points, and 10,000
  evaluations, and pick three ways per fold: the volatility front by Sharpe
  (Part 5), the CVaR front by Sharpe, and the CVaR front by return per unit
  of CVaR

**Plots and their descriptions**
- `Fronts`: both fronts of the 2023 fold, each point scored by both risks, by
  volatility and by CVaR
- `Weights`: the three picks of 2023, side by side, and as a table
- `Out-of-sample table`: the means over the 15 test years of the Sharpe, the
  test-year CVaR, the yearly max drawdown, and the final wealth, against the
  baselines
- `Comments`: each front against the other by its own risk, the mean weights
  of the picks, what each ETF does on SPY's worst days, the lead of the
  CVaR-ratio pick, and `RandomSearch`'s picks

**Inputs**
- `test_year`, with `cost_bps` of Cell 5.1 and `names` of Cell 6.1

**Guided usage**
- Read the fronts
  - Observe them on top of each other by either risk: each front is larger by
    its own risk in only 8 (volatility) and 7 (CVaR) of 15 folds
- Read the weights and the comments
  - Observe the CVaR picks move from corporate bonds (LQD, 15.1% to 11.4%) and
    commodities (DBC, 5.0% to 3.5%) to government bonds (IEF, 25.6% to 28.5%),
    with about as much in bonds overall
  - Observe why: on SPY's worst 5% of days, TLT gained 0.89% and IEF 0.42%,
    while LQD lost 0.15% and DBC 1.41%
- Read the out-of-sample table
  - Observe the test-year CVaR unchanged at 1.1% a day, and the CVaR-ratio
    pick's Sharpe lead of +0.045 at 1.5 standard errors, about half of it from
    2023: too small to tell from noise
  - Observe `RandomSearch` pick the same portfolio from both fronts in 15 of
    15 folds: its candidates ignore the losses

**Implementation** `utils.cvar(returns, alpha=0.95)` (new)
- Averages the returns at or below the 5% quantile, found with
  `numpy.quantile`, with the sign flipped
- `portfolio_losses(..., objective="cvar")` computes it from the simulated net
  daily returns; `OBJECTIVE_COLUMNS` and `OBJECTIVE_REFERENCES` name the
  losses and hold the reference point of each objective, and the cache names
  of the volatility runs stay unchanged
- `select_max_sharpe(..., ratio=cvar_ratio)` picks by return per unit of CVaR
- `cell7_1_compare_folds()`, `cell7_1_get_summary()`, and
  `cell7_1_plot_fronts()` build the panels

## Cell 7.2: Maximum Drawdown as a Third Objective

**Goal**
- Add the maximum drawdown as a third loss, so the front becomes a surface in
  three dimensions (M7-2, bonus: nothing earlier depends on it)
- See how selecting one point changes with three objectives: the Sharpe rule
  of Part 5, and the Calmar ratio, return above the T-bill rate per unit of
  drawdown depth
- Rerun `NGOpt` and `RandomSearch` with seed 0, 10 basis points, and 10,000
  evaluations: 30 runs take about 37 minutes in 15 processes

**Plots and their descriptions**
- `Projections`: the 2023 three-loss front from three sides, each colored by
  the third loss, with the three picks
- `Picks table` and `Out-of-sample table`: the 2023 picks, and the means over
  the 15 test years with the worst drawdown of the whole path
- `Comments`: the two ends of the front, front sizes and volumes, the training
  drawdown of the picks, and the Calmar pick's lead

**Inputs**
- `test_year`, with `cost_bps` of Cell 5.1 and `names` of Cell 6.1

**Guided usage**
- Read the projections
  - Observe the drawdown against the volatility as a U: the lowest-volatility
    portfolio (67% bonds) fell 16.3% by 2022-10-20, more than the
    shallowest-drawdown one (14.7%, 2020-03-18)
- Compare the number of front points with two and three losses
  - Observe the median `NGOpt` front grow from 122 to 204 points, and its
    volume beat `RandomSearch`'s in 15 of 15 folds
- Read the out-of-sample table
  - Observe the Calmar pick's shallower training drawdowns (9.8% against
    11.2%), worst path drawdown (-19.1% against -21.9%), and barely different
    yearly drawdowns, with a mean Sharpe of 0.874 against 0.969, mostly from
    2014

**Implementation** `utils.portfolio_losses(..., objective="drawdown")` (new
option)
- Appends the depth of `max_drawdown()` of the simulated training returns to
  the losses, with a reference of 0.80
- `hypervolume()` (new) measures fronts of any number of losses;
  `calmar_ratio()` (new) scores the picks
- `cell7_2_compare_folds()`, `cell7_2_get_summary()`, and
  `cell7_2_plot_projections()` build the panels

## Cell 7.3: Nevergrad, Optuna, and Ax for Hyperparameter Search

**Goal**
- Compare the three tools from a hyperparameter-search point of view, as the
  spec requires

**Plots and their descriptions**
- `Comparison table`: a markdown table with one column per tool and rows for:
  - Search-space definition
  - Constraints
  - Multi-objective output
  - Algorithms
  - The `ask`/`tell` interface
  - The cost per suggestion
- No code cell: the table is the content

**Guided usage**
- Match each row of the table to the cell of this notebook where it appeared
  - E.g., the `ng.p.Dict` of Cell 4.1 against Optuna's `trial.suggest_*()`
    calls and Ax's parameter configs

**Implementation** References only
- `tutorials/Ax_Multi_Objective_Optimization/README.md`
- The Fall2025 Optuna project in `class_project/msml610/Fall2025/projects/`:
  - `UmdTask60_Fall2025_Optuna_Customer_Segmentation_Using_Clustering/README.md`
- The Optuna rows are checked against Optuna 5.1

# Summary: What the Results Show

- Final markdown cell with standalone takeaways:
  - `NGOpt` finds better fronts than `RandomSearch` at an equal budget, with
    two and three losses
  - Its picks beat both baselines out of sample, across seeds and costs, but
    by about one standard error of the test years
  - Passive portfolios that the cap rules out ended with more wealth, with
    hindsight
  - The bonuses change little out of sample
