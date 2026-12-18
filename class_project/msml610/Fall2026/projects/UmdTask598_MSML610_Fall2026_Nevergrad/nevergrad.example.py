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
# # Nevergrad: Cost-Aware Multi-Objective Portfolio Allocation
#
# - This notebook uses the multi-objective `ask`/`tell` loop of Nevergrad to
#   choose weights and a rebalancing frequency for nine ETFs, then tests the
#   chosen portfolios on years the optimizer never saw
# - The pedagogical arc:
#   - Data and walk-forward folds
#   - Baselines to beat: equal weight and minimum variance
#   - Cost-aware objectives and the 40% cap
#   - Pareto fronts with `NGOpt` and `RandomSearch`
#   - Out-of-sample evaluation against the baselines
#   - Robustness across seeds and cost levels
#   - Bonus objectives, and the comparison with Optuna and Ax

# %%
# !pip install -q nevergrad==1.0.12 scipy==1.18.1 yfinance==1.7.0

import nevergrad

print("nevergrad version: ", nevergrad.__version__)
import scipy

print("scipy version: ", scipy.__version__)
import yfinance

print("yfinance version: ", yfinance.__version__)

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import numpy as np
import pandas as pd

# %%
import helpers.hintrospection as hintros
import helpers.hio as hio
import helpers.hnotebook as hnotebook

import nevergrad_utils as utils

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
# # Part 1: Data and Walk-Forward Folds

# %% [markdown]
# ## Cell 1.1: Load Returns From the Checksummed Cache
#
# **Goal**
# - Load the daily simple returns of the nine ETFs, from 2006-02-07 to
#   2025-12-31
# - Show why every result loads from a cache: Yahoo restates adjusted prices, so
#   a new download never reproduces the cached file

# %% [markdown]
# **Description**
# - Inputs
#   - `data_source`: `"etf"` for the nine ETFs, or `"french"` for the Ken French
#     fallback if Yahoo blocks requests
#
# - Panels
#   - `Returns table`: first rows of the returns, one column per ETF
#   - `Comments`:
#     - Shape, first date, and last date
#     - Fetch date and checksum prefix, from `data_provenance.json`
#     - Largest absolute daily return, with its ETF and date

# %%
# Load the cached daily returns of the nine ETFs.

data_source = "etf"
returns = utils.load_returns(data_source = data_source)

provenance = hio.from_json(utils.PROVENANCE_PATH if data_source == "etf"
                           else utils.FRENCH_PROVENANCE_PATH)

stacked = returns.abs().stack()
lm_date, lm_ticker = stacked.idxmax()

print(f"Shape {returns.shape}, from {returns.index[0].date()} to {returns.index[-1].date()}.")
print(f"Fetched {provenance['fetch_date']}, checksum {provenance['sha256'][:12]}")
print(f"Largest move: {lm_ticker} {returns.loc[lm_date, lm_ticker]:+.1%} on {lm_date.date()}")

display(returns.head())

# %% [markdown]
# **Guided usage**
# - Compare the first date with the launch of DBC in February 2006
#   - Observe that the data starts on 2006-02-07: the days before the first DBC
#     price were dropped, so every ETF has a return on every day
# - Read the largest daily move
#   - Observe EEM +22.8% on 2008-10-13: a real crisis move, below the 25% limit
#     that `check_returns()` enforces

# %% [markdown]
# **Implementation** `utils.load_returns(data_source)`
# - Reads `data/etf_prices.csv` with `load_data()`, which rejects a file whose
#   SHA-256 does not match `data_provenance.json`
# - Converts prices to simple returns with `compute_returns()`
# - Validates them with `check_returns()`: no missing values, dates in order, and
#   no daily move above 25%

# %%
hintros.print_obj_info(utils.load_returns)

# %% [markdown]
# ## Cell 1.2: Risk, Return, and Correlation per ETF
#
# **Goal**
# - Place each ETF on the risk-return trade-off that the optimizer searches:
#   annualized return against annualized volatility
# - See that correlations change over time, so diversification is not
#   guaranteed

# %% [markdown]
# **Description**
# - Inputs
#   - `period`: `"all"` for 2006-2025, or one calendar year, e.g., `2008` or
#     `2022`
#
# - Panels
#   - `Risk-return table`: annualized return and volatility of each ETF over
#     `period`
#   - `Correlation matrix`: 9 x 9 correlations of daily returns over `period`
#   - `Comments`: return and volatility of SPY and IEF, and their correlation

# %%
# Compare the annualized return and volatility of each ETF, and their
# correlations.

period = "all"

if period == "all":
    period_returns = returns
else:
    period_returns = returns[returns.index.year == period]

risk_return = pd.DataFrame({
    "ann_return": period_returns.apply(utils.annualized_return),
    "ann_vol": period_returns.apply(utils.annualized_volatility)
})
corr = period_returns.corr()

display(risk_return.round(3))
display(corr.round(2))
for ticker in ["SPY", "IEF"]:
    print(f"{ticker}: return {risk_return.loc[ticker, 'ann_return']:.1%}, "
          f"volatility {risk_return.loc[ticker, 'ann_vol']:.1%}")

print(f"SPY-IEF correlation ({period}): {corr.loc['SPY', 'IEF']:+.2f}")

# %% [markdown]
# **Guided usage**
# - Set `period` to `"all"`
#   - Observe SPY at 12.2% return and 19.4% volatility, against IEF at 3.6% and
#     6.9%: no ETF wins on both objectives
# - Set `period` to `2008`, then `2022`
#   - Observe the SPY-IEF correlation move from -0.47 to +0.19: in 2022 stocks
#     and bonds fell together, so diversification failed

# %% [markdown]
# **Implementation** `utils.annualized_return(returns)`,
# `utils.annualized_volatility(returns)`
# - Scales the mean daily return by 252 trading days
# - Scales the sample standard deviation of daily returns by $\sqrt{252}$, which
#   assumes the daily returns are uncorrelated
# - Leaves the correlations to `pandas.DataFrame.corr()`

# %%
hintros.print_obj_info(utils.annualized_return)
hintros.print_obj_info(utils.annualized_volatility)

# %% [markdown]
# ## Cell 1.3: Walk-Forward Folds Without Look-Ahead
#
# **Goal**
# - Split the data into 15 folds: 5 training years, then the next test year,
#   rolled forward one year at a time
# - Builds on Cell 1.1: every estimate later in the notebook sees only the
#   training slice of its fold

# %% [markdown]
# **Description**
# - Inputs
#   - `returns`: the daily returns of Cell 1.1
#
# - Panels
#   - `Fold table`: start, end, and number of days of each training and test
#     slice, one row per test year
#   - `Comments`: number of folds, and number of days in the first training
#     window

# %%
# Build the walk-forward folds and show their boundaries.

fold_table = utils.get_fold_table(returns)

first = fold_table.iloc[0]
print(f"{len(fold_table)} folds, test years {fold_table.index[0]} to {fold_table.index[-1]}.")
print(f"First training window: {first['train_start']} to {first['train_end']}, "
      f"{first['train_days']:,} days.")

display(fold_table)

# %% [markdown]
# **Guided usage**
# - Follow one test year down the table
#   - Observe that it becomes the last training year of the next fold, never the
#     other way around
# - Look at the fold of 2011
#   - Observe a training window from 2006-02-07 with 1,235 days: about 4.9 years
#     instead of 5

# %% [markdown]
# **Implementation** `utils.get_fold_table(returns, num_train_years=5)`
# - Finds the test years with `get_test_years()`: every year after the first 5
# - Cuts each fold with `split_fold()`, which fails unless the training data ends
#   before the test year starts
# - Records the first date, last date, and number of days of each slice

# %%
hintros.print_obj_info(utils.get_fold_table)

# %% [markdown]
# # Part 2: Baselines to Beat

# %% [markdown]
# ## Cell 2.1: Drift, Rebalancing, and Turnover
#
# **Goal**
# - Show how a fixed-weight portfolio is held through a year:
#   - Weights drift as prices move
#   - Rebalancing trades them back to target
#   - Each trade pays `cost_bps` per unit of turnover
# - Explain why a simulation replaces `returns @ w`, which hides the daily trades
#   needed to hold fixed weights

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year`: the year to simulate, 2011-2025
#   - `cost_bps`: cost per unit of turnover, 0-50 basis points
#
# - Panels
#   - `Turnover table`: one row per rebalancing frequency (monthly, quarterly,
#     annual), with the total turnover and the net return of the equal-weight
#     portfolio in `test_year`
#   - `Comments`: `test_year` and `cost_bps`

# %%
# Hold the equal-weight portfolio through one year at each rebalancing frequency.

test_year = 2023
cost_bps = 10.0

_, test = utils.split_fold(returns, test_year)
weights = utils.equal_weights(test.shape[1])

rows = []
for rebal_freq in ["monthly", "quarterly", "annual"]:
    net, turnover, _ = utils.simulate_portfolio(test,
                                                weights,
                                                rebal_freq = rebal_freq,
                                                cost_bps = cost_bps)
    
    rows.append({"rebal_freq": rebal_freq,
                 "turnover": turnover.sum(),
                 "net_return": (1 + net).prod() - 1})
turnover_table = pd.DataFrame(rows).set_index("rebal_freq")

print(f"Equal weight in {test_year}, at {cost_bps:g} bps per unit of turnover.")
display(turnover_table.round(4))

# %% [markdown]
# **Guided usage**
# - Set `test_year` to `2023`
#   - Observe a turnover of 0.214 when monthly, 0.093 when quarterly, and 0.000
#     when annual: a single year starts at its target, so annual never trades
#     here; in the chained table of Cell 2.3 it pays the year-start trade
# - Raise `cost_bps` from 10 to 50
#   - Observe the net return of each row fall by about 0.004 times its turnover,
#     and the annual row not move

# %% [markdown]
# **Implementation** `utils.simulate_portfolio(returns, target_weights,
# rebal_freq, cost_bps, initial_weights)`
# - Flags the first trading day of each month, quarter, or year with
#   `get_rebalance_days()`
# - On each flagged day, measures the turnover $\sum_i |w_i^{target} - w_i|$
#   with `compute_turnover()`, then resets the weights to target
# - Earns the day's gross return $w \cdot r$, minus `cost_bps` / 10,000 times the
#   turnover
# - Lets the weights drift: $w \leftarrow w (1 + r) / (1 + w \cdot r)$

# %%
hintros.print_obj_info(utils.simulate_portfolio)

# %% [markdown]
# ## Cell 2.2: Why Minimum Variance Needs a Solver
#
# **Goal**
# - Show that the closed form $w \propto \Sigma^{-1} \mathbf{1}$ goes short in
#   every fold, so the long-only portfolio needs a numerical solver
# - Show that clipping the shorts to 0 is not the long-only optimum
# - Builds on Cell 1.2: the closed form hedges ETFs that move together

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year`: the fold whose weights are compared, 2011-2025
#
# - Panels
#   - `Weights by method`: closed-form, clipped, solver, and equal weights of each
#     ETF in the fold of `test_year`; negative weights are shorts
#   - `Method table`: one row per fold, with the number of closed-form shorts,
#     the training volatility of clipping and of the solver, and the largest
#     weight of the solver
#   - `Comments`: the row of `test_year` in the method table

# %%
# Compare the closed form, clipping, and the solver on the training slices.

test_year = 2023

train, _ = utils.split_fold(returns, test_year)
closed = utils.closed_form_min_variance_weights(train)

weights_by_method = pd.DataFrame({
    "closed_form": closed,
    "clipped": utils.clip_and_renormalize(closed),
    "solver": utils.min_variance_weights(train),
    "equal": utils.equal_weights(train.shape[1]),
}, index = train.columns)
method_table = utils.cell2_2_get_min_variance_table(returns)

display(weights_by_method.round(3))
display(method_table.round(4))
row = method_table.loc[test_year]

print(f"{test_year}: {row['num_shorts']} closed-form shorts, lowest {row['min_closed_weight']:+.2f}.")
print(f"Training volatility: clipped {row['clip_vol']:.2%}, solver {row['solver_vol']:.2%}.")
print(f"Largest solver weight: {row['top_asset']} at {row['top_weight']:.0%}.")

# %% [markdown]
# **Guided usage**
# - Set `test_year` to `2023`
#   - Observe the closed form short 4 ETFs, mostly TLT at -0.44 against IEF at
#     +1.41: a hedge between two Treasury funds that move together
#   - Observe clipping reach 6.16% training volatility, against 5.76% for the
#     solver
# - Scan the `solver_vol` and `clip_vol` columns
#   - Observe the solver never above clipping: the function asserts it, since
#     only a solver that stopped early could lose
# - Scan the `top_weight` column
#   - Observe IEF at 61-82% in every fold, above the 40% cap of Part 3: the
#     baseline is deliberately left uncapped, as the spec defines it, and
#     `utils.min_variance_weights(train, max_weight=0.4)` gives a capped version

# %% [markdown]
# **Implementation** `utils.cell2_2_get_min_variance_table(returns,
# num_train_years=5)`
# - Solves the closed form with `closed_form_min_variance_weights()`:
#   `numpy.linalg.solve` on the annualized training covariance
# - Clips and renormalizes it with `clip_and_renormalize()`
# - Solves the long-only problem with `min_variance_weights()`: SLSQP on the
#   annualized covariance, with analytic gradients and `ftol=1e-12`
# - Compares the training volatilities with `annualized_volatility()`

# %%
hintros.print_obj_info(utils.cell2_2_get_min_variance_table)

# %% [markdown]
# ## Cell 2.3: The Walk-Forward Baseline Table
#
# **Goal**
# - Score both baselines on every test year:
#   - Sharpe ratio with the T-bill rate of the test year
#   - Turnover, including the year-start trade from the previous holdings
# - Fix the numbers that the Nevergrad portfolio must beat in Part 5

# %% [markdown]
# **Description**
# - Inputs
#   - `cost_bps`: cost per unit of turnover: 0, 10, or 25 basis points
#   - `rebal_freq`: rebalancing frequency of both baselines, monthly by default
#
# - Panels
#   - `Baseline table`: one row per test year, with the T-bill rate (`rf`) and
#     the Sharpe ratio and turnover of equal weight (`ew_`) and min variance
#     (`mv_`)
#   - `Comments`: mean of each column, and number of years min variance beats
#     equal weight

# %%
# Score both baselines on every test year.

cost_bps = 10.0
rebal_freq = "monthly"

rf_monthly = utils.load_risk_free_rate()
baseline_table = utils.get_baseline_table(returns,
                                          rf_monthly,
                                          rebal_freq = rebal_freq,
                                          cost_bps = cost_bps)

display(baseline_table.round(3))
print("Column means:")
display(baseline_table.mean().round(3))
mv_wins = (baseline_table["mv_sharpe"] > baseline_table["ew_sharpe"]).sum()
print(f"Min variance beats equal weight in {mv_wins} of {len(baseline_table)} years.")

# %% [markdown]
# **Guided usage**
# - Read the means at 10 basis points
#   - Observe a mean Sharpe of 0.77 for min variance against 0.69 for equal
#     weight, but min variance wins only 7 of the 15 years
# - Look at 2022
#   - Observe both Sharpe ratios negative (-1.20 and -1.59): stocks and bonds
#     fell together, as the +0.19 correlation of Cell 1.2 showed
# - Look at 2023 and 2024
#   - Observe min variance near 0, then -0.60, while T-bills paid 4.83% and
#     5.13%: a bond-heavy portfolio earned less than a riskless loan, and the
#     2023 training window averaged only 1.15%, which is why each test year uses
#     its own rate
# - Compare the turnover columns
#   - Observe equal weight trading more in total (0.28 against 0.22 a year): its
#     volatile ETFs drift and need monthly corrections, while the IEF-heavy min
#     variance portfolio barely drifts
# - Move `cost_bps` from 0 to 25
#   - Observe both mean Sharpe ratios fall by about 0.01: at these costs the
#     year-to-year swings dominate

# %% [markdown]
# **Implementation** `utils.get_baseline_table(returns, rf_monthly, rebal_freq,
# cost_bps, num_train_years)`
# - Fits equal weights and `min_variance_weights()` on each training slice
# - Simulates the test year with `simulate_portfolio()`, starting from the
#   holdings that the same baseline ended the previous year with
# - Scores it with `sharpe_ratio()`, using `annualized_risk_free_rate()` of the
#   T-bills of the test year
# - Sums the daily turnover over the test year

# %%
hintros.print_obj_info(utils.get_baseline_table)

# %% [markdown]
# # Part 3: Cost-Aware Objectives and the 40% Cap

# %% [markdown]
# ## Cell 3.1: Map Any Vector to Long-Only Weights
#
# **Goal**
# - Show how the optimizer can search over unconstrained real numbers, while a
#   portfolio needs weights that are >= 0 and sum to 1 (long-only, fully
#   invested)
# - The softmax maps any vector `x` to such weights: $w_i = e^{x_i} / \sum_j
#   e^{x_j}$
# - Note the caveat: the softmax can bring a weight close to 0, never to 0

# %% [markdown]
# **Description**
# - Inputs
#   - `raw_vector`: one random real number per ETF, with seed 0
#   - `scales`: the factors that multiply it, from 0 (flat) to 3 (sharp)
#
# - Panels
#   - `Raw vector`: bars of the 9 unconstrained values
#   - `Weights`: the softmax weights at each scale, with the 40% cap as a
#     dashed line
#   - `Weights table`: the numbers behind the bars, and the sum of each column

# %%
# Map one random vector to weights at three scales.

tickers = list(returns.columns)
raw_vector = np.random.default_rng(0).normal(size = len(tickers))
scales = [0.0, 1.0, 3.0]
softmax_table = pd.DataFrame({f"scale {scale:g}": utils.to_weights(scale * raw_vector) for scale in scales},
                             index = tickers)

utils.cell3_1_plot_softmax(raw_vector, scales, tickers)
display(softmax_table.round(4))
print("Sums: " + ", ".join(f"{column} {total:.6f}" for column, total in softmax_table.sum().items()) + ".")

# %% [markdown]
# **Guided usage**
# - Read the `scale 0` column
#   - Observe 11.11% for every ETF: with all values equal, the softmax gives
#     equal weights, whatever the vector
# - Read the `scale 3` column
#   - Observe GLD, the largest raw value, take 61.9%, above the 40% cap, while
#     DBC, the smallest, keeps 0.15%: small, never 0
# - Read the sums
#   - Observe 1.000000 at every scale: any vector the optimizer proposes is a
#     valid long-only portfolio, so the search needs no other bounds
#   - The cap is the one rule the softmax does not enforce: Cell 3.3 adds it

# %% [markdown]
# **Implementation** `utils.to_weights(x)`
# - Subtracts the largest value before taking the exponential: the weights do
#   not change, and large values do not overflow
# - Divides by the sum, so the weights add up to 1

# %%
hintros.print_obj_info(utils.to_weights)

# %% [markdown]
# ## Cell 3.2: Two Losses: Volatility and Net Return
#
# **Goal**
# - Compute the two losses of a portfolio on a training window, `[volatility,
#   -net_return]`, both minimized: low risk and high return after costs pull
#   against each other
# - Builds on Cell 2.1: the cost comes from the turnover of the same
#   simulator

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year`: its training window holds the 5 years before it
#   - Three portfolios, rebalanced monthly: equal weight, min variance of Cell
#     2.2, and 60% SPY / 40% IEF
#   - Two costs: `cost_bps` of Cell 2.1, and 50 basis points
#
# - Panels
#   - `Loss table`: per portfolio and cost, the two losses, the gross return
#     before costs, and the turnover a year

# %%
# Score three portfolios with the two losses on one training window.

test_year = 2023

train, _ = utils.split_fold(returns, test_year)
portfolios = {
    "equal weight": utils.equal_weights(len(tickers)),
    "min variance": utils.min_variance_weights(train),
    "60/40 SPY/IEF": np.array([{"SPY": 0.6, "IEF": 0.4}.get(ticker, 0.0) for ticker in tickers]),
}
loss_table = utils.cell3_2_get_loss_table(train, portfolios, [cost_bps, 50.0])

print(f"Training window {train.index[0].date()} to {train.index[-1].date()}, rebalanced monthly.")
display(loss_table.round(4))

# %% [markdown]
# **Guided usage**
# - Compare equal weight with min variance
#   - Observe the volatility loss fall from 0.1106 to 0.0576, and the return
#     loss rise from -0.0394 to -0.0134: lower risk for a lower return, the
#     trade-off of Cell 1.2 as two numbers
# - Compare 60/40 with equal weight
#   - Observe more risk (0.1270) and more return (6.44% after costs): no
#     portfolio here is best on both losses, so there is no single best
#     portfolio, only a front
# - Raise the cost from 10 to 50 basis points
#   - Observe the volatility loss unchanged: costs never change the risk
#   - Observe the return loss rise by 0.004 times the turnover, e.g., from
#     -0.0394 to -0.0382 for equal weight, which trades 0.31 of the portfolio a
#     year: the net return is the gross return minus the cost times the
#     turnover, exactly

# %% [markdown]
# **Implementation** `utils.portfolio_losses(weights, rebal_freq,
# train_returns, cost_bps)`
# - Computes the volatility as $\sqrt{w^T \Sigma w} \cdot \sqrt{252}$, from the
#   daily covariance $\Sigma$ of the training window
# - Computes the net return as the yearly mean of the net daily returns of
#   `simulate_portfolio()`, at the portfolio's own frequency and cost
# - Returns `[volatility, -net_return]`: Nevergrad minimizes every loss, so the
#   return enters with its sign flipped
# - `cell3_2_get_loss_table()` scores each portfolio at each cost, and adds
#   the gross return and turnover of the same path without costs

# %%
hintros.print_obj_info(utils.portfolio_losses)

# %% [markdown]
# ## Cell 3.3: The 40% Cap as a Cheap Constraint
#
# **Goal**
# - Express the cap the way Nevergrad expects: a function of a candidate that
#   returns a number `>= 0` when the constraint holds
# - See which portfolios the cap rejects

# %% [markdown]
# **Description**
# - Inputs
#   - The three softmax vectors of Cell 3.1, 60/40 SPY/IEF of Cell 3.2, and
#     the min variance portfolio of each fold, from the table of Cell 2.2
#
# - Panels
#   - `Cap table`: the room under the cap, `0.40 - max(weights)`, of each
#     portfolio: negative means rejected

# %%
# Measure the room under the 40% cap: >= 0 means allowed.

min_variance_table = utils.cell2_2_get_min_variance_table(returns)
cap_table = utils.cell3_3_get_cap_table({f"softmax, scale {scale:g}": scale * raw_vector for scale in scales},
                                        {"60/40 SPY/IEF": portfolios["60/40 SPY/IEF"]},
                                        min_variance_table)

display(cap_table.round(3))
print(f"Rejected: {(cap_table['room_under_cap'] < 0).sum()} of {len(cap_table)}. Min variance puts "
      f"{min_variance_table['top_weight'].min():.1%} to {min_variance_table['top_weight'].max():.1%} in one ETF.")

# %% [markdown]
# **Guided usage**
# - Read the softmax rows
#   - Observe +0.289 at scale 0, where every weight is 1/9, and -0.219 at scale
#     3, where GLD holds 61.9%: the cap rejects the sharp vector
# - Read the min variance rows
#   - Observe a negative room in every fold: IEF takes 61-82% of the
#     lowest-risk portfolio, which is why the min variance baseline was left
#     uncapped in Part 2; under the cap it would be a different portfolio
#   - Observe 60/40 rejected too, by its 60% of SPY
# - The cap is checked before a candidate is scored: Cell 4.2 shows that none
#   of 10,000 evaluated candidates breaks it

# %% [markdown]
# **Implementation** `utils.cap_constraint(value)`
# - Decodes the weights with `to_weights()` and returns `0.40 - max(weights)`
# - Nevergrad's `register_cheap_constraint()` treats a float `>= 0` as
#   satisfied, so the room under the cap is the natural value to return
# - Is registered on the search space of Cell 4.1; "cheap" means it runs
#   before the losses, so a rejected candidate costs no simulation

# %%
hintros.print_obj_info(utils.cap_constraint)

# %% [markdown]
# # Part 4: Pareto Fronts With Nevergrad

# %% [markdown]
# ## Cell 4.1: Search Space Over Weights and Rebalancing
#
# **Goal**
# - Build the search space of the portfolio problem: an `ng.p.Dict` of
#   `weights` (an `ng.p.Array` of 9 real numbers, mapped by the softmax of Cell
#   3.1) and `rebal` (an `ng.p.Choice` of three frequencies), with the cap of
#   Cell 3.3 registered on it
# - Seed the space's own random generator before its first use, so the runs
#   reproduce
# - The same parts as Cells 2.1-2.6 and 4.2 of `nevergrad.API.ipynb`, on the
#   real problem

# %% [markdown]
# **Description**
# - Inputs
#   - A seed of 0, then of 1
#
# - Panels
#   - `Candidates`: 5 candidates drawn from the space, decoded to their
#     frequency, room under the cap, and weights
#   - `Comments`: the dimension of the space, and whether the same seed gives
#     the same candidates

# %%
# Build the seeded search space and draw five candidates from it.

param = utils.make_parametrization(len(tickers), 0)
candidate_table = utils.cell4_1_get_candidates(tickers, 0)

print(f"The search space has {param.dimension} dimensions.")
display(candidate_table.round(3))
print(f"Same seed again, same candidates: {candidate_table.equals(utils.cell4_1_get_candidates(tickers, 0))}; "
      f"seed 1, same candidates: {candidate_table.equals(utils.cell4_1_get_candidates(tickers, 1))}.")

# %% [markdown]
# **Guided usage**
# - Read the dimension
#   - Observe 12: the 9 raw values of the weights, and 3 scores of the
#     `Choice`, whose highest score picks the frequency
# - Read the `room_under_cap` column
#   - Observe 2 of the 5 candidates over the cap (SPY 40.7%, VNQ 42.4%):
#     sampling ignores the constraint; the optimizer's `ask()` enforces it
# - Read the comments
#   - Observe the same candidates for the same seed, and others for seed 1:
#     the seed sits on the space, so no other random draw can change a run

# %% [markdown]
# **Implementation** `utils.make_parametrization(num_assets, seed)`
# - Composes `ng.p.Dict`, `ng.p.Array`, and `ng.p.Choice`
# - Registers `cap_constraint()` with `register_cheap_constraint()`
# - Seeds the space's own generator with `random_state.seed()`, not NumPy's
#   global one, which anything else in the process could also draw from
# - `cell4_1_get_candidates()` draws with `sample()` and decodes each candidate

# %%
hintros.print_obj_info(utils.make_parametrization)

# %% [markdown]
# ## Cell 4.2: One Fold With the ask/tell Loop
#
# **Goal**
# - Run `NGOpt` on one training window with the `ask`/`tell` loop, telling it
#   the list of two losses, then read its Pareto front: the candidates that no
#   other candidate beats on both losses
# - Check convergence: the front should stop moving as the budget grows
# - The loop of Part 5 of `nevergrad.API.ipynb`, on the real problem

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year` of Cell 3.2, `cost_bps` of Cell 2.1, seed 0
#   - Budgets of 1,000, 3,000, and 10,000 evaluations, from the cached runs
#
# - Panels
#   - `Evaluated candidates`: every candidate of the 10,000-evaluation run in
#     gray, and its front colored by rebalancing frequency
#   - `Budget table`: per budget, the front size, its hypervolume (the area it
#     dominates, Cell 4.3), and its range of volatility and return
#   - `Comments`: how many candidates broke the cap, and the frequencies tried

# %%
# Load the cached runs of NGOpt on one fold at three budgets.

budget_table, budget_runs = utils.cell4_2_get_budget_table(train, [1000, 3000, utils.MAIN_BUDGET],
                                                           cost_bps = cost_bps)
main_history, main_front = budget_runs[utils.MAIN_BUDGET]

utils.cell4_2_plot_candidates(main_history, main_front, test_year)
display(budget_table.round(4))
growth = budget_table["hypervolume"].pct_change().dropna()
print("Hypervolume growth per step: " + ", ".join(f"{value:+.1%}" for value in growth) + ".")
print(f"Candidates over the cap: {(main_history[tickers].max(axis = 1) > utils.MAX_WEIGHT).sum()} of "
      f"{len(main_history):,}; frequencies tried: {main_history['rebal'].value_counts().to_dict()}.")

# %% [markdown]
# **Guided usage**
# - Read the plot
#   - Observe the front as the upper-left edge of the gray cloud: for each
#     volatility, the highest net return any candidate reached
#   - Observe 81 of its 86 points quarterly, though the candidates tried
#     quarterly only 4,645 times in 10,000
# - Read the budget table
#   - Observe the front fill in, 30, 48, then 86 points, while its hypervolume
#     grows by only +1.2% and +1.6% per step: far less than the about 8% by
#     which `NGOpt` beats `RandomSearch` in this fold (Cell 4.3)
# - Read the comments
#   - Observe no candidate over the cap: the cheap constraint of Cell 3.3
#     rejects them inside `ask()`, before any simulation

# %% [markdown]
# **Implementation** `utils.run_optimizer(name, train_returns, budget,
# cost_bps, seed)`
# - Tells the reference point `REFERENCE_LOSSES` first, with
#   `ng.p.MultiobjectiveReference()`: the worst corner the hypervolume counts
#   from
# - Loops `ask()`, decodes the candidate with `to_weights()`, computes
#   `portfolio_losses()`, and calls `tell()` with the list of two losses; with
#   two losses, `NGOpt` runs differential evolution (DE)
# - Returns every candidate and `pareto_front()`, both as tables
# - `load_or_run_fronts()` caches both tables on disk, under a name that holds
#   every input; `cell4_2_get_budget_table()` loads one run per budget

# %%
hintros.print_obj_info(utils.run_optimizer)

# %% [markdown]
# ## Cell 4.3: NGOpt Versus RandomSearch at Equal Budget
#
# **Goal**
# - Compare the training fronts of `NGOpt` and `RandomSearch` at the same
#   budget: 10,000 evaluations each, seed 0, 10 basis points
#   - Each optimizer scores candidate portfolios by volatility and net return
#   - Its front keeps the candidates that no other candidate beats on both
# - Measure "better front" with the hypervolume: the area a front dominates, up
#   to a worst corner of 40% volatility and -10% net return

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year`: the fold whose two fronts are drawn, 2011-2025
#   - `cost_bps`: 10 basis points, the cost of the cached runs
#
# - Panels
#   - `Training fronts`: both fronts of `test_year`, each with the area it
#     dominates shaded
#   - `Hypervolume gap`: one bar per fold, the hypervolume of `NGOpt` above that
#     of `RandomSearch`, in % of the latter, with `test_year` highlighted
#   - `Comments`: both hypervolumes and front sizes in `test_year`, and the
#     number of folds `NGOpt` wins

# %%
# Compare the NGOpt and RandomSearch fronts at the same budget.

test_year = 2023

cost_bps = 10.0
names = ["NGOpt", "RandomSearch"]
hypervolumes = utils.cell4_3_get_hypervolume_table(returns,
                                                   names,
                                                   cost_bps = cost_bps)

train, _ = utils.split_fold(returns, test_year)
fronts = {}
for name in names:
    _, fronts[name] = utils.load_or_run_fronts(name,
                                               train,
                                               utils.MAIN_BUDGET,
                                               cost_bps,
                                               seed = 0)

utils.cell4_3_plot_fronts(fronts, hypervolumes, test_year)
row = hypervolumes.loc[test_year]
wins = (hypervolumes["NGOpt"] > hypervolumes["RandomSearch"]).sum()
print(f"{test_year}: hypervolume {row['NGOpt']:.4f} for NGOpt ({len(fronts['NGOpt'])} "
      f"points), {row['RandomSearch']:.4f} for RandomSearch "
      f"({len(fronts['RandomSearch'])} points).")
print(f"NGOpt has the larger hypervolume in {wins} of {len(hypervolumes)} folds.")

# %% [markdown]
# **Guided usage**
# - Set `test_year` to `2023`
#   - Observe the 86 `NGOpt` points above the 25 `RandomSearch` points at every
#     volatility both reach, by 0.7 to 1.9 points of yearly net return: a
#     hypervolume of 0.0636 against 0.0589, 8.1% more
# - Read the bars
#   - Observe `NGOpt` ahead in all 15 folds, by 2.4% (2020) to 9.7% (2025), 5.5%
#     on average: a clear edge, but a modest one, since both fronts share most
#     of the area
# - Set `test_year` to `2014`
#   - Observe one `RandomSearch` point above the `NGOpt` front, at 20.2%
#     volatility, by 0.31 points: with one in 2012, the only such points in the
#     15 folds, and `NGOpt` still covers 4.9% more area
# - Compare the point counts
#   - Observe 86 against 25 here, and a median of 122 against 22 over the folds:
#     the count keeps growing with the budget while the area settles, so the
#     area decides which front is better
# - Keep the scope in mind
#   - These runs use one seed on the cached prices; re-downloading them moves
#     daily returns by at most 0.0003%, yet at 1,000 evaluations the 2025 fold
#     flips to `RandomSearch` (not at 10,000), so Part 6 repeats the comparison
#     over 5 seeds

# %% [markdown]
# **Implementation** `utils.hypervolume_2d(front, reference)`
# - Sorts the front by volatility, then sums one rectangle per point: from its
#   volatility to the next point's, and from the best net return so far down to
#   the reference's -10%
# - `cell4_3_get_hypervolume_table()` applies it to each fold's front from
#   `load_or_run_fronts()`, which runs `run_optimizer()` only when the cached
#   file is missing
# - `NGOpt` runs DE (differential evolution) in every fold: it switches to DE as
#   soon as it sees two losses
# - Draws both panels with `cell4_3_plot_fronts()`

# %%
hintros.print_obj_info(utils.hypervolume_2d)

# %% [markdown]
# ## Cell 4.4: How Close to the Best Possible Front
#
# **Goal**
# - Measure how far the search stops from the best possible front, not only
#   which optimizer wins
# - Without trading costs and the rebalancing choice, the problem has a smooth
#   solution that `scipy` finds directly: the efficient frontier, the lowest
#   volatility for each target return
# - Builds on Cell 2.2: the same solver, with a minimum return added

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year` of Cell 4.3, with the 10,000-evaluation fronts of both
#     optimizers
#
# - Panels
#   - `Frontier and fronts`: the analytic frontier as a black line, with the
#     fronts of `NGOpt` and `RandomSearch`; every return is before costs
#   - `Largest gaps`: a vertical line from each optimizer's worst portfolio up
#     to the frontier
#   - `Gap table`: the mean and largest gap of each optimizer, in points of
#     yearly return

# %%
# Compare both fronts with the analytic frontier of the same window.

train, _ = utils.split_fold(returns, test_year)
frontier = utils.get_efficient_frontier(train, num_points = 101, max_weight = utils.MAX_WEIGHT)
frontier_fronts = {name: fronts[name] for name in names}

utils.cell4_4_plot_frontier_gap(frontier_fronts, frontier, train)
gap_table = pd.DataFrame({name: utils.get_frontier_gap(front, frontier, train).agg(["mean", "max"])
                          for name, front in frontier_fronts.items()}).T
print("Gap to the frontier, in points of yearly return:")
display((100 * gap_table).round(2))

# %% [markdown]
# **Guided usage**
# - Read the gap table
#   - Observe a mean gap of 0.19 points for `NGOpt` against 1.31 for
#     `RandomSearch`, and largest gaps of 1.10 and 1.94
# - Look at the low-volatility end of the plot
#   - Observe the largest gaps there: the frontier is steep, so a small excess
#     of volatility costs a lot of return
# - What it checks: the search over weights, one training window at a time
# - What it does not check: trading costs, the rebalancing choice, and the
#   test years

# %% [markdown]
# **Implementation** `utils.get_efficient_frontier(train_returns, num_points,
# max_weight)`
# - Solves for the lowest volatility at 101 target returns, under the 40% cap,
#   with `scipy.optimize.minimize()`
# - `get_frontier_gap()` interpolates the frontier at each portfolio's
#   volatility, and returns how far below it the portfolio's return falls

# %%
hintros.print_obj_info(utils.get_efficient_frontier)

# %% [markdown]
# # Part 5: Out-of-Sample Evaluation

# %% [markdown]
# ## Cell 5.1: Pick the Highest Training-Sharpe Portfolio
#
# **Goal**
# - Apply the fixed selection rule to the `NGOpt` front of every fold: the point
#   with the highest training Sharpe, using the T-bill rate of the training
#   window
# - Hold each pick through its test year, starting from the holdings the
#   previous pick ended with
# - Fix the rule before looking at any test year, so the choice is not
#   cherry-picked

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year`: the fold whose front and pick are drawn, 2011-2025
#
# - Panels
#   - `Training front`: the front of `test_year` (10,000 evaluations, seed 0, 10
#     basis points), colored by training Sharpe, with the pick starred and a
#     dashed line from the T-bill rate to the pick
#   - `Weights of the pick`: one bar per ETF, with the 40% cap dashed, and the
#     chosen rebalancing frequency in the title
#   - `Pick table`: one row per test year, with the frequency, the training
#     Sharpe, and the weights of the pick
#   - `Comments`: training Sharpe, T-bill rate, and frequency of the pick of
#     `test_year`, and the turnover of its year-start trade

# %%
# Pick the highest training-Sharpe point of each NGOpt front, and hold it through
# its test year.

test_year = 2023

cost_bps = 10.0
tickers = list(returns.columns)
select = utils.make_front_selector("NGOpt", utils.MAIN_BUDGET, cost_bps, seed = 0)
daily, folds = utils.get_walk_forward_returns(returns,
                                              rf_monthly,
                                              select,
                                              cost_bps = cost_bps)

train, _ = utils.split_fold(returns, test_year)
rf_train_monthly, _ = utils.split_fold(rf_monthly, test_year)
rf_train = utils.annualized_risk_free_rate(rf_train_monthly)
_, front = utils.load_or_run_fronts("NGOpt",
                                    train,
                                    utils.MAIN_BUDGET,
                                    cost_bps,
                                    seed = 0)
train_sharpes = utils.get_train_sharpes(front, train, rf_train, cost_bps = cost_bps)
pick = folds.loc[test_year]

utils.cell5_1_plot_selection(front, train_sharpes, pick, rf_train, tickers)
display(folds[["rebal", "train_sharpe", *tickers]].round(3))
start_trade = daily.loc[str(test_year), "turnover"].iloc[0]
print(f"{test_year}: training Sharpe {pick['train_sharpe']:.2f} at a T-bill rate "
      f"of {rf_train:.2%}, rebalanced {pick['rebal']}.")
print(f"Year-start trade from the previous holdings: turnover {start_trade:.2f}.")

# %% [markdown]
# **Guided usage**
# - Set `test_year` to `2023`
#   - Observe the star at 12.6% volatility and 9.3% net return, a training
#     Sharpe of 0.65: 40% GLD, 34% DBC, and 24% SPY, with almost no bonds, since
#     the 2018-2022 window ends with the 2022 bond fall
#   - Observe the colors near the star: the 17 points between 11.5% and 13.2%
#     volatility are all within 0.007 of the best Sharpe, so the top of the
#     front is flat and a small change in the data can move the pick
# - Set `test_year` to `2022`
#   - Observe a bond-heavy pick (40% IEF, 35% SPY, 16% TLT): switching from it
#     to the 2023 pick trades a turnover of 1.29, the largest year-start trade
#     of the 15 years
# - Scan the `train_sharpe` column
#   - Observe values from 0.65 (2023) to 1.91 (2015), 1.22 on average: Cell 5.2
#     compares them with what each pick earned in its test year
# - Scan the `rebal` column
#   - Observe all three frequencies chosen: quarterly 6 times, monthly 5, annual
#     4

# %% [markdown]
# **Implementation** `utils.select_max_sharpe(front, train_returns, rf_train,
# cost_bps)`
# - Scores each front point with `get_train_sharpes()`: `sharpe_ratio()` of the
#   net returns that `simulate_portfolio()` gives on the training window, at the
#   point's own frequency, with the training T-bill rate
# - Keeps the highest; a tie goes to the first point
# - `make_front_selector()` applies it to the cached front of each fold, and
#   `get_walk_forward_returns()` holds each pick through its test year, starting
#   from the holdings the previous pick ended with
# - Draws the panels with `cell5_1_plot_selection()`

# %%
hintros.print_obj_info(utils.select_max_sharpe)

# %% [markdown]
# ## Cell 5.2: Test-Year Metrics Versus the Baselines
#
# **Goal**
# - Score the `NGOpt` picks of Cell 5.1 and both baselines of Cell 2.3 on every
#   test year, all chained from their previous holdings:
#   - Cumulative net return
#   - Sharpe with the T-bill rate of the test year
#   - Maximum drawdown: the largest fall below a previous high
#   - Turnover
# - Compare each pick's test year with its training estimate

# %% [markdown]
# **Description**
# - Inputs
#   - `cost_bps` and the `NGOpt` selector `select` of Cell 5.1
#
# - Panels
#   - `Metrics table`: the four metrics of the three strategies per test year,
#     with a `mean` row
#   - `Sharpe by year`: grouped bars of the three strategies per test year, with
#     each mean in the legend
#   - `Training against test`: mean Sharpe and turnover of each strategy on its
#     training windows and on its test years
#   - `Comments`: the number of years `NGOpt` has the highest Sharpe

# %%
# Score the NGOpt picks and both baselines on every test year.

selectors = {"NGOpt": select, **utils.get_baseline_selectors()}
metrics, oos_daily = utils.evaluate_out_of_sample(returns,
                                                  rf_monthly,
                                                  selectors,
                                                  cost_bps = cost_bps)

test_metrics = ["cum_return", "sharpe", "max_drawdown", "turnover"]
metrics_table = pd.concat([metrics[test_metrics],
                           metrics[test_metrics].mean().to_frame("mean").T])
display(metrics_table.round(3))
utils.cell5_2_plot_sharpe_by_year(metrics)

means = metrics.mean().unstack("strategy")
print("Means over the 15 folds, training windows against test years:")
display(means.loc[["train_sharpe", "sharpe", "train_turnover", "turnover"]].round(3))
sharpes = metrics["sharpe"]
wins = ((sharpes["NGOpt"] > sharpes["equal_weight"])
        & (sharpes["NGOpt"] > sharpes["min_variance"])).sum()
print(f"NGOpt has the highest Sharpe in {wins} of {len(sharpes)} test years.")

# %% [markdown]
# **Guided usage**
# - Read the `mean` row
#   - Observe `NGOpt` at a Sharpe of 0.97, against 0.69 for equal weight and
#     0.77 for min variance, and a cumulative return of 7.9% a year against
#     6.1% and 4.1%
#   - Observe its maximum drawdown, -7.2%, between min variance (-4.8%) and
#     equal weight (-8.4%), and its turnover, 0.58 a year, about twice equal
#     weight's 0.28
# - Count the years
#   - Observe `NGOpt` with the highest Sharpe in 7 of 15 years (2014, 2015,
#     2017-2019, 2024, 2025) and the lowest in 4 (2012, 2013, 2016, 2022)
# - Read the training-against-test table
#   - Observe the `NGOpt` Sharpe fall from 1.22 on its training windows to 0.97
#     on its test years, while equal weight rises from 0.51 to 0.69: equal
#     weight selects nothing, so it has no selection optimism to lose
#   - Observe the `NGOpt` turnover rise from 0.15 to 0.58 a year: the
#     year-start switch to a new pick, which the training objective never sees;
#     at 10 basis points the extra 0.43 costs about 0.04% a year
# - Look at 2022
#   - Observe all three strategies lose, with `NGOpt` worst on both Sharpe
#     (-1.61) and drawdown (-21.8%)
# - Keep the scale in mind
#   - The test-year Sharpe of `NGOpt` ranges from -1.61 to 3.08, so a 0.2-0.3
#     lead in the mean of 15 years, with one seed, is a weak signal: Part 6
#     repeats the comparison over 5 seeds and 3 cost levels

# %% [markdown]
# **Implementation** `utils.evaluate_out_of_sample(returns, rf_monthly,
# selectors, cost_bps, num_train_years)`
# - Runs each strategy through `get_walk_forward_returns()`: `NGOpt` from
#   `make_front_selector()`, the baselines from `get_baseline_selectors()`
# - Scores each test year with `cumulative_return()`, `sharpe_ratio()` at the
#   T-bill rate of the test year, `max_drawdown()`, and the summed turnover
# - Re-simulates each pick on its training slice, from its target, as the
#   optimizer scored it, for `train_sharpe` and `train_turnover` (per year)
# - Draws the bars with `cell5_2_plot_sharpe_by_year()`

# %%
hintros.print_obj_info(utils.evaluate_out_of_sample)

# %% [markdown]
# ## Cell 5.3: Cumulative Net Return Over 2011-2025
#
# **Goal**
# - Follow <span>&#36;</span>1 through all 15 test years of each strategy: the
#   chained daily net returns of Cell 5.2, compounded into one path, since each
#   year starts from the holdings the previous year ended with
# - See the drawdowns behind the yearly averages of Cell 5.2
# - Summarize the growth with the compound annual growth rate (CAGR)
#   - It is the one steady yearly return that turns <span>&#36;</span>1 into the
#     same final wealth: $\text{CAGR} = W_{\text{final}}^{1 / \text{years}} - 1$
#   - E.g., `NGOpt` turns <span>&#36;</span>1 into <span>&#36;</span>2.85 in
#     3,772 trading days, or 14.97 years of 252 days:
#     $2.85^{1 / 14.97} - 1 = 7.25\%$ a year
#   - It is lower than the 7.90% mean of the yearly returns of Cell 5.2,
#     because a loss needs a larger gain to recover: -20% then +20% leaves
#     <span>&#36;</span>0.96, not <span>&#36;</span>1
#   - So the more the yearly returns swing, the further CAGR falls below their
#     mean: by about half their variance

# %% [markdown]
# **Description**
# - Inputs
#   - `oos_daily` of Cell 5.2: the chained daily net returns of `NGOpt` and both
#     baselines
#
# - Panels
#   - `Growth of $1`: one line per strategy, with its final wealth and CAGR in
#     the legend, on a log scale: equal heights are equal percentage changes
#   - `Drawdown`: the fall of each strategy below its previous peak, with a dot
#     at the worst
#   - `Path table`: per strategy, the total return, CAGR, mean yearly return,
#     and the depth and dates of the worst drawdown
#   - `Comments`: total return, worst drawdown, and its dates for each strategy

# %%
# Compound each strategy's chained test-year returns into one path.

path_table = utils.cell5_3_get_path_table(oos_daily)

utils.cell5_3_plot_cumulative_returns(oos_daily)
# Round the numbers only: the date columns can't be rounded.
display(path_table.round({column: 4 for column in path_table.select_dtypes("number")}))
for name, row in path_table.iterrows():
    peak = "the start" if pd.isna(row["peak_date"]) else row["peak_date"].date()
    recovery = "never" if pd.isna(row["recovery_date"]) else row["recovery_date"].date()
    print(f"{name}: total return {row['total_return']:.1%}; worst drawdown "
          f"{row['max_drawdown']:.1%}, from {peak} to {row['trough_date'].date()}, "
          f"back at the peak {recovery}.")

# %% [markdown]
# **Guided usage**
# - Look at 2022
#   - Observe all three strategies bottom on the same day, 2022-10-20: `NGOpt`
#     at -21.9%, equal weight at -20.6%, and min variance at -17.1%, as stocks
#     and bonds fell together
#   - Observe the recoveries: `NGOpt` back at its peak in 18 months
#     (2024-04-11), equal weight in 21 (2024-07-12), and min variance in 36
#     (2025-10-24): the shallowest fall took the longest, as the bond-heavy
#     min variance fell again to -16.6% in October 2023
#   - Observe `NGOpt` at -21.9% here, against -21.8% in the 2022 row of Cell
#     5.2: here the fall counts from the 2021-12-27 peak, while each year of
#     Cell 5.2 starts from its own January 1
# - Look at March 2020
#   - Observe equal weight fall 20.2%, almost as far as in 2022, against 16.1%
#     for `NGOpt` and 7.5% for min variance
# - Compare the final values
#   - Observe `NGOpt` highest at <span>&#36;</span>2.85: the strategy with the
#     best mean Sharpe (0.97) also ends highest
#   - Observe min variance lowest at <span>&#36;</span>1.77, below equal
#     weight's <span>&#36;</span>2.29, despite its higher mean Sharpe (0.77
#     against 0.69): Sharpe divides the excess return by the risk, so a calm
#     portfolio can score well and still grow slowly
# - Compare `cagr` with `mean_yearly_return`
#   - Observe 7.25% against 7.90% for `NGOpt`, 5.70% against 6.10% for equal
#     weight, and 3.89% against 4.09% for min variance
#   - Observe the gap grow with the swings: the yearly returns have standard
#     deviations of 12.2%, 9.5%, and 6.7%, and half their variances (0.75, 0.45,
#     and 0.22 points) are close to the gaps (0.65, 0.40, and 0.20)

# %% [markdown]
# **Implementation** `utils.compound_annual_growth_rate(net)`
# - Compounds the daily net returns with `cumulative_return()`, then takes the
#   root for the number of years, `len(net)` / 252
# - `cell5_3_plot_cumulative_returns()` compounds each strategy's chained daily
#   net returns into wealth, `(1 + net).cumprod()`, and draws `drawdown()`
#   below it: wealth over its running peak, minus 1, with the starting
#   <span>&#36;</span>1 as the first peak
# - `cell5_3_get_path_table()` finds the worst trough with `drawdown()`, the
#   peak before it, and the first day back at that peak

# %%
hintros.print_obj_info(utils.compound_annual_growth_rate)

# %% [markdown]
# ## Cell 5.4: Passive Benchmarks That Never Trade
#
# **Goal**
# - Compare `NGOpt` with two portfolios an investor can hold without an
#   optimizer or a single trade after the first day:
#   - 100% SPY: one fund of the 500 largest US companies
#   - 60/40 SPY/IEF: the classic mix of 60% stocks and 40% US government bonds
# - Both buy their weights on 2011-01-03 and never trade again, so their weights
#   drift toward what went up: by 2025 the 60/40 holds 88% SPY
# - A passive reference answers the first question an investor asks: does the
#   optimizer beat doing nothing? Equal weight and min variance cannot answer
#   it, since they trade every month
# - An extra comparison: nothing later in the notebook depends on it

# %% [markdown]
# **Description**
# - Inputs
#   - `oos_daily`, `metrics`, and `test_metrics` of Cell 5.2, for `NGOpt`
#   - `cost_bps` of Cell 5.1, charged on trades that never happen here
#
# - Panels
#   - `Growth of $1` and `Drawdown`: as in Cell 5.3, for `NGOpt` and both
#     benchmarks
#   - `Path table`: as in Cell 5.3
#   - `Yearly means`: mean cumulative return, Sharpe, maximum drawdown, and
#     turnover of each strategy over the 15 test years
#   - `Comments`: the number of years `NGOpt` has the highest Sharpe of the
#     three, and the scores of the 60/40 mix reset to its weights each
#     January 1

# %%
# Compare NGOpt with two benchmarks that buy once and never trade.

passive_metrics, passive_daily = utils.evaluate_out_of_sample(returns,
                                                              rf_monthly,
                                                              utils.get_passive_selectors(),
                                                              cost_bps = cost_bps)
compared_daily = {"NGOpt": oos_daily["NGOpt"], **passive_daily}
compared_metrics = pd.concat([metrics.xs("NGOpt", axis = 1, level = "strategy", drop_level = False),
                              passive_metrics],
                             axis = 1)

utils.cell5_3_plot_cumulative_returns(compared_daily)
compared_table = utils.cell5_3_get_path_table(compared_daily)
display(compared_table.round({column: 4 for column in compared_table.select_dtypes("number")}))
print("Means over the 15 test years:")
display(compared_metrics.mean().unstack("strategy").loc[test_metrics].round(3))
compared_sharpes = compared_metrics["sharpe"]
best = (compared_sharpes["NGOpt"] > compared_sharpes.drop(columns = "NGOpt").max(axis = 1)).sum()
print(f"NGOpt has the highest Sharpe of the three in {best} of {len(compared_sharpes)} test years.")
# The same 60/40, traded back to its weights on the first day of each year.
reset = utils.cell5_4_get_annual_reset(returns, rf_monthly, cost_bps = cost_bps)
print(f"60/40 reset to its weights each January 1: $1 becomes ${reset['final_wealth']:.2f}, with a mean "
      f"Sharpe of {reset['mean_sharpe']:.2f}, a mean yearly return of {reset['mean_return']:.1%}, a mean "
      f"yearly max drawdown of {reset['mean_max_drawdown']:.1%}, a worst drawdown of "
      f"{reset['worst_drawdown']:.1%}, and a turnover of {reset['turnover']:.2f} a year.")

# %% [markdown]
# **Guided usage**
# - Compare the final values
#   - Observe 100% SPY at <span>&#36;</span>7.09 (14.0% a year) and 60/40 at
#     <span>&#36;</span>4.82 (11.1%), against <span>&#36;</span>2.85 (7.3%) for
#     `NGOpt`, with a turnover of 0 against 0.58 a year
#   - Observe both mean Sharpe ratios above that of `NGOpt`: 1.09 and 1.19
#     against 0.97
# - Compare the drawdowns
#   - Observe the worst falls of the benchmarks in March 2020, -33.7% and -24.5%
#     to 2020-03-23, against -21.9% for `NGOpt` in 2022; within single years,
#     `NGOpt` falls less than SPY in 13 of 15 years and less than 60/40 in 10
#   - Observe how fast the benchmarks recovered: back at their peaks by
#     2020-08-10 and 2020-07-22, within 5 months, while `NGOpt` took 18 months
#     after 2022
# - Count the years
#   - Observe `NGOpt` with the highest Sharpe of the three in 5 of 15 years
#     (2011, 2014, 2019, 2020, 2025)
# - Keep the hindsight in mind
#   - SPY grew 14.0% a year over 2011-2025, the best of the nine ETFs, but only
#     2.0% a year over 2006-2010, the training window of 2011, 8th of nine:
#     knowing that SPY would lead takes the test years
#   - The 40% cap of Part 3 rules out both benchmarks, at 100% and 60% SPY, so
#     part of the gap is the price of diversification in years when US stocks
#     led
#   - Both are still fair references: they are the conventional defaults, fixed
#     before looking at any result
# - Compare with a 60/40 reset to its weights each January 1, in the last
#   comment
#   - With annual rebalancing instead of never, the same selector ends at
#     <span>&#36;</span>3.90, with a mean Sharpe of 1.18 and a worst drawdown of
#     -21.4%: it beats `NGOpt` on all three

# %% [markdown]
# **Implementation** `utils.get_passive_selectors()`
# - Returns a `select` per benchmark that sets its weights by ticker, with the
#   `"never"` frequency of `get_rebalance_days()`: no day is a rebalance day,
#   not even the first
# - Chained by `get_walk_forward_returns()`, the first test year starts at the
#   target and each later year from the drifted holdings of the year before,
#   so the 15 years are a single buy-and-hold
# - The path equals the sum of the separate holdings,
#   $\sum_i w_{0,i} \prod_t (1 + r_{i,t})$, to within $10^{-15}$
# - Reuses `evaluate_out_of_sample()`, `cell5_3_get_path_table()`, and
#   `cell5_3_plot_cumulative_returns()`
# - `cell5_4_get_annual_reset()` scores the 60/40 selector with `"annual"` in
#   place of `"never"`

# %%
hintros.print_obj_info(utils.get_passive_selectors)

# %% [markdown]
# # Part 6: Robustness Across Seeds and Costs

# %% [markdown]
# ## Cell 6.1: Seeds Versus Cost Levels
#
# **Goal**
# - Repeat Parts 4 and 5 for 5 seeds and for costs of 0, 10, and 25 basis
#   points, with the data, folds, budget, and selection rule unchanged
# - Separate the two questions the single run of Cell 5.2 cannot answer:
#   - Optimizer noise: does another seed give the same lead? A seed changes
#     only the random draws of the search (its starting points, the candidates
#     it mixes, and its coin flips), and every seed sees the same test years,
#     so the spread across seeds measures the optimizer alone
#   - Cost sensitivity: does the lead depend on what trading costs? The cost
#     enters the search (the net-return loss), the selection, and the test
#     years
# - Each cell of the table averages twice: over the 15 test years of each run,
#   then over the 5 seeds, shown as mean $\pm$ standard deviation across
#   seeds

# %% [markdown]
# **Description**
# - Inputs
#   - `seeds` and `costs` of the sweep, for `NGOpt` and `RandomSearch` at
#     10,000 evaluations; the baselines of Cell 2.3 run once per cost, since
#     they have no seed
#   - On a fresh clone, the first run computes 450 optimizations in parallel
#     processes, about an hour; then the cache brings it to about 3 minutes
#
# - Panels
#   - `Robustness table`: the mean Sharpe over the 15 test years, as mean
#     $\pm$ standard deviation across seeds, per cost
#   - `Sharpe versus cost`: each optimizer as mean $\pm$ standard deviation
#     error bars with a dot per seed, and the baselines as dashed lines
#   - `Turnover`: the mean turnover a year over the test years, per cost
#   - `Front comparison`: per cost and seed, the folds where the `NGOpt` front
#     has the larger hypervolume, as in Cell 4.3, and the smallest gap
#   - `Comments`: per cost, the lead of `NGOpt` over the best baseline in seed
#     standard deviations, and the same lead year by year, with its standard
#     error over the 15 test years

# %%
# Repeat Parts 4 and 5 for 5 seeds and 3 cost levels.

seeds = [0, 1, 2, 3, 4]
costs = [0.0, 10.0, 25.0]
names = ["NGOpt", "RandomSearch"]

# Run the missing optimizations in parallel first, then only load them.
num_missing = utils.fill_fronts_cache(returns, names, seeds, costs)
sweep = utils.run_robustness_sweep(returns, rf_monthly, seeds, costs, names = names)
robustness = utils.cell6_1_get_robustness_table(sweep)
hypervolume_wins = utils.cell6_1_get_hypervolume_wins(returns, seeds, costs, names = names)

print(f"Ran {num_missing} missing optimizations.")
# Show the optimizers as mean ± std across seeds; the baselines have no seed.
robustness_table = robustness.apply(
    lambda row: f"{row['mean']:.3f} ± {row['std']:.3f}" if row["num_seeds"] > 1 else f"{row['mean']:.3f}",
    axis = 1).unstack("strategy")
strategies = [*names, "equal_weight", "min_variance"]
display(robustness_table[strategies])
utils.cell6_1_plot_sharpe_vs_cost(sweep)
print("Mean turnover a year over the test years:")
turnover = utils.cell6_1_get_robustness_table(sweep, metric = "turnover")
display(turnover["mean"].unstack("strategy")[strategies].round(3))
display(hypervolume_wins.round(3))
print(f"The NGOpt front is larger in {hypervolume_wins['num_wins'].sum()} of "
      f"{hypervolume_wins['num_folds'].sum()} (cost, seed, fold) comparisons.")
# Loop over `cost`, not `cost_bps`: later cells use the `cost_bps` of Cell 5.1.
for cost, rows in robustness.groupby(level = "cost_bps"):
    rows = rows.droplevel("cost_bps")
    best = rows.loc[["equal_weight", "min_variance"], "mean"].idxmax()
    paired = utils.cell6_1_get_paired_lead(sweep, "NGOpt", best).loc[cost]
    print(f"{cost:g} bps: NGOpt leads {best} by {paired['lead']:.3f}, "
          f"{paired['lead'] / rows.loc['NGOpt', 'std']:.0f} seed stds, but "
          f"{paired['lead'] / paired['se']:.1f} standard errors of the test years "
          f"({paired['se']:.3f}; ahead in {paired['years_ahead']:.0f} of "
          f"{paired['num_years']:.0f}).")

# %% [markdown]
# **Guided usage**
# - Read the `NGOpt` column
#   - Observe 0.998 $\pm$ 0.019 at 0 basis points, 0.985 $\pm$ 0.013 at 10,
#     and 0.987 $\pm$ 0.024 at 25: the 0.969 of Cell 5.2 (seed 0 at 10 basis
#     points) was the lowest of the five seeds
#   - Observe every seed above both baselines at every cost: the lead over min
#     variance, 0.22 at each cost, is 9 to 16 seed standard deviations, so it
#     is not a lucky seed
# - Compare `RandomSearch`
#   - Observe it below `NGOpt` with the same seed, for every seed and cost,
#     with about twice the spread across seeds (0.037 to 0.042)
#   - Observe the `NGOpt` front larger in 223 of 225 comparisons: the two
#     exceptions are seed 0 in 2022, at 0 and at 25 basis points, so the 15 of
#     15 of Cell 4.3 holds for 13 of the 15 (cost, seed) runs
# - Compare the slopes from 0 to 25 basis points
#   - Observe the baselines and `NGOpt` lose about 0.01 and `RandomSearch`
#     about 0.02: the drops of the baselines are exact, since they have no
#     seed
#   - Observe both drops of the optimizers below the noise of comparing two
#     5-seed means: $\sqrt{0.019^2 / 5 + 0.024^2 / 5} = 0.014$ for `NGOpt`
#     and 0.025 for `RandomSearch`, too small to measure with 5 seeds
#   - Observe the turnover of `NGOpt` stay between 0.54 and 0.59 a year at
#     every cost: at 25 basis points, trading 0.6 of the portfolio a year
#     costs 0.15% a year, too little to change what the search picks
# - Read the comments
#   - Observe the lead over min variance, 0.22, at about 1 standard error of
#     the test years (0.21), with `NGOpt` ahead in only 9 of 15: the sweep
#     rules out a lucky seed, not lucky years, which only more test years
#     could

# %% [markdown]
# **Implementation** `utils.run_robustness_sweep(returns, rf_monthly, seeds,
# costs)`
# - `fill_fronts_cache()` first runs every missing optimization in parallel
#   processes; each run is seeded on its own and writes its own files, so the
#   cache is the same as from serial runs
# - For each cost, runs the baselines once, then each optimizer and seed
#   through `make_front_selector()` and `evaluate_out_of_sample()`: the same
#   cost in the search, the selection, and the test years
# - `cell6_1_get_robustness_table()` averages each run over its test years,
#   then takes the mean and standard deviation across seeds
# - `cell6_1_get_paired_lead()` averages each year over the seeds, then
#   compares two strategies year by year, for the noise of the test years
# - `cell6_1_get_hypervolume_wins()` repeats the comparison of Cell 4.3 for
#   each cost and seed

# %%
hintros.print_obj_info(utils.run_robustness_sweep)

# %% [markdown]
# ## Cell 6.2: Weight Sensitivity of One Pick
#
# **Goal**
# - Look closely at one pick, the 2023 pick of Cell 5.1 (seed 0, 10 basis
#   points), in three ways:
#   - Nudge one weight at a time by 5 points, rescale the others to sum to
#     1, and record how the two losses move
#   - Measure the slope of each loss and of the training Sharpe with finite
#     differences: the change between two nearby weights, divided by the step
#   - Score 500 random variants of all the weights at once, on the training
#     window and on the test year
# - Explain the spread across seeds of Cell 6.1: portfolios that tie on the
#   training window can come apart in the test year
# - An extra analysis: nothing later in the notebook depends on it

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year`: the fold of the pick
#   - `cost_bps` of Cell 5.1 and `seeds` of Cell 6.1
#
# - Panels
#   - `Nudges and slopes`: per ETF, with its weight in the pick, the change in
#     volatility and in net return when its weight goes up or down by 5
#     points, and the slope of the training Sharpe
#   - `Nudge table` and `Slope table`: the numbers behind the panels
#   - `Random variants`: the training Sharpe against the test Sharpe of 500
#     variants and of the picks of all seeds, on equal scales (left) and with
#     the training axis zoomed in (right)
#   - `Comments`: the nudges that improve both losses, and the spreads of the
#     variants

# %%
# Nudge, differentiate, and randomize the weights of one pick.

test_year = 2023

train, test = utils.split_fold(returns, test_year)
rf_train, rf_test = [utils.annualized_risk_free_rate(rf) for rf in utils.split_fold(rf_monthly, test_year)]
picks = {seed: utils.make_front_selector("NGOpt", utils.MAIN_BUDGET, cost_bps, seed = seed)(train, rf_train)
         for seed in seeds}
pick = picks[seeds[0]]
weights = pick[tickers].to_numpy(dtype = float)
sensitivity = utils.get_weight_sensitivity(train, weights, pick["rebal"], cost_bps = cost_bps)
gradients = utils.get_weight_gradients(train, weights, pick["rebal"], rf_train, cost_bps = cost_bps)
samples = utils.get_weight_monte_carlo(train, test, weights, pick["rebal"], rf_train, rf_test, cost_bps = cost_bps)
seed_scores = pd.DataFrame([utils.score_train_test(train, test, p[tickers].to_numpy(dtype = float), p["rebal"],
                                                   rf_train, rf_test, cost_bps = cost_bps)
                            for p in picks.values()],
                           index = pd.Index(list(picks), name = "seed"))

utils.cell6_2_plot_weight_sensitivity(sensitivity, gradients)
display(sensitivity.round(4))
display(gradients.round(4))
utils.cell6_2_plot_monte_carlo(samples, seed_scores, test_year)
display(seed_scores.round(4))
for direction in ["up", "down"]:
    better = sensitivity[(sensitivity[f"d_vol_{direction}"] < 0) & (sensitivity[f"d_return_{direction}"] > 0)]
    gain = f", by at most {100 * better[f'd_return_{direction}'].max():.4f} points of return" if len(better) else ""
    print(f"Nudges {direction} that lower the volatility and raise the net return: "
          f"{list(better.index) or 'none'}{gain}.")
within_cap = samples["max_weight"] <= utils.MAX_WEIGHT
print(f"Variants: training Sharpe std {samples['train_sharpe'].std():.4f}, test Sharpe std "
      f"{samples['test_sharpe'].std():.3f}; {within_cap.sum()} of {len(samples)} within the cap, "
      f"with a mean test Sharpe of {samples.loc[within_cap, 'test_sharpe'].mean():.3f}, against "
      f"{samples.loc[~within_cap, 'test_sharpe'].mean():.3f} over it.")
pick_scores = seed_scores.iloc[0]
near = samples[samples["train_sharpe"] >= pick_scores["train_sharpe"] - 0.003]
print(f"Of the {len(near)} variants within 0.003 of the pick's training Sharpe, "
      f"{(near['test_sharpe'] > pick_scores['test_sharpe']).mean():.0%} have a higher test Sharpe "
      f"({near['test_sharpe'].min():.2f} to {near['test_sharpe'].max():.2f}).")

# %% [markdown]
# **Guided usage**
# - Read the two left panels: each nudge trades risk against return
#   - Observe SPY and DBC raise both the volatility and the net return, and
#     GLD and the bonds lower both: adding an ETF raises the return when its
#     own return beats the portfolio's 9.3%, and raises the volatility when
#     its marginal contribution to risk beats the portfolio's 12.6%
#   - Observe TLT, more volatile alone (16.2%) than the portfolio, lower the
#     volatility by 0.62 points: its slope in the table, -0.136, is its
#     marginal contribution to risk minus the portfolio's 12.6%, so that
#     contribution is -1.0%: TLT barely moves with the portfolio
#   - Observe EFA, EEM, and VNQ add risk and lose return: a bad direction,
#     which is why the pick holds almost none of them
#   - Observe the hatched GLD bar: 5 more points of GLD give 42.7%, above the
#     40% cap
# - Read the comments
#   - Observe the only nudges that improve both losses: removing the last
#     0.07% of EFA, 0.01% of EEM, and 0.02% of VNQ, by at most 0.0045 points
#     of return: the softmax of `to_weights()` can bring a weight close to 0,
#     never to 0
# - Read the right panel
#   - Observe the slopes of the held SPY (+0.029) and DBC (-0.053) differ: at
#     the exact best training Sharpe they would be equal, so moving 1 point
#     from DBC to SPY would gain about 0.01 x 0.082 = 0.0008, a flat top
#   - Observe GLD's positive slope at the cap and the negative slopes of the
#     ETFs held near 0, EEM steepest at -0.82: both limits are binding
# - Read the left panel of the random variants
#   - Observe a vertical band: the training Sharpe varies by a standard
#     deviation of 0.006, the test Sharpe by 0.140, over 20 times more
#   - Observe the picks of the other seeds inside the band: training Sharpes
#     from 0.648 to 0.651, test Sharpes from 0.51 to 0.77, the kind of spread
#     behind the error bars of Cell 6.1
# - Read the right panel, with the training axis zoomed 26 times
#   - Observe the cloud rise to the right (correlation +0.66): in this fold,
#     variants that did better on the training window also tended to do
#     better in 2023
#   - Observe the pick at the bottom of the right edge: of the 246 variants
#     within 0.003 of its training Sharpe, 74% did better in 2023 (0.41 to
#     0.86), and so did all four other seeds: the pick was an unlucky near-tie
#   - Observe the 298 variants over the 40% cap: a mean test Sharpe of 0.478,
#     against 0.534 for the 202 within it

# %% [markdown]
# **Implementation** `utils.get_weight_sensitivity(train_returns, weights,
# rebal_freq)`
# - `perturb_weight()` adds the nudge to one weight, floors it at 0, and
#   rescales all weights to sum to 1
# - Scores each nudge with `portfolio_losses()`, the losses of the optimizer
# - `get_weight_gradients()` takes central differences with a step of
#   $10^{-5}$, or forward differences for weights below the step, where the
#   floor at 0 would shorten the step down
# - `get_weight_monte_carlo()` adds normal noise with a standard deviation of
#   0.2 to the softmax scores, $\log w$, so each weight is multiplied by a
#   random factor; `score_train_test()` scores each variant from its target,
#   on the training window and the test year
# - Draws the panels with `cell6_2_plot_weight_sensitivity()` and
#   `cell6_2_plot_monte_carlo()`

# %%
hintros.print_obj_info(utils.get_weight_sensitivity)

# %% [markdown]
# # Part 7: Bonus Objectives and Comparison
#
# - Parts 4-6 are the required run: volatility as the risk loss, and the picks
#   of Part 5
# - Each bonus below changes only the losses: the data, folds, budget, seed,
#   cost, and cap stay as they were, and nothing before this part uses the
#   results

# %% [markdown]
# ## Cell 7.1: CVaR Instead of Volatility
#
# **Goal**
# - Replace the volatility loss with the 95% CVaR (conditional value at risk):
#   the average loss on the worst 5% of the days
#   - The volatility counts every day, good or bad; the CVaR counts only the
#     bad tail
#   - If daily returns followed a bell curve, the CVaR would be 2.06 times the
#     daily volatility, and both losses would rank portfolios alike; real
#     returns have fatter tails
# - Check whether optimizing the tail changes the fronts, the picks, and the
#   test years

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year` of the figure, with `cost_bps` of Cell 5.1, seed 0, and 10,000
#     evaluations, as in Parts 4-5
#   - The CVaR stays daily: unlike the volatility, it has no rule that scales it
#     to a year. Its reference point is 0.06 a day, about the 40% yearly
#     volatility of the volatility reference
#
# - Three picks per fold
#   - `volatility front, Sharpe`: the pick of Part 5
#   - `CVaR front, Sharpe`: the same rule on the CVaR front, to see the effect
#     of the front alone
#   - `CVaR front, CVaR ratio`: the yearly return above the T-bill rate per
#     unit of CVaR, the pick of an investor who cares about crashes
#
# - Panels
#   - `Fronts`: both fronts of `test_year`, each point scored by both risks,
#     by volatility (left) and by CVaR (middle)
#   - `Weights`: the three picks of `test_year`, also as a table
#   - `Out-of-sample table`: means over the 15 test years, chained as in Part
#     5, with each test year's CVaR, against the baselines
#   - `Comments`: each front against the other by its own risk; the mean
#     weights of the picks; what each ETF does on SPY's worst days; the lead
#     of the CVaR-ratio pick; and `RandomSearch`'s picks

# %%
# Rerun the search with the CVaR loss, then compare the fronts and the picks.

test_year = 2023

num_missing = utils.fill_fronts_cache(returns, names, [0], [cost_bps], objective = "cvar")
train, _ = utils.split_fold(returns, test_year)
rf_train = utils.annualized_risk_free_rate(utils.split_fold(rf_monthly, test_year)[0])
cvar_fronts, cvar_picks = utils.cell7_1_get_fold_picks(train, rf_train, cost_bps = cost_bps)
cvar_hypervolumes, cvar_fold_picks = utils.cell7_1_compare_folds(returns, rf_monthly, cost_bps = cost_bps)
cvar_selectors = {**utils.cell7_1_get_selectors(cost_bps = cost_bps), **utils.get_baseline_selectors()}
cvar_metrics, cvar_daily = utils.evaluate_out_of_sample(returns, rf_monthly, cvar_selectors, cost_bps = cost_bps)
cvar_summary = utils.cell7_1_get_summary(cvar_metrics, cvar_daily)
crash_days = utils.cell7_1_get_crash_days(returns)
rs_picks = [utils.get_walk_forward_returns(returns, rf_monthly,
                                           utils.make_front_selector("RandomSearch", utils.MAIN_BUDGET, cost_bps, 0,
                                                                     objective = objective))[1]
            for objective in ["volatility", "cvar"]]

print(f"Ran {num_missing} missing CVaR optimizations.")
utils.cell7_1_plot_fronts({"volatility front": cvar_fronts["volatility"], "CVaR front": cvar_fronts["cvar"]},
                          cvar_picks, tickers, test_year)
display(cvar_fold_picks.loc[test_year].round(3))
display(cvar_summary.round(4))
# Each front against the other, by each front's own risk.
own_wins = {risk: (cvar_hypervolumes[f"{risk}_front_by_{risk}"] > cvar_hypervolumes[f"{other}_front_by_{risk}"]).sum()
            for risk, other in [("volatility", "cvar"), ("cvar", "volatility")]}
gaps = cvar_hypervolumes["cvar_front_by_cvar"] / cvar_hypervolumes["volatility_front_by_cvar"] - 1
print(f"By its own risk, the volatility front has the larger hypervolume in {own_wins['volatility']} of "
      f"{len(cvar_hypervolumes)} folds, and the CVaR front in {own_wins['cvar']}; measured by CVaR, the CVaR "
      f"front's lead runs from {gaps.min():+.1%} to {gaps.max():+.1%}.")
mean_weights = cvar_fold_picks[tickers].groupby(level = "rule").mean()
print("Mean weights over the folds, volatility pick -> CVaR-ratio pick: "
      + ", ".join(f"{ticker} {mean_weights.loc['volatility front, Sharpe', ticker]:.1%} -> "
                  f"{mean_weights.loc['CVaR front, CVaR ratio', ticker]:.1%}" for ticker in tickers) + ".")
print("On SPY's worst 5% of days, the mean return of each ETF: "
      + ", ".join(f"{ticker} {value:+.2%}" for ticker, value in crash_days["mean_return"].items()) + ".")
lead = cvar_metrics["sharpe"]["CVaR front, CVaR ratio"] - cvar_metrics["sharpe"]["volatility front, Sharpe"]
print(f"Test-year Sharpe, CVaR-ratio pick minus volatility pick: {lead.mean():+.3f} on average, with a standard "
      f"error of {lead.std() / np.sqrt(len(lead)):.3f}, ahead in {(lead > 0).sum()} of {len(lead)} years; "
      f"without {lead.idxmax()} ({lead.max():+.3f}), {lead.drop(lead.idxmax()).mean():+.3f}.")
num_same = (rs_picks[0][tickers].astype(float) - rs_picks[1][tickers].astype(float)).abs().sum(axis = 1).lt(1e-12).sum()
print(f"RandomSearch picks the same portfolio by Sharpe from both of its fronts in {num_same} of "
      f"{len(rs_picks[0])} folds.")

# %% [markdown]
# **Guided usage**
# - Read the two left panels
#   - Observe the two fronts on top of each other, by either risk: the CVaR
#     moves almost in step with the volatility, so both losses rank
#     portfolios nearly alike
#   - Observe, in the comments, each front larger by its own risk in only 8
#     (volatility) and 7 (CVaR) of 15 folds; measured by CVaR, the CVaR
#     front's lead runs from -5.4% to +3.4%: no consistent winner
# - Read the weights panel and the table of 2023 picks
#   - Observe the CVaR-ratio pick hold less DBC (21.1% against 34.0%), and
#     more SPY (34.5% against 24.4%) and IEF (4.6% against 0.5%)
# - Read the comments on the mean weights and on SPY's worst days
#   - Observe the CVaR picks move from corporate bonds (LQD, 15.1% to 11.4%)
#     and commodities (DBC, 5.0% to 3.5%) to government bonds (IEF, 25.6% to
#     28.5%), with about as much in bonds overall
#   - Observe why: on SPY's worst 5% of days, TLT gained 0.89% and IEF 0.42% on
#     average, while LQD lost 0.15% and DBC 1.41%. The tail of a mix depends on
#     what its parts do on the same bad days, which no single ETF's CVaR shows
# - Read the out-of-sample table
#   - Observe the test-year CVaR unchanged at 1.1% a day for all three picks:
#     a smaller tail on the training window did not carry over; min variance,
#     the lowest-risk baseline, has the smallest tail, 0.69% a day
#   - Observe Sharpe ratios of 0.969, 0.997, and 1.014, and in the comments the
#     lead of the CVaR-ratio pick: +0.045 with a standard error of 0.029 over
#     the 15 years, about half of it from 2023 alone. Too small to tell from
#     noise, and seed 0 was the lowest of the five seeds of Cell 6.1, while
#     the CVaR runs have one seed
#   - Observe `RandomSearch` pick the same portfolio from both of its fronts
#     in 15 of 15 folds: it draws its candidates without looking at the
#     losses, so only the filter of the front changes, and the
#     highest-Sharpe candidate sits on both
# - In short, with these ETFs, optimizing the 95% CVaR in place of the
#   volatility barely changes the fronts, the picks, or the test years: the
#   choice of volatility in Parts 4-6 costs nothing, so this bonus also checks
#   the robustness of Part 5

# %% [markdown]
# **Implementation** `utils.cvar(returns, alpha=0.95)`
# - Averages the returns at or below their 5% quantile, from
#   `numpy.quantile()`, with the sign flipped, so a loss is positive
# - `portfolio_losses(..., objective="cvar")` takes it from the simulated net
#   daily returns, with the drift and the costs, in place of the volatility
#   formula
# - `run_optimizer()`, `load_or_run_fronts()`, and `fill_fronts_cache()` pass
#   `objective` on: `OBJECTIVE_COLUMNS` names the losses,
#   `OBJECTIVE_REFERENCES` holds the reference point, and the CVaR runs are
#   cached under their own names, while the volatility runs keep theirs
# - `select_max_sharpe(..., ratio=cvar_ratio)` scores each point with
#   `cvar_ratio()` in place of `sharpe_ratio()`
# - `cell7_1_compare_folds()` scores both fronts by both risks with
#   `cell7_1_add_other_risk()`; `cell7_1_get_summary()` adds the test-year CVaR
#   to the metrics of Part 5

# %%
hintros.print_obj_info(utils.cvar)

# %% [markdown]
# ## Cell 7.2: Maximum Drawdown as a Third Objective
#
# **Goal**
# - Add the maximum drawdown (the deepest fall below a running peak, Cell 5.2)
#   as a third loss, so the front becomes a surface in three dimensions
#   - The volatility ignores the order of the days; the drawdown follows the
#     path, so a long string of losses counts more than the same losses
#     scattered
# - With three losses, a portfolio is dominated only if another is no worse on
#   all three: more portfolios stay on the front
# - See how picking one point changes with three objectives

# %% [markdown]
# **Description**
# - Inputs
#   - `test_year` of the figure, with `cost_bps` of Cell 5.1, seed 0, and 10,000
#     evaluations, for both optimizers; the drawdown's reference point is 0.80
#   - These 30 runs take about 37 minutes in 15 processes: for each candidate,
#     Nevergrad recomputes the volume of the front, which keeps growing
#
# - Three picks per fold
#   - `2 losses, Sharpe`: the pick of Part 5
#   - `3 losses, Sharpe`: the same rule on the three-loss front
#   - `3 losses, Calmar`: the yearly return above the T-bill rate per unit of
#     drawdown depth, a rule that uses the third loss; its denominator is a
#     single event per window, the worst fall
#
# - Panels
#   - `Projections`: the three-loss front of `test_year` seen from three sides,
#     each colored by the third loss, with the three picks
#   - `Picks table`: the three picks of `test_year`, with their training
#     drawdown
#   - `Out-of-sample table`: means over the 15 test years, chained as in Part
#     5, with the worst drawdown of the whole 2011-2025 path
#   - `Comments`: the two ends of the front; front sizes and volumes; the
#     training drawdown of the picks; the lead of the Calmar pick

# %%
# Rerun the search with three losses, then compare the fronts and the picks.

test_year = 2023

num_missing = utils.fill_fronts_cache(returns, names, [0], [cost_bps], objective = "drawdown")
train, _ = utils.split_fold(returns, test_year)
rf_train = utils.annualized_risk_free_rate(utils.split_fold(rf_monthly, test_year)[0])
drawdown_fronts, drawdown_picks = utils.cell7_2_get_fold_picks(train, rf_train, cost_bps = cost_bps)
drawdown_table, drawdown_fold_picks = utils.cell7_2_compare_folds(returns, rf_monthly, cost_bps = cost_bps)
drawdown_selectors = {**utils.cell7_1_get_selectors(rules = utils.CELL7_2_RULES, cost_bps = cost_bps),
                      **utils.get_baseline_selectors()}
drawdown_metrics, drawdown_daily = utils.evaluate_out_of_sample(returns, rf_monthly, drawdown_selectors,
                                                                cost_bps = cost_bps)
drawdown_summary = utils.cell7_2_get_summary(drawdown_metrics, drawdown_daily)

print(f"Ran {num_missing} missing three-loss optimizations.")
front_3 = drawdown_fronts["drawdown"]
utils.cell7_2_plot_projections(front_3, drawdown_picks, test_year)
display(drawdown_fold_picks.loc[test_year].round(3))
display(drawdown_summary.round(4))
# The two ends of the front: the lowest volatility and the shallowest drawdown.
print("\n".join(f"{label}: volatility {point['volatility']:.1%}, max drawdown {point['max_drawdown']:.1%}, "
                f"bonds (TLT, IEF, LQD) {point[['TLT', 'IEF', 'LQD']].sum():.0%}, SPY {point['SPY']:.0%}; deepest on "
                + str(utils.drawdown(utils.simulate_portfolio(train, point[tickers].to_numpy(dtype = float),
                                                              rebal_freq = point["rebal"],
                                                              cost_bps = cost_bps)[0]).idxmin().date()) + "."
                for label, point in [("Lowest volatility", front_3.loc[front_3["volatility"].idxmin()]),
                                     ("Shallowest drawdown", front_3.loc[front_3["max_drawdown"].idxmax()])]))
sizes = drawdown_table.filter(like = "_size_").median()
print("Median front size over the folds, two -> three losses: "
      + ", ".join(f"{name} {sizes[f'{name}_size_2']:.0f} -> {sizes[f'{name}_size_3']:.0f}" for name in names)
      + f"; NGOpt's three-loss front is larger in "
      f"{(drawdown_table['NGOpt_size_3'] > drawdown_table['NGOpt_size_2']).sum()} of {len(drawdown_table)} folds.")
volume_gap = drawdown_table["NGOpt_volume_3"] / drawdown_table["RandomSearch_volume_3"] - 1
print(f"NGOpt's three-loss front has the larger volume in {(volume_gap > 0).sum()} of {len(volume_gap)} folds, "
      f"by {volume_gap.mean():+.1%} on average ({volume_gap.min():+.1%} to {volume_gap.max():+.1%}).")
train_depth = -drawdown_fold_picks["max_drawdown"].groupby(level = "rule").mean()
print("Mean training drawdown depth of the picks: "
      + ", ".join(f"{rule} {depth:.1%}" for rule, depth in train_depth.items()) + ".")
print("\n".join(
    f"Test-year {metric}, Calmar pick minus two-loss pick: {lead.mean():+.3f} on average, standard error "
    f"{lead.std() / np.sqrt(len(lead)):.3f}, higher in {(lead > 0).sum()} of {len(lead)} years; without "
    f"{lead.abs().idxmax()} ({lead[lead.abs().idxmax()]:+.3f}), {lead.drop(lead.abs().idxmax()).mean():+.3f}."
    for metric, lead in [(metric, drawdown_metrics[metric]["3 losses, Calmar"]
                          - drawdown_metrics[metric]["2 losses, Sharpe"]) for metric in ["sharpe", "max_drawdown"]]))

# %% [markdown]
# **Guided usage**
# - Read the left panel
#   - Observe a thick band instead of a line: points below the two-loss edge
#     stay on the front because no point beats them on all three losses
# - Read the right panel and the first two comments
#   - Observe the drawdown against the volatility as a U: the lowest-volatility
#     portfolio (7.1%, 67% in bonds) fell 16.3%, deepest on 2022-10-20, after
#     bonds had slid for months; the shallowest-drawdown one (9.1%, 41% in
#     bonds, 27% SPY) fell 14.7%, deepest on 2020-03-18, the COVID crash. A
#     mix of both suffered least from either fall
# - Read the front comments
#   - Observe the median `NGOpt` front grow from 122 to 204 points, larger in
#     11 of 15 folds: each run is a new search, so 4 folds end with fewer
#     points
#   - Observe `NGOpt`'s volume larger in 15 of 15 folds, by +6.8% on average:
#     the result of Cell 4.3 holds with three losses
# - Read the picks
#   - Observe the Calmar pick shallower on its training window: 9.8% on
#     average against 11.2% for the two-loss pick, and in 2023 17.4% against
#     19.8%, with more IEF (9.1%) and less SPY (19.4%)
# - Read the out-of-sample table and the last comments
#   - Observe the worst drawdown of the whole path at -19.1% for the Calmar
#     pick against -21.9%: one number per strategy, from one event, so it has
#     no error bar
#   - Observe the yearly drawdowns barely move, +0.002 with a standard error of
#     0.004, shallower in 9 of 15 years
#   - Observe a mean Sharpe of 0.874 against 0.969, higher in 10 of 15 years
#     but -1.644 in 2014: without 2014, +0.016, too small to tell from noise
#   - Observe the three-loss front picked by Sharpe (0.984) close to the
#     two-loss pick: the third loss mostly matters through the rule that uses
#     it
# - In short, a third loss gives more to choose from, and a pick with shallower
#   training drawdowns; out of sample, its yearly drawdowns barely change, and
#   picking by a single worst fall per window costs return in some years

# %% [markdown]
# **Implementation** `utils.calmar_ratio(returns, rf_annual)`
# - The yearly return above the T-bill rate per unit of the depth of
#   `max_drawdown()`
# - `portfolio_losses(..., objective="drawdown")` appends that depth, from the
#   simulated net daily returns, as a third loss; `OBJECTIVE_REFERENCES` gives
#   it a reference of 0.80, above the deepest single-ETF fall in any training
#   window (VNQ, 73%), and the tables store `max_drawdown` with its own sign
# - `hypervolume()` measures a front of any number of losses with Nevergrad's
#   `HypervolumeIndicator`; for two losses it equals `hypervolume_2d()`
# - `cell7_2_compare_folds()`, `cell7_2_get_summary()`, and
#   `cell7_2_plot_projections()` build the panels

# %%
hintros.print_obj_info(utils.calmar_ratio)

# %% [markdown]
# ## Cell 7.3: Nevergrad, Optuna, and Ax for Hyperparameter Search
#
# **Goal**
# - Compare the three tools from a hyperparameter-search point of view: the
#   portfolio here plays the role of a model's hyperparameters, and the
#   training-window losses play the role of validation scores
# - References: `tutorials/Ax_Multi_Objective_Optimization/` (Ax, Bayesian
#   optimization) and the Fall 2025 class project
#   `UmdTask60_Fall2025_Optuna_Customer_Segmentation_Using_Clustering` (Optuna,
#   TPE); the Optuna rows are checked against Optuna 5.1

# %% [markdown]
# | | Nevergrad (this notebook) | Optuna | Ax |
# | :-- | :-- | :-- | :-- |
# | Search space | Declared up front by composing parameters: `ng.p.Dict` of an `ng.p.Array` and an `ng.p.Choice` (Cell 4.1) | Define-by-run: the objective calls `trial.suggest_float()`, `suggest_int()`, or `suggest_categorical()` as it runs, so the space can depend on earlier choices | Declared up front: `RangeParameterConfig` and choice configs, passed to `Client.configure_experiment()` |
# | Constraints | `register_cheap_constraint()`: a rule on the candidate, checked inside `ask()` before any evaluation (Cells 3.3 and 4.2: none of 10,000 candidates broke the cap) | `constraints_func` on the TPE or NSGA-II sampler: computed from a finished trial, so an infeasible trial still costs an evaluation | `outcome_constraints` on measured outputs, e.g., `"budget_spent <= ..."` in the Ax tutorial |
# | Several objectives | `tell()` a list of losses after a reference point, then `pareto_front()` (Cells 4.2 and 4.3); any number of losses (Cell 7.2) | `create_study(directions=[...])`, then `study.best_trials` | `configure_optimization(objective="-a, -b")`, then `get_pareto_frontier()` |
# | Algorithms | Evolutionary and other black-box methods; `NGOpt` picks one, here differential evolution, because there are two or more losses | TPE (tree-structured Parzen estimators) by default, also NSGA-II and others; pruners stop weak trials early | Bayesian optimization with BoTorch models, after quasi-random Sobol trials |
# | `ask`/`tell` | `optimizer.ask()` and `optimizer.tell(candidate, losses)` (`run_optimizer()`), or `minimize()` | `study.ask()` and `study.tell(trial, values)`, or `study.optimize(objective, n_trials)` | `client.get_next_trials()` and `client.complete_trial()` |
# | Cost per suggestion | Small: 10,000 two-loss evaluations take about 50 s here, mostly the simulator; with three losses, the front's bookkeeping grows (Cell 7.2) | Small with TPE | A model is fitted before each batch: suited to tens or hundreds of costly evaluations, as in the tutorial's 100 trials |

# %% [markdown]
# **Guided usage**
# - Match each row to its cell in this notebook
#   - E.g., the `ng.p.Dict` of Cell 4.1 against Optuna's `trial.suggest_*()`
#     calls and Ax's parameter configs
# - Read the constraints row with Cell 4.2 in mind
#   - A cap checked before evaluation costs nothing when a candidate breaks it;
#     a constraint computed after a trial pays for every rejected candidate
# - Read the cost row
#   - This problem has cheap evaluations (a few milliseconds of simulation)
#     and needs 10,000 per fold and 15 folds: Nevergrad and Optuna's TPE fit
#     it; Ax fits problems where each evaluation is expensive, such as
#     training a model, and a few hundred are all one can afford

# %% [markdown]
# # Summary: What the Results Show
#
# - `NGOpt` finds better fronts than `RandomSearch` at an equal budget: a
#   larger hypervolume on every fold with seed 0 (Cell 4.3), in 223 of 225
#   (cost, seed, fold) runs (Cell 6.1), and with three losses (Cell 7.2); with
#   two or more losses, `NGOpt` runs differential evolution
# - Its picks beat both baselines out of sample: a mean Sharpe of 0.97 against
#   0.69 (equal weight) and 0.77 (min variance) with seed 0 (Cell 5.2), and
#   0.985 $\pm$ 0.013 across five seeds at 10 basis points (Cell 6.1)
# - The lead survives the seeds and costs from 0 to 25 basis points, but it is
#   about one standard error of the 15 test years: a lucky seed is ruled out,
#   lucky years are not (Cell 6.1)
# - Simple portfolios that the 40% cap rules out ended 2011-2025 with more
#   wealth (100% SPY, a 60/40 mix reset each January), but picking them took
#   hindsight (Cell 5.4)
# - The bonuses change little: CVaR in place of volatility gives nearly the
#   same fronts and test-year tails (Cell 7.1); drawdown as a third loss gives
#   more choice and shallower training drawdowns, but no measurable
#   out-of-sample gain (Cell 7.2)
