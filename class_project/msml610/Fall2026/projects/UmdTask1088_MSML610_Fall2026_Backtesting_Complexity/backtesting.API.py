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
# # Selecting a strategy using its backtest
#
# Ten strategies have the same true Sharpe ratio of zero. Which one would
# we deploy based on the first three years, and what happens in year four?
# All returns are independent daily excess returns with 1% volatility.

# %%
import backtesting_utils as utils
import numpy as np
import pandas as pd
from IPython.display import display

# %% [markdown]
# ## Compute annualized Sharpe ratios
#
# Each row is one candidate. For each period, compute
# $\widehat{SR}=\sqrt{252}\,\bar r/s$ using the sample standard deviation
# with $T-1$ degrees of freedom. The out-of-sample returns are independent.

# %%
rng = np.random.default_rng(1234)
train = rng.normal(0, 0.01, size=(10, 756))
test = rng.normal(0, 0.01, size=(10, 252))
train_scores = utils.annualized_sharpe(train)
test_scores = utils.annualized_sharpe(test)

# %% [markdown]
# ## Freeze the winner before evaluating it
#
# Sort only by the in-sample column. The row index identifies the same
# candidate in the two time periods.

# %%
scores = pd.DataFrame({"IS Sharpe": train_scores, "OOS Sharpe": test_scores})
scores.index.name = "Candidate"
display(scores.sort_values("IS Sharpe", ascending=False).round(3))

# %%
winner = train_scores.argmax()
best_is, same_oos = utils.select_winners(
    train_scores[None, :], test_scores[None, :], [len(train_scores)]
)
print(f"Winner = {winner}")
print(f"Selected IS Sharpe = {best_is[0, 0]:.3f}")
print(f"Same winner's OOS Sharpe = {same_oos[0, 0]:.3f}")

# %% [markdown]
# A single winner can get lucky twice. The companion experiment repeats
# this selection process across independent trials and varies the pool size.
