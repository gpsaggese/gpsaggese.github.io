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
# # Strategy selection in Chinese A-share backtests
#
# - How much of the improvement from searching more factors carries forward?
# - Compute training Sharpe ratios, then compare the winners of searches
#   ranging from one to 360 eligible factors in each universe.

# %%
from pathlib import Path

import backtesting_utils as utils
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

# %% [markdown]
# ## Data checks and factor eligibility
#
# Each input contains 361 monthly rebalanced long-short portfolios. Rows are
# trading days and columns are factor returns after costs.
#
# The source for `pledge_ratio` uses reporting dates without checking when
# the figures became public. Drop that column from both panels on input.
# All periods use the same 360 factors. The original files remain intact.
# Release dates and model versions are still unverified for some fields.

# %%
data = Path("data")
returns = {
    pool: utils.load_factor_returns(data / f"{pool}_2020_2025.csv.gz").drop(
        columns="pledge_ratio"
    )
    for pool in ("CSI500", "CSI1000")
}
csi500, csi1000 = returns["CSI500"], returns["CSI1000"]
assert csi500.shape == csi1000.shape == (1454, 360)
assert csi500.index.equals(csi1000.index)
assert set(csi500.columns) == set(csi1000.columns)

# %% [markdown]
# ## Separate the periods by return date
#
# Positions carry over at year-end. We keep the first 16 cash days in 2020.
# The later periods appear here only to check the calendar.

# %%
periods = {
    "Training": csi500.loc["2020":"2022"].index,
    "Validation": csi500.loc["2023":"2024"].index,
    "Holdout": csi500.loc["2025"].index,
}
coverage = pd.DataFrame.from_dict(
    {
        label: (dates[0].date(), dates[-1].date(), len(dates))
        for label, dates in periods.items()
    },
    orient="index",
    columns=["First return", "Last return", "Trading days"],
)
display(coverage)

# %% [markdown]
# ## Milestone 2.1 — Compute training Sharpe for the 360 eligible factors
#
# Use $\sqrt{252}\,\bar r/s$ with the sample standard deviation across
# trading days. Factor directions were set using 2020–2022 data. Keep them
# fixed, including for factors whose training Sharpe is negative.

# %%
training = {
    pool: panel.loc[periods["Training"]] for pool, panel in returns.items()
}
train_sharpe = pd.DataFrame(
    {pool: utils.factor_sharpes(panel) for pool, panel in training.items()}
).sort_index()
train_sharpe.index.name = "factor"
print(f"{len(train_sharpe)} factors per universe, in alphabetical order")
display(train_sharpe.head().round(4))

# %% [markdown]
# Save all scores at full precision. Factors with identical training
# returns stay in the pool.

# %%
output = Path("results")
output.mkdir(exist_ok=True)
train_sharpe.to_csv(output / "training_sharpe.csv")

# %% [markdown]
# ## Milestone 2.2 — Who wins a search of size $N$?
#
# Draw $N$ factors uniformly without replacement. Pick the one with the
# highest training Sharpe, breaking exact ties alphabetically. For example,
# with four factors ranked A, B, C, D, there are six possible pairs.
# A wins three pairs, B wins two, C wins one, and D wins none.
#
# Among $M$ factors, rank $r$ wins when the other $N-1$ factors all come
# from the $M-r$ lower ranks. Its probability of winning is
#
# $$
# p_r(N) = \frac{\binom{M-r}{N-1}}{\binom{M}{N}}.
# $$
#
# The probabilities depend only on training ranks. Keep the factor names
# attached so the same weights can be used in later periods.

# %%
weights = {
    pool: utils.winner_probabilities(scores, utils.FACTOR_POOL_SIZES)
    for pool, scores in train_sharpe.items()
}

# %% [markdown]
# ## Average the winners' Sharpe ratios
#
# Multiply each factor's Sharpe by its probability of winning, then sum.
# This averages over all possible subsets without simulating any draws.
# At $N=1$ we get the mean of the 360 scores. At $N=360$ we get the maximum.

# %%
training_curve = pd.DataFrame(
    {pool: probs.dot(train_sharpe[pool]) for pool, probs in weights.items()}
)
display(training_curve.round(4))
figure = utils.plot_training_search(training_curve)
figure.savefig(output / "training_search.png", dpi=160)
training_curve.to_csv(output / "training_search.csv")
plt.show()

# %% [markdown]
# ## Freeze the two full-pool winners
#
# When all factors are included, one factor per universe wins with
# probability one. Keep its identity fixed for every subsequent evaluation.

# %%
full_size = len(train_sharpe)
winners = pd.DataFrame(
    {
        "factor": {
            pool: probs.loc[full_size].idxmax() for pool, probs in weights.items()
        },
        "training_sharpe": training_curve.loc[full_size],
    }
).rename_axis("universe")
display(winners.round(4))
winners.to_csv(output / "training_winners.csv")

# %% [markdown]
# A larger search can only raise or preserve the expected training maximum.
# Whether the gain persists is a separate question. The one-factor baseline
# already includes the choice of direction made in training.
#
# ### Revision history
#
# The audit flagged the timing issue before the initial 361-factor run.
# After seeing the training ranks, we applied the exclusion and reran
# training with 360 factors before evaluating the later periods.
