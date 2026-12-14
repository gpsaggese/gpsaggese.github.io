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
# - Repeat the search with one factor per distinct training return path.
# - Estimate selection bias by repeating the full search on resampled days.

# %%
from pathlib import Path

import backtesting_utils as utils
import matplotlib.pyplot as plt
import numpy as np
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

# %% [markdown]
# ## Milestone 2.3 — Do repeated return paths affect the search?
#
# Two names with the same history give that path more chances to enter
# a random subset. For this check only, keep the alphabetically first name
# when all 727 training returns match exactly. Freeze the mapping separately
# for each universe. A high correlation alone never removes a factor.

# %%
representatives = pd.DataFrame(
    {
        pool: utils.training_representatives(panel)
        for pool, panel in training.items()
    }
)
representatives.to_csv(output / "training_representatives.csv")
unique_training = {
    pool: panel.loc[:, representatives[pool].unique()]
    for pool, panel in training.items()
}
for pool, names in representatives.items():
    group_sizes = names.value_counts()
    repeated = (group_sizes > 1).sum()
    print(f"{pool}: {len(group_sizes)} paths, {repeated} repeated groups")

# %% [markdown]
# ## Measure dependence before and after removing duplicates
#
# Use daily net returns and signed Pearson correlations. Take the upper
# triangle without the diagonal so each pair contributes once. The number
# of distinct paths can still overstate how many independent bets we have.

# %%
correlations = pd.DataFrame(
    [
        {"universe": pool, "sample": label, **utils.correlation_summary(panel)}
        for label, panels in [("all", training), ("unique", unique_training)]
        for pool, panel in panels.items()
    ]
).set_index(["universe", "sample"])
display(correlations.round(4))
correlations.to_csv(output / "training_correlations.csv")

# %% [markdown]
# ## Compare the same search sizes
#
# Use the nine common sizes up to 300. A search of 360 is impossible in
# the smaller pools. Recompute the probabilities with the smaller denominator
# and keep the original scores. A positive change means the mean winner's
# training Sharpe rose when each path had one entry.

# %%
common_sizes = utils.FACTOR_POOL_SIZES[:-1]
unique_weights = {}
comparisons = {}
for pool, panel in unique_training.items():
    scores = train_sharpe.loc[panel.columns, pool]
    unique_weights[pool] = utils.winner_probabilities(scores, common_sizes)
    reduced = unique_weights[pool].dot(scores)
    original = training_curve.loc[reduced.index, pool]
    comparisons[pool] = pd.DataFrame(
        {"all": original, "unique": reduced, "change": reduced - original}
    )
comparison = pd.concat(comparisons, names=["universe", "N"])
display(comparison["change"].unstack("universe").round(5))
comparison.to_csv(output / "training_robustness.csv")
figure = utils.plot_duplicate_effect(comparison)
figure.savefig(output / "training_robustness.png", dpi=160)
plt.show()

# %% [markdown]
# ## What changed?
#
# The largest absolute shifts were 0.0061 in the CSI 500 and 0.0172 in the
# CSI 1000. Neither training winner had a duplicate. At $N=300$, the chance
# of drawing the CSI 1000 winner rose from $300/360$ to $300/347$ when the
# repeated entries were removed. This helps explain the small upward shift.
#
# Identical paths such as `pct_change` and `ret_d` count once in this check.
# Even then, 270 and 387 pairs respectively have correlation at least 0.90.
# Distinct training paths can still be highly dependent. Whether the score
# differences persist in later periods is still open.

# %% [markdown]
# ## Milestone 2.4 — How much did selection inflate training Sharpe?
#
# Return to all 360 eligible factors per universe. Draw 20-day blocks of
# uncentered training returns with replacement. A block that runs past
# December 2022 wraps to January 2020. Keep 36 blocks and the first seven
# days of the last block. Use the same dates for every factor in both pools
# to preserve their joint moves and some short-term dependence.

# %%
train_seed, validation_seed = np.random.SeedSequence(1234).spawn(2)
train_days = utils.circular_block_indices(
    n_days=len(periods["Training"]),
    block_size=20,
    draws=2000,
    rng=np.random.Generator(np.random.PCG64(train_seed)),
)

# %% [markdown]
# ### Re-select a winner in each draw
#
# In draw $b$, let $j_b$ be the factor with the highest resampled Sharpe.
# Compare its score $S^*_{b,j_b}$ with its own original training score
# $S_{j_b}$. If a different factor wins the next draw, its reference score
# changes too. Keep the signed difference, even when it is negative.

# %%
draws = {
    pool: utils.bootstrap_winners(panel, train_days)
    for pool, panel in training.items()
}
trace = pd.concat(draws, names=["universe", "draw"])
display(trace.groupby(level="universe").head(2).round(4))
trace.to_csv(output / "bootstrap_draws.csv")

# %% [markdown]
# ### Adjust the original winner's score
#
# In the first CSI 500 draw, `cash_conversion_cycle` wins with 2.7655.
# Its original Sharpe was 1.0433, so this draw contributes 1.7222.
# The original winner, `q_score`, enters the final subtraction below.
#
# For the original training winner $w$, subtract the average optimism
# across draws. Its identity stays fixed for later evaluation.
#
# $$
# \widehat b = \frac{1}{B}\sum_{b=1}^B (S^*_{b,j_b}-S_{j_b}),
# \qquad S_{\mathrm{adj}} = S_w - \widehat b.
# $$
#
# This adapts [Tan, Simon and Witten, Algorithm 1](https://arxiv.org/pdf/1405.4251#page=4)
# to the highest rank using time blocks. The last column counts how often
# the original winner won again in the 2,000 draws.

# %%
correction = winners.copy()
correction["estimated_bias"] = trace["optimism"].groupby(level="universe").mean()
correction["adjusted_sharpe"] = (
    correction["training_sharpe"] - correction["estimated_bias"]
)
correction["times_reselected"] = pd.Series(
    {
        pool: (sample["factor"] == winners.at[pool, "factor"]).sum()
        for pool, sample in draws.items()
    }
)
display(correction.round(4))
correction.to_csv(output / "training_correction.csv")

# %% [markdown]
# The adjustment leaves the CSI 500 estimate near zero and the CSI 1000
# estimate at 1.22. A negative estimate is possible because the bias is
# an average over resampled winners and can exceed the observed maximum.
# We do not clip it or select a different factor.
#
# This estimates the average optimism of selecting the top rank from a
# fixed library. The bootstrap does not repeat the earlier choice of
# factor directions. The adjusted scores are estimates to compare with
# later observations. Re-selection counts describe stability under this
# sampling scheme and have no direct interpretation as p-values.
#
# ### Revision history
#
# The audit flagged the timing issue before the initial 361-factor run.
# After seeing the training ranks, we applied the exclusion and reran
# training with 360 factors before evaluating the later periods.
