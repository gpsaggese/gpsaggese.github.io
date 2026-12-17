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
# How much of the gain from searching more factors carries forward?
# I selected winners in 2020–2022 and followed them through 2023–2024
# and 2025. I also used the same resampled dates to estimate selection
# bias and to see how high a search could score with zero mean returns.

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
# Each input contains daily returns after modeled trading costs for 361
# monthly rebalanced long-short portfolios. Each strategy ranks stocks
# on one field. A field can itself be a composite score. The files let
# us reproduce the search starting from the portfolio returns.
#
# The source for `pledge_ratio` uses reporting dates without checking when
# the figures became public. Drop that column from both panels on input.
# All periods use the same 360 factors. The original files remain intact.
# Both eventual winners, `q_score` and `profit_trend`, are vendor model
# scores. I could not verify their historical model versions, training
# cutoffs or release dates. The results describe this archived library.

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
# No later returns enter the training ranks, weights or bias estimates.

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
# trading days. The original backtests set each sign from the 2020–2022
# rank correlation between the field and subsequent 20-day stock returns.
# They averaged over eligible month-ends within each universe, then gave
# the two universes equal weight. The signs are already in the input returns.
# Keep them fixed, even when a factor's training Sharpe is negative.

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
# Every field has the same chance of entering a subset, so a category
# with more fields has more chances to enter. The weights describe
# winning probabilities for this library. We apply them to the same
# names in each later period, regardless of their subsequent ranks.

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
# Distinct training paths can still be highly dependent. Keep the same
# representatives when measuring the effect of duplicates in later years.

# %% [markdown]
# ## Milestone 2.4 — How much did selection inflate training Sharpe?
#
# Return to all 360 eligible factors per universe. Draw 20-day blocks of
# uncentered training returns with replacement. A block that runs past
# December 2022 wraps to January 2020. Keep 36 blocks and the first seven
# days of the last block. Use the same dates for every factor in both pools
# to preserve their joint moves and some short-term dependence. Twenty
# days approximates one month. A block can cross a rebalance date.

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
# The original scores already contain noise. Treating a lucky lead as a
# persistent advantage can make the adjustment too small. When one factor
# truly stands out, the adjustment can also overshoot. More draws reduce
# simulation noise but cannot recover a missing research history or a new
# market regime. See [Simon and Simon, §2.3](https://arxiv.org/pdf/1311.3709#page=7).

# %% [markdown]
# ## Milestone 2.4a — How high can 360 zero-mean factors score?
#
# Subtract each factor's own 727-day mean once, **before** resampling.
# Reuse the same training blocks across factors and universes. Dates move
# together, so related factors still tend to make similar bets. The blocks
# preserve some short-run dependence. The centered panel is a statistical
# reference, including on the 16 cash days.
#
# In each draw, recompute all 360 Sharpe ratios and keep the maximum in
# each universe. Compare that distribution with the observed training
# maximum. This adapts the centered resampling idea in
# [White (2000)](https://doi.org/10.1111/1468-0262.00152) to Sharpe scores.

# %%
null_maxima = pd.DataFrame(
    {
        pool: utils.bootstrap_winners(panel - panel.mean(), train_days)[
            "bootstrap_sharpe"
        ]
        for pool, panel in training.items()
    }
)
observed = winners["training_sharpe"]
null_summary = pd.DataFrame(
    {
        "observed": observed,
        "mean_max": null_maxima.mean(),
        "median_max": null_maxima.median(),
        "hits": (null_maxima >= observed).sum(),
        "draws": len(null_maxima),
    }
).rename_axis("universe")
null_summary["share_at_or_above"] = null_summary["hits"] / null_summary["draws"]
display(null_summary.round(4))
null_maxima.to_csv(output / "training_null_maxima.csv")
null_summary.to_csv(output / "training_null_summary.csv")
figure = utils.plot_null_maxima(null_maxima, observed)
figure.savefig(output / "training_null_maxima.png", dpi=160)
plt.show()

# %% [markdown]
# With zero means, 1,620 of 2,000 searches in CSI 500 matched or exceeded
# 1.1756. In CSI 1000 only 117 reached 2.0604. These frequencies depend
# on the fixed library and its return history. Inferring how likely a
# winner is to have no edge would require more information about the
# search process ([López de Prado and Fabozzi, 2026](https://doi.org/10.2139/ssrn.6450418)).
# We keep the estimates from 2.4 unchanged. The separate validation test
# in 2.5 uses a different period, statistic and family of 720 series.

# %% [markdown]
# ## Milestone 2.5 — Did the training gains carry forward?
#
# I previously explored 2023–2024 during my internship. Treat these 484
# days as exploratory validation. Keep the directions, rankings and
# selection probabilities from 2020–2022. For every subset, evaluate
# the same factor that won in training. Leave 2025 for the final check.
#
# The gap at $N$ is the training mean minus the validation mean. The
# incremental gap subtracts the gap at $N=1$, the random-factor baseline.
# It equals the training gain minus the validation gain.

# %%
validation = {
    pool: panel.loc[periods["Validation"]] for pool, panel in returns.items()
}
validation_sharpe = pd.DataFrame(
    {pool: utils.factor_sharpes(panel) for pool, panel in validation.items()}
)
curves = utils.search_gaps(weights, train_sharpe, validation_sharpe)
display(curves.xs(full_size, level="N").round(4))
curves.to_csv(output / "validation_search.csv")
figure = utils.plot_validation_search(curves)
figure.savefig(output / "validation_search.png", dpi=160)
plt.show()

# %% [markdown]
# ### Does the training-only duplicate rule change the validation curve?
#
# Reuse the representatives and weights from 2.3, even if the histories
# diverge in 2023–2024. Compare the same nine search sizes through 300.

# %%
unique_curves = utils.search_gaps(unique_weights, train_sharpe, validation_sharpe)
robustness = utils.compare_duplicate_paths(curves, unique_curves)
display(robustness["change"].unstack("universe").round(4))
robustness.to_csv(output / "validation_robustness.csv")

# %% [markdown]
# ### Is there evidence of a positive mean net return?
#
# Test $H_0: \mu \le 0$ against $\mu > 0$ at 5%. For each series divide
# its daily mean by the standard error of the circular block mean. Use
# all 484 starting positions to compute the variance of $U_{\ell,j}$,
# the sum of $\ell$ consecutive centered returns of factor $j$, wrapping
# within validation. For 24 full blocks and a four-day tail,
# the fixed standard error is
#
# $$
# SE_j = \frac{\sqrt{24\,\mathrm{Var}(U_{20,j})+
#                        \mathrm{Var}(U_{4,j})}}{484}.
# $$
#
# Center each return series at zero for this test. Resample the same days
# across both universes with the second random stream. In each draw compare
# a winner's observed statistic with its own null statistic (raw) and
# with the largest null statistic among all 720 series (adjusted).
# For either comparison, $p=(1+\mathrm{exceedances})/2001$.
#
# This conservative single-step comparison draws on the joint inference
# approach in [Romano and Wolf (2005)](https://doi.org/10.1111/j.1468-0262.2005.00615.x).
# We report just the two training winners. The tests concern their
# validation means. The rest of the search curves are descriptive.

# %%
joint_returns = pd.concat(validation, axis=1, names=["universe", "factor"])
tests = utils.joint_mean_test(
    joint_returns,
    block_size=20,
    draws=2000,
    rng=np.random.Generator(np.random.PCG64(validation_seed)),
)
winner_keys = list(winners["factor"].items())
selected_tests = tests.loc[winner_keys].droplevel("factor")
validation_results = correction[
    ["factor", "training_sharpe", "adjusted_sharpe"]
].copy()
full_pool = curves.xs(full_size, level="N")
validation_results["validation_sharpe"] = full_pool["oos_sharpe"]
validation_results = validation_results.join(selected_tests)
summary_columns = [
    "factor", "training_sharpe", "adjusted_sharpe", "validation_sharpe",
    "statistic", "p_raw", "p_adjusted",
]
display(validation_results[summary_columns].round(4))
validation_results.to_csv(output / "validation_winners.csv")

# %% [markdown]
# ### Reading the results
#
# The CSI 500 validation curve fell to −0.4330 at $N=100$ and recovered
# to 0.0022 at $N=360$. The CSI 1000 curve rose from −0.1196 to 0.5438.
# Both full searches improved on a negative random-factor baseline, but
# the improvements were smaller than in training. The incremental gaps
# were 1.0053 and 1.2788 Sharpe units.
#
# For CSI 1000, 257 of 2,000 draws matched or exceeded the observed
# statistic for `profit_trend` alone. In 1,987 draws, at least one of the
# 720 centered series reached that level. With the plus-one correction,
# the p-values are $258/2001$ and $1988/2001$. Neither training winner
# cleared the 5% threshold even before adjusting for multiple tests.
#
# The bias-adjusted training estimates were closer to the validation
# scores for both winners. This comparison is exploratory. We keep both
# winners and both estimates fixed for the 2025 evaluation.
#
# ### How much did seven trading days around September 24 matter?
#
# After reviewing validation, I checked the period around the
# [September 24 policy briefing](https://www.csrc.gov.cn/csrc/c106311/c7508374/content.shtml).
# The seven returns dated September 24 through October 9, 2024 run from
# the September 23 open to the October 9 open. They include the loss at the
# [October 8 reopening](https://www.sse.com.cn/disclosure/announcement/general/c/c_20240919_10762012.shtml)
# and the next day's rebound. I kept the two training winners and omitted
# seven recorded returns without rerunning the portfolios. Actual exposure
# can change between rebalances.

# %%
winner_returns = pd.DataFrame(
    {pool: validation[pool][name] for pool, name in winners["factor"].items()}
)
window = winner_returns.loc["2024-09-24":"2024-10-09"]
squared = (winner_returns - winner_returns.mean()) ** 2
event_check = pd.DataFrame(
    {
        "days_removed": len(window),
        "full_sharpe": utils.factor_sharpes(winner_returns),
        "without_window": utils.factor_sharpes(winner_returns.drop(window.index)),
        "squared_deviation_share": squared.loc[window.index].sum() / squared.sum(),
    }
).rename_axis("universe")
display(event_check.round(4))
event_check.to_csv(output / "validation_september_2024.csv")

# %% [markdown]
# Seven of 484 dates account for 45.3% and 71.0% of the two winners'
# full-period sums of squared deviations from their daily means. Dropping
# them raises the two Sharpe ratios to 0.4771 and 1.2313. Both still trail
# training. Removing those dates changes the mean, volatility and included
# costs. This post hoc check cannot isolate the policy effect. All main
# results retain all 484 days. Market conditions and estimation error can
# both matter ([Fabozzi and López de Prado, 2026, pp. 8–9](https://doi.org/10.1057/s41260-026-00471-1)).

# %% [markdown]
# ## Milestone 2.6 — Follow the original selections into 2025
#
# Use all 243 trading days, including positions carried across year-end.
# A factor chosen for a subset in 2020–2022 keeps its original direction
# and win probability. Both the full and deduplicated searches use only
# training information. The two later periods stay separate.

# %%
holdout_sharpe = pd.DataFrame(
    {
        pool: utils.factor_sharpes(panel.loc[periods["Holdout"]])
        for pool, panel in returns.items()
    }
)
holdout_curves = utils.search_gaps(weights, train_sharpe, holdout_sharpe)
display(holdout_curves.round(4))
holdout_curves.to_csv(output / "holdout_search.csv")
figure = utils.plot_time_check(curves, holdout_curves)
figure.savefig(output / "search_over_time.png", dpi=160)
plt.show()

# %% [markdown]
# The lower panels subtract the later gain from the training gain, each
# measured against a random factor. A positive gap means the improvement
# from a wider search was smaller in the later period.
#
# ### Did the training correction get closer?
#
# At N = 360 the winner has probability one. Take its 2025 Sharpe directly
# by name and compare the two fixed training estimates using absolute error.
# A year of returns gives a noisy estimate. I had seen some 2025 data
# in other research. I kept the winners and estimates fixed for this
# separate check, with no further tuning.

# %%
time_check = correction[["factor", "training_sharpe", "adjusted_sharpe"]].copy()
time_check["holdout_sharpe"] = pd.Series(
    {pool: holdout_sharpe.at[name, pool] for pool, name in winners["factor"].items()}
)
for estimate in ("training", "adjusted"):
    time_check[estimate + "_abs_error"] = (
        time_check[estimate + "_sharpe"] - time_check["holdout_sharpe"]
    ).abs()
display(time_check.round(4))
time_check.to_csv(output / "holdout_winners.csv")

# %% [markdown]
# ### Do the training duplicates matter in 2025?
#
# Keep the same alphabetic representatives even when their later returns
# differ. Compare only sizes available in both libraries, through N = 300.

# %%
unique_holdout = utils.search_gaps(unique_weights, train_sharpe, holdout_sharpe)
holdout_robustness = utils.compare_duplicate_paths(holdout_curves, unique_holdout)
display(holdout_robustness["change"].unstack("universe").round(4))
holdout_robustness.to_csv(output / "holdout_robustness.csv")

# %% [markdown]
# ### What changed in 2025?
#
# - CSI 500. The full search gained 1.1093 in training. In 2025, the
#   winner scored −0.5562, just below the random-factor mean of −0.5385.
# - CSI 1000. The winner fell from 2.0604 to 1.5770. The random-factor
#   mean fell even further, from 0.1182 to −0.3948. The winner's advantage
#   over that baseline actually grew by 0.0296.
# - The fixed adjustments reduced absolute error in both cases. They
#   still missed by 0.5408 and 0.3563. Two related universes and one year
#   cannot establish how well the adjustment works in general.
# - Counting each distinct training path once shifted the 2025 curves by
#   at most 0.0718 and 0.0242 across the nine comparable sizes.

# %% [markdown]
# ### Revision history
#
# The audit flagged the timing issue before the initial 361-factor run.
# After seeing the training ranks, we applied the exclusion and reran
# training with 360 factors before evaluating the later periods.
# The centered training comparison and September sensitivity check were
# added after exploration of the validation results. Neither changes the
# 2025 evaluation rule. The backtest disclosure table in the project README
# documents the scope of the search and earlier access to the data.
