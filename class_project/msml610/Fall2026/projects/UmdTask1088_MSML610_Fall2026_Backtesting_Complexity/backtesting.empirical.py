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
# Following my advisor's suggestion, I used the 361 archived A-share
# backtests per universe from my internship. How high could a search
# score under zero means? How did the 2020–2022 winners perform later?
# The baseline in each period is the mean of the 360 eligible fields'
# individual Sharpe ratios. A field can beat most peers yet trail the mean.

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
# The simulator targeted the top and bottom fifths at the second trading
# day's open after month-end. Each leg's net return uses its own prior
# equity. Adding the long and simulated short returns cancels the opposite
# index adjustments. Buys and covers cost 13 bp, sales and short sales
# 23 bp. There is no borrow fee. The files already include the trading
# costs, so we do not subtract them again.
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
# They averaged over valid observations at 35 eligible month-ends, then gave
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
# ### How stable was first place?
#
# As a retrospective check, omit one calendar month of training returns
# at a time. Keep the fitted directions fixed and rank the remaining days.
# The original winners stay fixed for the later evaluations.

# %%
stability = []
for pool, panel in training.items():
    months = panel.index.to_period("M")
    winner = winners.at[pool, "factor"]
    top_two = train_sharpe[pool].nlargest(2)
    retained = 0
    for month in months.unique():
        scores = utils.factor_sharpes(panel.loc[months != month]).sort_index()
        retained += int(scores.idxmax() == winner)
    stability.append({
        "universe": pool,
        "winner": winner,
        "runner_up": top_two.index[1],
        "lead": top_two.iloc[0] - top_two.iloc[1],
        "retained": retained,
        "months": months.nunique(),
    })
stability = pd.DataFrame(stability).set_index("universe")
display(stability.round(4))
stability.to_csv(output / "training_stability.csv")

# %% [markdown]
# The CSI 500 leader was only 0.0474 ahead of the runner-up and kept
# first place in 17 of 36 checks. The CSI 1000 leader was 0.5295 ahead
# and stayed first in all 36. This measures training rank stability.
#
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
# December 2022 wraps to January 2020. Keep 36 full blocks and the first
# seven days of a 37th. Use the same dates for every factor in both pools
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
# Its original Sharpe was 1.0433. This draw's difference was 1.7222.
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
# reference, including on the 16 cash days. This holds the training-fitted
# directions fixed. It cannot replay the earlier choice of signs.
#
# In each draw, recompute all 360 Sharpe ratios and keep the maximum in
# each universe. Compare that distribution with the observed training
# maximum. This adapts the centered resampling idea in
# [White (2000)](https://doi.org/10.1111/1468-0262.00152) to Sharpe scores.

# %%
centered = {pool: panel - panel.mean() for pool, panel in training.items()}
null_maxima = utils.centered_maxima(centered, train_days)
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
# ### Same cutoff or different winners?
#
# The two observed cutoffs differ. Compare both markets at Sharpe 2 first.
# Then ask what happens if the researcher can report the better market.
# The row maximum uses each synchronized draw once, even if both markets
# cross the threshold. These are retrospective readings of the same draws.

# %%
common_hits = (null_maxima >= 2).sum()
joint_hits = (null_maxima.max(axis=1) >= observed.max()).sum()
print("Hits at Sharpe 2 out of", len(null_maxima), common_hits.to_dict())
print(f"Either market at or above {observed.max():.4f}: "
      f"{joint_hits}/{len(null_maxima)} = {joint_hits / len(null_maxima):.2%}")

# %% [markdown]
# At 2, the frequencies are similar (8.10% and 7.50%). At each market's
# own winning score they are 81.00% and 5.85%. Allowing either market to
# reach the higher score gives 9.20%. None is the probability that a
# particular winner has no edge ([López de Prado and Fabozzi, 2026](https://doi.org/10.2139/ssrn.6450418)).
#
# ### Does the choice of block length matter?
#
# Keep 20 days for the main analysis. For a post hoc sensitivity check,
# restart the training stream for each alternative length. The threshold
# in each column is that market's original training maximum.

# %%
block_rates = {20: null_summary["share_at_or_above"]}
for length in (10, 40):
    indices = utils.circular_block_indices(
        n_days=len(periods["Training"]),
        block_size=length,
        draws=len(null_maxima),
        rng=np.random.Generator(np.random.PCG64(train_seed)),
    )
    maxima = utils.centered_maxima(centered, indices)
    block_rates[length] = (maxima >= observed).mean()
block_rates = pd.DataFrame(block_rates).T.sort_index().rename_axis("block_days")
display(block_rates.style.format("{:.2%}"))
block_rates.to_csv(output / "training_block_rates.csv")

# %% [markdown]
# The CSI 1000 rate ranges from 4.40% to 7.30%. Its precise position
# relative to 5% depends on the block length. The validation test below
# uses a different period and tests means across a family of 720 series.
# The original training adjustment and winners are unchanged.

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
# ### What explains the difference between the two winners?
#
# Look at both parts of Sharpe. Daily net means are in basis points (bp).
# Volatility is the sample standard deviation times $\sqrt{252}$, in percent.

# %%
rows = []
for pool, name in winners["factor"].items():
    for period, dates in periods.items():
        daily = returns[pool].loc[dates, name]
        rows.append({
            "universe": pool,
            "period": period,
            "factor": name,
            "mean_bp": daily.mean() * 10_000,
            "annual_vol_pct": daily.std(ddof=1) * np.sqrt(utils.TRADING_DAYS) * 100,
            "sharpe": utils.annualized_sharpe(daily.to_numpy()),
        })
winner_risk = pd.DataFrame(rows).set_index(["universe", "period"])
display(winner_risk.round(4))
winner_risk.to_csv(output / "winner_risk.csv")

# %% [markdown]
# From validation to 2025, the CSI 1000 winner's daily mean rose from
# 2.95 to 4.33 bp and annualized volatility fell from 13.65% to 6.92%.
# The CSI 500 winner's volatility fell too, but its mean turned negative.
# For context, read the same two fields in each universe without reselecting.

# %%
display(holdout_sharpe.loc[winners["factor"].tolist()].round(4))

# %% [markdown]
# Both fields scored higher in the CSI 1000 in 2025. The returns alone
# cannot separate the effects of constituents, exposures and market conditions.
#
# ### Why did the CSI 500 curve turn down?
#
# At $N=100$, the training leader wins whenever it enters the subset.
# For subsets without it, renormalize the remaining winning probabilities.
# This accounts for every subset without using later returns to select fields.

# %%
leader = winners.at["CSI500", "factor"]
probabilities = weights["CSI500"].loc[100]
included = probabilities[leader]
other = probabilities.drop(leader)
scores_2025 = holdout_sharpe["CSI500"]
without = (other / other.sum()).dot(scores_2025.loc[other.index])
with_leader = scores_2025[leader]
mixture = included * with_leader + (1 - included) * without
print(f"With {leader} ({included:.2%}): {with_leader:.4f}")
print(f"Without it ({1 - included:.2%}): {without:.4f}")
print(f"Mean winner Sharpe at N=100: {mixture:.4f}")

# %% [markdown]
# As the search grows from 100 to 360 fields, the weight on `q_score`
# rises from 27.78% to 100%. The 2025 mean falls from 0.428 to −0.556
# even though the mean training score rises by 0.067.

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
#   mean fell further, from 0.1182 to −0.3948. The observed lead was
#   1.9718 versus 1.9422 in training. The validation tests concern daily
#   means. They do not test whether this Sharpe difference persisted.
# - The fixed adjustments reduced absolute error in both cases. They
#   still missed by 0.5408 and 0.3563. Two related universes and one year
#   cannot establish how well the adjustment works in general.
# - Counting each distinct training path once shifted the 2025 curves by
#   at most 0.0718 and 0.0242 across the nine comparable sizes.

# %% [markdown]
# ## Milestone 3.1 — How well can the return paths fit random signs?
#
# Hold the $T$ training days and $N$ candidate paths fixed. Give each day
# an independent fair sign $\sigma_t \in \{-1,+1\}$, shared across all
# fields. For each sign pattern, take the largest signed daily mean,
# then average over the signs. [Massart's finite-class lemma](https://pages.cs.wisc.edu/~kandasamy/courses/25fall-cs861/lectures/tengyu_ma_notes.pdf#page=37)
# bounds this empirical Rademacher complexity without simulating signs.
#
# $$
# \widehat{\mathfrak R}_T
# =\mathbb E_\sigma\!\left[\max_{j\le N}
# \frac{1}{T}\sum_{t=1}^T \sigma_t r_{tj}\right]
# \le \underbrace{\max_{j\le N}\sqrt{\frac{1}{T}\sum_{t=1}^T r_{tj}^2}}_{\text{largest daily RMS}}
# \sqrt{\frac{2\ln N}{T}}.
# $$
#
# Use the original net returns in each universe, including the 16 initial
# cash days. Both RMS and the bound are in basis points per day (1 bp = 0.0001).

# %%
bounds = pd.DataFrame.from_dict(
    {pool: utils.rademacher_bound(panel) for pool, panel in training.items()},
    orient="index",
).rename_axis("universe")
display(bounds.round(6))
bounds.to_csv(output / "rademacher_bounds.csv")

# %% [markdown]
# The bounds are **17.40 bp/day for CSI 500** and **15.84 bp/day for CSI 1000**.
# Both multiply the largest root mean square (RMS) return by 0.127251.
# `analyst_fy12p` and `ret_m` set the two bounds, while `q_score` and
# `profit_trend` won on Sharpe. The higher CSI 500 bound reflects a
# larger RMS. It cannot establish more overfitting.
# Exact copies leave each signed maximum unchanged but can loosen the bound.
#
# ## Milestone 3.2 — Why does search add a log term?
#
# For the [Lesson 5.1 VC argument](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/msml610/lectures_source/Lesson05.1-Learning_Theory.smd#L1170-L1195),
# assume $T$ i.i.d. observations, binary rules and 0–1 loss. The growth
# function $m_j(k)$ is the maximum number of label patterns that class
# $\mathcal H_j$ can produce on $k$ points. Its VC dimension is the largest
# $k$ with $m_j(k)=2^k$. For $N$ prespecified classes, the number of
# patterns in their union cannot exceed the sum of their counts.
#
# $$
# \mathcal H=\bigcup_{j=1}^{N}\mathcal H_j,\qquad
# m_{\mathcal H}(2T)\le\sum_{j=1}^{N}m_j(2T)\le N m_*,
# \qquad m_*=\max_j m_j(2T).
# $$
#
# Write $\widehat L_T$ for the training error and $L$ for the population
# error. The lecture's VC inequality applies to the entire union.
#
# $$
# \Pr\!\left(\sup_{h\in\mathcal H}|L(h)-\widehat L_T(h)|>\epsilon\right)
# \le 4m_{\mathcal H}(2T)e^{-T\epsilon^2/8}
# \le 4N m_* e^{-T\epsilon^2/8}.
# $$
#
# Set the last expression to $\delta$ with $0<\delta<1$ and solve for
# $\epsilon$. With probability at least $1-\delta$, the bound holds for
# every rule, including the training winner $\hat h$.
#
# $$
# |L(\hat h)-\widehat L_T(\hat h)|
# \le \sqrt{\frac{8}{T}\left[\ln\frac{4m_*}{\delta}+\ln N\right]}.
# $$
#
# **Where does VC dimension enter?** Suppose each class has VC dimension
# at most $d$, with $1\le d\le 2T$. Applying [Sauer's lemma](https://arxiv.org/pdf/2603.07388#page=5)
# to each class on $2T$ points and bounding the binomial sum gives
#
# $$
# m_* \le \sum_{i=0}^{d}\binom{2T}{i}
# \le \left(\frac{2eT}{d}\right)^d.
# $$
#
# Substitute $\ln m_*\le d\ln(2eT/d)$ into the previous bound. The
# logarithm separates the cost of searching $N$ classes from the
# complexity within each class.
#
# $$
# |L(\hat h)-\widehat L_T(\hat h)|
# \le \sqrt{\frac{8}{T}\left[
# \underbrace{d\ln(2eT/d)}_{\text{within class}}
# +\underbrace{\ln N}_{\text{search}}
# +\underbrace{\ln(4/\delta)}_{\text{confidence}}
# \right]}.
# $$
#
# This bounds a classification error gap. A separate [VC dimension bound](https://arxiv.org/pdf/2603.07388#page=6)
# gives $\mathrm{VC}(\mathcal H)=O(d+\ln N)$. This supports the
# [project's intuition](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Backtesting_Complexity.md#formalization)
# behind $VC_{\mathrm{eff}}=d+\log N$. Repeating the same class leaves
# its VC dimension unchanged, so the equality cannot hold in general.
#
# In the simulation, the mean Sharpe gap fit $\sqrt{\ln N}$ slightly
# better than $\ln N$ ($R^2$ of 0.982 vs. 0.973). This is consistent with
# a Gaussian approximation to the simulated $t$ scores. The fit is descriptive.
# The 360 A-share fields give the size of our search. Their count alone
# cannot determine $d$. Factor signs were fitted in training and returns
# can be serially dependent. The fixed-matrix Rademacher bound still holds,
# but neither bound gives a Sharpe deduction or a guarantee for future returns.

# %% [markdown]
# ## Revision history
#
# The audit flagged the timing issue before the initial 361-factor run.
# After seeing the training ranks, we applied the exclusion and reran
# training with 360 factors before evaluating the later periods.
# The centered training comparison and September sensitivity check were
# added after exploration of the validation results. Neither changes the
# 2025 evaluation rule. After reviewing 2025 I checked block length,
# training rank stability and the common and joint cutoffs. The winner
# breakdowns use the original rankings and the same daily returns.
