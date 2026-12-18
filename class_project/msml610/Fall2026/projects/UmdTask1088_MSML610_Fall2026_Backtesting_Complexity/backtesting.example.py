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
# # Search size and backtest overfitting
#
# How does the apparent advantage of the best backtest change as we test
# more strategies when every strategy has zero expected excess return?
# In each trial, we evaluate the winner of the first $N$ candidates on
# a fresh sample. Candidate returns are independent across dates and
# strategies. All pools in a trial use the same underlying candidates.

# %%
from pathlib import Path

import backtesting_utils as utils
import matplotlib.pyplot as plt
from IPython.display import display

# %% [markdown]
# ## Simulate the search
#
# The API notebook starts with daily Gaussian returns. For the full grid,
# we can sample the same Sharpe distribution exactly. For $T$ independent
# Gaussian observations with mean zero, $\sqrt{T}\,\bar r/s$ follows a
# Student $t$ distribution with $T-1$ degrees of freedom. Consequently
# $\widehat{SR}=\sqrt{252/T}\,t_{T-1}$ in distribution. This shortcut depends
# on the Gaussian null and independence assumptions.
#
# The in-sample (IS) and out-of-sample (OOS) draws use separate random
# streams. Only the IS scores determine the winning strategy.

# %%
config = {
    "sizes": utils.SEARCH_SIZES,
    "trials": 2000,
    "train_days": 756,
    "test_days": 252,
    "seed": 1234,
}
summary = utils.simulate_search(**config)
display(summary.round(4))

# %% [markdown]
# ## Estimate the search penalty
#
# The gap is the winner's IS Sharpe minus that same winner's OOS Sharpe.
# At each $N$, the interval is the trial mean plus or minus 1.96 Monte
# Carlo standard errors of the paired differences. These are pointwise
# intervals for the mean. Individual winners vary much more.

# %%
fits = utils.fit_gap(summary)
display(fits.round(5))

# %%
figure = utils.plot_search(summary, fits, trials=config["trials"])
output = Path("results")
output.mkdir(exist_ok=True)
figure.savefig(output / "synthetic_search.png", dpi=160)
summary.to_csv(output / "synthetic_summary.csv")
fits.to_csv(output / "synthetic_fits.csv")
plt.show()

# %% [markdown]
# ## How high can the best Sharpe get by chance?
#
# Let $F$ be the CDF of one scaled $t_{755}$ score. The maximum $M_N$
# is at most $x$ only when all $N$ scores are at most $x$. Independence gives
#
# $$
# P(M_N\le x)=F(x)^N,\qquad P(M_N>2)=1-F(2)^N.
# $$
#
# For the finite-sample expectation, divide the annualized Sharpe range
# $[-8,8]$ into bins of width 0.001. Normalize the scaled $t$ density at
# the midpoints to obtain the bin probabilities. Sum them to get $F$ at
# the edges. Weight each midpoint by the change in $F^N$ across its bin.
# Widening the grid to $[-10,10]$ and halving the width changed each
# expectation and exceedance probability by less than $10^{-6}$ here.
#
# Bailey et al. (2014, Eq. 3.1) also give a large-$N$ approximation.
# With $\Phi^{-1}$ the standard normal quantile and $\gamma\approx0.5772$
# Euler's constant, their formula for $T/252$ training years is
#
# $$
# E[M_N]\approx\sqrt{252/T}\left[
# (1-\gamma)\Phi^{-1}(1-1/N)+\gamma\Phi^{-1}(1-1/(eN))\right].
# $$
#
# At $N=1$ the expected score is zero by symmetry. Compare both benchmarks
# with the simulated mean **training** Sharpe of the winner.

# %%
theory = utils.synthetic_benchmarks(config["sizes"], config["train_days"])
comparison = summary[["mean_is"]].join(theory)
comparison["simulation_minus_theory"] = (
    comparison["mean_is"] - comparison["t_expected"]
)
display(comparison.round(6))
comparison.to_csv(output / "synthetic_theory.csv")

# %% [markdown]
# At $N=10{,}000$, the mean simulated winner scored 2.2319. The scaled
# $t$ distribution predicts 2.2357 and the normal approximation gives 2.2290.
# Under this null, a single strategy has a 0.0281% chance of exceeding 2.
# With 10,000 independent strategies that chance rises to 93.98%.
# The A-share factors are correlated, so the same probabilities do not apply.

# %% [markdown]
# ## Interpret the comparison
#
# - At $N=1$, no strategy selection occurs. The mean gap should be near zero.
# - As $N$ grows, the maximum IS score can only increase or stay constant.
#   Fresh OOS scores still have expectation zero under this model.
#
# ### Why fit the gap against $\log N$?
#
# The project proposes $VC_{\mathrm{eff}}(N) = VC(\mathcal H) + \log N$.
# If we hold $VC(\mathcal H)$ fixed, the extra complexity of testing $N$
# strategies instead of one is
#
# $$
# VC_{\mathrm{eff}}(N) - VC_{\mathrm{eff}}(1) = \log N.
# $$
#
# We fit the mean Sharpe gap against this search term. A fixed baseline
# would just shift the intercept. The fit does not estimate the VC dimension.
#
# We also fit $\sqrt{\log N}$ because the maximum of independent Gaussian
# scores grows roughly at that rate. The 13 candidate pools overlap, so
# their mean gaps are dependent. A high $R^2$ alone cannot confirm the
# proposed VC relationship.
#
# ## References
#
# **Sources for this experiment**
#
# - GP Saggese, [*Backtesting Complexity and Overfitting*](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Backtesting_Complexity.md#implementation-plan).
#   Milestone 1 specifies the range of candidate counts, the in-sample selection rule and the out-of-sample comparison.
# - Penn State, [*STAT 414*, §26.4](https://online.stat.psu.edu/stat414/Lesson26).
#   The Student t result gives the single-strategy Sharpe distribution under our Gaussian null.
# - NIST, [*t Distribution*](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3664.htm).
#   The numerical integral uses this density after scaling to annualized Sharpe.
# - Bailey, Borwein, López de Prado, and Zhu (2014), [*Pseudo-Mathematics and Financial Charlatanism*, p. 9](https://www.davidhbailey.com/dhbpapers/backtest-pseudo.pdf#page=9).
#   Proposition 2.1 gives the large-$N$ normal approximation. Equation (3.1)
#   scales it by the length of the backtest in years.
#
# **Related reading**
#
# - Bailey and López de Prado (2014), [*The Deflated Sharpe Ratio*](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).
#   This adjusts the assessment of a selected Sharpe ratio for multiple trials and non-normal returns.
# - Bailey, Borwein, López de Prado, and Zhu, [*The Probability of Backtest Overfitting* (2014 draft)](https://carmamaths.org/resources/jon/backtest2.pdf#page=9).
#   Cited in the course's [*Test-Time Search as Backtest Overfitting* reading list](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Test_Time_Search_Overfitting.md#references).
#   Definition 2.2 asks how often the in-sample winner ranks below the out-of-sample median.
#   This notebook reports the mean Sharpe gap and does not estimate either DSR or PBO.
# - Shalev-Shwartz and Ben-David (2014), [*Understanding Machine Learning*](https://doi.org/10.1017/CBO9781107298019), §§4.2 and 26.1.
#   These sections cover generalization over finite classes and Rademacher complexity.
#   The fitted Sharpe curves here are descriptive.
# - Harvey, Liu, and Zhu (2016), [*… and the Cross-Section of Expected Returns*](https://doi.org/10.1093/rfs/hhv059).
#   Background on multiple testing when many related factors are examined.
# - Li, Liu, Liu, and Wei, [*Replicating and Digesting Anomalies in the Chinese A-Share Market*](https://doi.org/10.1287/mnsc.2023.4904).
#   Background on how stock selection and portfolio weights affect A-share factor returns.
