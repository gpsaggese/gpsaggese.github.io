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
# - GP Saggese, [*Backtesting Complexity and Overfitting*](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/draft.Backtesting_Complexity.md#implementation-plan).
#   Milestone 1 specifies the range of candidate counts, the in-sample selection rule and the out-of-sample comparison.
# - Penn State, [*STAT 414*, §26.4](https://online.stat.psu.edu/stat414/Lesson26).
#   The Student t result gives the single-strategy Sharpe distribution under our Gaussian null.
# - Bailey, Borwein, López de Prado, and Zhu (2014), [*Pseudo-Mathematics and Financial Charlatanism*](https://carmamaths.org/resources/jon/backtest.pdf#page=9).
#   Proposition 2.1 approximates the expected maximum of $N$ independent standard normal draws for large $N$.
#
# **Related reading**
#
# - Bailey and López de Prado (2014), [*The Deflated Sharpe Ratio*](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).
#   This adjusts the assessment of a selected Sharpe ratio for multiple trials and non-normal returns.
# - Bailey, Borwein, López de Prado, and Zhu, [*The Probability of Backtest Overfitting* (2014 draft)](https://carmamaths.org/resources/jon/backtest2.pdf).
#   Cited in the course's [*Test-Time Search Overfitting* reading list](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/draft.Test_Time_Search_Overfitting.md#references).
#   Definition 2.2 asks how often the in-sample winner ranks below the out-of-sample median.
#   This notebook reports the mean Sharpe gap and does not estimate either DSR or PBO.
# - Shalev-Shwartz and Ben-David (2014), [*Understanding Machine Learning*](https://doi.org/10.1017/CBO9781107298019), §§4.2 and 26.1.
#   These sections cover generalization over finite classes and Rademacher complexity.
#   The fitted Sharpe curves here are descriptive.
# - Harvey, Liu, and Zhu (2016), [*… and the Cross-Section of Expected Returns*](https://doi.org/10.1093/rfs/hhv059).
#   Background on multiple testing when many related factors are examined.
# - Li, Liu, Liu, and Wei, [*Replicating and Digesting Anomalies in the Chinese A-Share Market*](https://doi.org/10.1287/mnsc.2023.4904).
#   Background for the planned A-share study, especially how stock selection and portfolio weights affect factor returns.
