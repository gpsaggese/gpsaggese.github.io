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
# # Measuring Forecasting Skill vs. Luck: Core API Walkthrough
#
# - This notebook demonstrates every core statistical primitive in
#   `forecast_skill_utils.py` on small, self-contained synthetic datasets
#   requiring no external downloads.
# - The pedagogical arc:
#   - Binary Brier scoring and exact Murphy (1973) decomposition
#   - Selection optimism under pure luck (`skill_sd = 0`) and multiple-testing FPR
#   - Finite-sample debiased effective candidate count (`N_eff`)
#   - Heteroscedastic Empirical Bayes shrinkage and detection power vs. track record

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
try:
    import helpers.hnotebook as hnotebook

    hnotebook.config_notebook()
except ImportError:
    pass

import forecast_skill_utils as utils

_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## 1. Proper Scoring and Exact Murphy (1973) Decomposition
#
# Raw Brier loss `(p - y)^2` combines three distinct components:
# `Brier = Reliability - Resolution + Uncertainty`.
# A constant base-rate forecaster achieves zero calibration error
# (`reliability = 0`) yet zero skill (`resolution = 0`), while an overconfident
# `0/1` forecaster pays a steep reliability penalty.

# %%
rng = np.random.default_rng(605)
n_events = 200
true_q = rng.choice([0.15, 0.35, 0.65, 0.85], size=n_events)
outcomes = rng.binomial(1, true_q)

archetypes = {
    "Base-rate forecaster": np.full(n_events, outcomes.mean()),
    "Skilled calibrated": np.clip(true_q + rng.normal(0.0, 0.05, n_events), 0.01, 0.99),
    "Overconfident 0/1 gambler": (true_q >= 0.5).astype(float),
}

murphy_rows = []
for name, probs in archetypes.items():
    d = utils.murphy_decomposition(probs, outcomes, n_bins=10)
    murphy_rows.append({"forecaster": name, **d})

murphy_df = pd.DataFrame(murphy_rows)[
    ["forecaster", "brier", "reliability", "resolution", "uncertainty"]
]
display(murphy_df.round(4))

# %% [markdown]
# ## 2. Selection Optimism and Multiple-Testing False Positives Under Pure Luck
#
# When `N` equally skilled forecasters (`skill_sd = 0.0`) forecast `n` shared
# events, picking the historical winner creates large illusory gains. Unadjusted
# single-forecaster tests reject ~100% of the time at `N >= 100`, and even
# parametric Bonferroni t-tests inflate at small `n` due to Brier-loss skewness.
# The studentized question-level pairs bootstrap (`max-t`) holds Type-I error
# near the nominal 5% level across the grid.

# %%
null_df = utils.simulate_selection_and_power(
    pool_sizes=(1, 10, 100, 500),
    history_lengths=(20, 50, 100, 200),
    skill_sd=0.0,
    shared_error_fraction=0.0,
    n_reps=300,
    n_boot=200,
    seed=605,
)
display(
    null_df[
        [
            "candidates",
            "training_questions",
            "mean_selection_optimism",
            "unadj_reject_rate",
            "bonf_reject_rate",
            "maxt_reject_rate",
        ]
    ].round(4)
)

# %% [markdown]
# ## 3. Effective Number of Independent Candidates (`N_eff`)
#
# Forecasters read the same news, so `N` nominal candidates represent fewer
# independent trials. Naive correlation-matrix eigenvalue counts collapse when
# `N > n_questions` (Marchenko-Pastur noise); `estimate_effective_candidates()`
# subtracts the finite-sample correlation variance floor so independent pools
# stay near `N` while correlated pools shrink smoothly toward `1`.

# %%
n_q_corr, n_c_corr = 50, 100
neff_rows = []
for rho in (0.0, 0.25, 0.50, 0.75, 1.0):
    shared = rng.normal(size=(n_q_corr, 1))
    private = rng.normal(size=(n_q_corr, n_c_corr))
    mat = np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * private
    paired_syn = pd.DataFrame(
        [
            {"question_id": f"q{q}", "forecaster_id": f"f{c}", "excess": mat[q, c]}
            for c in range(n_c_corr)
            for q in range(n_q_corr)
        ]
    )
    est = utils.estimate_effective_candidates(
        paired_syn, [f"f{c}" for c in range(n_c_corr)], value_col="excess"
    )
    theory = n_c_corr / (1.0 + (n_c_corr - 1.0) * rho ** 2)
    neff_rows.append(
        {
            "true_rho": rho,
            "n_nominal": n_c_corr,
            "n_eff_estimated": est["n_eff"],
            "n_eff_theory": theory,
            "mean_pairwise_corr": est["mean_pairwise_corr"],
        }
    )

display(pd.DataFrame(neff_rows).round(2))

# %% [markdown]
# ## 4. Empirical Bayes Shrinkage and Detection Power vs. Resolved Questions
#
# Under real between-forecaster skill dispersion (`skill_sd = 0.015` on the 0-1
# Brier scale, matching GJP's empirical `tau`), how many resolved questions are
# needed for a selection-adjusted `max-t` test to achieve 80% power? Notice that
# at short track records (`n = 20`), raw selection often picks high-variance
# lucky gamblers (`mean_true_winner_gain < 0`); reliable detection requires
# roughly 250-300 resolved questions.

# %%
power_df = utils.simulate_selection_and_power(
    pool_sizes=(10, 50, 200),
    history_lengths=(20, 50, 100, 200, 400),
    skill_sd=0.015,
    shared_error_fraction=0.0,
    n_reps=200,
    n_boot=200,
    seed=605,
)
display(
    power_df[
        [
            "candidates",
            "training_questions",
            "mean_apparent_gain",
            "mean_true_winner_gain",
            "winner_beats_median_rate",
            "maxt_reject_rate",
        ]
    ].round(4)
)

# %%
fig = utils.plot_optimism_and_power(null_df, power_df)
plt.show()
plt.close(fig)
