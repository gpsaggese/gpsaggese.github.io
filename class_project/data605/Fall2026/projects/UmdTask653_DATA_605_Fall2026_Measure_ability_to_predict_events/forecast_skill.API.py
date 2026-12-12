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
# Self-contained synthetic walkthrough of every statistical primitive in
# `forecast_skill_utils.py` (no external data required):
# 1. Binary Brier scoring & exact Murphy (1973) decomposition
# 2. Selection optimism and multiple-testing FPR under pure luck (`skill_sd = 0`)
# 3. Finite-sample debiased effective candidate count (`N_eff`)
# 4. Detection power vs. resolved track record under real skill (`tau = 0.015`)
# 5. Question-difficulty confounding (2PL Brier-IRT) & Baron et al. extremization

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import helpers.hnotebook as hnotebook

    hnotebook.config_notebook()
except ImportError:
    pass

import forecast_skill_utils as utils

_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## 1. Proper Scoring and Exact Murphy (1973) Decomposition
#
# `Brier = Reliability - Resolution + Uncertainty`: a constant base-rate
# forecaster has zero calibration error and zero skill, while an overconfident
# `0/1` gambler incurs a steep reliability penalty.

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
murphy_df = pd.DataFrame([{"forecaster": k, **utils.murphy_decomposition(v, outcomes, n_bins=10)} for k, v in archetypes.items()])
display(murphy_df[["forecaster", "brier", "reliability", "resolution", "uncertainty"]].round(4))

# %% [markdown]
# ## 2. Selection Optimism & Multiple-Testing FPR Under Pure Luck
#
# Searching `N` equally skilled forecasters (`skill_sd = 0`) creates large
# illusory winner gains and ~100% unadjusted false positives at `N >= 100`.
# Studentized question-level pairs bootstrap (`max-t`) controls FPR near `5%`.

# %%
null_df = utils.simulate_selection_and_power(
    pool_sizes=(1, 10, 100, 500), history_lengths=(20, 50, 100, 200),
    skill_sd=0.0, n_reps=300, n_boot=200, seed=605,
)
display(null_df[["candidates", "training_questions", "mean_selection_optimism", "unadj_reject_rate", "bonf_reject_rate", "maxt_reject_rate"]].round(4))

# %% [markdown]
# ## 3. Effective Number of Independent Candidates (`N_eff`)
#
# Subtracting the finite-sample correlation variance floor prevents spurious
# collapse when `N > n_questions` while shrinking correlated pools toward `1`.

# %%
n_q_corr, n_c_corr = 50, 100
neff_rows = []
for rho in (0.0, 0.25, 0.50, 0.75, 1.0):
    mat = np.sqrt(rho) * rng.normal(size=(n_q_corr, 1)) + np.sqrt(1.0 - rho) * rng.normal(size=(n_q_corr, n_c_corr))
    syn = pd.DataFrame([{"question_id": f"q{q}", "forecaster_id": f"f{c}", "excess": mat[q, c]} for c in range(n_c_corr) for q in range(n_q_corr)])
    est = utils.estimate_effective_candidates(syn, [f"f{c}" for c in range(n_c_corr)])
    neff_rows.append({
        "true_rho": rho, "n_nominal": n_c_corr, "n_eff_estimated": est["n_eff"],
        "n_eff_theory": n_c_corr / (1.0 + (n_c_corr - 1.0) * rho ** 2),
        "mean_pairwise_corr": est["mean_pairwise_corr"],
    })
display(pd.DataFrame(neff_rows).round(2))

# %% [markdown]
# ## 4. Detection Power vs. Resolved Questions Under Real Skill
#
# Under realistic GJP-scale skill dispersion (`tau = 0.015`), reaching 80%
# `max-t` detection power requires ~250–300 resolved questions.

# %%
power_df = utils.simulate_selection_and_power(
    pool_sizes=(10, 50, 200), history_lengths=(20, 50, 100, 200, 400),
    skill_sd=0.015, n_reps=200, n_boot=200, seed=605,
)
display(power_df[["candidates", "training_questions", "mean_apparent_gain", "mean_true_winner_gain", "winner_beats_median_rate", "maxt_reject_rate"]].round(4))

fig = utils.plot_optimism_and_power(null_df, power_df)
plt.show()
plt.close(fig)

# %% [markdown]
# ## 5. Question-Difficulty Confounding (2PL Brier-IRT) & Crowd Extremization
#
# When forecasters selectively answer easier or harder questions, raw Brier
# tracks cherry-picking while EB and proper Brier 2PL-IRT recover true skill
# and question difficulty. Log-odds extremization removes crowd under-confidence.

# %%
confound = utils.simulate_difficulty_confound(n_forecasters=100, n_questions=160, skill_sd=0.015, cherry_pick_strength=2.5, seed=605)
display(confound["comparison"].round(4))
print(f"2PL-IRT question difficulty recovery (Spearman): {confound['question_difficulty_spearman']:.4f}")

p_under = 0.5 + 0.45 * (true_q - 0.5)
a_hat = utils.fit_extremizer(p_under, outcomes)
ext_demo = pd.DataFrame([
    {"aggregate": "Plain under-confident crowd", **utils.murphy_decomposition(p_under, outcomes)},
    {"aggregate": f"Extremized crowd (a={a_hat:.2f})", **utils.murphy_decomposition(utils.apply_extremizer(p_under, a_hat), outcomes)},
])
display(ext_demo[["aggregate", "brier", "reliability", "resolution", "uncertainty"]].round(4))
