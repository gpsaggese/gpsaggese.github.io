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
# # Measuring Human Ability to Predict Events: Good Judgment Project Study
#
# - End-to-end empirical evaluation of human forecasting skill, selection bias,
#   experimental-condition confounding, and aggregation on the four-year Good
#   Judgment Project (GJP v1.0) survey archive.
# - The analytical arc (following the four milestones of the research proposal):
#   - **Milestone 1**: Audit GJP v1.0 and build a leak-free 7-day forecast panel
#   - **Milestone 2**: Score candidates with binary Brier loss and Murphy (1973)
#     reliability / resolution decomposition
#   - **Milestone 3**: Estimate signal vs. luck (`tau`, `I^2`), effective
#     candidate count (`N_eff`), and selection-adjusted leaderboards
#   - **Milestone 4**: Evaluate persistence and Top-K cohort selection across
#     condition-stratified chronological splits (`Cond 1`, `Cond 4`, `Cond 5`,
#     and pooled)

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import os

import matplotlib.pyplot as plt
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
# ## 1. Milestone 1: Verified GJP v1.0 Forecast Panel and Experimental Conditions
#
# We load (or build and cache) the 7-day snapshot panel from verified Harvard
# Dataverse v1.0 raw CSVs. Notice the major experimental-condition shifts across
# tournament years: Condition 2 (crowd-visible) appears only in Year 1,
# Condition 5 (facilitated Superforecaster teams) starts in Year 2, and Year 4
# injects over 3,300 new MOOF individual participants (`1z`, `1r1`).

# %%
project_dir = os.path.dirname(os.path.abspath(utils.__file__))
data_dir = os.path.join(project_dir, "data")
panel, audit = utils.load_or_build_panel(data_dir, snapshot_days=7)

print(
    f"Verified GJP v1.0 ({audit['verified_files']} files): "
    f"{audit['all_survey_forecasters']:,} distinct forecasters, "
    f"{audit['all_survey_questions']:,} distinct questions across 4 years."
)
print(
    f"7-day binary panel: {audit['panel_pairs']:,} forecaster-question pairs "
    f"({audit['panel_forecasters']:,} forecasters, {audit['panel_questions']} questions; "
    f"dropped {audit['dropped_withdrawn_pairs']} withdrawals, "
    f"{audit['dropped_conflicting_pairs']} conflicts)."
)

# Inspect pair counts by tournament year and experimental condition group.
cond_table = pd.crosstab(panel["tournament_year"], panel["condition_group"])
cond_table.columns = [
    utils.CONDITION_LABELS.get(str(c), str(c)) for c in cond_table.columns
]
display(cond_table)

# %% [markdown]
# ## 2. Milestone 2: Brier Scores and Murphy Decomposition
#
# We examine the cleanest unconfounded human pool—Year 1 isolated individuals
# (`Cond 1`, zero team collaboration or crowd visibility)—and decompose each
# forecaster's Brier score into calibration error (`reliability`) and
# discrimination (`resolution`).

# %%
cond1_y1, _ = utils.split_by_years(
    panel.loc[panel["condition_group"] == "1"], [1], [2]
)
cond1_paired = utils.compute_crowd_excess(cond1_y1, min_crowd=10)
cond1_lb, cond1_summary = utils.fit_empirical_bayes_leaderboard(
    cond1_paired, min_questions=20, n_boot=2000, seed=605
)

display(
    cond1_lb[
        [
            "forecaster_id",
            "n_questions",
            "mean_brier",
            "reliability",
            "resolution",
            "mean_excess",
            "eb_excess",
            "p_unadj",
            "p_maxt",
        ]
    ]
    .head(10)
    .round(4)
)

# %%
# Highlight the top EB forecaster, highest-resolution candidate, and worst calibration outlier.
highlight_ids = [
    cond1_lb.iloc[0]["forecaster_id"],
    cond1_lb.sort_values("resolution", ascending=False).iloc[0]["forecaster_id"],
    cond1_lb.sort_values("reliability", ascending=False).iloc[0]["forecaster_id"],
]
fig_murphy = utils.plot_murphy_scatter(
    cond1_lb,
    title="Year 1 Isolated Individuals (Cond 1): Resolution vs. Reliability",
    highlight_ids=highlight_ids,
)
plt.show()
plt.close(fig_murphy)

# %% [markdown]
# ## 3. Milestone 3: Selection-Adjusted Leaderboards, `tau`, and `N_eff`
#
# Compare raw top ranks against heteroscedastic Empirical Bayes shrinkage and
# simultaneous 95% `max-t` lower bounds across three pools:
# 1. Isolated individuals (`Cond 1`, Year 1),
# 2. Superteams (`Cond 5`, Years 2-3), and
# 3. All conditions pooled (Years 1-3).
#
# Notice the huge gap between raw forecast correlation `N_eff(probability)`—which
# reflects shared news/question difficulty (`r = 0.75` among Superteams!)—and
# crowd-adjusted excess correlation `N_eff(excess)`. Under studentized
# `max-t` multiple-testing control, **zero individuals** survive at `alpha = 0.05`
# once search over the full pool is properly charged.

# %%
splits = [
    ("Cond 1 (Isolated): Y1 -> Y2", [1], [2], "1"),
    ("Cond 4 (Teams): Y1-2 -> Y3", [1, 2], [3], "4"),
    ("Cond 5 (Superteams): Y2-3 -> Y4", [2, 3], [4], "5"),
    ("All Pooled: Y1-3 -> Y4", [1, 2, 3], [4], None),
]

eval_results = {}
summary_rows = []
for label, tr_y, te_y, cg in splits:
    res = utils.evaluate_chronological_split(
        panel,
        tr_y,
        te_y,
        condition_group=cg,
        min_questions=20,
        top_k_values=(1, 5, 10, 25),
        n_boot=2000,
        seed=605,
    )
    eval_results[label] = res
    ts = res["train_summary"]
    pers = res["persistence"]
    summary_rows.append(
        {
            "split": label,
            "train_q": res["n_train_questions"],
            "test_q": res["n_test_questions"],
            "N_cand": ts["candidate_count"],
            "N_eff_prob": ts["n_eff_prob"],
            "N_eff_excess": ts["n_eff"],
            "tau": ts["tau"],
            "I2_skill": ts["i2_skill_share"],
            "sig_unadj": ts["n_sig_unadj"],
            "sig_bh": ts["n_sig_bh_fdr"],
            "sig_maxt": ts["n_sig_maxt"],
            "returners": pers["n_returners"],
            "spearman": pers["spearman_rho"],
            "mse_unpooled": pers["mse_unpooled_excess"],
            "mse_eb": pers["mse_eb_excess"],
        }
    )

summary_df = pd.DataFrame(summary_rows)
display(summary_df.round(4))

# %%
pooled_res = eval_results["All Pooled: Y1-3 -> Y4"]
fig_lb = utils.plot_selection_leaderboard(
    pooled_res["leaderboard"],
    pooled_res["train_summary"],
    top_n=15,
    title="GJP Years 1-3 Pooled: Unpooled Excess vs. EB Shrinkage & Max-t Bound",
)
plt.show()
plt.close(fig_lb)

# %% [markdown]
# ## 4. Milestone 4: Condition Confounding (Simpson's Paradox) and Top-K Aggregation
#
# ### 4.1 Simpson's Paradox in Persistence (`Y1-3 -> Y4`)
# Pooling all conditions produces an impressive Spearman persistence of `0.622`
# across the 120 returners. Stratifying by Superforecaster team membership
# (`Cond 5`) reveals that over half of that correlation is a between-condition
# artifact: within-group persistence is only `0.305` (never Superteam) and
# `0.199` (always Superteam).

# %%
simpson_df = utils.evaluate_persistence_by_condition(
    panel, [1, 2, 3], [4], min_questions=20
)
display(simpson_df.round(4))

# %% [markdown]
# ### 4.2 Out-of-Sample Top-K Cohorts vs. Comparable Peer Crowd
#
# Selecting `#1` or `Top-5` individuals suffers from severe attrition and
# winner's curse, losing to the peer crowd in every clean condition slice.
# In contrast, aggregating a broader Empirical Bayes cohort (`Top-25`) cuts
# variance and beats or matches the comparable peer crowd:
# - **Clean isolated individuals (`Cond 1: Y1 -> Y2`)**: `EB Top-25` achieves
#   `0.1667` vs. `0.1868` peer crowd (`+0.0201`), whereas `Top-5` loses badly
#   (`0.2803`).
# - **Superteams (`Cond 5: Y2-3 -> Y4`)**: The full Superteam crowd (`0.1043`)
#   is already elite; picking `#1` (`0.1570`) or `Top-5` (`0.1208`) hurts, while
#   `EB Top-25` (`0.1032`) slightly edges out the full Superteam crowd.

# %%
for label in (
    "Cond 1 (Isolated): Y1 -> Y2",
    "Cond 5 (Superteams): Y2-3 -> Y4",
    "All Pooled: Y1-3 -> Y4",
):
    print(f"\n=== {label} ===")
    pt = eval_results[label]["policy_table"]
    display(
        pt[
            [
                "method",
                "top_k",
                "active_members",
                "covered_questions",
                "cohort_brier",
                "peer_crowd_brier",
                "mean_excess_vs_crowd",
                "ci_low",
                "ci_high",
            ]
        ].round(4)
    )

# %% [markdown]
# ### 4.3 Visualizing Out-of-Sample Brier Loss Across Cohort Size `K`

# %%
fig_k, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
plot_splits = [
    ("Cond 1 (Isolated): Y1 -> Y2", axes[0]),
    ("Cond 5 (Superteams): Y2-3 -> Y4", axes[1]),
]
for label, ax in plot_splits:
    pt = eval_results[label]["policy_table"]
    crowd_brier = float(pt.loc[pt["method"] == "peer_crowd", "cohort_brier"].iloc[0])
    ax.axhline(
        crowd_brier,
        color="#222222",
        linestyle="--",
        linewidth=1.3,
        label=f"Peer crowd ({crowd_brier:.4f})",
    )
    for method, color, marker in (
        ("raw", "#d95f02", "o"),
        ("unpooled", "#7570b3", "^"),
        ("eb", "#1b9e77", "s"),
    ):
        sub = pt.loc[pt["method"] == method].dropna(subset=["cohort_brier"])
        ax.plot(
            sub["top_k"],
            sub["cohort_brier"],
            marker=marker,
            color=color,
            linewidth=1.8,
            label=method.upper(),
        )
    ax.set_xticks([1, 5, 10, 25])
    ax.set_xlabel("Selected cohort size (Top-K)")
    ax.set_ylabel("Out-of-sample Brier loss (lower is better)")
    ax.set_title(label)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

fig_k.suptitle(
    "Aggregation Beats Picking One Winner: Out-of-Sample Brier by Cohort Size",
    fontsize=12.5,
    fontweight="bold",
)
fig_k.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
plt.show()
plt.close(fig_k)
