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
# End-to-end empirical study of forecasting skill, luck, selection bias,
# experimental-condition confounding, 2PL Brier-IRT, crowd extremization, and
# cross-domain transfer on the four-year Good Judgment Project (GJP v1.0)
# survey archive (Milestones 1–4).

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import os

import matplotlib.pyplot as plt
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
# ## 1. Milestone 1: Verified GJP v1.0 Forecast Panel & Experimental Conditions
#
# Loads (or automatically downloads, MD5-verifies, and caches) both the 7-day
# primary and 1-day sensitivity snapshots from Harvard Dataverse v1.0.

# %%
project_dir = os.path.dirname(os.path.abspath(utils.__file__))
data_dir = os.path.join(project_dir, "data")
raw_dir = os.path.join(data_dir, "raw")
panel, audit = utils.load_or_build_panel(data_dir, snapshot_days=7)
panel_1d, _ = utils.load_or_build_panel(data_dir, snapshot_days=1)

print(
    f"Verified GJP v1.0 ({audit['verified_files']} files): "
    f"{audit['all_survey_forecasters']:,} forecasters, {audit['all_survey_questions']:,} questions."
)
print(
    f"7-day binary panel: {audit['panel_pairs']:,} pairs "
    f"({audit['panel_forecasters']:,} forecasters, {audit['panel_questions']} questions; "
    f"dropped {audit['dropped_withdrawn_pairs']} withdrawals, {audit['dropped_conflicting_pairs']} conflicts)."
)

cond_table = pd.crosstab(panel["tournament_year"], panel["condition_group"])
cond_table.columns = [utils.CONDITION_LABELS.get(str(c), str(c)) for c in cond_table.columns]
display(cond_table)

# %% [markdown]
# ## 2. Milestone 2: Brier Scores and Murphy Decomposition
#
# On Year 1 isolated individuals (`Cond 1`, zero team or crowd visibility),
# Murphy decomposition separates discrimination (`resolution`) from calibration
# error (`reliability`).

# %%
cond1_y1, _ = utils.split_by_years(panel.loc[panel["condition_group"] == "1"], [1], [2])
cond1_lb, _ = utils.fit_empirical_bayes_leaderboard(
    utils.compute_crowd_excess(cond1_y1, min_crowd=10), min_questions=20, n_boot=2000, seed=605
)
display(cond1_lb[["forecaster_id", "n_questions", "mean_brier", "reliability", "resolution", "mean_excess", "eb_excess", "p_unadj", "p_maxt"]].head(10).round(4))

highlight_ids = [
    cond1_lb.iloc[0]["forecaster_id"],
    cond1_lb.sort_values("resolution", ascending=False).iloc[0]["forecaster_id"],
    cond1_lb.sort_values("reliability", ascending=False).iloc[0]["forecaster_id"],
]
fig_murphy = utils.plot_murphy_scatter(
    cond1_lb, title="Year 1 Isolated Individuals (Cond 1): Resolution vs. Reliability", highlight_ids=highlight_ids
)
plt.show()
plt.close(fig_murphy)

# %% [markdown]
# ## 3. Milestone 3: Empirical Bayes, `N_eff`, 2PL Brier-IRT & Selection Control
#
# Across all four chronological splits, we estimate skill dispersion (`tau`,
# `I^2`), debiased `N_eff`, multiple-testing survivors (`max-t`), and out-of-sample
# persistence for Empirical Bayes vs. weighted 2PL Brier-IRT.

# %%
splits = [
    ("Cond 1 (Isolated): Y1 -> Y2", [1], [2], "1"),
    ("Cond 4 (Teams): Y1-2 -> Y3", [1, 2], [3], "4"),
    ("Cond 5 (Superteams): Y2-3 -> Y4", [2, 3], [4], "5"),
    ("All Pooled: Y1-3 -> Y4", [1, 2, 3], [4], None),
]
eval_results, summary_rows = {}, []
for label, tr_y, te_y, cg in splits:
    res = utils.evaluate_chronological_split(
        panel, tr_y, te_y, condition_group=cg, min_questions=20,
        top_k_values=(1, 5, 10, 25), include_irt=True, n_boot=2000, seed=605,
    )
    eval_results[label] = res
    ts, pers = res["train_summary"], res["persistence"]
    summary_rows.append({
        "split": label, "train_q": res["n_train_questions"], "test_q": res["n_test_questions"],
        "N_cand": ts["candidate_count"], "N_eff_prob": ts["n_eff_prob"], "N_eff_excess": ts["n_eff"],
        "tau": ts["tau"], "I2_skill": ts["i2_skill_share"],
        "sig_unadj": ts["n_sig_unadj"], "sig_maxt": ts["n_sig_maxt"],
        "returners": pers["n_returners"], "rho_unp": pers["spearman_rho"], "rho_irt": pers["spearman_irt"],
        "mse_unp": pers["mse_unpooled_excess"], "mse_eb": pers["mse_eb_excess"],
    })
display(pd.DataFrame(summary_rows).round(4))

pooled_res = eval_results["All Pooled: Y1-3 -> Y4"]
fig_lb = utils.plot_selection_leaderboard(
    pooled_res["leaderboard"], pooled_res["train_summary"], top_n=15,
    title="GJP Years 1-3 Pooled: Unpooled Excess vs. EB Shrinkage & Max-t Bound",
)
plt.show()
plt.close(fig_lb)

# %% [markdown]
# ## 4. Milestone 4: Confounding, Aggregation vs. Selection & Domain Transfer
#
# ### 4.1 Simpson's Paradox and Regression to the Mean
#
# Pooled persistence (`0.622`) drops to `0.305` (never Superteam) and `0.199`
# (always Superteam) once stratified by Superforecaster team membership.

# %%
display(utils.evaluate_persistence_by_condition(panel, [1, 2, 3], [4], min_questions=20).round(4))

rtm_by_split = {
    lbl: utils.compute_regression_to_mean(eval_results[lbl]["returners"], n_bins=5)
    for lbl in ("Cond 1 (Isolated): Y1 -> Y2", "Cond 5 (Superteams): Y2-3 -> Y4", "All Pooled: Y1-3 -> Y4")
}
fig_rtm = utils.plot_regression_to_mean(rtm_by_split)
plt.show()
plt.close(fig_rtm)

# %% [markdown]
# ### 4.2 Aggregation vs. Selection: Top-K Cohorts, 2PL-IRT & Extremized Crowds
#
# Train-fitted Baron et al. (2014) log-odds extremization improves the peer
# crowd on all 4 splits (`0.0940` on Year 4 Superteams), while `Top-25` EB and
# 2PL-IRT cohorts outperform `#1`/`Top-5` selection and plain peer crowds.

# %%
crowd_rows = [
    {
        "split": lbl, "a_train": r["extremizer_a"],
        "plain_brier": r["crowd_murphy_plain"]["brier"], "plain_rel": r["crowd_murphy_plain"]["reliability"],
        "ext_brier": r["crowd_murphy_extremized"]["brier"], "ext_rel": r["crowd_murphy_extremized"]["reliability"],
        "ext_gain": r["crowd_murphy_plain"]["brier"] - r["crowd_murphy_extremized"]["brier"],
    }
    for lbl, r in eval_results.items()
]
display(pd.DataFrame(crowd_rows).round(4))

for label in ("Cond 1 (Isolated): Y1 -> Y2", "Cond 4 (Teams): Y1-2 -> Y3", "Cond 5 (Superteams): Y2-3 -> Y4"):
    print(f"\n=== {label} ===")
    pt = eval_results[label]["policy_table"]
    display(pt.loc[pt["top_k"].isin([0, 1, 5, 25]), ["method", "top_k", "active_members", "covered_questions", "cohort_brier", "mean_excess_vs_crowd", "ci_low", "ci_high"]].round(4))

# %%
fig_k, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
for ax, label in zip(axes, ("Cond 1 (Isolated): Y1 -> Y2", "Cond 5 (Superteams): Y2-3 -> Y4")):
    pt = eval_results[label]["policy_table"]
    plain_b = float(pt.loc[pt["method"] == "peer_crowd", "cohort_brier"].iloc[0])
    ext_b = float(pt.loc[pt["method"] == "extremized_crowd", "cohort_brier"].iloc[0])
    ax.axhline(plain_b, color="#333333", ls="--", lw=1.2, label=f"Peer crowd ({plain_b:.4f})")
    ax.axhline(ext_b, color="#2166ac", ls=":", lw=1.6, label=f"Extremized crowd ({ext_b:.4f})")
    for m, c, mk, lbl_m in (("raw", "#d95f02", "o", "RAW"), ("eb", "#1b9e77", "s", "EB"), ("brier_irt", "#7570b3", "D", "2PL-IRT")):
        sub = pt.loc[pt["method"] == m].dropna(subset=["cohort_brier"])
        ax.plot(sub["top_k"], sub["cohort_brier"], marker=mk, color=c, lw=1.8, label=lbl_m)
    ax.set(xticks=[1, 5, 10, 25], xlabel="Selected cohort size (Top-K)", ylabel="Out-of-sample Brier (lower is better)", title=label)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
fig_k.suptitle("Aggregation & Extremization vs. Individual Selection Across Cohort Size K", fontsize=12.5, fontweight="bold")
fig_k.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
plt.show()
plt.close(fig_k)

# %% [markdown]
# ### 4.3 Cross-Domain Skill Transfer (Politics, Security, Economics)
#
# Forecasting skill transfers strongly across domains among isolated individuals
# (`Cond 1`: Spearman `+0.37` to `+0.50`, all `p < 1e-13`), collapsing to noise
# inside already-selected Superteams (`Cond 5`).

# %%
domain_map = utils.load_gjp_domain_map(raw_dir, panel["question_id"].unique())
display(pd.Series(domain_map).value_counts().rename_axis("domain").reset_index(name="questions"))

transfer_by_scope = {
    "All Pooled": utils.evaluate_cross_domain_transfer(panel, domain_map, min_per_domain=10),
    "Cond 1 (Isolated)": utils.evaluate_cross_domain_transfer(panel.loc[panel["condition_group"] == "1"], domain_map, min_per_domain=10),
    "Cond 5 (Superteams)": utils.evaluate_cross_domain_transfer(panel.loc[panel["condition_group"] == "5"], domain_map, min_per_domain=10),
}
for scope, df_tr in transfer_by_scope.items():
    print(f"\n-- Cross-Domain Transfer: {scope} --")
    display(df_tr.round(4))

fig_dom = utils.plot_domain_transfer(transfer_by_scope)
plt.show()
plt.close(fig_dom)

# %% [markdown]
# ### 4.4 Robustness Across Snapshot Cutoffs (`1d` vs. `7d`) & Activity Thresholds
#
# Across all 12 configurations (`1d`/`7d` × `min_q ∈ {10, 20, 40}`), `tau` stays
# stable and **zero individuals** survive studentized `max-t` control.

# %%
sens_rows = []
for snap_lbl, p_df in (("7d", panel), ("1d", panel_1d)):
    for min_q in (10, 20, 40):
        for split_lbl, tr_y, te_y, cg in (("Cond 1: Y1 -> Y2", [1], [2], "1"), ("All Pooled: Y1-3 -> Y4", [1, 2, 3], [4], None)):
            r = utils.evaluate_chronological_split(p_df, tr_y, te_y, condition_group=cg, min_questions=min_q, top_k_values=(25,), include_irt=False, n_boot=500, seed=605)
            ts, pers, pt = r["train_summary"], r["persistence"], r["policy_table"]
            sens_rows.append({
                "panel": snap_lbl, "split": split_lbl, "min_q": min_q, "N": ts["candidate_count"],
                "tau": ts["tau"], "I2": ts["i2_skill_share"], "sig_maxt": ts["n_sig_maxt"],
                "spearman": pers["spearman_rho"], "mse_unp": pers["mse_unpooled_excess"], "mse_eb": pers["mse_eb_excess"],
                "crowd": float(pt.loc[pt["method"] == "peer_crowd", "cohort_brier"].iloc[0]),
                "ext_crowd": float(pt.loc[pt["method"] == "extremized_crowd", "cohort_brier"].iloc[0]),
                "eb_top25": float(pt.loc[pt["method"] == "eb", "cohort_brier"].iloc[0]),
            })
display(pd.DataFrame(sens_rows).round(4))

# %% [markdown]
# ## 5. Practical Implications and Limitations
#
# ### Sourcing Forecasting Talent (Proposal Question #5)
# - **Avoid crowning a `#1` winner on short histories (`20–50` events):** raw
#   selection picks lucky/high-variance candidates and loses to the peer crowd.
# - **Shortlist with shrinkage (`EB` or `2PL-IRT`), then aggregate & extremize:**
#   `EB` cuts skill-prediction MSE (`-8%` to `-31%`), `Top-25` cohorts beat plain
#   peer crowds, and train-fitted log-odds extremization wins on all 4 splits
#   (`0.0940` on Year 4 Superteams).
# - **Expect ~250–300 resolved questions to identify individual stars:** strong
#   domain-general skill exists (`I^2 ~ 70%`, cross-domain Spearman `0.37–0.50`
#   in `Cond 1`), yet individual `max-t` power stays low over 1–3 year histories
#   and residual rank differences inside elite Superteams (`Cond 5`) are noise.
#
# ### Limitations
# - **Voluntary attrition:** ~64% of Year 1–3 candidates make zero Year 4
#   forecasts; returner metrics apply to active returners.
# - **Domain taxonomy:** GJP v1.0 omits topic tags, so cross-domain analysis uses
#   our deterministic keyword classifier over `ifps.csv`.
# - **Event dependence:** Question-level bootstraps assume approximate question
#   independence; shared geopolitical shocks can widen true uncertainty.
