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
# # Tukey: learning to explore data with verifiable rewards
#
# - This notebook shows the project's results: synthetic causal worlds with a
#   known answer, a statistical toolbox with a scripted baseline, and a policy
#   that calls the tools and emits a graph, trained by behaviour cloning and
#   reinforcement learning (this version); its generalization tests come with
#   the next PRs
# - The pedagogical arc:
#   - Part 1: the synthetic environment and what its data leak (Milestone 1)
#   - Part 2: the toolbox, the scripted agent and the baseline table
#     (Milestone 2)
#   - Part 3: the trained policy against the scripted baseline on sealed test
#     graphs (Milestone 3)
# - This version covers Milestones 1-3; generalization and real data
#   (Milestone 4) arrive with the next PRs

# %%
# %load_ext autoreload
# %autoreload 2

import logging

# %%
import helpers.hintrospection as hintros
import helpers.hnotebook as hnotebook
import tukey_utils as utils

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # Part 1: The synthetic environment

# %% [markdown]
# ## Cell 1.1: Pinned scientific stack
#
# **Goal**
# - Confirm the container runs the pinned versions the results were produced
#   with

# %%
# Report the version of every package the project depends on.
versions = utils.cell1_1_get_package_versions()
display(versions)
# Outcome: one row per core package, each at the version pinned in
# `requirements.txt`.

# %% [markdown]
# ## Cell 1.2: A gallery of hidden graphs
#
# **Goal**
# - See the graph shapes the generator draws and the target each one sets
#
# **Description**
# - One panel per topology (Erdos-Renyi, scale-free hubs, star, layered), each
#   with its identifiable target class (DAG or CPDAG, by the noise drawn); the
#   generator also draws chains

# %%
# Draw one hidden graph per topology.
utils.example_cell1_2_plot_gallery(seed=0)

# %% [markdown]
# **Implementation** `example_cell1_2_plot_gallery()`
# - Samples one instance per topology and plots its graph with
#   `plot_causal_dag()`

# %%
hintros.print_obj_info(utils.example_cell1_2_plot_gallery)

# %% [markdown]
# ## Cell 1.3: What simulated data leak about the causal order
#
# **Goal**
# - Measure how far simple scores (variance, R^2, number of relatives) reveal
#   the causal order, before any agent is trained
#
# **Description**
# - `var_raw`, `var_std`: sortability by variance on raw and standardized data
# - `r2`, `rel_oracle`, `rel_empirical`: sortability by R^2 and by the number
#   of relatives (true graph, or significant correlations)
# - `var_sort_minus_random_shd`: SHD of var-sort-regress minus random-order
#   regress on standardized data, with its Holm-adjusted p-value

# %%
# Load the committed report (100 validation graphs per family).
sortability = utils.example_cell1_3_load_sortability()
display(sortability)

# %%
# Plot variance and relatives sortability per family.
utils.example_cell1_3_plot_sortability(sortability)

# %% [markdown]
# **Guided usage**
# - Compare the blue and orange bars: standardizing removes the variance leak
#   (0.5 everywhere) while the prototype's raw data stay at 0.94
# - Look at the green bars: the number of relatives stays above 0.5 (0.67 to
#   1.00) in every random-graph family, including iSCM data, because it depends
#   on the graph, not on the weights; the exception is `sklearn_confounder`
#   (0.50 with the true graph, 0.49 estimated: no order signal)

# %% [markdown]
# **Implementation** `example_cell1_3_load_sortability()`
# - Reads `results/m1/sortability.json` (written by
#   `tukey_results.py sortability`); the edge
#   definition (Reisach et al. 2026, Eq. 4) counts each edge once, ties 1/2

# %%
hintros.print_obj_info(utils.example_cell1_3_load_sortability)

# %% [markdown]
# # Part 2: The toolbox, the scripted agent and the baselines

# %% [markdown]
# ## Cell 2.1: The baseline table on the main task
#
# **Goal**
# - Rank every non-learned method on the main task distribution (setting `D`:
#   6-8 variables, one noise family per graph, standardized)
#
# **Description**
# - `score`: mean combined score over 200 benchmark graphs and its bootstrap
#   95% interval; `shd_target`: distance to the identifiable target;
#   `exact_recovery`: share of graphs recovered exactly; `calls`: tool calls
#   (scripted agents) or distinct CI tests (PC; corrected after the audit, the
#   stored counts include 3 cache entries, `results/post_audit/`)

# %%
# Methods tuned on the validation twin of the setting, scored once here.
display(utils.example_cell2_1_load_m2_table("D"))
# Outcome: GES, DirectLiNGAM and sort-by-relatives lead; the prototype's rule
# (`proto_scripted`) is below the classical methods; this is the baseline the
# learned policy must beat.

# %% [markdown]
# ## Cell 2.2: Every method with a combined score, in every setting
#
# **Goal**
# - See where each method's assumptions hold
#
# **Description**
# - One column per setting (`A0` prototype data, `A1` exponential, `B` Gaussian,
#   `Braw` equal-variance raw, `C` uniform, `D` main task, `E` nonlinear, `F`
#   observed confounder, `G` pgmpy, `H` 12 variables); one row per method

# %%
# Mean combined score, 200 graphs per cell.
utils.example_cell2_2_plot_m2_heatmap()

# %% [markdown]
# **Guided usage**
# - Read the `direct_lingam` row: near 0 on non-Gaussian data (`A0`, `A1`, `C`),
#   poor on Gaussian data (`B`, `Braw`)
# - Read the `var_sort_regress` row: strong where variance is a real or leaked
#   signal (`A0` raw prototype data, `Braw` equal variances); setting `F` is
#   easy for every method (a random order scores -0.095 there)
# - Read the `ges` and `pc` rows: best on Gaussian data, where the target is the
#   equivalence class

# %% [markdown]
# **Implementation** `example_cell2_2_plot_m2_heatmap()`
# - Reads `results/m2/table_summary.json` (written by `tukey_results.py
#   m2_table` and `m2_split`)

# %%
hintros.print_obj_info(utils.example_cell2_2_plot_m2_heatmap)

# %% [markdown]
# # Part 3: The trained policy against the scripted baseline

# %% [markdown]
# ## Cell 3.1: The confirmatory comparison
#
# **Goal**
# - Answer the spec's Milestone 3 question once, on held-out graphs that no
#   development step looked at
#
# **Description**
# - Five seeds of the main recipe (behaviour cloning, decoder RL, tool RL,
#   decoder refresh) were frozen with their evaluation code
#   (`results/m3/FREEZE.json`) and evaluated once on the sealed sets `T_main`
#   (600 graphs) and `T_proto` (200, the prototype's own setting)
# - The frozen plan (`configs/m3_confirmatory.json`) names the comparison: the
#   main recipe against the prototype's rule on `T_main`, with the policy at
#   the matched budget
# - The decision rule is `_criterion()` in `tukey_eval.py`, frozen with the
#   plan before the run: the 95% interval of the score difference to the rule
#   (bootstrap over seeds, then graphs) is above 0, the interval of the SHD
#   difference is below 0, and at least 4 of the 5 seeds are favourable on both
# - As run: the policy was capped at the matched budget and the rule was not
#   (it stops by itself and made more calls), a resource difference whose
#   effect was not isolated
# - `score_diff`: policy minus comparator (positive favours the policy);
#   `shd_diff`: the same for the target SHD (negative favours the policy)

# %%
table = utils.example_cell3_1_load_m3_comparisons("results/m3/confirmatory.json")
display(table)
# Outcome: the criterion is met: on `T_main` the policy scores -0.275 against
# the rule's -0.413 (+0.138, interval [0.125, 0.151]) with SHD 4.25 against
# 5.86 (-1.60), all 5 seeds favourable; it makes 68.7 calls against the rule's
# 74.8, a count set by the cap and by the policy stopping early, not an
# efficiency result; it also beats behaviour cloning alone, the no-tool decoder
# and the tuned rule; against scripted+ (152 calls) it gains on the score but
# not on SHD; PC is about level (+0.021 on the score, one of 15 unadjusted
# comparisons, no resolved SHD difference); GES and DirectLiNGAM stay ahead; on
# the prototype's own data (`T_proto`) it beats the rule (+0.031) but not the
# tuned rule or scripted+, and DirectLiNGAM is nearly perfect there. The
# stored intervals against behaviour cloning and the no-tool decoder hold
# their five policies fixed; paired seed by seed, as the code now does, every
# bound moves by less than 0.001 on the score and 0.006 on SHD (recomputed
# from the run's per-graph file, which is not committed).

# %% [markdown]
# ## Cell 3.2: Differences to every comparator
#
# **Goal**
# - See where the policy stands against each comparator at a glance

# %%
utils.example_cell3_2_plot_m3_differences(table)

# %% [markdown]
# **Guided usage**
# - Points right of the dashed line favour the policy; an interval crossing it
#   does not resolve a difference (nor does it show that there is none)

# %% [markdown]
# **Implementation** `example_cell3_2_plot_m3_differences()`
# - Reads the table of Cell 3.1 (run `m3_confirmatory`)

# %%
hintros.print_obj_info(utils.example_cell3_2_plot_m3_differences)

# %% [markdown]
# ## Cell 3.3: The tool budget
#
# **Goal**
# - See how much of the gain needs tool calls

# %%
utils.example_cell3_3_plot_budget_curve("results/m3/confirmatory.json")
# Outcome: with no calls the decoder scores -0.459 (the free correlations
# alone); at a quarter of the matched budget (18.5 calls) the policy scores
# -0.321, against -0.413 for the rule with its full, uncapped budget (74.8
# calls); these two means have no paired interval, and this is not a claim
# that fewer calls are enough; the score rises to -0.275 at the full budget.

# %% [markdown]
# ## Cell 3.4: What each training step contributes (development)
#
# **Goal**
# - Compare training variants on validation graphs; these are development
#   numbers, not the confirmatory result
#
# **Description**
# - Every variant against the prototype's rule on the 600 `V_main` graphs

# %%
variants = {
    "main recipe": "results/m3/dev_main.json",
    "behaviour cloning only": "results/m3/dev_bc_only.json",
    "no tools": "results/m3/dev_no_tools.json",
    "random tools + RL decoder": "results/m3/dev_random_tools.json",
    "BC tools + RL decoder": "results/m3/dev_bc_tools_rl_decoder.json",
    "no shaping": "results/m3/dev_no_shaping.json",
    "lam = 1 (structure only)": "results/m3/dev_lam1.json",
    "lam = 0 (prediction only)": "results/m3/dev_lam0.json",
    "RL from scratch": "results/m3/dev_scratch.json",
    "decoder only (cloned tools)": "results/m3/dev_bd.json",
    "decoder only, refresh exploration 0.5": "results/m3/dev_bd50.json",
}
display(utils.example_cell3_4_load_m3_ablations(variants))
# Outcome: behaviour cloning alone is slightly below the rule (-0.016); the
# no-tool decoder has no resolved score difference from the rule (the interval
# crosses 0) but a worse SHD (+0.59, interval [0.34, 0.84]); an RL decoder on
# random tools gains +0.075 (its interval is too narrow: one random tool
# sequence is reused across seeds), on the cloned tools +0.119, and tool RL
# plus 500 more decoder updates (phases C and D together) bring the main
# recipe to +0.141; no shaping and lam = 1 end at +0.144 and +0.138
# (differences not tested); lam = 0 collapses to -0.952, 0.537 below the
# rule, with SHD 16.8 against 5.9; RL from scratch beats the rule by less (one
# seed learned to stop at once). The decoder-only control keeps the cloned
# tool head and trains only the decoder (decoder RL and the refresh, no tool
# RL): it reaches +0.137
# (+0.126 with more exploration in the refresh) against +0.141 for the main
# recipe, so training the decoder recovers almost all of the gain and a gain
# from learned test selection is not shown.

# %% [markdown]
# ## Cell 3.5: Does shaping speed up learning?
#
# **Goal**
# - Compare training variants at equal updates, as the plan asks for the
#   no-shaping ablation
#
# **Description**
# - Mean validation score over 5 seeds after decoder RL (`after_B`), every 100
#   tool-RL updates (`C_100` to `C_500`) and after the decoder refresh
#   (`after_D`)
# - These are the 100 validation graphs every run scores during training;
#   Cell 3.4 uses all 600, so its means differ
# - A stored diagnostic points the same way as the curves below
#   (`results/m3/grad_variance.json`: seed 0, 8 training graphs with 8
#   rollouts each, 50 repetitions): the shaped estimator of the tool gradient
#   has the larger variance, 270 against 15 after decoder RL (its value head
#   is untrained there) and 29 against 12 after tool RL

# %%
curves = utils.example_cell3_5_load_curves(
    "results/m3/curves.json",
    {
        "m3_main": "main recipe",
        "m3_no_shaping": "no shaping",
        "m3_lam1": "lam = 1",
    },
    ["after_B", "C_100", "C_200", "C_300", "C_400", "C_500", "after_D"],
)
display(curves)
# Outcome: decoder RL is identical in both arms (shaping acts only in tool RL);
# during tool RL the unshaped arm is ahead at every checkpoint (-0.271 against
# -0.280 after 100 updates), and the two end level after the refresh (-0.253,
# -0.257); with lam = 1 the curve runs 0.011-0.024 lower until the refresh.
