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
#   known answer, a statistical toolbox with a scripted baseline, a policy that
#   calls the tools and emits a graph, trained by behaviour cloning and
#   reinforcement learning, and the tests of how far that policy holds up on
#   new graphs and on real data
# - The pedagogical arc:
#   - Part 1: the synthetic environment and what its data leak (Milestone 1)
#   - Part 2: the toolbox, the scripted agent and the baseline table
#     (Milestone 2)
#   - Part 3: the trained policy against the scripted baseline on sealed test
#     graphs (Milestone 3)
#   - Part 4: generalization, shortcuts, confounding and real data, from the
#     stored Milestone 4 results (Milestone 4)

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
# - Look at the green bars: the sortability by the number of relatives stays
#   above 0.5 in every random-graph setting of the table (0.69 to 0.82 with
#   the true number of relatives, 0.67 to 0.78 with the estimated one),
#   including iSCM data, because it depends on the graph, not on the weights.
#   `sklearn_reg`, whose graph has a fixed shape, is at 1.00; the exception is
#   `sklearn_confounder` (0.50 with the true graph, 0.49 estimated: no order
#   signal)

# %% [markdown]
# **Implementation** `example_cell1_3_load_sortability()`
# - Reads `results/m1/sortability.json` (written by
#   `tukey_results.py sortability`); the edge definition (Reisach et al.
#   2026: Eq. 4 in v1, Eq. 3 in v2) counts each edge once, ties 1/2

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

# %% [markdown]
# # Part 4: Generalization, shortcuts, confounding and real data
#
# - Stored results of the Milestone 4 evaluation; nothing in this part trains
#   or evaluates a policy
# - The plan `configs/m4_plan.json` fixed the 22 suites, the arms, the methods
#   and seven criteria; it was committed before the first Milestone 4 result
#   file and frozen with the code (`results/m4/FREEZE.json`) after the
#   development results; each sealed suite (`T_m4_*`, 200 graphs) was then
#   evaluated once
# - The report on these results is `docs/05-sim-to-real.md`

# %% [markdown]
# ## Cells 4.1-4.5: Generalization and curriculum
#
# - How the policies and methods hold up away from the training
#   distribution, whether a curriculum helps, and the shortcut and confounder
#   checks of the frozen plan

# %% [markdown]
# ## Cell 4.1: Transfer to new sizes, generators and shapes
#
# **Goal**
# - See how each policy and method holds up away from the training
#   distribution, on sealed graphs evaluated once after the Milestone 4 freeze
#
# **Description**
# - 22 suites of 200 sealed graphs each (`T_m4_*`); the policies run at the
#   matched budget, the scripted agents uncapped and the classical methods
#   without a tool budget (the frozen plan says every arm and method is
#   evaluated at the matched budget: a deviation,
#   `results/post_audit/m4_budget_deviation.json`);
#   the arms are the Milestone 3 policy (5 seeds), the curriculum and
#   no-curriculum policies (3 seeds each, with the `mutual_info` tool), and a
#   policy trained on raw equal-variance data
# - The table holds the mean combined score (0 for the true graph, -1 for the
#   empty one); the confounder suites with hidden variables have no combined
#   score (a DAG cannot express their target), see Cell 4.5

# %%
scores = utils.example_cell4_1_load_m4_table(
    "results/m4/confirmatory_report.json"
)
display(scores)
# Outcome: the policies beat the prototype's rule on 17-18 of the 19 suites
# with a score (all arms lose on chains; the Milestone 3 and curriculum arms
# also on the observed confounder); GES stays ahead on most; graphs of 10-15
# variables cost the policies little (at most 0.03), the nonlinear family
# most (-0.39 to -0.40 against -0.26 to -0.29 on the main suite).

# %% [markdown]
# **Implementation** `example_cell4_1_load_m4_table()`
# - Reads the confirmatory report (run `m4conf_report`), which also holds each
#   agent's drop from the main suite (`transfer`)

# %%
hintros.print_obj_info(utils.example_cell4_1_load_m4_table)

# %% [markdown]
# ## Cell 4.2: Does a curriculum help?
#
# **Goal**
# - Answer the spec's Milestone 4 curriculum question with the test fixed in
#   the frozen plan
#
# **Description**
# - Same iterations for both arms; per suite, the per-graph difference of
#   seed-averaged values (curriculum minus no curriculum) with a 95% bootstrap
#   interval over graphs; a suite counts for an arm only when the interval
#   excludes 0
# - The intervals hold the trained seeds fixed (they leave out retraining
#   variation) and are not adjusted for the 19 suites compared

# %%
curriculum = utils.example_cell4_2_load_curriculum(
    "results/m4/confirmatory_report.json"
)
display(curriculum[curriculum["measure"] == "score"])
utils.example_cell4_2_plot_curriculum(curriculum)
# Outcome: the curriculum wins on 9 suites, loses on 2 (nonlinear, and the
# observed confounder by -0.163) and shows no clear difference on 8; the
# gains are small except on chains (+0.065).

# %% [markdown]
# ## Cell 4.3: Shortcuts the data leave open
#
# **Goal**
# - Check whether a policy learns a shortcut instead of testing
#
# **Description**
# - Variance: a policy trained on raw equal-variance data (where variance
#   ordering is a valid signal) against the standardized-trained policy, on
#   the same graphs raw and randomly rescaled; a shortcut needs routine
#   `variance` calls and a DAG-SHD rise at least 0.5 above the reference's
# - Relatives: on Gaussian standardized graphs, the edges no method can orient
#   (undirected in the true CPDAG); agreement with sort-by-relatives above 0.5
#   (95% interval) marks the shortcut

# %%
variance, relatives = utils.example_cell4_3_load_shortcuts(
    "results/m4/confirmatory_report.json"
)
display(variance)
display(relatives)
# Outcome: no shortcut by the frozen plan's rule: the raw-trained policy calls
# `variance` in none of its sealed episodes, so it cannot use it, and its
# DAG-SHD does not change from raw to rescaled data; agreement with
# sort-by-relatives stays near 0.5 (0.52-0.54, every interval includes 0.5);
# on the edges both orient, the policies match the true graph 0.61 of the
# time (on validation, over all their oriented unidentifiable edges, 0.58
# against the rule's 0.52, from `results/m4/reversible_orientation_dev.json`,
# which this cell does not show; difference not tested, the edge sets
# differ); above chance, which is consistent with a regularity of the
# simulator, not proof of one.

# %% [markdown]
# ## Cell 4.4: A fixed tool order, and the right answer from the wrong graph
#
# **Goal**
# - Evaluate the spec's Key Example 3 and the prediction-only failure
#
# **Description**
# - `step_only_accuracy`: how well the step index alone predicts the next
#   tool (0.9 or more counts as a fixed sequence), over each arm's seeds
#   together and by kind of tool, not by the variables tested; the
#   main-to-shape score gaps of Cell 4.1 show whether a fixed order costs
#   accuracy
# - `right_answer_wrong_graph`: share of main-suite graphs that predict held-out
#   data almost as well as the truth (`pred_frac` >= 0.95) with a DAG-SHD of 3
#   or more

# %%
display(
    utils.example_cell4_4_load_patterns("results/m4/confirmatory_report.json")
)
# Outcome: no fixed order (a step-only predictor reaches 0.77-0.78, below
# 0.9); a quarter of the policies' graphs (0.24-0.26) predict almost as well
# as the truth while 3 or more edges are wrong, against 0.095 for the rule
# and 0.64 for GES.

# %% [markdown]
# ## Cell 4.5: Confounders, observed and hidden
#
# **Goal**
# - Evaluate the spec's Key Example 2 with the measures each target allows
#
# **Description**
# - Observed U: the correct graph has no T1-T2 edge, and a CI test of T1 and
#   T2 given U reveals it (`tested_t1_t2_given_u`, for the agents that call
#   tools); FCI's stored records hold no edge list, so its `t1_t2_adjacent`
#   is empty
# - Hidden U (variants a-c): the correct answer keeps T1 and T2 adjacent
#   without a causal direction, which a DAG cannot express; keeping the pair
#   adjacent is credited, directing it is an overclaim; FCI is the reference
#   that can express the answer

# %%
display(
    utils.example_cell4_5_load_confounding("results/m4/confirmatory_report.json")
)
# Outcome: with U observed the tool-using agents always test T1 and T2 given U
# and rarely keep a T1-T2 edge (0.00-0.09 of graphs); with U hidden the DAG
# agents keep the pair adjacent (0.95-1.00) but have to direct it; FCI never
# directs it; PC and GES leave it undirected in most graphs of variants a and
# c (they direct it in 1-17%) and direct it in every graph of variant b.

# %% [markdown]
# ## Cells 4.6-4.7: Real data and the sim-to-real gap
#
# - The Sachs protein data against two published reference graphs, the
#   diabetes data, which has none, and the gap to simulated graphs of the same
#   size

# %% [markdown]
# ## Cell 4.6: Real data
#
# **Goal**
# - Run the agents on data whose ground truth is unknown or disputed
#
# **Description**
# - Sachs et al. (2005), anti-CD3/CD28 condition (853 cells, 11 proteins and
#   phospholipids), log after a floor at the detector limit; agreement with
#   two published reconstructions that disagree with each other (neither is a
#   ground truth)
# - Diabetes (Efron et al. 2004): no reference graph; held-out likelihood gain
#   over 20 splits and, on split 0, the edges domain knowledge rules out:
#   definite for a directed edge, possible for an undirected PDAG edge
#   (corrected after the audit, `results/post_audit/diabetes_violations.json`)
# - Every policy gets the prototype rule's number of calls on the same rows

# %%
sachs, diabetes = utils.example_cell4_6_load_real("results/m4/real_final.json")
display(sachs)
display(diabetes)
# Outcome: on Sachs most agents find 6 edges, all in bnlearn's skeleton
# (precision 1.0) but only 6 of its 17 (recall 0.35, F1 0.52), and orient 1 of
# them correctly, with nearly equal held-out gains; on diabetes GES,
# DirectLiNGAM and sort-by-relatives fit better than the policies (gain 3.9
# against 2.6-2.7) with denser graphs (23-32 edges against 19-22), and PC
# (3.0) with fewer (15); DirectLiNGAM's split-0 graph breaks a domain rule 11
# times with 10 of its 31 edges (`y -> age` breaks two rules), and PC's 3
# violations are undirected edges (possible, not definite).

# %% [markdown]
# ## Cell 4.7: The sim-to-real gap
#
# **Goal**
# - Measure how much worse each agent does on Sachs than on simulated graphs of
#   the same size
#
# **Description**
# - 200 sealed simulated graphs with 11 variables, 17 edges and 853 rows go
#   through the same pipeline; `share_sim_at_or_below` is where the Sachs value
#   falls in the simulated distribution

# %%
gap = utils.example_cell4_7_load_gap("results/m4/real_final.json")
display(gap)
utils.example_cell4_7_plot_gap(gap)
# Outcome: on Sachs every agent's skeleton F1 is below its mean on simulated
# graphs of the same size (0.48-0.58 against 0.71-0.87) and below at least
# 98% of those graphs; orientation accuracy falls further (0.00-0.25 against
# 0.62-0.81); the most accurate in simulation (GES, DirectLiNGAM) lose the
# most, so on Sachs they all meet near F1 0.52.
