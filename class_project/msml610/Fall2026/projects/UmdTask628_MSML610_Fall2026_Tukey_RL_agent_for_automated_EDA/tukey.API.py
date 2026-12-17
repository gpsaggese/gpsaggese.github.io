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
# # Tukey API
#
# - This notebook tours the Tukey API: a Gym-style environment that hides a
#   random causal graph, statistical tools an agent can call on the training
#   data, a verifiable score, and the baselines a learned policy must beat
# - The pedagogical arc:
#   - Part 1: check the environment and the pinned scientific stack
#   - Part 2: sample a hidden graph and score candidate graphs against it
#   - Part 3: call the statistical tools, run the scripted agent and the
#     baselines
#   - Part 4: load a trained policy, play it, and sample from its decoder
#   - Part 5: the Milestone 4 additions: the mutual-information tool, a hidden
#     confounder scored against its PAG, and real data without a reference
#     graph

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import numpy as np
import pandas as pd

# %%
import helpers.hintrospection as hintros
import helpers.hnotebook as hnotebook
import tukey_utils as utils
import tukey_env as tenv
import tukey_policy as tpolic
import tukey_scripted as tscrip
import tukey_tools as ttools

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
# ## Library Overview
#
# - **What problem it solves**: learning which statistical test to run next on
#   an unknown dataset, rewarded by how well the emitted graph matches the
#   hidden graph that generated the data
# - **Key abstraction**: an episode = sample a hidden graph and data, call
#   tools on the training rows, emit a graph, receive a verifiable score
# - **Mental model**:
#
# | Object | Description | Comments |
# |--------|-------------|----------|
# | `GraphConfig` | Generator settings | Size, family, noise, topology, scaling |
# | `sample_instance(cfg, seed)` | Hidden graph, data, split | Reproducible |
# | `TukeyEnv.reset(seed=...)` | Starts an episode | Returns `(Evidence, info)` |
# | `TukeyEnv.step(action)` | Runs one tool call or STOP | Reward = minus the call cost |
# | `TukeyEnv.submit_graph(edges)` | Scores an emitted graph | Ends the episode |
# | `score_graph(B, truth)` | Verifiable score | Structure + prediction |
#
# - **Key classes**:
#   - `TukeyEnv`: the environment
#   - `Evidence`: everything an agent sees (correlations and its own calls)
#   - `ScriptedExpert`: the prototype's rule as an agent

# %% [markdown]
# # Part 1: Environment check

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
# **Implementation** `cell1_1_get_package_versions()`
# - Reads each version from the installed distribution metadata

# %%
hintros.print_obj_info(utils.cell1_1_get_package_versions)

# %% [markdown]
# # Part 2: A hidden graph and its score

# %% [markdown]
# ## Cell 2.1: Configure and sample an instance
#
# **Goal**
# - Sample one hidden causal world and see what is stored about it

# %%
# Six variables, seven edges, Gaussian noise with unequal variances.
cfg = tenv.GraphConfig(n_nodes=6, n_edges=7, family="linear_gauss")
inst = tenv.sample_instance(cfg, seed=3)
display(utils.cell2_1_describe_instance(inst))
# Outcome: the target class is the CPDAG: with Gaussian noise and unequal
# variances the data identify only the Markov equivalence class.

# %%
# The training rows, standardized with their own statistics.
display(inst.d_train.head())

# %%
hintros.print_obj_info(tenv.GraphConfig)

# %% [markdown]
# ## Cell 2.2: Plot the hidden graph
#
# **Goal**
# - See the answer an agent must recover (agents never see it)
#
# **Description**
# - `Hidden graph G*`: one node per column of the data; an arrow x_i -> x_j
#   means x_i is a direct cause of x_j

# %%
# Draw G*.
utils.cell2_2_plot_graph(inst.truth.B, "Hidden graph G*")

# %% [markdown]
# **Implementation** `cell2_2_plot_graph()`
# - Builds a `networkx` graph from the adjacency and draws it with the course's
#   `plot_causal_dag()` style

# %%
hintros.print_obj_info(utils.cell2_2_plot_graph)

# %% [markdown]
# ## Cell 2.3: Score candidate graphs
#
# **Goal**
# - Read the score on graphs whose quality is known in advance
#
# **Description**
# - `score`: `-0.5 * shd_target / |E*| - 0.5 * (1 - pred_frac)`; G* scores 0,
#   a reference and not an upper bound (with few rows a wrong graph can score
#   above 0); the empty graph scores -1 when G* has an edge
# - `shd_target`: structural distance to the identifiable target (here the
#   CPDAG); `shd_dag`, `shd_cpdag`: the same against the DAG and its class
# - `pred_frac`: held-out likelihood gain over the empty graph, relative to G*

# %%
# Score G*, the empty graph and four edits of G*.
display(utils.cell2_3_score_candidates(inst))
# Outcome: G* scores 0 and the empty graph -1; reversing a covered edge stays in
# the equivalence class, so it scores exactly like G* against the CPDAG target
# while `shd_dag` still counts it; reversing an uncovered edge changes the class
# and costs structure and prediction; extra edges (complete order) leave
# `pred_frac` near 1, so only the structural term penalizes them.

# %% [markdown]
# **Implementation** `cell2_3_score_candidates()`
# - Edits G* (a covered and an uncovered reversal, all reversals, the complete
#   graph along one order) and calls `score_graph()` on each

# %%
hintros.print_obj_info(utils.cell2_3_score_candidates)

# %% [markdown]
# ## Cell 2.4: Run an episode
#
# **Goal**
# - Walk through `reset()`, `step()` and `submit_graph()`

# %%
# Start an episode with a budget of 5 tool calls.
env = tenv.TukeyEnv(cfg, budget=5)
evidence, info = env.reset(seed=3)
display(info)
# Outcome: `info` holds only sizes and costs, never the hidden graph.

# %%
# Run one conditional-independence test: x0 independent of x1 given x2?
action = ttools.ci_test_action(0, 1, (2,))
evidence, reward, terminated, truncated, _ = env.step(action)
print("result:", evidence.results[action])
print("reward:", reward, "terminated:", terminated, "truncated:", truncated)
# Outcome: the partial correlation, its Fisher z and p-value; the reward is
# the call's training cost.

# %%
# Emit G* itself as an edge list and score it.
edges = [(int(i), int(j)) for i, j in np.argwhere(inst.truth.B == 1)]
scores = env.submit_graph(edges)
print("score:", scores["score"], "shd_target:", scores["shd_target"])
print("calls used:", scores["calls_used"])
# Outcome: the hidden graph scores 0 with one call used.

# %%
hintros.print_obj_info(tenv.TukeyEnv)

# %% [markdown]
# # Part 3: Tools, the scripted agent and the baselines

# %% [markdown]
# ## Cell 3.1: Call each tool once
#
# **Goal**
# - See what each statistical tool returns

# %%
# A fresh episode, then one call of each tool on x0, x1 (given x2).
evidence, _ = env.reset(seed=3)
# Show each tool's full result (pandas would cut the long rows).
with pd.option_context("display.max_colwidth", None):
    display(utils.cell3_1_call_each_tool(evidence, 0, 1, 2))
# Outcome: correlations and regressions are scale-free; only `variance` sees
# the raw scale (0 here, since the data are standardized).

# %% [markdown]
# **Implementation** `cell3_1_call_each_tool()`
# - Records each call in the evidence, which caches results per dataset

# %%
hintros.print_obj_info(utils.cell3_1_call_each_tool)

# %% [markdown]
# ## Cell 3.2: Run the prototype's rule as an agent
#
# **Goal**
# - Play the prototype's scripted rule through the tool API and print the
#   prototype's own edges beside its score (`test_tukey_scripted.py` checks
#   that the two graphs are equal on seeds 0-19)
# - The test compares the rule's raw edges, while the printed score is of its
#   graph after cycle removal (`emit_graph()`)

# %%
# The prototype's own setting (exponential noise, raw scale), unlimited budget.
proto_env = tenv.TukeyEnv(tenv.PROTO_CONFIG, budget=1000)
scores, history = tscrip.run_episode(proto_env, tscrip.ScriptedExpert(), seed=0)
print("calls:", len(history), "shd:", scores["shd"], "f1:", scores["f1"])
reference = tscrip.proto_faithful_edges(proto_env.d_train.to_numpy())
print("prototype's edges:", reference)
# Outcome: SHD 3 and F1 0.667, the prototype's numbers on seed 0.

# %%
hintros.print_obj_info(tscrip.ScriptedExpert)

# %% [markdown]
# ## Cell 3.3: Compare the baselines on one instance
#
# **Goal**
# - Run the classical and sort-and-regress baselines on the instance of Part 2

# %%
# Every baseline sees only the training rows.
display(utils.cell3_3_compare_baselines(inst))
# Outcome: on Gaussian data the CPDAG methods (PC, GES) can match the target;
# DirectLiNGAM assumes non-Gaussian noise, which this instance does not have, so
# that assumption does not justify its directions here; sorting by the number of
# relatives can recover the class (the sortability of Milestone 1); the empty
# graph scores -1.

# %% [markdown]
# **Implementation** `cell3_3_compare_baselines()`
# - Calls `run_baseline()` and `score_output()` for each name in `BASELINES`

# %%
hintros.print_obj_info(utils.cell3_3_compare_baselines)

# %% [markdown]
# # Part 4: The learned policy

# %% [markdown]
# ## Cell 4.1: What a policy reads and can do
#
# **Goal**
# - See the inputs of a policy and the calls it chooses among
#
# **Description**
# - `node`, `pair`, `global features`: built only from the agent's evidence
# - `candidates`: one per tool call still legal on d variables, plus STOP
# - The same weights serve every number of variables

# %%
# The Milestone 3 policy (seed 0 of `tukey_train.py --preset m3_main`) in half
# precision (`checkpoints/m3_main_s0_fp16.json` measures the difference). The
# project commits no binary files: the file is downloaded once from the
# team's Drive folder and checked against its SHA-256.
path = tpolic.fetch_checkpoint(
    tpolic.DEMO_CHECKPOINT_PATH,
    tpolic.DEMO_CHECKPOINT_URL,
    tpolic.DEMO_CHECKPOINT_SHA256,
)
policy, config = tpolic.load_checkpoint(path)
display(utils.cell4_1_describe_policy(policy, 6))
# Outcome: 268 candidate calls on 6 variables (150 CI tests given one or two
# variables, 90 regressions, 15 pairwise LiNGAM tests, 6 + 6 node tools, STOP)
# and about 182,000 parameters; the feature widths do not depend on d.

# %% [markdown]
# **Implementation** `cell4_1_describe_policy()`
# - Counts the candidate calls by tool and the policy's parameters

# %%
hintros.print_obj_info(utils.cell4_1_describe_policy)

# %% [markdown]
# ## Cell 4.2: Play the policy on the instance of Part 2
#
# **Goal**
# - Watch the policy choose tool calls, stop, and emit a graph
#
# **Description**
# - Budget: the matched budget for 6 variables, `B_match(6) = 50` calls, the
#   prototype rule's median
# - The policy may stop before the budget is spent

# %%
calls, scores = utils.cell4_2_play_policy(policy, inst, 50)
display(calls.head(15))
print("calls:", len(calls), "score:", round(scores["score"], 3))
print("shd_target:", scores["shd_target"])
print("pred_frac:", round(scores["pred_frac"], 3))
# Outcome: the policy spends the whole budget with the structure of the
# strength-ordered teacher it was cloned from (one pair tested given each other
# variable, then both regressions, then the next pair); on this Gaussian
# instance it scores -0.438 with SHD 5 against the CPDAG target, while PC and
# GES recover the class exactly (Cell 3.3): its advantage over the scripted rule
# is an average over graphs (example notebook, Part 3), not a guarantee.

# %% [markdown]
# **Implementation** `cell4_2_play_policy()`
# - Plays the greedy tool head through the same `Evidence` the scripted agent
#   uses, then decodes the greedy graph and scores it

# %%
hintros.print_obj_info(utils.cell4_2_play_policy)

# %% [markdown]
# ## Cell 4.3: Sample graphs from the decoder
#
# **Goal**
# - Check that every graph the decoder samples is acyclic and that the joint
#   log-probability of its causal order and the graph is exact (the graph's
#   marginal probability would sum over every order consistent with it)
#
# **Description**
# - The decoder samples a causal order (Plackett-Luce), then each edge along
#   it (Bernoulli); the greedy graph takes the most likely order and the edges
#   above probability 1/2

# %%
display(utils.cell4_3_sample_graphs(policy, inst, 50, n_samples=5))
# Outcome: every sampled graph is acyclic; joint log-probabilities of -0.63 and
# -1.14 (probabilities 0.53 and 0.32 for the order and graph) show a confident
# decoder; two samples differ from the greedy graph in one mark (SHD 6 instead
# of 5).

# %% [markdown]
# **Implementation** `cell4_3_sample_graphs()`
# - `sample_graphs()` and `order_edge_log_prob()` from `tukey_policy`

# %%
hintros.print_obj_info(utils.cell4_3_sample_graphs)

# %% [markdown]
# ## Cell 4.4: The tool budget on one instance
#
# **Goal**
# - See how the emitted graph changes as the budget grows

# %%
display(utils.cell4_4_budget_curve(policy, inst, 50, [0.0, 0.25, 0.5, 1.0]))
# Outcome: on one instance more calls do not always help (12 and 25 calls score
# below none); averaged over the test graphs the score rises steadily with the
# budget (example notebook, Part 3).

# %% [markdown]
# # Part 5: Milestone 4 additions

# %% [markdown]
# ## Cell 5.1: The mutual-information tool
#
# **Goal**
# - See dependence that correlation misses
#
# **Description**
# - The Milestone 4 tool set adds `mutual_info`: a k-nearest-neighbour estimate
#   (Kraskov et al. 2004) and its excess over a Gaussian pair with the same
#   correlation, which is near 0 for linear-Gaussian dependence
# - The example is a `nonlinear` graph whose mechanism is a bounded square, so
#   an edge can be far stronger than its correlation shows

# %%
display(utils.cell5_1_mutual_info_example())
# Outcome: on the quadratic edge |r| = 0.38 implies 0.08 nats for a Gaussian
# pair, but the estimate is 0.48 (excess 0.41); the independent pair gives
# 0.015, the estimator's noise level.

# %% [markdown]
# **Implementation** `cell5_1_mutual_info_example()`
# - Searches seeds for a quadratic graph, then records `mutual_info` calls in an
#   `Evidence` built with `toolset="m4"`

# %%
hintros.print_obj_info(utils.cell5_1_mutual_info_example)

# %% [markdown]
# ## Cell 5.2: A hidden confounder and its PAG
#
# **Goal**
# - Score answers on the spec's Key Example 2 when the confounder is hidden
#
# **Description**
# - U causes T1 and T2 and is dropped from the data; the observed variables
#   identify only a PAG, in which T1 and T2 stay adjacent with no direction
# - A DAG cannot express that answer, so DAG outputs get PAG-compatible measures
#   only: keeping the pair adjacent is correct, directing it is an overclaim;
#   FCI emits a PAG and is also scored mark by mark (`shd_pag`)

# %%
marks, answers = utils.cell5_2_hidden_confounder()
print("true PAG on the confounded pair:", marks)
display(answers)
# Outcome: the PAG is `o-o` on the pair; the directed DAG keeps the adjacency
# but overclaims a direction, the empty graph loses it, and FCI keeps it
# undirected but adds two spurious adjacencies on this instance (precision
# 0.33).

# %% [markdown]
# ## Cell 5.3: Real data without a reference graph
#
# **Goal**
# - Run agents on real data with label-free measures only
#
# **Description**
# - The Sachs et al. (2005) calibration file (anti-CD3/CD28 + ICAM-2, 902
#   cells, log after a floor at the detector limit) and the diabetes data
#   (Efron et al. 2004, 442 patients), which have no reference graph
# - The policy gets the prototype rule's number of calls on the same rows; the
#   held-out log-likelihood gain over the empty graph needs no labels
# - The Sachs evaluation file and the two published reference graphs are read
#   once, by the final evaluation (example notebook, Part 4)

# %%
real, at_limit = utils.cell5_3_real_data(policy)
print(f"Sachs values at the detector limit: {at_limit:.1%}")
display(real)
# Outcome: on this Sachs split the Milestone 3 policy, given the rule's 110
# calls, emits a graph with the rule's 10 edges and held-out gain (2.775); on
# diabetes it stops after 278 of 358 calls with 22 edges against 17 and
# nearly the same held-out gain (2.273 against 2.275); both graphs break a
# rule of domain knowledge 4 times.

# %% [markdown]
# ## Summary: The Mental Model
#
# - An instance hides a graph; an agent sees only the training rows through
#   `Evidence`, and the score compares its graph with what the data identify
# - The hidden graph scores 0, a reference and not an upper bound (with few rows
#   a wrong graph can score above it); the empty graph scores -1 when the hidden
#   graph has an edge; graphs in the same equivalence class tie when only the
#   class is identifiable
# - Tools are pure functions of the training rows; the scripted agent and the
#   learned policy read `Evidence`, while the baselines read the training rows
#   through `run_baseline()`; all of them use the same training split and the
#   same scorer
# - The policy picks one call at a time from the legal ones, may stop early, and
#   its decoder emits an acyclic graph with the exact joint probability of
#   the order it drew and the graph
# - Milestone 4 widens the same interface: a tool set with mutual information,
#   targets a DAG cannot express (PAGs, scored with compatible measures), and
#   real data where only label-free measures exist
