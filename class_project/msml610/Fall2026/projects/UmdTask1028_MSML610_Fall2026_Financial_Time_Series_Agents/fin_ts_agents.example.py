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
# # Benchmarking Data Science Agents on Financial Time-Series Data: Results
#
# - MSML610 Fall 2026 research project, issue
#   [gpsaggese/gpsaggese.github.io#1028](https://github.com/gpsaggese/gpsaggese.github.io/issues/1028)
# - This notebook tells the research story of the project and analyzes the
#   results of Experiment 2, its main study
# - Every number is computed from committed records of this dir:
#   `experiments/exp2_trials/`, `experiments/exp2_release/`, and
#   `experiments/exp2_regrade/`
# - It runs no agent, no model, and no Harbor job, and never runs a saved agent
#   submission; it writes only to temporary dirs
# - How the benchmark works is in `fin_ts_agents.API.ipynb`

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import tempfile

import fin_ts_agents_utils as utils

# %%
import helpers.hnotebook as hnotebook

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
# # Part 1: The Research Problem

# %% [markdown]
# ## Cell 1.1: Problem, Motivation, and Research Questions
#
# - **Problem**: autonomous coding agents now write data science code, but a
#   financial time-series analysis can look right and still be wrong: a first
#   return set to 0, a return taken across a missing session, a feature that
#   uses the future, a train/test split that shuffles time
# - **Motivation**: existing agent benchmarks rarely test these financial and
#   temporal conventions under strict grading on hidden inputs
# - **Research questions** of `docs/01-prd.md`:
#   - `RQ1`: how accurately and reliably can agents do these tasks?
#   - `RQ2`: which financial capabilities are most challenging?
#   - `RQ3`: how often do agents introduce temporal errors, leakage, or
#     look-ahead bias?
#   - `RQ4`: how does performance differ across agent frameworks and model
#     families? Only the framework part is studied: one model
#   - `RQ5`: how consistent are the results across repeated attempts?
# - The data is synthetic only; the historical versus synthetic question is
#   future work (`D89`)

# %% [markdown]
# ## Cell 1.2: The 8 Tasks
#
# - 8 tasks in 7 families, each on a single synthetic asset; the agent gets an
#   instruction, a visible input, and an output contract
# - The verifier also grades the code on 1 or 2 hidden variants

# %%
# Show the frozen spec of each task.
display(utils.get_task_table())

# %% [markdown]
# # Part 2: Three Separate Studies

# %% [markdown]
# ## Cell 2.1: Pilot, Experiment 1, and Experiment 2
#
# - The 3 studies differ in tasks, frameworks, agent image, context length, and
#   isolation, so their success rates are never pooled into one number
# - The pilot ran 1 Goose attempt on 3 tasks, one of them used during
#   development; Experiment 1 ran Goose and OpenCode once on 6 tasks;
#   Experiment 2 ran 3 frameworks twice on 8 fresh tasks

# %%
# Count the trials and the strict passes of each study, kept apart.
display(utils.ex_cell2_1_get_phase_summary())

# %% [markdown]
# - The rest of this notebook is about Experiment 2

# %% [markdown]
# # Part 3: The Design of Experiment 2

# %% [markdown]
# ## Cell 3.1: The 3 Frameworks
#
# - The 3 configurations share the model, the 16,384-token context, the local
#   server, the agent image, the isolation, and the task bundles
# - They differ in the framework, its prompt, its tools, its stop rule, and its
#   output limit: a difference between frameworks is not causal evidence about
#   the framework alone

# %%
# Show the frozen configurations from their records.
display(utils.get_agent_configs())

# %% [markdown]
# ## Cell 3.2: The Trial Matrix
#
# - 8 tasks x 3 frameworks x 2 attempts = 48 trials, one at a time, in a
#   counterbalanced order frozen before trial 1
#   (`experiments/exp2_protocol/protocol.md`, commit `f864865`)
# - Round 1 runs the first attempt of all 24 pairs; round 2 runs the second
#   attempts in reverse order
# - Each trial: a fresh Harbor job, 600 s of agent time, no network except a
#   relay to the local model, and a networkless verifier
# - Retries only for confirmed infrastructure failures; an agent failure or
#   timeout is never retried

# %%
# Summarize the frozen trial order.
display(utils.ex_cell3_2_get_matrix_design())

# %% [markdown]
# # Part 4: The Results Load and Agree With the Published Numbers

# %% [markdown]
# ## Cell 4.1: Check the Published Numbers
#
# - The values below are the numbers published in the project README; the
#   notebook counts each one from the committed trial records and stops with an
#   error if any differs
# - They are checks, not the source of any result

# %%
# Published values, as a check of the counts below.
published = {
    "scheduled trials": 48,
    "scored trials": 48,
    "infrastructure retries": 0,
    "strict successes": 2,
    "agent timeouts": 18,
    "submitted scripts": 24,
    "scripts running on the visible input": 14,
    "complete output artifacts": 11,
    "schema-compliant submissions": 4,
    "matched numerical values": 5414,
    "comparable numerical values": 6730,
    "trials with comparable values": 10,
    "regrade agreement": 48,
    "pairs with the same outcome": 22,
    "pairs where both attempts passed": 0,
}
display(utils.ex_cell4_1_check(published))

# %% [markdown]
# # Part 5: The 13 Evaluation Metrics

# %% [markdown]
# ## Cell 5.1: Recompute Every Metric From the Public Records
#
# - The trial records, the original per-test outcomes, and the tool-call
#   outcomes of the release go through the same function that wrote
#   `metrics.json`; each recomputed value is compared with the committed one

# %%
# Recompute the metrics and compare them with metrics.json.
metrics, agreement = utils.ex_cell5_1_recompute_metrics()
print(
    "metric values that agree:",
    int(agreement["agree"].sum()),
    "of",
    int(agreement["values"].sum()),
)
display(agreement)

# %% [markdown]
# ## Cell 5.2: The 13 Metrics per Framework
#
# - Each cell is numerator / eligible denominator; the coverage is the eligible
#   denominator over the scheduled trials, shown when it is not all of them
# - **Verified task success** is the outcome; the other 12 are diagnostics and
#   never change a reward
# - **Numerical accuracy** is over the values that could be compared on the
#   visible input: high accuracy on a low coverage describes few trials
# - **Error recovery** reads a different tool-call record per framework (`D95`),
#   so it is not compared across frameworks
# - **Consistency** counts pairs with the same strict outcome: here every
#   agreeing pair failed twice, so it shows repeated failure, not reliable
#   success

# %%
# Format the 13 metrics per framework and overall.
display(utils.ex_cell5_2_get_metric_table(metrics))

# %% [markdown]
# # Part 6: Comparisons
#
# - Counts over 16 trials per framework, 6 per task, and 6 or 12 per family: they
#   describe this run; no significance test is applied and no framework is
#   ranked

# %% [markdown]
# ## Cell 6.1: Framework Level

# %%
# Show the strict passes and the main reliability counts per framework.
display(utils.ex_cell6_1_framework_table(metrics))

# %% [markdown]
# - OpenHands rarely reached the time limit; OpenCode reached it or crashed with
#   the `EPIPE` exit of `D90` in all 16 trials; Goose either stopped early or ran
#   to the limit
# - These are observed exits; their causes are inferred only where the evidence
#   shows them, e.g., OpenCode's file search, which the isolated network blocks
#   (`D94`)

# %% [markdown]
# ## Cell 6.2: Task Level
#
# - Each cell: reward (tests passed / tests; `timeout` at 600 s, `exit` a
#   non-zero agent exit)

# %%
# Show the reward and tests of both attempts per task and framework.
display(utils.ex_cell6_2_task_table())

# %% [markdown]
# ## Cell 6.3: Family Level (`R25`)

# %%
# Show the strict passes per task family and framework.
display(utils.ex_cell6_3_family_table(metrics))

# %% [markdown]
# ## Cell 6.4: Attempt Level

# %%
# Show the main metrics of attempt 1 and attempt 2.
display(utils.ex_cell6_4_attempt_table(metrics))

# %% [markdown]
# # Part 7: Consistency of the Two Attempts

# %% [markdown]
# ## Cell 7.1: Attempt Pairs
#
# - A pair is the 2 attempts of one framework on one task: 24 pairs

# %%
# Show the outcome classes of the pairs.
display(utils.ex_cell7_1_consistency_table(metrics))

# %% [markdown]
# - 22 of 24 pairs agree, but all 22 failed in both attempts and no pair passed
#   twice: the agreement reflects repeated failure
# - Each of the 2 passes was not repeated in the other attempt

# %% [markdown]
# # Part 8: Failure Analysis
#
# - **First failure**: one label per trial, in the precedence order of
#   `fin_ts_agents_diagnostics.FAILURE_LABELS`; the columns sum to the trials
# - **All applicable labels**: every label with evidence; a trial can carry
#   several, so these counts overlap and do not sum to the trials

# %% [markdown]
# ## Cell 8.1: First Failure per Framework

# %%
# Count the first failure of each trial per framework.
display(utils.get_failure_table(metrics, by="framework", all_labels=False))

# %% [markdown]
# ## Cell 8.2: First Failure per Task

# %%
# Count the first failure of each trial per task.
display(utils.get_failure_table(metrics, by="case", all_labels=False))

# %% [markdown]
# ## Cell 8.3: All Applicable Labels per Framework

# %%
# Count every applicable label per framework; the counts overlap.
display(utils.get_failure_table(metrics, by="framework", all_labels=True))

# %% [markdown]
# ## Cell 8.4: All Applicable Labels per Task

# %%
# Count every applicable label per task; the counts overlap.
display(utils.get_failure_table(metrics, by="case", all_labels=True))

# %% [markdown]
# - The most common first failures are no submission, a contract violation
#   (an output in the wrong format), and a timeout with an incomplete submission
# - A `timeout` first failure means an incomplete submission at the limit; a
#   timed-out trial with a script and every output gets its next label, or none
#   if it passed

# %% [markdown]
# # Part 9: The Seven Research Figures

# %% [markdown]
# ## Cell 9.1: Regenerate the Figures From the Committed Records
#
# - The committed figure script draws the 7 figures from `results.json` and
#   `metrics.json` into a temporary dir; each is compared with the committed PNG
#   of `experiments/exp2_figures/`

# %%
# Draw the 7 figures and compare them with the committed ones.
figure_dir = tempfile.mkdtemp(prefix="fts_figures_")
figures = utils.ex_cell9_1_render_figures(figure_dir)
display(figures.drop(columns="png"))

# %% [markdown]
# - Pixel-identical means the same image; the PNG bytes can still differ between
#   machines, because the compression library differs

# %% [markdown]
# ## Cell 9.2: Where Trials Stop
#
# - Per framework, the trials that reach each stage, from a submitted script to
#   strict success, out of 16 scheduled
# - Each stage counts trials on its own: a later stage can exceed an earlier one
#   only when its test ran on collected files

# %%
display(utils.show_figure(figures.loc["fig1_outcome_pipeline", "png"]))

# %% [markdown]
# ## Cell 9.3: Tests Passed per Task and Framework
#
# - Each cell gives the tests passed in both attempts; the 2 strict passes are
#   marked; most other cells pass only a few tests

# %%
display(utils.show_figure(figures.loc["fig2_task_by_framework", "png"]))

# %% [markdown]
# ## Cell 9.4: Numerical Accuracy and Coverage
#
# - Left: the share of expected values that could be compared; right: the share
#   of compared values that matched
# - Coverage is low for every framework, so a high accuracy describes few trials

# %%
display(utils.show_figure(figures.loc["fig3_numerical_accuracy", "png"]))

# %% [markdown]
# ## Cell 9.5: First Failure per Framework

# %%
display(utils.show_figure(figures.loc["fig4_failure_labels", "png"]))

# %% [markdown]
# ## Cell 9.6: Agent Runtime
#
# - Each dot is a trial; the bar is the median; the dashed line is the 600 s
#   limit, where Harbor stops the agent and grades what it left

# %%
display(utils.show_figure(figures.loc["fig5_runtime", "png"]))

# %% [markdown]
# ## Cell 9.7: Repeated-Attempt Consistency
#
# - No pair passed twice; the agreement comes from pairs that failed twice

# %%
display(utils.show_figure(figures.loc["fig6_consistency", "png"]))

# %% [markdown]
# ## Cell 9.8: Strict Success Versus Partial Correctness
#
# - Trials with comparable values, by numerical accuracy; filled markers passed
#   every test
# - Several trials matched every compared value and still failed: strict
#   success needs the format, the hidden variants, and the financial checks too
# - Trials without comparable values are counted under their framework, not
#   placed

# %%
display(utils.show_figure(figures.loc["fig7_strict_vs_diagnostic", "png"]))

# %% [markdown]
# # Part 10: Timeout Sensitivity

# %% [markdown]
# ## Cell 10.1: Two Readings of a Timed-Out Pass
#
# - The frozen protocol grades what a timed-out agent left (sections 5 and 6),
#   so its strict reward stands
# - PRD `R22` calls a run over the time limit an agent failure, in the context of
#   runs that do not pass; read alone, it would count such a run as a failure
# - The table only recounts the recorded rewards; no reward is changed

# %%
# Recount the strict passes under both readings.
display(utils.ex_cell10_1_timeout_sensitivity())

# %% [markdown]
# ## Cell 10.2: The OpenCode Pass on `FTS-01B`
#
# - The agent wrote `solve.py` and `returns.csv` before the limit; Harbor stopped
#   it at 600 s and graded the files: every test passed, including the re-run of
#   the script (`T4`) and the hidden variant (`T5`)
# - The model-free regrade gives the same reward from the saved files

# %%
# Show the record and the test groups of the timed-out pass.
display(utils.get_trial("x2.fts01b.A7i16.a2"))
display(utils.get_group_table(["x2.fts01b.A7i16.a2"]))

# %% [markdown]
# # Part 11: Reproducibility Findings

# %% [markdown]
# ## Cell 11.1: Regrade of the 48 Saved Submissions
#
# - Each saved submission was graded again by the frozen verifier with Harbor's
#   oracle agent and no model; 3 submissions that hold a link were regraded by
#   recreating the link inside the container (`D96`)

# %%
# Summarize the regrade agreement.
display(utils.ex_cell11_1_regrade_summary())

# %% [markdown]
# ## Cell 11.2: What Was Shown and What Was Not
#
# | Claim | Status |
# | :-- | :-- |
# | Regenerate the figures | Shown: here, pixel-identical |
# | Recompute the metrics from public records | Shown: here, every value agrees |
# | Regrade the saved submissions without a model | Shown on the project's Mac: 48 of 48 rewards and per-test outcomes |
# | Rebuild the 8 tasks from the released seed | Shown on the project's Mac: 8 of 8 frozen task hashes |
# | Reproduce the original agent trials | Not possible: the model samples without a seed |
# | Independent clean-machine reproduction | Not shown |
#
# - The commands are in `experiments/exp2_release/README.md`

# %% [markdown]
# # Part 12: Limitations, Conclusions, and Future Work

# %% [markdown]
# ## Cell 12.1: Limitations
#
# - **Synthetic data only**: no historical prices; the results describe these
#   synthetic tasks, not real markets
# - **One model**: `qwen3:8b` at a 16,384-token context
# - **Small samples**: 16 trials per framework and 2 attempts per pair; counts,
#   not population rates, and no significance test
# - **Confounded frameworks**: prompts, tools, stop rules, and output limits
#   differ, so framework differences are not causal
# - **Partial diagnostics**: numerical accuracy covers 10 of 48 trials and
#   temporal correctness 3 of 48; error recovery uses 3 different records
# - **Recorded deviations**: `D93` (a host-side summary fix during the matrix),
#   `D94` (OpenCode's blocked file search), `D95` (error-recovery records), and
#   `D96` (the link regrade)

# %% [markdown]
# ## Cell 12.2: Conclusions
#
# - Under strict grading, the 3 frameworks on `qwen3:8b` rarely solved these
#   tasks: 2 of 48 trials, and neither pass repeated in the other attempt
# - Most trials stopped early: half submitted no script, and few delivered every
#   output in the right format
# - Partial correctness is common but not success: trials that matched every
#   compared value still failed format, hidden-variant, or financial checks
# - The grading is reproducible: 48 of 48 saved submissions regrade to the same
#   outcome on every test

# %% [markdown]
# ## Cell 12.3: Future Work
#
# - Historical market data with a lawful, reproducible source
# - Other model families and sizes, and longer time limits
# - The remaining planned cases, e.g., backtesting (`FTS-06`)
# - A clean-machine reproduction of the release
