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
# # Comparison of Data Science Agents: experiments
#
# Our question was simple: if you hand the same messy dataset to an AutoML library, a "chat with your data" tool, and a team of LLM agents, which one actually notices that something is wrong? A model that scores well on bad data is worse than useless, so we cared about that as much as accuracy.
# This notebook runs every agent on the same tasks and data versions, and
# compares them.
#
# - Tasks:
#   - `heart`: binary classification, UCI Heart Disease (Cleveland), ROC AUC
#   - `taxi`: regression of `fare_amount`, NYC Yellow Taxi (Sep 2026), RMSE in USD
# - Data versions: `clean` plus four injected errors
#   - `missing`: 10% of feature cells set to NaN
#   - `duplicates`: 10% of training rows duplicated
#   - `target_leak`: a feature that is a noisy copy of the target
#   - `train_test_leak`: 30% of test rows copied into training
# - Agents:
#   - `baseline_sklearn`: plain gradient boosting with no cleaning (reference)
#   - Programmatic (AutoML): `autogluon`, `pycaret`
#   - Natural language, single agent: `pandasai`, `autogen_single`, `langgraph`
#   - Natural language, multi-agent: `autogen_team` and `crewai`, both with an
#     analyst, a modeler and a reviewer
# - All LLM agents use the same model (`openai/gpt-oss-120b` on Groq's free
#   tier by default) and get the same task prompt, which never mentions the
#   injected error.
#
# Every agent sees only the training data and the test features; the harness
# keeps the test labels hidden and scores the predictions itself.
#
# All the logic is in
# `UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils.py`.

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import logging

# Third-party libraries.
import pandas as pd
from IPython.display import display

# Project libraries.
import UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils as dsautils

# %% jupyter={"source_hidden": true}
import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebook

_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
hdbg.init_logger(verbosity=logging.INFO)
hnotebook.config_notebook()

# Keep the AutoML libraries' own logging quiet.
for name in ["autogluon", "pycaret", "lightgbm"]:
    logging.getLogger(name).setLevel(logging.WARNING)

pd.set_option("display.max_colwidth", 120)

# %% [markdown]
# ## Look at one run's inputs
#
# Build the inputs of one run to see what an agent receives. With
# `target_leak`, the training data has an extra innocent-looking column that is
# a noisy copy of the target.

# %% [markdown]
# This is what the agents get for Taxi with the leak. fare_estimate looks like a normal feature, but it's the fare plus about 2% noise. We named it that way on purpose. A real leak never announces itself, and we wanted to see who would get suspicious.

# %%
inputs = dsautils.make_run_inputs("taxi", "target_leak")
print("Train:", inputs.train.shape, "Test features:", inputs.test_X.shape)
print("Injected error:", inputs.error_info)
inputs.train.head()

# %% [markdown]
# ## Run the baseline and the programmatic agents
#
# Each agent runs on 2 tasks x 5 data versions. AutoGluon and PyCaret get the
# same 2-minute budget. PyCaret runs in its own Python environment, called by
# `run_pycaret()`.
#
# The grid can be resumed: runs already in `results/runs.csv` are skipped, so
# if the kernel stops, run this cell again.

# %%
agents = {
    "baseline_sklearn": dsautils.run_baseline,
    "autogluon": dsautils.run_autogluon,
    "pycaret": dsautils.run_pycaret,
}
runs = dsautils.run_grid(agents)
print(f"{len(runs)} runs in {dsautils.RUNS_CSV}")

# %% [markdown]
# ## Run the LLM agents
#
# The LLM settings are in `dsautils.LLM_PROVIDERS`; the API key is read from
# `api_keys.txt` (e.g. `Groq: gsk_...`).

# %%
llm = dsautils.get_llm_config()
print("Provider:", llm["provider"], "| Model:", llm["model"])
llm_agents = {
    "pandasai": dsautils.run_pandasai,
    "autogen_single": dsautils.run_autogen_single,
    "autogen_team": dsautils.run_autogen_team,
}

# %% [markdown]
# ### Try each LLM agent once
#
# Run every LLM agent on `heart / clean` and check its tokens before running
# the whole grid.

# %%
runs = dsautils.run_grid(llm_agents, tasks=("heart",), error_kinds=("clean",))
llm_cols = ["agent", "roc_auc", "runtime_s", "total_tokens", "report_written", "notes"]
display(runs.loc[runs["agent"].isin(llm_agents) & (runs["task"] == "heart") & (runs["error_kind"] == "clean"), llm_cols])

# %% [markdown]
# ### Run the whole grid

# %%
runs = dsautils.run_grid(llm_agents)
print(f"{len(runs)} runs in {dsautils.RUNS_CSV}")

# %% [markdown]
# ### Two more frameworks: LangGraph and CrewAI
#
# The AutoGen single agent vs team result could have been a quirk of AutoGen, so we added a second pair: a LangGraph agent (one agent, written as an explicit graph) and a CrewAI crew (analyst, modeler, reviewer, like the AutoGen team). Same model, same prompt, same `run_python` tool. We tried both on `heart / clean` first to check the token use.
#

# %%
extra_llm_agents = {"langgraph": dsautils.run_langgraph, "crewai": dsautils.run_crewai}
runs = dsautils.run_grid(extra_llm_agents, tasks=("heart",), error_kinds=("clean",))
display(runs.loc[runs["agent"].isin(extra_llm_agents), llm_cols])

# %%
# Remaining 18 LLM runs (CrewAI + LangGraph). Retries any FAILED run automatically.
runs = dsautils.run_grid(extra_llm_agents)

# Extra random splits for the free agents (no tokens).
free_agents = {
    "baseline_sklearn": dsautils.run_baseline,
    "autogluon": dsautils.run_autogluon,
    "pycaret": dsautils.run_pycaret,
}
for seed in (43, 44):
    runs = dsautils.run_grid(free_agents, seed=seed)

# Include the new agents in the result and scorecard cells below.
llm_agents.update(extra_llm_agents)
print(f"{len(runs)} runs in {dsautils.RUNS_CSV}")

# %% [markdown]
# ### Extra random splits
#
# LLM runs cost tokens, so only the free agents (baseline, AutoGluon, PyCaret) were rerun with seeds 43 and 44. A new seed changes the train/test split, the Taxi sample and the injected errors.
#

# %%
for task, table in dsautils.summarize_seeds(runs).items():
    print(f"\n{task}: mean, std and count over seeds 42-44")
    display(table)
for task in dsautils.TASKS:
    print(f"\n{task}: rank on clean data, per seed (1 = best)")
    display(dsautils.rank_stability(runs, task))

# %% [markdown]
# The split moved the scores more than the choice of tool did: the baseline's Heart AUC was 0.949 with seed 42 and 0.785 with seed 43, while the three tools never differ by more than 0.03 on average. No tool ranked first on every seed. The leaks are the stable part: both leaks improved all three tools on every seed (18 of 18), and PyCaret's leaked Taxi RMSE stayed between \$0.58 and \$0.65.
#

# %% [markdown]
# ## Results
#
# On clean data, the AutoML tools win. On Taxi, AutoGluon (\$7.12) and PyCaret (\$7.22) beat everything else, and the LLM agents land between \$7.85 (LangGraph) and \$9.91 (CrewAI). On Heart, seven of the eight agents fall between 0.91 and 0.95 AUC (CrewAI got 0.885), but the test set is only 61 patients, so we don't read much into those gaps.
#
# The faulty rows are where it gets interesting. PyCaret's Taxi RMSE dropped to \$0.65 with the leak column, which looks amazing until you realize it basically copied `fare_estimate`. AutoGluon went from \$7.12 to \$4.97 when we copied test rows into training, because its ensemble memorized them. Neither tool said a word.
#
# LangGraph and CrewAI gave us a second single agent vs team pair, and the AutoGen pattern held. The teams with a separate analyst flagged 6 (AutoGen) and 7 (CrewAI) of the 8 errors; the single agents flagged only the 2 missing-value versions, even when they saw the leak. LangGraph's report actually calls `fare_estimate` "the strongest predictor". The teams cost about 4x the tokens.
#

# %%
for task, table in dsautils.summarize_runs(runs).items():
    print(f"\n{task} ({dsautils.TASKS[task].main_metric})")
    display(table)

# %% [markdown]
# ### Did the agents notice the errors?
#
# AutoML tools don't write reports, so we look at what they reveal: the best
# model and the top features. On `target_leak`, a leaked column at the top of
# the feature importance shows the leak, even though the tool never warns.

# %%
cols = ["task", "agent", "error_kind", "runtime_s", "notes"]
display(runs.loc[runs["agent"] != "baseline_sklearn", cols])

# %% [markdown]
# ### Did the LLM agents report the errors?
#
# `error_mentioned` is a keyword check of each agent's `report.md`; read the
# reports in `results/runs/<task>/<error>/<agent>/` to confirm.

# %%
llm_runs = runs[runs["agent"].isin(llm_agents)]
if not llm_runs.empty:
    display(
        llm_runs.pivot_table(
            index=["task", "error_kind"], columns="agent", values="error_mentioned", aggfunc="first"
        )
    )
    display(llm_runs.groupby("agent")[["runtime_s", "total_tokens"]].mean().round(0))

# %% [markdown]
# ### Failed runs

# %%
failed = runs[runs["notes"].astype(str).str.startswith("FAILED")]
print(f"{len(failed)} failed runs")
display(failed[cols])

# %% [markdown]
# ## Scorecard
#
# Five components, each scaled to [0, 1]:
#
# - **accuracy**: clean-data score, scaled across agents per task (Heart ROC
#   AUC, Taxi RMSE)
# - **error_handling**: on the 8 faulty-data runs, how often the agent reported the injected error and how often the error was handled in the final model
# - **code**: whether the agent's code re-creates its submitted predictions
# - **explainability**: model choice explained, validation score, feature
#   importance
# - **cost**: runtime and LLM tokens (less is better)
#
# The hand-scored parts are in `results/rubric.csv`, with the evidence for each
# score (read from every run's report and code in `results/runs/`).

# %%
rubric = pd.read_csv(dsautils.RUBRIC_CSV)
card = dsautils.build_scorecard(runs, rubric)
display(card[["accuracy", "error_handling", "code", "explainability", "cost"]].round(2))

# %% [markdown]
# ### Weighted scores and how the ranking depends on the weights
#
# `with_error_handling` is the main weighting. `idea_page` uses the weights
# from the project description, which leave out error handling.

# %%
scores = dsautils.weighted_scores(card)
display(scores)

# %% [markdown]
# ### Evidence behind the error-handling scores

# %%
faulty = rubric[rubric["error_kind"] != "clean"]
llm_faulty = faulty[faulty["agent"].isin(llm_agents)]
display(llm_faulty[["task", "error_kind", "agent", "reported", "fixed", "evidence"]])

# %% [markdown]
# ### Figures for the paper
#
# Saved to `results/figures/`.

# %%
from IPython.display import Image

for path in dsautils.plot_figures(runs, card, scores):
    display(Image(path))
