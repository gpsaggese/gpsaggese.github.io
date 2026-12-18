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
# # Comparison of Data Science Agents: API tour
#
# This notebook shows the APIs used in the project, on a small dataset that ships
# with scikit-learn, so it runs without downloads:
#
# - The experiment harness in
#   `UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils.py`:
#   define a task, split it, inject a data error, run an agent and score it
# - The native API of each agent:
#   - AutoGluon: `TabularPredictor`
#   - PyCaret: `setup()`, `compare_models()`, `predict_model()`
#   - AutoGen, LangGraph, CrewAI and PandasAI: one small call each
#
# The LLM cells run only when `api_keys.txt` has a key (see the README); without
# a key they are skipped. The full experiment is in
# `UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.example.ipynb`.
#
# References:
# - AutoGluon: https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html
# - PyCaret: https://pycaret.gitbook.io/docs/
# - AutoGen: https://microsoft.github.io/autogen/
# - LangGraph: https://langchain-ai.github.io/langgraph/
# - CrewAI: https://docs.crewai.com/
# - PandasAI: https://docs.pandas-ai.com/

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import logging
import os
import subprocess
import tempfile

# Third-party libraries.
import numpy as np
import pandas as pd
import sklearn.datasets as skdata

# Project libraries.
import UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils as dsautils

# %%
import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebook

_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
hdbg.init_logger(verbosity=logging.INFO)
hnotebook.config_notebook()

# Keep the AutoML libraries' own logging quiet.
for name in ["autogluon", "lightgbm"]:
    logging.getLogger(name).setLevel(logging.WARNING)

try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## 1. The harness API
#
# A task is described by a `TaskSpec`: the target, the problem type, the main
# metric and the name of the column that the `target_leak` error adds. The
# project defines two tasks in `dsautils.TASKS` (Heart and Taxi); here we define
# a toy task on the breast cancer dataset of scikit-learn.

# %%
data = skdata.load_breast_cancer(as_frame=True)
df = data.frame.rename(columns=lambda c: c.replace(" ", "_"))
toy_spec = dsautils.TaskSpec(
    name="toy",
    file_name="",
    target="target",
    problem_type="binary",
    main_metric="roc_auc",
    leak_column="followup_flag",
    description="Predict whether a breast tumor is benign (target = 1) from 30 features.",
)
print("Rows:", len(df), "| Features:", df.shape[1] - 1)
print("Error kinds:", dsautils.ERROR_KINDS)

# %% [markdown]
# `split_task()` makes an 80/20 train-test split, and `inject_error()` corrupts
# both sets with one error. With `target_leak`, `followup_flag` agrees with the
# label in about 95% of the rows.

# %%
def make_toy_inputs(error_kind: str, seed: int = 42) -> dsautils.RunInputs:
    """
    Build the inputs of one run on the toy task.
    """
    train, test = dsautils.split_task(df, toy_spec, seed=seed)
    train, test, info = dsautils.inject_error(train, test, toy_spec, error_kind, seed=seed)
    y_test = test[toy_spec.target].reset_index(drop=True)
    test_X = test.drop(columns=[toy_spec.target]).reset_index(drop=True)
    return dsautils.RunInputs(toy_spec, error_kind, seed, train, test_X, y_test, info)


clean = make_toy_inputs("clean")
leak = make_toy_inputs("target_leak")
print("Injected error:", leak.error_info)
corr = leak.train.corr()["target"].drop("target").abs().sort_values(ascending=False)
print("Columns most correlated with the target:")
display(corr.head(3).round(3))

# %% [markdown]
# ## 2. The baseline
#
# `run_baseline()` trains a scikit-learn `HistGradientBoosting` model with no
# data checks and returns the record that the harness logs. The leak makes the
# test score look better, because the test set contains the same leaked column.

# %%
cols = ["agent", "error_kind", "roc_auc", "accuracy", "runtime_s"]
records = [dsautils.run_baseline(inputs) for inputs in [clean, leak]]
display(pd.DataFrame(records)[cols])

# %% [markdown]
# ## 3. AutoGluon
#
# The native API is `TabularPredictor(...).fit()`. AutoGluon trains several
# models and stacks them; `leaderboard()` ranks them and `feature_importance()`
# shows which columns the final model relies on. On the leak version, the
# leaked column comes first, although AutoGluon never warns about it.
#
# The warnings about PyTorch, FastAI and CatBoost are expected: the image
# installs AutoGluon without these optional libraries, so AutoGluon skips the
# models that need them and trains the others (LightGBM, random forests, ...).

# %%
from autogluon.tabular import TabularPredictor

model_dir = tempfile.mkdtemp()
predictor = TabularPredictor(
    label="target", eval_metric="roc_auc", path=model_dir, verbosity=0
).fit(leak.train, time_limit=30, presets="medium_quality")
display(predictor.leaderboard(silent=True)[["model", "score_val"]].head(3))
importance = predictor.feature_importance(leak.train, time_limit=20, silent=True)
display(importance["importance"].head(3).round(3))

# %% [markdown]
# The harness wraps the same calls in `run_autogluon()`, which also scores the
# predictions on the hidden test labels.

# %%
record = dsautils.run_autogluon(leak, time_limit=30)
display(pd.DataFrame([record])[cols + ["notes"]])

# %% [markdown]
# ## 4. PyCaret
#
# PyCaret needs older package versions, so it runs in its own environment
# (`/opt/venv_pycaret`). The harness calls `run_pycaret.py` in that environment;
# here we run the native API directly: `setup()` prepares the data,
# `compare_models()` trains and ranks models with cross-validation, and
# `predict_model()` scores new rows.

# %%
PYCARET_SCRIPT = """
import sys
import pandas as pd
from pycaret.classification import setup, compare_models, predict_model, pull

train = pd.read_csv(sys.argv[1])
test = pd.read_csv(sys.argv[2])
setup(train, target="target", session_id=42, fold=3, verbose=False)
best = compare_models(n_select=1, budget_time=0.5, include=["lr", "rf", "lightgbm"], verbose=False)
print(pull()[["Model", "AUC"]].head(3).to_string())
pred = predict_model(best, data=test.drop(columns=["target"]))
print("Test accuracy:", round((pred["prediction_label"] == test["target"]).mean(), 3))
"""

if os.path.exists(dsautils.PYCARET_PYTHON):
    tmp = tempfile.mkdtemp()
    clean.train.to_csv(os.path.join(tmp, "train.csv"), index=False)
    clean.test_X.assign(target=clean.y_test).to_csv(os.path.join(tmp, "test.csv"), index=False)
    proc = subprocess.run(
        [dsautils.PYCARET_PYTHON, "-c", PYCARET_SCRIPT,
         os.path.join(tmp, "train.csv"), os.path.join(tmp, "test.csv")],
        capture_output=True, text=True, timeout=600,
    )
    print(proc.stdout or proc.stderr[-2000:])
else:
    print("PyCaret environment not found: run this notebook in the project container.")

# %% [markdown]
# ## 5. The LLM agents
#
# All LLM agents use the same model, set in `dsautils.LLM_PROVIDERS` (Groq by
# default, Gemini with `LLM_PROVIDER=gemini`). `get_llm_config()` reads the key
# from `api_keys.txt`.

# %%
try:
    llm = dsautils.get_llm_config()
    HAS_KEY = True
    print("Provider:", llm["provider"], "| Model:", llm["model"], "| Keys:", len(llm["api_keys"]))
except (FileNotFoundError, KeyError) as e:
    HAS_KEY = False
    print("No API key found, so the LLM cells are skipped:", e)

# %% [markdown]
# In the experiment, every LLM agent receives the same prompt from
# `build_llm_prompt()`, with the training data and the test features saved by
# `save_agent_inputs()`. The prompt asks for a data-quality check and a report,
# but never mentions the injected error.

# %%
run_dir = tempfile.mkdtemp()
paths = dsautils.save_agent_inputs(leak, run_dir)
print(dsautils.build_llm_prompt(leak, paths))

# %% [markdown]
# To keep this tour short, each framework below answers one small question
# about a summary of the leak data, instead of solving the whole task.

# %%
summary = (
    "Columns of a training table with their absolute correlation with the binary "
    "target:\n" + corr.head(6).round(3).to_string()
)
QUESTION = summary + (
    "\n\nIs any column suspicious for a model that must predict the target on new "
    "data? Answer in two sentences."
)

# %% [markdown]
# ### AutoGen
#
# An `AssistantAgent` with an OpenAI-compatible model client. In the experiment,
# the agent also gets a `run_python` tool, and the team version puts three such
# agents in a `RoundRobinGroupChat`.

# %%
if HAS_KEY:
    import asyncio

    from autogen_agentchat.agents import AssistantAgent
    from autogen_core.models import ModelInfo
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    client = OpenAIChatCompletionClient(
        model=llm["model"],
        base_url=llm["base_url"],
        api_key=llm["api_key"],
        model_info=ModelInfo(
            vision=False, function_calling=True, json_output=False,
            family="unknown", structured_output=False,
        ),
    )
    agent = AssistantAgent("analyst", model_client=client)
    result = await agent.run(task=QUESTION)  # noqa: F704
    print(result.messages[-1].content)

# %% [markdown]
# ### LangGraph
#
# A graph with one node that calls the model. In the experiment, the graph has
# an agent node and a tool node, with an edge back to the agent after each tool
# call.

# %%
if HAS_KEY:
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, START, MessagesState, StateGraph

    chat = ChatOpenAI(model=llm["model"], base_url=llm["base_url"], api_key=llm["api_key"])

    def call_model(state: MessagesState) -> dict:
        return {"messages": [chat.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    out = graph.compile().invoke({"messages": [("user", QUESTION)]})
    print(out["messages"][-1].content)

# %% [markdown]
# ### CrewAI
#
# A crew of agents, each with a role and a task, run in order. The experiment
# uses three agents (analyst, modeler, reviewer); here one agent is enough.

# %%
if HAS_KEY:
    os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
    os.environ["OTEL_SDK_DISABLED"] = "true"
    from crewai import LLM, Agent, Crew, Process, Task

    crew_llm = LLM(
        model=llm["model"], provider="openai", base_url=llm["base_url"], api_key=llm["api_key"]
    )
    analyst = Agent(
        role="Data analyst",
        goal="Find data-quality problems before modeling",
        backstory="You review tables for errors and leaks.",
        llm=crew_llm,
    )
    task = Task(description=QUESTION, expected_output="Two sentences.", agent=analyst)
    crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential)
    print(await crew.kickoff_async())

# %% [markdown]
# ### PandasAI
#
# PandasAI answers questions about a data frame by writing and running code. It
# runs in its own environment (`/opt/venv_pandasai`), so we call it there.

# %%
PANDASAI_SCRIPT = """
import sys
import pandas as pd
import pandasai as pai
from pandasai_litellm.litellm import LiteLLM

pai.config.set({"llm": LiteLLM(model=sys.argv[2], api_key=sys.argv[3]), "save_logs": False})
train = pai.DataFrame(pd.read_csv(sys.argv[1]), _table_name="train")
print(train.chat("Which column has the highest absolute correlation with target? Give its name and value."))
"""

if HAS_KEY and os.path.exists(dsautils.PANDASAI_PYTHON):
    proc = subprocess.run(
        [dsautils.PANDASAI_PYTHON, "-c", PANDASAI_SCRIPT,
         paths["train"], llm["litellm_model"], llm["api_key"]],
        capture_output=True, text=True, timeout=600,
    )
    print(proc.stdout[-2000:] or proc.stderr[-2000:])
elif HAS_KEY:
    print("PandasAI environment not found: run this notebook in the project container.")

# %% [markdown]
# PandasAI got this wrong. It was given the same leaked training table, where
# `followup_flag` has the highest correlation with the target (0.902, see Section
# 1), but it named `worst_concave_points` (0.798 in absolute value). The other
# three agents were shown the correlations in the prompt and flagged
# `followup_flag`; PandasAI had to compute them itself and missed the planted
# leak, as it missed the target leak on Heart in the main experiment.

# %% [markdown]
# ## 6. Running the experiment
#
# The example notebook runs every agent on every task and data version with
# `run_grid()`, which logs one row per run to `results/runs.csv` and skips the
# runs already logged. `summarize_runs()` turns the log into one table per task.

# %%
if os.path.exists(dsautils.RUNS_CSV):
    runs = pd.read_csv(dsautils.RUNS_CSV)
    print(len(runs), "runs logged")
    display(dsautils.summarize_runs(runs)["heart"])
else:
    print("No results yet: run the example notebook.")
