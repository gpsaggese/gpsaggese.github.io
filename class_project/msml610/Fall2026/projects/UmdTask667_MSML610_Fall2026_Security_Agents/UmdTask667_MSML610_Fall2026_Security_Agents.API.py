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
# # AI Security Agents API
#
# - This notebook walks through the small library that scores AI security agents
#   against a labelled Python benchmark, using one vulnerable SQL injection
#   snippet and its safe twin
# - The pedagogical arc:
#   - Snippets: the header of each snippet holds its ground-truth label
#   - Findings: every agent reports in one normalized format
#   - Scoring: findings are matched to labels and turned into metrics
#   - LLM wrapper: the fixed prompt and the parser of the model answer
#   - VulnLLM-R wrapper: the prompt and parser of a fine-tuned security model
#   - Qwen agent: a LangGraph graph that analyzes, verifies, and emits findings

# %%
# %load_ext autoreload
# %autoreload 2

# %%
# Install the packages imported by `llm_lib.py` and `qwen_agent_lib.py`; the other
# packages are in the Docker image.
# !pip install -q openai==3.40.0 langgraph==1.2.25

from importlib.metadata import version

import openai

print("openai version: ", openai.__version__)
print("langgraph version: ", version("langgraph"))

# %%
import json
import logging

import pandas as pd

from lib import benchmark_lib as benlib
from lib import findings_lib as finlib
from lib import llm_lib as llmlib
from lib import qwen_agent_lib as qwenlib
from lib import scoring_lib as scolib
from lib import vulnllm_lib as vulllib

# %%
import helpers.hnotebook as hnotebook

import UmdTask667_MSML610_Fall2026_Security_Agents_utils as utils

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
# - **What problem it solves**: compare AI security agents fairly, by running
#   every agent on the same labelled snippets and scoring all of them the same way
# - **Key abstraction**: a normalized finding, so the output of any tool can be
#   compared with the label of a snippet
# - **Mental model**:
#
# | Object | Description | Comments |
# |--------|-------------|----------|
# | `benchmark/<type>/<id>.py` | Snippet, label in its header | 3 types |
# | `benlib.load_labels()` | `labels.csv` as a typed table | 1 row per snippet |
# | `finlib.make_finding()` | A weakness reported by an agent | Same for all agents |
# | `scolib.score_snippets()` | Match findings to labels | 1 row per snippet |
# | `scolib.compute_metrics()` | Matches to metrics | Precision, recall, MCC |
# | `llmlib.build_messages()` | Fixed prompt of the plain LLM | No API call here |
# | `vulllib.build_messages()` | Prompt of VulnLLM-R | No model call here |
# | `qwenlib.build_graph()` | LangGraph agent: analyze, verify, emit | Fake model here |
#
# - **Key modules**:
#   - `benchmark_lib`: parse, validate, and anonymize snippets
#   - `findings_lib`: the finding format and the readers of agent output
#   - `scoring_lib`: scoring and metrics
#   - `llm_lib`: prompt, cached model call, and answer parsing
#   - `vulnllm_lib`: prompt and answer parsing of VulnLLM-R
#   - `qwen_agent_lib`: the LangGraph agent and its prompts and optional steps

# %% [markdown]
# # Part 1: Snippets and Labels

# %% [markdown]
# ## Cell 1.1: Read the label in a snippet header
#
# - The header docstring of a snippet is the single source of truth for its label
# - `labels.csv` is generated from the headers

# %%
# Parse the header of a vulnerable snippet.
header = benlib.parse_header("benchmark/seeded/SEED-001.py")

display(pd.Series(header, name="SEED-001").to_frame())

# %% [markdown]
# ## Cell 1.2: Validate the benchmark and load the labels

# %%
# Check every header and that `labels.csv` is in sync with the headers.
errors = benlib.validate_benchmark(
    "benchmark", labels_file="benchmark/labels.csv"
)
print("errors=", errors)

# %%
# Load the labels with typed columns.
labels = benlib.load_labels("benchmark/labels.csv")

display(
    labels.groupby(["type", "vulnerable"]).size().rename("n_snippets").to_frame()
)

# %% [markdown]
# ## Cell 1.3: Hide the answer from the agent
#
# - An agent must not see the header or the `# {!LINE}` markers
# - `strip_answers()` also returns the line offset, so that
#   `original_line = stripped_line + offset`

# %%
# Strip the label from a snippet.
code, offset = benlib.strip_answers("benchmark/seeded/SEED-001.py")

print("offset=", offset)
print("\n".join(code.splitlines()[:6]))

# %% [markdown]
# # Part 2: Findings

# %% [markdown]
# ## Cell 2.1: Build a finding
#
# - Every agent output is converted to the same columns, `FINDING_COLUMNS`
# - A missing field is filled with an empty value, so any tool fits

# %%
# Report a finding on the bug lines of `SEED-001`.
finding = finlib.make_finding(
    snippet_id="SEED-001",
    agent="demo",
    run_id="r1",
    line=41,
    cwe=89,
    severity="high",
    explanation="The email is formatted into the SQL string.",
)

display(pd.Series(finding, name="finding").to_frame())

# %% [markdown]
# ## Cell 2.2: Read the committed findings
#
# - Each run is stored as `results/normalized/<agent>/<run_id>.findings.jsonl`
#   plus a `.meta.json` file

# %%
# Count the findings of every committed run.
findings = finlib.read_findings("results/normalized")

display(
    findings.groupby(["agent", "run_id"]).size().rename("n_findings").to_frame()
)

# %% [markdown]
# # Part 3: Scoring

# %% [markdown]
# ## Cell 3.1: Score one pair of snippets
#
# - A pair is a vulnerable snippet and its safe twin, so an agent that flags
#   everything is caught by the twin
# - A finding localizes the bug if it is within `LINE_WINDOW` lines of a bug line

# %%
# Show the pair of the finding above.
pair_id = labels.set_index("snippet_id").loc["SEED-001", "pair_id"]
pair_labels = labels[labels["pair_id"] == pair_id]

display(pair_labels[["snippet_id", "vulnerable", "cwe", "bug_lines"]])

# %%
# Score the finding against the pair.
demo_findings = pd.DataFrame([finding], columns=list(finlib.FINDING_COLUMNS))
scored = scolib.score_snippets(pair_labels, demo_findings)

display(scored)

# %% [markdown]
# ## Cell 3.2: Turn the matches into metrics

# %%
# Compute the metrics of this one-pair run.
metrics = scolib.compute_metrics(scored)

display(pd.Series(metrics, name="value").to_frame())

# %% [markdown]
# ## Cell 3.3: A finding too far from the bug does not localize it

# %%
# Move the finding beyond the line window; the snippet stays flagged.
print("LINE_WINDOW=", scolib.LINE_WINDOW)
far_findings = demo_findings.assign(line=60)
far_scored = scolib.score_snippets(pair_labels, far_findings)

display(far_scored[["snippet_id", "flagged", "localized_line"]])

# %% [markdown]
# # Part 4: The Plain LLM Wrapper

# %% [markdown]
# ## Cell 4.1: Build the prompt
#
# - The plain LLM baseline sends each stripped snippet with line numbers
# - The same prompt is used for every snippet, so only the code changes

# %%
# Build the chat messages for the stripped snippet.
messages = llmlib.build_messages(code)

print("roles=", [message["role"] for message in messages])
print(messages[1]["content"][:600])

# %% [markdown]
# ## Cell 4.2: Parse the model answer

# %%
# Convert a model answer into findings.
answer = (
    '{"findings": [{"line": 41, "cwe": 89, "severity": "high", '
    '"confidence": 0.9, "explanation": "SQL built from user input", '
    '"fix": "Use a bound parameter"}]}'
)
parsed = llmlib.parse_findings(answer, case_file="case_demo.py", agent="demo")

display(pd.DataFrame(parsed)[["case_file", "line", "cwe", "severity", "fix"]])

# %%
# An answer that is not valid JSON gives `None`, so the runner can retry.
invalid = llmlib.parse_findings(
    "no json", case_file="case_demo.py", agent="demo"
)

print("invalid=", invalid)

# %% [markdown]
# # Part 5: The VulnLLM-R Wrapper

# %% [markdown]
# ## Cell 5.1: Build the prompt
#
# - VulnLLM-R is a 7B reasoning model fine-tuned for vulnerability detection
# - We use the prompt of its authors, as one user message with no system prompt
# - The `line` config also numbers the lines and asks for a location, which the
#   model was not trained to give

# %%
# Build the authors' prompt and the one that asks for a line.
native = vulllib.build_messages(code)
with_line = vulllib.build_messages(code, config="line")

print("roles=", [message["role"] for message in native])
print(native[0]["content"][:500])
print("asks_for_line=", "#line:" in with_line[0]["content"])

# %% [markdown]
# ## Cell 5.2: Parse the model answer
#
# - The model thinks step by step and ends with `## Final Answer`, a `#judge:`
#   verdict, and a `#type:` CWE
# - A snippet judged `yes` becomes one finding with no line, like Vulnhuntr

# %%
# Convert a model answer into findings.
answer = (
    "Step 1: the query is built from a request parameter.\n"
    "## Final Answer\n#judge: yes\n#type: CWE-89\n"
)
parsed = vulllib.parse_answer(answer, case_file="case_demo.py", agent="demo")

display(pd.DataFrame(parsed)[["case_file", "line", "cwe"]])

# %% [markdown]
# ## Cell 5.3: A missing verdict is not a safe snippet
#
# - A safe snippet gives an empty list
# - An answer cut before the final answer gives `None`: the runner leaves the
#   snippet out of the scoring instead of counting it as safe

# %%
# Compare a safe verdict with an answer that was cut short.
safe = vulllib.parse_answer(
    "## Final Answer\n#judge: no\n#type: N/A", case_file="case_demo.py", agent="demo"
)
cut = vulllib.parse_answer(
    "Step 1: the code reads a path and then", case_file="case_demo.py", agent="demo"
)

print("safe=", safe)
print("cut=", cut)

# %% [markdown]
# # Part 6: The Qwen Agent

# %% [markdown]
# ## Cell 6.1: A graph of model calls
#
# - The agent is a LangGraph graph: `analyze` lists candidate bugs, `verify` keeps
#   the real ones, and `emit` writes findings in the normalized format
# - The graph calls `client.chat.completions.create()` once per step, so a stand-in
#   client that replays canned answers lets us run it with no model
# - In the study the client is a local Ollama server running Qwen3.5-4B or 9B

# %%
# Replay one candidate from `analyze` and a verdict from `verify`.
analyze_answer = json.dumps(
    {
        "findings": [
            {
                "line": 21,
                "cwe": 89,
                "severity": "high",
                "explanation": "The query is built from a request parameter.",
            }
        ]
    }
)
real = json.dumps({"verdicts": [{"id": 0, "real": True, "reason": "No binding."}]})

client = utils.make_fake_client([analyze_answer, real])
graph = qwenlib.build_graph(client, "fake-model")
state = graph.invoke({"code": code, "case_file": "case_demo.py"})

print("status=", state["status"])
print("stages=", [step["stage"] for step in state["trace"]])
display(pd.DataFrame(state["findings"])[["case_file", "line", "cwe", "severity"]])

# %% [markdown]
# ## Cell 6.2: The verify step removes a false alarm
#
# - A single call reports every candidate; the graph asks the model a second time
#   whether each one is real
# - This is why the graph cut the Qwen-9B false positive rate from 0.93 to 0.10 in
#   the study, at the cost of recall

# %%
# Replay a verdict that rejects the candidate.
rejected = json.dumps(
    {"verdicts": [{"id": 0, "real": False, "reason": "The value is validated."}]}
)

client = utils.make_fake_client([analyze_answer, rejected])
graph = qwenlib.build_graph(client, "fake-model")
state = graph.invoke({"code": code, "case_file": "case_demo.py"})

print("n_candidates=", len(state["candidates"]))
print("n_findings=", len(state["findings"]))

# %% [markdown]
# ## Cell 6.3: Optional steps and prompts
#
# - The study varies two things:
#   - The prompt: chain of thought (`cot=True`), few-shot examples
#     (`fewshot=True`), or both
#   - The graph: `sweep=True` (A1) adds one narrow check per weakness category,
#     and `localize=True` (A2) adds a step that re-pins the line and CWE
# - A2 does not change which snippets are flagged, only where the finding points

# %%
# Add the localize step: one more model call, with a new line and class.
localized = json.dumps({"line": 22, "cwe": 89})

client = utils.make_fake_client([analyze_answer, real, localized])
graph = qwenlib.build_graph(client, "fake-model", localize=True)
state = graph.invoke({"code": code, "case_file": "case_demo.py"})

print("n_sweep_checks=", len(qwenlib.SWEEP_CHECKS))
print("stages=", [step["stage"] for step in state["trace"]])
print("line=", state["findings"][0]["line"], "orig_line=", 21)

# %% [markdown]
# ## Cell 6.4: A bad answer is not a safe snippet
#
# - Each model step retries once on an answer that is not valid JSON
# - After a second bad answer the snippet gets `parse_error` and no findings: the
#   runner leaves it out of the scoring, as for VulnLLM-R

# %%
# Replay two answers that are not JSON.
client = utils.make_fake_client(["not json", "still not json"])
graph = qwenlib.build_graph(client, "fake-model")
state = graph.invoke({"code": code, "case_file": "case_demo.py"})

print("status=", state["status"])
print("n_retries=", state["n_retries"])
print("n_findings=", len(state["findings"]))

# %% [markdown]
# ## Summary: The Mental Model
#
# - The header of each snippet is the label, and `labels.csv` is generated from it
# - Every agent, rule-based or LLM, is reduced to the same finding columns
# - A snippet is flagged if the agent reports anything on it; a finding localizes
#   a bug only within `LINE_WINDOW` lines of a bug line
# - Pairs of a vulnerable snippet and its safe twin penalize agents that flag
#   everything
# - An answer without a verdict is left out of the scoring, never counted as safe
# - The Qwen agent is a graph of model calls: a verify step trades recall for fewer
#   false alarms, and optional steps change the prompt or the localization
