# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.0
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # AI Security Agents: Which Agent Finds Real Vulnerabilities?
#
# - This notebook replays the committed results of 9 agent runs on the 62-snippet
#   benchmark, so it needs no API key and starts no agent
# - The pedagogical arc:
#   - Load the labels and the normalized findings of every run
#   - Score each run: detection, false alarms, and a recall vs FPR plot
#   - Break recall down by snippet type and OWASP category
#   - Study the errors of one agent
#   - Answer the project questions

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import logging

import pandas as pd

import benchmark_lib as benlib
import findings_lib as finlib
import scoring_lib as scolib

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
# # Part 1: Load the Benchmark and the Results

# %% [markdown]
# ## Cell 1.1: Load labels, findings, and runs
#
# - The benchmark has 62 snippets: seeded bugs, secure look-alikes, and real CVEs
#   as a vulnerable and a fixed version
# - Each run is one agent configuration and has its metadata

# %%
# Load the labels and the normalized findings of all committed runs.
labels = benlib.load_labels("benchmark/labels.csv")
findings = finlib.read_findings("results/normalized")
runs = finlib.read_runs("results/normalized")

display(runs[["agent", "run_id", "n_snippets"]])

# %% [markdown]
# ## Cell 1.2: Choose the runs to compare
#
# - Smoke tests review only 1 or 2 snippets
# - A `fresh` run repeats `r1` of the same tool with the same findings

# %%
# Keep the runs of the README table.
# shortcut: filters by hand, add a flag to the run metadata if runs keep growing.
runs = runs[(runs["n_snippets"] >= 10) & (runs["run_id"] != "fresh")]

display(runs[["agent", "run_id", "n_snippets"]])

# %% [markdown]
# # Part 2: Score the Runs

# %% [markdown]
# ## Cell 2.1: Metrics per run
#
# - A snippet is flagged if the agent reports anything on it
# - `fpr` is the share of safe snippets flagged, `mcc` balances all 4 outcomes
# - `ai_deep_sast r2_partial` covers only 16 snippets, so do not compare it with
#   the other rows
# - `vulnllm_r` is the local 7B model VulnLLM-R (Q8_0): `r1` uses its authors'
#   prompt, `line_r1` also numbers the lines and asks for a line

# %%
# Score every run against the labels.
scores = scolib.score_runs(labels, findings, runs)
columns = [
    "agent",
    "run_id",
    "n_snippets",
    "tp",
    "fp",
    "fn",
    "tn",
    "precision",
    "recall",
    "f1",
    "fpr",
    "mcc",
]

display(scores[columns].round(2))

# %% [markdown]
# ## Cell 2.2: Recall vs false positive rate
#
# - The best agent is in the top left: high recall and few false alarms
# - A point on the diagonal is no better than flagging snippets at random

# %%
# Plot every run.
utils.plot_recall_vs_fpr(scores)

# %% [markdown]
# ## Cell 2.3: Youden J and localization
#
# - `youden_j` is recall minus FPR: 0 is no better than flagging at random
# - Localization needs a line: Vulnhuntr and both `vulnllm_r` runs report none, so
#   their localization metrics are `NaN`
# - `line_r1` asked VulnLLM-R for a line, but none of its 16 answers gave one

# %%
# Add Youden J and show the localization metrics of every run.
scores["youden_j"] = scores["recall"] - scores["fpr"]

display(
    scores[
        [
            "agent",
            "run_id",
            "recall",
            "fpr",
            "youden_j",
            "recall_line",
            "recall_strict",
            "cwe_accuracy",
        ]
    ].round(2)
)

# %% [markdown]
# # Part 3: Where the Agents Differ

# %% [markdown]
# ## Cell 3.1: Recall by snippet type
#
# - Seeded bugs are written by us; CVEs are real code before the fix

# %%
# Share of vulnerable snippets flagged, per type.
recall_by_type = utils.get_recall_by_category(labels, findings, runs, dim="type")

display(recall_by_type.round(2))

# %% [markdown]
# ## Cell 3.2: Recall by OWASP category
#
# - `NaN` means the run did not review any vulnerable snippet of that category

# %%
# Share of vulnerable snippets flagged, per OWASP 2025 category.
recall_by_owasp = utils.get_recall_by_category(labels, findings, runs)

display(recall_by_owasp.round(2))

# %% [markdown]
# # Part 4: Study the Errors of One Agent

# %% [markdown]
# ## Cell 4.1: What the plain LLM misses
#
# - `plain_llm` has the highest recall, so the bugs it misses are the hardest ones

# %%
# Score `plain_llm` alone and keep the labels of its errors.
run_findings = findings[
    (findings["agent"] == "plain_llm") & (findings["run_id"] == "r1")
]
scored = scolib.score_snippets(labels, run_findings).merge(
    labels[["snippet_id", "type", "owasp_2025", "attack_scenario"]],
    on="snippet_id",
)
missed = scored[scored["vulnerable"] & ~scored["flagged"]]

display(missed[["snippet_id", "owasp_2025", "attack_scenario"]])

# %% [markdown]
# ## Cell 4.2: What the plain LLM flags by mistake
#
# - A false alarm is a finding on a safe snippet: a `secure` look-alike or the
#   fixed version of a CVE

# %%
# Count the false alarms by type.
false_alarms = scored[~scored["vulnerable"] & scored["flagged"]]

print("n_false_alarms=", len(false_alarms))
display(false_alarms["type"].value_counts().rename("n_false_alarms").to_frame())

# %%
# Read the explanation of the first false alarm on a secure look-alike.
first = false_alarms[false_alarms["type"] == "secure"]["snippet_id"].iloc[0]
explanation = run_findings[run_findings["snippet_id"] == first][
    "explanation"
].iloc[0]

print("first=", first)
print("explanation=", explanation)

# %% [markdown]
# ## Cell 4.3: VulnLLM-R vs the plain LLM, snippet by snippet
#
# - Both review one snippet with one prompt: `plain_llm` is the 120b model of the
#   other agents, `vulnllm_r` is a 7B model fine-tuned for vulnerabilities
# - Count the snippets by label and by which of the two flagged them

# %%
# Count the snippets by label and by what each agent flagged.
flagged = utils.get_flagged_by_run(labels, findings, runs)
pair = flagged[["vulnerable", "plain_llm/r1", "vulnllm_r/r1"]].dropna()
overlap = pair.groupby(["vulnerable", "plain_llm/r1", "vulnllm_r/r1"]).size()

display(overlap.rename("n_snippets").to_frame())

# %% [markdown]
# ## Cell 4.4: A VulnLLM-R false alarm
#
# - The prompt has no list of CWEs, but the model was trained with one
# - It sometimes writes as if the user had asked about specific CWEs

# %%
# Read how VulnLLM-R argues on a safe snippet it flagged.
vulnllm = findings[(findings["agent"] == "vulnllm_r") & (findings["run_id"] == "r1")]
explanation = vulnllm[vulnllm["snippet_id"] == "SAFE-008"]["explanation"].iloc[0]

print("explanation=", explanation[:400])

# %% [markdown]
# # Part 5: Answers to the Project Questions

# %% [markdown]
# ## Cell 5.1: Conclusions
#
# - Which agent catches the most real vulnerabilities with the fewest false
#   alarms?
#   - `plain_llm` has the highest recall (0.84), but it flags more than half of the
#     safe snippets (FPR 0.53)
#   - `vulnllm_r/line_r1` has the highest `mcc` (0.42) and `youden_j` (0.37): it
#     flags only 2 of 30 safe snippets, but catches 14 of 32 bugs (recall 0.44)
#   - `semgrep` has the fewest false alarms among the rule-based tools but misses
#     most bugs
#   - Each run is one sample of 62 snippets, so a gap of a few points in `mcc` is
#     within noise
# - How do the agents compare on seeded bugs, CVEs, and safe code that looks risky?
#   - Each of the 8 runs on the full benchmark catches more seeded bugs than real
#     CVEs (Cell 3.1)
#   - `plain_llm` misses only real CVEs, and flags 11 of the 18 secure look-alikes
#     and 5 of the 12 fixed CVEs (Cells 4.1 and 4.2)
#   - `vulnllm_r/r1` catches 2 of the 12 CVEs and 9 of the 20 seeded bugs, but
#     flags only 3 of the 30 safe snippets, all secure look-alikes (Cell 4.3)
#   - VulnLLM-R may have seen the public CVE code in training, and it still did not
#     catch more of it
# - Does asking VulnLLM-R for a line localize its findings?
#   - No: none of the 16 `line_r1` findings has a line, so `recall_line` and
#     `recall_strict` are `NaN` (Cell 2.3)
#   - The numbered-line prompt did change what it flags (14 vs 11 bugs), so the two
#     runs are two prompts, not a localization experiment
# - How often does a proposed fix remove the bug?
#   - Not measured here: fix success is a later phase of the project
