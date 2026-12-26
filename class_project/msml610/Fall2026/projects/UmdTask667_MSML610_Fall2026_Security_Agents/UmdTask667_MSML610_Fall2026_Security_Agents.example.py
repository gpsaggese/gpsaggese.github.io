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
# # AI Security Agents: Which Agent Finds Real Vulnerabilities?
#
# - This notebook replays the committed results of the 12 tool configurations of
#   the paper on the 62-snippet benchmark, so it needs no API key and starts no
#   agent
# - The pedagogical arc:
#   - Load the labels and the normalized findings of every run
#   - Score each run: detection, false alarms, and a recall vs FPR plot
#     (question 1)
#   - Compare the tools on seeded bugs, real CVEs, and safe look-alikes
#     (question 2)
#   - Check the line and the weakness class of the findings (question 3)
#   - Study the Qwen agent: prompts, graph steps, sampling, and the graph itself
#   - Compare time, tokens, and the Cisco deep scan on a subset
#   - Study the errors of one agent
#   - Answer the project questions

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import logging

import pandas as pd

from lib import benchmark_lib as benlib
from lib import scoring_lib as scolib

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
# - Each run is one tool configuration and has its metadata
# - The Qwen study runs (single calls and graph variants) are stored apart from
#   the others, so `read_all_runs()` reads both places

# %%
# Load the labels and the normalized findings of all committed runs.
labels = benlib.load_labels("benchmark/labels.csv")
findings, all_runs = utils.read_all_runs("results")

print("n_runs=", len(all_runs))
display(all_runs.groupby("agent").size().rename("n_runs").to_frame())

# %% [markdown]
# ## Cell 1.2: Choose the 12 configurations of the paper
#
# - Smoke tests review 1 or 2 snippets, and the Qwen study has many more runs than
#   the paper tables show
# - Keep one representative run per configuration, as the paper does
#   - For the LangGraph agent, the best of the 8 prompt configurations of each
#     model size by F1: a choice made on the same benchmark
#   - The Qwen single calls are the control with no graph

# %%
# Keep the runs of the paper tables.
runs = utils.select_paper_runs(all_runs)

display(runs[["name", "agent", "run_id", "model", "n_snippets"]])

# %% [markdown]
# # Part 2: Which Tool Finds the Most Bugs With the Fewest False Alarms?

# %% [markdown]
# ## Cell 2.1: Metrics per run
#
# - A snippet is flagged if the agent reports anything on it
# - `fpr` is the share of safe snippets flagged, `mcc` balances all 4 outcomes
# - The LangGraph Qwen-9B CoT run and the Qwen-4B graph run with the plain prompt
#   have 61 scored snippets: one ended in a parse error and is not counted as safe
# - `VulnLLM-R` uses its authors' prompt, `VulnLLM-R +line` also numbers the lines
#   and asks for a line

# %%
# Score every run against the labels.
scores = utils.add_run_names(scolib.score_runs(labels, findings, runs), runs)
columns = [
    "name",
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
# - The best tool is in the top left: high recall and few false alarms
# - A point on the diagonal is no better than flagging snippets at random
# - The Qwen-9B single call is near the top right: it flags 57 of 62 snippets

# %%
# Plot every run.
utils.plot_recall_vs_fpr(scores)

# %% [markdown]
# ## Cell 2.3: Youden J
#
# - `youden_j` is recall minus FPR: 0 is no better than flagging at random
# - F1 hides the Qwen-9B single call (F1 0.65, but `youden_j` below 0), so rank
#   by `mcc` and `youden_j` as well

# %%
# Rank the runs by Youden J.
scores["youden_j"] = scores["recall"] - scores["fpr"]

display(
    scores.sort_values("youden_j", ascending=False)[
        ["name", "recall", "fpr", "f1", "mcc", "youden_j"]
    ].round(2)
)

# %% [markdown]
# # Part 3: Seeded Bugs, Real CVEs, and Safe Look-Alikes

# %% [markdown]
# ## Cell 3.1: Snippets flagged in each pile
#
# - Each cell is `flagged/total` in one of the 4 piles of the benchmark
# - Flagging is good on the vulnerable piles (`Seeded`, `CVE before`) and bad on
#   the safe ones (`Secure`, `CVE after`)
# - `CVE after` is the fixed code of a real CVE: a tool that flags it cannot tell
#   the fix from the bug

# %%
# Count the snippets flagged per pile and run.
display(utils.get_piles(labels, findings, runs))

# %% [markdown]
# ## Cell 3.2: Recall by snippet type
#
# - Seeded bugs are written by us; CVEs are real code before the fix
# - Columns are `agent/run_id`

# %%
# Share of vulnerable snippets flagged, per type.
recall_by_type = utils.get_recall_by_category(labels, findings, runs, dim="type")

display(recall_by_type.T.round(2))

# %% [markdown]
# ## Cell 3.3: Recall by OWASP category
#
# - `NaN` means the run did not review any vulnerable snippet of that category
# - The Qwen-9B single call has recall 1.0 in Broken Access Control and Injection
#   since it flags almost everything

# %%
# Share of vulnerable snippets flagged, per OWASP 2025 category.
recall_by_owasp = utils.get_recall_by_category(labels, findings, runs)

display(recall_by_owasp.T.round(2))

# %% [markdown]
# # Part 4: Does the Tool Name the Right Line and Weakness Class?

# %% [markdown]
# ## Cell 4.1: Line, class, and paired accuracy
#
# - `recall_line`: a finding within 3 lines of the bug
# - `recall_strict`: the right line and the right weakness class (CWE)
# - `cwe_accuracy`: the share of localized findings with the right class
# - `paired_accuracy`: both snippets of a pair are right: the bug is flagged and
#   its safe twin is not
# - `NaN`: Vulnhuntr and both VulnLLM-R runs report no line

# %%
# Show the localization metrics of every run.
display(
    scores[
        [
            "name",
            "recall",
            "recall_line",
            "recall_strict",
            "cwe_accuracy",
            "paired_accuracy",
        ]
    ].round(2)
)

# %% [markdown]
# ## Cell 4.2: Right line, wrong class
#
# - Compare the LangGraph Qwen-4B agent with the plain-prompt baseline: the same
#   gap between `recall` and `recall_strict` points at the class, not the line

# %%
# Show the gap between finding the bug and naming it.
pair = scores[
    scores["name"].isin(
        [
            "LangGraph Qwen3.5-4B (CoT+FS)",
            "LangGraph Qwen3.5-9B (CoT)",
            "gpt-oss-120b (plain prompt)",
        ]
    )
].set_index("name")
pair["class_gap"] = pair["recall_line"] - pair["recall_strict"]

display(pair[["recall", "recall_line", "recall_strict", "cwe_accuracy", "class_gap"]].round(2))

# %% [markdown]
# # Part 5: The Qwen Agent: Prompts, Graph Steps, and Sampling

# %% [markdown]
# ## Cell 5.1: F1 per prompt and graph variant
#
# - The agent is a LangGraph graph: analyze, then verify, then emit
# - Four prompts: plain, chain of thought (`cot`), few-shot (`fs`), and both
#   (`cotfs`)
# - Four graph variants: the base graph, `+A1` (a sweep node), `+A2` (a localize
#   step that only re-localizes), and both
# - Each cell is one deterministic run (temperature 0)

# %%
# F1 of the 16 configurations of each model size.
for model in ["4b", "9b"]:
    print("model=", model)
    display(
        utils.get_qwen_ablation(
            labels, findings, all_runs, model=model, metric="f1"
        ).round(2)
    )

# %% [markdown]
# ## Cell 5.2: Strict recall per prompt and graph variant
#
# - A2 re-localizes the findings, so it should move `recall_strict` and not `f1`

# %%
# Strict recall (right line and class) of the same runs.
for model in ["4b", "9b"]:
    print("model=", model)
    display(
        utils.get_qwen_ablation(
            labels, findings, all_runs, model=model, metric="recall_strict"
        ).round(2)
    )

# %% [markdown]
# ## Cell 5.3: False positive rate per prompt and graph variant
#
# - A1 raises the Qwen-9B FPR with CoT, so its gain in recall costs false alarms

# %%
# FPR of the same runs.
for model in ["4b", "9b"]:
    print("model=", model)
    display(
        utils.get_qwen_ablation(
            labels, findings, all_runs, model=model, metric="fpr"
        ).round(2)
    )

# %% [markdown]
# ## Cell 5.4: Sampling
#
# - The best configurations were run again with sampling: temperature 0.3 twice
#   (`t03a`, `t03b`) and 0.7 once (`t07`)
# - The runs without a suffix are the temperature 0 runs of the paper

# %%
# Score the greedy and sampled runs of the best configurations.
sampled = all_runs[
    (all_runs["agent"] == "qwen_agent")
    & all_runs["run_id"].str.match(r"m(4b_cotfs|9b_cot)(_t\d+[ab]?)?$")
]
sampled_scores = scolib.score_runs(labels, findings, sampled)

display(sampled_scores[["run_id", "recall", "fpr", "f1", "mcc"]].round(3))

# %% [markdown]
# ## Cell 5.5: Single call vs the agent graph
#
# - Same model, same plain prompt: the single call (`e0_`) vs the graph (`plain`)
# - `m4b_cotfs` and `m9b_cot` use the best prompt of the size, so they differ from
#   the single call in the prompt as well as in the graph
# - The 4B graph run with the plain prompt has 61 scored snippets

# %%
# Compare the single call and the graph for each model size.
graph_ids = [
    "e0_m4b_plain",
    "m4b_plain",
    "m4b_cotfs",
    "e0_m9b_plain",
    "m9b_plain",
    "m9b_cot",
]
graph_runs = all_runs[
    (all_runs["agent"] == "qwen_agent") & all_runs["run_id"].isin(graph_ids)
]
graph = scolib.score_runs(labels, findings, graph_runs).set_index("run_id")

display(
    graph.loc[
        graph_ids,
        [
            "n_snippets",
            "tp",
            "fp",
            "precision",
            "recall",
            "f1",
            "fpr",
            "mcc",
            "recall_strict",
        ],
    ].round(2)
)

# %% [markdown]
# # Part 6: Cost, Speed, and the Cisco Deep Scan

# %% [markdown]
# ## Cell 6.1: Time and tokens
#
# - Times depend on hardware, caching, resumed runs, and rate limits, so they are
#   not a controlled comparison
# - Local runs cost no money; the hosted runs used a free tier
# - Bandit and Semgrep use no tokens, and RepoAudit did not record them

# %%
# Show the time and tokens of each run.
display(utils.get_cost(runs))

# %% [markdown]
# ## Cell 6.2: Cisco deep scan on a subset
#
# - The free-tier token limit stopped the Cisco deep scan after 16 snippets, 8
#   vulnerable and 8 safe
# - The subset is not random and small, so do not rank Cisco deep against the
#   other tools

# %%
# Count the snippets each tool flagged among the 16 that Cisco deep reviewed.
subset = [
    ("bandit", "r1"),
    ("semgrep", "r1"),
    ("ai_deep_sast_quick", "quick_r1"),
    ("ai_deep_sast", "r2_partial"),
]
keys = pd.Series(list(zip(all_runs["agent"], all_runs["run_id"])))
subset_runs = all_runs[keys.isin(subset).values]
deep = all_runs[
    (all_runs["agent"] == "ai_deep_sast") & (all_runs["run_id"] == "r2_partial")
].iloc[0]

display(
    utils.get_subset_flags(labels, findings, subset_runs, deep["snippet_ids"])
)

# %% [markdown]
# # Part 7: Study the Errors of One Agent

# %% [markdown]
# ## Cell 7.1: What the plain LLM misses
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
# ## Cell 7.2: What the plain LLM flags by mistake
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
# ## Cell 7.3: VulnLLM-R vs the plain LLM, snippet by snippet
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
# ## Cell 7.4: A VulnLLM-R false alarm
#
# - The prompt has no list of CWEs, but the model was trained with one
# - It sometimes writes as if the user had asked about specific CWEs

# %%
# Read how VulnLLM-R argues on a safe snippet it flagged.
vulnllm = findings[(findings["agent"] == "vulnllm_r") & (findings["run_id"] == "r1")]
explanation = vulnllm[vulnllm["snippet_id"] == "SAFE-008"]["explanation"].iloc[0]

print("explanation=", explanation[:400])

# %% [markdown]
# # Part 8: Answers to the Project Questions

# %% [markdown]
# ## Cell 8.1: Conclusions
#
# - Which tool catches the most real vulnerabilities with the fewest false alarms?
#   - No tool dominates: the tools that find the most bugs raise the most false
#     alarms (Cells 2.1 and 2.2)
#   - The plain-prompt `gpt-oss-120b` finds 27 of 32 bugs but flags 16 of 30 safe
#     snippets (FPR 0.53)
#   - The Qwen-9B single call has recall 0.91 and FPR 0.93: it flags 57 of 62
#     snippets, so its F1 (0.65) is not detection (`mcc` -0.05)
#   - The two LangGraph Qwen agents have the best F1 (0.75 and 0.71) and `mcc`
#     (0.52 and 0.49), and `VulnLLM-R +line` has the lowest FPR of the LLM tools
#     (0.07, `mcc` 0.42)
#   - Each run is one sample of 62 snippets, and the LangGraph configurations
#     were picked from 8 on the same data, so a gap of a few points is within
#     noise (Cell 5.4: sampling lowers their F1)
# - How do the tools compare on seeded bugs, CVEs, and safe code that looks risky?
#   - Every tool except RepoAudit and the Qwen-9B single call catches a larger
#     share of seeded bugs than of real CVEs (Cell 3.2)
#   - The plain-prompt baseline flags all 20 seeded bugs and 7 of 12 CVEs, but
#     also 11 of 18 look-alikes and 5 of 12 fixed CVEs (Cell 3.1)
#   - The Qwen-9B single call flags 11 of 12 CVEs and all 12 fixed versions, so it
#     does not tell the fix from the bug
#   - Broken Access Control separates the tools most: Bandit finds none (Cell 3.3)
# - Does the tool name the right line and weakness class, not only the right file?
#   - Where a tool reports a line, `recall_line` is close to `recall` (Cell 4.1)
#   - The class is the weak point of the small models: LangGraph Qwen-4B has recall
#     0.72 but strict recall 0.12 (CWE accuracy 0.21), against 0.48 (0.79) for
#     Qwen-9B and 0.66 (0.88) for the plain-prompt baseline (Cell 4.2)
#   - Paired accuracy is at most 0.57: it needs a detection and a correct
#     rejection of the safe twin
# - What do the prompt and the graph change in the Qwen agent?
#   - CoT with few-shot gives the largest F1 gain for 4B (0.51 to 0.75), CoT alone
#     for 9B (0.63 to 0.71) (Cell 5.1)
#   - A1 raises 4B F1 for all prompts and moves 9B F1 by 0.01 to 0.04; A2 changes
#     no 4B detection number but raises strict recall (Cells 5.1 and 5.2)
#   - With the same plain prompt, the 9B graph cuts FPR from 0.93 to 0.10 and
#     recall falls from 0.91 to 0.50 (Cell 5.5)
# - How often does a proposed fix remove the bug?
#   - Not measured here: fix success is a later phase of the project
