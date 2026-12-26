"""
Utility functions for the AI Security Agents notebooks.

The scoring logic lives in `scoring_lib.py`; this file only adds what the
notebooks need to summarize and plot the scores.

Import as:

import UmdTask667_MSML610_Fall2026_Security_Agents_utils as utils
"""

import logging
import os
import shutil
import tempfile
import types
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd

import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebo

from lib import findings_lib as finlib
from lib import scoring_lib as scolib

_LOG = logging.getLogger(__name__)

# Marker shapes, one per run in `plot_recall_vs_fpr()`.
_MARKERS = "osD^v<>p*hPX"


# Tool configurations of the paper, in the order of its tables:
# name -> (agent, run_id).
PAPER_RUNS: Dict[str, Tuple[str, str]] = {
    "Bandit": ("bandit", "r1"),
    "Semgrep": ("semgrep", "r1"),
    "Cisco quick": ("ai_deep_sast_quick", "quick_r1"),
    "gpt-oss-120b (plain prompt)": ("plain_llm", "r1"),
    "Vulnhuntr": ("vulnhuntr", "r1"),
    "VulnLLM-R": ("vulnllm_r", "r1"),
    "VulnLLM-R +line": ("vulnllm_r", "line_r1"),
    "Qwen3.5-4B (single call)": ("qwen_agent", "e0_m4b_plain"),
    "Qwen3.5-9B (single call)": ("qwen_agent", "e0_m9b_plain"),
    "LangGraph Qwen3.5-4B (CoT+FS)": ("qwen_agent", "m4b_cotfs"),
    "LangGraph Qwen3.5-9B (CoT)": ("qwen_agent", "m9b_cot"),
    "RepoAudit": ("repoaudit", "r1"),
}

# Prompts and graph variants of the Qwen study: variant -> run id prefix.
_QWEN_PROMPTS = ["plain", "cot", "fs", "cotfs"]
_QWEN_VARIANTS = {"base": "", "+A1": "e2_", "+A2": "e3_", "+A1+A2": "e4_"}


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Load
# #############################################################################


def read_all_runs(results_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read the normalized runs and the Qwen study runs.

    The Qwen study runs (single calls and graph variants) are stored flat in
    `<results_dir>/experiments/*/`, so they are copied into a temp dir with the
    layout that `findings_lib.read_findings()` expects.

    :param results_dir: dir with `normalized/` and `experiments/`
    :return: findings and runs of all agents
    """
    normalized = os.path.join(results_dir, "normalized")
    experiments = os.path.join(results_dir, "experiments")
    findings = [finlib.read_findings(normalized)]
    runs = [finlib.read_runs(normalized)]
    with tempfile.TemporaryDirectory() as tmp:
        agent_dir = os.path.join(tmp, "qwen_agent")
        os.makedirs(agent_dir)
        for exp_dir in sorted(os.listdir(experiments)):
            exp_dir = os.path.join(experiments, exp_dir)
            if not os.path.isdir(exp_dir):
                continue
            for name in os.listdir(exp_dir):
                if name.endswith((".findings.jsonl", ".meta.json")):
                    shutil.copy(os.path.join(exp_dir, name), agent_dir)
        findings.append(finlib.read_findings(tmp))
        runs.append(finlib.read_runs(tmp))
    return pd.concat(findings, ignore_index=True), pd.concat(
        runs, ignore_index=True
    )


def select_paper_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the tool configurations of the paper and add their `name`.

    :param runs: table from `read_all_runs()`
    :return: one row per entry of `PAPER_RUNS`, in its order
    """
    keys = {value: name for name, value in PAPER_RUNS.items()}
    runs = runs.copy()
    runs["name"] = [keys.get(k) for k in zip(runs["agent"], runs["run_id"])]
    runs = runs.dropna(subset=["name"])
    order = {name: idx for idx, name in enumerate(PAPER_RUNS)}
    return runs.sort_values("name", key=lambda x: x.map(order)).reset_index(
        drop=True
    )


def add_run_names(scores: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """
    Put the `name` of each run, from `select_paper_runs()`, in the first column.

    :param scores: table from `scoring_lib.score_runs()`
    :param runs: table from `select_paper_runs()`
    :return: the scores in the order of `runs`
    """
    names = runs[["agent", "run_id", "name"]]
    scores = names.merge(scores, on=["agent", "run_id"], how="left")
    return scores[["name"] + [c for c in scores.columns if c != "name"]]


def make_fake_client(answers: List[str]) -> types.SimpleNamespace:
    """
    Build a stand-in for the OpenAI client that replays canned answers.

    The Qwen agent calls `client.chat.completions.create()` once per step, so
    the notebook can run the graph with no model.

    :param answers: the text of each model answer, in the order of the calls
    :return: object with the interface of the client that the agent uses
    """
    replies = iter(answers)

    def _create(**kwargs: object) -> types.SimpleNamespace:
        message = types.SimpleNamespace(content=next(replies))
        usage = types.SimpleNamespace(prompt_tokens=0, completion_tokens=0)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message)], usage=usage
        )

    completions = types.SimpleNamespace(create=_create)
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))


# #############################################################################
# Summaries
# #############################################################################


def get_recall_by_category(
    labels: pd.DataFrame,
    findings: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    dim: str = "owasp_2025",
) -> pd.DataFrame:
    """
    Compute the share of vulnerable snippets flagged, per label category.

    :param labels: table from `benchmark_lib.load_labels()`
    :param findings: table from `findings_lib.read_findings()`
    :param runs: table from `findings_lib.read_runs()`
    :param dim: label column to group by, e.g., `type` or `owasp_2025`
    :return: one row per category, one column per `agent/run_id`
    """
    hdbg.dassert_in(dim, labels.columns)
    recall = {}
    for run in runs.to_dict("records"):
        mask = (findings["agent"] == run["agent"]) & (
            findings["run_id"] == run["run_id"]
        )
        # Score a partial run only on the snippets it reviewed.
        run_labels = labels
        if isinstance(run.get("snippet_ids"), list):
            run_labels = labels[labels["snippet_id"].isin(run["snippet_ids"])]
        scored = scolib.score_snippets(run_labels, findings[mask]).merge(
            run_labels[["snippet_id", dim]], on="snippet_id"
        )
        vulnerable = scored[scored["vulnerable"]]
        recall[f"{run['agent']}/{run['run_id']}"] = vulnerable.groupby(dim)[
            "flagged"
        ].mean()
    df = pd.DataFrame(recall)
    return df


def get_flagged_by_run(
    labels: pd.DataFrame,
    findings: pd.DataFrame,
    runs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Tell, for each snippet, whether each run flagged it.

    :param labels: table from `benchmark_lib.load_labels()`
    :param findings: table from `findings_lib.read_findings()`
    :param runs: table from `findings_lib.read_runs()`
    :return: one row per snippet, with `vulnerable`, `type`, and one column per
        `agent/run_id` that is `<NA>` where the run did not review the snippet
    """
    flagged = labels.set_index("snippet_id")[["vulnerable", "type"]]
    for run in runs.to_dict("records"):
        mask = (findings["agent"] == run["agent"]) & (
            findings["run_id"] == run["run_id"]
        )
        # Score a partial run only on the snippets it reviewed.
        run_labels = labels
        if isinstance(run.get("snippet_ids"), list):
            run_labels = labels[labels["snippet_id"].isin(run["snippet_ids"])]
        scored = scolib.score_snippets(run_labels, findings[mask])
        column = scored.set_index("snippet_id")["flagged"]
        flagged[f"{run['agent']}/{run['run_id']}"] = column.astype("boolean")
    return flagged


def get_piles(
    labels: pd.DataFrame, findings: pd.DataFrame, runs: pd.DataFrame
) -> pd.DataFrame:
    """
    Count the snippets flagged in each of the 4 piles of the benchmark.

    :param labels: table from `benchmark_lib.load_labels()`
    :param findings: table from `findings_lib.read_findings()`
    :param runs: table from `select_paper_runs()`
    :return: one row per run, one column per pile with `flagged/total`; flagging
        is good on the vulnerable piles (`Seeded`, `CVE before`) and bad on the
        safe ones (`Secure`, `CVE after`)
    """
    flagged = get_flagged_by_run(labels, findings, runs)
    pile = pd.Series("Secure", index=flagged.index)
    pile[flagged["type"] == "seeded"] = "Seeded"
    cve = flagged["type"] == "cve"
    pile[cve & flagged["vulnerable"]] = "CVE before"
    pile[cve & ~flagged["vulnerable"]] = "CVE after"
    rows = {}
    for run in runs.to_dict("records"):
        col = flagged[f"{run['agent']}/{run['run_id']}"]
        rows[run["name"]] = {
            p: f"{int(col[pile == p].sum())}/{int(col[pile == p].notna().sum())}"
            for p in ["Seeded", "CVE before", "Secure", "CVE after"]
        }
    return pd.DataFrame(rows).T


def get_qwen_ablation(
    labels: pd.DataFrame,
    findings: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    model: str,
    metric: str,
) -> pd.DataFrame:
    """
    Tabulate a metric of the Qwen agent for each prompt and graph variant.

    :param model: model size, `4b` or `9b`
    :param metric: column of `scoring_lib.score_runs()`, e.g., `f1`
    :return: one row per prompt, one column per graph variant: the base graph,
        the A1 sweep, the A2 localize step, or both
    """
    # Only the runs of this model that are in the grid.
    ids = {
        f"{prefix}m{model}_{prompt}": (prompt, variant)
        for prompt in _QWEN_PROMPTS
        for variant, prefix in _QWEN_VARIANTS.items()
    }
    runs = runs[(runs["agent"] == "qwen_agent") & runs["run_id"].isin(ids)]
    scores = scolib.score_runs(labels, findings, runs)
    scores["prompt"] = [ids[r][0] for r in scores["run_id"]]
    scores["variant"] = [ids[r][1] for r in scores["run_id"]]
    table = scores.pivot(index="prompt", columns="variant", values=metric)
    return table.loc[_QWEN_PROMPTS, list(_QWEN_VARIANTS)]


def get_cost(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Show the time and tokens recorded in the metadata of each run.

    :param runs: table from `select_paper_runs()`
    :return: one row per run
    """
    cols = ["model", "seconds", "tokens_in", "tokens_out"]
    return runs.set_index("name")[cols]


def get_subset_flags(
    labels: pd.DataFrame,
    findings: pd.DataFrame,
    runs: pd.DataFrame,
    snippet_ids: List[str],
) -> pd.DataFrame:
    """
    Count the vulnerable and safe snippets flagged within a subset.

    :param snippet_ids: the snippets to keep, e.g., those a partial run reviewed
    :return: one row per run with the number of snippets flagged, by label
    """
    flagged = get_flagged_by_run(labels, findings, runs)
    flagged = flagged.loc[snippet_ids]
    cols = [c for c in flagged.columns if c not in ("vulnerable", "type")]
    counts = flagged[cols].astype(float).groupby(flagged["vulnerable"]).sum().T
    counts = counts.rename(columns={True: "vulnerable", False: "safe"})
    return counts[["vulnerable", "safe"]].rename_axis(columns=None)


# #############################################################################
# Plots
# #############################################################################


def plot_recall_vs_fpr(scores: pd.DataFrame) -> None:
    """
    Plot each run as a point at (false positive rate, recall).

    A point above the diagonal catches more real bugs than the share of safe
    code it flags, i.e., a positive Youden J.

    :param scores: table from `scoring_lib.score_runs()`
    """
    scores = scores.dropna(subset=["fpr", "recall"])
    _, ax = plt.subplots(figsize=(7, 5))
    for idx, row in enumerate(scores.itertuples(index=False)):
        # Shrink later markers so runs with identical scores stay visible.
        ax.scatter(
            row.fpr,
            row.recall,
            marker=_MARKERS[idx % len(_MARKERS)],
            s=max(200 - 25 * idx, 20),
            label=f"{row.agent}/{row.run_id}",
        )
    ax.legend(fontsize=8, loc="lower right")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate (safe snippets flagged)")
    ax.set_ylabel("Recall (vulnerable snippets flagged)")
    ax.set_title("Recall vs false positive rate per run")
    plt.show()
