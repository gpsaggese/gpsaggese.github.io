"""
Utility functions for the AI Security Agents notebooks.

The scoring logic lives in `scoring_lib.py`; this file only adds what the
notebooks need to summarize and plot the scores.

Import as:

import UmdTask667_MSML610_Fall2026_Security_Agents_utils as utils
"""

import logging

import matplotlib.pyplot as plt
import pandas as pd

import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebo

import scoring_lib as scolib

_LOG = logging.getLogger(__name__)

# Marker shapes, one per run in `plot_recall_vs_fpr()`.
_MARKERS = "osD^v<>p*"


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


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
