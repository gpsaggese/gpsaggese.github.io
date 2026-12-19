#!/usr/bin/env python

"""
Side-by-side table of qwen_agent conditions (scored on their own, not against
the other agents). Snippets that ended in `parse_error` are excluded through
the run's `snippet_ids`, so they are never counted as "not flagged".

# Delta of one run vs the base
> analysis/qwen_ablation.py --run_ids r1 a1_sweep

# Write the markdown table
> analysis/qwen_ablation.py --run_ids r1 a1_sweep --output_file results/qwen_ablation.md
"""

import argparse
import logging

import pandas as pd

import helpers.hdbg as hdbg
import helpers.hparser as hparser

from lib import benchmark_lib as benlib
from lib import findings_lib as finlib
from lib import scoring_lib as scolib

_LOG = logging.getLogger(__name__)

AGENT = "qwen_agent"
COLUMNS = (
    "recall",
    "precision",
    "fpr",
    "f1",
    "recall_strict",
    "cwe_accuracy",
    "cve_recall",
    "flag_rate",
    "youden_j",
    "n_scored",
    "parse_errors",
)


def get_table(results_dir: str, benchmark_dir: str, run_ids: list) -> pd.DataFrame:
    """
    Return one row per run with `COLUMNS`.
    """
    labels = benlib.load_labels(f"{benchmark_dir}/labels.csv")
    findings = finlib.read_findings(results_dir)
    runs = finlib.read_runs(results_dir)
    rows = {}
    for run_id in run_ids:
        run = runs[(runs["agent"] == AGENT) & (runs["run_id"] == run_id)]
        hdbg.dassert_eq(len(run), 1, "No unique run '%s'", run_id)
        run = run.iloc[0]
        f = findings[(findings["agent"] == AGENT) & (findings["run_id"] == run_id)]
        run_labels = labels[labels["snippet_id"].isin(run["snippet_ids"])]
        scored = scolib.score_snippets(run_labels, f)
        m = scolib.compute_metrics(scored)
        scored = scored.merge(run_labels[["snippet_id", "type"]], on="snippet_id")
        cve = scored[(scored["type"] == "cve") & scored["vulnerable"]]
        rows[run_id] = {
            "recall": m["recall"],
            "precision": m["precision"],
            "fpr": m["fpr"],
            "f1": m["f1"],
            "recall_strict": m["recall_strict"],
            "cwe_accuracy": m["cwe_accuracy"],
            "cve_recall": float(cve["flagged"].mean()),
            # Share of ALL scored snippets the agent called vulnerable.
            "flag_rate": float(scored["flagged"].mean()),
            "youden_j": m["youden_j"],
            "n_scored": len(run_labels),
            "parse_errors": int(run["n_parse_errors"]),
        }
    return pd.DataFrame(rows).T[list(COLUMNS)]


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| run | " + " | ".join(df.columns) + " |"]
    lines.append("|" + "|".join(["---"] * (len(df.columns) + 1)) + "|")
    for idx, row in df.iterrows():
        cells = []
        for c, v in row.items():
            cells.append(str(int(v)) if c in ("n_scored", "parse_errors") else f"{v:.3f}")
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=hparser.CustomHelpFormatter
    )
    parser.add_argument("--run_ids", nargs="+", required=True)
    parser.add_argument("--benchmark_dir", default="benchmark")
    parser.add_argument("--results_dir", default="results/normalized")
    parser.add_argument("--output_file", default="")
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    df = get_table(args.results_dir, args.benchmark_dir, args.run_ids)
    out = [to_markdown(df)]
    if len(df) > 1:
        delta = df.iloc[1:] - df.iloc[0]
        delta.index = [f"{i} - {df.index[0]}" for i in delta.index]
        out += ["", "Delta vs first run:", "", to_markdown(delta)]
    print("\n".join(out))
    if args.output_file:
        with open(args.output_file, "w") as f:
            f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    _main(_parse())
