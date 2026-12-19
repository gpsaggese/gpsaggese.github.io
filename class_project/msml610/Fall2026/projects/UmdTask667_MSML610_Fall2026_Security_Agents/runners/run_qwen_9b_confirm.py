#!/usr/bin/env python

"""
Check that the 9B+CoT winner (`m9b_cot`) is not a lucky draw: re-run the exact
same config (CoT, no few-shot, max_tokens=2048) under sampling, at temperature
0.3 (x2) and 0.7 (x1), then report mean and range next to the temperature-0 run.

Runs are subprocesses with a timeout (see `run_qwen_matrix.py`); finished runs
are skipped, so this can be restarted. `parse_error` snippets are excluded from
scoring, as in every other qwen run.

> runners/run_qwen_9b_confirm.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import run_qwen_followup as fu  # noqa: E402
import run_qwen_matrix as mx  # noqa: E402

BASE = "m9b_cot"
M9 = mx.M9
COT = ["--cot", "--max_tokens", "2048"]
SAMPLED = [
    ("m9b_cot_t03a", M9, "+CoT, temp 0.3 (a)", COT + ["--temperature", "0.3"], 120),
    ("m9b_cot_t03b", M9, "+CoT, temp 0.3 (b)", COT + ["--temperature", "0.3"], 120),
    ("m9b_cot_t07", M9, "+CoT, temp 0.7", COT + ["--temperature", "0.7"], 120),
]
# Metrics to report, as (column, label).
METRICS = (
    ("recall", "recall"),
    ("recall_strict", "strict recall"),
    ("cwe_accuracy", "CWE accuracy"),
    ("precision", "precision"),
    ("fpr", "FPR"),
)


def _confirm_section(table) -> str:
    ids = [c[0] for c in SAMPLED if c[0] in table.index]
    lines = [
        "## 9B+CoT confirmation under sampling",
        "",
        f"`{BASE}` (temperature 0) vs {len(ids)} re-runs of the same config "
        "(CoT, no few-shot, max_tokens=2048) at temperature 0.3 (x2) and 0.7 (x1).",
        "Mean and [min, max] are over the sampled runs only.",
        "",
        "| metric | temp 0 | sampled mean | sampled [min, max] | " + " | ".join(ids) + " |",
        "|---|---|---|---|" + "|".join(["---"] * len(ids)) + "|",
    ]
    for col, label in METRICS:
        s = table.loc[ids, col]
        cells = " | ".join(f"{table.loc[i, col]:.3f}" for i in ids)
        lines.append(
            f"| {label} | {table.loc[BASE, col]:.3f} | {s.mean():.3f} "
            f"| [{s.min():.3f}, {s.max():.3f}] | {cells} |"
        )
    n = " | ".join(str(int(table.loc[i, "n_scored"])) for i in ids)
    p = " | ".join(str(int(table.loc[i, "parse_errors"])) for i in ids)
    lines += [
        f"| n_scored | {int(table.loc[BASE, 'n_scored'])} | | | {n} |",
        f"| parse_errors | {int(table.loc[BASE, 'parse_errors'])} | | | {p} |",
    ]
    return "\n".join(lines)


def _main() -> None:
    import qwen_ablation as qabl

    # Keep the "Step 2" section of the 4B follow-up, which a summary rewrite drops.
    old = open(mx.SUMMARY).read()
    keep = old[old.index("## Step 2") :] if "## Step 2" in old else ""
    # The summary lists every run: matrix, 4B follow-up and these.
    mx.CONFIGS.extend(fu.SAMPLED)
    mx.CONFIGS.append(fu.A2)
    mx.CONFIGS.extend(SAMPLED)
    statuses = {}
    for cfg in SAMPLED:
        st = mx._run_one(*cfg)
        statuses[cfg[0]] = st
        mx._log_status(dict(st, ts=time.strftime("%Y-%m-%dT%H:%M:%S")))
        print(st, flush=True)
    done = [c[0] for c in SAMPLED if os.path.exists(f"{mx.RESULTS}/{c[0]}.meta.json")]
    mx._write_summary(statuses)
    with open(mx.SUMMARY, "a") as f:
        if keep:
            f.write("\n" + keep.rstrip() + "\n")
        if done:
            table = qabl.get_table("results/normalized", "benchmark", [BASE] + done)
            section = _confirm_section(table)
            f.write("\n" + section + "\n")
            print(section, flush=True)
    print("CONFIRM DONE", flush=True)


if __name__ == "__main__":
    _main()
