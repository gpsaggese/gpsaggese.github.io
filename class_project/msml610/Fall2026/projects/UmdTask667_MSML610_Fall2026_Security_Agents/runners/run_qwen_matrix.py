#!/usr/bin/env python

"""
Run the prompting matrix (plain, CoT, few-shot, CoT+few-shot) of the base
qwen_agent graph (analyze -> verify) for the 4B and 9B models, one run after
the other, and write one combined summary table.

Each run is a subprocess with a hard timeout. Completion is decided by the
process exit and by the run's `meta.json` existing, never by scanning the
process list. A run that crashes, times out or produces no meta is recorded as
FAILED in the summary and the chain continues. Finished runs (meta exists) are
skipped, so the chain can be restarted.

# Run everything
> runners/run_qwen_matrix.py
"""

import json
import logging
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))

import qwen_ablation as qabl  # noqa: E402

_LOG = logging.getLogger(__name__)

RESULTS = "results/normalized/qwen_agent"
SUMMARY = "results/qwen_matrix_summary.md"
STATUS = "results/qwen_matrix_status.jsonl"
LOG_DIR = "results/raw/qwen_agent/matrix_logs"

M4 = "qwen3.5:4b-q4_K_M"
M9 = "qwen3.5:9b-q4_K_M"
# (run_id, model, config name, extra runner args, timeout in minutes)
CONFIGS = []
for prefix, model, timeout in (("m4b", M4, 120), ("m9b", M9, 240)):
    CONFIGS += [
        (f"{prefix}_plain", model, "plain", [], timeout),
        (f"{prefix}_cot", model, "+CoT", ["--cot", "--max_tokens", "2048"], timeout),
        (f"{prefix}_fs", model, "+few-shot", ["--fewshot"], timeout),
        (
            f"{prefix}_cotfs",
            model,
            "+CoT+few-shot",
            ["--cot", "--fewshot", "--max_tokens", "2048"],
            timeout,
        ),
    ]


def _log_status(entry: dict) -> None:
    with open(STATUS, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _run_one(run_id, model, config, extra, timeout_min) -> dict:
    meta_file = f"{RESULTS}/{run_id}.meta.json"
    if os.path.exists(meta_file):
        return {"run_id": run_id, "outcome": "skipped_already_done"}
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file = f"{LOG_DIR}/{run_id}.log"
    cmd = [
        "runners/run_qwen_agent.py",
        "--run_id", run_id,
        "--model", model,
        "--label", f"matrix: {config} ({model})",
        *extra,
    ]
    start = time.time()
    outcome = "ok"
    with open(log_file, "w") as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = proc.wait(timeout=timeout_min * 60)
            if code != 0:
                outcome = f"failed_exit_{code}"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            outcome = f"failed_timeout_{timeout_min}min"
    if outcome == "ok" and not os.path.exists(meta_file):
        outcome = "failed_no_meta"
    return {
        "run_id": run_id,
        "outcome": outcome,
        "minutes": round((time.time() - start) / 60, 1),
    }


def _write_summary(statuses: dict) -> None:
    done = [c for c in CONFIGS if os.path.exists(f"{RESULTS}/{c[0]}.meta.json")]
    table = (
        qabl.get_table("results/normalized", "benchmark", [c[0] for c in done])
        if done
        else None
    )
    cols = list(qabl.COLUMNS)
    head = ["model", "config", "run_id", *cols]
    lines = [
        "# Qwen prompting matrix (standalone, not comparable to the 120b agents)",
        "",
        "Base graph analyze -> verify (the `r1` config) unless the config says otherwise;",
        "main temperature 0 unless the config says otherwise, retry 0.3,",
        "non-thinking (reasoning_effort=none), Q4_K_M. CoT runs use max_tokens=2048.",
        "Few-shot examples are hand-written and external (not from the benchmark).",
        "`parse_errors` snippets are excluded from scoring (never counted as safe);",
        "`n_scored` shows how many snippets each row is scored on. `flag_rate` is the share",
        "of all scored snippets called vulnerable (the benchmark is ~52% vulnerable);",
        "`youden_j` = recall - FPR (0 = no better than flagging at random).",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join(["---"] * len(head)) + "|",
    ]
    for run_id, model, config, _, _ in CONFIGS:
        if table is not None and run_id in table.index:
            row = table.loc[run_id]
            cells = [
                str(int(row[c])) if c in ("n_scored", "parse_errors") else f"{row[c]:.3f}"
                for c in cols
            ]
        else:
            st = statuses.get(run_id, {}).get("outcome", "not run yet")
            cells = [f"FAILED/MISSING: {st}"] + [""] * (len(cols) - 1)
        lines.append(f"| {model} | {config} | {run_id} | " + " | ".join(cells) + " |")
    with open(SUMMARY, "w") as f:
        f.write("\n".join(lines) + "\n")


def _main() -> None:
    statuses = {}
    for cfg in CONFIGS:
        st = _run_one(*cfg)
        statuses[cfg[0]] = st
        _log_status(dict(st, ts=time.strftime("%Y-%m-%dT%H:%M:%S")))
        print(st, flush=True)
        try:
            _write_summary(statuses)
        except Exception as e:  # Never let the summary stop the chain.
            print("summary error:", e, flush=True)
    print("MATRIX DONE", flush=True)


if __name__ == "__main__":
    _main()
