#!/usr/bin/env python

"""
Run the Qwen A1/A2 study grid (Experiments 2-4), all at temperature 0.

    exp2_a1    A1 (sweep) on,  A2 (localize) off
    exp3_a2    A1 off,         A2 on
    exp4_a1a2  A1 on,          A2 on

Each experiment is {4B, 9B} x {plain, cot, fs, cotfs} = 8 cells, 24 in total.
Exp 1 (base graph) is not run or touched: its committed numbers in
`results/normalized/qwen_agent/` are the base column of the study summary.

The script is idempotent: a cell whose `.findings.jsonl` is non-empty (and
whose `.meta.json` exists) is skipped, so it resumes after any interruption.
A failed cell is retried in up to `--passes` passes. When all cells are done it
writes `exp{N}_summary.md` and `study_summary.md`.

Output: results/experiments/exp{N}_{tag}/e{N}_{m4b|m9b}_{cfg}.findings.jsonl
        (+ .meta.json); progress in results/experiments/grid_progress.log.

# Run detached
> nohup .venv/bin/python runners/run_study_grid.py > results/experiments/grid.out 2>&1 &

# Only (re)build the summaries from what exists
> runners/run_study_grid.py --summary_only
"""

import argparse
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "analysis"))

M4 = "qwen3.5:4b-q4_K_M"
M9 = "qwen3.5:9b-q4_K_M"
MODELS = {"m4b": (M4, 300), "m9b": (M9, 600)}  # (tag, (model, timeout minutes))
# cfg -> (extra runner args, display name)
CFGS = {
    "plain": ([], "plain"),
    "cot": (["--cot", "--max_tokens", "2048"], "+CoT"),
    "fs": (["--fewshot"], "+few-shot"),
    "cotfs": (["--cot", "--fewshot", "--max_tokens", "2048"], "+CoT+few-shot"),
}
# n -> (dir tag, sweep, localize, column label)
EXPS = {
    2: ("a1", True, False, "+A1"),
    3: ("a2", False, True, "+A2"),
    4: ("a1a2", True, True, "+A1+A2"),
}
BASE_DIR = "results/normalized"  # Exp 1 base runs: qwen_agent/{m4b|m9b}_{cfg}
AGENT = "qwen_agent"


def _exp_dir(root: str, n: int) -> str:
    return os.path.join(root, f"exp{n}_{EXPS[n][0]}")


def _run_id(n: int, m: str, cfg: str) -> str:
    return f"e{n}_{m}_{cfg}"


def _cells():
    for n in EXPS:
        for m in MODELS:
            for cfg in CFGS:
                yield n, m, cfg


def _is_done(root: str, n: int, m: str, cfg: str) -> bool:
    base = os.path.join(_exp_dir(root, n), _run_id(n, m, cfg))
    f = base + ".findings.jsonl"
    return (
        os.path.exists(f)
        and os.path.getsize(f) > 0
        and os.path.exists(base + ".meta.json")
    )


def _log(root: str, msg: str) -> None:
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(os.path.join(root, "grid_progress.log"), "a") as f:
        f.write(line + "\n")


def _run_cell(root: str, n: int, m: str, cfg: str, max_snippets: int) -> str:
    tag, sweep, localize, _ = EXPS[n]
    model, timeout_min = MODELS[m]
    extra, cfg_name = CFGS[cfg]
    run_id = _run_id(n, m, cfg)
    stage = os.path.join(root, "_stage")
    raw_dir = "results/raw" if root == "results/experiments" else os.path.join(root, "raw")
    # The runner writes <stage>/qwen_agent/<run_id>.*; moved to the exp dir after.
    cmd = [
        sys.executable,
        "runners/run_qwen_agent.py",
        "--run_id", run_id,
        "--model", model,
        "--results_dir", stage,
        "--raw_dir", raw_dir,
        "--temperature", "0",
        "--label", f"exp{n}_{tag} {cfg_name} ({model}), temp 0",
        *(["--sweep"] if sweep else []),
        *(["--localize"] if localize else []),
        *(["--max_snippets", str(max_snippets)] if max_snippets else []),
        *extra,
    ]
    log_dir = os.path.join(root, "logs")
    os.makedirs(log_dir, exist_ok=True)
    start = time.time()
    outcome = "ok"
    with open(os.path.join(log_dir, run_id + ".log"), "w") as log:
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
    src = os.path.join(stage, AGENT, run_id)
    if outcome == "ok" and not (
        os.path.exists(src + ".meta.json") and os.path.exists(src + ".findings.jsonl")
    ):
        outcome = "failed_no_output"
    if outcome == "ok":
        dst_dir = _exp_dir(root, n)
        os.makedirs(dst_dir, exist_ok=True)
        # Meta first, findings last: findings existing means the cell is done.
        shutil.move(src + ".meta.json", os.path.join(dst_dir, run_id + ".meta.json"))
        shutil.move(
            src + ".findings.jsonl", os.path.join(dst_dir, run_id + ".findings.jsonl")
        )
        if os.path.getsize(os.path.join(dst_dir, run_id + ".findings.jsonl")) == 0:
            outcome = "ok_but_zero_findings"  # will be re-run on restart
    return f"{outcome} minutes={round((time.time() - start) / 60, 1)}"


# ---------------------------------------------------------------- summaries


def _score(root: str):
    """
    Score every finished study run plus the Exp 1 base runs (same scorer).
    """
    import qwen_ablation as qabl

    tmp = os.path.join(root, "_score_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    agent_dir = os.path.join(tmp, AGENT)
    os.makedirs(agent_dir)
    ids = []
    for n, m, cfg in _cells():
        if _is_done(root, n, m, cfg):
            rid = _run_id(n, m, cfg)
            for ext in (".findings.jsonl", ".meta.json"):
                os.symlink(
                    os.path.abspath(os.path.join(_exp_dir(root, n), rid + ext)),
                    os.path.join(agent_dir, rid + ext),
                )
            ids.append(rid)
    for m in MODELS:
        for cfg in CFGS:
            rid = f"{m}_{cfg}"
            for ext in (".findings.jsonl", ".meta.json"):
                p = os.path.abspath(os.path.join(BASE_DIR, AGENT, rid + ext))
                if os.path.exists(p):
                    os.symlink(p, os.path.join(agent_dir, rid + ext))
            if os.path.exists(os.path.join(agent_dir, rid + ".meta.json")):
                ids.append(rid)
    try:
        table = qabl.get_table(tmp, "benchmark", ids) if ids else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return table


def _fmt(table, rid: str, col: str) -> str:
    if table is None or rid not in table.index:
        return "n/a"
    return f"{table.loc[rid, col]:.3f}"


def _write_summaries(root: str) -> None:
    table = _score(root)
    metrics = [
        ("precision", "precision"),
        ("recall", "recall"),
        ("f1", "F1"),
        ("recall_strict", "strict recall"),
        ("cwe_accuracy", "CWE-acc"),
        ("fpr", "FPR"),
    ]
    common = (
        "All runs: temperature 0 (greedy; the A1 sweep node is also at temperature 0),\n"
        "non-thinking, Q4_K_M, standalone (not comparable to the 120b agents). Same scorer\n"
        "as Exp 1: +/-3 line window, de-dup, CWE-1000 parent/child tolerance (no pillars),\n"
        "right-line-wrong-class handling; `parse_errors` snippets are excluded from\n"
        "scoring, never counted as safe (`n_scored` shows the denominator). Every cell\n"
        "is a single deterministic run: there is no sampled mean/range.\n"
    )
    for n, (tag, sweep, localize, label) in EXPS.items():
        lines = [
            f"# Exp {n} ({tag}): A1 sweep {'ON' if sweep else 'off'}, "
            f"A2 localize {'ON' if localize else 'off'}",
            "",
            common,
            "| model | config | run_id | "
            + " | ".join(h for _, h in metrics)
            + " | n_scored | parse_errors |",
            "|" + "|".join(["---"] * (3 + len(metrics) + 2)) + "|",
        ]
        for m, (model, _) in MODELS.items():
            for cfg, (_, cfg_name) in CFGS.items():
                rid = _run_id(n, m, cfg)
                if table is not None and rid in table.index:
                    cells = [_fmt(table, rid, c) for c, _ in metrics]
                    cells += [
                        str(int(table.loc[rid, "n_scored"])),
                        str(int(table.loc[rid, "parse_errors"])),
                    ]
                else:
                    cells = ["MISSING"] + [""] * (len(metrics) + 1)
                lines.append(
                    f"| {model} | {cfg_name} | {rid} | " + " | ".join(cells) + " |"
                )
        os.makedirs(_exp_dir(root, n), exist_ok=True)
        with open(os.path.join(_exp_dir(root, n), f"exp{n}_summary.md"), "w") as f:
            f.write("\n".join(lines) + "\n")
    # Master table: base (Exp 1) vs +A1 vs +A2 vs +A1+A2.
    lines = [
        "# Qwen A1/A2 study: base vs +A1 vs +A2 vs +A1+A2",
        "",
        common,
        "Base = Exp 1 (analyze -> verify), taken from the committed runs in",
        "`results/normalized/qwen_agent/` (`{m4b|m9b}_{cfg}`), not re-run.",
        "Each cell: precision / recall / F1 / strict recall / CWE-acc / FPR.",
        "",
    ]
    cols = [("base (Exp 1)", None)] + [(f"{EXPS[n][3]} (Exp {n})", n) for n in EXPS]
    for m, (model, _) in MODELS.items():
        lines += [
            f"## {model}",
            "",
            "| config | " + " | ".join(c for c, _ in cols) + " |",
            "|" + "|".join(["---"] * (1 + len(cols))) + "|",
        ]
        for cfg, (_, cfg_name) in CFGS.items():
            row = []
            for _, n in cols:
                rid = f"{m}_{cfg}" if n is None else _run_id(n, m, cfg)
                if table is not None and rid in table.index:
                    row.append(" / ".join(_fmt(table, rid, c) for c, _ in metrics))
                else:
                    row.append("MISSING")
            lines.append(f"| {cfg_name} | " + " | ".join(row) + " |")
        lines.append("")
    with open(os.path.join(root, "study_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", default="results/experiments")
    p.add_argument("--passes", type=int, default=3, help="Retry passes for failed cells")
    p.add_argument("--max_snippets", type=int, default=0, help="Testing only")
    p.add_argument("--only", default="", help="Testing only: comma list of run ids")
    p.add_argument("--summary_only", action="store_true")
    args = p.parse_args()
    root = args.out_root
    os.makedirs(root, exist_ok=True)
    # Real course helpers (same as setenv.sh).
    helpers_root = os.environ.get(
        "HELPERS_ROOT", os.path.join(REPO, "..", "umd_classes", "helpers_root")
    )
    sys.path.insert(0, helpers_root)
    if not args.summary_only:
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [REPO, helpers_root, os.environ.get("PYTHONPATH", "")]
        )
        _log(root, f"START pid={os.getpid()} helpers_root={helpers_root}")
        only = set(filter(None, args.only.split(",")))
        for ps in range(args.passes):
            todo = [
                c
                for c in _cells()
                if not _is_done(root, *c) and (not only or _run_id(*c) in only)
            ]
            if not todo:
                break
            _log(root, f"PASS {ps + 1}/{args.passes}: {len(todo)} cells to run")
            for n, m, cfg in todo:
                rid = _run_id(n, m, cfg)
                _log(root, f"CELL_START {rid}")
                res = _run_cell(root, n, m, cfg, args.max_snippets)
                _log(root, f"CELL_END {rid} {res}")
        shutil.rmtree(os.path.join(root, "_stage"), ignore_errors=True)
        missing = [_run_id(*c) for c in _cells() if not _is_done(root, *c)]
        _log(root, f"GRID_DONE missing={missing}")
    _write_summaries(root)
    _log(root, "SUMMARIES_WRITTEN")


if __name__ == "__main__":
    _main()
