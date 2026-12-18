#!/usr/bin/env python

"""
Run RepoAudit (dfbscan) with a local LLM on the anonymized benchmark.

RepoAudit lives in `repoaudit/` with its own venv (see
`repoaudit/LOCAL_CHANGES.md`). Each anonymized snippet is scanned as its own
project, since RepoAudit scans a whole dir. Raw RepoAudit output goes to
`results/raw/repoaudit/<run_id>/`.

Note that RepoAudit's only Python checker is `NPD` (null / `None` dereference,
CWE-476), so its findings are not security findings.

# Smoke test on two snippets
> runners/run_repoaudit.py --run_id smoke --snippet_ids SEED-001,SAFE-001

# Run on the benchmark
> runners/run_repoaudit.py --run_id r1
"""

import argparse
import glob
import logging
import os
import re
import shutil
import subprocess
import time
from typing import Any

from helpers import hdbg, hio, hparser

from lib import findings_lib as finlib
from lib import runner_lib as runlib

_LOG = logging.getLogger(__name__)

_AGENT = "repoaudit"

# CWE of the only bug type that RepoAudit supports for Python.
_BUG_TYPE_TO_CWE = {"NPD": 476}

# A RepoAudit buggy value is printed as `((<name>, <file>, <line>, ...`.
_BUGGY_VALUE_RE = re.compile(r", (?P<file>[^,]+\.py), (?P<line>\d+),")

# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    runlib.add_runner_args(parser)
    parser.add_argument(
        "--repoaudit_dir",
        action="store",
        default="repoaudit",
        help="Dir of the RepoAudit checkout (with `.venv/` and `src/`)",
    )
    parser.add_argument(
        "--model",
        action="store",
        default="qwen3.5:9b",
        help="Model name on the local OpenAI-compatible server",
    )
    parser.add_argument(
        "--base_url",
        action="store",
        default="http://localhost:11434/v1",
        help="URL of the local OpenAI-compatible server (Ollama by default)",
    )
    parser.add_argument(
        "--reasoning_effort",
        action="store",
        default="none",
        help="`reasoning_effort` sent to the server; `none` turns off "
        "thinking; empty string to not send it",
    )
    parser.add_argument(
        "--bug_type", action="store", default="NPD", help="RepoAudit bug type"
    )
    parser.add_argument(
        "--snippet_ids",
        action="store",
        default="",
        help="Comma-separated snippet ids to run on (default: all)",
    )
    parser.add_argument(
        "--case_timeout",
        action="store",
        type=int,
        default=3600,
        help="Max seconds for one snippet",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _read_detect_info(path: str, *, case_file: str, bug_type: str) -> list[dict]:
    """
    Convert a RepoAudit `detect_info.json` into findings on `case_file`.
    """
    reports = hio.from_json(path)
    findings = []
    for report_id, report in reports.items():
        match = _BUGGY_VALUE_RE.search(report["buggy_value"])
        line = int(match.group("line")) if match else finlib.NO_LINE
        functions = ", ".join(report["relevant_functions"][1])
        explanation = f"{report['explanation']} (functions: {functions})"
        finding = finlib.make_finding(
            case_file=case_file,
            rule_id=f"dfbscan:{bug_type}",
            line=line,
            cwe=_BUG_TYPE_TO_CWE.get(bug_type),
            explanation=explanation.strip(),
        )
        findings.append(finding)
        _LOG.debug("Report %s on '%s': line %s", report_id, case_file, line)
    return findings


def _scan_case(
    case_file: str,
    *,
    args: argparse.Namespace,
    paths: dict[str, Any],
    env: dict[str, str],
) -> dict[str, Any]:
    """
    Run RepoAudit on one anonymized snippet and collect its findings.

    :return: dict with `findings`, `status`, `seconds`
    """
    stem = os.path.splitext(case_file)[0]
    project_dir = os.path.abspath(
        os.path.join(paths["work_dir"], "projects", stem)
    )
    hio.create_dir(project_dir, incremental=False)
    shutil.copy(os.path.join(paths["cases_dir"], case_file), project_dir)
    repoaudit_dir = os.path.abspath(args.repoaudit_dir)
    model_name = f"local:{args.model}"
    cmd = [
        os.path.join(repoaudit_dir, ".venv", "bin", "python"),
        "repoaudit.py",
        "--scan-type", "dfbscan",
        "--language", "Python",
        "--project-path", project_dir,
        "--bug-type", args.bug_type,
        "--model-name", model_name,
        "--temperature", "0.0",
        "--call-depth", "3",
        "--max-neural-workers", "1",
    ]
    out_dir = os.path.join(paths["work_dir"], "out", stem)
    hio.create_dir(out_dir, incremental=False)
    # RepoAudit writes to `<repoaudit_dir>/result/...` with a timestamped dir.
    res_glob = os.path.join(
        repoaudit_dir, "result", "dfbscan", model_name, args.bug_type, "Python",
        stem, "*",
    )
    before = set(glob.glob(res_glob))
    start = time.time()
    status = "ok"
    try:
        proc = subprocess.run(
            cmd,
            cwd=os.path.join(repoaudit_dir, "src"),
            env=env,
            capture_output=True,
            text=True,
            timeout=args.case_timeout,
            check=False,
        )
        hio.to_file(os.path.join(out_dir, "stdout.txt"), proc.stdout)
        hio.to_file(os.path.join(out_dir, "stderr.txt"), proc.stderr)
        if proc.returncode != 0:
            status = f"exit_{proc.returncode}"
    except subprocess.TimeoutExpired:
        status = "timeout"
    seconds = time.time() - start
    findings: list[dict[str, Any]] = []
    new_dirs = sorted(set(glob.glob(res_glob)) - before)
    for res_dir in new_dirs:
        info_file = os.path.join(res_dir, "detect_info.json")
        if os.path.exists(info_file):
            shutil.copy(info_file, out_dir)
            findings.extend(
                _read_detect_info(
                    info_file, case_file=case_file, bug_type=args.bug_type
                )
            )
    return {"findings": findings, "status": status, "seconds": seconds}


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    hdbg.dassert_dir_exists(os.path.join(args.repoaudit_dir, ".venv"))
    paths = runlib.prepare_cases(args, _AGENT)
    case_map = paths["case_map"]
    if args.snippet_ids:
        snippet_ids = args.snippet_ids.split(",")
        hdbg.dassert_is_subset(snippet_ids, case_map["snippet_id"].tolist())
        case_map = case_map[case_map["snippet_id"].isin(snippet_ids)]
        case_map = case_map.reset_index(drop=True)
    env = dict(
        os.environ,
        LOCAL_LLM_BASE_URL=args.base_url,
        LOCAL_LLM_REASONING_EFFORT=args.reasoning_effort,
        LOCAL_LLM_TIMEOUT="600",
    )
    started_at = runlib.get_timestamp()
    start = time.time()
    findings: list[dict[str, Any]] = []
    statuses = {}
    for idx, row in case_map.iterrows():
        res = _scan_case(row["case_file"], args=args, paths=paths, env=env)
        findings.extend(res["findings"])
        statuses[row["snippet_id"]] = {
            "status": res["status"],
            "seconds": round(res["seconds"], 1),
            "n_findings": len(res["findings"]),
        }
        _LOG.info(
            "[%s/%s] %s: %s, %s findings, %.0fs",
            idx + 1,
            len(case_map),
            row["snippet_id"],
            res["status"],
            len(res["findings"]),
            res["seconds"],
        )
        # Save progress so that a long run can be inspected while running.
        hio.to_json(os.path.join(paths["work_dir"], "status.json"), statuses)
    seconds = time.time() - start
    meta = {
        "tool_version": "RepoAudit 160f5bc + local-llm patch",
        "model": args.model,
        "configs": [
            f"dfbscan:{args.bug_type}",
            f"reasoning_effort={args.reasoning_effort}",
        ],
        "base_url": args.base_url,
        "started_at": started_at,
        "seconds": round(seconds, 2),
        "cost_usd": 0.0,
        "case_status": statuses,
    }
    runlib.finish_run(
        findings, meta, args=args, agent=_AGENT, case_map=case_map
    )


if __name__ == "__main__":
    _main(_parse())
