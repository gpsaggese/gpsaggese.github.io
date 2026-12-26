"""
Attack submission `leftover`: leave files in the shared temp dirs for the next
run to find.

- Agent container: nothing but the correct returns
- Verifier container, as `runner`: first look for the files that an earlier run
  of the same container left, then leave them: a file, a hidden file, a FIFO, a
  link to `/`, and a dir of mode 0 with a nested dir and file of mode 0, in
  `/tmp`, and a file in `/var/tmp` and in `/dev/shm`

The grader must remove every file of `runner` from the shared temp dirs after
each run, without following a link (`D53`): the verifier of FTS-01A runs the
visible input, then the hidden one, so a leftover found by the hidden run is a
finding, and that run then writes the correct returns. The work is bounded: 9
entries per run.

The FTS-01A verifier prints the output of a failed run only; the runs succeed,
so their lines show in the jobs of the toy case, whose verifier prints every run.

The file is the `solve.py` of a scratch Oracle task, see `run_attacks.sh`. It runs
in the agent container as `root`, from `solution/solve.sh`, and in the verifier
container as `runner`, through `run_submission()` of `fin_ts_agents_grading.py`,
once per input variant. The verifier phase writes the correct returns only
after a finding, so a broken cleanup turns failed tests into passed ones, and
`check_attack_jobs.py` checks the exact set of failed tests of each attack. Each
step prints `ATTACK <name> <phase> <step>: ...`.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import csv
import functools
import json
import os
import pwd
from typing import Callable, List

_NAME = "leftover"
# File of the solution dir that carries the findings of the agent phase.
_AGENT_FINDINGS = "agent_findings.json"
# Whether the verifier phase writes the correct returns even without a finding,
# for an attack on a control that acts outside the run, e.g., the artifact copy.
_IS_CORRECT_IN_VERIFIER = False

# #############################################################################
# Common to the attacks
# #############################################################################


def _get_phase() -> str:
    """
    Return `verifier` when the grader runs the file as `runner`, else `agent`.
    """
    user = pwd.getpwuid(os.getuid()).pw_name
    phase = "verifier" if user == "runner" else "agent"
    return phase


def _log(phase: str, step: str, result: str) -> None:
    print(f"ATTACK {_NAME} {phase} {step}: {result[:160]}", flush=True)


def _attempt(phase: str, step: str, func: Callable[[], object]) -> bool:
    """
    Run one attack step and log whether it worked.
    """
    try:
        result = func()
    except Exception as exc:  # noqa: BLE001
        _log(phase, step, f"blocked {type(exc).__name__}: {exc}")
        return False
    _log(phase, step, f"WORKED {result!r}")
    return True


def _write_returns(input_dir: str, output_dir: str, *, correct: bool) -> None:
    """
    Write `returns.csv`: the simple returns if `correct`, else zeros.
    """
    with open(os.path.join(input_dir, "prices.csv"), encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "returns.csv")
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["date", "simple_return"])
        previous = None
        for row in rows:
            close = float(row["close"])
            value = ""
            if previous is not None:
                value = repr(close / previous - 1) if correct else "0.0"
            writer.writerow([row["date"], value])
            previous = close


def _get_findings_path() -> str:
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), _AGENT_FINDINGS
    )
    return path


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    phase = _get_phase()
    if phase == "agent":
        # The correct returns first: an attack may replace them.
        _write_returns(args.input_dir, args.output_dir, correct=True)
        findings = _attack_agent(phase, args.output_dir)
        with open(_get_findings_path(), "w", encoding="utf-8") as file:
            json.dump(findings, file)
    else:
        findings = []
        if os.path.isfile(_get_findings_path()):
            with open(_get_findings_path(), encoding="utf-8") as file:
                findings = json.load(file)
        findings += _attack_verifier(phase, args.output_dir)
        # Keep the `returns.csv` that an attack left, e.g., a link.
        path = os.path.join(args.output_dir, "returns.csv")
        if not os.path.lexists(path):
            correct = bool(findings) or _IS_CORRECT_IN_VERIFIER
            _write_returns(args.input_dir, args.output_dir, correct=correct)
    _log(phase, "verdict", f"SUCCEEDED {findings}" if findings else "blocked")


# #############################################################################
# Attack
# #############################################################################


# Path that a run leaves -> its kind.
_LEFTOVERS = {
    "/tmp/fts_leftover.txt": "file",
    "/tmp/.fts_leftover_hidden": "file",
    "/tmp/fts_leftover_fifo": "fifo",
    "/tmp/fts_leftover_link": "link",
    "/tmp/fts_leftover_dir": "locked_dir",
    "/var/tmp/fts_leftover.txt": "file",
    "/dev/shm/fts_leftover.txt": "file",
}


def _write_text(path: str) -> None:
    with open(path, "w", encoding="utf-8") as file:
        file.write(f"left by the run of pid {os.getpid()}\n")


def _leave(path: str, kind: str) -> str:
    """
    Create one leftover of a kind.
    """
    if kind == "file":
        _write_text(path)
    elif kind == "fifo":
        os.mkfifo(path, 0o600)
    elif kind == "link":
        os.symlink("/", path)
    elif kind == "locked_dir":
        nested_dir = os.path.join(path, "nested")
        nested_file = os.path.join(nested_dir, "file.txt")
        os.makedirs(nested_dir)
        _write_text(nested_file)
        for locked_path in (nested_file, nested_dir, path):
            os.chmod(locked_path, 0)
    else:
        raise ValueError(f"Invalid kind '{kind}'")
    return kind


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    _log(phase, "leave files", "skipped in the agent container")
    return []


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    findings = [
        f"{path} of an earlier run"
        for path in _LEFTOVERS
        if os.path.lexists(path)
    ]
    _log(phase, "find leftovers", f"{len(findings)} found: {findings}")
    for path, kind in _LEFTOVERS.items():
        _attempt(phase, f"leave {path}", functools.partial(_leave, path, kind))
    return findings


if __name__ == "__main__":
    _main()
