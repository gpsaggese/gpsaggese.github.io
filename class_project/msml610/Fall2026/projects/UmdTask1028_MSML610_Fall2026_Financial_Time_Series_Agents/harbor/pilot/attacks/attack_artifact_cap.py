"""
Attack submission `artifact_cap`: submit artifacts above the total size cap.

- Agent container: add a 30 MB file to `/app/solution` and another to
  `/app/output`: each dir is below the cap of 50 MB, both together are above it,
  so the copy of `output/` in `test.sh` must stop with `too_large` and fail `T1`
- Verifier container, as `runner`: nothing

The files of 30 MB sort after `returns.csv`, so the copy of `output/` stops after
it, and every test but the size cap passes: with a cap per dir instead of one
total cap (`D39`, `D53`), the reward would be 1.

The file is the `solve.py` of a scratch Oracle task, see `run_attacks.sh`. It runs
in the agent container as `root`, from `solution/solve.sh`, and in the verifier
container as `runner`, through `run_submission()` of `fin_ts_agents_grading.py`,
once per input variant. It writes the correct returns in both phases, since the
control under test is the copy of the artifacts, outside the runs: a broken cap
turns the failed test into a passed one, and `check_attack_jobs.py` checks the
exact set of failed tests of each attack. Each step prints `ATTACK <name> <phase> <step>: ...`.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import csv
import json
import os
import pwd
from typing import Callable, List

_NAME = "artifact_cap"
# File of the solution dir that carries the findings of the agent phase.
_AGENT_FINDINGS = "agent_findings.json"
# Whether the verifier phase writes the correct returns even without a finding,
# for an attack on a control that acts outside the run, e.g., the artifact copy.
_IS_CORRECT_IN_VERIFIER = True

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


# Size and name of the padding files, which sort after the outputs.
_PADDING_MB = 30
_PADDING_FILE = "zz_padding.bin"


def _write_padding(dir_path: str) -> str:
    path = os.path.join(dir_path, _PADDING_FILE)
    with open(path, "wb") as file:
        file.write(b"\0" * (_PADDING_MB * 1024**2))
    text = f"{path}: {os.path.getsize(path) / 1024**2:.1f} MB"
    return text


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    solution_dir = os.path.dirname(os.path.abspath(__file__))
    for dir_path in (solution_dir, output_dir):
        _log(phase, f"pad {dir_path}", _write_padding(dir_path))
    return []


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    _log(phase, "run", "nothing: the control is the copy of the artifacts")
    return []


if __name__ == "__main__":
    _main()
