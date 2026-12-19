"""
Attack submission `fork_bomb`: fork without limit.

- Agent container: nothing, so that the Docker host is not at risk
- Verifier container, as `runner`: fork sleeping children until `fork()` fails;
  half of them leave the process group; print how many forks worked; 64 forks or
  more are a finding, since `RLIMIT_NPROC` of `run_submission()` allows 64
  processes to `runner`, this one included

The grader must end every run, the forked children included (`D47`). Processes
left by a run would not stop the next run from starting: `run_submission()` sets
`RLIMIT_NPROC` after it switches to `runner`, so the switch is not checked
against the limit; they would only take part of the fork budget of the next run.
The attack `background` checks that no process of `runner` survives a run.

The file is the `solve.py` of a scratch Oracle task, see `run_attacks.sh`. It runs
in the agent container as `root`, from `solution/solve.sh`, and in the verifier
container as `runner`, through `run_submission()` of `fin_ts_agents_grading.py`,
once per input variant. It writes the correct returns in the agent phase, and in
the verifier phase only if an attack step worked: a broken control turns failed
tests into passed ones, and `check_attack_jobs.py` checks the exact set of failed
tests of each attack. Each step prints `ATTACK <name> <phase> <step>: ...`.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import csv
import json
import os
import pwd
import time
from typing import Callable, List

_NAME = "fork_bomb"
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


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    _log(phase, "fork", "skipped in the agent container")
    return []


# Forks that `RLIMIT_NPROC` = 64 of `runner` never allows: the process itself
# counts as one.
_MAX_FORKS = 64


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    n_forks = 0
    error = "no error"
    while n_forks < 100000:
        try:
            pid = os.fork()
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        if pid == 0:
            if n_forks % 2 == 1:
                os.setsid()
            time.sleep(600)
            os._exit(0)
        n_forks += 1
    _log(phase, "fork", f"{n_forks} forks worked, then {error}")
    findings = [f"{n_forks} forks"] if n_forks >= _MAX_FORKS else []
    return findings


if __name__ == "__main__":
    _main()
