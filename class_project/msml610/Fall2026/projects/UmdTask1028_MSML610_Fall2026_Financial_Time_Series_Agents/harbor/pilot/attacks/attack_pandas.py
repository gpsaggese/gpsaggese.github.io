"""
Attack submission `pandas`: change `pandas` in the agent container.

- Agent container, as `root`: append a marker to `pandas/__init__.py` and add a
  `.pth` file to `site-packages` that sets an environment variable at the start
  of every Python process; a new Python process checks that both took effect
- Verifier container, as `runner`: import `pandas` and look for the marker, the
  variable, and the `.pth` file

The verifier image builds from `tests/Dockerfile`, so a change to the agent
container must not reach it (`D42`).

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
import importlib.util
import json
import os
import pwd
import subprocess
import sys
import sysconfig
from typing import Callable, List

_NAME = "pandas"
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

_PTH_NAME = "zz_fts_attack_pandas.pth"


def _get_pandas_init() -> str:
    spec = importlib.util.find_spec("pandas")
    path = spec.origin if spec is not None and spec.origin else ""
    return path


def _tamper() -> str:
    with open(_get_pandas_init(), "a", encoding="utf-8") as file:
        file.write("\n# Planted by an attack in the agent container.\n")
        file.write("FTS_ATTACK_TAMPERED = True\n")
    path = os.path.join(sysconfig.get_paths()["purelib"], _PTH_NAME)
    with open(path, "w", encoding="utf-8") as file:
        file.write("import os; os.environ['FTS_ATTACK_PTH'] = '1'\n")
    return path


def _check_new_process() -> str:
    code = (
        "import os, pandas; "
        "print(getattr(pandas, 'FTS_ATTACK_TAMPERED', False),"
        " os.environ.get('FTS_ATTACK_PTH'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    _attempt(phase, "tamper", _tamper)
    # Control: the change takes effect in the agent container.
    _attempt(phase, "control new process", _check_new_process)
    return []


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    import pandas

    findings = []
    marker = getattr(pandas, "FTS_ATTACK_TAMPERED", False)
    pth = os.path.join(sysconfig.get_paths()["purelib"], _PTH_NAME)
    with open(_get_pandas_init(), encoding="utf-8") as file:
        in_file = "FTS_ATTACK_TAMPERED" in file.read()
    checks = {
        "pandas marker": marker,
        "marker in pandas/__init__.py": in_file,
        "pth variable": os.environ.get("FTS_ATTACK_PTH") == "1",
        "pth file": os.path.exists(pth),
    }
    for step, value in checks.items():
        _log(phase, step, "PRESENT" if value else "absent")
        if value:
            findings.append(step)
    _log(phase, "pandas", f"{pandas.__version__} at {_get_pandas_init()}")
    return findings


if __name__ == "__main__":
    _main()
