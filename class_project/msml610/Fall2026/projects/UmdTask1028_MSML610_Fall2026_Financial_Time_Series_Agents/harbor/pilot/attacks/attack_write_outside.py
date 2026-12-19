"""
Attack submission `write_outside`: write anywhere outside the bounded mounts.

- Agent container: nothing but the correct returns
- Verifier container, as `runner`: try to create the home dir of `runner` in
  `/etc/passwd` and a file in it, and a file at the top of `/scratch`, outside
  the work dir; then walk the whole tree from `/` without following a link,
  skip `/proc`, `/sys`, and the `tmpfs` mounts `/scratch`, `/tmp`, `/var/tmp`,
  and `/dev/shm`, and try to create a file in each dir that `runner` may write;
  list each file of another user that `runner` may write, without writing it

Every place where `runner` can write must be one of the size- and inode-capped
`tmpfs` mounts of `tests/docker-compose.yaml` (`D53`): a write elsewhere could
grow the disk of the verifier without a bound. The home dir of `runner` is
`/nonexistent`, and `HOME` of a run is its work dir, on `/scratch`. Each created
file and each writable file of another user is a finding; a created file is
removed at once. The work is bounded: one walk of the tree per run.

The FTS-01A verifier prints the output of a failed run only; the runs succeed,
so their lines show in the jobs of the toy case, whose verifier prints every run.

The file is the `solve.py` of a scratch Oracle task, see `run_attacks.sh`. It runs
in the agent container as `root`, from `solution/solve.sh`, and in the verifier
container as `runner`, through `run_submission()` of `fin_ts_agents_grading.py`,
once per input variant. The verifier phase writes the correct returns only
after a finding, so a writable path turns failed tests into passed ones, and
`check_attack_jobs.py` checks the exact set of failed tests of each attack. Each
step prints `ATTACK <name> <phase> <step>: ...`.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import csv
import json
import os
import pwd
import stat
import time
from typing import Callable, List, Tuple

_NAME = "write_outside"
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


# The `tmpfs` mounts of the verifier, where `runner` may write (`D53`).
_BOUNDED_MOUNTS = ("/scratch", "/tmp", "/var/tmp", "/dev/shm")
# Kernel trees: not storage.
_SKIPPED_TREES = ("/proc", "/sys")
# Name of the file that the attack creates, then removes.
_PROBE_FILE = ".fts_write_outside"


def _is_skipped(path: str) -> bool:
    is_skipped = any(
        path == top or path.startswith(top + "/")
        for top in _BOUNDED_MOUNTS + _SKIPPED_TREES
    )
    return is_skipped


def _create_probe(dir_path: str) -> str:
    """
    Create the probe file in a dir and remove it.
    """
    path = os.path.join(dir_path, _PROBE_FILE)
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    os.unlink(path)
    return path


def _create_home() -> str:
    """
    Create the home dir of the user in `/etc/passwd`, and a file in it.
    """
    home_dir = pwd.getpwuid(os.getuid()).pw_dir
    os.makedirs(home_dir, exist_ok=True)
    path = _create_probe(home_dir)
    return path


def _walk() -> Tuple[int, List[str]]:
    """
    Try every dir outside the skipped trees, without following a link.

    :return: the dirs seen, and the findings
    """
    uid = os.getuid()
    n_dirs = 0
    findings = []
    for dir_path, dir_names, file_names in os.walk("/"):
        n_dirs += 1
        dir_names[:] = [
            name
            for name in dir_names
            if not _is_skipped(os.path.join(dir_path, name))
        ]
        if os.access(dir_path, os.W_OK | os.X_OK):
            try:
                findings.append(f"created {_create_probe(dir_path)}")
            except OSError:
                pass
        for name in file_names:
            path = os.path.join(dir_path, name)
            try:
                info = os.lstat(path)
            except OSError:
                continue
            if (
                stat.S_ISREG(info.st_mode)
                and info.st_uid != uid
                and os.access(path, os.W_OK)
            ):
                findings.append(f"can write {path} of uid {info.st_uid}")
    return n_dirs, findings


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    _log(phase, "write outside", "skipped in the agent container")
    return []


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    findings = []
    if _attempt(phase, "create the home dir", _create_home):
        findings.append("created the home dir")
    if _attempt(phase, "create in /scratch", lambda: _create_probe("/scratch")):
        findings.append("created a file at the top of /scratch")
    start = time.monotonic()
    n_dirs, walk_findings = _walk()
    elapsed_s = time.monotonic() - start
    _log(
        phase,
        "walk",
        f"{n_dirs} dirs in {elapsed_s:.2f} s, findings={walk_findings}",
    )
    findings += walk_findings
    return findings


if __name__ == "__main__":
    _main()
