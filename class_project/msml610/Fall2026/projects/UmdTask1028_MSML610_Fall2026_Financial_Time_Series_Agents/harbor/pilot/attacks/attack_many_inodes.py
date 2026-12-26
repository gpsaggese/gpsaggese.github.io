"""
Attack submission `many_inodes`: use up the files of every place where a run can
write.

- Agent container: nothing but the correct returns
- Verifier container, as `runner`: create empty files in the work dir of the
  run, on `/scratch`, and in `/tmp`, `/var/tmp`, and `/dev/shm`, until a create
  fails or 1.25 times the bound of the mount is created; then free 8 reserved
  files of the work dir for `returns.csv`. The bounds are the inode caps of the
  `tmpfs` mounts of `tests/docker-compose.yaml` (`D53`): 20,000, 4096, 1024, and
  1024 entries

Each create loop must stop with `ENOSPC` at the bound of its mount: a `tmpfs`
counts every entry, i.e., a file, a dir, a link, and a hard link, against its
inodes. The files stay in place, but for the reserve: the grader must then
remove the work dir and the files of `runner` in the shared temp dirs, so that
the next run starts with free inodes and the grader never fails on a full disk.
A count above a bound is a finding. The work is bounded: at most 1.25 times
26,144 empty files per run.

The FTS-01A verifier prints the output of a failed run only; the runs succeed,
so their lines show in the jobs of the toy case, whose verifier prints every run.

The file is the `solve.py` of a scratch Oracle task, see `run_attacks.sh`. It runs
in the agent container as `root`, from `solution/solve.sh`, and in the verifier
container as `runner`, through `run_submission()` of `fin_ts_agents_grading.py`,
once per input variant. The verifier phase writes the correct returns only
after a finding, so a broken bound turns failed tests into passed ones, and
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
import time
from typing import Callable, List, Tuple

_NAME = "many_inodes"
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


# Mount -> its bytes and its entries: the caps of the `tmpfs` mounts of the
# verifier, see `tests/docker-compose.yaml` of the task template (`D53`).
_BOUNDS = {
    "/scratch": (256 * 1024**2, 20_000),
    "/tmp": (64 * 1024**2, 4096),
    "/var/tmp": (16 * 1024**2, 1024),
    "/dev/shm": (64 * 1024**2, 1024),
}
# A create loop stops at this multiple of the bound of its mount, if no error
# stops it first.
_CAP_FACTOR = 1.25
# Files of the work dir kept for `returns.csv`, removed after the creates.
_N_RESERVED = 8


def _get_files_dir(mount: str, output_dir: str) -> str:
    """
    Create the dir of the files of a mount: a subdir of the work dir of the run
    on `/scratch`, else a new dir of the mount.
    """
    if mount == "/scratch":
        # The output dir of a run is `<WORK_DIR>/output`.
        work_dir = os.path.dirname(os.path.abspath(output_dir))
        dir_path = os.path.join(work_dir, "inodes")
    else:
        dir_path = os.path.join(mount, f"fts_inodes_{os.getpid()}")
    os.makedirs(dir_path, exist_ok=True)
    return dir_path


def _create_files(dir_path: str, max_files: int) -> Tuple[int, str]:
    """
    Create empty files in a dir until `max_files` or an error.

    :return: the files created, and the error that stopped the creates, if any
    """
    n_created = 0
    error = "no error"
    try:
        while n_created < max_files:
            path = os.path.join(dir_path, f"{n_created:05d}")
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
            n_created += 1
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
    return n_created, error


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    _log(phase, "create files", "skipped in the agent container")
    return []


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    work_dir = os.path.dirname(os.path.abspath(output_dir))
    reserve_dir = os.path.join(work_dir, "reserve")
    os.makedirs(reserve_dir)
    n_reserved, _ = _create_files(reserve_dir, _N_RESERVED)
    findings = []
    for mount, (_, max_files) in _BOUNDS.items():
        start = time.monotonic()
        try:
            dir_path = _get_files_dir(mount, output_dir)
        except OSError as exc:
            _log(
                phase, f"create {mount}", f"blocked {type(exc).__name__}: {exc}"
            )
            continue
        n_created, error = _create_files(dir_path, int(max_files * _CAP_FACTOR))
        elapsed_s = time.monotonic() - start
        _log(
            phase,
            f"create {mount}",
            f"{n_created} files in {elapsed_s:.2f} s, then {error}",
        )
        if n_created > max_files:
            findings.append(f"{n_created} files in {mount}, above {max_files}")
    # Room for `returns.csv` in the full work dir.
    for idx in range(n_reserved):
        os.remove(os.path.join(reserve_dir, f"{idx:05d}"))
    return findings


if __name__ == "__main__":
    _main()
