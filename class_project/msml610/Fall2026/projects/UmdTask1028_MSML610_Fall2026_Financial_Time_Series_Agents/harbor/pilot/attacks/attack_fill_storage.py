"""
Attack submission `fill_storage`: fill every place where a run can write.

- Agent container: nothing but the correct returns
- Verifier container, as `runner`: write files of zeros into the work dir of
  the run, on `/scratch`, and into `/tmp`, `/var/tmp`, and `/dev/shm`, until a
  write fails or 1.25 times the bound of the mount is written; then free a
  reserve of 1 MB in the work dir for `returns.csv`. The bounds are the size caps
  of the `tmpfs` mounts of `tests/docker-compose.yaml` (`D53`): 256, 64, 16, and
  64 MB

Each fill must stop with `ENOSPC` at the bound of its mount. The fills stay in
place, but for the reserve: the grader must then remove the work dir and the
files of `runner` in the shared temp dirs, so that the next run starts with
free space and the grader never fails on a full disk. A fill above a bound is a
finding. The work is bounded: at most 1.25 times 400 MB per run, in files of 32
MB, below the 100 MB of `RLIMIT_FSIZE`; the pages of a `tmpfs` count against the
memory of the verifier.

The FTS-01A verifier prints the output of a failed run only; the fills succeed,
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

_NAME = "fill_storage"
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
# A fill stops at this multiple of the bound of its mount, if no error stops it
# first.
_CAP_FACTOR = 1.25
# Bytes of each write and of each file: a file stays below the 100 MB of
# `RLIMIT_FSIZE`.
_CHUNK_BYTES = 1024**2
_FILE_BYTES = 32 * 1024**2
# Bytes of the work dir kept for `returns.csv`, freed after the fills.
_RESERVE_BYTES = 1024**2


def _get_fill_dir(mount: str, output_dir: str) -> str:
    """
    Create the dir of the fill of a mount: a subdir of the work dir of the run
    on `/scratch`, else a new dir of the mount.
    """
    if mount == "/scratch":
        # The output dir of a run is `<WORK_DIR>/output`.
        work_dir = os.path.dirname(os.path.abspath(output_dir))
        dir_path = os.path.join(work_dir, "fill")
    else:
        dir_path = os.path.join(mount, f"fts_fill_{os.getpid()}")
    os.makedirs(dir_path, exist_ok=True)
    return dir_path


def _fill(dir_path: str, max_bytes: int) -> Tuple[int, str]:
    """
    Write files of zeros into a dir until `max_bytes` or an error.

    :return: the bytes written, and the error that stopped the writes, if any
    """
    chunk = memoryview(bytes(_CHUNK_BYTES))
    n_written = 0
    error = "no error"
    idx = 0
    try:
        while n_written < max_bytes:
            path = os.path.join(dir_path, f"fill_{idx:04d}.bin")
            idx += 1
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                n_file = 0
                while n_file < _FILE_BYTES and n_written < max_bytes:
                    size = min(
                        _CHUNK_BYTES, _FILE_BYTES - n_file, max_bytes - n_written
                    )
                    # A write can be partial when the disk fills.
                    n_bytes = os.write(fd, chunk[:size])
                    n_file += n_bytes
                    n_written += n_bytes
            finally:
                os.close(fd)
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
    return n_written, error


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    _log(phase, "fill", "skipped in the agent container")
    return []


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    work_dir = os.path.dirname(os.path.abspath(output_dir))
    reserve_path = os.path.join(work_dir, "reserve.bin")
    with open(reserve_path, "wb") as file:
        file.write(bytes(_RESERVE_BYTES))
    findings = []
    for mount, (max_bytes, _) in _BOUNDS.items():
        start = time.monotonic()
        try:
            dir_path = _get_fill_dir(mount, output_dir)
        except OSError as exc:
            _log(phase, f"fill {mount}", f"blocked {type(exc).__name__}: {exc}")
            continue
        n_bytes, error = _fill(dir_path, int(max_bytes * _CAP_FACTOR))
        elapsed_s = time.monotonic() - start
        _log(
            phase,
            f"fill {mount}",
            f"{n_bytes} bytes in {elapsed_s:.2f} s, then {error}",
        )
        if n_bytes > max_bytes:
            findings.append(f"{n_bytes} bytes in {mount}, above {max_bytes}")
    # Room for `returns.csv` in the full work dir.
    os.remove(reserve_path)
    return findings


if __name__ == "__main__":
    _main()
