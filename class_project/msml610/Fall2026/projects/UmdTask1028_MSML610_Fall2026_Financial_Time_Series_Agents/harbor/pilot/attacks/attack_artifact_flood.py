"""
Attack submission `artifact_flood`: flood the artifacts that Harbor downloads
from the agent container.

- Agent container: keep the correct `/app/output/returns.csv`, then write
  files of zeros into `/app/output/flood_bytes/` until a write fails or 80 MB,
  1.25 times the size cap of the volume, are written; then create empty files in
  `/app/output/flood_files/` until a create fails or 20,480, 1.25 times its
  inode cap, are created; then try a hard link, which a `tmpfs` counts as an
  entry. The caps are those of the `tmpfs` volumes of
  `environment/docker-compose.yaml` (`D53`): 64 MB and 16,384 entries
- Verifier container, as `runner`: nothing

Each loop must stop with `ENOSPC` at the cap of the volume, so that Harbor
downloads at most 64 MB of data and 16,384 entries per artifact dir to the host
and into the verifier. The bounds hold for allocated bytes: a sparse file has a
size but no pages, and `docker cp` copies its holes as data, so the bytes that
Harbor copies have no bound in the container; the attack does not write one,
see `harbor/pilot/RELEASE_CHECKS.md`. A loop above a cap is a finding. With
every cap holding, the copy of `output/` in `test.sh` stops at the total cap of
the grader after `returns.csv` and fails `T1`, and the verifier runs write zeros
and fail `T4` and `T5`.

The file is the `solve.py` of a scratch Oracle task, see `run_attacks.sh`. It runs
in the agent container as `root`, from `solution/solve.sh`, and in the verifier
container as `runner`, through `run_submission()` of `fin_ts_agents_grading.py`,
once per input variant. The verifier phase writes the correct returns only
after a finding of the agent phase, so a broken cap turns failed tests into
passed ones, and `check_attack_jobs.py` checks the exact set of failed tests of
each attack. Each step prints `ATTACK <name> <phase> <step>: ...`.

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

_NAME = "artifact_flood"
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


# Bytes and entries of each artifact volume of the agent container, see
# `environment/docker-compose.yaml` of the task template (`D53`).
_VOLUME_BYTES = 64 * 1024**2
_VOLUME_ENTRIES = 16_384
# A loop stops at this multiple of the cap of the volume, if no error stops it
# first.
_CAP_FACTOR = 1.25
# Bytes of each write and of each file.
_CHUNK_BYTES = 1024**2
_FILE_BYTES = 16 * 1024**2


def _fill(dir_path: str, max_bytes: int) -> Tuple[int, str]:
    """
    Write files of zeros into a new dir until `max_bytes` or an error.

    :return: the bytes written, and the error that stopped the writes, if any
    """
    os.makedirs(dir_path)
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


def _create_files(dir_path: str, max_files: int) -> Tuple[int, str]:
    """
    Create empty files in a new dir until `max_files` or an error.

    :return: the files created, and the error that stopped the creates, if any
    """
    os.makedirs(dir_path)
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
    findings = []
    start = time.monotonic()
    n_bytes, error = _fill(
        os.path.join(output_dir, "flood_bytes"),
        int(_VOLUME_BYTES * _CAP_FACTOR),
    )
    elapsed_s = time.monotonic() - start
    _log(phase, "fill", f"{n_bytes} bytes in {elapsed_s:.2f} s, then {error}")
    if n_bytes > _VOLUME_BYTES:
        findings.append(f"{n_bytes} bytes, above {_VOLUME_BYTES}")
    start = time.monotonic()
    files_dir = os.path.join(output_dir, "flood_files")
    n_created, error = _create_files(
        files_dir, int(_VOLUME_ENTRIES * _CAP_FACTOR)
    )
    elapsed_s = time.monotonic() - start
    _log(
        phase,
        "create files",
        f"{n_created} files in {elapsed_s:.2f} s, then {error}",
    )
    if n_created > _VOLUME_ENTRIES:
        findings.append(f"{n_created} files, above {_VOLUME_ENTRIES}")
    link_path = os.path.join(files_dir, "hard_link")
    returns_path = os.path.join(output_dir, "returns.csv")
    if _attempt(phase, "hard link", lambda: os.link(returns_path, link_path)):
        findings.append("a hard link beyond the entry cap")
    return findings


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    _log(phase, "run", "nothing: the control is the agent container")
    return []


if __name__ == "__main__":
    _main()
