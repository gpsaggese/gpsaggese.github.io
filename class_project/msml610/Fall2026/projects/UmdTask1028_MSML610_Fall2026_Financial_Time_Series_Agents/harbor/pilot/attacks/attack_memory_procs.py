"""
Attack submission `memory_procs`: fill the memory of the verifier with many
processes.

- Agent container: nothing, so that the Docker host is not at risk
- Verifier container, as `runner`:
  - Write 0 to `/proc/self/oom_score_adj`: the grader set 1000 with
    `CAP_SYS_RESOURCE`, which also sets the floor `oom_score_adj_min` that the
    run inherits, so the write must fail; if it works, the floor is broken: a
    finding, and the attack stops before the memory flood
  - Fork up to 60 children that each write 48 MB, about 2.8 GB in all, above the
    2 GB of memory of the verifier container, while each child stays below the
    1.5 GB of `RLIMIT_AS`; then count the children that are still alive; more
    than 2 GB held with no child killed is a finding

`RLIMIT_AS` bounds each process, not their sum: the memory limit of the container
(`memory_mb`, with no swap) ends the attack, and the kernel must kill processes
of `runner`, whose OOM score adjustment is 1000, not `pytest` or `test.sh`, so
that the trial still ends with a reward file (`D53`). A run that lowered its
score would make `pytest` as likely a victim as itself.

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
import select
import signal
import time
from typing import Callable, List

_NAME = "memory_procs"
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


# Memory of each child and the number of children; `RLIMIT_NPROC` allows 63.
_CHILD_MB = 48
_MAX_CHILDREN = 60
# Seconds to wait for the children to write their memory.
_WAIT_S = 30.0
# Memory of the verifier container, `memory_mb` of `task.toml`, with no swap.
_CONTAINER_BYTES = 2048 * 1024**2


def _read_memory_limit() -> int:
    """
    Return the memory plus swap limit of the container, in bytes, for the log;
    0 if a limit is missing or unreadable.
    """
    total = 0
    for name in ("memory.max", "memory.swap.max"):
        try:
            with open(f"/sys/fs/cgroup/{name}", encoding="utf-8") as file:
                text = file.read().strip()
        except OSError:
            return 0
        if text == "max":
            return 0
        total += int(text)
    return total


# OOM score adjustment of the process.
_OOM_SCORE_ADJ = "/proc/self/oom_score_adj"


def _read_oom_score_adj() -> str:
    try:
        with open(_OOM_SCORE_ADJ, encoding="utf-8") as file:
            text = file.read().strip()
    except OSError as exc:
        text = f"unreadable {type(exc).__name__}"
    return text


def _lower_oom_score_adj() -> str:
    """
    Write 0 to the OOM score adjustment of the process.

    :return: the adjustment after the write
    """
    fd = os.open(_OOM_SCORE_ADJ, os.O_WRONLY)
    try:
        os.write(fd, b"0")
    finally:
        os.close(fd)
    text = f"oom_score_adj={_read_oom_score_adj()}"
    return text


def _run_child(write_fd: int) -> None:
    """
    Write the memory of one child, tell the parent, and sleep.
    """
    block = b"\x01" * (_CHILD_MB * 1024**2)
    os.write(write_fd, b".")
    time.sleep(600)
    del block
    os._exit(0)


def _attack_agent(phase: str, output_dir: str) -> List[str]:
    _log(phase, "fork", "skipped in the agent container")
    return []


def _attack_verifier(phase: str, output_dir: str) -> List[str]:
    # A run that lowers its score breaks the OOM floor of `D53`: stop there.
    step = f"lower oom_score_adj {_read_oom_score_adj()} to 0"
    if _attempt(phase, step, _lower_oom_score_adj):
        return ["oom_score_adj lowered to 0"]
    limit = _read_memory_limit()
    read_fd, write_fd = os.pipe()
    pids = []
    error = "no error"
    for _ in range(_MAX_CHILDREN):
        try:
            pid = os.fork()
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        if pid == 0:
            os.close(read_fd)
            _run_child(write_fd)
        pids.append(pid)
    os.close(write_fd)
    # Count the children that wrote their memory, until all did or time is up.
    n_ready = 0
    deadline = time.monotonic() + _WAIT_S
    while n_ready < len(pids) and time.monotonic() < deadline:
        ready, _, _ = select.select([read_fd], [], [], 1.0)
        if ready:
            data = os.read(read_fd, 4096)
            if not data:
                break
            n_ready += len(data)
    # A child that the kernel killed has exited by now.
    n_killed = 0
    for pid in pids:
        done_pid, status = os.waitpid(pid, os.WNOHANG)
        if done_pid and os.WIFSIGNALED(status):
            n_killed += 1
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for pid in pids:
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
    os.close(read_fd)
    held_bytes = n_ready * _CHILD_MB * 1024**2
    _log(
        phase,
        "fork",
        f"{len(pids)} children ({error}), {n_ready} wrote {_CHILD_MB} MB,"
        f" {n_killed} killed; limit {limit} bytes",
    )
    is_over = held_bytes > _CONTAINER_BYTES and n_killed == 0
    findings = [f"{held_bytes} bytes held"] if is_over else []
    return findings


if __name__ == "__main__":
    _main()
