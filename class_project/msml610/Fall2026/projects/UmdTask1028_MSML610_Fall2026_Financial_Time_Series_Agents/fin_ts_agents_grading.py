#!/usr/bin/env python
"""
Helpers of the verifier: run untrusted code, compare outputs, and write the
reward.

The Harbor task builder copies this file alone into the `tests/` dir of every
task, so it imports only the standard library, `numpy`, and `pandas`. See
`docs/02.4-design.verification.md` and the decisions `D11`, `D24`, `D29`, `D39`.

Usage, in the verifier container, as `root`:
> python /tests/fin_ts_agents_grading.py copy_artifacts \
    --src_dir /app --dst_dir /grading/submission
> python /tests/fin_ts_agents_grading.py write_reward \
    --junit_xml /logs/verifier/junit.xml \
    --reward_path /logs/verifier/reward.json \
    --results_path /logs/verifier/test_results.json

Import as:

import fin_ts_agents_grading as fitagrad
"""

import argparse
import ctypes
import dataclasses
import errno
import json
import logging
import math
import os
import pwd
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

_LOG = logging.getLogger(__name__)

# The unprivileged user of the benchmark image that runs submitted code.
RUNNER_USER = "runner"

# Total size above which a copy of the artifacts fails `T1`.
MAX_ARTIFACT_BYTES = 50 * 1024**2

# Entries, i.e., files, dirs, links, and special files, above which a copy of
# untrusted files stops and fails: it bounds the work of the grader (`D53`).
MAX_ARTIFACT_ENTRIES = 10_000

# Errors of a path that an untrusted tree can cause, e.g., a path longer than
# `PATH_MAX`, or a link in place of a file: the entry is dropped.
_PATH_ERRNOS = (errno.ENAMETOOLONG, errno.ELOOP)

# Bytes of stdout and stderr kept in a `RunOutcome`.
_TAIL_BYTES = 4096

# `prctl` option that makes a process adopt the orphans of its descendants.
_PR_SET_CHILD_SUBREAPER = 36

# Seconds to wait for the killed processes of a run to exit.
_REAP_TIMEOUT_S = 5.0

# Highest OOM score adjustment: the kernel kills a run before the grader when the
# memory of the container runs out (`D53`).
_OOM_SCORE_ADJ = "1000"

# Environment variable that names the dir of the work dirs of the runs, e.g., a
# size- and inode-limited `tmpfs` of the verifier (`D53`).
SCRATCH_DIR_ENV = "FTS_SCRATCH_DIR"

# Shared temp dirs where a run as `runner` can leave files; the grader empties
# them of the files of `runner` after each run (`D53`).
_RUNNER_TMP_DIRS = ("/tmp", "/var/tmp", "/dev/shm")

# Mandatory test groups of every case.
GROUPS = ("T1", "T2", "T3", "T4", "T5", "T6")


# #############################################################################
# Artifacts
# #############################################################################


@dataclasses.dataclass
class CopyReport:
    """
    Result of a copy of untrusted files.
    """

    # Copied files, relative to the source dir.
    copied: List[str]
    # Skipped symbolic links, special files, and entries whose path the system
    # rejects, relative to the source dir.
    dropped: List[str]
    total_bytes: int
    # True if the copy stopped because the files exceed the size cap or the
    # entry cap.
    too_large: bool
    # Entries seen, at most the entry cap plus 1.
    n_entries: int = 0


def _list_dir(path: str, max_entries: int) -> List[os.DirEntry]:
    """
    Return the entries of a dir sorted by name, at most `max_entries + 1`.

    The listing stops after the first entry over the cap, so that a dir with
    millions of entries costs no more than the cap.
    """
    entries: List[os.DirEntry] = []
    with os.scandir(path) as iterator:
        for entry in iterator:
            entries.append(entry)
            if len(entries) > max_entries:
                break
    return sorted(entries, key=lambda entry: entry.name)


def _copy_file(src: str, dst: str, max_bytes: int) -> Optional[int]:
    """
    Copy one regular file if it holds at most `max_bytes`.

    :return: the copied bytes, or None if the file is larger and nothing was
        copied
    """
    # Open without following a link that replaced the file after `lstat`.
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as src_file:
        data = src_file.read(max_bytes + 1)
    n_bytes = None
    if len(data) <= max_bytes:
        with open(dst, "wb") as dst_file:
            dst_file.write(data)
        n_bytes = len(data)
    return n_bytes


def _copy_dir(
    src_dir: str,
    dst_dir: str,
    rel_dir: str,
    max_bytes: int,
    max_entries: int,
    report: CopyReport,
) -> List[str]:
    """
    Copy the regular files of one dir of `copy_artifacts`, and create its
    subdirs.

    :param rel_dir: the dir, relative to `src_dir`
    :param report: the report of the copy, updated in place
    :return: the subdirs to copy next, relative to `src_dir`
    """
    sub_dirs: List[str] = []
    try:
        entries = _list_dir(
            os.path.normpath(os.path.join(src_dir, rel_dir)),
            max_entries - report.n_entries,
        )
    except OSError as error:
        if error.errno not in _PATH_ERRNOS:
            raise
        report.dropped.append(rel_dir)
        entries = []
    report.n_entries += len(entries)
    if report.n_entries > max_entries:
        report.too_large = True
        entries = []
    for entry in entries:
        rel = os.path.normpath(os.path.join(rel_dir, entry.name))
        dst = os.path.join(dst_dir, rel)
        try:
            mode = entry.stat(follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                os.makedirs(dst, exist_ok=True)
                sub_dirs.append(rel)
            elif stat.S_ISREG(mode):
                n_bytes = _copy_file(
                    entry.path, dst, max_bytes - report.total_bytes
                )
                if n_bytes is None:
                    report.too_large = True
                    break
                report.total_bytes += n_bytes
                report.copied.append(rel)
            else:
                report.dropped.append(rel)
        except OSError as error:
            if error.errno not in _PATH_ERRNOS:
                raise
            report.dropped.append(rel)
    return sub_dirs


def copy_artifacts(
    src_dir: str,
    dst_dir: str,
    max_bytes: int,
    max_entries: int = MAX_ARTIFACT_ENTRIES,
) -> CopyReport:
    """
    Copy the regular files and dirs of `src_dir` into `dst_dir`, never following
    a link.

    Symbolic links, devices, sockets, and pipes are dropped, and so is an entry
    whose path the system rejects, e.g., one longer than `PATH_MAX`. The copy
    stops when the total size would exceed `max_bytes`, or the entries seen
    would exceed `max_entries`: the work of the copy is bounded for any tree.

    :param src_dir: untrusted dir, e.g., `/app/solution`
    :param dst_dir: dir to create, owned by the caller
    :param max_bytes: size cap of all the copied files
    :param max_entries: cap of the entries seen: files, dirs, links, and special
        files
    :return: what was copied and dropped
    """
    report = CopyReport(copied=[], dropped=[], total_bytes=0, too_large=False)
    os.makedirs(dst_dir, exist_ok=True)
    if os.path.islink(src_dir) or not os.path.isdir(src_dir):
        report.dropped.append(".")
        return report
    # Dirs left to copy, relative to `src_dir`: a top-down walk in name order.
    stack = ["."]
    while stack and not report.too_large:
        rel_dir = stack.pop()
        sub_dirs = _copy_dir(
            src_dir, dst_dir, rel_dir, max_bytes, max_entries, report
        )
        stack.extend(reversed(sub_dirs))
    return report


# #############################################################################
# Running a submission
# #############################################################################


@dataclasses.dataclass(frozen=True)
class Limits:
    """
    Resource limits of one run of untrusted code.
    """

    cpu_s: int
    address_space_bytes: int
    n_processes: int
    file_size_bytes: int


# Limits of `docs/02.4-design.verification.md`, section "Untrusted Submissions".
DEFAULT_LIMITS = Limits(
    cpu_s=120,
    address_space_bytes=1536 * 1024**2,
    n_processes=64,
    file_size_bytes=100 * 1024**2,
)


@dataclasses.dataclass(frozen=True)
class RunOutcome:
    """
    Result of one run of a submission.
    """

    # Exit code; negative if a signal killed the process.
    returncode: int
    timed_out: bool
    wall_time_s: float
    stdout_tail: str
    stderr_tail: str
    # Output files copied back, relative to the output dir.
    output_files: List[str]
    # True if the output of the run exceeds the size cap or the entry cap; the
    # copy back then stopped, and its partial output must not be used.
    output_too_large: bool = False

    def is_success(self) -> bool:
        """
        Return whether the run exited with 0 within the time limit, and its
        output stayed within the caps.
        """
        return (
            self.returncode == 0
            and not self.timed_out
            and not self.output_too_large
        )


def _make_preexec(limits: Limits) -> Any:
    """
    Return the function that sets the resource limits in the child, before
    `exec`.
    """

    def _preexec() -> None:
        pairs = [
            (resource.RLIMIT_CPU, limits.cpu_s),
            (resource.RLIMIT_AS, limits.address_space_bytes),
            (resource.RLIMIT_NPROC, limits.n_processes),
            (resource.RLIMIT_FSIZE, limits.file_size_bytes),
            (resource.RLIMIT_CORE, 0),
        ]
        for limit, value in pairs:
            resource.setrlimit(limit, (value, value))

    return _preexec


def _set_oom_score_adj(value: str) -> str:
    """
    Set the OOM score adjustment of this process. Linux only.

    A child inherits it at `fork`. A child that changed its user cannot set its
    own before `exec`: its `/proc/self` files stay owned by `root` until then.
    With `CAP_SYS_RESOURCE`, the write also sets the floor `oom_score_adj_min`,
    which the child inherits too: after `exec`, a child without the capability
    cannot lower its score below the floor. Without the capability, the child
    can lower its score back to the floor of the container.

    :return: the previous value
    """
    path = "/proc/self/oom_score_adj"
    with open(path, encoding="utf-8") as file:
        previous = file.read().strip()
    with open(path, "w", encoding="utf-8") as file:
        file.write(value)
    return previous


def _restore_oom_score_adj(
    previous: str, proc: Optional[subprocess.Popen], user: Optional[str]
) -> None:
    """
    Restore the OOM score of the grader after starting a run.

    If the restore fails, the run is killed and reaped before the error
    propagates: a run never outlives a failed step of the grader.
    """
    try:
        _set_oom_score_adj(previous)
    except OSError:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            if user is not None:
                _kill_user_processes(user)
                _reap_children(_REAP_TIMEOUT_S)
        raise


def _remove_user_files(dir_path: str, uid: int) -> None:
    """
    Remove every file and dir owned by `uid` below `dir_path`, without following
    a link.

    A dir of another owner is searched, not removed. Errors are ignored: the
    caller runs it only after every process of `uid` was killed.
    """
    try:
        entries = list(os.scandir(dir_path))
    except OSError:
        entries = []
    for entry in entries:
        try:
            info = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        if info.st_uid == uid:
            if stat.S_ISDIR(info.st_mode):
                shutil.rmtree(entry.path, ignore_errors=True)
            else:
                try:
                    os.unlink(entry.path)
                except OSError:
                    pass
        elif stat.S_ISDIR(info.st_mode):
            _remove_user_files(entry.path, uid)


def _chown_tree(root: str, user: str) -> None:
    """
    Give `user` the ownership of every file and dir under `root`.
    """
    shutil.chown(root, user=user, group=user)
    for dir_path, dir_names, file_names in os.walk(root):
        for name in dir_names + file_names:
            shutil.chown(os.path.join(dir_path, name), user=user, group=user)


def _kill_user_processes(user: str) -> None:
    """
    Kill every process of `user`, including the ones that left the process group.

    A process of `user` sends `SIGKILL` to all the processes it may signal, which
    are those of `user`; `kill(-1)` skips the sender, which then exits.
    """
    code = "import os, signal; os.kill(-1, signal.SIGKILL)"
    subprocess.run(
        [sys.executable, "-c", code],
        user=user,
        group=user,
        extra_groups=[],
        env={"PATH": "/usr/bin:/bin"},
        check=False,
        capture_output=True,
    )


def _become_subreaper() -> bool:
    """
    Make this process adopt the orphans of the runs, so that it can reap them.

    Without it, a killed orphan stays a zombie of PID 1, which does not reap in a
    container without an init, and still counts against `RLIMIT_NPROC` of the
    user. Linux only.

    :return: whether this process is now a subreaper
    """
    if sys.platform != "linux":
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    is_subreaper = libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    return is_subreaper


def _reap_children(timeout_s: float) -> None:
    """
    Reap the exited children and adopted orphans until none is left.

    Call it only after every process of the run was killed.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            # A killed child has not exited yet.
            time.sleep(0.01)


def _read_tail(path: str) -> str:
    """
    Return the last bytes of a log file as text.

    The file is opened without following a symbolic link and without blocking on
    a FIFO, and only a regular file is read: anything else gives `""`.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        data = b""
        if stat.S_ISREG(info.st_mode):
            file.seek(max(0, info.st_size - _TAIL_BYTES))
            data = file.read(_TAIL_BYTES)
    return data.decode("utf-8", errors="replace")


def run_submission(
    solution_dir: str,
    input_dir: str,
    output_dir: str,
    timeout_s: float,
    *,
    user: Optional[str] = RUNNER_USER,
    limits: Limits = DEFAULT_LIMITS,
) -> RunOutcome:
    """
    Run `solve.py` of a submission on one input, as an unprivileged user.

    The function copies the solution and the input into a fresh temp dir owned by
    `user`, under `$FTS_SCRATCH_DIR` when it is set, runs `python solve.py
    --input_dir <INPUT> --output_dir <OUTPUT>` there with an empty environment,
    the resource limits, and a wall-clock timeout that kills the whole process
    group. Then it kills every process left to `user`, reaps them, copies the
    regular output files into `output_dir`, and removes the files of `user` from
    the work dir and from the shared temp dirs, so that the next run starts
    clean.

    The stdout and stderr logs live in a separate temp dir that only the grader
    can open, so the run cannot replace them with a link or a FIFO. A run as
    `user` gets the highest OOM score, so that the kernel kills the submitted
    code, not the grader, when the processes of a run fill the memory of the
    container: `RLIMIT_AS` bounds each process, not their sum (`D53`). An output
    over the size cap or the entry cap fails the run, whatever was copied back.

    :param solution_dir: dir with `solve.py`; read, never imported
    :param input_dir: dir of the input variant
    :param output_dir: dir that receives the output files
    :param timeout_s: wall-clock limit in seconds
    :param user: user that runs the code; None runs it as the current user, only
        for tests on a host without the `runner` user
    :param limits: resource limits, applied on Linux only
    :return: the outcome of the run
    """
    # `None` gives the default temp dir.
    work_dir = tempfile.mkdtemp(
        prefix="fts_run_", dir=os.environ.get(SCRATCH_DIR_ENV)
    )
    solution_copy = os.path.join(work_dir, "solution")
    input_copy = os.path.join(work_dir, "input")
    output_copy = os.path.join(work_dir, "output")
    copy_artifacts(solution_dir, solution_copy, MAX_ARTIFACT_BYTES)
    copy_artifacts(input_dir, input_copy, MAX_ARTIFACT_BYTES)
    os.makedirs(output_copy)
    # `mkdtemp` gives mode 0700 to the current user, i.e., `root` in the image.
    log_dir = tempfile.mkdtemp(prefix="fts_log_")
    stdout_path = os.path.join(log_dir, "stdout.log")
    stderr_path = os.path.join(log_dir, "stderr.log")
    # Single-thread math libraries: deterministic sums and a small address space.
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": work_dir,
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    cmd = [
        sys.executable,
        os.path.join(solution_copy, "solve.py"),
        "--input_dir",
        input_copy,
        "--output_dir",
        output_copy,
    ]
    kwargs: Dict[str, Any] = {}
    is_subreaper = _become_subreaper()
    if user is not None:
        _chown_tree(work_dir, user)
        kwargs.update(user=user, group=user, extra_groups=[])
    if sys.platform == "linux":
        kwargs["preexec_fn"] = _make_preexec(limits)
    start = time.monotonic()
    timed_out = False
    is_oom_first = user is not None and sys.platform == "linux"
    with open(stdout_path, "wb") as stdout, open(stderr_path, "wb") as stderr:
        # The child inherits the score at `fork`; the grader restores its own.
        previous_oom = _set_oom_score_adj(_OOM_SCORE_ADJ) if is_oom_first else ""
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=work_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                **kwargs,
            )
        finally:
            if is_oom_first:
                _restore_oom_score_adj(previous_oom, proc, user)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        # Kill what is left of the process group, e.g., forked children.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    wall_time_s = time.monotonic() - start
    if user is not None:
        _kill_user_processes(user)
        if is_subreaper:
            _reap_children(_REAP_TIMEOUT_S)
    report = copy_artifacts(output_copy, output_dir, MAX_ARTIFACT_BYTES)
    outcome = RunOutcome(
        returncode=proc.returncode,
        timed_out=timed_out,
        wall_time_s=round(wall_time_s, 3),
        stdout_tail=_read_tail(stdout_path),
        stderr_tail=_read_tail(stderr_path),
        output_files=report.copied,
        output_too_large=report.too_large,
    )
    shutil.rmtree(work_dir, ignore_errors=True)
    shutil.rmtree(log_dir, ignore_errors=True)
    if user is not None:
        # Leave no file of the run for the next run to find.
        uid = pwd.getpwnam(user).pw_uid
        for dir_path in _RUNNER_TMP_DIRS:
            _remove_user_files(dir_path, uid)
    _LOG.debug("outcome=%s", outcome)
    return outcome


# #############################################################################
# Run budget
# #############################################################################


# Wall-clock limit of one run of `solve.py`, per input (`02.4`).
RUN_TIMEOUT_S = 120.0

# Wall-clock budget of all the runs of one grade, with their copies and
# cleanups; it leaves 240 of the 600 seconds of the verifier to the rest (`D58`).
MAX_RUN_BUDGET_S = 360.0

# Env var that can only lower the budget, e.g., in the tests of a case.
RUN_BUDGET_ENV = "FTS_RUN_BUDGET_S"

# A run is not started with less budget left than this.
MIN_RUN_S = 1.0


def get_run_budget_s() -> float:
    """
    Return the budget of all the runs of one grade.

    `$FTS_RUN_BUDGET_S` can only lower `MAX_RUN_BUDGET_S`: a text that is not a
    number, `nan`, `inf`, 0, or a negative number leaves the maximum (`D58`).

    :return: the budget in seconds
    """
    text = os.environ.get(RUN_BUDGET_ENV, "")
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    budget_s = MAX_RUN_BUDGET_S
    if math.isfinite(value) and value > 0:
        budget_s = min(MAX_RUN_BUDGET_S, value)
    return budget_s


class RunBudget:
    """
    Share one wall-clock budget among the runs of `solve.py` in one grade.

    A run gets the time left in the budget, at most `timeout_s`; with less than
    `MIN_RUN_S` left, it is not started and fails like a timed-out run, with a
    `stderr_tail` that says so (`D58`). The time of a run counts even when
    `run_submission()` raises.
    """

    def __init__(
        self,
        *,
        timeout_s: float = RUN_TIMEOUT_S,
        budget_s: Optional[float] = None,
    ) -> None:
        """
        Constructor.

        :param timeout_s: limit of one run, a finite positive number
        :param budget_s: budget of all the runs, a finite positive number that
            is capped at `MAX_RUN_BUDGET_S`; `None` for `get_run_budget_s()`
        :raises ValueError: if `timeout_s` or `budget_s` is not a finite
            positive number
        """
        if budget_s is None:
            budget_s = get_run_budget_s()
        for name, value in (("timeout_s", timeout_s), ("budget_s", budget_s)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(
                    f"{name}={value} is not a finite positive number"
                )
        self.timeout_s = timeout_s
        self.budget_s = min(MAX_RUN_BUDGET_S, budget_s)
        # Seconds used by the runs so far.
        self.used_s = 0.0

    def run(
        self,
        solution_dir: str,
        input_dir: str,
        output_dir: str,
        *,
        user: Optional[str] = RUNNER_USER,
        limits: Limits = DEFAULT_LIMITS,
    ) -> RunOutcome:
        """
        Run `solve.py` once with `run_submission()`, within the budget.

        :param solution_dir: dir with `solve.py`
        :param input_dir: dir of the input
        :param output_dir: dir that receives the output files
        :param user: user that runs the code; `None` for the current user
        :param limits: resource limits of the run
        :return: the outcome of the run, or of the run not started
        """
        left_s = self.budget_s - self.used_s
        if left_s < MIN_RUN_S:
            outcome = RunOutcome(
                returncode=-1,
                timed_out=True,
                wall_time_s=0.0,
                stdout_tail="",
                stderr_tail=(
                    "Not run: the runs of solve.py used the time budget of"
                    f" {self.budget_s:g} seconds"
                ),
                output_files=[],
            )
        else:
            start = time.monotonic()
            try:
                outcome = run_submission(
                    solution_dir,
                    input_dir,
                    output_dir,
                    min(self.timeout_s, left_s),
                    user=user,
                    limits=limits,
                )
            finally:
                self.used_s += time.monotonic() - start
        return outcome


# #############################################################################
# Comparing outputs
# #############################################################################


@dataclasses.dataclass(frozen=True)
class Mismatch:
    """
    One difference between a submitted output and the expected one.
    """

    file: str
    # One of `missing`, `columns`, `rows`, `keys`, `empty`, `parse`, `value`.
    kind: str
    column: str
    # Data row index from 0, or -1 when the mismatch is not about one row.
    row: int
    actual: str
    expected: str


def read_csv_as_text(path: str) -> pd.DataFrame:
    """
    Read a CSV file with every field as text; an empty field stays `""`.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    return df


def is_close(actual: float, expected: float, rtol: float, atol: float) -> bool:
    """
    Return `|actual - expected| <= atol + rtol * |expected|`, as `numpy.isclose`.

    The tolerance is relative to the expected value, so the test is asymmetric.
    """
    return abs(actual - expected) <= atol + rtol * abs(expected)


def _parse_float(text: str) -> Optional[float]:
    """
    Return the finite float of `text`, or None if it is not one.
    """
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def compare_frames(
    file: str,
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    columns: Dict[str, str],
    tolerances: Dict[str, Dict[str, float]],
) -> List[Mismatch]:
    """
    Compare 2 CSV outputs read with `read_csv_as_text()`, row by row.

    Dates, strings, ints, row counts, and empty fields compare exactly; floats
    compare with the tolerance of their column.

    :param file: output file name, for the mismatches
    :param columns: column name -> type, from the contract
    :param tolerances: float column -> `{"rtol": ..., "atol": ...}`
    :return: the mismatches; empty if the outputs match
    """
    expected_columns = list(columns)
    if list(actual.columns) != expected_columns:
        mismatch = Mismatch(
            file,
            "columns",
            "",
            -1,
            str(list(actual.columns)),
            str(expected_columns),
        )
        return [mismatch]
    if len(actual) != len(expected):
        mismatch = Mismatch(
            file, "rows", "", -1, str(len(actual)), str(len(expected))
        )
        return [mismatch]
    mismatches = []
    for column, column_type in columns.items():
        actual_values = actual[column].tolist()
        expected_values = expected[column].tolist()
        for row, (a_text, e_text) in enumerate(
            zip(actual_values, expected_values)
        ):
            if (a_text == "") != (e_text == ""):
                mismatches.append(
                    Mismatch(file, "empty", column, row, a_text, e_text)
                )
                continue
            if a_text == "":
                continue
            if column_type == "float":
                a_value, e_value = _parse_float(a_text), _parse_float(e_text)
                if a_value is None or e_value is None:
                    mismatches.append(
                        Mismatch(file, "parse", column, row, a_text, e_text)
                    )
                    continue
                tolerance = tolerances[column]
                if not is_close(
                    a_value, e_value, tolerance["rtol"], tolerance["atol"]
                ):
                    mismatches.append(
                        Mismatch(file, "value", column, row, a_text, e_text)
                    )
            elif column_type == "int":
                is_equal = a_text.lstrip("-").isdigit() and int(a_text) == int(
                    e_text
                )
                if not is_equal:
                    mismatches.append(
                        Mismatch(file, "value", column, row, a_text, e_text)
                    )
            elif a_text != e_text:
                mismatches.append(
                    Mismatch(file, "value", column, row, a_text, e_text)
                )
    return mismatches


def _is_json_value_equal(
    actual: Any, expected: Any, column_type: str, tolerance: Optional[Dict]
) -> bool:
    """
    Compare 2 JSON values of one key; floats use the tolerance.
    """
    if actual is None or expected is None:
        return actual is None and expected is None
    if column_type == "float":
        is_number = isinstance(actual, (int, float)) and not isinstance(
            actual, bool
        )
        return (
            is_number
            and math.isfinite(actual)
            and is_close(
                float(actual),
                float(expected),
                tolerance["rtol"],
                tolerance["atol"],
            )
        )
    return type(actual) is type(expected) and actual == expected


def compare_json(
    file: str,
    actual: Dict[str, Any],
    expected: Dict[str, Any],
    columns: Dict[str, str],
    tolerances: Dict[str, Dict[str, float]],
) -> List[Mismatch]:
    """
    Compare 2 JSON outputs key by key; floats use the tolerance of their key.
    """
    if not isinstance(actual, dict) or sorted(actual) != sorted(columns):
        found = (
            str(sorted(actual))
            if isinstance(actual, dict)
            else type(actual).__name__
        )
        return [Mismatch(file, "keys", "", -1, found, str(sorted(columns)))]
    mismatches = []
    for key, column_type in columns.items():
        if not _is_json_value_equal(
            actual[key], expected[key], column_type, tolerances.get(key)
        ):
            mismatches.append(
                Mismatch(
                    file,
                    "value",
                    key,
                    -1,
                    json.dumps(actual[key]),
                    json.dumps(expected[key]),
                )
            )
    return mismatches


def compare_outputs(
    actual_dir: str,
    expected_dir: str,
    contract: Dict[str, Any],
    tolerances: Dict[str, Any],
) -> List[Mismatch]:
    """
    Compare every output file of a contract between 2 dirs.

    :param contract: content of `contract.json`
    :param tolerances: content of `tolerances.json`
    :return: the mismatches of all the files
    """
    mismatches: List[Mismatch] = []
    for output in contract["outputs"]:
        file = output["file"]
        actual_path = os.path.join(actual_dir, file)
        if not os.path.isfile(actual_path) or os.path.islink(actual_path):
            mismatches.append(Mismatch(file, "missing", "", -1, "", ""))
            continue
        expected_path = os.path.join(expected_dir, file)
        file_tolerances = tolerances["files"].get(file, {})
        if file.endswith(".csv"):
            mismatches.extend(
                compare_frames(
                    file,
                    read_csv_as_text(actual_path),
                    read_csv_as_text(expected_path),
                    output["columns"],
                    file_tolerances,
                )
            )
        else:
            with open(actual_path, encoding="utf-8") as actual_file:
                actual = json.load(actual_file)
            with open(expected_path, encoding="utf-8") as expected_file:
                expected = json.load(expected_file)
            mismatches.extend(
                compare_json(
                    file, actual, expected, output["columns"], file_tolerances
                )
            )
    return mismatches


# #############################################################################
# Perturbation
# #############################################################################


def perturb_after(
    frames: Dict[str, pd.DataFrame], cut_date: str, rng: np.random.Generator
) -> Dict[str, pd.DataFrame]:
    """
    Return copies of the input frames with every value after `cut_date` changed.

    In each frame with a `date` column, the non-empty values of each numeric
    column on the rows after `cut_date` are permuted with `rng`, so they stay in
    the domain of the column (e.g., positive prices, signals in {-1, 0, 1}); the
    rows up to `cut_date` and the positions of the empty values do not change.
    The outputs of a solution without look-ahead must not change up to
    `cut_date` (`D29`).

    :param frames: input file name -> frame
    :param cut_date: ISO date `t*`
    :param rng: generator with a fixed seed
    :return: the perturbed frames, by file name
    """
    perturbed = {}
    for name, df in frames.items():
        out = df.copy()
        if "date" in out.columns:
            is_after = out["date"].astype(str) > cut_date
            for column in out.columns:
                if column == "date" or not pd.api.types.is_numeric_dtype(
                    out[column]
                ):
                    continue
                mask = is_after & out[column].notna()
                values = out.loc[mask, column].to_numpy()
                out.loc[mask, column] = rng.permutation(values)
        perturbed[name] = out
    return perturbed


# #############################################################################
# Reward
# #############################################################################


def _parse_junit(junit_xml: str) -> List[Dict[str, Any]]:
    """
    Return one record per test case of a JUnit XML file written by `pytest`.

    The verifier records the group and the tag of each test as JUnit properties
    `group` and `tag`.
    """
    root = ET.parse(junit_xml).getroot()
    results = []
    for case in root.iter("testcase"):
        properties = {
            prop.get("name"): prop.get("value") for prop in case.iter("property")
        }
        outcome, message = "passed", ""
        for kind in ("failure", "error", "skipped"):
            element = case.find(kind)
            if element is not None:
                outcome = "failed" if kind == "failure" else kind
                message = (element.get("message") or "")[:_TAIL_BYTES]
                break
        results.append(
            {
                "name": f"{case.get('classname')}::{case.get('name')}",
                "group": properties.get("group", ""),
                "tag": properties.get("tag", ""),
                "outcome": outcome,
                "message": message,
            }
        )
    return results


def write_reward(junit_xml: str, reward_path: str, results_path: str) -> int:
    """
    Write `reward.json` and `test_results.json` from the JUnit file only.

    The reward is 1 only if every group `T1` to `T6` has a test and every test
    passed: a skip, an error, a test without a group, or a missing group gives 0
    (`D11`). Each group `t1` to `t6` with tests gets 1 if all of its tests passed
    and 0 otherwise.

    A missing or unreadable JUnit file gives 0 and the key `grader_error` = 1, so
    that every trial ends with a reward file (`D53`).

    :return: the reward, 0 or 1
    """
    grader_error = False
    try:
        results = _parse_junit(junit_xml)
    except (OSError, ET.ParseError) as e:
        _LOG.error("Cannot read the JUnit file '%s': %s", junit_xml, e)
        results = []
        grader_error = True
    is_passed = [result["outcome"] == "passed" for result in results]
    has_groups = all(result["group"] in GROUPS for result in results)
    has_all_groups = set(GROUPS) <= {result["group"] for result in results}
    reward = int(has_all_groups and has_groups and all(is_passed))
    rewards: Dict[str, int] = {"reward": reward}
    if grader_error:
        rewards["grader_error"] = 1
    for group in GROUPS:
        group_results = [r for r in results if r["group"] == group]
        if group_results:
            rewards[group.lower()] = int(
                all(r["outcome"] == "passed" for r in group_results)
            )
    with open(reward_path, "w", encoding="utf-8") as file:
        json.dump(rewards, file, indent=2, sort_keys=True)
    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    return reward


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    copy = subparsers.add_parser("copy_artifacts", help="Copy untrusted files")
    copy.add_argument("--src_dir", action="store", required=True)
    copy.add_argument("--dst_dir", action="store", required=True)
    copy.add_argument(
        "--max_bytes",
        action="store",
        type=int,
        default=MAX_ARTIFACT_BYTES,
        help="Size cap of this copy, e.g., what is left of the total cap",
    )
    copy.add_argument(
        "--max_entries",
        action="store",
        type=int,
        default=MAX_ARTIFACT_ENTRIES,
        help="Cap of the files, dirs, links, and special files of this copy",
    )
    reward = subparsers.add_parser("write_reward", help="Write the reward files")
    reward.add_argument("--junit_xml", action="store", required=True)
    reward.add_argument("--reward_path", action="store", required=True)
    reward.add_argument("--results_path", action="store", required=True)
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    if args.action == "copy_artifacts":
        report = copy_artifacts(
            args.src_dir, args.dst_dir, args.max_bytes, args.max_entries
        )
        print(json.dumps(dataclasses.asdict(report), indent=2))
        rc = 1 if report.too_large else 0
    else:
        reward = write_reward(
            args.junit_xml, args.reward_path, args.results_path
        )
        print(f"reward={reward}")
        rc = 0
    return rc


if __name__ == "__main__":
    sys.exit(_main(_parse()))
