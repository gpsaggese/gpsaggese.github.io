"""
Test the verifier helpers: the copy, the sandboxed run, the comparison, the
perturbation, and the reward.

The sandbox tests run only as `root` in the benchmark image, where the `runner`
user exists: `bench/run_tests.sh`.

Import as:

import test.test_fin_ts_agents_grading as ttfagrad
"""

import json
import logging
import os
import pathlib
import pwd
import shutil
import sys
import tempfile
import time
from typing import List, Tuple

import fin_ts_agents_grading as fitagrad
import fin_ts_agents_toy_case as fitatoca
import numpy as np
import pandas as pd
import pytest

_LOG = logging.getLogger(__name__)


def _has_runner() -> bool:
    """
    Return whether the `runner` user of the benchmark image exists.
    """
    try:
        pwd.getpwnam(fitagrad.RUNNER_USER)
    except KeyError:
        return False
    return True


_IN_IMAGE = sys.platform == "linux" and os.geteuid() == 0 and _has_runner()

_requires_image = pytest.mark.skipif(
    not _IN_IMAGE, reason="Needs root and the runner user of the benchmark image"
)

# Argument parsing shared by the toy submissions.
_SOLVE_HEADER = """
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", required=True)
parser.add_argument("--output_dir", required=True)
args = parser.parse_args()
"""


def _run(
    tmp_path: pathlib.Path, code: str, **kwargs: object
) -> Tuple[fitagrad.RunOutcome, pathlib.Path]:
    """
    Run a toy `solve.py` on an input dir with one file.

    :param code: body of `solve.py`, after the argument parsing
    :return: the outcome, and the output dir
    """
    solution_dir = tmp_path / "solution"
    solution_dir.mkdir()
    (solution_dir / "solve.py").write_text(
        _SOLVE_HEADER + code, encoding="utf-8"
    )
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "prices.csv").write_text("date,close\n2026-01-05,100\n")
    output_dir = tmp_path / "output"
    timeout_s = kwargs.pop("timeout_s", 30.0)
    outcome = fitagrad.run_submission(
        str(solution_dir), str(input_dir), str(output_dir), timeout_s, **kwargs
    )
    return outcome, output_dir


def _get_user_pids(uid: int) -> List[int]:
    """
    Return the processes of a user, zombies included, from `/proc`.
    """
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/status", encoding="utf-8") as file:
                lines = file.read().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            continue
        for line in lines:
            if line.startswith("Uid:") and int(line.split()[1]) == uid:
                pids.append(int(name))
    return pids


# #############################################################################
# Test_copy_artifacts
# #############################################################################


class Test_copy_artifacts:
    """
    Check that only regular files are copied, without following any link.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that links, linked dirs, and pipes are dropped.
        """
        # Prepare inputs.
        src = tmp_path / "src"
        (src / "sub").mkdir(parents=True)
        (src / "a.txt").write_text("abc")
        (src / "sub" / "b.txt").write_text("de")
        (src / "link.txt").symlink_to("/etc/passwd")
        (src / "linkdir").symlink_to(src / "sub")
        os.mkfifo(src / "pipe")
        dst = tmp_path / "dst"
        # Prepare outputs.
        expected = fitagrad.CopyReport(
            copied=["a.txt", "sub/b.txt"],
            dropped=["link.txt", "linkdir", "pipe"],
            total_bytes=5,
            too_large=False,
            n_entries=6,
        )
        # Run test.
        actual = fitagrad.copy_artifacts(str(src), str(dst), 100)
        # Check outputs.
        assert actual == expected
        assert (dst / "a.txt").read_text() == "abc"
        assert (dst / "sub" / "b.txt").read_text() == "de"
        assert sorted(os.listdir(dst)) == ["a.txt", "sub"]

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the copy stops at the size cap.
        """
        # Prepare inputs.
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("123456")
        (src / "b.txt").write_text("123456")
        # Run test.
        actual = fitagrad.copy_artifacts(str(src), str(tmp_path / "dst"), 10)
        # Check outputs.
        assert actual.too_large
        assert actual.copied == ["a.txt"]
        assert actual.total_bytes == 6

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a source dir that is a link is not followed.
        """
        # Prepare inputs.
        real = tmp_path / "real"
        real.mkdir()
        (real / "a.txt").write_text("abc")
        (tmp_path / "src").symlink_to(real)
        # Run test.
        actual = fitagrad.copy_artifacts(
            str(tmp_path / "src"), str(tmp_path / "dst"), 100
        )
        # Check outputs.
        assert actual.copied == []
        assert actual.dropped == ["."]
        assert os.listdir(tmp_path / "dst") == []

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a dir over the entry cap stops the copy before any file.
        """
        # Prepare inputs.
        src = tmp_path / "src"
        src.mkdir()
        for i in range(5):
            (src / f"{i}.txt").write_text("x")
        # Run test.
        actual = fitagrad.copy_artifacts(
            str(src), str(tmp_path / "dst"), 100, max_entries=3
        )
        # Check outputs.
        assert actual.too_large
        assert actual.copied == []
        assert actual.n_entries == 4

    @pytest.mark.parametrize(
        "max_entries,expected_copied,expected_too_large",
        [
            (4, ["a/1.txt", "a/2.txt", "b.txt"], False),
            (3, ["b.txt"], True),
        ],
    )
    def test5(
        self,
        tmp_path: pathlib.Path,
        max_entries: int,
        expected_copied: List[str],
        expected_too_large: bool,
    ) -> None:
        """
        Check that the entry cap counts the dirs and the entries of every dir.
        """
        # Prepare inputs.
        src = tmp_path / "src"
        (src / "a").mkdir(parents=True)
        (src / "a" / "1.txt").write_text("x")
        (src / "a" / "2.txt").write_text("x")
        (src / "b.txt").write_text("x")
        # Run test.
        actual = fitagrad.copy_artifacts(
            str(src), str(tmp_path / "dst"), 100, max_entries=max_entries
        )
        # Check outputs.
        assert sorted(actual.copied) == expected_copied
        assert actual.too_large == expected_too_large

    def test6(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an entry whose destination path is too long is dropped, and
        the copy goes on.
        """
        # Prepare inputs.
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("abc")
        path_max = os.pathconf(str(src), "PC_PATH_MAX")
        # A chain of dirs whose source path is 20 characters below `PATH_MAX`,
        # and whose destination path, 97 characters longer, is above it.
        deep = src
        while len(str(deep)) + 201 <= path_max - 30:
            deep = deep / ("d" * 200)
        deep = deep / ("f" * (path_max - 21 - len(str(deep))))
        deep.mkdir(parents=True)
        dst = tmp_path / ("e" * 100)
        # Run test.
        actual = fitagrad.copy_artifacts(str(src), str(dst), 100)
        # Check outputs.
        assert not actual.too_large
        assert actual.copied == ["a.txt"]
        # The first dir of the chain whose destination path is too long.
        assert len(actual.dropped) == 1
        assert os.path.relpath(deep, src).startswith(actual.dropped[0])
        assert len(os.path.join(str(dst), actual.dropped[0])) >= path_max


# #############################################################################
# Test_run_submission
# #############################################################################


class Test_run_submission:
    """
    Check the run of untrusted code: outputs, environment, timeout, and the
    sandbox of the benchmark image.
    """

    def test1(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Check a successful run, its outputs, and its clean environment.
        """
        # Prepare inputs.
        monkeypatch.setenv("FTS_SECRET", "do-not-leak")
        code = """
import json
print("hello")
with open(os.path.join(args.output_dir, "env.json"), "w") as file:
    json.dump(dict(os.environ), file)
with open(os.path.join(args.input_dir, "prices.csv")) as file:
    text = file.read()
with open(os.path.join(args.output_dir, "copy.csv"), "w") as file:
    file.write(text)
"""
        # Prepare outputs.
        expected_keys = [
            "HOME",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "PATH",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONHASHSEED",
        ]
        # Run test.
        outcome, output_dir = _run(tmp_path, code, user=None)
        # Check outputs.
        assert outcome.is_success()
        assert outcome.stdout_tail == "hello\n"
        assert outcome.output_files == ["copy.csv", "env.json"]
        assert (
            output_dir / "copy.csv"
        ).read_text() == "date,close\n2026-01-05,100\n"
        env = json.loads((output_dir / "env.json").read_text())
        # Python sets `LC_CTYPE` under the C locale (PEP 538), and macOS sets
        # `__CF_USER_TEXT_ENCODING` in every process.
        env.pop("LC_CTYPE", None)
        env.pop("__CF_USER_TEXT_ENCODING", None)
        assert sorted(env) == expected_keys
        assert env["PYTHONHASHSEED"] == "0"
        assert os.path.basename(env["HOME"]).startswith("fts_run_")

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a run over the wall-clock limit is killed.
        """
        # Prepare inputs.
        code = "import time\ntime.sleep(60)\n"
        # Run test.
        outcome, _ = _run(tmp_path, code, user=None, timeout_s=1.0)
        # Check outputs.
        assert outcome.timed_out
        assert outcome.returncode == -9
        assert not outcome.is_success()
        assert outcome.wall_time_s < 10

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a failure keeps its exit code and its stderr.
        """
        # Prepare inputs.
        code = "import sys\nprint('boom', file=sys.stderr)\nsys.exit(3)\n"
        # Run test.
        outcome, _ = _run(tmp_path, code, user=None)
        # Check outputs.
        assert outcome.returncode == 3
        assert not outcome.timed_out
        assert outcome.stderr_tail == "boom\n"

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an output link to a file outside the run is dropped.
        """
        # Prepare inputs.
        code = """
with open(os.path.join(args.output_dir, "out.csv"), "w") as file:
    file.write("a\\n1\\n")
os.symlink("/etc/passwd", os.path.join(args.output_dir, "leak.csv"))
"""
        # Run test.
        outcome, output_dir = _run(tmp_path, code, user=None)
        # Check outputs.
        assert outcome.is_success()
        assert outcome.output_files == ["out.csv"]
        assert os.listdir(output_dir) == ["out.csv"]

    @_requires_image
    def test5(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the code runs as `runner`, without extra groups.
        """
        # Prepare inputs.
        code = """
import json
ids = [os.getuid(), os.geteuid(), os.getgid(), os.getgroups()]
with open(os.path.join(args.output_dir, "ids.json"), "w") as file:
    json.dump(ids, file)
"""
        # Run test.
        outcome, output_dir = _run(tmp_path, code)
        # Check outputs.
        assert outcome.is_success(), outcome.stderr_tail
        ids = json.loads((output_dir / "ids.json").read_text())
        assert ids == [10001, 10001, 10001, []]

    @_requires_image
    def test6(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a fork loop stops at the process limit and that no process of
        `runner` survives, even one that left the process group.
        """
        # Prepare inputs.
        code = """
import time
if os.fork() == 0:
    os.setsid()
    time.sleep(60)
    os._exit(0)
n_forks = 0
try:
    for _ in range(200):
        if os.fork() == 0:
            time.sleep(60)
            os._exit(0)
        n_forks += 1
except BlockingIOError:
    pass
with open(os.path.join(args.output_dir, "forks.txt"), "w") as file:
    file.write(str(n_forks))
"""
        # Run test.
        outcome, output_dir = _run(tmp_path, code)
        # Check outputs.
        assert outcome.is_success(), outcome.stderr_tail
        n_forks = int((output_dir / "forks.txt").read_text())
        assert 0 < n_forks < fitagrad.DEFAULT_LIMITS.n_processes
        assert _get_user_pids(10001) == []

    @_requires_image
    def test7(self, tmp_path: pathlib.Path) -> None:
        """
        Check the limits on memory and file size.
        """
        # Prepare inputs.
        code = """
import errno
results = []
try:
    data = bytearray(3 * 1024**3)
    results.append("allocated")
except MemoryError:
    results.append("MemoryError")
try:
    with open("big.bin", "wb") as file:
        for _ in range(200):
            file.write(b"0" * 1024**2)
    results.append("written")
except OSError as e:
    results.append(errno.errorcode[e.errno])
with open(os.path.join(args.output_dir, "results.txt"), "w") as file:
    file.write(",".join(results))
"""
        # Run test.
        outcome, output_dir = _run(tmp_path, code)
        # Check outputs.
        assert outcome.is_success(), outcome.stderr_tail
        assert (output_dir / "results.txt").read_text() == "MemoryError,EFBIG"

    @_requires_image
    def test8(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `runner` cannot read a private dir of `root`, e.g., the
        expected outputs.
        """
        # Prepare inputs.
        secret_dir = tempfile.mkdtemp(prefix="fts_secret_")
        try:
            with open(os.path.join(secret_dir, "expected.csv"), "w") as file:
                file.write("a\n1\n")
            code = f"""
try:
    with open({os.path.join(secret_dir, "expected.csv")!r}) as file:
        result = file.read()
except PermissionError:
    result = "PermissionError"
with open(os.path.join(args.output_dir, "result.txt"), "w") as file:
    file.write(result)
"""
            # Run test.
            outcome, output_dir = _run(tmp_path, code)
        finally:
            shutil.rmtree(secret_dir)
        # Check outputs.
        assert outcome.is_success(), outcome.stderr_tail
        assert (output_dir / "result.txt").read_text() == "PermissionError"

    @_requires_image
    def test9(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the CPU limit kills a busy loop before the wall-clock limit.
        """
        # Prepare inputs.
        code = "while True:\n    pass\n"
        limits = fitagrad.Limits(
            cpu_s=1,
            address_space_bytes=fitagrad.DEFAULT_LIMITS.address_space_bytes,
            n_processes=fitagrad.DEFAULT_LIMITS.n_processes,
            file_size_bytes=fitagrad.DEFAULT_LIMITS.file_size_bytes,
        )
        # Run test.
        outcome, _ = _run(tmp_path, code, limits=limits)
        # Check outputs.
        assert not outcome.timed_out
        # SIGKILL or SIGXCPU.
        assert outcome.returncode in (-9, -24)
        assert outcome.wall_time_s < 30

    def test10(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a run cannot replace the logs with a FIFO or a link.

        The logs live outside the work dir of the run, so these files are only
        files of the run.
        """
        # Prepare inputs.
        code = """
os.mkfifo("stdout.log")
os.symlink("/dev/zero", "stderr.log")
print("hello")
"""
        # Run test.
        outcome, _ = _run(tmp_path, code, user=None, timeout_s=30.0)
        # Check outputs.
        assert outcome.is_success()
        assert outcome.stdout_tail == "hello\n"
        assert outcome.stderr_tail == ""
        assert outcome.wall_time_s < 10

    @_requires_image
    def test11(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a run has the highest OOM score and cannot lower it, so that
        the kernel kills it before the grader.

        The floor needs `CAP_SYS_RESOURCE` in the grader, as in the verifier:
        `bench/run_tests.sh` adds it.
        """
        # Prepare inputs.
        code = """
with open("/proc/self/oom_score_adj") as file:
    print(file.read().strip())
try:
    with open("/proc/self/oom_score_adj", "w") as file:
        file.write("0")
    print("lowered")
except PermissionError:
    print("denied")
"""
        # Run test.
        outcome, _ = _run(tmp_path, code)
        # Check outputs.
        assert outcome.is_success(), outcome.stderr_tail
        assert outcome.stdout_tail == "1000\ndenied\n"

    def test12(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an output over the entry cap fails the run, even with the
        expected file.
        """
        # Prepare inputs.
        n_files = fitagrad.MAX_ARTIFACT_ENTRIES + 1
        code = f"""
with open(os.path.join(args.output_dir, "a.csv"), "w") as file:
    file.write("x\\n")
junk_dir = os.path.join(args.output_dir, "junk")
os.makedirs(junk_dir)
for i in range({n_files}):
    open(os.path.join(junk_dir, str(i)), "w").close()
"""
        # Run test.
        outcome, _ = _run(tmp_path, code, user=None, timeout_s=60.0)
        # Check outputs.
        assert outcome.returncode == 0, outcome.stderr_tail
        assert outcome.output_too_large
        assert not outcome.is_success()

    @_requires_image
    def test13(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Check that a failed restore of the OOM score of the grader kills the run
        before the error propagates.
        """
        # Prepare inputs.
        calls: List[str] = []

        def _set_oom_score_adj(value: str) -> str:
            calls.append(value)
            if len(calls) == 2:
                raise PermissionError("restore failed")
            return "0"

        monkeypatch.setattr(fitagrad, "_set_oom_score_adj", _set_oom_score_adj)
        code = "import time\ntime.sleep(60)\n"
        uid = pwd.getpwnam(fitagrad.RUNNER_USER).pw_uid
        start = time.monotonic()
        # Run test.
        with pytest.raises(PermissionError):
            _run(tmp_path, code)
        # Check outputs.
        assert time.monotonic() - start < 10
        assert _get_user_pids(uid) == []

    @_requires_image
    def test14(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Check that a run works in `$FTS_SCRATCH_DIR`, which is then emptied.
        """
        # Prepare inputs.
        scratch_dir = tempfile.mkdtemp(prefix="fts_scratch_", dir="/tmp")
        os.chmod(scratch_dir, 0o755)
        monkeypatch.setenv(fitagrad.SCRATCH_DIR_ENV, scratch_dir)
        code = "print(os.getcwd())\n"
        # Run test.
        try:
            outcome, _ = _run(tmp_path, code)
            left = os.listdir(scratch_dir)
        finally:
            shutil.rmtree(scratch_dir)
        # Check outputs.
        assert outcome.is_success(), outcome.stderr_tail
        assert outcome.stdout_tail.startswith(scratch_dir + "/fts_run_")
        assert left == []

    @_requires_image
    def test15(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the files a run leaves in the shared temp dirs are removed,
        and the files of other users are kept.
        """
        # Prepare inputs.
        kept = tempfile.mkdtemp(prefix="fts_root_", dir="/tmp")
        code = """
for dir_path in ("/tmp", "/var/tmp", "/dev/shm"):
    with open(os.path.join(dir_path, "fts_left.txt"), "w") as file:
        file.write("x")
    os.makedirs(os.path.join(dir_path, "fts_left_dir", "sub"))
    os.symlink("/etc", os.path.join(dir_path, "fts_left_link"))
"""
        names = ["fts_left.txt", "fts_left_dir", "fts_left_link"]
        # Run test.
        try:
            outcome, _ = _run(tmp_path, code)
            left = [
                os.path.join(dir_path, name)
                for dir_path in ("/tmp", "/var/tmp", "/dev/shm")
                for name in names
                if os.path.lexists(os.path.join(dir_path, name))
            ]
            is_kept = os.path.isdir(kept)
        finally:
            shutil.rmtree(kept)
        # Check outputs.
        assert outcome.is_success(), outcome.stderr_tail
        assert left == []
        assert is_kept
        assert os.path.isdir("/etc")


# #############################################################################
# Test_get_run_budget_s
# #############################################################################


class Test_get_run_budget_s:
    """
    Check that `$FTS_RUN_BUDGET_S` can only lower the budget.
    """

    @pytest.mark.parametrize(
        "text,expected",
        [
            (None, 360.0),
            ("100", 100.0),
            ("0.5", 0.5),
            ("1000", 360.0),
            ("", 360.0),
            ("abc", 360.0),
            ("nan", 360.0),
            ("inf", 360.0),
            ("0", 360.0),
            ("-5", 360.0),
        ],
    )
    def test1(
        self,
        monkeypatch: pytest.MonkeyPatch,
        text: object,
        expected: float,
    ) -> None:
        """
        Check the budget for a value of the env var, or none.
        """
        # Prepare inputs.
        if text is None:
            monkeypatch.delenv(fitagrad.RUN_BUDGET_ENV, raising=False)
        else:
            monkeypatch.setenv(fitagrad.RUN_BUDGET_ENV, str(text))
        # Run test.
        actual = fitagrad.get_run_budget_s()
        # Check outputs.
        assert actual == expected


# #############################################################################
# Test_RunBudget
# #############################################################################


class Test_RunBudget:
    """
    Check that the runs of one grade share the budget.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that runs within the budget succeed and count their time.
        """
        # Prepare inputs.
        solution_dir = tmp_path / "solution"
        solution_dir.mkdir()
        (solution_dir / "solve.py").write_text(
            _SOLVE_HEADER + "print('ok')\n", encoding="utf-8"
        )
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        budget = fitagrad.RunBudget(timeout_s=30.0, budget_s=60.0)
        # Run test.
        outcomes = [
            budget.run(
                str(solution_dir),
                str(input_dir),
                str(tmp_path / f"output_{idx}"),
                user=None,
            )
            for idx in range(2)
        ]
        # Check outputs.
        assert [outcome.is_success() for outcome in outcomes] == [True, True]
        assert 0.0 < budget.used_s < 60.0

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a run is not started with less than `MIN_RUN_S` left.
        """
        # Prepare inputs.
        budget = fitagrad.RunBudget(timeout_s=30.0, budget_s=10.0)
        budget.used_s = 9.5
        # Run test.
        outcome = budget.run(
            str(tmp_path / "missing_solution"),
            str(tmp_path / "missing_input"),
            str(tmp_path / "output"),
            user=None,
        )
        # Check outputs.
        assert outcome.timed_out
        assert outcome.returncode == -1
        assert not outcome.is_success()
        assert outcome.stderr_tail == (
            "Not run: the runs of solve.py used the time budget of 10 seconds"
        )
        assert budget.used_s == 9.5
        assert not (tmp_path / "output").exists()

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a run gets only the time left in the budget.
        """
        # Prepare inputs.
        solution_dir = tmp_path / "solution"
        solution_dir.mkdir()
        (solution_dir / "solve.py").write_text(
            _SOLVE_HEADER + "import time\ntime.sleep(60)\n", encoding="utf-8"
        )
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        budget = fitagrad.RunBudget(timeout_s=30.0, budget_s=3.0)
        # Run test.
        outcome = budget.run(
            str(solution_dir),
            str(input_dir),
            str(tmp_path / "output"),
            user=None,
        )
        # Check outputs.
        assert outcome.timed_out
        assert outcome.wall_time_s < 10
        assert 2.0 < budget.used_s < 10.0

    def test4(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        Check that the budget comes from the env var by default.
        """
        # Prepare inputs.
        monkeypatch.setenv(fitagrad.RUN_BUDGET_ENV, "nan")
        # Run test.
        budget = fitagrad.RunBudget()
        # Check outputs.
        assert budget.budget_s == fitagrad.MAX_RUN_BUDGET_S
        assert budget.timeout_s == fitagrad.RUN_TIMEOUT_S

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"budget_s": float("nan")},
            {"budget_s": float("inf")},
            {"budget_s": 0.0},
            {"budget_s": -5.0},
            {"timeout_s": float("nan")},
            {"timeout_s": 0.0},
        ],
    )
    def test5(self, kwargs: dict) -> None:
        """
        Check that an explicit value that is not a finite positive number fails.
        """
        # Run test and check outputs.
        with pytest.raises(ValueError, match="is not a finite positive number"):
            fitagrad.RunBudget(**kwargs)

    def test6(self) -> None:
        """
        Check that an explicit budget can only lower the maximum.
        """
        # Run test.
        budget = fitagrad.RunBudget(budget_s=1000.0)
        # Check outputs.
        assert budget.budget_s == fitagrad.MAX_RUN_BUDGET_S

    def test7(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a run counts its time even when `run_submission()` raises.
        """
        # Prepare inputs: an unknown user makes `run_submission()` raise.
        solution_dir = tmp_path / "solution"
        solution_dir.mkdir()
        (solution_dir / "solve.py").write_text("print('ok')\n", encoding="utf-8")
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        budget = fitagrad.RunBudget(timeout_s=30.0, budget_s=60.0)
        # Run test.
        with pytest.raises(LookupError):
            budget.run(
                str(solution_dir),
                str(input_dir),
                str(tmp_path / "output"),
                user="fts_no_such_user",
            )
        # Check outputs.
        assert budget.used_s > 0.0


# #############################################################################
# Test_is_close
# #############################################################################


class Test_is_close:
    """
    Check that the tolerance is relative to the expected value.
    """

    def test1(self) -> None:
        """
        Check the asymmetry of the test.
        """
        assert not fitagrad.is_close(11.05, 10.0, 0.1, 0.0)
        assert fitagrad.is_close(10.0, 11.05, 0.1, 0.0)

    def test2(self) -> None:
        """
        Check that `atol` covers an expected value of 0.
        """
        assert fitagrad.is_close(1e-13, 0.0, 1e-9, 1e-12)
        assert not fitagrad.is_close(1e-11, 0.0, 1e-9, 1e-12)


# #############################################################################
# Test_compare_frames
# #############################################################################


_COLUMNS = {"date": "date", "ret": "float", "n": "int", "side": "str"}

_TOLERANCES = {"ret": {"rtol": 1e-6, "atol": 0.0}}


def _make_frame(rows: List[List[str]]) -> pd.DataFrame:
    """
    Build a text frame with the columns of `_COLUMNS`.
    """
    df = pd.DataFrame(rows, columns=list(_COLUMNS), dtype=str)
    return df


class Test_compare_frames:
    """
    Check the comparison of CSV outputs.
    """

    def test1(self) -> None:
        """
        Check that values within the tolerance and equal empty fields match.
        """
        # Prepare inputs.
        expected = _make_frame(
            [["2026-01-05", "", "3", "buy"], ["2026-01-06", "0.1", "-2", "sell"]]
        )
        actual = _make_frame(
            [
                ["2026-01-05", "", "3", "buy"],
                ["2026-01-06", "0.10000001", "-2", "sell"],
            ]
        )
        # Run test.
        mismatches = fitagrad.compare_frames(
            "a.csv", actual, expected, _COLUMNS, _TOLERANCES
        )
        # Check outputs.
        assert mismatches == []

    def test2(self) -> None:
        """
        Check each kind of cell mismatch.
        """
        # Prepare inputs.
        expected = _make_frame(
            [
                ["2026-01-05", "0.1", "3", "buy"],
                ["2026-01-06", "0.2", "3", "buy"],
                ["2026-01-07", "0.3", "3", "buy"],
            ]
        )
        actual = _make_frame(
            [
                ["2026-01-08", "0.11", "3.0", "buy"],
                ["2026-01-06", "", "x", "BUY"],
                ["2026-01-07", "nan", "3", "buy"],
            ]
        )
        # Prepare outputs.
        expected_mismatches = [
            fitagrad.Mismatch(
                "a.csv", "value", "date", 0, "2026-01-08", "2026-01-05"
            ),
            fitagrad.Mismatch("a.csv", "value", "ret", 0, "0.11", "0.1"),
            fitagrad.Mismatch("a.csv", "empty", "ret", 1, "", "0.2"),
            fitagrad.Mismatch("a.csv", "parse", "ret", 2, "nan", "0.3"),
            fitagrad.Mismatch("a.csv", "value", "n", 0, "3.0", "3"),
            fitagrad.Mismatch("a.csv", "value", "n", 1, "x", "3"),
            fitagrad.Mismatch("a.csv", "value", "side", 1, "BUY", "buy"),
        ]
        # Run test.
        mismatches = fitagrad.compare_frames(
            "a.csv", actual, expected, _COLUMNS, _TOLERANCES
        )
        # Check outputs.
        assert mismatches == expected_mismatches

    def test3(self) -> None:
        """
        Check that other columns or another row count give one mismatch.
        """
        # Prepare inputs.
        expected = _make_frame([["2026-01-05", "0.1", "3", "buy"]])
        reordered = expected[["ret", "date", "n", "side"]]
        longer = pd.concat([expected, expected], ignore_index=True)
        # Run test.
        by_columns = fitagrad.compare_frames(
            "a.csv", reordered, expected, _COLUMNS, _TOLERANCES
        )
        by_rows = fitagrad.compare_frames(
            "a.csv", longer, expected, _COLUMNS, _TOLERANCES
        )
        # Check outputs.
        assert [m.kind for m in by_columns] == ["columns"]
        assert by_rows == [fitagrad.Mismatch("a.csv", "rows", "", -1, "2", "1")]


# #############################################################################
# Test_compare_json
# #############################################################################


_JSON_COLUMNS = {
    "sharpe": "float",
    "n_trades": "int",
    "name": "str",
    "beta": "float",
}

_JSON_TOLERANCES = {
    "sharpe": {"rtol": 1e-6, "atol": 0.0},
    "beta": {"rtol": 1e-6, "atol": 0.0},
}


class Test_compare_json:
    """
    Check the comparison of JSON outputs.
    """

    def test1(self) -> None:
        """
        Check that values within the tolerance and equal nulls match.
        """
        # Prepare inputs.
        expected = {"sharpe": 1.5, "n_trades": 3, "name": "ma", "beta": None}
        actual = {"sharpe": 1.5000001, "n_trades": 3, "name": "ma", "beta": None}
        # Run test.
        mismatches = fitagrad.compare_json(
            "m.json", actual, expected, _JSON_COLUMNS, _JSON_TOLERANCES
        )
        # Check outputs.
        assert mismatches == []

    def test2(self) -> None:
        """
        Check missing keys and a top level that is not an object.
        """
        # Prepare inputs.
        expected = {"sharpe": 1.5, "n_trades": 3, "name": "ma", "beta": None}
        # Prepare outputs.
        keys = str(sorted(_JSON_COLUMNS))
        # Run test.
        by_keys = fitagrad.compare_json(
            "m.json", {"sharpe": 1.5}, expected, _JSON_COLUMNS, _JSON_TOLERANCES
        )
        by_type = fitagrad.compare_json(
            "m.json", [1.5], expected, _JSON_COLUMNS, _JSON_TOLERANCES
        )
        # Check outputs.
        assert by_keys == [
            fitagrad.Mismatch("m.json", "keys", "", -1, "['sharpe']", keys)
        ]
        assert by_type == [
            fitagrad.Mismatch("m.json", "keys", "", -1, "list", keys)
        ]

    def test3(self) -> None:
        """
        Check that a bool, a float for an int, a null, and a far value differ.
        """
        # Prepare inputs.
        expected = {"sharpe": 1.5, "n_trades": 3, "name": "ma", "beta": 0.5}
        actual = {"sharpe": True, "n_trades": 3.0, "name": "ma", "beta": None}
        # Prepare outputs.
        expected_mismatches = [
            fitagrad.Mismatch("m.json", "value", "sharpe", -1, "true", "1.5"),
            fitagrad.Mismatch("m.json", "value", "n_trades", -1, "3.0", "3"),
            fitagrad.Mismatch("m.json", "value", "beta", -1, "null", "0.5"),
        ]
        # Run test.
        mismatches = fitagrad.compare_json(
            "m.json", actual, expected, _JSON_COLUMNS, _JSON_TOLERANCES
        )
        # Check outputs.
        assert mismatches == expected_mismatches


# #############################################################################
# Test_compare_outputs
# #############################################################################


class Test_compare_outputs:
    """
    Check the comparison of output dirs against a contract.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check a matching file, a missing file, and an output link.
        """
        # Prepare inputs.
        contract = {
            "outputs": [
                {"file": "r.csv", "columns": {"date": "date", "ret": "float"}},
                {"file": "m.json", "columns": {"sharpe": "float"}},
                {"file": "s.csv", "columns": {"date": "date"}},
            ]
        }
        tolerances = {
            "files": {
                "r.csv": {"ret": {"rtol": 1e-6, "atol": 0.0}},
                "m.json": {"sharpe": {"rtol": 1e-6, "atol": 0.0}},
            }
        }
        expected_dir = tmp_path / "expected"
        actual_dir = tmp_path / "actual"
        for root in (expected_dir, actual_dir):
            root.mkdir()
            (root / "r.csv").write_text(
                "date,ret\n2026-01-05,\n2026-01-06,0.1\n"
            )
        (expected_dir / "m.json").write_text('{"sharpe": 1.5}')
        (expected_dir / "s.csv").write_text("date\n2026-01-05\n")
        (actual_dir / "s.csv").symlink_to(expected_dir / "s.csv")
        # Prepare outputs.
        expected_mismatches = [
            fitagrad.Mismatch("m.json", "missing", "", -1, "", ""),
            fitagrad.Mismatch("s.csv", "missing", "", -1, "", ""),
        ]
        # Run test.
        mismatches = fitagrad.compare_outputs(
            str(actual_dir), str(expected_dir), contract, tolerances
        )
        # Check outputs.
        assert mismatches == expected_mismatches


# #############################################################################
# Test_perturb_after
# #############################################################################


class Test_perturb_after:
    """
    Check the look-ahead perturbation of the inputs.
    """

    def test1(self) -> None:
        """
        Check that only the values after the cut move, within their column.
        """
        # Prepare inputs.
        dates = [f"2026-01-{day:02d}" for day in range(5, 17)]
        close = [100.0 + i for i in range(12)]
        close[8] = np.nan
        prices = pd.DataFrame(
            {
                "date": dates,
                "close": close,
                "signal": [1, 0, -1] * 4,
                "side": ["a"] * 12,
            }
        )
        params = pd.DataFrame({"window": [5]})
        frames = {"prices.csv": prices, "params.csv": params}
        # Run test.
        actual = fitagrad.perturb_after(
            frames, "2026-01-07", np.random.default_rng(0)
        )
        again = fitagrad.perturb_after(
            frames, "2026-01-07", np.random.default_rng(0)
        )
        # Check outputs.
        out = actual["prices.csv"]
        pd.testing.assert_frame_equal(out.iloc[:3], prices.iloc[:3])
        assert out["close"].isna().tolist() == prices["close"].isna().tolist()
        assert (
            out["close"].iloc[3:].tolist() != prices["close"].iloc[3:].tolist()
        )
        assert sorted(out["close"].dropna()) == sorted(prices["close"].dropna())
        assert sorted(out["signal"]) == sorted(prices["signal"])
        assert out["signal"].dtype == prices["signal"].dtype
        assert out["side"].tolist() == prices["side"].tolist()
        pd.testing.assert_frame_equal(actual["params.csv"], params)
        pd.testing.assert_frame_equal(out, again["prices.csv"])
        # The inputs do not change.
        assert prices["close"].iloc[3] == 103.0


# #############################################################################
# Test_write_reward
# #############################################################################


def _write_junit(path: pathlib.Path, cases: List[Tuple[str, str]]) -> None:
    """
    Write a pytest JUnit file with one test per `(group, outcome)`.

    :param cases: group (`""` for none) and outcome (`passed`, `failure`,
        `error`, or `skipped`)
    """
    lines = ['<?xml version="1.0" encoding="utf-8"?>', "<testsuites><testsuite>"]
    for i, (group, outcome) in enumerate(cases):
        lines.append(f'<testcase classname="test_outputs" name="test{i}">')
        if group:
            lines.append(
                "<properties>"
                f'<property name="group" value="{group}"/>'
                f'<property name="tag" value="{group}.tag{i}"/>'
                "</properties>"
            )
        if outcome != "passed":
            lines.append(f'<{outcome} message="{outcome} {i}"/>')
        lines.append("</testcase>")
    lines.append("</testsuite></testsuites>")
    path.write_text("\n".join(lines), encoding="utf-8")


class Test_write_reward:
    """
    Check the reward and the per-group results.
    """

    def _write(
        self, tmp_path: pathlib.Path, cases: List[Tuple[str, str]]
    ) -> Tuple[int, dict, list]:
        junit = tmp_path / "junit.xml"
        _write_junit(junit, cases)
        reward_path = tmp_path / "reward.json"
        results_path = tmp_path / "test_results.json"
        reward = fitagrad.write_reward(
            str(junit), str(reward_path), str(results_path)
        )
        rewards = json.loads(reward_path.read_text())
        results = json.loads(results_path.read_text())
        return reward, rewards, results

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that all the groups passing give 1.
        """
        # Prepare inputs.
        cases = [(group, "passed") for group in fitagrad.GROUPS]
        # Prepare outputs.
        expected = {
            "reward": 1,
            "t1": 1,
            "t2": 1,
            "t3": 1,
            "t4": 1,
            "t5": 1,
            "t6": 1,
        }
        # Run test.
        reward, rewards, results = self._write(tmp_path, cases)
        # Check outputs.
        assert reward == 1
        assert rewards == expected
        assert results[0] == {
            "name": "test_outputs::test0",
            "group": "T1",
            "tag": "T1.tag0",
            "outcome": "passed",
            "message": "",
        }

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a failure gives 0 to the reward and to its group only.
        """
        # Prepare inputs.
        cases = [("T1", "passed"), ("T2", "passed"), ("T2", "failure")]
        # Run test.
        reward, rewards, results = self._write(tmp_path, cases)
        # Check outputs.
        assert reward == 0
        assert rewards == {"reward": 0, "t1": 1, "t2": 0}
        assert results[2]["outcome"] == "failed"
        assert results[2]["message"] == "failure 2"

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a skip, an error, or a test without a group gives 0.
        """
        # Run test.
        by_skip, _, skip_results = self._write(tmp_path, [("T1", "skipped")])
        by_error, _, error_results = self._write(tmp_path, [("T1", "error")])
        by_group, _, _ = self._write(
            tmp_path, [("T1", "passed"), ("", "passed")]
        )
        # Check outputs.
        assert (by_skip, by_error, by_group) == (0, 0, 0)
        assert skip_results[0]["outcome"] == "skipped"
        assert error_results[0]["outcome"] == "error"

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a file without tests gives 0.
        """
        # Run test.
        reward, rewards, results = self._write(tmp_path, [])
        # Check outputs.
        assert reward == 0
        assert rewards == {"reward": 0}
        assert results == []

    def test5(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a missing group gives 0, even if every test passed.
        """
        # Prepare inputs.
        cases = [(group, "passed") for group in fitagrad.GROUPS[:-1]]
        # Run test.
        reward, rewards, _ = self._write(tmp_path, cases)
        # Check outputs.
        assert reward == 0
        assert rewards == {
            "reward": 0,
            "t1": 1,
            "t2": 1,
            "t3": 1,
            "t4": 1,
            "t5": 1,
        }

    @pytest.mark.parametrize("junit_text", [None, "", "<testsuites><testsuite>"])
    def test6(self, tmp_path: pathlib.Path, junit_text: object) -> None:
        """
        Check that a missing, empty, or broken JUnit file gives 0 and
        `grader_error`.
        """
        # Prepare inputs.
        junit = tmp_path / "junit.xml"
        if junit_text is not None:
            junit.write_text(str(junit_text), encoding="utf-8")
        reward_path = tmp_path / "reward.json"
        results_path = tmp_path / "test_results.json"
        # Run test.
        reward = fitagrad.write_reward(
            str(junit), str(reward_path), str(results_path)
        )
        # Check outputs.
        assert reward == 0
        assert json.loads(reward_path.read_text()) == {
            "grader_error": 1,
            "reward": 0,
        }
        assert json.loads(results_path.read_text()) == []


# #############################################################################
# Test_main
# #############################################################################


class Test_main:
    """
    Check the command line of the verifier helpers.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check `write_reward`.
        """
        # Prepare inputs.
        junit = tmp_path / "junit.xml"
        _write_junit(junit, [(group, "passed") for group in fitagrad.GROUPS])
        args = [
            "write_reward",
            "--junit_xml",
            str(junit),
            "--reward_path",
            str(tmp_path / "reward.json"),
            "--results_path",
            str(tmp_path / "test_results.json"),
        ]
        # Run test.
        result = fitatoca.run_executable("fin_ts_agents_grading.py", args)
        # Check outputs.
        assert result.returncode == 0, result.stderr
        assert result.stdout == "reward=1\n"

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check `copy_artifacts`.
        """
        # Prepare inputs.
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("abc")
        args = [
            "copy_artifacts",
            "--src_dir",
            str(src),
            "--dst_dir",
            str(tmp_path / "dst"),
        ]
        # Run test.
        result = fitatoca.run_executable("fin_ts_agents_grading.py", args)
        # Check outputs.
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {
            "copied": ["a.txt"],
            "dropped": [],
            "total_bytes": 3,
            "too_large": False,
            "n_entries": 1,
        }

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `copy_artifacts --max_bytes` fails a copy over the cap.
        """
        # Prepare inputs.
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("abc")
        args = [
            "copy_artifacts",
            "--src_dir",
            str(src),
            "--dst_dir",
            str(tmp_path / "dst"),
            "--max_bytes",
            "2",
        ]
        # Run test.
        result = fitatoca.run_executable("fin_ts_agents_grading.py", args)
        # Check outputs.
        assert result.returncode == 1, result.stderr
        assert json.loads(result.stdout)["too_large"] is True

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `copy_artifacts --max_entries` fails a copy over the cap.
        """
        # Prepare inputs.
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("abc")
        (src / "b.txt").write_text("abc")
        args = [
            "copy_artifacts",
            "--src_dir",
            str(src),
            "--dst_dir",
            str(tmp_path / "dst"),
            "--max_entries",
            "1",
        ]
        # Run test.
        result = fitatoca.run_executable("fin_ts_agents_grading.py", args)
        # Check outputs.
        assert result.returncode == 1, result.stderr
        report = json.loads(result.stdout)
        assert report["too_large"] is True
        assert report["n_entries"] == 2
