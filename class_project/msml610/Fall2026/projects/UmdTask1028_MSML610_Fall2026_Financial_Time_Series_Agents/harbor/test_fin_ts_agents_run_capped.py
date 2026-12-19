"""
Test the launcher `fin_ts_agents_run_capped.py` without Harbor, `hdiutil`, or
Docker.

Fake executables replace the Harbor wrapper, `hdiutil`, and `docker`: they log
their arguments next to themselves, and a mode file next to each sets what it
does, e.g., a job that ends well, a failed job, or an interrupt.

Import as:

import test_fin_ts_agents_run_capped as tfarcap
"""

import json
import logging
import os
import pathlib
import stat
import subprocess
import sys
import textwrap
from typing import Any, Dict, List, Tuple

import fin_ts_agents_run_capped as fitarca
import pytest

_LOG = logging.getLogger(__name__)

_HARBOR_DIR = os.path.dirname(os.path.abspath(__file__))

# Fake `hdiutil`: `create` makes the image file, `attach` checks the mount dir,
# and `detach` fails as many times as `detach_failures` says, then empties the
# mount dir, as an unmount does.
_FAKE_HDIUTIL = r"""#!/bin/bash
dir=$(dirname "$0")
echo "$*" >> "$dir/hdiutil.log"
last=${!#}
case "$1" in
    create) touch "$last" ;;
    attach)
        mnt=""
        shift
        while [ $# -gt 1 ]; do
            if [ "$1" = "-mountpoint" ]; then
                mnt=$2
            fi
            shift
        done
        if [ ! -d "$mnt" ] || [ ! -f "$1" ]; then
            exit 1
        fi
        ;;
    detach)
        n=$(cat "$dir/detach_failures" 2>/dev/null || echo 0)
        if [ "$n" -gt 0 ]; then
            echo $((n - 1)) > "$dir/detach_failures"
            exit 1
        fi
        find "$last" -mindepth 1 -delete
        ;;
    *) exit 2 ;;
esac
"""

# Fake `docker`: prints the `df -Pk /` of the Docker VM, or fails.
_FAKE_DOCKER = r"""#!/bin/bash
dir=$(dirname "$0")
echo "$*" >> "$dir/docker.log"
free_kb=$(cat "$dir/vm_free_kb" 2>/dev/null || echo 900000000)
if [ "$free_kb" = "fail" ]; then
    echo "Cannot connect to the Docker daemon" >&2
    exit 1
fi
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "overlay 950000000 50000000 $free_kb 6% /"
"""

# Fake Harbor wrapper: writes a job dir under `--jobs-dir`, as the mode says.
_FAKE_WRAPPER = r"""#!/usr/bin/env python3
import json, os, signal, sys, time

dir_path = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(dir_path, "wrapper.log"), "a") as file:
    file.write(json.dumps(sys.argv[1:]) + "\n")
with open(os.path.join(dir_path, "wrapper_mode")) as file:
    mode = file.read().strip()
args = sys.argv[1:]
job_dir = os.path.join(
    args[args.index("--jobs-dir") + 1], args[args.index("--job-name") + 1]
)
trial_dir = os.path.join(job_dir, "trial__abc")
os.makedirs(os.path.join(trial_dir, "artifacts", "app", "output"))
status = "failed" if mode == "fail" else "ok"
manifest = [
    {"source": "/app/solution", "status": "ok"},
    {"source": "/app/output", "status": status},
]
with open(os.path.join(trial_dir, "artifacts", "manifest.json"), "w") as file:
    json.dump(manifest, file)
output_dir = os.path.join(trial_dir, "artifacts", "app", "output")
with open(os.path.join(output_dir, "returns.csv"), "w") as file:
    file.write("date,simple_return\n")
os.symlink("/etc/passwd", os.path.join(output_dir, "link"))
os.mkfifo(os.path.join(output_dir, "fifo"))
if mode == "term":
    signal.signal(signal.SIGINT, lambda signum, frame: sys.exit(130))
    os.kill(os.getppid(), signal.SIGTERM)
    time.sleep(30)
    sys.exit(3)
if mode == "crash":
    os.remove(os.path.join(trial_dir, "artifacts", "manifest.json"))
    sys.exit(1)
with open(os.path.join(trial_dir, "result.json"), "w") as file:
    json.dump({"trial_name": "trial__abc"}, file)
finished_at = None if mode == "fail" else "2026-12-05T10:00:00Z"
with open(os.path.join(job_dir, "result.json"), "w") as file:
    json.dump({"finished_at": finished_at}, file)
sys.exit(1 if mode == "fail" else 0)
"""


def _write_executable(path: pathlib.Path, text: str) -> str:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    return str(path)


def _make_fakes(
    tmp_path: pathlib.Path, mode: str, **settings: str
) -> fitarca.Commands:
    """
    Write the fake executables in `<tmp_path>/bin/`.

    :param mode: what the fake wrapper does: `ok`, `fail`, `crash`, or `term`
    :param settings: file name -> content of the other settings of the fakes,
        e.g., `detach_failures="2"` or `vm_free_kb="fail"`
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "wrapper_mode").write_text(mode)
    for name, text in settings.items():
        (bin_dir / name).write_text(text)
    commands = fitarca.Commands(
        wrapper=_write_executable(bin_dir / "wrapper", _FAKE_WRAPPER),
        hdiutil=_write_executable(bin_dir / "hdiutil", _FAKE_HDIUTIL),
        docker=_write_executable(bin_dir / "docker", _FAKE_DOCKER),
    )
    return commands


def _read_log(tmp_path: pathlib.Path, name: str) -> List[str]:
    path = tmp_path / "bin" / f"{name}.log"
    lines = path.read_text().splitlines() if path.exists() else []
    return lines


def _run(
    tmp_path: pathlib.Path,
    mode: str,
    *,
    min_host_free_mb: int = 1,
    **settings: str,
) -> Tuple[Dict[str, Any], pathlib.Path]:
    """
    Run the launcher with the fakes on a toy job.

    :return: the record and the work dir
    """
    commands = _make_fakes(tmp_path, mode, **settings)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    record = fitarca.run_capped(
        "toy.capped",
        str(tmp_path / "jobs"),
        ["run", "-p", "task", "-a", "oracle", "-n", "1"],
        image_mb=64,
        min_host_free_mb=min_host_free_mb,
        min_vm_free_mb=1,
        work_dir=str(work_dir),
        commands=commands,
    )
    return record, work_dir


# #############################################################################
# Test_checks
# #############################################################################


class Test_checks:
    def test1(self) -> None:
        """
        Check the arguments of Harbor that the launcher accepts and refuses.
        """
        fitarca.check_harbor_args(["run", "-p", "tasks/fts-01a", "-n", "1"])
        fitarca.check_harbor_args(["run", "--override-cpus", "2"])
        for args in (
            [],
            ["jobs", "start"],
            ["run", "--jobs-dir", "x"],
            ["run", "--jobs-dir=x"],
            ["run", "-o", "x"],
            ["run", "-ox"],
            ["run", "--job-name", "y"],
            ["run", "--job-name=y"],
        ):
            with pytest.raises(ValueError):
                fitarca.check_harbor_args(args)

    def test2(self) -> None:
        """
        Check that a job name is a single path component.
        """
        fitarca.check_job_name("toy.r5.sparse_capped")
        for name in ("", "../x", "a/b", ".hidden", "a b", "x\n"):
            with pytest.raises(ValueError):
                fitarca.check_job_name(name)

    def test3(self) -> None:
        """
        Check that the free space of the VM is read from the image of the tasks.
        """
        assert fitarca.get_vm_image() == "fin_ts_agents_bench:0.1.0"


# #############################################################################
# Test_run_capped
# #############################################################################


class Test_run_capped:
    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check a job that ends well: copied back without the FIFO, the link kept
        as a link, no label, and the image detached and deleted.
        """
        # Run test.
        record, work_dir = _run(tmp_path, "ok")
        # Check outputs.
        assert record["harbor_rc"] == 0
        assert record["label"] is None
        assert record["label_reasons"] == []
        assert record["errors"] == []
        assert record["is_copied_back"]
        assert record["is_image_deleted"]
        assert record["image"]["size_bytes"] == 64 * 1024**2
        assert record["detach_attempts"] == ["detach rc=0"]
        assert record["failed_artifacts"] == []
        assert not record["is_finished_at_null"]
        output_rel = os.path.join("trial__abc", "artifacts", "app", "output")
        assert record["skipped_special_files"] == [
            os.path.join(output_rel, "fifo")
        ]
        job_dir = tmp_path / "jobs" / "toy.capped"
        output_dir = job_dir / output_rel
        assert os.readlink(output_dir / "link") == "/etc/passwd"
        assert not os.path.lexists(output_dir / "fifo")
        assert (output_dir / "returns.csv").is_file()
        saved = json.loads(
            (tmp_path / "jobs" / "toy.capped.capped.json").read_text()
        )
        assert saved == record
        # The temp dir of the image is gone.
        assert os.listdir(work_dir) == []
        # Harbor ran on the image, through the wrapper.
        (wrapper_args,) = [
            json.loads(line) for line in _read_log(tmp_path, "wrapper")
        ]
        assert wrapper_args[:7] == [
            "run",
            "-p",
            "task",
            "-a",
            "oracle",
            "-n",
            "1",
        ]
        assert wrapper_args[7] == "--jobs-dir"
        assert wrapper_args[8].endswith(os.path.join("", "mnt"))
        assert wrapper_args[9:] == ["--job-name", "toy.capped"]
        commands = [line.split()[0] for line in _read_log(tmp_path, "hdiutil")]
        assert commands == ["create", "attach", "detach"]

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a failed job gets the review label with every reason, and is
        cleaned up.
        """
        # Run test.
        record, work_dir = _run(tmp_path, "fail")
        # Check outputs.
        assert record["harbor_rc"] == 1
        assert record["label"] == fitarca.REVIEW_LABEL
        assert record["label_reasons"] == [
            "harbor_rc=1",
            "failed artifact trial__abc:/app/output",
            "finished_at is null",
        ]
        assert record["is_copied_back"]
        assert record["is_image_deleted"]
        assert os.listdir(work_dir) == []

    def test7(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a crash of Harbor before it writes the files of the trial,
        as on a full image, gets the review label.
        """
        # Run test.
        record, work_dir = _run(tmp_path, "crash")
        # Check outputs.
        assert record["label"] == fitarca.REVIEW_LABEL
        assert record["label_reasons"] == [
            "harbor_rc=1",
            "finished_at is null",
            "missing trial__abc/result.json",
            "missing trial__abc/artifacts/manifest.json",
        ]
        assert record["is_image_deleted"]
        assert os.listdir(work_dir) == []

    def test3(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Check that a failed detach is retried with `-force`.
        """
        monkeypatch.setattr(fitarca, "_DETACH_WAIT_S", 0.0)
        # Run test.
        record, work_dir = _run(tmp_path, "ok", detach_failures="2")
        # Check outputs.
        assert record["detach_attempts"] == [
            "detach rc=1",
            "detach -force rc=1",
            "detach -force rc=0",
        ]
        assert record["is_image_deleted"]
        assert record["label"] is None
        assert os.listdir(work_dir) == []

    def test4(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Check that an image that stays attached is not deleted, and that the
        record says so.
        """
        monkeypatch.setattr(fitarca, "_DETACH_WAIT_S", 0.0)
        # Run test.
        record, work_dir = _run(tmp_path, "ok", detach_failures="5")
        # Check outputs.
        detaches = [
            line for line in _read_log(tmp_path, "hdiutil") if "detach" in line
        ]
        assert len(detaches) == 3
        assert any("Cannot detach" in error for error in record["errors"])
        assert not record["is_image_deleted"]
        (temp_dir,) = os.listdir(work_dir)
        assert os.path.isfile(work_dir / temp_dir / "jobs.sparseimage")

    @pytest.mark.parametrize(
        "vm_free_kb, min_host_free_mb, match",
        [
            ("1000", 1, "Docker VM free"),
            ("fail", 1, "Cannot read the free space"),
            ("900000000", 10**12, "Host free"),
        ],
    )
    def test5(
        self,
        tmp_path: pathlib.Path,
        vm_free_kb: str,
        min_host_free_mb: int,
        match: str,
    ) -> None:
        """
        Check that low or unknown free space stops the launcher before it
        creates anything.
        """
        # Run test.
        with pytest.raises(RuntimeError, match=match):
            _run(
                tmp_path,
                "ok",
                min_host_free_mb=min_host_free_mb,
                vm_free_kb=vm_free_kb,
            )
        # Check outputs.
        assert os.listdir(tmp_path / "work") == []
        assert os.listdir(tmp_path / "jobs") == []
        assert _read_log(tmp_path, "hdiutil") == []
        assert _read_log(tmp_path, "wrapper") == []

    def test6(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an existing job dir or record is never overwritten.
        """
        commands = _make_fakes(tmp_path, "ok")
        for name in ("toy.capped", "toy.capped.capped.json"):
            jobs_dir = tmp_path / f"jobs_{len(name)}"
            jobs_dir.mkdir()
            (jobs_dir / name).write_text("kept")
            with pytest.raises(ValueError, match="exists"):
                fitarca.run_capped(
                    "toy.capped",
                    str(jobs_dir),
                    ["run", "-p", "task"],
                    image_mb=64,
                    min_host_free_mb=1,
                    min_vm_free_mb=1,
                    work_dir=str(tmp_path),
                    commands=commands,
                )
            assert (jobs_dir / name).read_text() == "kept"
        assert _read_log(tmp_path, "hdiutil") == []


# #############################################################################
# Test_main
# #############################################################################


_DRIVER = """
import sys
sys.path.insert(0, {harbor_dir!r})
import fin_ts_agents_run_capped as fitarca
commands = fitarca.Commands(wrapper={wrapper!r}, hdiutil={hdiutil!r},
    docker={docker!r})
sys.argv = ["fin_ts_agents_run_capped.py"] + {argv!r}
sys.exit(fitarca._main(fitarca._parse(), commands))
"""


def _run_main(
    tmp_path: pathlib.Path, mode: str, argv: List[str], **settings: str
) -> subprocess.CompletedProcess:
    """
    Run `_main()` of the launcher in a child process, with the fakes.
    """
    commands = _make_fakes(tmp_path, mode, **settings)
    driver = tmp_path / "driver.py"
    driver.write_text(
        textwrap.dedent(
            _DRIVER.format(
                harbor_dir=_HARBOR_DIR,
                wrapper=commands.wrapper,
                hdiutil=commands.hdiutil,
                docker=commands.docker,
                argv=argv,
            )
        )
    )
    result = subprocess.run(
        [sys.executable, str(driver)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    _LOG.debug("stdout=%s stderr=%s", result.stdout, result.stderr)
    return result


class Test_main:
    def _get_argv(self, tmp_path: pathlib.Path) -> List[str]:
        (tmp_path / "work").mkdir()
        argv = [
            "--jobs_dir",
            str(tmp_path / "jobs"),
            "--job_name",
            "toy.capped",
            "--image_mb",
            "64",
            "--min_host_free_mb",
            "1",
            "--min_vm_free_mb",
            "1",
            "--work_dir",
            str(tmp_path / "work"),
            "--",
            "run",
            "-p",
            "task",
        ]
        return argv

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the exit code is the one of Harbor.
        """
        for mode, expected in (("ok", 0), ("fail", 1)):
            root = tmp_path / mode
            root.mkdir()
            # Run test.
            result = _run_main(root, mode, self._get_argv(root))
            # Check outputs.
            assert result.returncode == expected, result.stderr
            assert "job=toy.capped" in result.stdout

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `SIGTERM` stops Harbor, labels the job, and cleans up.
        """
        # Run test.
        result = _run_main(tmp_path, "term", self._get_argv(tmp_path))
        # Check outputs.
        assert result.returncode == 130, result.stderr
        record = json.loads(
            (tmp_path / "jobs" / "toy.capped.capped.json").read_text()
        )
        assert record["is_interrupted"]
        assert record["label"] == fitarca.REVIEW_LABEL
        assert "interrupted" in record["label_reasons"]
        assert record["is_image_deleted"]
        assert os.listdir(tmp_path / "work") == []
        commands = [line.split()[0] for line in _read_log(tmp_path, "hdiutil")]
        assert commands == ["create", "attach", "detach"]

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check the exit codes of invalid arguments and of low free space.
        """
        for name, expected in (("args", 2), ("space", 3)):
            root = tmp_path / name
            root.mkdir()
            argv = self._get_argv(root)
            if name == "args":
                argv = argv[: argv.index("--")] + ["--", "run", "-o", "x"]
            # Run test.
            result = _run_main(root, "ok", argv, vm_free_kb="10")
            # Check outputs.
            assert result.returncode == expected, result.stderr
            assert _read_log(root, "hdiutil") == []
            assert _read_log(root, "wrapper") == []
