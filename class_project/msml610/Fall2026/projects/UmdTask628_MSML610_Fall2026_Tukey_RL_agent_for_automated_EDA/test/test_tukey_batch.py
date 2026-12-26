"""
Test the job dispatcher: it waits for every job and propagates failures.

Import as:

import test.test_tukey_batch as ttetubat
"""

import json
import logging
import os
import subprocess
import sys
import unittest.mock as umock

import helpers.hunit_test as hunitest
import tukey_batch as tbatch

_LOG = logging.getLogger(__name__)

# A stand-in for `run_job.sh <run_id> "<command>"`: it records the command's
# exit code in `runs/<run_id>/provenance.json` (unless the command is
# "norecord") and exits with it.
_FAKE_RUNNER = """#!/bin/bash
RUN_ID=$1
CMD=$2
sleep 0.2
if [[ "$CMD" == "norecord" ]]; then exit 0; fi
bash -c "$CMD"
RC=$?
mkdir -p runs/$RUN_ID
echo "{\\"exit_code\\": $RC}" > runs/$RUN_ID/provenance.json
exit $RC
"""


def _project(root: str) -> str:
    runner = os.path.join(root, "fake_runner.sh")
    with open(runner, "w") as file:
        file.write(_FAKE_RUNNER)
    os.chmod(runner, 0o755)
    return runner


class Test_run_batch(hunitest.TestCase):
    """
    Every job is waited for; any failure fails the batch.
    """

    def test1(self) -> None:
        """
        Successes, a failing job and a job without a record.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        runner = _project(root)
        jobs = [
            {"run_id": "a", "command": "exit 0"},
            {"run_id": "b", "command": "exit 3"},
            {"run_id": "c", "command": "exit 0"},
            {"run_id": "d", "command": "norecord"},
        ]
        # Run test and check outputs.
        summary = tbatch.run_batch(root, jobs, 2, runner=runner)
        outcomes = {j["run_id"]: j["ok"] for j in summary["jobs"]}
        self.assertEqual(
            outcomes, {"a": True, "b": False, "c": True, "d": False}
        )
        self.assertEqual(summary["jobs"][1]["recorded_exit_code"], 3)
        self.assertIsNone(summary["jobs"][3]["recorded_exit_code"])
        self.assertFalse(summary["all_ok"])
        with self.assertRaises(AssertionError):
            tbatch.run_batch(root, jobs + [jobs[0]], 2, runner=runner)

    def test2(self) -> None:
        """
        The command line exits 1 when a job fails and 0 when all succeed.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        runner = _project(root)
        script = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "tukey_batch.py",
        )
        # Run test and check outputs.
        for code, expected in ((0, 0), (5, 1)):
            jobs_path = os.path.join(root, f"jobs{code}.json")
            with open(jobs_path, "w") as file:
                json.dump(
                    [
                        {"run_id": f"x{code}", "command": "exit 0"},
                        {"run_id": f"y{code}", "command": f"exit {code}"},
                    ],
                    file,
                )
            process = subprocess.run(
                [sys.executable, script, "--jobs", jobs_path]
                + ["--parallel", "2", "--runner", runner]
                + ["--project_dir", root, "--out", jobs_path + ".out"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(process.returncode, expected, process.stdout)

    def test3(self) -> None:
        """
        An empty job list is refused: it would report that all jobs succeeded.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        runner = _project(root)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            tbatch.run_batch(root, [], 2, runner=runner)

    def test4(self) -> None:
        """
        A job whose thread raises counts as failed; the other jobs still run.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        runner = _project(root)
        # The log of run id "no_dir/b" would go to a folder that does not
        # exist, so its thread raises before the job starts.
        jobs = [
            {"run_id": "a", "command": "exit 0"},
            {"run_id": "no_dir/b", "command": "exit 0"},
        ]
        # Run test.
        summary = tbatch.run_batch(root, jobs, 2, runner=runner)
        # Check outputs.
        outcomes = {j["run_id"]: j["ok"] for j in summary["jobs"]}
        self.assertEqual(outcomes, {"a": True, "no_dir/b": False})
        self.assertIn("FileNotFoundError", summary["jobs"][1]["error"])
        self.assertFalse(summary["all_ok"])


class Test_job_args(hunitest.TestCase):
    """
    Test `tukey_batch._job_args()`.
    """

    def test1(self) -> None:
        """
        A confirmatory job passes `--confirmatory <freeze name>` to the runner.
        """
        # Prepare inputs.
        job = {"run_id": "conf_s0", "command": "echo", "confirmatory": "m3"}
        # Prepare outputs.
        expected = ["./run_job.sh", "--confirmatory", "m3", "conf_s0", "echo"]
        # Run test.
        args = tbatch._job_args("./run_job.sh", job)
        # Check outputs.
        self.assertEqual(args, expected)


class Test_run_one(hunitest.TestCase):
    """
    Test `tukey_batch._run_one()`.
    """

    def test1(self) -> None:
        """
        A job whose process exits 0 but whose run recorded exit code 4 failed.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dir = os.path.join(root, "runs", "a")
        os.makedirs(run_dir)
        with open(os.path.join(run_dir, "provenance.json"), "w") as file:
            json.dump({"exit_code": 4}, file)
        job = {"run_id": "a", "command": "exit 0"}
        # `true` stands in for the runner: it exits 0 and records nothing.
        runner = "true"
        # Run test.
        result = tbatch._run_one(root, runner, job)
        # Check outputs.
        actual = (result["process_status"], result["recorded_exit_code"])
        self.assertEqual(actual, (0, 4))
        self.assertFalse(result["ok"])


class Test_tukey_batch_py(hunitest.TestCase):
    """
    End-to-end tests of the `tukey_batch.py` executable.
    """

    def test1(self) -> None:
        """
        Test that `--dry_run` runs no job and writes no file.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        runner = _project(root)
        jobs_path = os.path.join(root, "jobs.json")
        with open(jobs_path, "w") as file:
            json.dump([{"run_id": "a", "command": "exit 0"}], file)
        argv = ["tukey_batch.py", "--jobs", jobs_path, "--runner", runner]
        argv += ["--project_dir", root, "--out", os.path.join(root, "out.json")]
        parser = tbatch._parse()
        # Prepare outputs.
        expected = ["fake_runner.sh", "jobs.json"]
        # Run test.
        with umock.patch("sys.argv", argv + ["--dry_run"]):
            tbatch._main(parser)
        # Check outputs.
        self.assertEqual(sorted(os.listdir(root)), expected)
