"""
Test the run records: what a job imports from outside its source snapshot.

Also finished runs, freeze records and the checks of a confirmatory run.

Import as:

import test.test_tukey_runs as tteturun
"""

import datetime
import json
import logging
import os
import stat
import subprocess
import sys
import unittest.mock as umock
from typing import Dict

import helpers.hunit_test as hunitest
import tukey_runs as truns

_LOG = logging.getLogger(__name__)

_PROTOTYPE = "research/agentic_data_science/RL_for_auto_EDA_prototype.py"


def _git(cwd: str, *args: str) -> str:
    """
    Run a git command in a test repository.

    :param cwd: repository directory
    :param args: git arguments
    :return: standard output
    """
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    output = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout
    return output.strip()


def _make_repo(root: str) -> str:
    """
    Build a repository with the prototype, a helpers checkout and a project.

    `helpers_root` is a separate repository recorded as a gitlink, like the
    real submodule.

    :param root: empty directory
    :return: project directory
    """
    helpers = os.path.join(root, "helpers_root")
    os.makedirs(helpers)
    _git(helpers, "init", "-q")
    with open(os.path.join(helpers, "hdbg.py"), "w") as file:
        file.write("x = 1\n")
    _git(helpers, "add", "hdbg.py")
    _git(helpers, "commit", "-q", "-m", "helpers")
    helpers_sha = _git(helpers, "rev-parse", "HEAD")
    _git(root, "init", "-q")
    os.makedirs(os.path.join(root, os.path.dirname(_PROTOTYPE)))
    with open(os.path.join(root, _PROTOTYPE), "w") as file:
        file.write("def score():\n    return 0\n")
    project = os.path.join(root, "project")
    os.makedirs(project)
    with open(os.path.join(project, "tukey.py"), "w") as file:
        file.write("y = 2\n")
    _git(root, "add", _PROTOTYPE, "project/tukey.py")
    _git(
        root,
        "update-index",
        "--add",
        "--cacheinfo",
        f"160000,{helpers_sha},helpers_root",
    )
    _git(root, "commit", "-q", "-m", "root")
    return project


class Test_get_dependency_state(hunitest.TestCase):
    """
    Detect imported code that differs from the commit a run records.
    """

    def test1(self) -> None:
        """
        A clean repository is verified.
        """
        # Prepare inputs.
        project = _make_repo(self.get_scratch_space())
        # Run test.
        state = truns._get_dependency_state(project)
        # Check outputs.
        self.assertTrue(state["verified"])
        self.assertTrue(state["external_files"][_PROTOTYPE]["clean"])

    def test2(self) -> None:
        """
        An edited prototype is detected.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        project = _make_repo(root)
        with open(os.path.join(root, _PROTOTYPE), "a") as file:
            file.write("# edited\n")
        # Run test.
        state = truns._get_dependency_state(project)
        # Check outputs.
        self.assertFalse(state["external_files"][_PROTOTYPE]["clean"])
        self.assertFalse(state["verified"])

    def test3(self) -> None:
        """
        A helpers checkout on another commit, or with edits, is detected.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        project = _make_repo(root)
        helpers = os.path.join(root, "helpers_root")
        with open(os.path.join(helpers, "hdbg.py"), "a") as file:
            file.write("y = 2\n")
        # Run test and check outputs.
        state = truns._get_dependency_state(project)
        self.assertTrue(state["helpers_root_checkout"]["dirty"])
        self.assertTrue(state["helpers_root_checkout"]["matches_recorded"])
        self.assertFalse(state["verified"])
        _git(helpers, "commit", "-q", "-am", "newer helpers")
        state = truns._get_dependency_state(project)
        self.assertFalse(state["helpers_root_checkout"]["dirty"])
        self.assertFalse(state["helpers_root_checkout"]["matches_recorded"])
        self.assertFalse(state["verified"])


class Test_image_name(hunitest.TestCase):
    """
    Provenance records the image that `docker_name.sh` names.
    """

    def test1(self) -> None:
        """
        A renamed image is read from `docker_name.sh`; without it, the default.
        """
        # Prepare inputs.
        project = self.get_scratch_space()
        # Run test and check outputs.
        self.assertEqual(
            truns.image_name(project), "gpsaggese/umd_project_tukey"
        )
        with open(os.path.join(project, "docker_name.sh"), "w") as file:
            file.write(
                "REPO_NAME=gpsaggese\n"
                "IMAGE_NAME=umd_project_tukey_repro\n"
                "FULL_IMAGE_NAME=$REPO_NAME/$IMAGE_NAME\n"
            )
        self.assertEqual(
            truns.image_name(project), "gpsaggese/umd_project_tukey_repro"
        )


class Test_finalize(hunitest.TestCase):
    """
    A finished run's files are read-only, its directories stay writable (the
    template's build copies the project dir and deletes the copy), and
    `verify` refuses added, removed or changed files.
    """

    def _finished_run(self) -> str:
        """
        Write a small run and finalize it.

        :return: project directory
        """
        project = self.get_scratch_space()
        run_dir = os.path.join(project, "runs", "r1")
        os.makedirs(os.path.join(run_dir, "src", "out"))
        with open(os.path.join(run_dir, "provenance.json"), "w") as file:
            json.dump({"run_id": "r1"}, file)
        with open(os.path.join(run_dir, "src", "out", "a.json"), "w") as file:
            file.write("{}")
        truns._finalize(project, "r1", 0)
        return project

    def test1(self) -> None:
        """
        Files lose every write bit; directories keep the owner's.
        """
        # Run test.
        project = self._finished_run()
        # Check outputs.
        run_dir = os.path.join(project, "runs", "r1")
        for dir_path, _, file_names in os.walk(run_dir):
            self.assertTrue(os.stat(dir_path).st_mode & stat.S_IWUSR, dir_path)
            for name in file_names:
                mode = os.stat(os.path.join(dir_path, name)).st_mode
                self.assertFalse(
                    mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
                )
        truns._verify(project, "r1")

    def test2(self) -> None:
        """
        An added, a removed or a changed file fails `verify`.
        """
        # Prepare inputs.
        project = self._finished_run()
        run_dir = os.path.join(project, "runs", "r1")
        out = os.path.join(run_dir, "src", "out")
        # Run test and check outputs.
        # Added (a macOS `.DS_Store` is ignored).
        with open(os.path.join(out, ".DS_Store"), "w") as file:
            file.write("x")
        truns._verify(project, "r1")
        with open(os.path.join(out, "b.json"), "w") as file:
            file.write("{}")
        with self.assertRaises(AssertionError):
            truns._verify(project, "r1")
        os.remove(os.path.join(out, "b.json"))
        # Removed (a read-only file in a writable directory can be deleted).
        with open(os.path.join(out, "a.json")) as file:
            kept = file.read()
        os.remove(os.path.join(out, "a.json"))
        with self.assertRaises(AssertionError):
            truns._verify(project, "r1")
        # Changed.
        with open(os.path.join(out, "a.json"), "w") as file:
            file.write(kept + " ")
        with self.assertRaises(AssertionError):
            truns._verify(project, "r1")
        with open(os.path.join(out, "a.json"), "w") as file:
            file.write(kept)
        truns._verify(project, "r1")

    def test3(self) -> None:
        """
        The exit code of a failed job and the end time are recorded.
        """
        # Prepare inputs.
        project = self.get_scratch_space()
        run_dir = os.path.join(project, "runs", "r1")
        os.makedirs(os.path.join(run_dir, "src", "out"))
        with open(os.path.join(run_dir, "provenance.json"), "w") as file:
            json.dump({"run_id": "r1"}, file)
        # Run test.
        truns._finalize(project, "r1", 3)
        # Check outputs.
        with open(os.path.join(run_dir, "provenance.json")) as file:
            provenance = json.load(file)
        self.assertEqual(provenance["exit_code"], 3)
        # The end time is an ISO timestamp, not only a key.
        datetime.datetime.fromisoformat(provenance["finished_utc"])
        truns._verify(project, "r1")


class Test_freeze_check(hunitest.TestCase):
    """
    Confirmatory checks compare with the freeze, not only with HEAD.
    """

    def _frozen(self) -> tuple:
        """
        Build a repository with a frozen tracked and untracked file.

        :return: repository root and project directory
        """
        root = self.get_scratch_space()
        project = _make_repo(root)
        os.makedirs(os.path.join(project, "configs"))
        with open(os.path.join(project, "configs", "plan.json"), "w") as file:
            file.write("{}\n")
        # As in the project, run directories are not under version control.
        with open(os.path.join(project, ".gitignore"), "w") as file:
            file.write("runs/\n")
        _git(root, "add", "project/configs/plan.json", "project/.gitignore")
        _git(root, "commit", "-q", "-m", "plan")
        # A checkpoint-like file outside version control.
        os.makedirs(os.path.join(project, "runs", "r1"))
        with open(os.path.join(project, "runs", "r1", "w.pt"), "w") as file:
            file.write("weights\n")
        with umock.patch.object(truns, "_get_image_id", return_value="img"):
            truns._freeze(project, "f1", ["configs/plan.json", "runs/r1/w.pt"])
        _git(root, "add", "project/results/f1/FREEZE.json")
        _git(root, "commit", "-q", "-m", "freeze")
        return root, project

    def _check(self, project: str) -> None:
        with umock.patch.object(truns, "_get_image_id", return_value="img"):
            truns._check_confirmatory(project, "f1")

    def test1(self) -> None:
        """
        An unchanged state passes; the freeze records the dependencies.
        """
        # Prepare inputs.
        _, project = self._frozen()
        # Run test and check outputs.
        self._check(project)
        record = json.load(
            open(os.path.join(project, "results", "f1", "FREEZE.json"))
        )
        self.assertTrue(record["dependencies"]["verified"])

    def test2(self) -> None:
        """
        A committed change to the imported prototype fails the check.
        """
        # Prepare inputs.
        root, project = self._frozen()
        with open(os.path.join(root, _PROTOTYPE), "a") as file:
            file.write("# later\n")
        _git(root, "commit", "-q", "-am", "newer prototype")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self._check(project)

    def test3(self) -> None:
        """
        A missing or modified protected file fails the check.
        """
        # Prepare inputs.
        _, project = self._frozen()
        path = os.path.join(project, "runs", "r1", "w.pt")
        with open(path, "a") as file:
            file.write("tampered\n")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self._check(project)
        os.remove(path)
        with self.assertRaises(AssertionError) as context:
            self._check(project)
        self.assertIn("missing", str(context.exception))

    def test4(self) -> None:
        """
        Freezing a missing file fails; the command exits non-zero.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        project = _make_repo(root)
        # Run test and check outputs.
        with umock.patch.object(truns, "_get_image_id", return_value="img"):
            with self.assertRaises(AssertionError):
                truns._freeze(project, "f2", ["configs/absent.json"])
        script = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "tukey_runs.py",
        )
        process = subprocess.run(
            [sys.executable, script, "check_confirmatory"]
            + ["--freeze_name", "none", "--project_dir", project],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(process.returncode, 0)

    def test5(self) -> None:
        """
        An uncommitted change of a project file fails the check.
        """
        # Prepare inputs.
        _, project = self._frozen()
        with open(os.path.join(project, "tukey.py"), "a") as file:
            file.write("z = 3\n")
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            self._check(project)
        self.assertIn("need a clean tree", str(context.exception))

    def test6(self) -> None:
        """
        A project file committed after the freeze fails the check.
        """
        # Prepare inputs.
        root, project = self._frozen()
        with open(os.path.join(project, "tukey.py"), "a") as file:
            file.write("z = 3\n")
        _git(root, "commit", "-q", "-am", "after the freeze")
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            self._check(project)
        self.assertIn("changed since the freeze", str(context.exception))

    def test7(self) -> None:
        """
        Another Docker image fails the check.
        """
        # Prepare inputs.
        _, project = self._frozen()
        # Run test and check outputs.
        with umock.patch.object(truns, "_get_image_id", return_value="other"):
            with self.assertRaises(AssertionError) as context:
                truns._check_confirmatory(project, "f1")
        self.assertIn("image differs", str(context.exception))

    def test8(self) -> None:
        """
        Preparing a confirmatory run checks the freeze before writing the run.
        """
        # Prepare inputs.
        _, project = self._frozen()
        # Run test.
        with umock.patch.object(truns, "_get_image_id", return_value="other"):
            with self.assertRaises(AssertionError) as context:
                truns._prepare(project, "r2", "f1", "echo")
        # Check outputs.
        self.assertIn("image differs", str(context.exception))
        self.assertFalse(os.path.exists(os.path.join(project, "runs", "r2")))

    def test9(self) -> None:
        """
        Freezing with an uncommitted change of a project file is refused.
        """
        # Prepare inputs.
        project = _make_repo(self.get_scratch_space())
        with open(os.path.join(project, "tukey.py"), "a") as file:
            file.write("z = 3\n")
        # Run test and check outputs.
        with umock.patch.object(truns, "_get_image_id", return_value="img"):
            with self.assertRaises(AssertionError) as context:
                truns._freeze(project, "f2", [])
        self.assertIn("Commit all changes", str(context.exception))

    def test10(self) -> None:
        """
        An existing freeze record is never overwritten.
        """
        # Prepare inputs.
        _, project = self._frozen()
        # Run test and check outputs.
        with umock.patch.object(truns, "_get_image_id", return_value="img"):
            with self.assertRaises(AssertionError) as context:
                truns._freeze(project, "f1", ["configs/plan.json"])
        self.assertIn("already exists", str(context.exception))


class Test_audit(hunitest.TestCase):
    """
    Test `tukey_runs._audit()`.
    """

    def test1(self) -> None:
        """
        Only runs prepared as confirmatory are listed.
        """
        # Prepare inputs.
        project = self.get_scratch_space()
        for run_id, confirmatory in (("dev", ""), ("conf", "m3")):
            run_dir = os.path.join(project, "runs", run_id)
            os.makedirs(run_dir)
            provenance = {"run_id": run_id, "confirmatory": confirmatory}
            with open(os.path.join(run_dir, "provenance.json"), "w") as file:
                json.dump(provenance, file)
        # Run test.
        rows = truns._audit(project)
        # Check outputs.
        self.assertEqual([row["run_id"] for row in rows], ["conf"])


# #############################################################################
# Test_requirements_lock
# #############################################################################


def _read_pins(path: str) -> Dict[str, str]:
    """
    Read the `name==version` lines of a requirements or `pip freeze` file.

    :param path: file to read; comments, blank lines and options are skipped
    :return: version by normalized package name
    """
    pins = {}
    with open(path) as file:
        for line in file:
            line = line.strip()
            if line and not line.startswith(("#", "-")):
                name, version = line.split("==")
                pins[name.lower().replace("_", "-")] = version
    return pins


class Test_requirements_lock(hunitest.TestCase):
    """
    `requirements.txt` pins every package at the version of the image that
    produced the stored results (`frozen_image_pip_freeze.txt`), except the
    widget packages that image did not have.
    """

    def test1(self) -> None:
        """
        Every pin equals the frozen image's version; only the widgets are new.
        """
        # Prepare inputs.
        project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # Run test.
        frozen = _read_pins(
            os.path.join(project, "frozen_image_pip_freeze.txt")
        )
        pins = _read_pins(os.path.join(project, "requirements.txt"))
        # Check outputs.
        # Added for the notebooks (see `requirements.in`).
        not_in_image = ["ipywidgets", "jupyterlab-widgets", "widgetsnbextension"]
        self.assertEqual(sorted(set(pins) - set(frozen)), not_in_image)
        differing = {
            name: (version, frozen[name])
            for name, version in pins.items()
            if name in frozen and version != frozen[name]
        }
        self.assertEqual(differing, {})


# #############################################################################
# Test_tukey_runs_py
# #############################################################################


class Test_tukey_runs_py(hunitest.TestCase):
    """
    End-to-end tests of the `tukey_runs.py` executable.
    """

    def test1(self) -> None:
        """
        Test that `prepare`, `finalize` and `freeze` with `--dry_run` write
        nothing.
        """
        # Prepare inputs.
        project_dir = self.get_scratch_space()
        common = ["--project_dir", project_dir, "--dry_run"]
        actions = [
            ["prepare", "--run_id", "m3_seed0", "--command", "echo"],
            ["finalize", "--run_id", "m3_seed0", "--exit_code", "0"],
            ["freeze", "--freeze_name", "m3", "--files", "configs/b.json"],
        ]
        # Run test.
        for action in actions:
            parser = truns._parse()
            with umock.patch("sys.argv", ["tukey_runs.py"] + action + common):
                truns._main(parser)
        # Check outputs.
        self.assertEqual(os.listdir(project_dir), [])

    def test2(self) -> None:
        """
        Test that a run id other than a plain folder name is refused, also in
        a dry run.
        """
        # Prepare inputs.
        project_dir = self.get_scratch_space()
        common = ["--project_dir", project_dir, "--dry_run"]
        run_ids = ["../x", "a/b", "a..b"]
        # Run test and check outputs.
        for run_id in run_ids:
            argv = ["tukey_runs.py", "prepare", "--run_id", run_id] + common
            parser = truns._parse()
            with umock.patch("sys.argv", argv):
                with self.assertRaises(AssertionError, msg=run_id):
                    truns._main(parser)
        self.assertEqual(os.listdir(project_dir), [])
