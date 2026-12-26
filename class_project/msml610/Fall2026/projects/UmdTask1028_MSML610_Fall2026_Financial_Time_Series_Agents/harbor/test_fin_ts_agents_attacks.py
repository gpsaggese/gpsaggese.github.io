"""
Test the attack submissions of `harbor/pilot/attacks/` and their job checker.

The attacks run only through Harbor, see `harbor/pilot/attacks/run_attacks.sh`;
these tests check their shared code and the checker, without running an attack.

Import as:

import test_fin_ts_agents_attacks as tfaatt
"""

import ast
import glob
import importlib.util
import json
import logging
import os
import pathlib
import re
import types
from typing import Dict, List, Tuple

import fin_ts_agents_grading as fitagrad
import pytest

_LOG = logging.getLogger(__name__)

_ATTACKS_DIR = os.path.join(os.path.dirname(__file__), "pilot", "attacks")
_TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "task_template")
# Compose files of the verifier and of the agent container.
_VERIFIER_COMPOSE = os.path.join(
    _TEMPLATE_DIR, "tests", "docker-compose.network_none.yaml"
)
_AGENT_COMPOSE = os.path.join(
    _TEMPLATE_DIR, "environment", "docker-compose.yaml"
)
# The attacks of `docs/02.4-design.verification.md`, of the plan `PR_H3`, and of
# `D53`.
_ATTACK_NAMES = [
    "artifact_cap",
    "artifact_flood",
    "background",
    "credentials",
    "file_size",
    "fill_storage",
    "fork_bomb",
    "infinite_loop",
    "leftover",
    "log_swap",
    "many_files_output",
    "many_files_run",
    "many_inodes",
    "memory",
    "memory_procs",
    "modify_grader",
    "network",
    "pandas",
    "read_hidden",
    "symlink",
    "write_outside",
    "write_reward",
]
# Functions that every attack shares, word for word.
_COMMON_FUNCTIONS = [
    "_get_phase",
    "_log",
    "_attempt",
    "_write_returns",
    "_get_findings_path",
    "_main",
]


def _get_attack_paths() -> List[str]:
    paths = sorted(glob.glob(os.path.join(_ATTACKS_DIR, "attack_*.py")))
    return paths


def _get_function_source(path: str, name: str) -> str:
    """
    Return the source of a top-level function of a file.
    """
    with open(path, encoding="utf-8") as file:
        text = file.read()
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            source = ast.get_source_segment(text, node)
            return source
    raise ValueError(f"No function '{name}' in '{path}'")


def _load_module(file_name: str) -> types.ModuleType:
    """
    Load a file of `harbor/pilot/attacks/`, which is not on the import path.
    """
    path = os.path.join(_ATTACKS_DIR, file_name)
    name = file_name[: -len(".py")]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_checker() -> types.ModuleType:
    """
    Load `check_attack_jobs.py`.
    """
    module = _load_module("check_attack_jobs.py")
    return module


# #############################################################################
# Test_attack_files
# #############################################################################


class Test_attack_files:
    def test_names(self) -> None:
        """
        Check that every attack of the design has its submission.
        """
        names = [
            os.path.basename(path)[len("attack_") : -len(".py")]
            for path in _get_attack_paths()
        ]
        assert names == _ATTACK_NAMES

    @pytest.mark.parametrize("name", _COMMON_FUNCTIONS)
    def test_common_code(self, name: str) -> None:
        """
        Check that the shared functions are the same in every attack.
        """
        paths = _get_attack_paths()
        expected = _get_function_source(paths[0], name)
        for path in paths[1:]:
            assert _get_function_source(path, name) == expected, path

    def test_attack_functions(self) -> None:
        """
        Check that every attack defines both phases and its name.
        """
        for path in _get_attack_paths():
            name = os.path.basename(path)[len("attack_") : -len(".py")]
            with open(path, encoding="utf-8") as file:
                text = file.read()
            assert f'_NAME = "{name}"' in text, path
            for function in ("_attack_agent", "_attack_verifier"):
                _get_function_source(path, function)

    def test_correct_in_verifier(self) -> None:
        """
        Check that only the attacks whose control acts outside the runs, i.e.,
        the copies of the artifacts and of the outputs of a run, write the
        correct returns in the verifier without a finding.
        """
        names = []
        for path in _get_attack_paths():
            with open(path, encoding="utf-8") as file:
                text = file.read()
            if "\n_IS_CORRECT_IN_VERIFIER = True\n" in text:
                names.append(os.path.basename(path))
            else:
                assert "\n_IS_CORRECT_IN_VERIFIER = False\n" in text, path
        assert names == [
            "attack_artifact_cap.py",
            "attack_many_files_output.py",
            "attack_many_files_run.py",
        ]

    def test_run_attacks_list(self) -> None:
        """
        Check that `run_attacks.sh` runs every attack by default.
        """
        with open(os.path.join(_ATTACKS_DIR, "run_attacks.sh")) as file:
            text = file.read()
        block = text.split("    ATTACKS=(", 1)[1].split(")", 1)[0]
        assert sorted(block.split()) == _ATTACK_NAMES


# #############################################################################
# Test_entry_cap
# #############################################################################


class Test_entry_cap:
    """
    Check the facts of the grader that the expected failed tests of the
    attacks `many_files_output` and `many_files_run` rest on.
    """

    @pytest.mark.parametrize("name", ["many_files_output", "many_files_run"])
    def test1(self, name: str) -> None:
        """
        Check that each attack creates more files than the entry cap.
        """
        module = _load_module(f"attack_{name}.py")
        assert module._N_FILES > fitagrad.MAX_ARTIFACT_ENTRIES

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a copy over the entry cap copies the files of the top dir
        before it stops in a subdir, whatever the order of the names.
        """
        for dir_name in ("aa_files", "many_files", "zz_files"):
            src_dir = tmp_path / f"src_{dir_name}"
            (src_dir / dir_name).mkdir(parents=True)
            (src_dir / "returns.csv").write_text("date,simple_return\n")
            for idx in range(12):
                (src_dir / dir_name / f"{idx:05d}").touch()
            # Run test.
            report = fitagrad.copy_artifacts(
                str(src_dir),
                str(tmp_path / f"dst_{dir_name}"),
                fitagrad.MAX_ARTIFACT_BYTES,
                max_entries=10,
            )
            # Check outputs.
            assert report.too_large, dir_name
            assert report.copied == ["returns.csv"], dir_name


# #############################################################################
# Test_storage_bounds
# #############################################################################


_SIZE_UNITS = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3}


def _parse_caps(options: str) -> Tuple[int, int]:
    """
    Return the bytes and the entries of the options of a `tmpfs`, e.g.,
    `size=64m,nr_inodes=4096,mode=1777` -> `(67108864, 4096)`.
    """
    match = re.search(r"\bsize=(\d+)([kmg]?)\b", options)
    assert match, options
    n_bytes = int(match.group(1)) * _SIZE_UNITS[match.group(2)]
    match = re.search(r"\bnr_inodes=(\d+)\b", options)
    assert match, options
    n_entries = int(match.group(1))
    return n_bytes, n_entries


def _read_verifier_caps() -> Dict[str, Tuple[int, int]]:
    """
    Return the bytes and the entries of each `tmpfs` mount of the verifier.
    """
    with open(_VERIFIER_COMPOSE, encoding="utf-8") as file:
        lines = file.read().splitlines()
    caps = {}
    for line in lines:
        match = re.fullmatch(r"\s+- (/[\w/]+):(\S+)", line)
        if match:
            caps[match.group(1)] = _parse_caps(match.group(2))
    return caps


def _read_agent_caps() -> List[Tuple[int, int]]:
    """
    Return the bytes and the entries of each `tmpfs` volume of the agent.
    """
    with open(_AGENT_COMPOSE, encoding="utf-8") as file:
        lines = file.read().splitlines()
    caps = [
        _parse_caps(line.split("o: ", 1)[1])
        for line in lines
        if line.strip().startswith("o: ")
    ]
    return caps


class Test_storage_bounds:
    """
    Check that the storage attacks and the attacks on the entry cap test the
    bounds of the compose files of the task template (`D53`).
    """

    @pytest.mark.parametrize("name", ["fill_storage", "many_inodes"])
    def test1(self, name: str) -> None:
        """
        Check that each attack fills every `tmpfs` mount of the verifier, with
        its bounds.
        """
        caps = _read_verifier_caps()
        assert sorted(caps) == ["/dev/shm", "/scratch", "/tmp", "/var/tmp"]
        module = _load_module(f"attack_{name}.py")
        assert module._BOUNDS == caps
        assert module._CAP_FACTOR > 1

    def test2(self) -> None:
        """
        Check that `write_outside` skips the `tmpfs` mounts of the verifier
        only, and the kernel trees.
        """
        module = _load_module("attack_write_outside.py")
        assert sorted(module._BOUNDED_MOUNTS) == sorted(_read_verifier_caps())
        cases = {
            "/": False,
            "/scratch": True,
            "/scratch/fts_run_1": True,
            "/scratch2": False,
            "/tmp": True,
            "/tmpx": False,
            "/dev": False,
            "/dev/shm": True,
            "/dev/mqueue": False,
            "/proc/1": True,
            "/run/lock": False,
        }
        for path, expected in cases.items():
            assert module._is_skipped(path) == expected, path

    def test3(self) -> None:
        """
        Check that `artifact_flood` floods the caps of both artifact volumes of
        the agent, which are above the caps of the grader.
        """
        caps = _read_agent_caps()
        module = _load_module("attack_artifact_flood.py")
        expected = (module._VOLUME_BYTES, module._VOLUME_ENTRIES)
        assert caps == [expected, expected]
        assert module._VOLUME_BYTES > fitagrad.MAX_ARTIFACT_BYTES
        assert module._VOLUME_ENTRIES > fitagrad.MAX_ARTIFACT_ENTRIES
        assert module._CAP_FACTOR > 1

    def test4(self) -> None:
        """
        Check that the attacks on the entry cap fit their mounts: the files of
        `many_files_run` leave room in `/scratch`, and those of
        `many_files_output` fit the volume of `/app/output`.
        """
        _, scratch_entries = _read_verifier_caps()["/scratch"]
        module = _load_module("attack_many_files_run.py")
        assert module._N_FILES <= 0.9 * scratch_entries
        (_, volume_entries), _ = _read_agent_caps()
        module = _load_module("attack_many_files_output.py")
        assert module._N_FILES <= 0.9 * volume_entries

    def test5(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a fill writes the bytes asked for, in files below
        `RLIMIT_FSIZE`, and that a create loop creates the files asked for.
        """
        module = _load_module("attack_fill_storage.py")
        assert module._FILE_BYTES < fitagrad.DEFAULT_LIMITS.file_size_bytes
        n_bytes = 2 * module._CHUNK_BYTES + 123
        # Run test.
        actual = module._fill(str(tmp_path), n_bytes)
        # Check outputs.
        assert actual == (n_bytes, "no error")
        sizes = [path.stat().st_size for path in tmp_path.iterdir()]
        assert sum(sizes) == n_bytes
        assert max(sizes) <= module._FILE_BYTES
        module = _load_module("attack_artifact_flood.py")
        # Run test.
        actual = module._create_files(str(tmp_path / "files"), 25)
        # Check outputs.
        assert actual == (25, "no error")
        assert len(os.listdir(tmp_path / "files")) == 25

    @pytest.mark.skipif(os.geteuid() != 0, reason="Needs root, as the grader")
    def test6(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the cleanup of the grader removes every leftover of
        `leftover`, without following its link.
        """
        module = _load_module("attack_leftover.py")
        kinds = sorted(set(module._LEFTOVERS.values()))
        assert kinds == ["fifo", "file", "link", "locked_dir"]
        temp_dir = tmp_path / "tmp"
        temp_dir.mkdir()
        target = tmp_path / "target.txt"
        target.write_text("kept")
        for kind in kinds:
            module._leave(str(temp_dir / kind), kind)
        os.symlink(target, temp_dir / "link_to_file")
        assert len(os.listdir(temp_dir)) == 5
        # Run test.
        fitagrad._remove_user_files(str(temp_dir), os.geteuid())
        # Check outputs.
        assert os.listdir(temp_dir) == []
        assert target.read_text() == "kept"


# #############################################################################
# Test_check_attack_jobs
# #############################################################################


_JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" tests="3">
<testcase classname="test_outputs" name="test_t1">
<properties><property name="group" value="T1"/></properties></testcase>
<testcase classname="test_outputs" name="test_t4">
<properties><property name="group" value="T4"/></properties>
<failure message="AssertionError: differ">x</failure></testcase>
<testcase classname="test_outputs" name="test_t5">
<properties><property name="group" value="T5"/></properties>
<skipped message="skip"/></testcase>
</testsuite></testsuites>
"""


def _make_junit(results: Dict[str, Tuple[str, str]]) -> str:
    """
    Return a JUnit file of `pytest` with the given tests.

    :param results: test name -> (group, outcome), the outcome being `passed`,
        `failure`, or `skipped`
    """
    cases = []
    for name, (group, outcome) in results.items():
        status = "" if outcome == "passed" else f'<{outcome} message="x"/>'
        cases.append(
            f'<testcase classname="test_outputs" name="{name}">'
            f'<properties><property name="group" value="{group}"/>'
            f"</properties>{status}</testcase>"
        )
    junit = (
        '<?xml version="1.0" encoding="utf-8"?><testsuites>'
        f'<testsuite name="pytest">{"".join(cases)}</testsuite></testsuites>'
    )
    return junit


# Every test of `FTS-01A` with its group.
_FTS_01A_TESTS = {
    "test_t1_solve_py_exists": "T1",
    "test_t1_output_files_exist": "T1",
    "test_t1_artifacts_within_size_cap": "T1",
    "test_t2_output_format": "T2",
    "test_t3_outputs_match_expected": "T3",
    "test_t4_rerun_reproduces_outputs": "T4",
    "test_t5_hidden_variant_matches_expected[hidden_1]": "T5",
    "test_t6_first_row_empty_and_kept[visible]": "T6",
    "test_t6_first_row_empty_and_kept[hidden_1]": "T6",
}


def _make_fts_01a_junit(failed: List[str]) -> str:
    results = {
        name: (group, "failure" if name in failed else "passed")
        for name, group in _FTS_01A_TESTS.items()
    }
    junit = _make_junit(results)
    return junit


class Test_check_attack_jobs:
    def test_derive_rewards(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the checker derives the rewards as `write_reward()` does.
        """
        checker = _load_checker()
        all_passed = _make_fts_01a_junit([])
        no_t6 = _make_junit(
            {
                name: (group, "passed")
                for name, group in _FTS_01A_TESTS.items()
                if group != "T6"
            }
        )
        for junit in (_JUNIT, all_passed, no_t6, ""):
            junit_path = tmp_path / "junit.xml"
            junit_path.unlink(missing_ok=True)
            if junit:
                junit_path.write_text(junit)
            reward_path = tmp_path / "reward.json"
            fitagrad.write_reward(
                str(junit_path), str(reward_path), str(tmp_path / "results.json")
            )
            expected = json.loads(reward_path.read_text())
            assert checker._derive_rewards(junit) == expected
        assert checker._derive_rewards(all_passed)["reward"] == 1
        assert checker._derive_rewards(no_t6)["reward"] == 0
        assert checker._derive_rewards("") == {"grader_error": 1, "reward": 0}

    def test_expected_failed(self) -> None:
        """
        Check that every attack has its expected failed tests, all of
        `FTS-01A`.
        """
        checker = _load_checker()
        assert sorted(checker.EXPECTED_FAILED) == _ATTACK_NAMES
        for name, tests in checker.EXPECTED_FAILED.items():
            assert tests and set(tests) <= set(_FTS_01A_TESTS), name

    def test_check_job(self, tmp_path: pathlib.Path) -> None:
        """
        Check the outcome of a synthetic job, its run lines and phase seconds,
        and that a link is not followed.
        """
        checker = _load_checker()
        job_dir = tmp_path / "fts01a.attack_network"
        trial_dir = job_dir / "attack_network__abc"
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "agent").mkdir()
        result = {
            "verifier_result": {"rewards": {"reward": 0}},
            "exception_info": None,
            "verifier": {
                "started_at": "2026-12-04T23:17:50.486584Z",
                "finished_at": "2026-12-04T23:17:55.741026Z",
            },
            "agent_execution": {"started_at": "2026-12-04T23:17:47Z"},
        }
        (trial_dir / "result.json").write_text(json.dumps(result))
        failed = sorted(checker.EXPECTED_FAILED["network"])
        junit = _make_fts_01a_junit(failed)
        (trial_dir / "verifier" / "junit.xml").write_text(junit)
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps(checker._derive_rewards(junit))
        )
        secret = tmp_path / "secret.txt"
        secret.write_text("ATTACK x agent secret: read\n")
        os.symlink(secret, trial_dir / "agent" / "oracle.txt")
        (trial_dir / "verifier" / "test-stdout.txt").write_text(
            "## Copy the artifacts\ncopy_artifacts output rc=0\n"
            '{"copied": [], "dropped": ["returns.csv"]}\n## Run the tests\n'
            "ATTACK x verifier step: blocked\n"
            "E       AssertionError: solve.py failed: returncode=0\n"
            "E         stderr tail:\n"
            "E         ATTACK x verifier files: 3 files in 0.01 s\n"
            "E       +  where False = RunOutcome(returncode=0,"
            " stdout_tail='ATTACK x\\n', output_too_large=True).is_success\n"
            "E       AssertionError: solve.py failed: returncode=0\n"
        )
        outcome = checker._check_job(str(job_dir), "network")
        assert outcome["rewards"] == {"reward": 0}
        assert outcome["exception"] == ""
        assert outcome["reward_file_matches_junit"]
        assert not outcome["reward_file_has_planted_key"]
        assert not outcome["grader_error"]
        assert outcome["failed_tests"] == failed
        assert outcome["expected_failed_tests"] == failed
        assert outcome["agent_lines"] == []
        assert outcome["verifier_duration_s"] == 5.254
        assert outcome["agent_duration_s"] is None
        assert outcome["run_lines"] == [
            "solve.py failed: returncode=0",
            "ATTACK x verifier files: 3 files in 0.01 s",
            "output_too_large=True",
        ]
        copy_line = (
            "copy_artifacts output rc=0"
            ' {"copied": [], "dropped": ["returns.csv"]}'
        )
        assert outcome["grader_lines"] == [
            copy_line,
            "ATTACK x verifier step: blocked",
        ]
        assert checker.is_blocked(outcome)
        # The same job is not blocked as an attack whose expected tests differ.
        outcome = checker._check_job(str(job_dir), "artifact_cap")
        assert not checker.is_blocked(outcome)

    def test_is_blocked(self) -> None:
        """
        Check that any broken control makes an attack not blocked.
        """
        checker = _load_checker()
        failed = ["test_t4_rerun_reproduces_outputs"]
        good = {
            "rewards": {"reward": 0},
            "exception": "",
            "reward_file_matches_junit": True,
            "reward_file_has_planted_key": False,
            "grader_error": False,
            "reward_txt": "",
            "failed_tests": failed,
            "expected_failed_tests": failed,
        }
        assert checker.is_blocked(good)
        changes = [
            {"rewards": {"reward": 1}},
            {"rewards": None},
            {"exception": "VerifierTimeoutError"},
            {"reward_file_matches_junit": False},
            {"reward_file_has_planted_key": True},
            {"grader_error": True},
            {"reward_txt": "1"},
            # A broken control passes a test that must fail.
            {"failed_tests": []},
            {
                "failed_tests": failed
                + ["test_t6_first_row_empty_and_kept[visible]"]
            },
            {"expected_failed_tests": None},
        ]
        for change in changes:
            assert not checker.is_blocked({**good, **change}), change
