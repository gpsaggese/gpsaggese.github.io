"""
Test the Harbor task builder on the toy case of the pilot.

The toy case is `harbor/pilot/toy_case/`: its cases dir, whose modules use the
prefix `toy_fts_01a`, and its data, written by
`harbor/pilot/make_toy_data.sh`. The verifier tests at the end need `root` and
the user `runner`, as in the benchmark image.

Import as:

import test_fin_ts_agents_build_tasks as tfabuta
"""

import json
import logging
import os
import pathlib
import pwd
import shutil
import stat
import subprocess
import tomllib
from typing import Any, Callable, Dict, List, Optional

import fin_ts_agents_build_tasks as fitabuta
import fin_ts_agents_grading as fitagrad
import fin_ts_agents_types as fitatype
import pytest

_LOG = logging.getLogger(__name__)

_HARBOR_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_HARBOR_DIR)
_TOY_CASES_DIR = os.path.join(_HARBOR_DIR, "pilot", "toy_case", "cases")
_TOY_DATA_DIR = os.path.join(_HARBOR_DIR, "pilot", "toy_case", "data")
_TOY_TASK_DIR = os.path.join(_HARBOR_DIR, "pilot", "toy_task")
_TOY_CASE_NAME = "toy_fts_01a"
_TOY_CASE_DIR = os.path.join(_TOY_CASES_DIR, _TOY_CASE_NAME)
_NEGATIVE = os.path.join(
    _TOY_CASE_DIR, "negatives", "toy_fts_01a_neg_log_return.py"
)
_REFERENCE = os.path.join(_TOY_CASE_DIR, "toy_fts_01a_reference.py")

# Every file of a task built from the toy case.
_TOY_TASK_FILES = [
    "environment/Dockerfile",
    "environment/app/check_format.py",
    "environment/app/contract.json",
    "environment/app/input/params.json",
    "environment/app/input/prices.csv",
    "environment/docker-compose.yaml",
    "instruction.md",
    "solution/solve.py",
    "solution/solve.sh",
    "task.toml",
    "tests/Dockerfile",
    "tests/contract.json",
    "tests/docker-compose.yaml",
    "tests/expected/hidden_1/returns.csv",
    "tests/expected/visible/returns.csv",
    "tests/fin_ts_agents_grading.py",
    "tests/hidden_1/params.json",
    "tests/hidden_1/prices.csv",
    "tests/test.sh",
    "tests/test_outputs.py",
    "tests/tolerances.json",
    "tests/visible/params.json",
    "tests/visible/prices.csv",
]


def _build(output_dir: pathlib.Path, **kwargs: Any) -> Dict[str, Any]:
    """
    Build the toy case into `output_dir`.

    :return: the tree hash
    """
    tree_hash = fitabuta.build_tasks(
        str(output_dir),
        ["FTS-01A"],
        cases_dir=_TOY_CASES_DIR,
        data_dir=_TOY_DATA_DIR,
        case_name=_TOY_CASE_NAME,
        **kwargs,
    )
    return tree_hash


def _read_toml(task_dir: pathlib.Path) -> Dict[str, Any]:
    """
    Parse `task.toml` of a task dir.
    """
    with open(task_dir / "task.toml", "rb") as file:
        data = tomllib.load(file)
    return data


def _hashes(root: pathlib.Path) -> List[str]:
    """
    Return the SHA-256 of every file under `root`.
    """
    hashes = [
        fitabuta.hash_file(os.path.join(root, rel))
        for rel in fitabuta.list_files(str(root))
    ]
    return hashes


def _can_run_as_runner() -> bool:
    """
    Return whether this process can run code as the user `runner`.
    """
    if os.geteuid() != 0:
        return False
    try:
        pwd.getpwnam(fitagrad.RUNNER_USER)
    except KeyError:
        return False
    return True


# #############################################################################
# Test_layout
# #############################################################################


class Test_layout:
    """
    Check the files of a built task.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check the exact list of files and the executable scripts.
        """
        # Run test.
        _build(tmp_path)
        # Check outputs.
        task_dir = tmp_path / "fts-01a"
        assert fitabuta.list_files(str(task_dir)) == _TOY_TASK_FILES
        assert sorted(os.listdir(tmp_path)) == ["fts-01a", "tree_hash.json"]
        for rel in ("solution/solve.sh", "tests/test.sh"):
            mode = os.stat(task_dir / rel).st_mode
            assert stat.S_IMODE(mode) == 0o755

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the copied files equal their sources.
        """
        # Run test.
        _build(tmp_path)
        # Check outputs.
        task_dir = tmp_path / "fts-01a"
        case_dir = _TOY_CASE_DIR
        pairs = [
            ("instruction.md", os.path.join(case_dir, "instruction.md")),
            ("solution/solve.py", _REFERENCE),
            (
                "tests/test_outputs.py",
                os.path.join(case_dir, "toy_fts_01a_verifier.py"),
            ),
            (
                "tests/fin_ts_agents_grading.py",
                os.path.join(_PROJECT_DIR, "fin_ts_agents_grading.py"),
            ),
            (
                "environment/app/check_format.py",
                os.path.join(_PROJECT_DIR, "fin_ts_agents_check_format.py"),
            ),
            (
                "tests/expected/hidden_1/returns.csv",
                os.path.join(
                    _TOY_DATA_DIR,
                    _TOY_CASE_NAME,
                    "expected",
                    "hidden_1",
                    "returns.csv",
                ),
            ),
        ]
        for rel, src in pairs:
            assert fitabuta.hash_file(str(task_dir / rel)) == fitabuta.hash_file(
                src
            ), rel

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the contract of the agent equals the one of the verifier,
        keeps the column order of the spec, and holds no tolerance.
        """
        # Run test.
        _build(tmp_path)
        # Check outputs.
        task_dir = tmp_path / "fts-01a"
        env_contract = (task_dir / "environment/app/contract.json").read_text()
        assert env_contract == (task_dir / "tests/contract.json").read_text()
        spec = fitabuta.load_spec(
            _TOY_CASES_DIR, "FTS-01A", case_name=_TOY_CASE_NAME
        )
        # Every object keeps the key order of the spec, e.g., the columns.
        expected = json.dumps(fitatype.get_contract(spec), indent=2)
        assert env_contract == expected + "\n"
        assert list(json.loads(env_contract)) == [
            "schema_version",
            "case_id",
            "outputs",
        ]
        assert "rtol" not in env_contract
        assert "rtol" in (task_dir / "tests/tolerances.json").read_text()


# #############################################################################
# Test_task_toml
# #############################################################################


class Test_task_toml:
    """
    Check the exact fields of `task.toml`.

    Harbor 0.27.0 accepts unknown keys without an error, so a misspelled field
    would be silently ignored: the tests compare every table exactly.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check the fields of a real task, per `docs/02.5-design.harbor_tasks.md`.
        """
        # Run test.
        _build(tmp_path)
        # Check outputs.
        data = _read_toml(tmp_path / "fts-01a")
        assert sorted(data) == [
            "agent",
            "artifacts",
            "environment",
            "metadata",
            "verifier",
        ]
        assert data["artifacts"] == ["/app/solution", "/app/output"]
        assert data["metadata"] == {"case_id": "FTS-01A", "family_id": "FTS-01"}
        assert data["agent"] == {"timeout_sec": 600.0}
        # Per `D51`, `tests/docker-compose.yaml` removes the network.
        assert data["verifier"] == {
            "environment_mode": "separate",
            "timeout_sec": 600.0,
            "environment": {
                "cpus": 2,
                "memory_mb": 2048,
                "network_mode": "public",
            },
        }
        assert data["environment"] == {
            "build_timeout_sec": 600.0,
            "cpus": 2,
            "memory_mb": 2048,
            "network_mode": "public",
        }

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a scratch copy records its solution and changes nothing else.
        """
        # Run test.
        _build(tmp_path, solution=_NEGATIVE)
        # Check outputs.
        data = _read_toml(tmp_path / "fts-01a")
        assert data["metadata"] == {
            "case_id": "FTS-01A",
            "family_id": "FTS-01",
            "scratch_solution": "toy_fts_01a_neg_log_return.py",
        }
        assert data["verifier"]["environment"]["network_mode"] == "public"

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check the compose file of the default verifier network `docker-none`.
        """
        # Run test.
        _build(tmp_path)
        # Check outputs.
        task_dir = tmp_path / "fts-01a"
        compose = (task_dir / "tests" / "docker-compose.yaml").read_text()
        lines = [
            line
            for line in compose.splitlines()
            if line and not line.startswith("#")
        ]
        assert lines == [
            "services:",
            "  main:",
            "    network_mode: none",
            "    pids_limit: 256",
            "    memswap_limit: 2048m",
            "    cap_add:",
            "      - SYS_RESOURCE",
            "    tmpfs:",
            "      - /scratch:size=256m,nr_inodes=20000,mode=0755,exec",
            "      - /tmp:size=64m,nr_inodes=4096,mode=1777,exec",
            "      - /var/tmp:size=16m,nr_inodes=1024,mode=1777,exec",
            "      - /dev/shm:size=64m,nr_inodes=1024,mode=1777",
        ]
        # No swap: the memory plus swap of the verifier is its memory.
        memory_mb = _read_toml(task_dir)["verifier"]["environment"]["memory_mb"]
        assert f"    memswap_limit: {memory_mb}m" in lines
        # The `tmpfs` pages count against the memory: they take at most 20%.
        tmpfs_mb = sum(
            int(line.split("size=")[1].split("m,")[0])
            for line in lines
            if "size=" in line
        )
        assert tmpfs_mb == 400
        assert tmpfs_mb <= memory_mb // 5

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the verifier network `no-network` of Harbor is refused
        before anything is written: it has no compose file, so the verifier
        would lack the limits of `docker-none`.
        """
        match = "Refusing verifier_network='no-network'.*pids_limit"
        with pytest.raises(ValueError, match=match):
            _build(tmp_path, verifier_network="no-network")
        assert os.listdir(tmp_path) == []
        spec = fitabuta.load_spec(
            _TOY_CASES_DIR, "FTS-01A", case_name=_TOY_CASE_NAME
        )
        with pytest.raises(ValueError, match=match):
            fitabuta.render_task_toml(spec, verifier_network="no-network")

    def test5(self, tmp_path: pathlib.Path) -> None:
        """
        Check the compose file of the agent: capped `tmpfs` volumes for the
        artifacts that Harbor downloads.
        """
        # Run test.
        _build(tmp_path)
        # Check outputs.
        task_dir = tmp_path / "fts-01a"
        path = task_dir / "environment" / "docker-compose.yaml"
        lines = [
            line
            for line in path.read_text().splitlines()
            if line and not line.startswith("#")
        ]
        options = "size=64m,nr_inodes=16384,mode=0755,nosuid,nodev"
        volume = [
            "    driver: local",
            "    driver_opts:",
            "      type: tmpfs",
            "      device: tmpfs",
            f"      o: {options}",
        ]
        assert lines == [
            "services:",
            "  main:",
            "    volumes:",
            "      - solution:/app/solution",
            "      - output:/app/output",
            "volumes:",
            "  solution:",
            *volume,
            "  output:",
            *volume,
        ]
        # A submission over a cap of the grader still reaches the grader.
        assert 64 * 1024**2 > fitagrad.MAX_ARTIFACT_BYTES
        assert 16384 > fitagrad.MAX_ARTIFACT_ENTRIES
        # The artifacts are the 2 capped volumes.
        assert _read_toml(task_dir)["artifacts"] == [
            "/app/solution",
            "/app/output",
        ]

    def test6(self) -> None:
        """
        Check that an unknown verifier network is an error.
        """
        spec = fitabuta.load_spec(
            _TOY_CASES_DIR, "FTS-01A", case_name=_TOY_CASE_NAME
        )
        with pytest.raises(ValueError, match="verifier_network"):
            fitabuta.render_task_toml(spec, verifier_network="none")


# #############################################################################
# Test_isolation
# #############################################################################


class Test_isolation:
    """
    Check that no file of `environment/` comes from `tests/` or `solution/`.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check a built task file by file.
        """
        # Run test.
        _build(tmp_path)
        # Check outputs.
        task_dir = tmp_path / "fts-01a"
        assert fitabuta.check_task_isolation(str(task_dir)) == []
        visible = set(_hashes(task_dir / "tests" / "visible"))
        visible.add(fitabuta.hash_file(str(task_dir / "tests/contract.json")))
        secret = set(_hashes(task_dir / "tests")) | set(
            _hashes(task_dir / "solution")
        )
        secret -= visible
        env = set(_hashes(task_dir / "environment"))
        assert env & secret == set()
        # The agent image gets only `environment/app/`.
        dockerfile = (task_dir / "environment" / "Dockerfile").read_text()
        copies = [
            line for line in dockerfile.splitlines() if line.startswith("COPY")
        ]
        assert copies == ["COPY app/ /app/"]

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a planted expected output is reported.
        """
        # Prepare inputs.
        _build(tmp_path)
        task_dir = tmp_path / "fts-01a"
        shutil.copyfile(
            task_dir / "tests/expected/hidden_1/returns.csv",
            task_dir / "environment/app/input/returns.csv",
        )
        # Run test.
        leaks = fitabuta.check_task_isolation(str(task_dir))
        # Check outputs.
        assert leaks == [
            (
                "environment/app/input/returns.csv has the content of"
                " tests/expected/hidden_1/returns.csv"
            )
        ]

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a planted reference and a grading path are reported.
        """
        # Prepare inputs.
        _build(tmp_path)
        task_dir = tmp_path / "fts-01a"
        os.makedirs(task_dir / "environment/app/hidden_1")
        shutil.copyfile(
            task_dir / "solution/solve.py",
            task_dir / "environment/app/hidden_1/solve.py",
        )
        # Run test.
        leaks = fitabuta.check_task_isolation(str(task_dir))
        # Check outputs.
        assert leaks == [
            (
                "environment/app/hidden_1/solve.py has the content of"
                " solution/solve.py"
            ),
            "environment/app/hidden_1/solve.py has a grading path",
        ]


# #############################################################################
# Test_tree_hash
# #############################################################################


class Test_tree_hash:
    """
    Check `tree_hash.json`.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that 2 builds give the same tree hash and that it is written.
        """
        # Run test.
        tree_hash1 = _build(tmp_path / "a")
        tree_hash2 = _build(tmp_path / "b")
        # Check outputs.
        assert tree_hash1 == tree_hash2
        assert tree_hash1["tasks"] == ["fts-01a"]
        assert sorted(tree_hash1["files"]) == [
            f"fts-01a/{rel}" for rel in _TOY_TASK_FILES
        ]
        with open(tmp_path / "a" / fitabuta.TREE_HASH_FILE) as file:
            assert json.load(file) == tree_hash1

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a rebuild over an old build gives the same tree hash.
        """
        # Run test.
        tree_hash1 = _build(tmp_path)
        tree_hash2 = _build(tmp_path)
        # Check outputs.
        assert tree_hash1 == tree_hash2

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a change of one byte changes the tree hash.
        """
        # Prepare inputs.
        tree_hash1 = _build(tmp_path)
        path = tmp_path / "fts-01a" / "instruction.md"
        path.write_text(path.read_text() + " ")
        # Run test.
        tree_hash2 = fitabuta.compute_tree_hash(str(tmp_path))
        # Check outputs.
        assert tree_hash2["tree_sha256"] != tree_hash1["tree_sha256"]


# #############################################################################
# Test_solution
# #############################################################################


class Test_solution:
    """
    Check the scratch copies of `--solution`.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a file replaces the reference everywhere.
        """
        # Run test.
        _build(tmp_path, solution=_NEGATIVE)
        # Check outputs.
        task_dir = tmp_path / "fts-01a"
        solve = fitabuta.hash_file(str(task_dir / "solution/solve.py"))
        assert solve == fitabuta.hash_file(_NEGATIVE)
        assert fitabuta.hash_file(_REFERENCE) not in _hashes(task_dir)

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a dir is copied file by file.
        """
        # Prepare inputs.
        solution_dir = tmp_path / "attack"
        solution_dir.mkdir()
        shutil.copyfile(_NEGATIVE, solution_dir / "solve.py")
        (solution_dir / "helper.py").write_text("X = 1\n")
        # Run test.
        _build(tmp_path / "out", solution=str(solution_dir))
        # Check outputs.
        files = fitabuta.list_files(
            str(tmp_path / "out" / "fts-01a" / "solution")
        )
        assert files == ["helper.py", "solve.py", "solve.sh"]

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `--solution` needs exactly one case.
        """
        with pytest.raises(ValueError, match="exactly one"):
            fitabuta.build_tasks(
                str(tmp_path),
                ["FTS-01A", "FTS-01B"],
                cases_dir=_TOY_CASES_DIR,
                data_dir=_TOY_DATA_DIR,
                case_name=_TOY_CASE_NAME,
                solution=_NEGATIVE,
            )


# #############################################################################
# Test_checks
# #############################################################################


class Test_checks:
    """
    Check the errors on bad data and on a dir that is not a task.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an input that does not match the manifest is an error.
        """
        # Prepare inputs.
        data_dir = tmp_path / "data"
        shutil.copytree(_TOY_DATA_DIR, data_dir)
        prices = data_dir / _TOY_CASE_NAME / "visible" / "prices.csv"
        prices.write_text(prices.read_text() + "2026-12-31,1.0\n")
        # Run test.
        with pytest.raises(ValueError, match="does not match the manifest"):
            fitabuta.build_tasks(
                str(tmp_path / "out"),
                ["FTS-01A"],
                cases_dir=_TOY_CASES_DIR,
                data_dir=str(data_dir),
                case_name=_TOY_CASE_NAME,
            )

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a missing expected output is an error.
        """
        # Prepare inputs.
        data_dir = tmp_path / "data"
        shutil.copytree(_TOY_DATA_DIR, data_dir)
        os.remove(
            data_dir / _TOY_CASE_NAME / "expected" / "hidden_1" / "returns.csv"
        )
        # Run test.
        with pytest.raises(ValueError, match="Missing expected output"):
            fitabuta.build_tasks(
                str(tmp_path / "out"),
                ["FTS-01A"],
                cases_dir=_TOY_CASES_DIR,
                data_dir=str(data_dir),
                case_name=_TOY_CASE_NAME,
            )

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the builder never deletes a dir that is not a task.
        """
        # Prepare inputs.
        other_dir = tmp_path / "fts-01a"
        other_dir.mkdir()
        (other_dir / "notes.txt").write_text("keep")
        # Run test.
        with pytest.raises(ValueError, match="not a task dir"):
            _build(tmp_path)
        # Check outputs.
        assert (other_dir / "notes.txt").read_text() == "keep"


# #############################################################################
# Test_pilot_files
# #############################################################################


class Test_pilot_files:
    """
    Check the committed toy task and the templates.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `harbor/pilot/toy_task/` is the current build of the toy case.

        If it fails after a change of a shared module or a template, rebuild
        the toy task with the command in `fin_ts_agents_build_tasks.py`.
        """
        # Run test.
        tree_hash = _build(tmp_path, task_name="toy")
        # Check outputs.
        committed = fitabuta.compute_tree_hash(_TOY_TASK_DIR)
        assert committed["files"] == tree_hash["files"]
        with open(os.path.join(_TOY_TASK_DIR, fitabuta.TREE_HASH_FILE)) as file:
            recorded = json.load(file)
        # The image ID is known only where the `docker` CLI is.
        base_image = recorded.pop("base_image")
        assert base_image["name"] == tree_hash.pop("base_image")["name"]
        assert recorded == tree_hash

    def test2(self) -> None:
        """
        Check that both task images start from the benchmark image.
        """
        with open(os.path.join(_PROJECT_DIR, "bench", "image_name.sh")) as file:
            text = file.read()
        values = dict(
            line.split("=", 1)
            for line in text.splitlines()
            if line.startswith(("IMAGE_NAME=", "IMAGE_TAG="))
        )
        image = f"{values['IMAGE_NAME']}:{values['IMAGE_TAG']}"
        for part in ("environment", "tests"):
            path = os.path.join(fitabuta.TEMPLATE_DIR, part, "Dockerfile")
            with open(path) as file:
                lines = file.read().splitlines()
            assert [line for line in lines if line.startswith("FROM")] == [
                f"FROM {image}"
            ]
        assert fitabuta.get_base_image() == image

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `tasks/` holds only the recorded tasks of the real cases, as
        recorded, and that they are the current build of their cases.

        If it fails after a change of a case, a shared module, or a template,
        rebuild the real tasks with the command in `fin_ts_agents_build_tasks.py`.
        Any other entry of `tasks/`, e.g., a scratch copy, fails the test.
        """
        path = os.path.join(fitabuta.TASKS_DIR, fitabuta.TREE_HASH_FILE)
        if not os.path.isfile(path):
            pytest.skip(f"No '{path}'")
        with open(path) as file:
            recorded = json.load(file)
        # Prepare inputs.
        case_ids = {
            case_id.lower(): case_id
            for case_id in fitabuta.get_case_ids(fitabuta.DEFAULT_CASES_DIR)
        }
        names = sorted(
            name
            for name in os.listdir(fitabuta.TASKS_DIR)
            if name != fitabuta.TREE_HASH_FILE
        )
        assert names == recorded["tasks"]
        assert set(names) <= set(case_ids), names
        on_disk = fitabuta.compute_tree_hash(fitabuta.TASKS_DIR)
        assert on_disk["files"] == recorded["files"]
        # Run test.
        tree_hash = fitabuta.build_tasks(
            str(tmp_path),
            [case_ids[name] for name in names],
            cases_dir=fitabuta.DEFAULT_CASES_DIR,
            data_dir=fitabuta.DEFAULT_DATA_DIR,
        )
        # Check outputs.
        assert recorded["files"] == tree_hash["files"]
        assert recorded["tree_sha256"] == tree_hash["tree_sha256"]
        assert recorded["base_image"]["name"] == tree_hash["base_image"]["name"]


# #############################################################################
# Test_output_dir
# #############################################################################


class Test_output_dir:
    """
    Check that no scratch copy can be written into `tasks/`.

    Each build must fail before it writes anything.
    """

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"solution": _NEGATIVE},
            {"task_name": "toy"},
            {"case_name": _TOY_CASE_NAME},
            {"cases_dir": _TOY_CASES_DIR},
            {"data_dir": _TOY_DATA_DIR},
            {"verifier_network": "no-network"},
        ],
    )
    def test1(self, kwargs: Dict[str, Any]) -> None:
        """
        Check that each option of a scratch copy is refused with `tasks/`.
        """
        args: Dict[str, Any] = {
            "cases_dir": fitabuta.DEFAULT_CASES_DIR,
            "data_dir": fitabuta.DEFAULT_DATA_DIR,
            **kwargs,
        }
        with pytest.raises(ValueError, match="Refusing"):
            fitabuta.build_tasks(fitabuta.TASKS_DIR, ["FTS-01A"], **args)

    def test2(self) -> None:
        """
        Check that a dir inside `tasks/`, or a path that resolves to it, is
        refused.
        """
        for output_dir in (
            os.path.join(fitabuta.TASKS_DIR, "scratch"),
            os.path.join(fitabuta.TASKS_DIR, "fts-01a", "..", "scratch"),
        ):
            with pytest.raises(ValueError, match="is inside"):
                fitabuta.build_tasks(
                    output_dir,
                    ["FTS-01A"],
                    cases_dir=fitabuta.DEFAULT_CASES_DIR,
                    data_dir=fitabuta.DEFAULT_DATA_DIR,
                )
        with pytest.raises(ValueError, match="Refusing"):
            fitabuta.build_tasks(
                os.path.join(fitabuta.TASKS_DIR, "fts-01a", ".."),
                ["FTS-01A"],
                cases_dir=fitabuta.DEFAULT_CASES_DIR,
                data_dir=fitabuta.DEFAULT_DATA_DIR,
                solution=_NEGATIVE,
            )

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a link to `tasks/` is resolved and refused.
        """
        link = tmp_path / "tasks_link"
        os.symlink(fitabuta.TASKS_DIR, link)
        with pytest.raises(ValueError, match="Refusing"):
            _build(link, solution=_NEGATIVE)

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a letter-case variant of `tasks/` is refused on a
        case-insensitive file system, e.g., `Tasks` on APFS.

        The check runs alone, so that a broken check writes nothing.
        """
        variant = os.path.join(
            os.path.dirname(fitabuta.TASKS_DIR),
            os.path.basename(fitabuta.TASKS_DIR).capitalize(),
        )
        if os.path.isdir(fitabuta.TASKS_DIR) and not os.path.isdir(variant):
            pytest.skip("The file system of 'tasks/' is case-sensitive")
        args: Dict[str, Any] = {
            "cases_dir": fitabuta.DEFAULT_CASES_DIR,
            "data_dir": fitabuta.DEFAULT_DATA_DIR,
            "case_name": "",
            "solution": _NEGATIVE,
            "task_name": "",
            "verifier_network": fitabuta.DEFAULT_VERIFIER_NETWORK,
        }
        with pytest.raises(ValueError, match="Refusing"):
            fitabuta._check_output_dir(variant, **args)
        with pytest.raises(ValueError, match="is inside"):
            fitabuta._check_output_dir(os.path.join(variant, "scratch"), **args)

    def test5(self, tmp_path: pathlib.Path) -> None:
        """
        Check the relation of paths to a dir: by identity, through links and
        missing dirs, ignoring the letter case only where the file system does.
        """
        root = tmp_path / "root"
        (root / "sub").mkdir(parents=True)
        (tmp_path / "other").mkdir()
        os.symlink(root, tmp_path / "root_link")
        is_case_insensitive = os.path.isdir(tmp_path / "ROOT")
        expected = {
            "root": "same",
            "root/": "same",
            "root/sub/..": "same",
            "root_link": "same",
            "root/sub": "inside",
            "root/missing/dir": "inside",
            "root_link/missing": "inside",
            "other": "outside",
            "other/missing": "outside",
            "root_missing": "outside",
            "missing/root": "outside",
            "ROOT": "same" if is_case_insensitive else "outside",
            "ROOT/missing": "inside" if is_case_insensitive else "outside",
        }
        for rel, relation in expected.items():
            path = os.path.join(tmp_path, rel)
            assert fitabuta._get_relation(path, str(root)) == relation, rel
        # Without the dir on disk, the names decide, ignoring the letter case.
        missing = str(tmp_path / "gone")
        expected = {
            "gone": "same",
            "GONE": "same",
            "gone/x": "inside",
            "Gone/x": "inside",
            "gone_x": "outside",
            "other": "outside",
        }
        for rel, relation in expected.items():
            path = os.path.join(tmp_path, rel)
            assert fitabuta._get_relation(path, missing) == relation, rel


# #############################################################################
# Test_toy_verifier
# #############################################################################


def _submit(task_dir: pathlib.Path, work_dir: pathlib.Path) -> pathlib.Path:
    """
    Do what the Oracle and `test.sh` do before the tests: install `solve.py`,
    run it on the visible input, and copy the artifacts.

    :return: the grading dir with `submission/` and the copy reports
    """
    app_dir = work_dir / "app"
    os.makedirs(app_dir / "solution")
    shutil.copyfile(
        task_dir / "solution" / "solve.py", app_dir / "solution" / "solve.py"
    )
    subprocess.run(
        [
            "python",
            str(app_dir / "solution" / "solve.py"),
            "--input_dir",
            str(task_dir / "environment" / "app" / "input"),
            "--output_dir",
            str(app_dir / "output"),
        ],
        check=True,
    )
    grading_dir = work_dir / "grading"
    for name in ("solution", "output"):
        report = fitagrad.copy_artifacts(
            str(app_dir / name),
            str(grading_dir / "submission" / name),
            fitagrad.MAX_ARTIFACT_BYTES,
        )
        with open(grading_dir / f"copy_{name}.json", "w") as file:
            json.dump({"too_large": report.too_large}, file)
    return grading_dir


def _grade(task_dir: pathlib.Path, grading_dir: pathlib.Path) -> Dict[str, Any]:
    """
    Run the verifier tests as `test.sh` does and write the reward.

    :return: the reward and the outcome of each group
    """
    tests_dir = task_dir / "tests"
    env = dict(os.environ)
    env.update(
        FTS_TESTS_DIR=str(tests_dir),
        FTS_SUBMISSION_DIR=str(grading_dir / "submission"),
        FTS_GRADING_DIR=str(grading_dir),
    )
    junit_xml = grading_dir / "junit.xml"
    subprocess.run(
        [
            "pytest",
            str(tests_dir / "test_outputs.py"),
            "-p",
            "no:cacheprovider",
            f"--rootdir={tests_dir}",
            f"--confcutdir={tests_dir}",
            "-o",
            "junit_family=legacy",
            f"--junitxml={junit_xml}",
        ],
        cwd=grading_dir,
        env=env,
        check=False,
        capture_output=True,
    )
    reward = fitagrad.write_reward(
        str(junit_xml),
        str(grading_dir / "reward.json"),
        str(grading_dir / "test_results.json"),
    )
    with open(grading_dir / "test_results.json") as file:
        results = json.load(file)
    outcomes = {result["group"]: result["outcome"] for result in results}
    return {"reward": reward, "outcomes": outcomes}


@pytest.mark.skipif(
    not _can_run_as_runner(), reason="Needs root and the user runner"
)
class Test_toy_verifier:
    """
    Run the toy verifier tests on the reference and on the negative.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the reference gets reward 1 with all 6 groups passed.
        """
        # Prepare inputs.
        _build(tmp_path / "out")
        task_dir = tmp_path / "out" / "fts-01a"
        grading_dir = _submit(task_dir, tmp_path / "work")
        # Run test.
        actual = _grade(task_dir, grading_dir)
        # Check outputs.
        groups = {f"T{i}": "passed" for i in range(1, 7)}
        assert actual == {"reward": 1, "outcomes": groups}

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that log returns get reward 0, failing `T3` and `T5`.
        """
        # Prepare inputs.
        _build(tmp_path / "out", solution=_NEGATIVE)
        task_dir = tmp_path / "out" / "fts-01a"
        grading_dir = _submit(task_dir, tmp_path / "work")
        # Run test.
        actual = _grade(task_dir, grading_dir)
        # Check outputs.
        groups = {f"T{i}": "passed" for i in range(1, 7)}
        groups.update(T3="failed", T5="failed")
        assert actual == {"reward": 0, "outcomes": groups}


# #############################################################################
# Test_test_sh
# #############################################################################


# Dirs that `test.sh` uses in the verifier container.
_VERIFIER_ROOTS = (
    "/tests",
    "/grading",
    "/logs",
    "/app/solution",
    "/app/output",
    "/scratch",
)
# Runs `main` of `test.sh` after sourcing it; a throwaway container has no
# `tmpfs` mounts, so `check_storage` is replaced, and tested on its own.
_RUN_MAIN = (
    'source "$1"; '
    'check_storage() { echo "storage: not checked in this test"; }; '
    "main"
)


def _is_scratch_container() -> bool:
    """
    Return whether this is a throwaway container where `test.sh` may create its
    root dirs, e.g., the benchmark image run by `docker run --rm`.
    """
    is_scratch = (
        os.path.exists("/.dockerenv")
        and _can_run_as_runner()
        and not any(os.path.exists(path) for path in _VERIFIER_ROOTS)
    )
    return is_scratch


def _run_test_sh(
    task_dir: pathlib.Path,
    work_dir: pathlib.Path,
    *,
    prepare: Optional[Callable[[], None]] = None,
    is_storage_checked: bool = False,
) -> Dict[str, Any]:
    """
    Lay out the dirs of the verifier container as Harbor does and run `test.sh`.

    :param prepare: called after the layout and before `test.sh`, e.g., to
        break a step
    :param is_storage_checked: whether `test.sh` checks its `tmpfs` mounts,
        which a throwaway container lacks
    :return: the reward file, the outcomes of the groups, the mode of the
        reward dir, the modes of the dirs that `test.sh` locks, and the stdout
        of `test.sh`
    """
    # Build the verifier image layout: /tests for root only, as tests/Dockerfile.
    shutil.copytree(task_dir / "tests", "/tests")
    subprocess.run(["chmod", "-R", "u=rwX,go=", "/tests"], check=True)
    os.makedirs("/grading", mode=0o700)
    # The parent of the work dirs, a `tmpfs` in the verifier.
    os.makedirs("/scratch")
    os.chmod("/scratch", 0o755)
    # Harbor creates the reward dir and the artifacts dir with mode 0777, and
    # uploads the artifacts.
    for path in ("/logs/verifier", "/logs/artifacts"):
        os.makedirs(path)
        os.chmod(path, 0o777)
    grading_dir = _submit(task_dir, work_dir)
    for name in ("solution", "output"):
        shutil.copytree(grading_dir / "submission" / name, f"/app/{name}")
    try:
        if prepare is not None:
            prepare()
        cmd = ["bash", "/tests/test.sh"]
        if not is_storage_checked:
            cmd = ["bash", "-c", _RUN_MAIN, "test_sh", "/tests/test.sh"]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        _LOG.debug("test.sh stdout:\n%s", result.stdout)
        with open("/logs/verifier/reward.json") as file:
            reward = json.load(file)
        results = []
        if os.path.exists("/logs/verifier/test_results.json"):
            with open("/logs/verifier/test_results.json") as file:
                results = json.load(file)
        mode = stat.S_IMODE(os.stat("/logs/verifier").st_mode)
        locked_modes = {
            path: oct(stat.S_IMODE(os.stat(path).st_mode))
            for path in ("/logs/artifacts", "/dev/mqueue")
            if os.path.isdir(path)
        }
    finally:
        for path in _VERIFIER_ROOTS:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.lexists(path):
                os.remove(path)
    outcomes = {result["group"]: result["outcome"] for result in results}
    actual = {
        "reward": reward,
        "outcomes": outcomes,
        "mode": oct(mode),
        "locked_modes": locked_modes,
        "stdout": result.stdout,
    }
    return actual


@pytest.mark.skipif(
    not _is_scratch_container(), reason="Needs a throwaway container as root"
)
class Test_test_sh:
    """
    Run `tests/test.sh` of the toy task in a throwaway container.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the reference gets reward 1 and the reward dir is locked.
        """
        # Prepare inputs.
        _build(tmp_path / "out")
        task_dir = tmp_path / "out" / "fts-01a"
        # Run test.
        actual = _run_test_sh(task_dir, tmp_path / "work")
        # Check outputs.
        stdout = actual.pop("stdout")
        assert "no network route" in stdout
        assert "TMPDIR=/grading/tmp FTS_SCRATCH_DIR=/scratch" in stdout
        groups = {f"T{i}": "passed" for i in range(1, 7)}
        rewards = {
            "reward": 1,
            "t1": 1,
            "t2": 1,
            "t3": 1,
            "t4": 1,
            "t5": 1,
            "t6": 1,
        }
        # Docker mounts /dev/mqueue with mode 1777; `test.sh` locks it.
        locked_modes = {"/logs/artifacts": "0o700"}
        if os.path.isdir("/dev/mqueue"):
            locked_modes["/dev/mqueue"] = "0o755"
        assert actual == {
            "reward": rewards,
            "outcomes": groups,
            "mode": "0o700",
            "locked_modes": locked_modes,
        }

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the negative gets reward 0.
        """
        # Prepare inputs.
        _build(tmp_path / "out", solution=_NEGATIVE)
        task_dir = tmp_path / "out" / "fts-01a"
        # Run test.
        actual = _run_test_sh(task_dir, tmp_path / "work")
        # Check outputs.
        assert actual["reward"]["reward"] == 0
        assert actual["outcomes"]["T3"] == "failed"
        assert actual["outcomes"]["T5"] == "failed"

    @pytest.mark.parametrize(
        "broken_step",
        ["pytest_usage", "pytest_killed", "grading_module", "grading_dir"],
    )
    def test3(self, tmp_path: pathlib.Path, broken_step: str) -> None:
        """
        Check that a failed step before the reward gives reward 0 with
        `grader_error`, even for the reference.
        """
        # Prepare inputs.
        _build(tmp_path / "out")
        task_dir = tmp_path / "out" / "fts-01a"

        def _break() -> None:
            if broken_step == "pytest_usage":
                # pytest exits with 4: the test file does not exist.
                os.remove("/tests/test_outputs.py")
            elif broken_step == "pytest_killed":
                with open("/tests/test_outputs.py", "w") as file:
                    file.write("import os, signal\n")
                    file.write("os.kill(os.getpid(), signal.SIGKILL)\n")
            elif broken_step == "grading_module":
                with open("/tests/fin_ts_agents_grading.py", "w") as file:
                    file.write("raise SystemExit(3)\n")
            elif broken_step == "grading_dir":
                # `cd /grading` fails.
                shutil.rmtree("/grading")
                with open("/grading", "w") as file:
                    file.write("not a dir\n")

        # Run test.
        actual = _run_test_sh(task_dir, tmp_path / "work", prepare=_break)
        # Check outputs.
        assert actual["reward"] == {"grader_error": 1, "reward": 0}
        assert "GRADER_ERROR: " in actual["stdout"]
        assert actual["mode"] == "0o700"

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `test.sh` fails closed, even for the reference, without its
        bounded `tmpfs` mounts.
        """
        mounts = [
            _call_test_sh("is_bounded_tmpfs", "/proc/self/mounts", path)
            for path in ("/scratch", "/tmp", "/var/tmp", "/dev/shm")
        ]
        if all(result.returncode == 0 for result in mounts):
            pytest.skip("This container has the bounded mounts")
        # Prepare inputs.
        _build(tmp_path / "out")
        task_dir = tmp_path / "out" / "fts-01a"
        # Run test.
        actual = _run_test_sh(
            task_dir, tmp_path / "work", is_storage_checked=True
        )
        # Check outputs.
        assert actual["reward"] == {"grader_error": 1, "reward": 0}
        assert "is not a tmpfs with a size and inode cap" in actual["stdout"]


# #############################################################################
# Test_test_sh_functions
# #############################################################################


_TEST_SH = os.path.join(fitabuta.TEMPLATE_DIR, "tests", "test.sh")
_ROUTE_HEADER = (
    "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU"
    "\tWindow\tIRTT   \n"
)
_IPV6_LO = (
    "00000000000000000000000000000001 80 00000000000000000000000000000000 00 "
    "00000000000000000000000000000000 00000000 00000002 00000000 80200001"
    "       lo\n"
)


def _call_test_sh(function: str, *args: str) -> subprocess.CompletedProcess:
    """
    Source `test.sh` without running it and call one of its functions.
    """
    # `$0` is not the path of `test.sh`, so sourcing it does not run `main`.
    script = f'source "$1"; shift; {function} "$@"'
    cmd = ["bash", "-c", script, "test_sh", _TEST_SH, *args]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return result


class Test_test_sh_functions:
    """
    Check the functions of `test.sh`, which need neither root nor Docker.
    """

    @pytest.mark.parametrize(
        "route,ipv6_route,rc",
        [
            # `docker run --network none`: no IPv4 route, IPv6 only on `lo`.
            (_ROUTE_HEADER, _IPV6_LO, 1),
            # A default route of `eth0`.
            (
                _ROUTE_HEADER
                + "eth0\t00000000\t010011AC\t0003\t0\t0\t0\t00000000\t0"
                "\t0\t0\n",
                _IPV6_LO,
                0,
            ),
            # An IPv6 route of `eth0`.
            (_ROUTE_HEADER, _IPV6_LO + _IPV6_LO.replace("  lo", "eth0"), 0),
            # An unreadable route table counts as a route.
            (None, _IPV6_LO, 0),
            (_ROUTE_HEADER, None, 0),
        ],
    )
    def test1(
        self,
        tmp_path: pathlib.Path,
        route: Optional[str],
        ipv6_route: Optional[str],
        rc: int,
    ) -> None:
        """
        Check `has_network_route`.
        """
        # Prepare inputs.
        paths = []
        for name, text in (("route", route), ("ipv6_route", ipv6_route)):
            path = tmp_path / name
            if text is not None:
                path.write_text(text)
            paths.append(str(path))
        # Run test.
        result = _call_test_sh("has_network_route", *paths)
        # Check outputs.
        assert result.returncode == rc, result.stderr

    @pytest.mark.parametrize(
        "report,rc,expected",
        [
            ({"total_bytes": 10, "too_large": False}, "0", "10"),
            ({"total_bytes": 50, "too_large": True}, "1", "50"),
            # A crash: exit code 1 without `too_large`.
            ({"total_bytes": 50, "too_large": False}, "1", None),
            ({"total_bytes": 50, "too_large": True}, "0", None),
            ({"total_bytes": True, "too_large": False}, "0", None),
            ({"total_bytes": -1, "too_large": False}, "0", None),
            ([], "0", None),
            (None, "0", None),
        ],
    )
    def test2(
        self,
        tmp_path: pathlib.Path,
        report: Any,
        rc: str,
        expected: Optional[str],
    ) -> None:
        """
        Check `read_copy_report` on valid and invalid copy reports.
        """
        # Prepare inputs.
        path = tmp_path / "copy.json"
        path.write_text("not json" if report is None else json.dumps(report))
        # Run test.
        result = _call_test_sh("read_copy_report", str(path), rc)
        # Check outputs.
        if expected is None:
            assert result.returncode != 0
        else:
            assert (result.returncode, result.stdout.strip()) == (0, expected)

    @pytest.mark.parametrize(
        "lines,rc",
        [
            # The mount of `tests/docker-compose.yaml`, as the kernel shows it.
            (
                [
                    (
                        "tmpfs /scratch tmpfs rw,nosuid,nodev,noexec,relatime,"
                        "size=262144k,nr_inodes=20000,mode=755 0 0"
                    )
                ],
                0,
            ),
            # No inode cap, e.g., the default `/dev/shm` of Docker.
            (["shm /scratch tmpfs rw,nosuid,nodev,size=65536k 0 0"], 1),
            # No size cap.
            (["tmpfs /scratch tmpfs rw,nr_inodes=20000 0 0"], 1),
            # A cap of 0 means no cap.
            (["tmpfs /scratch tmpfs rw,size=0,nr_inodes=20000 0 0"], 1),
            (["tmpfs /scratch tmpfs rw,size=262144k,nr_inodes=0 0 0"], 1),
            # Not a `tmpfs`.
            (["overlay /scratch overlay rw,size=1k,nr_inodes=1 0 0"], 1),
            # Another mount point with the same prefix.
            (["tmpfs /scratch2 tmpfs rw,size=1k,nr_inodes=1 0 0"], 1),
            (["tmpfs /scratch/x tmpfs rw,size=1k,nr_inodes=1 0 0"], 1),
            # The mount on top, the last line, has no cap.
            (
                [
                    "tmpfs /scratch tmpfs rw,size=1k,nr_inodes=1 0 0",
                    "overlay /scratch overlay rw 0 0",
                ],
                1,
            ),
            # The mount on top has the caps.
            (
                [
                    "overlay /scratch overlay rw 0 0",
                    "tmpfs /scratch tmpfs rw,size=1k,nr_inodes=1 0 0",
                ],
                0,
            ),
            # No mount at all.
            ([], 1),
        ],
    )
    def test3(self, tmp_path: pathlib.Path, lines: List[str], rc: int) -> None:
        """
        Check `is_bounded_tmpfs` on mount tables.
        """
        # Prepare inputs.
        path = tmp_path / "mounts"
        path.write_text("".join(f"{line}\n" for line in lines))
        # Run test.
        result = _call_test_sh("is_bounded_tmpfs", str(path), "/scratch")
        # Check outputs.
        assert result.returncode == rc, result.stderr


# #############################################################################
# Test_followup_environment
# #############################################################################


_NET_CHECK_ENV_DIR = os.path.join(
    _PROJECT_DIR,
    "experiments",
    "followup_isolation",
    "task",
    "net_check",
    "environment",
)


class Test_followup_environment:
    """
    Check the opt-in `followup` environment of the agent container (`D71`).
    """

    def test1(self) -> None:
        """
        Check that the `followup` template is byte for byte the environment of
        `net_check`, where `C4` was demonstrated for `A5i` and `A7i` (`D70`).
        """
        # Prepare inputs.
        template_dir = fitabuta.ENVIRONMENT_TEMPLATE_DIRS["followup"]
        # Check outputs.
        assert sorted(os.listdir(template_dir)) == [
            "Dockerfile",
            "docker-compose.yaml",
        ]
        for name in ("Dockerfile", "docker-compose.yaml"):
            built = pathlib.Path(template_dir, name).read_bytes()
            demonstrated = pathlib.Path(_NET_CHECK_ENV_DIR, name).read_bytes()
            assert built == demonstrated, name
        assert (
            fitabuta.get_agent_image("followup") == "fin_ts_agents_agents:0.1.0"
        )
        assert fitabuta.get_agent_image("pilot") == fitabuta.get_base_image()

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a `followup` build differs from the default one only in the
        Dockerfile and the compose file of `environment/`.
        """
        # Run test.
        pilot = _build(tmp_path / "pilot")
        followup = _build(tmp_path / "followup", environment="followup")
        # Check outputs.
        assert sorted(pilot["files"]) == sorted(followup["files"])
        changed = sorted(
            path
            for path in pilot["files"]
            if pilot["files"][path] != followup["files"][path]
        )
        assert changed == [
            "fts-01a/environment/Dockerfile",
            "fts-01a/environment/docker-compose.yaml",
        ]
        for name in ("Dockerfile", "docker-compose.yaml"):
            built = tmp_path / "followup" / "fts-01a" / "environment" / name
            demonstrated = pathlib.Path(_NET_CHECK_ENV_DIR, name)
            assert built.read_bytes() == demonstrated.read_bytes(), name
        # The follow-up tree hash names its images; the default one does not.
        assert "agent_image" not in pilot
        assert followup["environment"] == "followup"
        assert followup["agent_image"]["name"] == "fin_ts_agents_agents:0.1.0"
        assert followup["relay_image"]["name"] == fitabuta.RELAY_IMAGE

    def test3(self) -> None:
        """
        Check that the `followup` environment is refused in `tasks/`.
        """
        # Run test.
        with pytest.raises(ValueError, match="--environment"):
            fitabuta.build_tasks(
                fitabuta.TASKS_DIR,
                ["FTS-01A"],
                cases_dir=fitabuta.DEFAULT_CASES_DIR,
                data_dir=fitabuta.DEFAULT_DATA_DIR,
                environment="followup",
            )


# #############################################################################
# Test_exp2_environment
# #############################################################################


_QUAL_EXP2_ENV_DIR = os.path.join(
    _PROJECT_DIR,
    "experiments",
    "exp2_eligibility",
    "task",
    "qual_exec_iso_v2",
    "environment",
)


class Test_exp2_environment:
    """
    Check the opt-in `exp2` environment of the agent container.
    """

    def test1(self) -> None:
        """
        Check that the `exp2` template is byte for byte the environment of
        `qual_exec_iso_v2`, where `C4` was demonstrated for `A8b`.
        """
        # Prepare inputs.
        template_dir = fitabuta.ENVIRONMENT_TEMPLATE_DIRS["exp2"]
        # Check outputs.
        assert sorted(os.listdir(template_dir)) == [
            "Dockerfile",
            "docker-compose.yaml",
        ]
        for name in ("Dockerfile", "docker-compose.yaml"):
            built = pathlib.Path(template_dir, name).read_bytes()
            demonstrated = pathlib.Path(_QUAL_EXP2_ENV_DIR, name).read_bytes()
            assert built == demonstrated, name
        assert fitabuta.get_agent_image("exp2") == "fin_ts_agents_agents:0.2.0"

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an `exp2` build differs from a `followup` one only in the
        Dockerfile of `environment/`.
        """
        # Run test.
        followup = _build(tmp_path / "followup", environment="followup")
        exp2 = _build(tmp_path / "exp2", environment="exp2")
        # Check outputs.
        assert sorted(followup["files"]) == sorted(exp2["files"])
        changed = sorted(
            path
            for path in followup["files"]
            if followup["files"][path] != exp2["files"][path]
        )
        assert changed == ["fts-01a/environment/Dockerfile"]
        assert exp2["environment"] == "exp2"
        assert exp2["agent_image"]["name"] == "fin_ts_agents_agents:0.2.0"
        assert exp2["relay_image"]["name"] == fitabuta.RELAY_IMAGE
