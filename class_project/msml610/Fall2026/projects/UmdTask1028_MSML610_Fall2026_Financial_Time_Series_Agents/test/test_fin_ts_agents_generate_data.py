"""
Test the data executable end to end on a toy case.

Import as:

import test.test_fin_ts_agents_generate_data as ttfagda
"""

import hashlib
import json
import logging
import os
import pathlib
import subprocess
from typing import Dict, List

import fin_ts_agents_toy_case as fitatoca

_LOG = logging.getLogger(__name__)


def _run(
    cases_dir: str, output_dir: str, *extra: str
) -> subprocess.CompletedProcess:
    """
    Run the executable on the toy case.
    """
    args = [
        "--cases_dir",
        cases_dir,
        "--output_dir",
        output_dir,
        "--log_level",
        "WARNING",
        *extra,
    ]
    return fitatoca.run_executable("fin_ts_agents_generate_data.py", args)


def _hash_tree(root: str) -> Dict[str, str]:
    """
    Return the SHA-256 of every file under `root`, by relative path.
    """
    hashes = {}
    for dir_path, _, file_names in os.walk(root):
        for file_name in file_names:
            path = os.path.join(dir_path, file_name)
            with open(path, "rb") as file:
                digest = hashlib.sha256(file.read()).hexdigest()
            hashes[os.path.relpath(path, root)] = digest
    return hashes


# #############################################################################
# Test_generate_data
# #############################################################################


class Test_generate_data:
    """
    Check the generated files, the manifest, and the `--check` mode.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check the generated files and the manifest schema.
        """
        # Prepare inputs.
        cases_dir = fitatoca.write_toy_case(tmp_path)
        output_dir = str(tmp_path / "data")
        # Prepare outputs.
        expected_files = [
            "fts_01a/hidden_1/params.json",
            "fts_01a/hidden_1/prices.csv",
            "fts_01a/visible/params.json",
            "fts_01a/visible/prices.csv",
            "manifest.json",
        ]
        # Run test.
        result = _run(cases_dir, output_dir)
        # Check outputs.
        assert result.returncode == 0, result.stderr
        hashes = _hash_tree(output_dir)
        assert sorted(hashes) == expected_files
        with open(
            os.path.join(output_dir, "manifest.json"), encoding="utf-8"
        ) as f:
            manifest = json.load(f)
        assert sorted(manifest) == [
            "cases",
            "data_version",
            "master_seed",
            "schema_version",
            "versions",
        ]
        assert sorted(manifest["versions"]) == ["numpy", "pandas", "python"]
        visible = manifest["cases"]["FTS-01A"]["variants"]["visible"]
        assert visible["seed"] == [20261203, 1, 0]
        assert visible["files"]["prices.csv"]["rows"] == 20
        assert (
            visible["files"]["prices.csv"]["sha256"]
            == hashes["fts_01a/visible/prices.csv"]
        )
        hidden = manifest["cases"]["FTS-01A"]["variants"]["hidden_1"]
        assert hidden["files"]["prices.csv"]["rows"] == 30

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that 2 runs write the same bytes, and that the visible and hidden
        prices differ.
        """
        # Prepare inputs.
        cases_dir = fitatoca.write_toy_case(tmp_path)
        first_dir = str(tmp_path / "first")
        second_dir = str(tmp_path / "second")
        # Run test.
        _run(cases_dir, first_dir)
        _run(cases_dir, second_dir)
        # Check outputs.
        first = _hash_tree(first_dir)
        assert first == _hash_tree(second_dir)
        with open(os.path.join(first_dir, "fts_01a/visible/prices.csv")) as file:
            visible_lines = file.read().splitlines()
        with open(
            os.path.join(first_dir, "fts_01a/hidden_1/prices.csv")
        ) as file:
            hidden_lines = file.read().splitlines()
        assert visible_lines[:2] == ["date,close", "2026-01-05,100"]
        assert visible_lines[2:20] != hidden_lines[2:20]

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `--check` passes on fresh data and names a tampered file.
        """
        # Prepare inputs.
        cases_dir = fitatoca.write_toy_case(tmp_path)
        output_dir = str(tmp_path / "data")
        _run(cases_dir, output_dir)
        # Prepare outputs.
        expected_lines: List[str] = [
            "- FTS-01A hidden_1: 'prices.csv' on disk differs from the manifest",
            "check: 1 problems in 1 cases",
        ]
        # Run test.
        clean = _run(cases_dir, output_dir, "--check")
        path = os.path.join(output_dir, "fts_01a", "hidden_1", "prices.csv")
        with open(path, "a", encoding="utf-8") as file:
            file.write("2027-01-01,1\n")
        tampered = _run(cases_dir, output_dir, "--check")
        # Check outputs.
        assert (clean.returncode, clean.stdout) == (
            0,
            "check: 0 problems in 1 cases\n",
        )
        assert tampered.returncode == 1
        assert tampered.stdout.splitlines() == expected_lines


# #############################################################################
# Test_master_seed
# #############################################################################


class Test_master_seed:
    """
    Check the opt-in private master seed of the follow-up (`D70`).
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a private seed changes the data and that `--check` needs it.
        """
        # Prepare inputs.
        cases_dir = fitatoca.write_toy_case(tmp_path)
        seed_file = tmp_path / "master_seed.txt"
        seed_file.write_text("123456789012345678901234567890\n")
        public_dir = str(tmp_path / "public")
        private_dir = str(tmp_path / "private")
        # Run test.
        public = _run(cases_dir, public_dir)
        private = _run(
            cases_dir, private_dir, "--master_seed_file", str(seed_file)
        )
        check_with_seed = _run(
            cases_dir,
            private_dir,
            "--check",
            "--master_seed_file",
            str(seed_file),
        )
        check_without_seed = _run(cases_dir, private_dir, "--check")
        # Check outputs.
        assert public.returncode == 0, public.stderr
        assert private.returncode == 0, private.stderr
        with open(
            os.path.join(private_dir, "manifest.json"), encoding="utf-8"
        ) as f:
            manifest = json.load(f)
        assert manifest["master_seed"] == 123456789012345678901234567890
        visible = manifest["cases"]["FTS-01A"]["variants"]["visible"]
        assert visible["seed"] == [123456789012345678901234567890, 1, 0]
        public_hashes = _hash_tree(public_dir)
        private_hashes = _hash_tree(private_dir)
        name = "fts_01a/visible/prices.csv"
        assert public_hashes[name] != private_hashes[name]
        assert check_with_seed.returncode == 0, check_with_seed.stdout
        assert check_without_seed.returncode == 1

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a private seed never writes inside the project dir.
        """
        # Prepare inputs.
        cases_dir = fitatoca.write_toy_case(tmp_path)
        seed_file = tmp_path / "master_seed.txt"
        seed_file.write_text("42\n")
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(project_dir, "tmp.test_private_seed")
        # Run test.
        result = _run(
            cases_dir, output_dir, "--master_seed_file", str(seed_file)
        )
        # Check outputs.
        assert result.returncode != 0
        assert "writes only outside" in result.stderr
        assert not os.path.exists(output_dir)
