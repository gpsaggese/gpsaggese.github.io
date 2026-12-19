"""
Test the expected-output executable on the toy case.

In the benchmark image, as `root`, the toy reference and check run as `runner`.

Import as:

import test.test_fin_ts_agents_make_expected as ttfamaex
"""

import json
import logging
import pathlib
from typing import Tuple

import fin_ts_agents_make_expected as fitamaex
import fin_ts_agents_toy_case as fitatoca
import pytest

_LOG = logging.getLogger(__name__)


def _make_data(tmp_path: pathlib.Path, check_code: str) -> Tuple[str, str]:
    """
    Write the toy case and generate its inputs.

    :return: the cases dir and the data dir
    """
    cases_dir = fitatoca.write_toy_case(tmp_path, check_code=check_code)
    data_dir = str(tmp_path / "data")
    args = [
        "--cases_dir",
        cases_dir,
        "--output_dir",
        data_dir,
        "--log_level",
        "WARNING",
    ]
    result = fitatoca.run_executable("fin_ts_agents_generate_data.py", args)
    assert result.returncode == 0, result.stderr
    return cases_dir, data_dir


def _make_expected(cases_dir: str, data_dir: str):
    """
    Run the executable on the toy case.
    """
    args = [
        "--cases_dir",
        cases_dir,
        "--data_dir",
        data_dir,
        "--log_level",
        "WARNING",
    ]
    return fitatoca.run_executable("fin_ts_agents_make_expected.py", args)


# #############################################################################
# Test_measure_gaps
# #############################################################################


class Test_measure_gaps:
    """
    Check the gaps and the tolerance margins between 2 output dirs.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check the largest gaps, the smallest margin, and an exact column.
        """
        # Prepare inputs.
        contract = {"outputs": [{"file": "r.csv"}, {"file": "m.json"}]}
        tolerances = {
            "files": {
                "r.csv": {
                    "ret": {"rtol": 1e-3, "atol": 0.0},
                    "vol": {"rtol": 1e-3, "atol": 0.0},
                },
                "m.json": {"sharpe": {"rtol": 0.0, "atol": 1e-3}},
            }
        }
        actual_dir = tmp_path / "actual"
        expected_dir = tmp_path / "expected"
        actual_dir.mkdir()
        expected_dir.mkdir()
        (actual_dir / "r.csv").write_text("ret,vol\n,1\n0.1000001,2\n")
        (expected_dir / "r.csv").write_text("ret,vol\n,1\n0.1,2\n")
        (actual_dir / "m.json").write_text('{"sharpe": 1.00001}')
        (expected_dir / "m.json").write_text('{"sharpe": 1.0}')
        # Run test.
        gaps = fitamaex.measure_gaps(
            str(actual_dir), str(expected_dir), contract, tolerances
        )
        # Check outputs.
        ret = gaps["r.csv"]["ret"]
        assert ret["max_abs_gap"] == pytest.approx(1e-7, rel=1e-6)
        assert ret["max_rel_gap"] == pytest.approx(1e-6, rel=1e-6)
        assert ret["min_margin"] == pytest.approx(1000.0, rel=1e-6)
        assert gaps["r.csv"]["vol"] == {
            "max_abs_gap": 0.0,
            "max_rel_gap": 0.0,
            "min_margin": float("inf"),
        }
        assert gaps["m.json"]["sharpe"]["min_margin"] == pytest.approx(
            100.0, rel=1e-6
        )


# #############################################################################
# Test_make_expected
# #############################################################################


class Test_make_expected:
    """
    Check the executable end to end: the expected outputs and the gaps.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an agreeing check writes the expected outputs and the gaps.
        """
        # Prepare inputs.
        cases_dir, data_dir = _make_data(tmp_path, fitatoca.CHECK_CODE)
        # Run test.
        result = _make_expected(cases_dir, data_dir)
        # Check outputs.
        assert result.returncode == 0, result.stdout + result.stderr
        assert (
            result.stdout == "make_expected: 1 of 1 cases written, 0 problems\n"
        )
        for variant, n_rows in (("visible", 20), ("hidden_1", 30)):
            path = pathlib.Path(
                data_dir, "fts_01a", "expected", variant, "returns.csv"
            )
            lines = path.read_text().splitlines()
            assert lines[:2] == ["date,simple_return", "2026-01-05,"]
            assert len(lines) == n_rows + 1
        gaps = json.loads(
            pathlib.Path(data_dir, "expected_gaps.json").read_text()
        )
        assert sorted(gaps["FTS-01A"]) == ["hidden_1", "visible"]
        column = gaps["FTS-01A"]["visible"]["returns.csv"]["simple_return"]
        assert sorted(column) == ["max_abs_gap", "max_rel_gap", "min_margin"]
        manifest = json.loads(
            pathlib.Path(data_dir, "verification_manifest.json").read_text()
        )
        entry = manifest["cases"]["FTS-01A"]["visible"]["returns.csv"]
        assert entry["rows"] == 20
        assert len(entry["sha256"]) == 64

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a disagreeing check fails and writes no expected output.
        """
        # Prepare inputs.
        cases_dir, data_dir = _make_data(tmp_path, fitatoca.WRONG_CHECK_CODE)
        # Run test.
        result = _make_expected(cases_dir, data_dir)
        # Check outputs.
        assert result.returncode == 1
        lines = result.stdout.splitlines()
        assert lines[0].startswith("- FTS-01A visible: check differs: Mismatch(")
        assert lines[-1].startswith("make_expected: 0 of 1 cases written,")
        assert not pathlib.Path(data_dir, "fts_01a", "expected").exists()
        assert not pathlib.Path(data_dir, "expected_gaps.json").exists()


# #############################################################################
# Test_check_verification_manifest
# #############################################################################


class Test_check_verification_manifest:
    """
    Check that `--check` compares the expected outputs with the private
    verification manifest (`D52`).
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a changed expected output fails the check.
        """
        # Prepare inputs.
        cases_dir, data_dir = _make_data(tmp_path, fitatoca.CHECK_CODE)
        result = _make_expected(cases_dir, data_dir)
        assert result.returncode == 0, result.stdout + result.stderr
        args = ["--data_dir", data_dir, "--check"]
        before = fitatoca.run_executable("fin_ts_agents_make_expected.py", args)
        path = pathlib.Path(
            data_dir, "fts_01a", "expected", "visible", "returns.csv"
        )
        path.write_text(path.read_text() + "2026-12-31,0.0\n")
        # Run test.
        after = fitatoca.run_executable("fin_ts_agents_make_expected.py", args)
        # Check outputs.
        assert before.returncode == 0, before.stdout
        assert after.returncode == 1
        lines = after.stdout.splitlines()
        assert lines[0].startswith("- FTS-01A visible returns.csv: recorded=")
        assert lines[-1] == "check: 1 problems"

    def test2(self) -> None:
        """
        Check that the committed expected outputs match the committed manifest.
        """
        # Prepare inputs.
        data_dir = str(pathlib.Path(fitamaex.__file__).parent / "data")
        # Run test.
        problems = fitamaex.check_verification_manifest(data_dir)
        # Check outputs.
        assert problems == []
