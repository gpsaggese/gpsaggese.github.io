"""
Test the format checker that each task ships as `/app/check_format.py`.

Import as:

import test.test_fin_ts_agents_check_format as ttfachfo
"""

import json
import logging
import os
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Optional

import fin_ts_agents_check_format as fitachfo

_LOG = logging.getLogger(__name__)

_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "fin_ts_agents_check_format.py",
)

# A contract as the agent sees it in `/app/contract.json`.
_CONTRACT: Dict[str, Any] = {
    "schema_version": 1,
    "case_id": "FTS-01A",
    "outputs": [
        {
            "file": "returns.csv",
            "columns": {"date": "date", "simple_return": "float"},
            "rows": "same_as:prices.csv",
            "sort_by": ["date"],
            "nullable": ["simple_return"],
        },
        {
            "file": "summary.json",
            "columns": {
                "n_rows": "int",
                "mean_return": "float",
                "counts": "object",
            },
            "rows": "",
            "sort_by": [],
            "nullable": [],
        },
    ],
}

_PRICES_CSV = "date,close\n2026-01-02,100.0\n2026-01-05,101.0\n2026-01-06,99.5\n"

_RETURNS_CSV = "date,simple_return\n2026-01-02,\n2026-01-05,0.01\n2026-01-06,-0.0148514851\n"

_SUMMARY: Dict[str, Any] = {"n_rows": 3, "mean_return": -0.0024, "counts": {}}


def _write_dirs(
    root: pathlib.Path,
    *,
    returns_csv: Optional[str] = _RETURNS_CSV,
    summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Write an input dir, an output dir, and the contract under `root`.

    :param returns_csv: text of `returns.csv`; None to leave the file out
    :param summary: content of `summary.json`; None for the good summary
    :return: the paths of `input_dir`, `output_dir`, and `contract`
    """
    input_dir = root / "input"
    output_dir = root / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    (input_dir / "prices.csv").write_text(_PRICES_CSV, encoding="utf-8")
    if returns_csv is not None:
        (output_dir / "returns.csv").write_text(returns_csv, encoding="utf-8")
    summary = _SUMMARY if summary is None else summary
    (output_dir / "summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    contract_path = root / "contract.json"
    contract_path.write_text(json.dumps(_CONTRACT), encoding="utf-8")
    paths = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "contract": str(contract_path),
    }
    return paths


# #############################################################################
# Test_check_output_dir
# #############################################################################


class Test_check_output_dir:
    """
    Check that the checker accepts a good output dir and names each defect.
    """

    def helper(
        self,
        tmp_path: pathlib.Path,
        expected: List[str],
        *,
        returns_csv: Optional[str] = _RETURNS_CSV,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Write the dirs, run the checker, and compare all the problems.
        """
        paths = _write_dirs(tmp_path, returns_csv=returns_csv, summary=summary)
        actual = fitachfo.check_output_dir(
            _CONTRACT, paths["output_dir"], paths["input_dir"]
        )
        assert actual == expected

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a good output dir, with an empty nullable field, passes.
        """
        self.helper(tmp_path, [])

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a missing output file is reported.
        """
        expected = ["returns.csv: missing in the output dir"]
        self.helper(tmp_path, expected, returns_csv=None)

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a wrong header is reported.
        """
        returns_csv = (
            "date,return\n2026-01-02,\n2026-01-05,0.01\n2026-01-06,0.02\n"
        )
        expected = [
            (
                "returns.csv: columns ['date', 'return'] differ from the contract"
                " ['date', 'simple_return']"
            )
        ]
        self.helper(tmp_path, expected, returns_csv=returns_csv)

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a non-float, a NaN, and a bad date are reported per field.
        """
        returns_csv = "date,simple_return\n2026-01-02,nan\n2026/01/05,0.01\n2026-01-06,abc\n"
        expected = [
            (
                "returns.csv: line 2 column 'simple_return': 'nan' is not a finite"
                " float; write an undefined value as an empty field"
            ),
            (
                "returns.csv: line 3 column 'date': '2026/01/05' is not a date"
                " YYYY-MM-DD"
            ),
            (
                "returns.csv: line 4 column 'simple_return': could not convert"
                " string to float: 'abc'"
            ),
        ]
        self.helper(tmp_path, expected, returns_csv=returns_csv)

    def test5(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a wrong row count is reported against the input file.
        """
        returns_csv = "date,simple_return\n2026-01-05,0.01\n2026-01-06,0.02\n"
        expected = [
            (
                "returns.csv: 2 data rows, expected 3, one per data row of input"
                " 'prices.csv'"
            )
        ]
        self.helper(tmp_path, expected, returns_csv=returns_csv)

    def test6(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a duplicate date breaks the strictly increasing sort order.
        """
        returns_csv = (
            "date,simple_return\n2026-01-02,\n2026-01-05,0.01\n2026-01-05,0.02\n"
        )
        expected = [
            (
                "returns.csv: line 4 is not after line 3 in the strictly"
                " increasing order of ['date']"
            )
        ]
        self.helper(tmp_path, expected, returns_csv=returns_csv)

    def test7(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an empty field in a non-nullable column is reported.
        """
        returns_csv = "date,simple_return\n2026-01-02,\n,0.01\n2026-01-06,0.02\n"
        expected = [
            (
                "returns.csv: line 3 column 'date' is empty, but the column is not"
                " nullable"
            )
        ]
        self.helper(tmp_path, expected, returns_csv=returns_csv)

    def test8(self, tmp_path: pathlib.Path) -> None:
        """
        Check that JSON keys with a wrong type, missing, or extra are reported.
        """
        summary = {"n_rows": 3.0, "mean_return": None, "extra": 1}
        expected = [
            "summary.json: missing keys ['counts']",
            "summary.json: unexpected keys ['extra']",
            "summary.json: key 'n_rows' is not an int",
            (
                "summary.json: key 'mean_return' is null, but the key is not"
                " nullable"
            ),
        ]
        self.helper(tmp_path, expected, summary=summary)


# #############################################################################
# Test_main
# #############################################################################


class Test_main:
    """
    Run the checker as a script, as the agent does in its container.
    """

    def helper(self, paths: Dict[str, str]) -> subprocess.CompletedProcess:
        """
        Run the script on the dirs and return the completed process.
        """
        cmd = [
            sys.executable,
            _SCRIPT,
            "--output_dir",
            paths["output_dir"],
            "--input_dir",
            paths["input_dir"],
            "--contract",
            paths["contract"],
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return result

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a good output dir exits with 0 and says that values are not
        compared.
        """
        # Prepare inputs.
        paths = _write_dirs(tmp_path)
        # Prepare outputs.
        expected = (
            "OK: the 2 output files match the format of the contract\n"
            "This check does not compare any value with the expected one\n"
        )
        # Run test.
        result = self.helper(paths)
        # Check outputs.
        assert (result.returncode, result.stdout) == (0, expected)

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a bad output dir exits with 1 and lists the problems.
        """
        # Prepare inputs.
        paths = _write_dirs(tmp_path, returns_csv=None)
        # Prepare outputs.
        expected = (
            "FAIL: 1 format problems\n- returns.csv: missing in the output dir\n"
        )
        # Run test.
        result = self.helper(paths)
        # Check outputs.
        assert (result.returncode, result.stdout) == (1, expected)
