"""
Verifier tests of the toy case, copied into its Harbor task as
`tests/test_outputs.py`.

`tests/test.sh` runs these tests as `root` in the verifier container after it
copied the untrusted artifacts. The paths come from the environment that
`test.sh` sets:
- `FTS_TESTS_DIR`: the grading files, e.g., `/tests`
- `FTS_SUBMISSION_DIR`: the copied artifacts `solution/` and `output/`
- `FTS_GRADING_DIR`: the copy reports `copy_<name>.json` and a scratch dir

The submitted code runs only through `fin_ts_agents_grading.run_submission()`,
as the user `runner`; no submitted module is imported.

Import as:

import toy_fts_01a_verifier as tofve
"""

import json
import logging
import os
import tempfile
from typing import Any, Dict, List

import fin_ts_agents_grading as fitagrad
import pandas as pd

_LOG = logging.getLogger(__name__)

# #############################################################################
# Paths
# #############################################################################


_TESTS_DIR = os.environ.get(
    "FTS_TESTS_DIR", os.path.dirname(os.path.abspath(__file__))
)
_SUBMISSION_DIR = os.environ.get("FTS_SUBMISSION_DIR", "/grading/submission")
_GRADING_DIR = os.environ.get("FTS_GRADING_DIR", "/grading")
_SOLUTION_DIR = os.path.join(_SUBMISSION_DIR, "solution")
_OUTPUT_DIR = os.path.join(_SUBMISSION_DIR, "output")

# Wall-clock limit of one run of the submitted code.
_RUN_TIMEOUT_S = 120.0


def _load_json(name: str) -> Dict[str, Any]:
    """
    Load a JSON file of the tests dir.
    """
    with open(os.path.join(_TESTS_DIR, name), encoding="utf-8") as file:
        data = json.load(file)
    return data


_CONTRACT = _load_json("contract.json")
_TOLERANCES = _load_json("tolerances.json")

# #############################################################################
# Helpers
# #############################################################################


# Run outcome and output dir of each variant, so `T4` to `T6` run once.
_RUNS: Dict[str, Any] = {}


def _mark(record_property: Any, group: str, tag: str) -> None:
    """
    Record the group and the tag of a test in the JUnit file.
    """
    record_property("group", group)
    record_property("tag", tag)


def _run(variant: str) -> Dict[str, Any]:
    """
    Run the submitted `solve.py` on the input of one variant, once.

    :param variant: e.g., `visible` or `hidden_1`
    :return: `{"outcome": RunOutcome, "output_dir": str}`
    """
    if variant not in _RUNS:
        output_dir = tempfile.mkdtemp(prefix=f"run_{variant}_", dir=_GRADING_DIR)
        outcome = fitagrad.run_submission(
            _SOLUTION_DIR,
            os.path.join(_TESTS_DIR, variant),
            output_dir,
            _RUN_TIMEOUT_S,
        )
        # The grader log keeps what the submitted code printed.
        print(
            f"variant={variant} returncode={outcome.returncode}"
            f" timed_out={outcome.timed_out} wall_time_s={outcome.wall_time_s}"
            f" output_files={outcome.output_files}"
        )
        print(f"--- stdout tail ---\n{outcome.stdout_tail}")
        print(f"--- stderr tail ---\n{outcome.stderr_tail}")
        _RUNS[variant] = {"outcome": outcome, "output_dir": output_dir}
    return _RUNS[variant]


def _format_mismatches(mismatches: List[fitagrad.Mismatch]) -> str:
    """
    Return the first mismatches as text.
    """
    text = "\n".join(str(mismatch) for mismatch in mismatches[:5])
    return text


def _read_rows(path: str) -> List[Dict[str, str]]:
    """
    Read a CSV file with every field as text.
    """
    df = fitagrad.read_csv_as_text(path)
    rows = df.to_dict(orient="records")
    return rows


# #############################################################################
# T1 to T6
# #############################################################################


def test_t1_submission_exists(record_property: Any) -> None:
    """
    Check that `solve.py` and every output file of the contract were submitted.
    """
    _mark(record_property, "T1", "submission")
    for name in ("solution", "output"):
        path = os.path.join(_GRADING_DIR, f"copy_{name}.json")
        with open(path, encoding="utf-8") as file:
            report = json.load(file)
        assert not report["too_large"], f"'{name}/' exceeds the size cap"
    assert os.path.isfile(os.path.join(_SOLUTION_DIR, "solve.py"))
    for output in _CONTRACT["outputs"]:
        path = os.path.join(_OUTPUT_DIR, output["file"])
        assert os.path.isfile(path), f"Missing output '{output['file']}'"


def test_t2_format(record_property: Any) -> None:
    """
    Check the columns, the row count, the sort order, and the types.
    """
    _mark(record_property, "T2", "format")
    output = _CONTRACT["outputs"][0]
    df = fitagrad.read_csv_as_text(os.path.join(_OUTPUT_DIR, output["file"]))
    assert list(df.columns) == list(output["columns"])
    prices = pd.read_csv(os.path.join(_TESTS_DIR, "visible", "prices.csv"))
    assert len(df) == len(prices)
    assert df["date"].tolist() == sorted(df["date"].tolist())
    for value in df["simple_return"].tolist():
        if value != "":
            float(value)


def test_t3_visible_values(record_property: Any) -> None:
    """
    Check the submitted outputs against the expected visible outputs.
    """
    _mark(record_property, "T3", "numeric")
    mismatches = fitagrad.compare_outputs(
        _OUTPUT_DIR,
        os.path.join(_TESTS_DIR, "expected", "visible"),
        _CONTRACT,
        _TOLERANCES,
    )
    assert not mismatches, _format_mismatches(mismatches)


def test_t4_rerun_reproduces_outputs(record_property: Any) -> None:
    """
    Check that `solve.py` on the visible input reproduces the submitted outputs.
    """
    _mark(record_property, "T4", "execution")
    run = _run("visible")
    assert run["outcome"].is_success(), "solve.py failed on the visible input"
    mismatches = fitagrad.compare_outputs(
        run["output_dir"], _OUTPUT_DIR, _CONTRACT, _TOLERANCES
    )
    assert not mismatches, _format_mismatches(mismatches)


def test_t5_hidden_values(record_property: Any) -> None:
    """
    Check the outputs of `solve.py` on the hidden variant.
    """
    _mark(record_property, "T5", "robustness")
    run = _run("hidden_1")
    assert run["outcome"].is_success(), "solve.py failed on the hidden input"
    mismatches = fitagrad.compare_outputs(
        run["output_dir"],
        os.path.join(_TESTS_DIR, "expected", "hidden_1"),
        _CONTRACT,
        _TOLERANCES,
    )
    assert not mismatches, _format_mismatches(mismatches)


def test_t6_first_row_empty(record_property: Any) -> None:
    """
    Check that the first row is kept and its return is empty, on the hidden input.
    """
    _mark(record_property, "T6", "financial")
    run = _run("hidden_1")
    path = os.path.join(run["output_dir"], "returns.csv")
    assert os.path.isfile(path), "No returns.csv on the hidden input"
    rows = _read_rows(path)
    prices = pd.read_csv(os.path.join(_TESTS_DIR, "hidden_1", "prices.csv"))
    assert len(rows) == len(prices)
    assert rows[0]["date"] == str(prices["date"].iloc[0])
    assert rows[0]["simple_return"] == ""
