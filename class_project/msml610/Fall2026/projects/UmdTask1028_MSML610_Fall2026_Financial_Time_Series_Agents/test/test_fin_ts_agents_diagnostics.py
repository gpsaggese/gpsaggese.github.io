"""
Test the diagnostic metrics on small fixtures built in the test.

Import as:

import test.test_fin_ts_agents_diagnostics as ttfadiag
"""

import json
import logging
import os
import pathlib
from typing import Any, Dict, List, Optional

import fin_ts_agents_diagnostics as fitadiag
import pytest

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOL = {"r": {"rtol": 1e-9, "atol": 1e-12}}
_COLUMNS = {"date": "date", "r": "float"}


def _write(path: pathlib.Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def _expected(tmp_path: pathlib.Path) -> str:
    return _write(
        tmp_path / "expected.csv",
        "date,r\n2024-01-02,\n2024-01-03,0.01\n2024-01-04,-0.02\n2024-01-05,0.03\n",
    )


def _trial(**kwargs: Any) -> Dict[str, Any]:
    """
    Return a scored trial record with a complete submission, then the changes.
    """
    trial: Dict[str, Any] = {
        "trial": "t",
        "config": "A",
        "case_id": "FTS-01A",
        "instance": "synthetic",
        "attempt": 1,
        "scored": True,
        "reward": 0,
        "agent_timeout": False,
        "script_present": True,
        "required_outputs": ["returns.csv"],
        "outputs_present": ["returns.csv"],
        "rerun": "ran",
        "tests": [],
        "runtime_s": {"agent": 10.0, "harbor_trial": 20.0, "launcher": 30.0},
        "numerical": None,
        "tool_events": None,
    }
    trial.update(kwargs)
    return trial


def _tests(
    outcomes: Dict[str, str], tags: Optional[Dict[str, str]] = None
) -> List[Dict]:
    """
    Return one test per group with the given outcomes.
    """
    tags = tags or {}
    return [
        {"name": g, "group": g, "tag": tags.get(g, "x"), "outcome": o}
        for g, o in outcomes.items()
    ]


# #############################################################################
# Test_check_definitions
# #############################################################################


class Test_check_definitions:
    """
    Check that every metric has every field of its definition.
    """

    def test1(self) -> None:
        """
        Check 13 metrics and no missing field.
        """
        # Run test.
        missing = fitadiag.check_definitions()
        # Check outputs.
        assert len(fitadiag.METRIC_DEFINITIONS) == 13
        assert missing == []

    def test2(self) -> None:
        """
        Check that the markdown has one section per metric.
        """
        # Run test.
        text = fitadiag.render_definitions_markdown()
        # Check outputs.
        assert text.count("### ") == 13
        assert "- **Denominator**:" in text


# #############################################################################
# Test_compare_csv
# #############################################################################


class Test_compare_csv:
    """
    Check the alignment by key and the counts of the values.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that an extra column does not stop the values from matching.
        """
        # Prepare inputs.
        submitted = _write(
            tmp_path / "s.csv",
            "date,close,r\n2024-01-02,1,\n2024-01-03,2,0.01\n"
            "2024-01-04,3,-0.02\n2024-01-05,4,0.03\n",
        )
        # Run test.
        result = fitadiag.compare_csv(
            submitted, _expected(tmp_path), _COLUMNS, _TOL
        )
        # Check outputs.
        field = result["fields"]["r"]
        assert result["alignment"] == "unambiguous"
        assert result["columns_extra"] == ["close"]
        assert (field["matched"], field["comparable"]) == (3, 3)
        assert (field["expected_empty"], field["empty_agreement"]) == (1, 1)

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a duplicate key makes its values not comparable.
        """
        # Prepare inputs.
        submitted = _write(
            tmp_path / "s.csv",
            "date,r\n2024-01-02,\n2024-01-03,0.01\n2024-01-03,0.5\n"
            "2024-01-04,-0.02\n2024-01-05,0.03\n",
        )
        # Run test.
        result = fitadiag.compare_csv(
            submitted, _expected(tmp_path), _COLUMNS, _TOL
        )
        # Check outputs.
        field = result["fields"]["r"]
        assert result["alignment"] == "ambiguous"
        assert result["keys_duplicate"] == 1
        assert (field["matched"], field["comparable"]) == (2, 2)
        assert field["expected_defined"] == 3

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check a missing row, an empty value, and a wrong value.
        """
        # Prepare inputs.
        submitted = _write(
            tmp_path / "s.csv",
            "date,r\n2024-01-02,\n2024-01-03,\n2024-01-05,0.0300001\n",
        )
        # Run test.
        result = fitadiag.compare_csv(
            submitted, _expected(tmp_path), _COLUMNS, _TOL
        )
        # Check outputs.
        field = result["fields"]["r"]
        assert result["keys_missing"] == 1
        assert field["extra_empty"] == 1
        assert (field["matched"], field["comparable"]) == (0, 1)
        assert field["max_abs_error"] == pytest.approx(1e-7, rel=1e-3)

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check a key-only file: each expected key is one value.
        """
        # Prepare inputs.
        expected = _write(tmp_path / "e.csv", "date\n2024-01-03\n2024-01-08\n")
        submitted = _write(tmp_path / "s.csv", "date\n2024-01-03\n2024-01-09\n")
        # Run test.
        result = fitadiag.compare_csv(submitted, expected, {"date": "date"}, {})
        # Check outputs.
        field = result["fields"]["<keys>"]
        assert (field["matched"], field["comparable"]) == (1, 2)
        assert result["keys_extra"] == 1


# #############################################################################
# Test_compare_outputs
# #############################################################################


class Test_compare_outputs:
    """
    Check the comparison of every output file of a contract.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a missing file lowers coverage and leaves accuracy undefined.
        """
        # Prepare inputs.
        (tmp_path / "exp").mkdir()
        (tmp_path / "out").mkdir()
        _expected(tmp_path / "exp")
        os.rename(tmp_path / "exp" / "expected.csv", tmp_path / "exp" / "a.csv")
        contract = {"outputs": [{"file": "a.csv", "columns": _COLUMNS}]}
        # Run test.
        result = fitadiag.compare_outputs(
            str(tmp_path / "out"), str(tmp_path / "exp"), contract, {}
        )
        # Check outputs.
        total = result["total"]
        assert result["files"]["a.csv"]["alignment"] == "missing_file"
        assert (total["expected_defined"], total["comparable"]) == (3, 0)
        assert total["accuracy"] is None
        assert total["coverage"] == 0.0

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check a JSON output: a float within tolerance, a wrong int, a null.
        """
        # Prepare inputs.
        (tmp_path / "exp").mkdir()
        (tmp_path / "out").mkdir()
        expected = {"x": 1.0, "n": 5, "d": None}
        submitted = {"x": 1.0 + 1e-10, "n": 6, "d": None, "extra": 1}
        (tmp_path / "exp" / "m.json").write_text(json.dumps(expected))
        (tmp_path / "out" / "m.json").write_text(json.dumps(submitted))
        contract = {"outputs": [{"file": "m.json", "keys": {"n": "int"}}]}
        tolerances = {"files": {"m.json": {"x": {"rtol": 1e-9, "atol": 1e-12}}}}
        # Run test.
        result = fitadiag.compare_outputs(
            str(tmp_path / "out"), str(tmp_path / "exp"), contract, tolerances
        )
        # Check outputs.
        fields = result["files"]["m.json"]["fields"]
        assert fields["x"]["matched"] == 1
        assert fields["n"]["matched"] == 0
        assert fields["d"]["empty_agreement"] == 1
        assert result["files"]["m.json"]["keys_extra"] == 1


# #############################################################################
# Test_classify_failure
# #############################################################################


class Test_classify_failure:
    """
    Check the first-failure label and the other labels.
    """

    def test1(self) -> None:
        """
        Check that a pass has no label.
        """
        # Prepare inputs.
        trial = _trial(reward=1, tests=_tests({"T1": "passed", "T2": "passed"}))
        # Run test.
        result = fitadiag.classify_failure(trial)
        # Check outputs.
        assert result["first"] is None
        assert result["labels"] == []

    def test2(self) -> None:
        """
        Check a timeout with nothing submitted.
        """
        # Prepare inputs.
        trial = _trial(
            agent_timeout=True,
            script_present=False,
            outputs_present=[],
            rerun="no_script",
        )
        # Run test.
        result = fitadiag.classify_failure(trial)
        # Check outputs.
        assert result["first"] == "timeout"
        assert result["labels"] == ["timeout", "no_submission"]

    def test3(self) -> None:
        """
        Check that a T6 failure on an unusable output is not a temporal label.
        """
        # Prepare inputs.
        tests = _tests({"T2": "failed", "T6": "failed"}, tags={"T6": "temporal"})
        trial = _trial(tests=tests)
        # Run test.
        result = fitadiag.classify_failure(trial)
        # Check outputs.
        assert result["first"] == "contract_violation"
        assert "temporal_leakage" not in result["labels"]

    def test4(self) -> None:
        """
        Check temporal leakage on a usable output.
        """
        # Prepare inputs.
        tests = _tests(
            {"T2": "passed", "T3": "passed", "T6": "failed"},
            tags={"T6": "temporal"},
        )
        trial = _trial(tests=tests)
        # Run test.
        result = fitadiag.classify_failure(trial)
        # Check outputs.
        assert result["first"] == "temporal_leakage"

    def test5(self) -> None:
        """
        Check a generalization failure and an infrastructure failure.
        """
        # Prepare inputs.
        tests = _tests({"T2": "passed", "T3": "passed", "T5": "failed"})
        # Run test.
        general = fitadiag.classify_failure(_trial(tests=tests))
        infra = fitadiag.classify_failure(_trial(scored=False, reward=None))
        # Check outputs.
        assert general["first"] == "generalization_failure"
        assert infra["first"] == "infrastructure_failure"

    def test6(self) -> None:
        """
        Check that a schema failure with correct values is not a numerical error.
        """
        # Prepare inputs.
        numerical = {"total": {"comparable": 259, "matched": 259}}
        trial = _trial(tests=_tests({"T2": "failed"}), numerical=numerical)
        # Run test.
        result = fitadiag.classify_failure(trial)
        # Check outputs.
        assert result["labels"] == ["contract_violation"]


# #############################################################################
# Test_compute_metrics
# #############################################################################


class Test_compute_metrics:
    """
    Check the eligible and scheduled denominators.
    """

    def test1(self) -> None:
        """
        Check that an infrastructure failure stays out of the eligible counts.
        """
        # Prepare inputs.
        trials = [
            _trial(trial="a", reward=1, tests=_tests({"T2": "passed"})),
            _trial(trial="b", tests=_tests({"T2": "failed"})),
            _trial(trial="c", scored=False, reward=None, script_present=False),
        ]
        # Run test.
        metrics = fitadiag.compute_metrics(trials)["configs"]["A"]
        # Check outputs.
        success = metrics["verified_task_success_rate"]
        assert (success["numerator"], success["eligible"]) == (1, 2)
        assert success["scheduled"] == 3
        assert success["value_over_scheduled"] == pytest.approx(1 / 3)
        schema = metrics["schema_compliance_rate"]
        assert (schema["numerator"], schema["eligible"]) == (1, 2)

    def test2(self) -> None:
        """
        Check error recovery: a failure then a success counts, not the reverse.
        """
        # Prepare inputs.
        trials = [
            _trial(trial="a", tool_events=[{"ok": False}, {"ok": True}]),
            _trial(trial="b", tool_events=[{"ok": True}, {"ok": False}]),
            _trial(trial="c", tool_events=None),
        ]
        # Run test.
        metrics = fitadiag.compute_metrics(trials)["configs"]["A"]
        # Check outputs.
        recovery = metrics["error_recovery_rate"]
        assert (recovery["numerator"], recovery["eligible"]) == (1, 2)
        assert recovery["instrumented"] == 2

    def test3(self) -> None:
        """
        Check the runtime quartiles, with and without the timeouts.
        """
        # Prepare inputs.
        trials = [
            _trial(trial=str(i), runtime_s={"agent": v}, agent_timeout=v == 600)
            for i, v in enumerate([10.0, 20.0, 30.0, 600.0])
        ]
        # Run test.
        runtime = fitadiag.compute_metrics(trials)["configs"]["A"]["runtime"]
        # Check outputs.
        agent = runtime["agent"]
        assert agent["all"]["median"] == 25.0
        assert agent["all"]["q1"] == 17.5
        assert agent["without_timeouts"]["n"] == 3
        assert runtime["timeouts"] == 1

    def test4(self) -> None:
        """
        Check the eligible sets and numerators of the other 7 rate metrics.
        """
        # Prepare inputs.
        temporal = {"T6": "temporal"}
        trials = [
            # A pass, regraded the same.
            _trial(
                trial="a",
                reward=1,
                regrade_reward=1,
                tests=_tests(
                    {"T2": "passed", "T5": "passed", "T6": "passed"}, temporal
                ),
            ),
            # A script with a missing output, a failed re-run, a timeout.
            _trial(
                trial="b",
                outputs_present=[],
                rerun="failed",
                agent_timeout=True,
                regrade_reward=0,
                tests=_tests({"T5": "failed"}),
            ),
            # No script; the regrade disagrees.
            _trial(
                trial="c",
                script_present=False,
                outputs_present=[],
                rerun=None,
                regrade_reward=1,
            ),
            # A usable output with a temporal failure; no timeout record.
            _trial(
                trial="d",
                rerun="reproduced",
                agent_timeout=None,
                regrade_reward=None,
                tests=_tests(
                    {"T2": "passed", "T5": "passed", "T6": "failed"}, temporal
                ),
            ),
        ]
        # Run test.
        metrics = fitadiag.compute_metrics(trials)["configs"]["A"]
        # Check outputs.
        actual = {
            name: (metrics[name]["numerator"], metrics[name]["eligible"])
            for name in (
                "code_generation_rate",
                "execution_success_rate",
                "artifact_completion_rate",
                "hidden_test_success_rate",
                "temporal_correctness",
                "timeout_rate",
                "reproducibility_agreement",
            )
        }
        expected = {
            "code_generation_rate": (3, 4),
            "execution_success_rate": (2, 3),
            "artifact_completion_rate": (2, 4),
            "hidden_test_success_rate": (2, 3),
            "temporal_correctness": (1, 2),
            "timeout_rate": (1, 3),
            "reproducibility_agreement": (2, 3),
        }
        assert actual == expected


# #############################################################################
# Test_compute_consistency
# #############################################################################


class Test_compute_consistency:
    """
    Check the pairs of attempts.
    """

    def test1(self) -> None:
        """
        Check both-pass, both-fail, and mixed pairs.
        """
        # Prepare inputs.
        trials = []
        for case, rewards in (("X", (1, 1)), ("Y", (0, 0)), ("Z", (1, 0))):
            for attempt, reward in enumerate(rewards, 1):
                trials.append(
                    _trial(
                        trial=f"{case}{attempt}",
                        case_id=case,
                        attempt=attempt,
                        reward=reward,
                        script_present=False,
                        outputs_present=[],
                    )
                )
        # Run test.
        result = fitadiag.compute_consistency(trials)
        # Check outputs.
        assert result["pairs"] == 3
        assert (result["both_pass"], result["both_fail"], result["mixed"]) == (
            1,
            1,
            1,
        )
        assert result["binary_agreement"] == pytest.approx(2 / 3)
        assert result["failure_category_agreement"] == 1.0

    def test2(self) -> None:
        """
        Check that single attempts give no pair.
        """
        # Run test.
        result = fitadiag.compute_consistency([_trial()])
        # Check outputs.
        assert result["pairs"] == 0
        assert result["binary_agreement"] is None


# #############################################################################
# Test_exp1_retrospective
# #############################################################################


class Test_exp1_retrospective:
    """
    Pin the post hoc findings of the committed Experiment 1 report.
    """

    def test1(self) -> None:
        """
        Check the 4 findings that motivated the evaluator.
        """
        # Prepare inputs.
        path = os.path.join(
            _PROJECT_DIR, "experiments/exp2_diagnostics/exp1_retrospective.json"
        )
        with open(path, encoding="utf-8") as file:
            trials = json.load(file)["trials"]
        # Check outputs: Goose FTS-01A, correct values behind a schema error.
        field = trials["fu.fts01a.A5i"]["numerical"]["files"]["returns.csv"]
        returns = field["fields"]["simple_return"]
        assert (returns["matched"], returns["comparable"]) == (259, 259)
        assert trials["fu.fts01a.A5i"]["failure"]["labels"] == [
            "contract_violation"
        ]
        # Goose FTS-01B: no value matches.
        fields = trials["fu.fts01b.A5i"]["numerical"]["files"]["returns.csv"]
        assert fields["fields"]["simple_return"]["comparable"] == 248
        assert fields["fields"]["simple_return"]["matched"] == 0
        assert fields["fields"]["cumulative_return"]["matched"] == 0
        # Goose FTS-02A: the missing sessions are right, the re-run fails.
        fts02a = trials["fu.fts02a.A5i"]
        keys = fts02a["numerical"]["files"]["missing_sessions.csv"]["fields"]
        assert (keys["<keys>"]["matched"], keys["<keys>"]["comparable"]) == (
            4,
            4,
        )
        assert "execution_error" in fts02a["failure"]["labels"]
        # Every OpenCode trial timed out.
        assert all(
            trials[t]["failure"]["first"] == "timeout"
            for t in trials
            if t.endswith(".A7i")
        )
