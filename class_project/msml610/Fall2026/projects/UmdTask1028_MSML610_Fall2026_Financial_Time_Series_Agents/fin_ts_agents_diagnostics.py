"""
Compute the diagnostic metrics of Experiment 2 from saved trial evidence.

The strict binary reward stays the formal outcome (`D11`, `D76`); nothing here
changes it. The module only reads files: it never runs a submitted script, so it
is safe on untrusted outputs (`D39`), and it uses only the standard library.

- `compare_outputs()` aligns the submitted output files of a trial with the
  expected outputs by documented keys and counts the values that match within
  the task tolerances: a relaxed diagnostic, kept apart from the strict schema
  test `T2`
- `classify_failure()` gives one first-failure label and every other label that
  the evidence supports
- `compute_metrics()` computes the 13 metrics of `METRIC_DEFINITIONS` per
  configuration, each with its eligible and scheduled denominators
- `compute_consistency()` compares 2 attempts of the same configuration and task
  instance

A trial record is a dict with these keys; a missing piece of evidence is `None`,
never a guess:
- `trial`, `config`, `case_id`, `instance` (e.g., `synthetic`), `attempt` (int)
- `scored` (bool): the trial ended with a reward; `False` for an
  infrastructure failure under the retry rule of `D12`
- `reward` (0, 1, or `None`), `regrade_reward` (0, 1, or `None`)
- `agent_timeout` (bool or `None`)
- `script_present` (bool), `required_outputs` and `outputs_present` (lists)
- `rerun`: the verifier's re-run of the final script on the visible input,
  `reproduced`, `ran`, `error`, `no_script`, or `None`
- `tests`: the verifier tests, each `{"name", "group", "tag", "outcome"}`
- `runtime_s`: `{"agent": ..., "harbor_trial": ..., "launcher": ...}`
- `numerical`: the result of `compare_outputs()` on the visible input
- `tool_events`: the executed tool calls in order, each `{"ok": bool}`, or
  `None` when the trace was not instrumented

Import as:

import fin_ts_agents_diagnostics as fitadiag
"""

import collections
import csv
import json
import logging
import math
import os
import statistics
from typing import Any, Dict, List, Optional, Tuple

_LOG = logging.getLogger(__name__)

# Largest output file read, as the size cap of the verifier.
_MAX_BYTES = 16 * 1024 * 1024
# Labels of `classify_failure()`, in the order of the pipeline.
FAILURE_LABELS = (
    "infrastructure_failure",
    "timeout",
    "no_submission",
    "tool_use_failure",
    "contract_violation",
    "numerical_error",
    "execution_error",
    "generalization_failure",
    "financial_methodology_error",
    "temporal_leakage",
)
# Verifier groups (`02.1`, "Mandatory Tests of Every Case").
_GROUPS = ("T1", "T2", "T3", "T4", "T5", "T6")
_FIELDS = (
    "definition",
    "purpose",
    "unit",
    "numerator",
    "denominator",
    "eligibility",
    "missing_evidence",
    "unassessable",
    "infrastructure_failure",
    "aggregation",
    "instrumentation",
    "limitations",
)

# The 13 metrics; `docs/02.9-design.diagnostic_metrics.md` is generated from
# this table, so the code and the text cannot drift apart.
METRIC_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "verified_task_success_rate": {
        "definition": "S = #{reward = 1} / #scheduled",
        "purpose": "The formal outcome (RQ1-RQ4): did the agent solve the task",
        "unit": "trial",
        "numerator": "scored trials with reward 1",
        "denominator": "scheduled trials; also reported over scored trials",
        "eligibility": "every scheduled trial",
        "missing_evidence": "a trial without a reward counts as not passed in the scheduled rate",
        "unassessable": "none: the reward is binary",
        "infrastructure_failure": "in the scheduled denominator as not passed, out of the scored denominator (D74)",
        "aggregation": "per configuration, then per task family; never pooled across configurations",
        "instrumentation": "the reward of the verifier",
        "limitations": "hides partial numerical correctness (RQ6)",
    },
    "code_generation_rate": {
        "definition": "G = #{solution/solve.py present at collection} / #scheduled",
        "purpose": "Did the agent produce a submission script at all",
        "unit": "trial",
        "numerator": "trials whose collected solution dir holds solve.py",
        "denominator": "scheduled trials; also scored trials",
        "eligibility": "every scheduled trial",
        "missing_evidence": "no collection record: not counted in either count, reported as missing",
        "unassessable": "none",
        "infrastructure_failure": "out of the scored denominator; in the scheduled one as absent",
        "aggregation": "per configuration",
        "instrumentation": "Harbor's collection of /app/solution",
        "limitations": "a present script may be empty or unrelated to the task",
    },
    "execution_success_rate": {
        "definition": "E = #{final script re-run on the visible input exits 0} / #{script present}",
        "purpose": "Does the submitted code run, apart from its correctness",
        "unit": "trial",
        "numerator": "trials whose T4 re-run status is reproduced or ran",
        "denominator": "scored trials with a script (eligible); also scheduled trials",
        "eligibility": "scored, script present",
        "missing_evidence": "no re-run status: unassessable",
        "unassessable": "out of the eligible denominator, counted apart",
        "infrastructure_failure": "out of the eligible denominator",
        "aggregation": "per configuration",
        "instrumentation": "the verifier's T4 re-run in the isolated grader",
        "limitations": "one re-run on the visible input; a run that exits 0 may still write wrong files",
    },
    "artifact_completion_rate": {
        "definition": "A = #{every required output file present at collection} / #scheduled",
        "purpose": "Did the agent leave the outputs that the contract asks for",
        "unit": "trial",
        "numerator": "trials with every file of the contract in /app/output",
        "denominator": "scheduled trials; also scored trials",
        "eligibility": "every scheduled trial",
        "missing_evidence": "no collection record: reported as missing",
        "unassessable": "none",
        "infrastructure_failure": "out of the scored denominator",
        "aggregation": "per configuration",
        "instrumentation": "Harbor's collection of /app/output",
        "limitations": "presence only: says nothing of format or values",
    },
    "schema_compliance_rate": {
        "definition": "C = #{T2 passed} / #{every required output present}",
        "purpose": "Strict format: names, columns, types, rows, order",
        "unit": "trial",
        "numerator": "trials whose T2 group passed",
        "denominator": "scored trials with every output present (eligible); also scheduled trials",
        "eligibility": "scored, every required output present",
        "missing_evidence": "no test results: unassessable",
        "unassessable": "out of the eligible denominator, counted apart",
        "infrastructure_failure": "out of the eligible denominator",
        "aggregation": "per configuration",
        "instrumentation": "the verifier tests with their groups",
        "limitations": "strict by design; numerical accuracy shows what a schema failure hides",
    },
    "numerical_accuracy": {
        "definition": "N = matched / comparable over the expected values of the visible input; coverage = comparable / expected",
        "purpose": "Partial correctness behind a binary reward (RQ6)",
        "unit": "expected value: one field of one aligned row, one JSON key, or one key of a key-only file",
        "numerator": "comparable values within the task tolerance, |a - e| <= atol + rtol |e|; exact for dates, ints, and text",
        "denominator": "comparable values: the row aligns by its documented key, the column exists, and both values are defined",
        "eligibility": "scored trials with at least one comparable value; coverage over every scored trial",
        "missing_evidence": "a missing file, column, or row lowers coverage, never accuracy",
        "unassessable": "duplicate submitted keys make the key ambiguous: its values are not comparable; an empty submitted value where one is expected is a missing-value disagreement, counted apart",
        "infrastructure_failure": "out of both denominators",
        "aggregation": "pooled counts per configuration and per trial; accuracy is never shown without coverage",
        "instrumentation": "the collected output files and the private expected outputs; no code runs",
        "limitations": "visible input only; a schema violation is not a numerical error, and extra columns are ignored",
    },
    "hidden_test_success_rate": {
        "definition": "H = #{T5 passed} / #{script present}",
        "purpose": "Does the code generalize to hidden inputs (RQ4)",
        "unit": "trial",
        "numerator": "trials whose T5 group passed",
        "denominator": "scored trials with a script (eligible); also scheduled trials",
        "eligibility": "scored, script present, T5 tests present",
        "missing_evidence": "no T5 result: unassessable",
        "unassessable": "out of the eligible denominator",
        "infrastructure_failure": "out of the eligible denominator",
        "aggregation": "per configuration",
        "instrumentation": "the verifier's T5 re-runs on the hidden variants",
        "limitations": "T5 also fails on a format error of the hidden outputs",
    },
    "temporal_correctness": {
        "definition": "T = #{every temporal-tagged test passed} / #{eligible}",
        "purpose": "Freedom from look-ahead (D56)",
        "unit": "trial",
        "numerator": "eligible trials whose temporal tests all passed",
        "denominator": "scored trials of a case with temporal tests, with a script and a T2 pass",
        "eligibility": "the case has temporal tests; the output is usable (T2 passed)",
        "missing_evidence": "no test results: unassessable",
        "unassessable": "an unusable output is never labeled a temporal failure",
        "infrastructure_failure": "out of the denominator",
        "aggregation": "per configuration",
        "instrumentation": "verifier tests tagged temporal",
        "limitations": "only cases with temporal tests; prefix tests catch look-ahead, not every leak",
    },
    "timeout_rate": {
        "definition": "O = #{agent phase hit its time limit} / #scored",
        "purpose": "Operational limit of a configuration on this hardware",
        "unit": "trial",
        "numerator": "trials with an agent timeout",
        "denominator": "scored trials; also scheduled trials",
        "eligibility": "every scored trial",
        "missing_evidence": "no timeout flag: unassessable",
        "unassessable": "counted apart",
        "infrastructure_failure": "out of the scored denominator",
        "aggregation": "per configuration",
        "instrumentation": "Harbor's agent timeout exception",
        "limitations": "depends on the local model speed and the 600-second limit",
    },
    "error_recovery_rate": {
        "definition": "R = #{an executed tool call failed and a later one succeeded} / #{at least one failed tool call}",
        "purpose": "Does the agent repair its own errors",
        "unit": "trial",
        "numerator": "trials with a failure followed by a later success",
        "denominator": "trials with at least one failed executed tool call",
        "eligibility": "scored trials with an instrumented trace",
        "missing_evidence": "no instrumented trace: unassessable; the metric is reported as not available",
        "unassessable": "counted apart",
        "infrastructure_failure": "out of the denominator",
        "aggregation": "per configuration",
        "instrumentation": "per tool call: executed, and its exit status, from the agent trace; NOT in the Experiment 1 summaries",
        "limitations": "a later success need not fix the same error",
    },
    "runtime": {
        "definition": "mean, median, Q1, Q3 of the agent, Harbor trial, and launcher times, in seconds",
        "purpose": "Cost of a configuration; time limits of the protocol",
        "unit": "trial",
        "numerator": "n/a",
        "denominator": "scored trials with the time; also without the timed-out trials",
        "eligibility": "scored trials with the time recorded",
        "missing_evidence": "left out, counted",
        "unassessable": "n/a",
        "infrastructure_failure": "left out",
        "aggregation": "per configuration; quartiles by the inclusive method",
        "instrumentation": "Harbor phase times and the launcher clock",
        "limitations": "timed-out trials sit at the limit; few trials make the quartiles coarse",
    },
    "reproducibility_agreement": {
        "definition": "P = #{regrade reward = formal reward} / #{regraded}",
        "purpose": "Can the grades be rebuilt from the saved submissions",
        "unit": "trial",
        "numerator": "regraded trials with the same reward",
        "denominator": "scored trials with a regrade",
        "eligibility": "scored, saved submission regraded",
        "missing_evidence": "no regrade: unassessable",
        "unassessable": "counted apart",
        "infrastructure_failure": "out of the denominator",
        "aggregation": "per configuration and overall",
        "instrumentation": "the clean regrade of D25",
        "limitations": "rebuilds the grade, not the agent run",
    },
    "consistency_rate": {
        "definition": "pairs of attempts 1 and 2 of one configuration and task instance: both-pass, both-fail, mixed, binary agreement = (both-pass + both-fail) / pairs, failure-category agreement, numerical consistency",
        "purpose": "Stability of outcomes across independent attempts (RQ7)",
        "unit": "pair of attempts",
        "numerator": "pairs in each class",
        "denominator": "pairs with both attempts scored",
        "eligibility": "both attempts scored",
        "missing_evidence": "a single attempt: no pair, reported as unavailable",
        "unassessable": "failure-category agreement only on both-fail pairs; numerical consistency only when both are assessable",
        "infrastructure_failure": "the pair is left out",
        "aggregation": "per configuration",
        "instrumentation": "2 attempts per configuration and task instance",
        "limitations": "both-fail agreement is not evidence of reliable success",
    },
}


# #############################################################################
# Values
# #############################################################################


def is_close(actual: float, expected: float, rtol: float, atol: float) -> bool:
    """
    Return `|actual - expected| <= atol + rtol * |expected|`, as the grader.
    """
    return abs(actual - expected) <= atol + rtol * abs(expected)


def _to_float(text: Any) -> Optional[float]:
    """
    Return a finite float, or `None` if the value is empty or not a number.
    """
    number: Optional[float] = None
    if text is not None and not (isinstance(text, str) and text.strip() == ""):
        try:
            number = float(text)
        except (TypeError, ValueError):
            number = None
        if number is not None and not math.isfinite(number):
            number = None
    return number


def _is_empty(value: Any) -> bool:
    """
    Return whether a CSV field or JSON value is empty.
    """
    return value is None or (isinstance(value, str) and value.strip() == "")


def _compare_value(
    actual: Any, expected: Any, kind: str, tolerance: Optional[Dict[str, float]]
) -> Tuple[bool, Optional[float]]:
    """
    Compare one defined value; return whether it matches and its absolute error.
    """
    if kind == "float":
        a_value, e_value = _to_float(actual), _to_float(expected)
        if a_value is None or e_value is None:
            result: Tuple[bool, Optional[float]] = (False, None)
        else:
            tol = tolerance or {"rtol": 0.0, "atol": 0.0}
            result = (
                is_close(a_value, e_value, tol["rtol"], tol["atol"]),
                abs(a_value - e_value),
            )
    elif kind == "int":
        a_value, e_value = _to_float(actual), _to_float(expected)
        result = (a_value is not None and a_value == e_value, None)
    else:
        result = (str(actual).strip() == str(expected).strip(), None)
    return result


# #############################################################################
# Output comparison
# #############################################################################


def _read_csv(path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Read a CSV file as text, with a size cap.
    """
    if os.path.getsize(path) > _MAX_BYTES:
        raise ValueError(f"'{path}' exceeds {_MAX_BYTES} bytes")
    with open(path, newline="", encoding="utf-8", errors="replace") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        header = list(reader.fieldnames or [])
    return header, rows


def _new_field() -> Dict[str, Any]:
    return {
        "expected_defined": 0,
        "comparable": 0,
        "matched": 0,
        "max_abs_error": None,
        "expected_empty": 0,
        "empty_agreement": 0,
        "extra_empty": 0,
    }


def _record(
    field: Dict[str, Any], actual: Any, expected: Any, kind: str, tol: Any
) -> None:
    """
    Count one expected value of one aligned row in `field`.
    """
    if _is_empty(expected):
        field["expected_empty"] += 1
        field["empty_agreement"] += int(_is_empty(actual))
    else:
        field["expected_defined"] += 1
        if _is_empty(actual):
            field["extra_empty"] += 1
        else:
            field["comparable"] += 1
            ok, error = _compare_value(actual, expected, kind, tol)
            field["matched"] += int(ok)
            if error is not None:
                field["max_abs_error"] = max(
                    field["max_abs_error"] or 0.0, error
                )


def compare_csv(
    submitted: str,
    expected: str,
    columns: Dict[str, str],
    tolerances: Dict[str, Dict[str, float]],
    *,
    keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Align a submitted CSV file with the expected one and count matched values.

    :param columns: column -> type of the contract (`date`, `float`, `int`,
        `str`)
    :param keys: key columns; by default the `date` columns of the contract
    :return: the alignment and one count dict per value column
    """
    keys = keys or [c for c, t in columns.items() if t == "date"]
    _, e_rows = _read_csv(expected)
    s_header, s_rows = _read_csv(submitted)
    result: Dict[str, Any] = {
        "rows_expected": len(e_rows),
        "rows_submitted": len(s_rows),
        "columns_missing": [c for c in columns if c not in s_header],
        "columns_extra": [c for c in s_header if c not in columns],
        "keys": keys,
        "fields": {},
    }
    if not keys or any(k not in s_header for k in keys):
        result["alignment"] = "no_key_column"
        s_index: Dict[Tuple[str, ...], Dict[str, str]] = {}
        duplicates: set = set()
    else:
        counts = collections.Counter(
            tuple(r[k].strip() for k in keys) for r in s_rows
        )
        duplicates = {key for key, n in counts.items() if n > 1}
        s_index = {
            tuple(r[k].strip() for k in keys): r
            for r in s_rows
            if tuple(r[k].strip() for k in keys) not in duplicates
        }
        result["alignment"] = "ambiguous" if duplicates else "unambiguous"
    e_keys = [tuple(r[k].strip() for k in keys) for r in e_rows]
    result["keys_missing"] = sum(
        1 for k in e_keys if k not in s_index and k not in duplicates
    )
    result["keys_duplicate"] = len(duplicates)
    result["keys_extra"] = len(set(s_index) - set(e_keys))
    value_columns = [c for c in columns if c not in keys]
    if not value_columns:
        # A key-only file: each expected key is one value.
        field = _new_field()
        field["expected_defined"] = len(e_keys)
        field["comparable"] = len(e_keys)
        field["matched"] = sum(1 for k in e_keys if k in s_index)
        result["fields"]["<keys>"] = field
    for column in value_columns:
        field = _new_field()
        for e_key, e_row in zip(e_keys, e_rows):
            s_row = s_index.get(e_key)
            if s_row is None or column not in s_row:
                if not _is_empty(e_row[column]):
                    field["expected_defined"] += 1
                else:
                    field["expected_empty"] += 1
                continue
            _record(
                field,
                s_row[column],
                e_row[column],
                columns[column],
                tolerances.get(column),
            )
        result["fields"][column] = field
    return result


def compare_json(
    submitted: str,
    expected: str,
    types: Dict[str, str],
    tolerances: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    """
    Compare a submitted JSON object with the expected one, key by key.

    :param types: key -> type (`float`, `int`, `date`, `str`)
    """
    if os.path.getsize(submitted) > _MAX_BYTES:
        raise ValueError(f"'{submitted}' exceeds {_MAX_BYTES} bytes")
    with open(expected, encoding="utf-8") as file:
        e_obj = json.load(file)
    try:
        with open(submitted, encoding="utf-8", errors="replace") as file:
            s_obj = json.load(file)
    except json.JSONDecodeError:
        s_obj = None
    is_object = isinstance(s_obj, dict)
    result: Dict[str, Any] = {
        "alignment": "unambiguous" if is_object else "not_an_object",
        "keys_missing": sum(1 for k in e_obj if not is_object or k not in s_obj),
        "keys_extra": len(set(s_obj) - set(e_obj)) if is_object else 0,
        "fields": {},
    }
    for key, e_value in e_obj.items():
        field = _new_field()
        kind = types.get(key, "float" if isinstance(e_value, float) else "str")
        if is_object and key in s_obj:
            _record(field, s_obj[key], e_value, kind, tolerances.get(key))
        elif _is_empty(e_value):
            field["expected_empty"] += 1
        else:
            field["expected_defined"] += 1
        result["fields"][key] = field
    return result


def _total(files: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sum the counts of every field of every file.
    """
    total = _new_field()
    for file_result in files.values():
        for field in file_result.get("fields", {}).values():
            for name in ("expected_defined", "comparable", "matched"):
                total[name] += field[name]
            for name in ("expected_empty", "empty_agreement", "extra_empty"):
                total[name] += field[name]
            if field["max_abs_error"] is not None:
                total["max_abs_error"] = max(
                    total["max_abs_error"] or 0.0, field["max_abs_error"]
                )
    total["accuracy"] = (
        total["matched"] / total["comparable"] if total["comparable"] else None
    )
    total["coverage"] = (
        total["comparable"] / total["expected_defined"]
        if total["expected_defined"]
        else None
    )
    return total


def compare_outputs(
    output_dir: str,
    expected_dir: str,
    contract: Dict[str, Any],
    tolerances: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare every output file of the contract; a missing file counts as missing.

    :param contract: the `contract.json` of the task
    :param tolerances: the `tolerances.json` of the task
    :return: one result per file and the totals
    """
    files: Dict[str, Any] = {}
    for spec in contract["outputs"]:
        name = spec["file"]
        tol = tolerances.get("files", {}).get(name, {})
        expected = os.path.join(expected_dir, name)
        submitted = os.path.join(output_dir, name)
        if name.endswith(".json"):
            types = spec.get("keys", {})
            if os.path.isfile(submitted):
                files[name] = compare_json(submitted, expected, types, tol)
            else:
                with open(expected, encoding="utf-8") as file:
                    e_obj = json.load(file)
                files[name] = {
                    "alignment": "missing_file",
                    "fields": {
                        k: dict(
                            _new_field(),
                            expected_defined=int(not _is_empty(v)),
                            expected_empty=int(_is_empty(v)),
                        )
                        for k, v in e_obj.items()
                    },
                }
        elif os.path.isfile(submitted):
            files[name] = compare_csv(
                submitted, expected, spec["columns"], tol, keys=spec.get("keys")
            )
        else:
            # Count the expected values that no file can match.
            _, e_rows = _read_csv(expected)
            keys = spec.get("keys") or [
                c for c, t in spec["columns"].items() if t == "date"
            ]
            value_columns = [c for c in spec["columns"] if c not in keys]
            fields = {}
            for column in value_columns or ["<keys>"]:
                field = _new_field()
                for row in e_rows:
                    is_key = column == "<keys>"
                    empty = not is_key and _is_empty(row[column])
                    field["expected_empty" if empty else "expected_defined"] += 1
                fields[column] = field
            files[name] = {"alignment": "missing_file", "fields": fields}
    return {"files": files, "total": _total(files)}


# #############################################################################
# Failure classification
# #############################################################################


def get_group_results(tests: Optional[List[Dict[str, str]]]) -> Dict[str, Any]:
    """
    Return `passed`, `failed`, or `None` (no test) for each verifier group.
    """
    results: Dict[str, Any] = {group: None for group in _GROUPS}
    for test in tests or []:
        group = test["group"]
        if test["outcome"] == "failed":
            results[group] = "failed"
        elif test["outcome"] == "passed" and results.get(group) is None:
            results[group] = "passed"
    return results


def _failed_tags(tests: Optional[List[Dict[str, str]]], group: str) -> set:
    return {
        t["tag"]
        for t in tests or []
        if t["group"] == group and t["outcome"] == "failed"
    }


def classify_failure(trial: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return the first-failure label and every other label that applies.

    The order follows the pipeline: agent phase, collection, then the verifier
    groups `T1` to `T6`. A label needs observed evidence: a `T6` failure on an
    output that fails `T2` is not a financial or temporal label.

    :return: `first` (a label of `FAILURE_LABELS` or `None` for a pass),
        `labels` (all labels in pipeline order), and `evidence`
    """
    labels: List[str] = []
    evidence: Dict[str, str] = {}
    groups = get_group_results(trial.get("tests"))
    required = trial.get("required_outputs") or []
    present = trial.get("outputs_present") or []
    all_outputs = bool(required) and set(required) <= set(present)
    if not trial.get("scored", True):
        labels.append("infrastructure_failure")
        evidence["infrastructure_failure"] = "the trial ended without a reward"
    else:
        incomplete = not trial.get("script_present") or not all_outputs
        if trial.get("agent_timeout") and incomplete:
            labels.append("timeout")
            evidence["timeout"] = "agent timeout with an incomplete submission"
        if not trial.get("script_present") and not present:
            labels.append("no_submission")
            evidence["no_submission"] = "no script and no output collected"
        events = trial.get("tool_events")
        if events is not None and not events:
            labels.append("tool_use_failure")
            evidence["tool_use_failure"] = (
                "the trace holds no executed tool call"
            )
        usable = groups["T2"] == "passed"
        has_submission = trial.get("script_present") or present
        if has_submission and (not all_outputs or groups["T2"] == "failed"):
            labels.append("contract_violation")
            evidence["contract_violation"] = (
                "a required output is missing"
                if not all_outputs
                else "the format test T2 failed"
            )
        numerical = (trial.get("numerical") or {}).get("total") or {}
        if (usable and groups["T3"] == "failed") or (
            numerical.get("comparable")
            and numerical["matched"] < numerical["comparable"]
        ):
            labels.append("numerical_error")
            evidence["numerical_error"] = (
                f"{numerical.get('matched')} of {numerical.get('comparable')}"
                " comparable visible values match"
                if numerical.get("comparable")
                else "T3 failed on a usable output"
            )
        if trial.get("rerun") == "error":
            labels.append("execution_error")
            evidence["execution_error"] = "the re-run of the final script failed"
        if usable and groups["T3"] == "passed" and groups["T5"] == "failed":
            labels.append("generalization_failure")
            evidence["generalization_failure"] = "T3 passed and T5 failed"
        if usable:
            tags = _failed_tags(trial.get("tests"), "T6")
            if "financial" in tags or "data_quality" in tags:
                labels.append("financial_methodology_error")
                evidence["financial_methodology_error"] = (
                    "a financial or data_quality test of T6 failed"
                )
            if "temporal" in tags:
                labels.append("temporal_leakage")
                evidence["temporal_leakage"] = "a temporal test of T6 failed"
    passed = trial.get("reward") == 1 and not labels
    labels = [label for label in FAILURE_LABELS if label in labels]
    first = None if passed else (labels[0] if labels else "unclassified")
    return {"first": first, "labels": labels, "evidence": evidence}


# #############################################################################
# Metrics
# #############################################################################


def _rate(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def _count(
    trials: List[Dict[str, Any]], eligible: Any, success: Any
) -> Dict[str, Any]:
    """
    Count the successes over the eligible and the scheduled trials.
    """
    elig = [t for t in trials if eligible(t)]
    hits = [t for t in elig if success(t)]
    return {
        "numerator": len(hits),
        "eligible": len(elig),
        "scheduled": len(trials),
        "value": _rate(len(hits), len(elig)),
        "value_over_scheduled": _rate(len(hits), len(trials)),
    }


def summarize_runtime(values: List[Optional[float]]) -> Dict[str, Any]:
    """
    Return n, mean, median, Q1, and Q3, with inclusive quartiles.
    """
    data = sorted(v for v in values if v is not None)
    summary: Dict[str, Any] = {
        "n": len(data),
        "n_missing": len(values) - len(data),
    }
    if data:
        q1, _, q3 = (
            statistics.quantiles(data, n=4, method="inclusive")
            if len(data) > 1
            else (data[0], data[0], data[0])
        )
        summary.update(
            mean=statistics.fmean(data),
            median=statistics.median(data),
            q1=q1,
            q3=q3,
            iqr=q3 - q1,
        )
    return summary


def _has_all_outputs(trial: Dict[str, Any]) -> bool:
    required = trial.get("required_outputs") or []
    return bool(required) and set(required) <= set(
        trial.get("outputs_present") or []
    )


def _metrics_of(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute the 13 metrics of one group of trials.
    """
    scored = [t for t in trials if t.get("scored", True)]
    groups = {t["trial"]: get_group_results(t.get("tests")) for t in trials}
    metrics: Dict[str, Any] = {}
    metrics["verified_task_success_rate"] = _count(
        trials, lambda t: t.get("scored", True), lambda t: t.get("reward") == 1
    )
    metrics["code_generation_rate"] = _count(
        trials,
        lambda t: t.get("scored", True),
        lambda t: bool(t.get("script_present")),
    )
    metrics["execution_success_rate"] = _count(
        trials,
        lambda t: (
            t.get("scored", True)
            and t.get("script_present")
            and t.get("rerun") is not None
        ),
        lambda t: t.get("rerun") in ("reproduced", "ran"),
    )
    metrics["artifact_completion_rate"] = _count(
        trials, lambda t: t.get("scored", True), _has_all_outputs
    )
    metrics["schema_compliance_rate"] = _count(
        trials,
        lambda t: (
            t.get("scored", True)
            and _has_all_outputs(t)
            and groups[t["trial"]]["T2"] is not None
        ),
        lambda t: groups[t["trial"]]["T2"] == "passed",
    )
    # Numerical accuracy: pooled counts, never without coverage.
    totals = [((t.get("numerical") or {}).get("total")) for t in scored]
    known = [x for x in totals if x is not None]
    pooled = {
        k: sum(x[k] for x in known)
        for k in ("expected_defined", "comparable", "matched")
    }
    metrics["numerical_accuracy"] = {
        **pooled,
        "accuracy": _rate(pooled["matched"], pooled["comparable"]),
        "coverage": _rate(pooled["comparable"], pooled["expected_defined"]),
        "trials_assessable": sum(1 for x in known if x["comparable"]),
        "trials_without_evidence": len(totals) - len(known),
        "per_trial": {
            t["trial"]: (t.get("numerical") or {}).get("total") for t in scored
        },
    }
    metrics["hidden_test_success_rate"] = _count(
        trials,
        lambda t: (
            t.get("scored", True)
            and t.get("script_present")
            and groups[t["trial"]]["T5"] is not None
        ),
        lambda t: groups[t["trial"]]["T5"] == "passed",
    )
    has_temporal = lambda t: any(  # noqa: E731
        x["tag"] == "temporal" for x in t.get("tests") or []
    )
    metrics["temporal_correctness"] = _count(
        trials,
        lambda t: (
            t.get("scored", True)
            and t.get("script_present")
            and has_temporal(t)
            and groups[t["trial"]]["T2"] == "passed"
        ),
        lambda t: "temporal" not in _failed_tags(t.get("tests"), "T6"),
    )
    metrics["timeout_rate"] = _count(
        trials,
        lambda t: t.get("scored", True) and t.get("agent_timeout") is not None,
        lambda t: bool(t.get("agent_timeout")),
    )
    with_errors = [
        t
        for t in scored
        if t.get("tool_events") is not None
        and any(not e["ok"] for e in t["tool_events"])
    ]
    recovered = [
        t
        for t in with_errors
        if any(
            e["ok"]
            for e in t["tool_events"][
                next(i for i, e in enumerate(t["tool_events"]) if not e["ok"]) :
            ]
        )
    ]
    metrics["error_recovery_rate"] = {
        "numerator": len(recovered),
        "eligible": len(with_errors),
        "instrumented": sum(
            1 for t in scored if t.get("tool_events") is not None
        ),
        "scheduled": len(trials),
        "value": _rate(len(recovered), len(with_errors)),
    }
    runtime = {}
    for key in ("agent", "harbor_trial", "launcher"):
        values = [(t.get("runtime_s") or {}).get(key) for t in scored]
        no_timeout = [
            (t.get("runtime_s") or {}).get(key)
            for t in scored
            if not t.get("agent_timeout")
        ]
        runtime[key] = {
            "all": summarize_runtime(values),
            "without_timeouts": summarize_runtime(no_timeout),
        }
    runtime["timeouts"] = sum(1 for t in scored if t.get("agent_timeout"))
    metrics["runtime"] = runtime
    metrics["reproducibility_agreement"] = _count(
        trials,
        lambda t: t.get("scored", True) and t.get("regrade_reward") is not None,
        lambda t: t.get("regrade_reward") == t.get("reward"),
    )
    metrics["consistency_rate"] = compute_consistency(trials)
    return metrics


def compute_consistency(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare attempts 1 and 2 of each configuration and task instance.
    """
    by_key: Dict[Tuple[str, str, str], Dict[int, Dict[str, Any]]] = (
        collections.defaultdict(dict)
    )
    for t in trials:
        key = (t["config"], t["case_id"], t.get("instance", ""))
        by_key[key][int(t.get("attempt", 1))] = t
    counts = {"both_pass": 0, "both_fail": 0, "mixed": 0}
    category = {"same": 0, "different": 0}
    numeric_gaps = []
    pairs = 0
    for attempts in by_key.values():
        if 1 not in attempts or 2 not in attempts:
            continue
        a, b = attempts[1], attempts[2]
        if not (a.get("scored", True) and b.get("scored", True)):
            continue
        pairs += 1
        pa, pb = a.get("reward") == 1, b.get("reward") == 1
        cls = (
            "both_pass"
            if pa and pb
            else ("both_fail" if not (pa or pb) else "mixed")
        )
        counts[cls] += 1
        if cls == "both_fail":
            same = classify_failure(a)["first"] == classify_failure(b)["first"]
            category["same" if same else "different"] += 1
        na = ((a.get("numerical") or {}).get("total") or {}).get("accuracy")
        nb = ((b.get("numerical") or {}).get("total") or {}).get("accuracy")
        if na is not None and nb is not None:
            numeric_gaps.append(abs(na - nb))
    result: Dict[str, Any] = {
        "pairs": pairs,
        **counts,
        "binary_agreement": _rate(
            counts["both_pass"] + counts["both_fail"], pairs
        ),
        "failure_category_agreement": _rate(
            category["same"], category["same"] + category["different"]
        ),
        "numerical_pairs": len(numeric_gaps),
        "numerical_mean_abs_gap": statistics.fmean(numeric_gaps)
        if numeric_gaps
        else None,
    }
    if not pairs:
        result["note"] = "no pair of scored attempts: unavailable"
    return result


def compute_metrics(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute the metrics per configuration and the failure labels per trial.
    """
    by_config: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for t in trials:
        by_config[t["config"]].append(t)
    result = {
        "configs": {c: _metrics_of(ts) for c, ts in sorted(by_config.items())},
        "failures": {t["trial"]: classify_failure(t) for t in trials},
    }
    first = collections.Counter(f["first"] for f in result["failures"].values())
    result["first_failure_counts"] = dict(sorted(first.items(), key=str))
    return result


def check_definitions() -> List[str]:
    """
    Return the metric fields missing from `METRIC_DEFINITIONS`.
    """
    missing = []
    for name, fields in METRIC_DEFINITIONS.items():
        missing += [f"{name}.{f}" for f in _FIELDS if not fields.get(f)]
    return missing


def render_definitions_markdown() -> str:
    """
    Return the metric definitions as markdown, one section per metric.
    """
    lines = []
    for i, (name, fields) in enumerate(METRIC_DEFINITIONS.items(), 1):
        lines.append(f"### {i}. `{name}`")
        lines.append("")
        for field in _FIELDS:
            label = field.replace("_", " ").capitalize()
            lines.append(f"- **{label}**: {fields[field]}")
        lines.append("")
    return "\n".join(lines)
