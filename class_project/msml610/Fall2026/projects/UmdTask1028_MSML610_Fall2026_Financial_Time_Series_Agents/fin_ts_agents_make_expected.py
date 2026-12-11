#!/usr/bin/env python
"""
Write the expected outputs of the cases from their references.

For each case and variant, the script runs `fts_<id>_reference.py` and the
independent `fts_<id>_check.py` through the submission interface, requires that
both pass the format checker and agree within the tolerance with a margin of at
least 100 (`D31`), and writes the reference outputs to
`<DATA_DIR>/fts_<id>/expected/<variant>/`, their SHA-256 and row counts to the
private `<DATA_DIR>/verification_manifest.json` (`D52`), and the measured gaps to
`<DATA_DIR>/expected_gaps.json`. A case with a problem gets no expected outputs.
With `--check`, the script only compares the expected outputs on disk with the
verification manifest. See `docs/02.4-design.verification.md`.

Run it in the benchmark image as `root`, so that the code runs as `runner`.

Usage:
> python fin_ts_agents_make_expected.py --data_dir data
> python fin_ts_agents_make_expected.py --data_dir data --case_id FTS-01A
> python fin_ts_agents_make_expected.py --data_dir data --check

Import as:

import fin_ts_agents_make_expected as fitamaex
"""

import argparse
import hashlib
import importlib
import json
import logging
import os
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import fin_ts_agents_check_format as fitachfo
import fin_ts_agents_grading as fitagrad
import fin_ts_agents_types as fitatype

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Smallest allowed ratio between a tolerance and the gap it absorbs (`D31`).
MIN_MARGIN = 100.0

# Wall-clock limit of one run of a reference or a check.
_TIMEOUT_S = 120.0


# #############################################################################
# Cases
# #############################################################################


def _load_spec(cases_dir: str, case_id: str) -> fitatype.CaseSpec:
    """
    Import `SPEC` of a case.
    """
    case_name = fitatype.get_case_name(case_id)
    case_dir = os.path.join(cases_dir, case_name)
    if case_dir not in sys.path:
        sys.path.insert(0, case_dir)
    module = importlib.import_module(f"{case_name}_spec")
    spec = module.SPEC
    if not isinstance(spec, fitatype.CaseSpec) or spec.case_id != case_id:
        raise ValueError(
            f"'{case_name}_spec.SPEC' is not the CaseSpec of {case_id}"
        )
    return spec


def _run_script(
    script: str, input_dir: str, output_dir: str, user: Optional[str]
) -> fitagrad.RunOutcome:
    """
    Run one case script as `solve.py` of a submission.
    """
    with tempfile.TemporaryDirectory(prefix="fts_solution_") as solution_dir:
        shutil.copyfile(script, os.path.join(solution_dir, "solve.py"))
        outcome = fitagrad.run_submission(
            solution_dir, input_dir, output_dir, _TIMEOUT_S, user=user
        )
    return outcome


# #############################################################################
# Gaps
# #############################################################################


def measure_gaps(
    actual_dir: str,
    expected_dir: str,
    contract: Dict[str, Any],
    tolerances: Dict[str, Any],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Measure the gaps between 2 output dirs on every float column.

    For each float column, return the largest absolute gap, the largest relative
    gap, and the smallest margin `(atol + rtol * |expected|) / |gap|` over the
    rows with a non-zero gap; the margin is `inf` when every gap is 0.

    :return: file -> column -> `max_abs_gap`, `max_rel_gap`, `min_margin`
    """
    gaps: Dict[str, Dict[str, Dict[str, float]]] = {}
    for output in contract["outputs"]:
        file = output["file"]
        file_tolerances = tolerances["files"].get(file, {})
        if not file_tolerances:
            continue
        pairs: Dict[str, List[Tuple[float, float]]] = {
            c: [] for c in file_tolerances
        }
        if file.endswith(".csv"):
            actual = fitagrad.read_csv_as_text(os.path.join(actual_dir, file))
            expected = fitagrad.read_csv_as_text(
                os.path.join(expected_dir, file)
            )
            for column in file_tolerances:
                for a_text, e_text in zip(actual[column], expected[column]):
                    if a_text != "" and e_text != "":
                        pairs[column].append((float(a_text), float(e_text)))
        else:
            with open(os.path.join(actual_dir, file), encoding="utf-8") as f:
                actual_json = json.load(f)
            with open(os.path.join(expected_dir, file), encoding="utf-8") as f:
                expected_json = json.load(f)
            for column in file_tolerances:
                if (
                    actual_json[column] is not None
                    and expected_json[column] is not None
                ):
                    pairs[column].append(
                        (
                            float(actual_json[column]),
                            float(expected_json[column]),
                        )
                    )
        gaps[file] = {}
        for column, column_pairs in pairs.items():
            rtol = file_tolerances[column]["rtol"]
            atol = file_tolerances[column]["atol"]
            max_abs, max_rel, min_margin = 0.0, 0.0, float("inf")
            for a_value, e_value in column_pairs:
                gap = abs(a_value - e_value)
                max_abs = max(max_abs, gap)
                if e_value != 0:
                    max_rel = max(max_rel, gap / abs(e_value))
                if gap > 0:
                    min_margin = min(
                        min_margin, (atol + rtol * abs(e_value)) / gap
                    )
            gaps[file][column] = {
                "max_abs_gap": max_abs,
                "max_rel_gap": max_rel,
                "min_margin": min_margin,
            }
    return gaps


# #############################################################################
# Expected outputs
# #############################################################################


def make_case(
    data_dir: str, cases_dir: str, case_id: str, user: Optional[str]
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Run the reference and the check of every variant of a case.

    Write the expected outputs only if every variant passes.

    :return: the problems, and the gaps per variant
    """
    spec = _load_spec(cases_dir, case_id)
    case_dir = os.path.join(cases_dir, fitatype.get_case_name(case_id))
    case_name = fitatype.get_case_name(case_id)
    reference = os.path.join(case_dir, f"{case_name}_reference.py")
    check = os.path.join(case_dir, f"{case_name}_check.py")
    contract = fitatype.get_contract(spec)
    tolerances = fitatype.get_tolerances(spec)
    problems: List[str] = []
    gaps: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="fts_expected_") as tmp_dir:
        for variant in spec.get_variants():
            name = variant.get_name()
            input_dir = fitatype.get_variant_dir(data_dir, case_id, name)
            ref_dir = os.path.join(tmp_dir, name, "reference")
            check_dir = os.path.join(tmp_dir, name, "check")
            for script, out_dir in ((reference, ref_dir), (check, check_dir)):
                outcome = _run_script(script, input_dir, out_dir, user)
                if not outcome.is_success():
                    problems.append(
                        f"{case_id} {name}: '{os.path.basename(script)}' failed:"
                        f" returncode={outcome.returncode}"
                        f" timed_out={outcome.timed_out}"
                        f" stderr={outcome.stderr_tail[-500:]!r}"
                    )
                    continue
                for problem in fitachfo.check_output_dir(
                    contract, out_dir, input_dir
                ):
                    problems.append(
                        f"{case_id} {name}: '{os.path.basename(script)}': {problem}"
                    )
            if problems:
                continue
            mismatches = fitagrad.compare_outputs(
                check_dir, ref_dir, contract, tolerances
            )
            for mismatch in mismatches[:10]:
                problems.append(f"{case_id} {name}: check differs: {mismatch}")
            variant_gaps = measure_gaps(check_dir, ref_dir, contract, tolerances)
            for file, columns in variant_gaps.items():
                for column, gap in columns.items():
                    if gap["min_margin"] < MIN_MARGIN:
                        problems.append(
                            f"{case_id} {name}: {file} '{column}': tolerance margin"
                            f" {gap['min_margin']:.3g} is below {MIN_MARGIN:g}"
                        )
            gaps[name] = variant_gaps
        if not problems:
            for variant in spec.get_variants():
                name = variant.get_name()
                expected_dir = fitatype.get_expected_dir(data_dir, case_id, name)
                if os.path.isdir(expected_dir):
                    shutil.rmtree(expected_dir)
                shutil.copytree(
                    os.path.join(tmp_dir, name, "reference"), expected_dir
                )
    return problems, gaps


def get_expected_entries(
    data_dir: str, case_id: str
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Return the SHA-256 and the row count of every expected output of a case.

    :return: variant name -> file name -> `sha256` and `rows`, None for a JSON
        file
    """
    case_dir = os.path.join(
        data_dir, fitatype.get_case_name(case_id), "expected"
    )
    entries: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for variant in sorted(os.listdir(case_dir)):
        variant_dir = os.path.join(case_dir, variant)
        files: Dict[str, Dict[str, Any]] = {}
        for name in sorted(os.listdir(variant_dir)):
            path = os.path.join(variant_dir, name)
            with open(path, "rb") as file:
                data = file.read()
            rows = None
            if name.endswith(".csv"):
                rows = len(fitagrad.read_csv_as_text(path))
            files[name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "rows": rows,
            }
        entries[variant] = files
    return entries


def _update_verification_manifest(data_dir: str, case_ids: List[str]) -> None:
    """
    Record the checksums of the expected outputs of the processed cases.
    """
    path = fitatype.get_verification_manifest_path(data_dir)
    manifest: Dict[str, Any] = {"schema_version": 1, "cases": {}}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            manifest = json.load(file)
    for case_id in case_ids:
        manifest["cases"][case_id] = get_expected_entries(data_dir, case_id)
    manifest["cases"] = dict(sorted(manifest["cases"].items()))
    fitatype.write_json(manifest, path)


def check_verification_manifest(data_dir: str) -> List[str]:
    """
    Compare the expected outputs on disk with the verification manifest.

    :return: the problems: a missing, extra, or changed file
    """
    path = fitatype.get_verification_manifest_path(data_dir)
    with open(path, encoding="utf-8") as file:
        manifest = json.load(file)
    problems: List[str] = []
    for case_id, recorded in sorted(manifest["cases"].items()):
        actual = get_expected_entries(data_dir, case_id)
        for variant in sorted(set(recorded) | set(actual)):
            names = set(recorded.get(variant, {})) | set(actual.get(variant, {}))
            for name in sorted(names):
                old = recorded.get(variant, {}).get(name)
                new = actual.get(variant, {}).get(name)
                if old != new:
                    problems.append(
                        f"{case_id} {variant} {name}: recorded={old} actual={new}"
                    )
    return problems


def _update_gaps_file(data_dir: str, case_gaps: Dict[str, Any]) -> None:
    """
    Merge the gaps of the processed cases into `expected_gaps.json`.

    `inf` margins are written as the string `"inf"` to keep the file valid JSON.
    """
    path = fitatype.get_expected_gaps_path(data_dir)
    all_gaps: Dict[str, Any] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            all_gaps = json.load(file)
    text = json.dumps(case_gaps).replace("Infinity", '"inf"')
    all_gaps.update(json.loads(text))
    fitatype.write_json(all_gaps, path)


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data_dir",
        action="store",
        required=True,
        help="Dir of the generated data, e.g., data",
    )
    parser.add_argument(
        "--case_id",
        action="append",
        default=[],
        help="Case to process, e.g., FTS-01A; repeat it; default: every case in"
        " the manifest",
    )
    parser.add_argument(
        "--cases_dir",
        action="store",
        default=os.path.join(_PROJECT_DIR, "cases"),
        help="Dir of the case dirs",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only compare the expected outputs with the verification manifest",
    )
    parser.add_argument(
        "--log_level", action="store", default="INFO", help="Logging level"
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    if args.check:
        problems = check_verification_manifest(args.data_dir)
        for problem in problems:
            print(f"- {problem}")
        print(f"check: {len(problems)} problems")
        return 1 if problems else 0
    case_ids = args.case_id
    if not case_ids:
        with open(
            fitatype.get_manifest_path(args.data_dir), encoding="utf-8"
        ) as f:
            case_ids = sorted(json.load(f)["cases"])
    # Run the code as `runner` in the benchmark image, where this runs as root.
    user = fitagrad.RUNNER_USER if os.geteuid() == 0 else None
    all_problems: List[str] = []
    case_gaps: Dict[str, Any] = {}
    for case_id in case_ids:
        fitatype.check_case_id(case_id)
        problems, gaps = make_case(args.data_dir, args.cases_dir, case_id, user)
        all_problems.extend(problems)
        if not problems:
            case_gaps[case_id] = gaps
    if case_gaps:
        _update_gaps_file(args.data_dir, case_gaps)
        _update_verification_manifest(args.data_dir, sorted(case_gaps))
    for problem in all_problems:
        print(f"- {problem}")
    print(
        f"make_expected: {len(case_gaps)} of {len(case_ids)} cases written,"
        f" {len(all_problems)} problems"
    )
    return 1 if all_problems else 0


if __name__ == "__main__":
    sys.exit(_main(_parse()))
