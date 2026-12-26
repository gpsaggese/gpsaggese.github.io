#!/usr/bin/env python
"""
Check the format of the output files of a submission against `contract.json`.

The checker reports wrong names, columns, types, row counts, sort orders, and empty
fields; it never compares a value with an expected one (`D30` in
`docs/03-decisions.md`). The Harbor task builder copies this file alone into the
agent container as `/app/check_format.py`, so it imports only the standard library.

Usage, in the agent container:
> python /app/check_format.py
> python /app/check_format.py --output_dir /app/output --input_dir /app/input \
    --contract /app/contract.json

Import as:

import fin_ts_agents_check_format as fitachfo
"""

import argparse
import csv
import datetime
import json
import logging
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

_LOG = logging.getLogger(__name__)

# Dir of this script: `/app` in the agent container.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Report at most this many problems per output file.
_MAX_PROBLEMS_PER_FILE = 10

_SCHEMA_VERSION = 1
_ROWS_ANY = "any"
_ROWS_SAME_AS_PREFIX = "same_as:"
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INT_RE = re.compile(r"-?\d+")


# #############################################################################
# Values
# #############################################################################


def _parse_csv_value(text: str, value_type: str) -> Any:
    """
    Parse one non-empty CSV field into a comparable value.

    :param text: the field, e.g., `2026-01-02` or `0.0125`
    :param value_type: `date`, `float`, `int`, or `str`
    :return: the parsed value
    :raises ValueError: if the field does not have the type
    """
    if value_type == "date":
        if not _DATE_RE.fullmatch(text):
            raise ValueError(f"'{text}' is not a date YYYY-MM-DD")
        value: Any = datetime.date.fromisoformat(text)
    elif value_type == "float":
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(
                f"'{text}' is not a finite float; write an undefined value as an"
                " empty field"
            )
    elif value_type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"'{text}' is not an int")
        value = int(text)
    elif value_type == "str":
        value = text
    else:
        raise ValueError(f"unknown type '{value_type}'")
    return value


def _check_json_value(value: Any, value_type: str) -> Optional[str]:
    """
    Return why a JSON value does not have the type, or None if it has it.
    """
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    problem = None
    if value_type == "int":
        if not (isinstance(value, int) and not isinstance(value, bool)):
            problem = "is not an int"
    elif value_type == "float":
        if not is_number or not math.isfinite(value):
            problem = "is not a finite number"
    elif value_type == "str":
        if not isinstance(value, str):
            problem = "is not a string"
    elif value_type == "date":
        if not (isinstance(value, str) and _DATE_RE.fullmatch(value)):
            problem = "is not a date string YYYY-MM-DD"
        else:
            try:
                datetime.date.fromisoformat(value)
            except ValueError:
                problem = "is not a valid date"
    elif value_type == "object":
        if not isinstance(value, dict):
            problem = "is not a JSON object"
    else:
        problem = f"has unknown type '{value_type}'"
    return problem


# #############################################################################
# Files
# #############################################################################


def _read_csv_rows(path: str) -> List[List[str]]:
    """
    Read all the rows of a CSV file, header included.

    :raises ValueError: if the file is not UTF-8 or not valid CSV
    """
    # The file comes from an untrusted submission: report a decoding error
    # instead of crashing.
    try:
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))
    except (UnicodeDecodeError, csv.Error) as e:
        raise ValueError(f"cannot be read as UTF-8 CSV: {e}") from e
    return rows


def _check_csv(output: Dict[str, Any], path: str, input_dir: str) -> List[str]:
    """
    Check one CSV output file against its contract entry.

    :param output: one entry of `outputs` in `contract.json`
    :param path: path of the output file
    :param input_dir: dir of the inputs, for the `same_as:` row rules
    :return: the problems, each prefixed by the file name
    """
    name = output["file"]
    columns: Dict[str, str] = output["columns"]
    nullable = set(output["nullable"])
    problems: List[str] = []
    try:
        rows = _read_csv_rows(path)
    except ValueError as e:
        return [f"{name}: {e}"]
    if not rows:
        return [f"{name}: the file is empty, a header row is required"]
    # Check the header.
    header, data = rows[0], rows[1:]
    expected_header = list(columns)
    if header != expected_header:
        problems.append(
            f"{name}: columns {header} differ from the contract {expected_header}"
        )
        return problems
    # Check every field: count, emptiness, and type.
    keys: List[Optional[Tuple[Any, ...]]] = []
    sort_by: List[str] = output["sort_by"]
    for row_idx, row in enumerate(data):
        line = row_idx + 2
        if len(row) != len(header):
            problems.append(
                f"{name}: line {line} has {len(row)} fields, expected {len(header)}"
            )
            keys.append(None)
            continue
        values: Dict[str, Any] = {}
        for column, text in zip(header, row):
            if text == "":
                if column not in nullable:
                    problems.append(
                        f"{name}: line {line} column '{column}' is empty, but the"
                        " column is not nullable"
                    )
                continue
            try:
                values[column] = _parse_csv_value(text, columns[column])
            except ValueError as e:
                problems.append(f"{name}: line {line} column '{column}': {e}")
        is_key_valid = all(column in values for column in sort_by)
        keys.append(
            tuple(values[column] for column in sort_by) if is_key_valid else None
        )
    # Check the row count.
    rows_rule: str = output["rows"]
    if rows_rule.startswith(_ROWS_SAME_AS_PREFIX):
        input_file = rows_rule[len(_ROWS_SAME_AS_PREFIX) :]
        input_path = os.path.join(input_dir, input_file)
        try:
            n_expected = len(_read_csv_rows(input_path)) - 1
        except (OSError, ValueError) as e:
            problems.append(f"{name}: cannot read input '{input_file}': {e}")
        else:
            if len(data) != n_expected:
                problems.append(
                    f"{name}: {len(data)} data rows, expected {n_expected}, one per"
                    f" data row of input '{input_file}'"
                )
    elif rows_rule != _ROWS_ANY:
        problems.append(
            f"{name}: unknown rows rule '{rows_rule}' in the contract"
        )
    # Check that the sort key strictly increases.
    for row_idx in range(1, len(keys)):
        previous, current = keys[row_idx - 1], keys[row_idx]
        if previous is not None and current is not None and current <= previous:
            problems.append(
                f"{name}: line {row_idx + 2} is not after line {row_idx + 1} in"
                f" the strictly increasing order of {sort_by}"
            )
            break
    return problems


def _check_json(output: Dict[str, Any], path: str) -> List[str]:
    """
    Check one JSON output file against its contract entry.

    :param output: one entry of `outputs` in `contract.json`
    :param path: path of the output file
    :return: the problems, each prefixed by the file name
    """
    name = output["file"]
    columns: Dict[str, str] = output["columns"]
    nullable = set(output["nullable"])
    # The file comes from an untrusted submission: report a parsing error instead
    # of crashing.
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return [f"{name}: cannot be read as UTF-8 JSON: {e}"]
    if not isinstance(data, dict):
        return [f"{name}: the top level must be a JSON object"]
    problems: List[str] = []
    missing = [key for key in columns if key not in data]
    extra = sorted(key for key in data if key not in columns)
    if missing:
        problems.append(f"{name}: missing keys {missing}")
    if extra:
        problems.append(f"{name}: unexpected keys {extra}")
    for key, value_type in columns.items():
        if key not in data:
            continue
        value = data[key]
        if value is None:
            if key not in nullable:
                problems.append(
                    f"{name}: key '{key}' is null, but the key is not nullable"
                )
            continue
        problem = _check_json_value(value, value_type)
        if problem is not None:
            problems.append(f"{name}: key '{key}' {problem}")
    return problems


# #############################################################################
# Contract
# #############################################################################


def check_output_dir(
    contract: Dict[str, Any], output_dir: str, input_dir: str
) -> List[str]:
    """
    Check every output file of a contract.

    :param contract: content of `contract.json`
    :param output_dir: dir with the output files of the submission
    :param input_dir: dir with the inputs, for the `same_as:` row rules
    :return: the problems; empty if the format is right
    """
    if contract.get("schema_version") != _SCHEMA_VERSION:
        return [f"contract.json: unsupported schema_version in {contract}"]
    problems: List[str] = []
    if not os.path.isdir(output_dir):
        problems.append(f"the output dir '{output_dir}' does not exist")
        return problems
    for output in contract["outputs"]:
        name = output["file"]
        path = os.path.join(output_dir, name)
        if not os.path.isfile(path):
            problems.append(f"{name}: missing in the output dir")
            continue
        if name.endswith(".csv"):
            file_problems = _check_csv(output, path, input_dir)
        else:
            file_problems = _check_json(output, path)
        if len(file_problems) > _MAX_PROBLEMS_PER_FILE:
            n_more = len(file_problems) - _MAX_PROBLEMS_PER_FILE
            file_problems = file_problems[:_MAX_PROBLEMS_PER_FILE] + [
                f"{name}: ... and {n_more} more problems"
            ]
        problems.extend(file_problems)
    return problems


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output_dir",
        action="store",
        default=os.path.join(_APP_DIR, "output"),
        help="Dir with the output files to check",
    )
    parser.add_argument(
        "--input_dir",
        action="store",
        default=os.path.join(_APP_DIR, "input"),
        help="Dir with the inputs, for the row counts",
    )
    parser.add_argument(
        "--contract",
        action="store",
        default=os.path.join(_APP_DIR, "contract.json"),
        help="Path of contract.json",
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    with open(args.contract, encoding="utf-8") as file:
        contract = json.load(file)
    problems = check_output_dir(contract, args.output_dir, args.input_dir)
    if problems:
        print(f"FAIL: {len(problems)} format problems")
        for problem in problems:
            print(f"- {problem}")
        rc = 1
    else:
        n_files = len(contract["outputs"])
        print(f"OK: the {n_files} output files match the format of the contract")
        print("This check does not compare any value with the expected one")
        rc = 0
    return rc


if __name__ == "__main__":
    sys.exit(_main(_parse()))
