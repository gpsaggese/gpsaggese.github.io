#!/usr/bin/env python
"""
Validate a frozen file of daily historical prices and write case inputs from it.

Experiment 2 (`D76`) takes the inputs of its historical instances from one frozen
CSV file of daily SPY sessions, kept private outside the repo. This script:
- Checks the SHA-256 of the frozen file before any use
- Validates it: date coverage against the NYSE sessions of 2019 to 2024, missing
  and duplicate dates, invalid prices, OHLC consistency, and volume
- Writes the inputs of each variant of a case, one non-overlapping date window
  per variant, into `<DATA_DIR>/fts_<id>/<variant>/` with the `params.json` of
  the variant, in the layout of `fin_ts_agents_generate_data.py`, so that
  `fin_ts_agents_make_expected.py` and `harbor/fin_ts_agents_build_tasks.py` read
  them unchanged
- Records the source file, the windows, and the SHA-256 of each written file in
  `<DATA_DIR>/manifest.json`

The windows file maps each case id to its input file, its column mapping, and one
window per variant, e.g.:
{
  "FTS-09A": {
    "input_file": "prices.csv",
    "columns": {"date": "date", "close": "adj_close"},
    "windows": {"visible": ["2019-01-02", "2020-12-31"], "hidden_1": [...]}
  }
}

The windows of a case are grading material: keep the file private until the
trials end. The script writes only outside the project dir.

Usage:
> python fin_ts_agents_historical.py --frozen_file <PRIVATE>/spy.csv \
    --sha256 <SHA256> --validate_only
> python fin_ts_agents_historical.py --frozen_file <PRIVATE>/spy.csv \
    --sha256 <SHA256> --windows_file <PRIVATE>/windows.json \
    --data_dir <PRIVATE>/data_hist --case_id FTS-09A

Import as:

import fin_ts_agents_historical as fitahist
"""

import argparse
import datetime
import hashlib
import importlib
import io
import itertools
import json
import logging
import math
import os
import shutil
import sys
from typing import Any, Dict, List, Tuple

import fin_ts_agents_types as fitatype
import pandas as pd

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# The CSV format of `fin_ts_agents_generate_data.py`, so that both writers give
# the same bytes for the same frame.
_FLOAT_FORMAT = "%.10g"

# Full-day closures of the NYSE in 2019 to 2024, from the exchange's holiday
# calendars; early closes are sessions and are not listed.
NYSE_HOLIDAYS: Tuple[str, ...] = (
    # 2019.
    "2019-01-01",
    "2019-01-21",
    "2019-02-18",
    "2019-04-19",
    "2019-05-27",
    "2019-07-04",
    "2019-09-02",
    "2019-11-28",
    "2019-12-25",
    # 2020.
    "2020-01-01",
    "2020-01-20",
    "2020-02-17",
    "2020-04-10",
    "2020-05-25",
    "2020-07-03",
    "2020-09-07",
    "2020-11-26",
    "2020-12-25",
    # 2021.
    "2021-01-01",
    "2021-01-18",
    "2021-02-15",
    "2021-04-02",
    "2021-05-31",
    "2021-07-05",
    "2021-09-06",
    "2021-11-25",
    "2021-12-24",
    # 2022: New Year's Day falls on a Saturday and is not observed.
    "2022-01-17",
    "2022-02-21",
    "2022-04-15",
    "2022-05-30",
    "2022-06-20",
    "2022-07-04",
    "2022-09-05",
    "2022-11-24",
    "2022-12-26",
    # 2023.
    "2023-01-02",
    "2023-01-16",
    "2023-02-20",
    "2023-04-07",
    "2023-05-29",
    "2023-06-19",
    "2023-07-04",
    "2023-09-04",
    "2023-11-23",
    "2023-12-25",
    # 2024.
    "2024-01-01",
    "2024-01-15",
    "2024-02-19",
    "2024-03-29",
    "2024-05-27",
    "2024-06-19",
    "2024-07-04",
    "2024-09-02",
    "2024-11-28",
    "2024-12-25",
)
CALENDAR_START = "2019-01-01"
CALENDAR_END = "2024-12-31"

_PRICE_COLUMNS = ("open", "high", "low", "close", "adj_close")


# #############################################################################
# Calendar and frozen file
# #############################################################################


def get_expected_sessions(start: str, end: str) -> List[str]:
    """
    Return the NYSE sessions from `start` to `end`, both included, as ISO dates.

    :raises ValueError: if the range leaves 2019 to 2024, the years of the list
    """
    if start < CALENDAR_START or end > CALENDAR_END or start > end:
        raise ValueError(
            f"Range {start} to {end} is outside {CALENDAR_START} to"
            f" {CALENDAR_END}"
        )
    holidays = set(NYSE_HOLIDAYS)
    day = datetime.date.fromisoformat(start)
    last = datetime.date.fromisoformat(end)
    sessions = []
    while day <= last:
        iso = day.isoformat()
        if day.weekday() < 5 and iso not in holidays:
            sessions.append(iso)
        day += datetime.timedelta(days=1)
    return sessions


def get_sha256(path: str) -> str:
    """
    Return the SHA-256 hex digest of the bytes of a file.
    """
    with open(path, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    return digest


def read_frozen(path: str, sha256: str) -> pd.DataFrame:
    """
    Read the frozen file after checking its SHA-256.

    Every column is read as text, so that no value changes before it is
    validated.

    :raises ValueError: if the digest differs or there is no `date` column
    """
    actual = get_sha256(path)
    if actual != sha256:
        raise ValueError(
            f"SHA-256 of '{path}' is {actual}, expected {sha256}: the frozen"
            " file changed"
        )
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "date" not in df.columns:
        raise ValueError(f"'{path}' has no 'date' column: {list(df.columns)}")
    return df


# #############################################################################
# Validation
# #############################################################################


def _to_float(value: str) -> float:
    """
    Return a field as a float, or NaN if it is empty or not a number.
    """
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    return number


def validate(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate a frozen frame of daily sessions.

    :param df: the frame of `read_frozen()`, every column as text
    :return: the statistics and the problems; `problems` is empty for a valid
        frame
    """
    problems: List[str] = []
    dates = list(df["date"])
    bad_dates = []
    for value in dates:
        try:
            ok = datetime.date.fromisoformat(value).isoformat() == value
        except ValueError:
            ok = False
        if not ok:
            bad_dates.append(value)
    if bad_dates:
        problems.append(f"{len(bad_dates)} dates are not ISO YYYY-MM-DD")
    duplicates = sorted({d for d in dates if dates.count(d) > 1})
    if duplicates:
        problems.append(f"{len(duplicates)} duplicate dates")
    if dates != sorted(dates):
        problems.append("dates are not sorted ascending")
    stats: Dict[str, Any] = {
        "n_rows": len(df),
        "columns": list(df.columns),
        "first_date": min(dates) if dates else None,
        "last_date": max(dates) if dates else None,
        "rows_by_year": {},
        "duplicate_dates": duplicates,
        "bad_dates": bad_dates,
    }
    for value in sorted(set(dates) - set(bad_dates)):
        year = value[:4]
        stats["rows_by_year"][year] = stats["rows_by_year"].get(year, 0) + 1
    # Coverage against the exchange calendar.
    in_range = [d for d in set(dates) - set(bad_dates)]
    if in_range:
        start = max(min(in_range), CALENDAR_START)
        end = min(max(in_range), CALENDAR_END)
        expected = get_expected_sessions(start, end)
        stats["expected_sessions"] = len(expected)
        stats["missing_sessions"] = sorted(set(expected) - set(dates))
        stats["extra_dates"] = sorted(set(in_range) - set(expected))
        if stats["missing_sessions"]:
            problems.append(f"{len(stats['missing_sessions'])} missing sessions")
        if stats["extra_dates"]:
            problems.append(
                f"{len(stats['extra_dates'])} dates are not NYSE sessions"
            )
    # Prices.
    price_columns = [c for c in _PRICE_COLUMNS if c in df.columns]
    invalid: Dict[str, int] = {}
    values: Dict[str, List[float]] = {}
    for column in price_columns:
        values[column] = [_to_float(v) for v in df[column]]
        invalid[column] = sum(
            1 for v in values[column] if not math.isfinite(v) or v <= 0
        )
        if invalid[column]:
            problems.append(f"{invalid[column]} invalid values in '{column}'")
    stats["invalid_prices"] = invalid
    # OHLC consistency on the rows with 4 valid prices.
    if all(c in values for c in ("open", "high", "low", "close")):
        violations = []
        for i, date in enumerate(dates):
            o, h, l, c = (values[k][i] for k in ("open", "high", "low", "close"))
            is_valid = all(math.isfinite(x) and x > 0 for x in (o, h, l, c))
            is_consistent = l <= min(o, c) and h >= max(o, c) and l <= h
            if is_valid and not is_consistent:
                violations.append(date)
        stats["ohlc_violations"] = violations
        if violations:
            problems.append(
                f"{len(violations)} rows break low <= open, close <= high"
            )
    # Volume: a positive integer.
    if "volume" in df.columns:
        bad_volume = []
        for date, value in zip(dates, df["volume"]):
            number = _to_float(value)
            if not (
                math.isfinite(number) and number > 0 and number == int(number)
            ):
                bad_volume.append(date)
        stats["invalid_volume"] = bad_volume
        if bad_volume:
            problems.append(
                f"{len(bad_volume)} rows have no positive integer volume"
            )
    stats["problems"] = problems
    return stats


# #############################################################################
# Case inputs
# #############################################################################


def _frame_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    Serialize a frame in the CSV format of the data generator.
    """
    buffer = io.StringIO()
    df.to_csv(
        buffer, index=False, float_format=_FLOAT_FORMAT, lineterminator="\n"
    )
    return buffer.getvalue().encode("utf-8")


def _check_private_output(data_dir: str) -> None:
    """
    Refuse to write historical inputs inside the project dir.

    The redistribution of the source data is not established, and the windows
    are grading material.
    """
    out = os.path.realpath(data_dir)
    project = os.path.realpath(_PROJECT_DIR)
    if out == project or out.startswith(project + os.sep):
        raise ValueError(
            f"Historical inputs are written only outside '{project}', not to"
            f" '{data_dir}'"
        )


def _load_spec(cases_dir: str, case_id: str) -> fitatype.CaseSpec:
    """
    Import `SPEC` from the spec module of a case.
    """
    fitatype.check_case_id(case_id)
    case_name = fitatype.get_case_name(case_id)
    case_dir = os.path.join(cases_dir, case_name)
    if case_dir not in sys.path:
        sys.path.insert(0, case_dir)
    module = importlib.import_module(f"{case_name}_spec")
    spec: fitatype.CaseSpec = module.SPEC
    return spec


def _load_injector(cases_dir: str, case_id: str) -> Any:
    """
    Return the `inject_issues` function of the data module of a case, or `None`.

    A case that plants data-quality issues in its historical inputs defines, in
    `<case>_data.py`:
    `inject_issues(frame, variant_name, params) -> (frame, injected)`, a
    deterministic function of its arguments, where `injected` lists each planted
    issue as text.
    """
    case_name = fitatype.get_case_name(case_id)
    case_dir = os.path.join(cases_dir, case_name)
    injector = None
    if os.path.isfile(os.path.join(case_dir, f"{case_name}_data.py")):
        if case_dir not in sys.path:
            sys.path.insert(0, case_dir)
        module = importlib.import_module(f"{case_name}_data")
        injector = getattr(module, "inject_issues", None)
    return injector


def _check_windows(
    spec: fitatype.CaseSpec, windows: Dict[str, List[str]]
) -> List[Tuple[str, str, str]]:
    """
    Return the window of each variant, in the order of the spec.

    :raises ValueError: if a variant has no window, a window is empty or
        inverted, or 2 windows overlap
    """
    names = [variant.get_name() for variant in spec.get_variants()]
    if sorted(windows) != sorted(names):
        raise ValueError(
            f"{spec.case_id}: windows for {sorted(windows)}, variants {names}"
        )
    ordered = []
    for name in names:
        start, end = windows[name]
        if start > end:
            raise ValueError(f"{spec.case_id} {name}: window {start} > {end}")
        ordered.append((name, start, end))
    spans = sorted((start, end, name) for name, start, end in ordered)
    for (_, end_a, name_a), (start_b, _, name_b) in itertools.pairwise(spans):
        if start_b <= end_a:
            raise ValueError(
                f"{spec.case_id}: windows of {name_a} and {name_b} overlap"
            )
    return ordered


def write_case_inputs(
    frozen: pd.DataFrame,
    spec: fitatype.CaseSpec,
    case_config: Dict[str, Any],
    data_dir: str,
    *,
    injector: Any = None,
) -> Dict[str, Any]:
    """
    Write the inputs of every variant of one case from the frozen frame.

    :param frozen: the frame of `read_frozen()`
    :param case_config: the entry of the case in the windows file
    :param injector: the `inject_issues` function of the case, or `None` to
        write the clean window
    :return: the manifest entry of the case
    """
    input_file = case_config["input_file"]
    columns: Dict[str, str] = case_config["columns"]
    if list(spec.input_files) != [input_file]:
        raise ValueError(
            f"{spec.case_id}: input files {list(spec.input_files)}, the windows"
            f" file names '{input_file}'"
        )
    missing = sorted(set(columns.values()) - set(frozen.columns))
    if missing:
        raise ValueError(f"{spec.case_id}: frozen file lacks columns {missing}")
    variants: Dict[str, Any] = {}
    for variant, (name, start, end) in zip(
        spec.get_variants(), _check_windows(spec, case_config["windows"])
    ):
        rows = frozen[(frozen["date"] >= start) & (frozen["date"] <= end)]
        expected = get_expected_sessions(start, end)
        if list(rows["date"]) != expected:
            raise ValueError(
                f"{spec.case_id} {name}: the window does not hold exactly the"
                f" {len(expected)} sessions from {start} to {end}"
            )
        frame = pd.DataFrame(
            {
                out: (rows[src] if out == "date" else rows[src].astype(float))
                for out, src in columns.items()
            }
        )
        injected: List[str] = []
        if injector is not None:
            # Plant the issues of the variant on the clean window (`D82`).
            frame, injected = injector(frame, name, variant.params)
        data = _frame_to_csv_bytes(frame)
        params_text = json.dumps(variant.params, indent=2, sort_keys=True) + "\n"
        variant_dir = fitatype.get_variant_dir(data_dir, spec.case_id, name)
        if os.path.isdir(variant_dir):
            shutil.rmtree(variant_dir)
        os.makedirs(variant_dir)
        with open(os.path.join(variant_dir, input_file), "wb") as file:
            file.write(data)
        with open(
            os.path.join(variant_dir, fitatype.PARAMS_FILE),
            "w",
            encoding="utf-8",
        ) as file:
            file.write(params_text)
        variants[name] = {
            "window": [start, end],
            "params": variant.params,
            "edge_cases": list(injected),
            "structural_change": (
                "natural: a historical window, nothing injected"
                if not injected
                else "a historical window with injected issues, see edge_cases"
            ),
            "files": {
                input_file: {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "rows": len(frame),
                },
                fitatype.PARAMS_FILE: {
                    "sha256": hashlib.sha256(params_text.encode()).hexdigest(),
                    "rows": None,
                },
            },
        }
        _LOG.info("Wrote %s %s: %s to %s", spec.case_id, name, start, end)
    return {"columns": columns, "variants": variants}


def _get_data_version(cases: Dict[str, Any]) -> str:
    """
    Return the first 12 hex chars of the SHA-256 of the sorted list of files.

    Same digest as `fin_ts_agents_generate_data.py`.
    """
    lines = []
    for case_id, case in sorted(cases.items()):
        for variant_name, variant in sorted(case["variants"].items()):
            for name, info in sorted(variant["files"].items()):
                lines.append(f"{case_id}/{variant_name}/{name} {info['sha256']}")
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return digest[:12]


def write_inputs(
    frozen_file: str,
    sha256: str,
    windows: Dict[str, Any],
    data_dir: str,
    cases_dir: str,
    case_ids: List[str],
) -> Dict[str, Any]:
    """
    Write the inputs of the cases and update the manifest of `data_dir`.

    :return: the new manifest
    """
    _check_private_output(data_dir)
    frozen = read_frozen(frozen_file, sha256)
    problems = validate(frozen)["problems"]
    if problems:
        raise ValueError(f"The frozen file is not valid: {problems}")
    path = fitatype.get_manifest_path(data_dir)
    manifest: Dict[str, Any] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            manifest = json.load(file)
    source = {"file": os.path.basename(frozen_file), "sha256": sha256}
    if manifest.get("source", source) != source:
        raise ValueError(
            f"The manifest in '{data_dir}' comes from {manifest['source']}"
        )
    cases = dict(manifest.get("cases", {}))
    os.makedirs(data_dir, exist_ok=True)
    for case_id in case_ids:
        spec = _load_spec(cases_dir, case_id)
        cases[case_id] = write_case_inputs(
            frozen,
            spec,
            windows[case_id],
            data_dir,
            injector=_load_injector(cases_dir, case_id),
        )
    manifest = {
        "schema_version": fitatype.SCHEMA_VERSION,
        "data_version": _get_data_version(cases),
        "kind": "historical",
        "source": source,
        "cases": cases,
    }
    fitatype.write_json(manifest, path)
    return manifest


# #############################################################################
# Command line
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--frozen_file", required=True, help="Frozen CSV file")
    parser.add_argument(
        "--sha256", required=True, help="Expected SHA-256 of the frozen file"
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Print the validation of the frozen file as JSON and exit",
    )
    parser.add_argument("--windows_file", help="JSON file of the windows")
    parser.add_argument("--data_dir", help="Private output dir")
    parser.add_argument(
        "--cases_dir", default=os.path.join(_PROJECT_DIR, "cases")
    )
    parser.add_argument("--case_id", action="append", default=[])
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    if args.validate_only:
        stats = validate(read_frozen(args.frozen_file, args.sha256))
        print(json.dumps(stats, indent=1, sort_keys=True))
        return 1 if stats["problems"] else 0
    if not (args.windows_file and args.data_dir and args.case_id):
        parser.error("--windows_file, --data_dir, and --case_id are required")
    with open(args.windows_file, encoding="utf-8") as file:
        windows = json.load(file)
    manifest = write_inputs(
        args.frozen_file,
        args.sha256,
        windows,
        args.data_dir,
        args.cases_dir,
        args.case_id,
    )
    print(f"historical: data_version={manifest['data_version']}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(_parse()))
