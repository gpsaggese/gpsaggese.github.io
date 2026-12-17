"""
Shared types, constants, and path getters of the benchmark.

This is the leaf module of the project: it imports only the standard library and no
project module (`ARCH1.3`). The interface is frozen once the parallel work starts:
only the coordinator changes it, with a decision in `docs/03-decisions.md`.

Import as:

import fin_ts_agents_types as fitatype
"""

import dataclasses
import json
import logging
import os
import re
from typing import Any, Dict, List, Tuple

_LOG = logging.getLogger(__name__)

# #############################################################################
# Constants
# #############################################################################

# Root of every random stream, see `docs/02.2-design.data_generation.md`.
MASTER_SEED = 20261203

# Case id -> case number, used in the seed of each variant.
CASE_NUMBERS: Dict[str, int] = {
    "FTS-01A": 1,
    "FTS-01B": 2,
    "FTS-02A": 3,
    "FTS-02B": 4,
    "FTS-03A": 5,
    "FTS-03B": 6,
    "FTS-04A": 7,
    "FTS-04B": 8,
    "FTS-05A": 9,
    "FTS-05B": 10,
    "FTS-06A": 11,
    "FTS-06B": 12,
    # Cases of Experiment 2, new families (`D76`).
    "FTS-07A": 13,
    "FTS-08A": 14,
    "FTS-09A": 15,
    "FTS-10A": 16,
}

# Cases of the published pilot release, which the default runs of the data
# generator and of the task builder cover; a follow-up case is opt-in by
# `--case_id`, so that adding its dir keeps the defaults and the pilot bundles
# (`D70`).
PILOT_CASE_IDS = ("FTS-01A", "FTS-01B", "FTS-02A")

# Family id -> family name.
FAMILY_NAMES: Dict[str, str] = {
    "FTS-01": "Financial Returns",
    "FTS-02": "Market Calendars and Data Quality",
    "FTS-03": "Rolling Statistics and Volatility",
    "FTS-04": "Temporal Feature Engineering",
    "FTS-05": "Time-Series Model Evaluation",
    "FTS-06": "Financial Strategy Backtesting",
    "FTS-07": "Exploratory Data Analysis",
    "FTS-08": "Anomaly Detection",
    "FTS-09": "Financial Risk and Drawdowns",
    "FTS-10": "Financial Forecasting",
}

# Types of an output column or JSON key.
# - `date`: an ISO date `YYYY-MM-DD`
# - `object`: a JSON object, only in JSON outputs
CSV_TYPES = ("date", "float", "int", "str")
JSON_TYPES = CSV_TYPES + ("object",)

# Row rules of a CSV output.
# - `any`: the row count is not checked by the format checker
# - `same_as:<input file>`: one row per data row of that input file
ROWS_ANY = "any"
ROWS_SAME_AS_PREFIX = "same_as:"

# Version of the JSON files written from a `CaseSpec`.
SCHEMA_VERSION = 1

# Fixed file names.
PARAMS_FILE = "params.json"
CONTRACT_FILE = "contract.json"
TOLERANCES_FILE = "tolerances.json"
MANIFEST_FILE = "manifest.json"
EXPECTED_GAPS_FILE = "expected_gaps.json"
# Private checksums of the expected outputs, apart from the data manifest of the
# inputs (`D52`).
VERIFICATION_MANIFEST_FILE = "verification_manifest.json"

# Output files of an experiment dir, per `ARCH3.6`.
_EXPERIMENT_FILES: Dict[str, str] = {
    "protocol": "00-protocol.json",
    "cohort": "01-cohort.json",
    "runs": "02-collect.runs.json",
    "regrade": "03-regrade.results.json",
    "metrics": "04-analyze.metrics.json",
}


# #############################################################################
# Validation
# #############################################################################


def _check(condition: bool, message: str) -> None:
    """
    Raise `ValueError` with `message` if `condition` is false.

    The course `hdbg` helpers are not in the benchmark image, see `D46` in
    `docs/03-decisions.md`.
    """
    if not condition:
        raise ValueError(message)


def check_case_id(case_id: str) -> None:
    """
    Check that `case_id` is a registered case id, e.g., `FTS-01A`.
    """
    _check(case_id in CASE_NUMBERS, f"Invalid case_id='{case_id}'")


# #############################################################################
# Tolerance
# #############################################################################


@dataclasses.dataclass(frozen=True)
class Tolerance:
    """
    Tolerance of a float column, with the semantics of `numpy.isclose()`.

    A value `a` matches the expected value `b` when
    `|a - b| <= atol + rtol * |b|`.
    """

    rtol: float
    atol: float

    def __post_init__(self) -> None:
        _check(self.rtol >= 0, f"Invalid rtol={self.rtol}")
        _check(self.atol >= 0, f"Invalid atol={self.atol}")


# #############################################################################
# OutputSpec
# #############################################################################


@dataclasses.dataclass(frozen=True)
class OutputSpec:
    """
    Contract of one output file: its name, columns, types, rows, and tolerances.

    A `.csv` file has a header row and one record per row; a `.json` file holds one
    JSON object whose keys are the columns.
    """

    # File name in the output dir, e.g., `returns.csv` or `summary.json`.
    file: str
    # Column or key name -> type from `CSV_TYPES` or `JSON_TYPES`, in file order.
    columns: Dict[str, str]
    # CSV only: `ROWS_ANY` or `same_as:<input file>`; `""` for JSON.
    rows: str
    # CSV only: the columns of the ascending sort key, unique per row; `()` for
    # JSON.
    sort_by: Tuple[str, ...]
    # Columns that may hold an empty CSV field or a JSON `null`.
    nullable: Tuple[str, ...]
    # Float column -> tolerance; every float column has one.
    tolerances: Dict[str, Tolerance]

    def __post_init__(self) -> None:
        is_csv = self.is_csv()
        _check(
            is_csv or self.file.endswith(".json"),
            f"File '{self.file}' must end with '.csv' or '.json'",
        )
        _check(
            re.fullmatch(r"[A-Za-z0-9_]+\.(csv|json)", self.file) is not None,
            f"Invalid file name '{self.file}'",
        )
        _check(len(self.columns) > 0, f"'{self.file}' has no columns")
        valid_types = CSV_TYPES if is_csv else JSON_TYPES
        for column, column_type in self.columns.items():
            _check(
                column_type in valid_types,
                f"'{self.file}': column '{column}' has invalid type"
                f" '{column_type}'",
            )
        if is_csv:
            _check(
                self.rows == ROWS_ANY
                or self.rows.startswith(ROWS_SAME_AS_PREFIX),
                f"'{self.file}': invalid rows='{self.rows}'",
            )
            _check(len(self.sort_by) > 0, f"'{self.file}': empty sort_by")
        else:
            _check(self.rows == "", f"'{self.file}': rows must be ''")
            _check(self.sort_by == (), f"'{self.file}': sort_by must be ()")
        for column in self.sort_by + self.nullable:
            _check(
                column in self.columns,
                f"'{self.file}': unknown column '{column}'",
            )
        for column in self.sort_by:
            _check(
                column not in self.nullable,
                f"'{self.file}': sort column '{column}' cannot be nullable",
            )
        float_columns = sorted(
            column
            for column, column_type in self.columns.items()
            if column_type == "float"
        )
        _check(
            sorted(self.tolerances) == float_columns,
            f"'{self.file}': tolerances {sorted(self.tolerances)} must cover"
            f" exactly the float columns {float_columns}",
        )

    def is_csv(self) -> bool:
        """
        Return whether the output is a CSV file.
        """
        return self.file.endswith(".csv")


# #############################################################################
# VariantSpec
# #############################################################################


@dataclasses.dataclass(frozen=True)
class VariantSpec:
    """
    One input variant of a case: number `0` is visible, `1, 2, ...` are hidden.
    """

    variant_no: int
    # Values written to `params.json` of the variant.
    params: Dict[str, Any]
    # Names of the planted edge cases, recorded in the data manifest.
    edge_cases: Tuple[str, ...]
    # What differs from the visible variant besides the seed; `""` if visible.
    structural_change: str

    def __post_init__(self) -> None:
        _check(self.variant_no >= 0, f"Invalid variant_no={self.variant_no}")
        is_hidden = self.variant_no > 0
        _check(
            is_hidden == (self.structural_change != ""),
            f"Variant {self.variant_no}: a hidden variant needs a"
            " structural_change, and the visible one has none",
        )

    def get_name(self) -> str:
        """
        Return the name of the variant dir, e.g., `visible` or `hidden_1`.
        """
        name = "visible" if self.variant_no == 0 else f"hidden_{self.variant_no}"
        return name


# #############################################################################
# CaseSpec
# #############################################################################


@dataclasses.dataclass(frozen=True)
class CaseSpec:
    """
    Single source of the parameters, the outputs, and the variants of a case.
    """

    # E.g., `FTS-01A`.
    case_id: str
    # E.g., `FTS-01`.
    family_id: str
    # E.g., `Daily Simple Returns`.
    title: str
    # Data files of `input/`, e.g., `("prices.csv",)`; `params.json` is always
    # written and not listed.
    input_files: Tuple[str, ...]
    outputs: Tuple[OutputSpec, ...]
    # Values written to `params.json` of the visible variant.
    visible_params: Dict[str, Any]
    hidden_variants: Tuple[VariantSpec, ...]
    # Names of the edge cases planted in the visible variant.
    edge_cases: Tuple[str, ...]

    def __post_init__(self) -> None:
        check_case_id(self.case_id)
        _check(
            self.family_id == self.case_id[:6]
            and self.family_id in FAMILY_NAMES,
            f"Invalid family_id='{self.family_id}' for '{self.case_id}'",
        )
        _check(self.title.strip() != "", f"'{self.case_id}': empty title")
        _check(len(self.input_files) > 0, f"'{self.case_id}': no input files")
        _check(
            PARAMS_FILE not in self.input_files,
            f"'{self.case_id}': do not list '{PARAMS_FILE}' in input_files",
        )
        _check(len(self.outputs) > 0, f"'{self.case_id}': no outputs")
        files = [output.file for output in self.outputs]
        _check(
            len(set(files)) == len(files),
            f"'{self.case_id}': duplicate output files",
        )
        for output in self.outputs:
            if output.rows.startswith(ROWS_SAME_AS_PREFIX):
                input_file = output.rows[len(ROWS_SAME_AS_PREFIX) :]
                _check(
                    input_file in self.input_files,
                    f"'{self.case_id}': '{output.file}' refers to unknown input"
                    f" '{input_file}'",
                )
        _check(
            len(self.hidden_variants) > 0,
            f"'{self.case_id}': at least one hidden variant is needed",
        )
        variant_nos = [variant.variant_no for variant in self.hidden_variants]
        _check(
            variant_nos == list(range(1, len(variant_nos) + 1)),
            f"'{self.case_id}': hidden variants must be numbered 1, 2, ...",
        )

    def get_variants(self) -> Tuple[VariantSpec, ...]:
        """
        Return the visible variant followed by the hidden ones.
        """
        visible = VariantSpec(
            variant_no=0,
            params=self.visible_params,
            edge_cases=self.edge_cases,
            structural_change="",
        )
        return (visible,) + self.hidden_variants


# #############################################################################
# Seeds
# #############################################################################


def get_seed(
    case_id: str, variant_no: int, *, master_seed: int = MASTER_SEED
) -> Tuple[int, int, int]:
    """
    Return the entropy of the random stream of one case variant.

    Pass it to `numpy.random.SeedSequence` to build the generator.

    :param case_id: e.g., `FTS-01A`
    :param variant_no: `0` for visible, `1, 2, ...` for hidden
    :param master_seed: the root of the streams; the default is the public
        `MASTER_SEED`, and the follow-up passes its private seed (`D70`)
    :return: `(master_seed, case number, variant number)`
    """
    check_case_id(case_id)
    _check(variant_no >= 0, f"Invalid variant_no={variant_no}")
    _check(master_seed >= 0, "Invalid master_seed: must be >= 0")
    return (master_seed, CASE_NUMBERS[case_id], variant_no)


# #############################################################################
# JSON conversion
# #############################################################################


def case_spec_to_dict(spec: CaseSpec) -> Dict[str, Any]:
    """
    Convert a `CaseSpec` to a dict that `json.dumps()` accepts.
    """
    data = dataclasses.asdict(spec)
    data["schema_version"] = SCHEMA_VERSION
    return data


def case_spec_from_dict(data: Dict[str, Any]) -> CaseSpec:
    """
    Build a `CaseSpec` from the output of `case_spec_to_dict()`.

    JSON turns tuples into lists, so convert them back.
    """
    _check(
        data.get("schema_version") == SCHEMA_VERSION,
        f"Invalid schema_version={data.get('schema_version')}",
    )
    outputs = tuple(
        OutputSpec(
            file=output["file"],
            columns=dict(output["columns"]),
            rows=output["rows"],
            sort_by=tuple(output["sort_by"]),
            nullable=tuple(output["nullable"]),
            tolerances={
                column: Tolerance(**tolerance)
                for column, tolerance in output["tolerances"].items()
            },
        )
        for output in data["outputs"]
    )
    hidden_variants = tuple(
        VariantSpec(
            variant_no=variant["variant_no"],
            params=dict(variant["params"]),
            edge_cases=tuple(variant["edge_cases"]),
            structural_change=variant["structural_change"],
        )
        for variant in data["hidden_variants"]
    )
    spec = CaseSpec(
        case_id=data["case_id"],
        family_id=data["family_id"],
        title=data["title"],
        input_files=tuple(data["input_files"]),
        outputs=outputs,
        visible_params=dict(data["visible_params"]),
        hidden_variants=hidden_variants,
        edge_cases=tuple(data["edge_cases"]),
    )
    return spec


def get_contract(spec: CaseSpec) -> Dict[str, Any]:
    """
    Return the content of `contract.json`, which the agent sees.

    The contract has the names, columns, types, row rules, and sort keys of the
    outputs, and no value and no tolerance (`D30`).
    """
    outputs = [
        {
            "file": output.file,
            "columns": dict(output.columns),
            "rows": output.rows,
            "sort_by": list(output.sort_by),
            "nullable": list(output.nullable),
        }
        for output in spec.outputs
    ]
    contract = {
        "schema_version": SCHEMA_VERSION,
        "case_id": spec.case_id,
        "outputs": outputs,
    }
    return contract


def get_tolerances(spec: CaseSpec) -> Dict[str, Any]:
    """
    Return the content of `tolerances.json`, which only the verifier sees.
    """
    files = {
        output.file: {
            column: dataclasses.asdict(tolerance)
            for column, tolerance in output.tolerances.items()
        }
        for output in spec.outputs
    }
    tolerances = {
        "schema_version": SCHEMA_VERSION,
        "case_id": spec.case_id,
        "files": files,
    }
    return tolerances


def write_json(
    data: Dict[str, Any], path: str, *, sort_keys: bool = True
) -> None:
    """
    Write `data` to `path` as indented JSON with a final newline.

    :param sort_keys: sort the keys of every object; pass `False` to keep the
        order of `data`, e.g., the column order of a contract
    """
    text = json.dumps(data, indent=2, sort_keys=sort_keys) + "\n"
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def write_contract_and_tolerances(spec: CaseSpec, dst_dir: str) -> List[str]:
    """
    Write `contract.json` and `tolerances.json` of a case into `dst_dir`.

    Both files keep the order of the spec: the columns of a contract are the
    column order of the output file.

    :return: the paths of the written files
    """
    contract_path = os.path.join(dst_dir, CONTRACT_FILE)
    tolerances_path = os.path.join(dst_dir, TOLERANCES_FILE)
    write_json(get_contract(spec), contract_path, sort_keys=False)
    write_json(get_tolerances(spec), tolerances_path, sort_keys=False)
    _LOG.debug("Wrote '%s' and '%s'", contract_path, tolerances_path)
    return [contract_path, tolerances_path]


# #############################################################################
# Path getters
# #############################################################################


def get_case_name(case_id: str) -> str:
    """
    Return the name of the case dir and the prefix of its modules.

    E.g., `FTS-01A` -> `fts_01a`.
    """
    check_case_id(case_id)
    return case_id.lower().replace("-", "_")


def get_task_name(case_id: str) -> str:
    """
    Return the name of the Harbor task, e.g., `FTS-01A` -> `fts-01a`.
    """
    check_case_id(case_id)
    return case_id.lower()


def get_case_dir(case_id: str) -> str:
    """
    Return the case dir relative to the project dir, e.g., `cases/fts_01a`.
    """
    return os.path.join("cases", get_case_name(case_id))


def get_variant_dir(data_dir: str, case_id: str, variant_name: str) -> str:
    """
    Return the input dir of one variant, e.g., `data/fts_01a/hidden_1`.
    """
    return os.path.join(data_dir, get_case_name(case_id), variant_name)


def get_expected_dir(data_dir: str, case_id: str, variant_name: str) -> str:
    """
    Return the dir of the expected outputs of one variant.

    E.g., `data/fts_01a/expected/hidden_1`.
    """
    return os.path.join(
        data_dir, get_case_name(case_id), "expected", variant_name
    )


def get_manifest_path(data_dir: str) -> str:
    """
    Return the path of the data manifest, e.g., `data/manifest.json`.
    """
    return os.path.join(data_dir, MANIFEST_FILE)


def get_verification_manifest_path(data_dir: str) -> str:
    """
    Return the path of the private checksums of the expected outputs, e.g.,
    `data/verification_manifest.json`.
    """
    return os.path.join(data_dir, VERIFICATION_MANIFEST_FILE)


def get_expected_gaps_path(data_dir: str) -> str:
    """
    Return the path of the measured reference gaps, e.g.,
    `data/expected_gaps.json`.
    """
    return os.path.join(data_dir, EXPECTED_GAPS_FILE)


def get_experiment_path(experiment_dir: str, stage: str) -> str:
    """
    Return the path of one output file of an experiment.

    :param experiment_dir: e.g., `experiments/main`
    :param stage: one of `protocol`, `cohort`, `runs`, `regrade`, `metrics`
    :return: e.g., `experiments/main/02-collect.runs.json`
    """
    _check(stage in _EXPERIMENT_FILES, f"Invalid stage='{stage}'")
    return os.path.join(experiment_dir, _EXPERIMENT_FILES[stage])
