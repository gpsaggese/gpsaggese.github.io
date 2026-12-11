"""
Test the shared types, the JSON conversions, and the path getters.

Import as:

import test.test_fin_ts_agents_types as ttfatype
"""

import json
import logging
import os
import pathlib
from typing import Any, Dict

import fin_ts_agents_types as fitatype
import pytest

_LOG = logging.getLogger(__name__)


def _get_returns_output() -> fitatype.OutputSpec:
    """
    Build the output spec of a toy returns file.
    """
    output = fitatype.OutputSpec(
        file="returns.csv",
        columns={"date": "date", "simple_return": "float"},
        rows="same_as:prices.csv",
        sort_by=("date",),
        nullable=("simple_return",),
        tolerances={"simple_return": fitatype.Tolerance(rtol=1e-9, atol=1e-12)},
    )
    return output


def _get_toy_spec() -> fitatype.CaseSpec:
    """
    Build a toy case spec with a CSV and a JSON output and 2 hidden variants.
    """
    summary = fitatype.OutputSpec(
        file="summary.json",
        columns={"n_rows": "int", "mean_return": "float", "counts": "object"},
        rows="",
        sort_by=(),
        nullable=(),
        tolerances={"mean_return": fitatype.Tolerance(rtol=1e-9, atol=1e-12)},
    )
    hidden_variants = (
        fitatype.VariantSpec(
            variant_no=1,
            params={"n_sessions": 300},
            edge_cases=("first_row",),
            structural_change="longer series",
        ),
        fitatype.VariantSpec(
            variant_no=2,
            params={"n_sessions": 200},
            edge_cases=("first_row", "jump"),
            structural_change="shorter series with a jump",
        ),
    )
    spec = fitatype.CaseSpec(
        case_id="FTS-01A",
        family_id="FTS-01",
        title="Daily Simple Returns",
        input_files=("prices.csv",),
        outputs=(_get_returns_output(), summary),
        visible_params={"n_sessions": 260},
        hidden_variants=hidden_variants,
        edge_cases=("first_row", "jump"),
    )
    return spec


# #############################################################################
# Test_case_spec_to_dict
# #############################################################################


class Test_case_spec_to_dict:
    """
    Check the conversion of a `CaseSpec` to JSON and back.
    """

    def test1(self) -> None:
        """
        Check that a spec survives a round trip through JSON text.
        """
        # Prepare inputs.
        spec = _get_toy_spec()
        # Prepare outputs.
        expected = spec
        # Run test.
        text = json.dumps(fitatype.case_spec_to_dict(spec))
        actual = fitatype.case_spec_from_dict(json.loads(text))
        # Check outputs.
        assert actual == expected

    def test2(self) -> None:
        """
        Check that a dict with another schema version is rejected.
        """
        # Prepare inputs.
        data = fitatype.case_spec_to_dict(_get_toy_spec())
        data["schema_version"] = 2
        # Run test and check outputs.
        with pytest.raises(ValueError, match="schema_version=2"):
            fitatype.case_spec_from_dict(data)


# #############################################################################
# TestCaseSpec
# #############################################################################


class TestCaseSpec:
    """
    Check the validation and the variants of `CaseSpec`.
    """

    def helper(self, changes: Dict[str, Any], match: str) -> None:
        """
        Check that changing the fields of the toy spec raises `ValueError`.
        """
        data = fitatype.case_spec_to_dict(_get_toy_spec())
        data.update(changes)
        with pytest.raises(ValueError, match=match):
            fitatype.case_spec_from_dict(data)

    def test1(self) -> None:
        """
        Check that the visible variant comes first, with the expected names and
        seeds.
        """
        # Prepare inputs.
        spec = _get_toy_spec()
        # Prepare outputs.
        expected = [
            ("visible", (20261203, 1, 0), {"n_sessions": 260}),
            ("hidden_1", (20261203, 1, 1), {"n_sessions": 300}),
            ("hidden_2", (20261203, 1, 2), {"n_sessions": 200}),
        ]
        # Run test.
        actual = [
            (
                variant.get_name(),
                fitatype.get_seed(spec.case_id, variant.variant_no),
                variant.params,
            )
            for variant in spec.get_variants()
        ]
        # Check outputs.
        assert actual == expected

    def test2(self) -> None:
        """
        Check that an unknown case id is rejected.
        """
        self.helper({"case_id": "FTS-07A"}, "Invalid case_id='FTS-07A'")

    def test3(self) -> None:
        """
        Check that a family id that does not match the case id is rejected.
        """
        self.helper({"family_id": "FTS-02"}, "Invalid family_id='FTS-02'")

    def test4(self) -> None:
        """
        Check that a spec without hidden variants is rejected.
        """
        self.helper({"hidden_variants": []}, "at least one hidden variant")

    def test5(self) -> None:
        """
        Check that a row rule on an unknown input file is rejected.
        """
        self.helper(
            {"input_files": ["calendar.csv"]}, "unknown input 'prices.csv'"
        )

    def test6(self) -> None:
        """
        Check that hidden variants numbered 2, 1 are rejected.
        """
        data = fitatype.case_spec_to_dict(_get_toy_spec())
        variants = data["hidden_variants"]
        self.helper(
            {"hidden_variants": [variants[1], variants[0]]}, "numbered 1, 2"
        )


# #############################################################################
# TestOutputSpec
# #############################################################################


class TestOutputSpec:
    """
    Check the validation of `OutputSpec`.
    """

    def helper(self, changes: Dict[str, Any], match: str) -> None:
        """
        Check that changing the fields of the toy returns spec raises `ValueError`.
        """
        output = _get_returns_output()
        fields = {
            "file": output.file,
            "columns": output.columns,
            "rows": output.rows,
            "sort_by": output.sort_by,
            "nullable": output.nullable,
            "tolerances": output.tolerances,
        }
        fields.update(changes)
        with pytest.raises(ValueError, match=match):
            fitatype.OutputSpec(**fields)

    def test1(self) -> None:
        """
        Check that a float column without a tolerance is rejected.
        """
        self.helper({"tolerances": {}}, "must cover exactly the float columns")

    def test2(self) -> None:
        """
        Check that a sort column outside the columns is rejected.
        """
        self.helper({"sort_by": ("day",)}, "unknown column 'day'")

    def test3(self) -> None:
        """
        Check that a nullable sort column is rejected.
        """
        self.helper({"nullable": ("date",)}, "cannot be nullable")

    def test4(self) -> None:
        """
        Check that an unknown type and an unknown file type are rejected.
        """
        self.helper({"columns": {"date": "datetime"}}, "invalid type 'datetime'")
        self.helper({"file": "returns.parquet"}, "must end with '.csv'")


# #############################################################################
# Test_get_contract
# #############################################################################


class Test_get_contract:
    """
    Check the content of `contract.json`.
    """

    def test1(self) -> None:
        """
        Check that the contract has the format of the outputs and no tolerance.
        """
        # Prepare inputs.
        spec = _get_toy_spec()
        # Prepare outputs.
        expected = {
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
        # Run test.
        actual = fitatype.get_contract(spec)
        # Check outputs.
        assert actual == expected
        assert "tol" not in json.dumps(actual)


# #############################################################################
# Test_write_contract_and_tolerances
# #############################################################################


class Test_write_contract_and_tolerances:
    """
    Check the files written for a task.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that both files are written and hold the expected tolerances.
        """
        # Prepare inputs.
        spec = _get_toy_spec()
        # Prepare outputs.
        expected_tolerances = {
            "schema_version": 1,
            "case_id": "FTS-01A",
            "files": {
                "returns.csv": {"simple_return": {"rtol": 1e-9, "atol": 1e-12}},
                "summary.json": {"mean_return": {"rtol": 1e-9, "atol": 1e-12}},
            },
        }
        # Run test.
        paths = fitatype.write_contract_and_tolerances(spec, str(tmp_path))
        # Check outputs.
        assert [os.path.basename(path) for path in paths] == [
            "contract.json",
            "tolerances.json",
        ]
        with open(paths[0], encoding="utf-8") as file:
            assert json.load(file) == fitatype.get_contract(spec)
        with open(paths[1], encoding="utf-8") as file:
            assert json.load(file) == expected_tolerances

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the contract keeps a column order that is not alphabetical.
        """
        # Prepare inputs.
        spec = _get_toy_spec()
        # Prepare outputs.
        expected = [
            ["date", "simple_return"],
            ["n_rows", "mean_return", "counts"],
        ]
        # Run test.
        paths = fitatype.write_contract_and_tolerances(spec, str(tmp_path))
        # Check outputs.
        with open(paths[0], encoding="utf-8") as file:
            contract = json.load(file)
        actual = [list(output["columns"]) for output in contract["outputs"]]
        assert actual == expected


# #############################################################################
# Test_write_json
# #############################################################################


class Test_write_json:
    """
    Check the key order of the written JSON.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the keys are sorted by default.
        """
        # Prepare inputs.
        path = str(tmp_path / "data.json")
        # Run test.
        fitatype.write_json({"b": 1, "a": {"d": 2, "c": 3}}, path)
        # Check outputs.
        with open(path, encoding="utf-8") as file:
            actual = file.read()
        expected = '{\n  "a": {\n    "c": 3,\n    "d": 2\n  },\n  "b": 1\n}\n'
        assert actual == expected

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that `sort_keys=False` keeps the order of the data.
        """
        # Prepare inputs.
        path = str(tmp_path / "data.json")
        # Run test.
        fitatype.write_json({"b": 1, "a": 2}, path, sort_keys=False)
        # Check outputs.
        with open(path, encoding="utf-8") as file:
            actual = file.read()
        expected = '{\n  "b": 1,\n  "a": 2\n}\n'
        assert actual == expected


# #############################################################################
# Test_path_getters
# #############################################################################


class Test_path_getters:
    """
    Check the names and the paths of the cases, tasks, data, and experiments.
    """

    def test1(self) -> None:
        """
        Check every getter on one case and one variant.
        """
        # Prepare inputs.
        case_id = "FTS-02B"
        # Prepare outputs.
        expected = [
            "fts_02b",
            "fts-02b",
            "cases/fts_02b",
            "data/fts_02b/hidden_1",
            "data/fts_02b/expected/hidden_1",
            "data/manifest.json",
            "data/expected_gaps.json",
            "experiments/main/02-collect.runs.json",
        ]
        # Run test.
        actual = [
            fitatype.get_case_name(case_id),
            fitatype.get_task_name(case_id),
            fitatype.get_case_dir(case_id),
            fitatype.get_variant_dir("data", case_id, "hidden_1"),
            fitatype.get_expected_dir("data", case_id, "hidden_1"),
            fitatype.get_manifest_path("data"),
            fitatype.get_expected_gaps_path("data"),
            fitatype.get_experiment_path("experiments/main", "runs"),
        ]
        # Check outputs.
        assert actual == expected

    def test2(self) -> None:
        """
        Check that the 12 case ids map to 12 distinct case numbers, 1 to 12.
        """
        # Prepare outputs.
        expected = list(range(1, 13))
        # Run test.
        actual = sorted(fitatype.CASE_NUMBERS.values())
        # Check outputs.
        assert actual == expected
        assert {case_id[:6] for case_id in fitatype.CASE_NUMBERS} == set(
            fitatype.FAMILY_NAMES
        )
