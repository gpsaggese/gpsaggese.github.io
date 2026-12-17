"""
Test the historical adapter on small frozen files built in the test.

Import as:

import test.test_fin_ts_agents_historical as ttfahist
"""

import json
import logging
import os
import pathlib
from typing import Dict, List

import fin_ts_agents_historical as fitahist
import fin_ts_agents_types as fitatype
import pandas as pd
import pytest

_LOG = logging.getLogger(__name__)

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CASES_DIR = os.path.join(_PROJECT_DIR, "cases")


def _make_frozen(dates: List[str]) -> pd.DataFrame:
    """
    Return a valid frozen frame, every column as text, on the given dates.
    """
    rows = []
    for i, date in enumerate(dates):
        close = 100.0 + i
        rows.append(
            {
                "date": date,
                "open": f"{close - 0.5:.3f}",
                "high": f"{close + 1.0:.3f}",
                "low": f"{close - 1.0:.3f}",
                "close": f"{close:.3f}",
                "adj_close": f"{close * 0.9:.3f}",
                "volume": str(1000 + i),
            }
        )
    return pd.DataFrame(rows)


def _write_frozen(df: pd.DataFrame, dir_: pathlib.Path) -> Dict[str, str]:
    """
    Write a frozen frame and return its path and SHA-256.
    """
    path = str(dir_ / "frozen.csv")
    df.to_csv(path, index=False, lineterminator="\n")
    return {"path": path, "sha256": fitahist.get_sha256(path)}


# #############################################################################
# Test_get_expected_sessions
# #############################################################################


class Test_get_expected_sessions:
    """
    Check the NYSE calendar of 2019 to 2024.
    """

    def test1(self) -> None:
        """
        Check the sessions per year against the published counts.
        """
        # Prepare outputs.
        expected = {
            "2019": 252,
            "2020": 253,
            "2021": 252,
            "2022": 251,
            "2023": 250,
            "2024": 252,
        }
        # Run test.
        actual = {
            year: len(
                fitahist.get_expected_sessions(f"{year}-01-01", f"{year}-12-31")
            )
            for year in expected
        }
        # Check outputs.
        assert actual == expected
        assert (
            len(fitahist.get_expected_sessions("2019-01-01", "2024-12-31"))
            == 1510
        )

    def test2(self) -> None:
        """
        Check that holidays and weekends are not sessions.
        """
        # Run test.
        sessions = fitahist.get_expected_sessions("2022-06-17", "2022-06-21")
        # Check outputs: Juneteenth observed on Monday 2022-06-20.
        assert sessions == ["2022-06-17", "2022-06-21"]

    def test3(self) -> None:
        """
        Check that a range outside the listed years is refused.
        """
        # Run test and check outputs.
        with pytest.raises(ValueError):
            fitahist.get_expected_sessions("2018-12-31", "2019-01-04")


# #############################################################################
# Test_validate
# #############################################################################


class Test_validate:
    """
    Check the validation of a frozen frame.
    """

    def test1(self) -> None:
        """
        Check that a clean frame has no problem and the right statistics.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-12-20", "2020-01-10")
        df = _make_frozen(dates)
        # Run test.
        stats = fitahist.validate(df)
        # Check outputs.
        assert stats["problems"] == []
        assert stats["rows_by_year"] == {"2019": 7, "2020": 7}
        assert stats["missing_sessions"] == []
        assert stats["n_rows"] == len(dates)

    def test2(self) -> None:
        """
        Check that planted defects are each reported.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-12-20", "2020-01-10")
        df = _make_frozen(dates)
        # Drop one session, duplicate another, and break 3 values.
        df = df[df["date"] != "2020-01-03"]
        df = pd.concat([df, df[df["date"] == "2020-01-06"]]).sort_values("date")
        df.loc[df["date"] == "2019-12-23", "high"] = "1.000"
        df.loc[df["date"] == "2019-12-24", "close"] = "-5"
        df.loc[df["date"] == "2019-12-26", "volume"] = "0"
        # Run test.
        stats = fitahist.validate(df.reset_index(drop=True))
        # Check outputs.
        assert stats["missing_sessions"] == ["2020-01-03"]
        assert stats["duplicate_dates"] == ["2020-01-06"]
        assert stats["ohlc_violations"] == ["2019-12-23"]
        assert stats["invalid_prices"]["close"] == 1
        assert stats["invalid_volume"] == ["2019-12-26"]
        assert len(stats["problems"]) == 5

    def test3(self) -> None:
        """
        Check that a weekend date is reported as an extra date.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-12-20", "2019-12-27")
        df = _make_frozen(sorted(dates + ["2019-12-21"]))
        # Run test.
        stats = fitahist.validate(df)
        # Check outputs.
        assert stats["extra_dates"] == ["2019-12-21"]


# #############################################################################
# Test_read_frozen
# #############################################################################


class Test_read_frozen:
    """
    Check the SHA-256 check of the frozen file.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a changed file is refused.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-01-02", "2019-01-10")
        frozen = _write_frozen(_make_frozen(dates), tmp_path)
        # Run test and check outputs.
        df = fitahist.read_frozen(frozen["path"], frozen["sha256"])
        assert list(df["date"]) == dates
        with pytest.raises(ValueError, match="SHA-256"):
            fitahist.read_frozen(frozen["path"], "0" * 64)


# #############################################################################
# Test_write_inputs
# #############################################################################


class Test_write_inputs:
    """
    Check the case inputs written from a frozen file, with the spec of FTS-03A.
    """

    def _windows(self) -> Dict[str, Dict]:
        return {
            "FTS-03A": {
                "input_file": "prices.csv",
                "columns": {"date": "date", "close": "adj_close"},
                "windows": {
                    "visible": ["2019-01-02", "2019-02-28"],
                    "hidden_1": ["2019-03-01", "2019-04-30"],
                },
            }
        }

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check the files, the parameters, and the manifest of each variant.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-01-02", "2019-04-30")
        frozen = _write_frozen(_make_frozen(dates), tmp_path)
        data_dir = str(tmp_path / "data")
        # Run test.
        manifest = fitahist.write_inputs(
            frozen["path"],
            frozen["sha256"],
            self._windows(),
            data_dir,
            _CASES_DIR,
            ["FTS-03A"],
        )
        # Check outputs.
        visible = os.path.join(data_dir, "fts_03a", "visible")
        prices = pd.read_csv(os.path.join(visible, "prices.csv"))
        assert list(prices.columns) == ["date", "close"]
        expected_dates = fitahist.get_expected_sessions(
            "2019-01-02", "2019-02-28"
        )
        assert list(prices["date"]) == expected_dates
        assert prices["close"].iloc[0] == pytest.approx(90.0)
        with open(
            os.path.join(visible, "params.json"), encoding="utf-8"
        ) as file:
            assert json.load(file) == {"periods_per_year": 252, "window": 20}
        variants = manifest["cases"]["FTS-03A"]["variants"]
        assert sorted(variants) == ["hidden_1", "visible"]
        assert variants["hidden_1"]["files"]["prices.csv"]["rows"] == len(
            fitahist.get_expected_sessions("2019-03-01", "2019-04-30")
        )
        assert manifest["source"]["sha256"] == frozen["sha256"]
        with open(
            fitatype.get_manifest_path(data_dir), encoding="utf-8"
        ) as file:
            assert json.load(file)["data_version"] == manifest["data_version"]

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that 2 runs write the same bytes.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-01-02", "2019-04-30")
        frozen = _write_frozen(_make_frozen(dates), tmp_path)
        # Run test.
        versions = [
            fitahist.write_inputs(
                frozen["path"],
                frozen["sha256"],
                self._windows(),
                str(tmp_path / name),
                _CASES_DIR,
                ["FTS-03A"],
            )["data_version"]
            for name in ("a", "b")
        ]
        # Check outputs.
        assert versions[0] == versions[1]

    def test3(self, tmp_path: pathlib.Path) -> None:
        """
        Check that overlapping windows are refused.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-01-02", "2019-04-30")
        frozen = _write_frozen(_make_frozen(dates), tmp_path)
        windows = self._windows()
        windows["FTS-03A"]["windows"]["hidden_1"] = ["2019-02-28", "2019-04-30"]
        # Run test and check outputs.
        with pytest.raises(ValueError, match="overlap"):
            fitahist.write_inputs(
                frozen["path"],
                frozen["sha256"],
                windows,
                str(tmp_path / "data"),
                _CASES_DIR,
                ["FTS-03A"],
            )

    def test4(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a window with a missing session is refused.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-01-02", "2019-04-30")
        dates.remove("2019-03-15")
        frozen = _write_frozen(_make_frozen(dates), tmp_path)
        # Run test and check outputs.
        with pytest.raises(ValueError, match="not valid"):
            fitahist.write_inputs(
                frozen["path"],
                frozen["sha256"],
                self._windows(),
                str(tmp_path / "data"),
                _CASES_DIR,
                ["FTS-03A"],
            )

    def test5(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the project dir is refused as output.
        """
        # Prepare inputs.
        dates = fitahist.get_expected_sessions("2019-01-02", "2019-04-30")
        frozen = _write_frozen(_make_frozen(dates), tmp_path)
        # Run test and check outputs.
        with pytest.raises(ValueError, match="outside"):
            fitahist.write_inputs(
                frozen["path"],
                frozen["sha256"],
                self._windows(),
                os.path.join(_PROJECT_DIR, "data_hist_test"),
                _CASES_DIR,
                ["FTS-03A"],
            )
        assert not os.path.exists(os.path.join(_PROJECT_DIR, "data_hist_test"))


# #############################################################################
# Test_write_case_inputs
# #############################################################################


class Test_write_case_inputs:
    """
    Check the injector hook of `write_case_inputs()` (`D82`).
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that the injected issues reach the file and the manifest.
        """

        # Prepare inputs.
        def _injector(frame: pd.DataFrame, name: str, params: Dict) -> tuple:
            # Blank the second close of every variant.
            frame = frame.copy()
            frame.loc[frame.index[1], "close"] = float("nan")
            return frame, [f"{name}: close of row 1 blanked"]

        dates = fitahist.get_expected_sessions("2019-01-02", "2019-04-30")
        frozen = _make_frozen(dates)
        spec = fitahist._load_spec(_CASES_DIR, "FTS-03A")
        config = Test_write_inputs()._windows()["FTS-03A"]
        data_dir = str(tmp_path / "data")
        # Run test.
        entry = fitahist.write_case_inputs(
            frozen, spec, config, data_dir, injector=_injector
        )
        # Check outputs.
        visible = os.path.join(data_dir, "fts_03a", "visible", "prices.csv")
        prices = pd.read_csv(visible)
        assert prices["close"].isna().tolist()[:3] == [False, True, False]
        variant = entry["variants"]["visible"]
        assert variant["edge_cases"] == ["visible: close of row 1 blanked"]
        assert variant["structural_change"].startswith("a historical window")

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a case without `inject_issues` keeps the clean window.
        """
        # Prepare inputs.
        injector = fitahist._load_injector(_CASES_DIR, "FTS-03A")
        # Check outputs.
        assert injector is None
