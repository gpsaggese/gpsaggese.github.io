"""
Test the freeze of a Stooq download on small files built in the test.

Import as:

import test.test_fin_ts_agents_freeze_stooq as ttfafrst
"""

import json
import logging
import math
import pathlib
from typing import List

import fin_ts_agents_freeze_stooq as fitafrst
import pandas as pd
import pytest

_LOG = logging.getLogger(__name__)

# The NYSE sessions of the last 2 weeks of 2024: 2024-12-25 is a holiday.
_DATES = [
    "2024-12-23",
    "2024-12-24",
    "2024-12-26",
    "2024-12-27",
    "2024-12-30",
    "2024-12-31",
]
# Raw closes of the sessions; a dividend of 1.0 goes ex on 2024-12-27, and
# another one of 2.0 after the window.
_RAW = [100.0, 101.0, 102.0, 101.5, 103.0, 104.0]


def _get_divisor(dividend: float, prev_close: float) -> float:
    """
    Return the divisor of the source for a dividend.
    """
    return 1.0 / (1.0 - dividend / prev_close)


def _make_operations() -> pd.DataFrame:
    """
    Return the event list: one dividend in the window and one after it.
    """
    ops = pd.DataFrame(
        {
            "ex_date": ["2024-12-27", "2025-03-21"],
            "event": ["Dividend 0.98%", "Dividend 0.35%"],
            "nominal": [1.0, 2.0],
            "divisor": [_get_divisor(1.0, 102.0), _get_divisor(2.0, 570.0)],
        }
    )
    return ops


def _make_daily(raw: List[float], ops: pd.DataFrame) -> pd.DataFrame:
    """
    Return the adjusted daily frame of the source, in its column names.
    """
    adj = []
    for date, price in zip(_DATES, raw):
        factor = math.prod(
            d for e, d in zip(ops["ex_date"], ops["divisor"]) if e > date
        )
        adj.append(price / factor)
    daily = pd.DataFrame(
        {
            "Date": _DATES,
            "Open": [a * 0.999 for a in adj],
            "High": [a * 1.01 for a in adj],
            "Low": [a * 0.99 for a in adj],
            "Close": adj,
            "Volume": [1000 + i for i in range(len(adj))],
        }
    )
    return daily


# #############################################################################
# Test_read_operations
# #############################################################################


class Test_read_operations:
    """
    Check the reader of the event list.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a split is refused.
        """
        # Prepare inputs.
        path = tmp_path / "ops.csv"
        ops = _make_operations()
        ops.loc[1, "event"] = "Split 2/1"
        ops.to_csv(path, index=False)
        # Run test.
        with pytest.raises(ValueError, match="other than dividends"):
            fitafrst.read_operations(str(path))


# #############################################################################
# Test_build_frozen
# #############################################################################


class Test_build_frozen:
    """
    Check the rebuild of the raw prices.
    """

    def test1(self) -> None:
        """
        Check that the raw closes come back and `adj_close` stays the source's.
        """
        # Prepare inputs.
        ops = _make_operations()
        daily = _make_daily(_RAW, ops)
        daily = daily.rename(columns={c: c.lower() for c in daily.columns})
        # Run test.
        frozen = fitafrst.build_frozen(daily, ops, _DATES[0], _DATES[-1])
        # Check outputs.
        assert list(frozen.columns) == list(fitafrst.FROZEN_COLUMNS)
        assert frozen["close"].tolist() == pytest.approx(_RAW, rel=1e-12)
        assert frozen["adj_close"].tolist() == daily["close"].tolist()
        assert frozen["dividend"].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        assert frozen["split_factor"].tolist() == [1.0] * 6

    def test2(self) -> None:
        """
        Check that the window bounds are inclusive.
        """
        # Prepare inputs.
        ops = _make_operations()
        daily = _make_daily(_RAW, ops)
        daily = daily.rename(columns={c: c.lower() for c in daily.columns})
        # Run test.
        frozen = fitafrst.build_frozen(daily, ops, "2024-12-24", "2024-12-31")
        # Check outputs.
        assert frozen["date"].tolist() == _DATES[1:]


# #############################################################################
# Test_check_divisors
# #############################################################################


class Test_check_divisors:
    """
    Check the comparison of each divisor with the raw close before its ex-date.
    """

    def test1(self) -> None:
        """
        Check that a consistent event gives no problem.
        """
        # Prepare inputs.
        ops = _make_operations()
        frozen = pd.DataFrame({"date": _DATES, "close": _RAW})
        # Run test.
        problems = fitafrst.check_divisors(frozen, ops)
        # Check outputs.
        assert problems == []

    def test2(self) -> None:
        """
        Check that a divisor that does not match the raw close is reported.
        """
        # Prepare inputs.
        ops = _make_operations()
        ops.loc[0, "divisor"] = _get_divisor(1.0, 90.0)
        frozen = pd.DataFrame({"date": _DATES, "close": _RAW})
        # Run test.
        problems = fitafrst.check_divisors(frozen, ops)
        # Check outputs.
        assert len(problems) == 1
        assert problems[0].startswith("2024-12-27")


# #############################################################################
# Test_get_return_statistics
# #############################################################################


class Test_get_return_statistics:
    """
    Check the statistics of the adjusted returns.
    """

    def test1(self) -> None:
        """
        Check the statistics against values computed by hand.
        """
        # Prepare inputs.
        frozen = pd.DataFrame(
            {
                "date": ["2024-12-23", "2024-12-24", "2024-12-26"],
                "close": [100.0, 110.0, 99.0],
                "adj_close": [100.0, 110.0, 99.0],
                "dividend": [0.0, 0.0, 0.0],
            }
        )
        # Run test.
        stats = fitafrst.get_return_statistics(frozen)
        # Check outputs: the returns are 0.1 and -0.1.
        assert stats["n_returns"] == 2
        assert stats["return_mean"] == pytest.approx(0.0, abs=1e-15)
        assert stats["return_std"] == pytest.approx(math.sqrt(0.02), rel=1e-12)
        assert stats["annualized_volatility"] == pytest.approx(
            math.sqrt(252 * 0.02), rel=1e-12
        )
        assert stats["annualized_return"] == pytest.approx(
            0.99**126 - 1.0, rel=1e-12
        )
        assert stats["rows_by_year"] == {"2024": 3}


# #############################################################################
# Test_compare_with_nav
# #############################################################################


class Test_compare_with_nav:
    """
    Check the comparison with the official NAV.
    """

    def test1(self) -> None:
        """
        Check that a NAV within a few basis points gives no problem.
        """
        # Prepare inputs.
        frozen = pd.DataFrame({"date": _DATES, "close": _RAW})
        nav = pd.DataFrame({"date": _DATES, "nav": [p * 1.0002 for p in _RAW]})
        # Run test.
        result = fitafrst.compare_with_nav(frozen, nav)
        # Check outputs.
        assert result["problems"] == []
        assert result["n_common_dates"] == 6

    def test2(self) -> None:
        """
        Check that a missing dividend, a shift of 0.3%, is reported.
        """
        # Prepare inputs.
        frozen = pd.DataFrame({"date": _DATES, "close": _RAW})
        nav = pd.DataFrame({"date": _DATES, "nav": [p / 1.003 for p in _RAW]})
        # Run test.
        result = fitafrst.compare_with_nav(frozen, nav)
        # Check outputs.
        assert len(result["problems"]) == 1
        assert result["problems"][0].startswith("median gap")

    def test3(self) -> None:
        """
        Check that a session missing from the frozen frame is reported.
        """
        # Prepare inputs.
        frozen = pd.DataFrame(
            {"date": _DATES[:3] + _DATES[4:], "close": [1.0] * 5}
        )
        nav = pd.DataFrame({"date": _DATES, "nav": [1.0] * 6})
        # Run test.
        result = fitafrst.compare_with_nav(frozen, nav)
        # Check outputs.
        assert result["dates_only_in_nav"] == ["2024-12-27"]
        assert result["problems"] == ["the dates differ from the NAV dates"]


# #############################################################################
# Test_freeze
# #############################################################################


class Test_freeze:
    """
    Check the whole freeze on small files.
    """

    def test1(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a consistent download freezes with no problem.
        """
        # Prepare inputs.
        ops = _make_operations()
        _make_daily(_RAW, ops).to_csv(tmp_path / "daily.csv", index=False)
        ops.to_csv(tmp_path / "ops.csv", index=False)
        nav = pd.DataFrame({"date": _DATES, "nav": _RAW})
        nav.to_csv(tmp_path / "nav.csv", index=False)
        out_dir = tmp_path / "frozen"
        # Run test.
        metadata = fitafrst.freeze(
            str(tmp_path / "daily.csv"),
            str(tmp_path / "ops.csv"),
            str(out_dir),
            nav_csv=str(tmp_path / "nav.csv"),
            start="2024-12-23",
            end="2024-12-31",
        )
        # Check outputs.
        assert metadata["problems"] == []
        assert metadata["frozen_file"] == "spy_2024_2024.csv"
        assert metadata["validation"]["n_rows"] == 6
        on_disk = json.loads(
            (out_dir / "spy_2024_2024.csv.metadata.json").read_text()
        )
        assert on_disk["frozen_sha256"] == metadata["frozen_sha256"]

    def test2(self, tmp_path: pathlib.Path) -> None:
        """
        Check that a session missing from the download is a problem.
        """
        # Prepare inputs.
        ops = _make_operations()
        daily = _make_daily(_RAW, ops).drop(index=3)
        daily.to_csv(tmp_path / "daily.csv", index=False)
        ops.to_csv(tmp_path / "ops.csv", index=False)
        # Run test.
        metadata = fitafrst.freeze(
            str(tmp_path / "daily.csv"),
            str(tmp_path / "ops.csv"),
            str(tmp_path / "frozen"),
            start="2024-12-23",
            end="2024-12-31",
        )
        # Check outputs.
        assert "1 missing sessions" in metadata["problems"]
