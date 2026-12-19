"""
Test the data generation primitives.

Import as:

import test.test_fin_ts_agents_datagen as ttfadata
"""

import datetime
import logging

import fin_ts_agents_datagen as fitadata
import numpy as np
import pandas as pd
import pytest

_LOG = logging.getLogger(__name__)


def _get_frame() -> pd.DataFrame:
    """
    Build a toy price frame with 6 rows.
    """
    df = pd.DataFrame(
        {
            "date": [f"2026-01-{day:02d}" for day in (5, 6, 7, 8, 9, 12)],
            "close": [100.0, 101.0, 102.5, 101.5, 103.0, 104.0],
            "volume": [10, 20, 30, 40, 50, 60],
        }
    )
    return df


# #############################################################################
# Test_make_rng
# #############################################################################


class Test_make_rng:
    """
    Check that each case variant has its own reproducible stream.
    """

    def test1(self) -> None:
        """
        Check that the same case and variant give the same bytes.
        """
        # Run test.
        first = fitadata.make_rng("FTS-01A", 0).bytes(64)
        second = fitadata.make_rng("FTS-01A", 0).bytes(64)
        # Check outputs.
        assert first == second

    def test2(self) -> None:
        """
        Check that another variant or another case gives another stream.
        """
        # Run test.
        visible = fitadata.make_rng("FTS-01A", 0).bytes(64)
        hidden = fitadata.make_rng("FTS-01A", 1).bytes(64)
        other_case = fitadata.make_rng("FTS-01B", 0).bytes(64)
        # Check outputs.
        assert len({visible, hidden, other_case}) == 3


# #############################################################################
# Test_make_calendar
# #############################################################################


class Test_make_calendar:
    """
    Check the synthetic weekday calendar.
    """

    def test1(self) -> None:
        """
        Check that weekends and holidays are skipped.
        """
        # Prepare inputs.
        holidays = ["2026-01-07"]
        # Prepare outputs.
        expected = [
            "2026-01-05",
            "2026-01-06",
            "2026-01-08",
            "2026-01-09",
            "2026-01-12",
        ]
        # Run test.
        actual = fitadata.make_calendar("2026-01-03", 5, holidays)
        # Check outputs.
        assert actual == expected

    def test2(self) -> None:
        """
        Check that a weekend holiday is rejected.
        """
        with pytest.raises(ValueError, match="is not a weekday"):
            fitadata.make_calendar("2026-01-05", 5, ["2026-01-10"])

    def test3(self) -> None:
        """
        Check that a long calendar has only weekdays in increasing order.
        """
        # Run test.
        sessions = fitadata.make_calendar("2026-01-01", 300, [])
        days = [datetime.date.fromisoformat(day) for day in sessions]
        # Check outputs.
        assert len(days) == 300
        assert all(day.weekday() < 5 for day in days)
        assert days == sorted(set(days))


# #############################################################################
# Test_simulate_gbm_prices
# #############################################################################


class Test_simulate_gbm_prices:
    """
    Check the price paths.
    """

    def test1(self) -> None:
        """
        Check the first price, the rounding, the sign, and the determinism.
        """
        # Run test.
        prices = fitadata.simulate_gbm_prices(
            fitadata.make_rng("FTS-01A", 0), 260, 100.0, 0.08, 0.2
        )
        again = fitadata.simulate_gbm_prices(
            fitadata.make_rng("FTS-01A", 0), 260, 100.0, 0.08, 0.2
        )
        # Check outputs.
        assert prices.shape == (260,)
        assert prices[0] == 100.0
        assert np.all(prices > 0)
        assert np.array_equal(prices, np.round(prices, 4))
        assert np.array_equal(prices, again)

    def test2(self) -> None:
        """
        Check that zero volatility gives the deterministic drift path.
        """
        # Prepare outputs.
        # The daily log step is mu * dt = 2.52 / 252 = 0.01.
        expected = np.round(100.0 * np.exp(0.01 * np.arange(3)), 4)
        # Run test.
        actual = fitadata.simulate_gbm_prices(
            fitadata.make_rng("FTS-01A", 0), 3, 100.0, 2.52, 0.0
        )
        # Check outputs.
        np.testing.assert_array_equal(actual, expected)


# #############################################################################
# Test_injectors
# #############################################################################


class Test_injectors:
    """
    Check that each edge-case injector changes only what it states.
    """

    def test1(self) -> None:
        """
        Check `drop_sessions()`.
        """
        # Prepare inputs.
        df = _get_frame()
        # Prepare outputs.
        expected = df.iloc[[0, 2, 3, 5]].reset_index(drop=True)
        # Run test.
        actual = fitadata.drop_sessions(df, [1, 4])
        # Check outputs.
        pd.testing.assert_frame_equal(actual, expected)
        pd.testing.assert_frame_equal(df, _get_frame())

    def test2(self) -> None:
        """
        Check `blank_values()`.
        """
        # Prepare inputs.
        df = _get_frame()
        # Run test.
        actual = fitadata.blank_values(df, "close", [0, 3])
        # Check outputs.
        assert actual["close"].isna().tolist() == [
            True,
            False,
            False,
            True,
            False,
            False,
        ]
        pd.testing.assert_frame_equal(
            actual.drop(columns="close"), df.drop(columns="close")
        )
        pd.testing.assert_frame_equal(df, _get_frame())

    def test3(self) -> None:
        """
        Check that `shuffle_rows()` permutes the rows reproducibly.
        """
        # Prepare inputs.
        df = _get_frame()
        # Run test.
        actual = fitadata.shuffle_rows(df, fitadata.make_rng("FTS-01B", 0))
        again = fitadata.shuffle_rows(df, fitadata.make_rng("FTS-01B", 0))
        # Check outputs.
        pd.testing.assert_frame_equal(actual, again)
        assert actual["date"].tolist() != df["date"].tolist()
        pd.testing.assert_frame_equal(
            actual.sort_values("date").reset_index(drop=True), df
        )

    def test4(self) -> None:
        """
        Check that `add_duplicates()` puts each copy right after its row.
        """
        # Prepare inputs.
        df = _get_frame()
        # Prepare outputs.
        expected = df.iloc[[0, 1, 1, 2, 3, 4, 4, 5]].reset_index(drop=True)
        # Run test.
        actual = fitadata.add_duplicates(df, [4, 1])
        # Check outputs.
        pd.testing.assert_frame_equal(actual, expected)

    def test5(self) -> None:
        """
        Check that `add_invalid_records()` changes only the given cells.
        """
        # Prepare inputs.
        df = _get_frame()
        # Run test.
        actual = fitadata.add_invalid_records(df, [2], "volume", -5)
        # Check outputs.
        assert actual["volume"].tolist() == [10, 20, -5, 40, 50, 60]
        pd.testing.assert_frame_equal(
            actual.drop(columns="volume"), df.drop(columns="volume")
        )

    def test6(self) -> None:
        """
        Check that duplicate and out-of-range positions are rejected.
        """
        df = _get_frame()
        with pytest.raises(ValueError, match="Duplicate positions"):
            fitadata.drop_sessions(df, [1, 1])
        with pytest.raises(ValueError, match="outside 0..5"):
            fitadata.blank_values(df, "close", [6])


# #############################################################################
# Test_make_regression_dataset
# #############################################################################


class Test_make_regression_dataset:
    """
    Check the trending regression dataset of the model evaluation cases.
    """

    def test1(self) -> None:
        """
        Check the columns, the determinism, and the upward trend of the features.
        """
        # Run test.
        df = fitadata.make_regression_dataset(
            fitadata.make_rng("FTS-05A", 0), 400, 5, 3.0
        )
        again = fitadata.make_regression_dataset(
            fitadata.make_rng("FTS-05A", 0), 400, 5, 3.0
        )
        # Check outputs.
        assert df.columns.tolist() == ["x1", "x2", "x3", "x4", "x5", "y"]
        pd.testing.assert_frame_equal(df, again)
        first_half = df.iloc[:200][["x1", "x5"]].mean()
        second_half = df.iloc[200:][["x1", "x5"]].mean()
        assert (second_half > first_half).all()
