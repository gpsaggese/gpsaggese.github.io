
import numpy as np
import pandas as pd
import pytest

from src.strategies.ev_strategy import apply_ev_strategy


def test_ev_strategy():
    """Check that the strategy recommends the correct decisions."""

    sample = pd.DataFrame({
        "bank_offer": [40000, 20000, 35000],
        "board_ev": [35000, 35000, 35000]
    })

    result = apply_ev_strategy(sample)

    # Above EV -> Deal
    # Below EV -> No Deal
    # Equal to EV -> Deal
    assert result["ev_strategy"].tolist() == [1, 0, 1]


def test_original_data_unchanged():
    """Check that the function does not modify the input."""

    sample = pd.DataFrame({
        "bank_offer": [40000],
        "board_ev": [35000]
    })

    apply_ev_strategy(sample)

    assert "ev_strategy" not in sample.columns


def test_missing_columns():
    """Check that missing required columns raise an error."""

    sample = pd.DataFrame({
        "bank_offer": [40000]
    })

    try:
        apply_ev_strategy(sample)
        assert False, "Expected ValueError"
    except ValueError:
        pass


@pytest.mark.parametrize("column", ["bank_offer", "board_ev"])
@pytest.mark.parametrize("bad_value", [-1., np.inf, -np.inf, np.nan, pd.NA])
def test_invalid_money_raises_with_column_and_row_count(column, bad_value):
    sample = pd.DataFrame({
        "bank_offer": pd.Series([90., 100., 110.], dtype="Float64"),
        "board_ev": pd.Series([100., 100., 100.], dtype="Float64"),
    })
    sample.loc[[0, 2], column] = bad_value
    original = sample.copy(deep=True)

    with pytest.raises(ValueError, match=rf"{column}: 2 rows.*finite.*nonnegative"):
        apply_ev_strategy(sample)

    pd.testing.assert_frame_equal(sample, original)


@pytest.mark.parametrize("column", ["bank_offer", "board_ev"])
@pytest.mark.parametrize("values", [
    ["90", "100", "110"],
    [90., "bad", 110.],
    [True, False, True],
    [90 + 1j, 100 + 0j, 110 + 0j],
    pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]),
])
def test_nonreal_or_nonnumeric_dtype_raises(column, values):
    sample = pd.DataFrame({
        "bank_offer": [90., 100., 110.], "board_ev": [100., 100., 100.],
    })
    sample[column] = values

    with pytest.raises(ValueError, match=rf"{column}: expected a real numeric dtype.*3 rows"):
        apply_ev_strategy(sample)


def test_numeric_strings_are_rejected_instead_of_compared_lexically():
    sample = pd.DataFrame({"bank_offer": ["90"], "board_ev": ["100"]})

    with pytest.raises(ValueError, match="bank_offer: expected a real numeric dtype"):
        apply_ev_strategy(sample)


@pytest.mark.parametrize("dtype", ["int64", "float64", "Int64", "Float64"])
def test_valid_numeric_types_preserve_decisions_zero_and_ties(dtype):
    sample = pd.DataFrame({
        "bank_offer": pd.Series([90, 100, 110, 0], dtype=dtype),
        "board_ev": pd.Series([100, 100, 100, 0], dtype=dtype),
    }, index=[0, 1, 2, 3])
    sample.index = [4, 3, 2, 1]
    original = sample.copy(deep=True)

    result = apply_ev_strategy(sample)

    assert result["ev_strategy"].tolist() == [0, 1, 1, 1]
    pd.testing.assert_frame_equal(result.drop(columns="ev_strategy"), original)
    pd.testing.assert_frame_equal(sample, original)


def test_typed_empty_input_returns_empty_recommendations():
    sample = pd.DataFrame({
        "bank_offer": pd.Series(dtype="float64"),
        "board_ev": pd.Series(dtype="float64"),
    })

    result = apply_ev_strategy(sample)

    assert result.empty
    assert result["ev_strategy"].dtype == int


def test_absolute_tolerance_includes_near_ties_only():
    sample = pd.DataFrame({
        "bank_offer": [1., .9375, .875, .75, 1.25, 99999999.],
        "board_ev": [1., 1., 1., 1., 1., 100000000.],
    })

    result = apply_ev_strategy(sample, tol=.125)

    assert result["ev_strategy"].tolist() == [1, 1, 1, 0, 1, 0]
    assert apply_ev_strategy(sample, tol=0)["ev_strategy"].tolist() == [1, 0, 0, 0, 1, 0]


@pytest.mark.parametrize("tol", [True, "0.001", None, -1., np.inf, np.nan])
def test_invalid_tolerance_raises(tol):
    sample = pd.DataFrame({"bank_offer": [1.], "board_ev": [1.]})

    with pytest.raises(ValueError, match="tol must be a finite nonnegative number"):
        apply_ev_strategy(sample, tol=tol)
