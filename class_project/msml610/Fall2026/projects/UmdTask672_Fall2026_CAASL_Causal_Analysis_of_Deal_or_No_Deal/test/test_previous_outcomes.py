import numpy as np
import pandas as pd
import pytest
from src.pipelines.analyze_previous_outcomes import make_data


def history_frame():
    return pd.DataFrame({
        "show_id": ["a"] * 6, "round": [1, 2, 3, 4, 5, 6],
        "decision": [0, 0, 0, 0, 0, 1], "offer_ev_ratio": [.5] * 6,
        "normalized_luck": [np.nan, -.2, -.1, 0., np.nan, -.3],
    })


def test_history_includes_current_change_resets_on_nonnegative_and_skips_nan():
    result = make_data(history_frame())
    assert result.prior_negative_streak.tolist() == [0, 1, 2, 0, 0, 1]
    np.testing.assert_allclose(result.prior_negative_share, [np.nan, 1., 1., 2/3, 2/3, .75], equal_nan=True)
    assert result.normalized_luck.isna().tolist() == [True, False, False, False, True, False]


@pytest.mark.parametrize("column,value", [
    ("decision", np.nan), ("decision", np.inf), ("decision", 2.),
    ("offer_ev_ratio", np.nan), ("offer_ev_ratio", np.inf), ("offer_ev_ratio", -.2),
    ("round", np.nan), ("round", 0.), ("normalized_luck", np.inf),
])
def test_invalid_decision_data_raises_instead_of_dropping(column, value):
    frame = history_frame().astype({column: float})
    frame.loc[1, column] = value
    with pytest.raises(ValueError, match=rf"{column}: 1 row"):
        make_data(frame)


def test_history_resets_between_shows_and_keeps_first_round_missingness():
    frame = history_frame().iloc[:3].copy()
    other = frame.assign(show_id="b", normalized_luck=[np.nan, .1, -.1])
    result = make_data(pd.concat([frame, other], ignore_index=True))
    assert result.prior_negative_streak.tolist() == [0, 1, 2, 0, 0, 1]
    np.testing.assert_allclose(result.prior_negative_share, [np.nan, 1, 1, np.nan, 0, .5], equal_nan=True)


@pytest.mark.parametrize("column", ["show_id", "round", "decision", "offer_ev_ratio", "normalized_luck"])
def test_required_history_columns_raise(column):
    with pytest.raises(ValueError, match=column):
        make_data(history_frame().drop(columns=column))


def test_duplicate_history_keys_raise():
    frame = history_frame()
    with pytest.raises(ValueError, match="Duplicate"):
        make_data(pd.concat([frame, frame.iloc[:1]]))


@pytest.mark.parametrize("column", ["round", "decision", "offer_ev_ratio", "normalized_luck"])
def test_nonnumeric_history_values_raise(column):
    frame = history_frame().astype({column: object})
    frame.loc[1, column] = "bad"
    with pytest.raises(ValueError, match=rf"{column}: 6 rows require numeric"):
        make_data(frame)


def test_missing_show_id_raises():
    frame = history_frame()
    frame.loc[0, "show_id"] = None
    with pytest.raises(ValueError, match="show_id: 1 row"):
        make_data(frame)


def test_invalid_row_count_is_reported():
    frame = history_frame()
    frame.loc[[1, 2], "offer_ev_ratio"] = -.2
    with pytest.raises(ValueError, match="offer_ev_ratio: 2 rows"):
        make_data(frame)
