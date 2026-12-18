import numpy as np
import pandas as pd
import pytest
from src.pipelines.analyze_matched_outcomes import prepare, match


def matching_frame():
    return pd.DataFrame({
        "show_id": ["a", "b", "c", "d", "e", "f"],
        "round": [2, 2, 2, 2, 3, 3], "decision": [1, 0, 0, 1, 1, 0],
        "normalized_luck": [-.2, .1, -.1, .2, -.3, .3],
        "offer_ev_ratio": [.5, .5, .7, .7, .5, .5],
        "board_ev": [100.] * 6, "board_list": ["[50, 150]"] * 6,
    })


def test_matching_is_between_shows_without_reuse_within_round_and_caliper(tmp_path):
    path = tmp_path / "features.csv"
    matching_frame().to_csv(path, index=False)
    frame, excluded = prepare(path)
    assert excluded.empty
    pairs = match(frame, .01, 42)
    assert len(pairs) == 3
    assert (pairs.loss_show_id != pairs.nonloss_show_id).all()
    used = pd.concat([pairs[["round", "loss_show_id"]].rename(columns={"loss_show_id": "show_id"}),
                      pairs[["round", "nonloss_show_id"]].rename(columns={"nonloss_show_id": "show_id"})])
    assert not used.duplicated().any()
    assert pairs.distance.between(0, .01).all()
    for row in pairs.itertuples():
        assert frame.loc[frame.show_id.eq(row.loss_show_id), "round"].item() == row.round
        assert frame.loc[frame.show_id.eq(row.nonloss_show_id), "round"].item() == row.round


@pytest.mark.parametrize("column,value", [
    ("offer_ev_ratio", -.2), ("offer_ev_ratio", np.nan), ("offer_ev_ratio", np.inf),
    ("decision", np.nan), ("decision", 2.), ("decision", np.inf),
    ("board_ev", -1.), ("board_ev", 0.), ("board_ev", np.inf),
    ("round", np.nan), ("round", 0.), ("normalized_luck", np.inf),
])
def test_invalid_matching_decision_data_raises(tmp_path, column, value):
    frame = matching_frame().astype({column: float})
    frame.loc[0, column] = value
    path = tmp_path / "features.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=rf"{column}: 1 row"):
        prepare(path)


def test_missing_history_and_undefined_board_have_explicit_separate_reasons(tmp_path):
    frame = matching_frame()
    frame.loc[0, ["round", "normalized_luck"]] = [1, np.nan]
    frame.loc[1, "normalized_luck"] = np.nan
    frame.loc[2, "board_list"] = "[0, 0]"
    path = tmp_path / "features.csv"
    frame.to_csv(path, index=False)
    result, excluded = prepare(path)
    assert result.show_id.tolist() == ["d", "e", "f"]
    assert excluded.show_id.tolist() == ["a", "b", "c"]
    assert excluded.exclusion_reason.tolist() == [
        "missing_first_round_history", "missing_history", "undefined_board_cv"]
    assert len(result) + len(excluded) == len(frame)


def test_same_show_candidate_is_removed_before_sort_and_next_candidate_matches():
    frame = pd.DataFrame({
        "show_id": ["a", "a", "b"], "round": [2] * 3, "loss": [1, 0, 0],
        "decision": [1, 0, 0], "normalized_luck": [-.2, .1, .1],
        "log_offer_ratio": [0., 0., .1], "log_ev": [1.] * 3, "board_cv": [.5] * 3,
    })
    pairs = match(frame, 3., 42)
    assert pairs[["loss_show_id", "nonloss_show_id"]].values.tolist() == [["a", "b"]]


def test_distance_outside_caliper_has_no_match():
    frame = pd.DataFrame({
        "show_id": ["a", "b", "c"], "round": [2, 2, 3], "loss": [1, 0, 0],
        "decision": [1, 0, 0], "normalized_luck": [-.2, .1, .1],
        "log_offer_ratio": [0., 1., 0.], "log_ev": [1.] * 3, "board_cv": [.5] * 3,
    })
    assert match(frame, .1, 42).empty


@pytest.mark.parametrize("column", ["show_id", "round", "decision", "normalized_luck", "offer_ev_ratio", "board_ev", "board_list"])
def test_required_matching_columns_raise(tmp_path, column):
    path = tmp_path / "features.csv"
    matching_frame().drop(columns=column).to_csv(path, index=False)
    with pytest.raises(ValueError, match=column):
        prepare(path)


@pytest.mark.parametrize("column", ["round", "decision", "offer_ev_ratio", "board_ev", "normalized_luck"])
def test_nonnumeric_matching_values_raise(tmp_path, column):
    frame = matching_frame().astype({column: object})
    frame.loc[0, column] = "bad"
    path = tmp_path / "features.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=rf"{column}: 6 rows require numeric"):
        prepare(path)


def test_missing_matching_show_id_raises(tmp_path):
    frame = matching_frame()
    frame.loc[0, "show_id"] = None
    path = tmp_path / "features.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="show_id: 1 row"):
        prepare(path)


def test_multiple_matching_exclusion_reasons_are_preserved(tmp_path):
    frame = matching_frame()
    frame.loc[0, "normalized_luck"] = np.nan
    frame.loc[0, "board_list"] = "bad"
    path = tmp_path / "features.csv"
    frame.to_csv(path, index=False)
    _, excluded = prepare(path)
    assert excluded.exclusion_reason.tolist() == ["missing_history;undefined_board_cv"]


@pytest.mark.parametrize("caliper,count", [(.1, 0), (2., 1)])
def test_matching_caliper_boundary_is_inclusive(caliper, count):
    frame = pd.DataFrame({
        "show_id": ["a", "b"], "round": [2, 2], "loss": [1, 0],
        "decision": [1, 0], "normalized_luck": [-.2, .1],
        "log_offer_ratio": [0., 1.], "log_ev": [1., 1.], "board_cv": [.5, .5],
    })
    assert len(match(frame, caliper, 42)) == count
