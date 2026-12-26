"""Hand-computed boards exercise decision-row boundaries and chronology."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.human_decisions import REQUIRED_COLUMNS, validate_decision_rows


@pytest.fixture
def decision_rows():
    return pd.DataFrame({
        "show_id": [1, 2, 1, 2], "series_id": [2., 3., 2., 3.],
        "round": [1., 1., 2., 2.], "decision": [0., 0., 1., 1.],
        "bank_offer": [2., 5., 2., 6.],
        "board_list": [[1., 3., 5.], [2., 4., 6.], [1., 3.], [2., 6.]],
        "board_ev": [3., 4., 2., 4.], "n_remaining": [3., 3., 2., 2.],
    })


def test_clean_interleaved_shows_preserve_values_and_index(decision_rows):
    decision_rows.index = [7, 7, 2, 5]
    original = decision_rows.copy(deep=True)

    result = validate_decision_rows(decision_rows)

    pd.testing.assert_frame_equal(result.drop(columns="offer_above_board_max"), original)
    pd.testing.assert_frame_equal(decision_rows, original)
    assert result["offer_above_board_max"].tolist() == [False, False, False, False]
    assert result["offer_above_board_max"].dtype == bool


@pytest.mark.parametrize("column", REQUIRED_COLUMNS)
@pytest.mark.parametrize("empty", [False, True])
def test_missing_columns_report_column_and_row_count(decision_rows, column, empty):
    frame = decision_rows.iloc[:0] if empty else decision_rows
    with pytest.raises(ValueError, match=rf"{column}: {len(frame)} rows missing required columns"):
        validate_decision_rows(frame.drop(columns=column))


@pytest.mark.parametrize("position", [0, 1])
def test_duplicate_keys_count_all_involved_rows(decision_rows, position):
    frame = pd.concat([decision_rows, decision_rows.iloc[[position]]], ignore_index=True)
    with pytest.raises(ValueError, match="show_id, round: 2 rows have duplicate"):
        validate_decision_rows(frame)


@pytest.mark.parametrize("column", ["bank_offer", "board_ev"])
@pytest.mark.parametrize("value", [-1., np.inf, -np.inf, np.nan, pd.NA])
def test_invalid_money_reports_column_and_row_count(decision_rows, column, value):
    decision_rows[column] = decision_rows[column].astype("Float64")
    decision_rows.loc[[0, 1], column] = value
    with pytest.raises(ValueError, match=rf"{column}: 2 rows"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("value", [-1., .5, 2., np.inf, np.nan])
def test_invalid_decisions_report_row_count(decision_rows, value):
    decision_rows.loc[0, "decision"] = value
    with pytest.raises(ValueError, match="decision: 1 rows"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("value", [0., -1., 1.5, np.inf, np.nan])
def test_invalid_rounds_report_row_count(decision_rows, value):
    decision_rows.loc[0, "round"] = value
    with pytest.raises(ValueError, match="round: 1 rows"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("value", [0., -1., 1.5, 99., np.inf, np.nan])
def test_invalid_remaining_count_reports_row_count(decision_rows, value):
    decision_rows.loc[0, "n_remaining"] = value
    with pytest.raises(ValueError, match="n_remaining: 1 rows"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("offset", [.25, -.25])
def test_wrong_board_mean_reports_row_count(decision_rows, offset):
    decision_rows.loc[[0, 1], "board_ev"] += offset
    with pytest.raises(ValueError, match=r"board_ev: 2 rows disagree with mean\(board_list\)"):
        validate_decision_rows(decision_rows, tol=.125)


def test_board_mean_tolerance_is_absolute_and_inclusive(decision_rows):
    decision_rows.loc[0, "board_ev"] = 3.125
    assert len(validate_decision_rows(decision_rows, tol=.125)) == 4
    with pytest.raises(ValueError, match="board_ev: 1 rows"):
        validate_decision_rows(decision_rows, tol=0)
    decision_rows.at[0, "board_list"] = [100000000., 100000000., 100000000.]
    decision_rows.loc[0, "board_ev"] = 100000001.
    with pytest.raises(ValueError, match="board_ev: 1 rows"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("positions,count", [([0], 1), ([1], 1), ([0, 1], 2)])
def test_rows_after_first_deal_are_rejected(decision_rows, positions, count):
    decision_rows.loc[positions, "decision"] = 1.
    with pytest.raises(ValueError, match=rf"decision: {count} rows occur after"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("show_ids,count", [([1], 1), ([2], 1), ([1, 2], 2)])
def test_unsorted_rounds_within_each_show_are_rejected(decision_rows, show_ids, count):
    mask = decision_rows["show_id"].isin(show_ids)
    decision_rows.loc[mask, "round"] = 3. - decision_rows.loc[mask, "round"]
    with pytest.raises(ValueError, match=rf"round: {count} rows are unsorted"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("board", [
    None, "[1,3,5]", 3., [], np.array(3.), [[1., 3., 5.]],
    [1., -1., 9.], [1., np.nan, 5.], [1., np.inf, 5.],
    ["1", 3., 5.], [True, 3., 5.], [1 + 0j, 3., 5.],
])
def test_invalid_board_lists_report_affected_row_count(decision_rows, board):
    decision_rows.at[0, "board_list"] = board
    with pytest.raises(ValueError, match="board_list: 1 rows"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("column", ["series_id", "round", "decision", "bank_offer", "board_ev", "n_remaining"])
@pytest.mark.parametrize("value", ["1", 1 + 0j])
def test_invalid_numeric_dtypes_report_column_and_row_count(decision_rows, column, value):
    decision_rows[column] = value
    with pytest.raises(ValueError, match=rf"{column}: 4 rows require a real numeric dtype"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("value", [None, [1]])
def test_missing_or_unhashable_show_ids_report_row_count(decision_rows, value):
    decision_rows["show_id"] = decision_rows["show_id"].astype(object)
    decision_rows.at[0, "show_id"] = value
    with pytest.raises(ValueError, match="show_id: 1 rows"):
        validate_decision_rows(decision_rows)


@pytest.mark.parametrize("column", ["show_id", "series_id"])
@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_nonfinite_identifiers_report_row_count(decision_rows, column, value):
    decision_rows[column] = decision_rows[column].astype(float)
    decision_rows.loc[0, column] = value
    with pytest.raises(ValueError, match=rf"{column}: 1 rows"):
        validate_decision_rows(decision_rows)


def test_nullable_numeric_columns_are_supported(decision_rows):
    for column in ("series_id", "round", "decision", "bank_offer", "board_ev", "n_remaining"):
        decision_rows[column] = decision_rows[column].astype("Float64")
    assert len(validate_decision_rows(decision_rows)) == 4


@pytest.mark.parametrize("schema_only", [True, False])
def test_empty_frame_preserves_schema_and_has_bool_flag(decision_rows, schema_only):
    frame = pd.DataFrame(columns=REQUIRED_COLUMNS) if schema_only else decision_rows.iloc[:0]
    result = validate_decision_rows(frame)
    pd.testing.assert_frame_equal(result.drop(columns="offer_above_board_max"), frame)
    assert result["offer_above_board_max"].dtype == bool


def test_above_maximum_is_flag_only_including_tiny_excess(decision_rows):
    decision_rows.loc[2, "bank_offer"] = 4.
    decision_rows.loc[3, "bank_offer"] = 6. + 1e-7
    result = validate_decision_rows(decision_rows)
    assert result["offer_above_board_max"].tolist() == [False, False, True, True]
    assert result.index.equals(decision_rows.index)
    assert len(result) == len(decision_rows)
    assert "offer_above_board_max" not in decision_rows


def test_large_constant_board_mean_does_not_overflow(decision_rows):
    decision_rows.at[0, "board_list"] = [1e308, 1e308]
    decision_rows.loc[0, "n_remaining"] = 2.
    decision_rows.loc[0, "board_ev"] = 1e308
    assert len(validate_decision_rows(decision_rows)) == 4


@pytest.mark.parametrize("tol", [-1., np.inf, np.nan, True, "0.1"])
def test_invalid_tolerance_is_rejected(decision_rows, tol):
    with pytest.raises(ValueError, match="tol must be a finite nonnegative number"):
        validate_decision_rows(decision_rows, tol=tol)


def test_zero_prize_boards_are_valid_nonempty_lotteries(decision_rows):
    decision_rows["board_list"] = [[0., 0., 0.], [0., 0., 0.], [0., 0.], [0., 0.]]
    decision_rows["board_ev"] = 0.
    decision_rows["bank_offer"] = 0.
    assert validate_decision_rows(decision_rows)["offer_above_board_max"].tolist() == [False] * 4


@pytest.mark.parametrize("column", ["bank_offer", "board_ev"])
def test_boolean_money_is_not_a_numeric_amount(decision_rows, column):
    decision_rows[column] = True
    with pytest.raises(ValueError, match=rf"{column}: 4 rows require a real numeric dtype"):
        validate_decision_rows(decision_rows)


def test_boolean_decision_indicators_are_supported(decision_rows):
    decision_rows["decision"] = [False, False, True, True]
    assert len(validate_decision_rows(decision_rows)) == 4


@pytest.fixture
def ratio_rows():
    return pd.DataFrame({
        "series_id": [2., 2., 3., 3., 3., 2.],
        "round": [1, 1, 1, 1, 2, 3],
        "offer_ev_ratio": [1., 3., 5., 7., 2., 4.],
    })


def test_offer_ev_summary_matches_hand_computed_six_rows(ratio_rows):
    from src.evaluation.human_decisions import offer_ev_by_round

    original = ratio_rows.copy(deep=True)
    expected = pd.DataFrame({
        "scope": ["round", "round", "round", "series_round", "series_round", "series_round", "series_round"],
        "series_id": [np.nan, np.nan, np.nan, 2., 2., 3., 3.],
        "round": [1, 2, 3, 1, 3, 1, 2], "count": [4, 1, 1, 2, 1, 2, 1],
        "mean": [4., 2., 4., 2., 4., 6., 2.],
        "median": [4., 2., 4., 2., 4., 6., 2.],
        "std": [np.sqrt(20 / 3), np.nan, np.nan, np.sqrt(2), np.nan, np.sqrt(2), np.nan],
        "q25": [2.5, 2., 4., 1.5, 4., 5.5, 2.],
        "q75": [5.5, 2., 4., 2.5, 4., 6.5, 2.],
    })

    result = offer_ev_by_round(ratio_rows)

    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(ratio_rows, original)


def test_offer_ev_singleton_rounds_have_nan_sample_std():
    from src.evaluation.human_decisions import offer_ev_by_round

    rows = pd.DataFrame({"series_id": [2., 2., 3.], "round": [1, 2, 3], "offer_ev_ratio": [.2, .4, .6]})
    result = offer_ev_by_round(rows)
    assert result["count"].tolist() == [1] * 6
    assert result["std"].isna().all()
    assert result["mean"].tolist() == [.2, .4, .6, .2, .4, .6]


@pytest.mark.parametrize("columns", [[], ["series_id", "round", "offer_ev_ratio"]])
def test_offer_ev_empty_frame_has_summary_schema(columns):
    from src.evaluation.human_decisions import offer_ev_by_round

    result = offer_ev_by_round(pd.DataFrame(columns=columns))
    assert result.empty
    assert result.columns.tolist() == ["scope", "series_id", "round", "count", "mean", "median", "std", "q25", "q75"]
    assert result["count"].dtype == int
    assert result["std"].dtype == float


@pytest.mark.parametrize("column", ["series_id", "round", "offer_ev_ratio"])
def test_offer_ev_missing_columns_raise(ratio_rows, column):
    from src.evaluation.human_decisions import offer_ev_by_round

    with pytest.raises(ValueError, match=rf"{column}: 6 rows missing required columns"):
        offer_ev_by_round(ratio_rows.drop(columns=column))


@pytest.mark.parametrize("column", ["series_id", "round", "offer_ev_ratio"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_offer_ev_nonfinite_values_raise_without_dropping(ratio_rows, column, value):
    from src.evaluation.human_decisions import offer_ev_by_round

    ratio_rows[column] = ratio_rows[column].astype(float)
    ratio_rows.loc[[0, 1], column] = value
    with pytest.raises(ValueError, match=rf"{column}: 2 rows have nonfinite"):
        offer_ev_by_round(ratio_rows)


@pytest.mark.parametrize("column", ["series_id", "round", "offer_ev_ratio"])
@pytest.mark.parametrize("value", ["1", True, 1 + 0j])
def test_offer_ev_invalid_dtypes_raise(ratio_rows, column, value):
    from src.evaluation.human_decisions import offer_ev_by_round

    ratio_rows[column] = value
    with pytest.raises(ValueError, match=rf"{column}: 6 rows require a real numeric dtype"):
        offer_ev_by_round(ratio_rows)


@pytest.mark.parametrize("value", [0., -1., 1.5])
def test_offer_ev_invalid_rounds_raise(ratio_rows, value):
    from src.evaluation.human_decisions import offer_ev_by_round

    ratio_rows["round"] = ratio_rows["round"].astype(float)
    ratio_rows.loc[0, "round"] = value
    with pytest.raises(ValueError, match="round: 1 rows require positive integers"):
        offer_ev_by_round(ratio_rows)


def test_offer_ev_negative_ratios_raise(ratio_rows):
    from src.evaluation.human_decisions import offer_ev_by_round

    ratio_rows.loc[0, "offer_ev_ratio"] = -1.
    with pytest.raises(ValueError, match="offer_ev_ratio: 1 rows have negative ratios"):
        offer_ev_by_round(ratio_rows)


def test_offer_ev_summary_keeps_zero_and_flagged_overbids(ratio_rows):
    from src.evaluation.human_decisions import offer_ev_by_round

    ratio_rows["offer_above_board_max"] = [False, False, False, True, False, False]
    ratio_rows.loc[0, "offer_ev_ratio"] = 0.
    result = offer_ev_by_round(ratio_rows)
    pooled = result.loc[result["scope"].eq("round")]
    assert pooled["count"].tolist() == [4, 1, 1]
    assert pooled["mean"].tolist() == [3.75, 2., 4.]


@pytest.mark.parametrize("empty", [True, False])
def test_offer_ev_boxplot_handles_observed_and_empty_data(ratio_rows, tmp_path, monkeypatch, empty):
    from src.evaluation.human_decisions import plot_offer_ev_by_round

    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    frame = pd.DataFrame() if empty else ratio_rows
    original = frame.copy(deep=True)
    figure = plot_offer_ev_by_round(frame)
    assert len(figure.axes) == 1
    assert figure.axes[0].get_xlabel() == "Round"
    assert figure.axes[0].get_ylabel() == "Offer / board EV"
    assert figure.axes[0].has_data() == (not empty)
    if not empty:
        assert [label.get_text() for label in figure.axes[0].get_xticklabels()] == ["1", "2", "3"]
    pd.testing.assert_frame_equal(frame, original)


@pytest.fixture
def e1_rows():
    return pd.DataFrame({
        "show_id": [1, 1, 1, 2, 3, 3], "series_id": [2., 2., 2., 3., 3., 3.],
        "round": [1, 2, 3, 1, 1, 2], "decision": [0, 0, 1, 1, 0, 1],
        "bank_offer": [3., 1., 1., 2., 1., 1.], "board_ev": [2.] * 6,
        "board_list": [[1., 3.]] * 6, "n_remaining": [2] * 6,
        "offer_ev_ratio": [1.5, .5, .5, 1., .5, .5],
    })


def test_compare_decisions_labels_all_four_cells_without_mutation(e1_rows):
    from src.evaluation.human_decisions import compare_decisions

    e1_rows.index = [8, 8, 4, 3, 2, 9]
    original = e1_rows.copy(deep=True)
    result = compare_decisions(e1_rows, tol=1e-6)
    assert result["cell"].tolist() == [
        "reject_at_or_above_ev", "agree_no_deal", "accept_below_ev", "agree_deal", "agree_no_deal", "accept_below_ev",
    ]
    assert result["ev_strategy"].tolist() == [1, 0, 0, 1, 0, 0]
    pd.testing.assert_frame_equal(e1_rows, original)
    pd.testing.assert_frame_equal(
        result.drop(columns=["offer_above_board_max", "ev_strategy", "cell", "is_tie", "relative_stake"]), original,
    )


@pytest.mark.parametrize("offer,actual,expected", [
    (2., 1, "agree_deal"), (2., 0, "reject_at_or_above_ev"),
    (1.9999995, 1, "agree_deal"), (1.9999995, 0, "reject_at_or_above_ev"),
    (1.999998, 1, "accept_below_ev"), (1.999998, 0, "agree_no_deal"),
])
def test_comparison_equality_and_tolerance_ties(e1_rows, offer, actual, expected):
    from src.evaluation.human_decisions import compare_decisions

    e1_rows.loc[3, "bank_offer"] = offer
    e1_rows.loc[3, "decision"] = actual
    assert compare_decisions(e1_rows, tol=1e-6).loc[3, "cell"] == expected


@pytest.mark.parametrize("column", ["bank_offer", "board_ev"])
@pytest.mark.parametrize("value", [-1., np.inf, -np.inf, np.nan])
def test_compare_decisions_rejects_invalid_money(e1_rows, column, value):
    from src.evaluation.human_decisions import compare_decisions

    e1_rows.loc[0, column] = value
    with pytest.raises(ValueError, match=rf"{column}: 1 rows"):
        compare_decisions(e1_rows, tol=1e-6)


@pytest.mark.parametrize("value", [-1, 2])
def test_compare_decisions_rejects_invalid_choices(e1_rows, value):
    from src.evaluation.human_decisions import compare_decisions

    e1_rows.loc[0, "decision"] = value
    with pytest.raises(ValueError, match="decision: 1 rows"):
        compare_decisions(e1_rows, tol=1e-6)


def test_summary_distinguishes_offer_and_show_weighted_rates(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    original = comparison.copy(deep=True)
    summary = summarize_decisions(comparison)
    overall = summary.loc[summary["scope"].eq("overall")].iloc[0]
    assert overall["offers"] == 6
    assert overall["shows"] == 3
    assert overall[["agree_deal_count", "agree_no_deal_count", "accept_below_ev_count", "reject_at_or_above_ev_count"]].tolist() == [1, 2, 2, 1]
    np.testing.assert_allclose(
        overall[["agree_deal_rate", "agree_no_deal_rate", "accept_below_ev_rate", "reject_at_or_above_ev_rate"]].to_numpy(dtype=float),
        [1 / 6, 2 / 6, 2 / 6, 1 / 6],
    )
    assert overall["disagreement_count"] == 3
    assert overall["offer_weighted_disagreement_rate"] == .5
    assert overall["mean_within_show_disagreement_rate"] == pytest.approx(7 / 18)
    rounds = summary.loc[summary["scope"].eq("round")]
    assert rounds["offers"].tolist() == [3, 2, 1]
    assert rounds["disagreement_count"].tolist() == [1, 1, 1]
    np.testing.assert_allclose(rounds["offer_weighted_disagreement_rate"], [1 / 3, 1 / 2, 1.])
    series = summary.loc[summary["scope"].eq("series")]
    assert series["offers"].tolist() == [3, 3]
    np.testing.assert_allclose(series["offer_weighted_disagreement_rate"], [2 / 3, 1 / 3])
    joint = summary.loc[summary["scope"].eq("series_round")]
    assert joint["offers"].tolist() == [1, 1, 1, 2, 1]
    assert joint["disagreement_count"].tolist() == [1, 0, 1, 0, 1]
    assert summary.loc[summary["scope"].ne("overall"), "mean_within_show_disagreement_rate"].isna().all()
    pd.testing.assert_frame_equal(comparison, original)


def test_summary_keeps_zero_counts_for_unobserved_cells(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    e1_rows["decision"] = 0
    e1_rows["bank_offer"] = 1.
    summary = summarize_decisions(compare_decisions(e1_rows, tol=1e-6))
    assert summary["agree_no_deal_count"].equals(summary["offers"])
    assert summary["agree_no_deal_rate"].eq(1.).all()
    assert summary["disagreement_count"].eq(0).all()


@pytest.mark.parametrize("cell", ["unknown", "", None])
def test_summary_rejects_invalid_cells(e1_rows, cell):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison.loc[0, "cell"] = cell
    with pytest.raises(ValueError, match="cell: 1 rows have unknown"):
        summarize_decisions(comparison)


@pytest.mark.parametrize("column", ["show_id", "series_id", "round", "cell"])
def test_summary_rejects_missing_columns(e1_rows, column):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    with pytest.raises(ValueError, match=rf"{column}: 6 rows missing required columns"):
        summarize_decisions(comparison.drop(columns=column))


@pytest.mark.parametrize("column", ["show_id", "series_id", "round"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_summary_rejects_nonfinite_keys(e1_rows, column, value):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison[column] = comparison[column].astype(float)
    comparison.loc[0, column] = value
    with pytest.raises(ValueError, match=rf"{column}: 1 rows"):
        summarize_decisions(comparison)


@pytest.mark.parametrize("column", ["series_id", "round"])
def test_summary_rejects_nonnumeric_grouping_keys(e1_rows, column):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison[column] = "1"
    with pytest.raises(ValueError, match=rf"{column}: 6 rows require a real numeric dtype"):
        summarize_decisions(comparison)


@pytest.mark.parametrize("round_value", [0., 1.5])
def test_summary_rejects_invalid_round_numbers(e1_rows, round_value):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison["round"] = comparison["round"].astype(float)
    comparison.loc[0, "round"] = round_value
    with pytest.raises(ValueError, match="round: 1 rows require positive integers"):
        summarize_decisions(comparison)


def test_summary_rejects_duplicate_keys(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    with pytest.raises(ValueError, match="show_id, round: 2 rows"):
        summarize_decisions(pd.concat([comparison, comparison.iloc[[0]]]))


def test_summary_rejects_unhashable_show_ids(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison["show_id"] = comparison["show_id"].astype(object)
    comparison.at[0, "show_id"] = [1]
    with pytest.raises(ValueError, match="show_id: 1 rows have unhashable"):
        summarize_decisions(comparison)


def test_empty_comparisons_return_typed_outputs(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows.iloc[:0], tol=1e-6)
    assert comparison.empty
    assert comparison["ev_strategy"].dtype == int
    assert comparison["is_tie"].dtype == bool
    assert comparison["relative_stake"].dtype == float
    summary = summarize_decisions(comparison)
    assert summary.empty
    assert summary.columns.tolist() == [
        "scope", "series_id", "round", "offers", "shows",
        "agree_deal_count", "agree_no_deal_count", "accept_below_ev_count", "reject_at_or_above_ev_count",
        "agree_deal_rate", "agree_no_deal_rate", "accept_below_ev_rate", "reject_at_or_above_ev_rate",
        "agree_deal_tie_count", "agree_no_deal_tie_count", "accept_below_ev_tie_count", "reject_at_or_above_ev_tie_count",
        "ev_agreement_rate", "always_no_deal_agreement_rate",
        "disagreement_count", "offer_weighted_disagreement_rate", "mean_within_show_disagreement_rate",
        "accept_below_ev_stake_count", "accept_below_ev_stake_undefined_count",
        "reject_at_or_above_ev_stake_count", "reject_at_or_above_ev_stake_undefined_count",
        "accept_below_ev_stake_median", "accept_below_ev_stake_q25", "accept_below_ev_stake_q75",
        "reject_at_or_above_ev_stake_median", "reject_at_or_above_ev_stake_q25", "reject_at_or_above_ev_stake_q75",
    ]
    assert summary["offers"].dtype == int
    assert summary["mean_within_show_disagreement_rate"].dtype == float


@pytest.mark.parametrize("empty", [True, False])
def test_plot_offer_ev_by_decision(e1_rows, empty, tmp_path, monkeypatch):
    from src.evaluation.human_decisions import compare_decisions, plot_offer_ev_by_decision

    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    comparison = compare_decisions(e1_rows.iloc[:0] if empty else e1_rows, tol=1e-6)
    figure = plot_offer_ev_by_decision(comparison)
    assert len(figure.axes) == 1
    assert figure.axes[0].has_data() == (not empty)
    assert figure.axes[0].get_ylabel() == "Offer / board EV"
    assert "No Deal" in figure.axes[0].get_xlabel()


def test_compare_decisions_passes_nondefault_tolerance(e1_rows):
    from src.evaluation.human_decisions import compare_decisions

    e1_rows.loc[3, "bank_offer"] = 1.9375
    assert compare_decisions(e1_rows, tol=.125).loc[3, "cell"] == "agree_deal"
    assert compare_decisions(e1_rows, tol=0).loc[3, "cell"] == "accept_below_ev"


def test_summary_is_independent_of_row_order(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    pd.testing.assert_frame_equal(
        summarize_decisions(comparison), summarize_decisions(comparison.iloc[[5, 2, 0, 4, 1, 3]]),
    )


@pytest.mark.parametrize("bad_decision", [None, 2])
def test_decision_plot_rejects_invalid_choice(e1_rows, bad_decision):
    from src.evaluation.human_decisions import compare_decisions, plot_offer_ev_by_decision

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison["decision"] = comparison["decision"].astype("Float64")
    comparison.loc[0, "decision"] = bad_decision
    with pytest.raises(ValueError, match="decision: 1 rows"):
        plot_offer_ev_by_decision(comparison)


def test_decision_plot_rejects_missing_choice(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, plot_offer_ev_by_decision

    comparison = compare_decisions(e1_rows, tol=1e-6)
    with pytest.raises(ValueError, match="decision: 6 rows missing"):
        plot_offer_ev_by_decision(comparison.drop(columns="decision"))


def test_e1_counts_zero_ev_without_inventing_a_ratio(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    e1_rows.at[0, "board_list"] = [0., 0.]
    e1_rows.loc[0, "board_ev"] = 0.
    e1_rows.loc[0, "bank_offer"] = 0.
    e1_rows.loc[0, "offer_ev_ratio"] = np.nan
    comparison = compare_decisions(e1_rows, tol=1e-6)
    assert comparison.loc[0, "cell"] == "reject_at_or_above_ev"
    assert pd.isna(comparison.loc[0, "offer_ev_ratio"])
    summary = summarize_decisions(comparison)
    assert summary.loc[summary["scope"].eq("overall"), "offers"].tolist() == [6]


def test_e1_retains_flagged_overbids(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    e1_rows.loc[3, "bank_offer"] = 4.
    comparison = compare_decisions(e1_rows, tol=1e-6)
    assert comparison.loc[3, "offer_above_board_max"]
    assert comparison.loc[3, "cell"] == "agree_deal"
    summary = summarize_decisions(comparison)
    assert summary.loc[summary["scope"].eq("overall"), "offers"].tolist() == [6]


@pytest.mark.parametrize("offer,expected", [(2., True), (1.9375, True), (2.0625, True), (1.875, True), (2.125, True), (1.75, False), (2.25, False)])
def test_comparison_ties_use_absolute_gap(e1_rows, offer, expected):
    from src.evaluation.human_decisions import compare_decisions

    e1_rows.loc[3, "bank_offer"] = offer
    result = compare_decisions(e1_rows, tol=.125)
    assert bool(result.loc[3, "is_tie"]) == expected
    assert result["is_tie"].dtype == bool


def test_summary_reports_ties_per_cell(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    e1_rows.loc[0, "bank_offer"] = 2.
    comparison = compare_decisions(e1_rows, tol=1e-6)
    assert comparison["is_tie"].tolist() == [True, False, False, True, False, False]
    overall = summarize_decisions(comparison).query("scope == 'overall'").iloc[0]
    assert overall[["agree_deal_tie_count", "agree_no_deal_tie_count", "accept_below_ev_tie_count", "reject_at_or_above_ev_tie_count"]].tolist() == [1, 0, 0, 1]
    assert overall["reject_at_or_above_ev_count"] == 1


def test_always_no_deal_agreement_matches_hand_computed_six_rows(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    summary = summarize_decisions(compare_decisions(e1_rows, tol=1e-6))
    overall = summary.query("scope == 'overall'").iloc[0]
    assert overall["always_no_deal_agreement_rate"] == .5
    assert overall["ev_agreement_rate"] == .5
    by_round = summary.query("scope == 'round'")
    np.testing.assert_allclose(by_round["always_no_deal_agreement_rate"], [2 / 3, 1 / 2, 0.])
    np.testing.assert_allclose(by_round["ev_agreement_rate"], [2 / 3, 1 / 2, 0.])
    e1_rows.loc[0, "bank_offer"] = 1.
    overall = summarize_decisions(compare_decisions(e1_rows, tol=1e-6)).query("scope == 'overall'").iloc[0]
    assert overall["always_no_deal_agreement_rate"] == .5
    assert overall["ev_agreement_rate"] == pytest.approx(4 / 6)


def test_disagreement_stakes_are_pooled_quantiles_not_round_sums(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    e1_rows.loc[2, "bank_offer"] = 0.
    e1_rows.loc[5, "bank_offer"] = 1.5
    comparison = compare_decisions(e1_rows, tol=1e-6)
    assert comparison["relative_stake"].tolist() == [.5, .5, 1., 0., .5, .25]
    summary = summarize_decisions(comparison)
    overall = summary.query("scope == 'overall'").iloc[0]
    assert overall["accept_below_ev_stake_count"] == 2
    assert overall["accept_below_ev_stake_undefined_count"] == 0
    assert overall["accept_below_ev_stake_median"] == .625
    assert overall["accept_below_ev_stake_q25"] == .4375
    assert overall["accept_below_ev_stake_q75"] == .8125
    assert overall["reject_at_or_above_ev_stake_median"] == .5
    assert overall["reject_at_or_above_ev_stake_q25"] == .5
    assert overall["reject_at_or_above_ev_stake_q75"] == .5
    rounds = summary.query("scope == 'round'")
    assert rounds.loc[rounds["round"].eq(2), "accept_below_ev_stake_median"].tolist() == [.25]
    assert rounds.loc[rounds["round"].eq(3), "accept_below_ev_stake_median"].tolist() == [1.]
    assert pd.isna(rounds.loc[rounds["round"].eq(2), "reject_at_or_above_ev_stake_median"].iloc[0])


@pytest.mark.parametrize("offer", [0., 1.])
def test_zero_ev_stakes_remain_nan_and_are_counted(e1_rows, offer):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    e1_rows.at[0, "board_list"] = [0., 0.]
    e1_rows.loc[0, "board_ev"] = 0.
    e1_rows.loc[0, "bank_offer"] = offer
    with np.errstate(divide="raise", invalid="raise"):
        comparison = compare_decisions(e1_rows, tol=1e-6)
        summary = summarize_decisions(comparison)
    assert pd.isna(comparison.loc[0, "relative_stake"])
    overall = summary.query("scope == 'overall'").iloc[0]
    assert overall["offers"] == 6
    assert overall["reject_at_or_above_ev_count"] == 1
    assert overall["reject_at_or_above_ev_stake_count"] == 0
    assert overall["reject_at_or_above_ev_stake_undefined_count"] == 1
    assert pd.isna(overall["reject_at_or_above_ev_stake_median"])
    assert pd.isna(overall["reject_at_or_above_ev_stake_q25"])
    assert pd.isna(overall["reject_at_or_above_ev_stake_q75"])


@pytest.mark.parametrize("field", ["is_tie", "relative_stake", "bank_offer", "board_ev"])
def test_summary_requires_new_comparison_fields(e1_rows, field):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    with pytest.raises(ValueError, match=rf"{field}: 6 rows missing required columns"):
        summarize_decisions(comparison.drop(columns=field))


@pytest.mark.parametrize("value", [1, "True", None])
def test_summary_rejects_invalid_tie_flags(e1_rows, value):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison["is_tie"] = value
    with pytest.raises(ValueError, match="is_tie: 6 rows"):
        summarize_decisions(comparison)


@pytest.mark.parametrize("value", [-1., np.inf, np.nan, "0.5"])
def test_summary_rejects_invalid_stakes_for_positive_ev(e1_rows, value):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison["relative_stake"] = value
    with pytest.raises(ValueError, match="relative_stake: 6 rows"):
        summarize_decisions(comparison)


def test_summary_rejects_defined_stakes_for_zero_ev(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    e1_rows.at[0, "board_list"] = [0., 0.]
    e1_rows.loc[0, "board_ev"] = 0.
    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison.loc[0, "relative_stake"] = 0.
    with pytest.raises(ValueError, match="relative_stake: 1 rows"):
        summarize_decisions(comparison)


def test_summary_rejects_old_rejection_label(e1_rows):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison.loc[0, "cell"] = "reject_above_ev"
    with pytest.raises(ValueError, match="cell: 1 rows have unknown"):
        summarize_decisions(comparison)


@pytest.mark.parametrize("column", ["bank_offer", "board_ev"])
@pytest.mark.parametrize("value", [-1., np.inf])
def test_patched_summary_rejects_invalid_money(e1_rows, column, value):
    from src.evaluation.human_decisions import compare_decisions, summarize_decisions

    comparison = compare_decisions(e1_rows, tol=1e-6)
    comparison.loc[0, column] = value
    with pytest.raises(ValueError, match=rf"{column}: 1 rows"):
        summarize_decisions(comparison)


@pytest.fixture
def shortfall_rows():
    return pd.DataFrame({
        "show_id": [1, 1, 2, 3, 4, 5], "series_id": [3., 3., 2., 2., 2., 2.],
        "round": [1., 3., 2., 2., 1., 2.], "decision": [0, 1, 1, 1, 0, 1],
        "bank_offer": [1., 20., 10., 0., 1., 6.],
        "board_ev": [10., 10., 10., 0., 10., 10.],
        "board_list": [[5., 15.], [5., 15.], [5., 15.], [0.], [5., 15.], [5., 15.]],
        "n_remaining": [2, 2, 2, 1, 2, 2],
    })


def test_shortfalls_keep_all_five_shows_and_never_acceptor_nan(shortfall_rows):
    from src.evaluation.human_decisions import accepted_offer_shortfalls

    original = shortfall_rows.copy(deep=True)
    sf = accepted_offer_shortfalls(shortfall_rows, tol=1e-6).set_index("show_id")
    assert sf.index.tolist() == [1, 2, 3, 4, 5]
    assert sf["accepted"].tolist() == [True, True, True, False, True]
    assert sf.loc[1, "round"] == 3
    assert sf.loc[[1, 2, 3, 5], "signed_shortfall"].tolist() == [-10., 0., 0., 4.]
    assert sf.loc[[1, 2, 3, 5], "positive_shortfall"].tolist() == [0., 0., 0., 4.]
    assert sf.loc[[1, 2, 5], "relative_shortfall"].tolist() == [-1., 0., .4]
    assert np.isnan(sf.loc[3, "relative_shortfall"])
    assert sf.loc[4, ["round", "bank_offer", "board_ev", "signed_shortfall", "positive_shortfall", "relative_shortfall"]].isna().all()
    assert sf.loc[[1, 2, 3, 5], "below_ev"].tolist() == [False, False, False, True]
    assert sf.loc[[1, 2, 3, 5], "offer_above_board_max"].tolist() == [True, False, False, False]
    pd.testing.assert_frame_equal(shortfall_rows, original)


def test_shortfall_summary_denominators_and_flagged_sensitivity(shortfall_rows):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    summary = summarize_shortfalls(sf).set_index(["sample", "group_by", "group"])
    pooled = summary.loc[("all", "all", "all")]
    assert pooled["n"] == 4
    assert pooled["signed_mean"] == -1.5
    assert pooled["signed_median"] == 0
    assert pooled["signed_std"] == pytest.approx(np.sqrt(107 / 3))
    assert pooled["share_below_ev"] == .25
    assert pooled["mean_positive_over_positives"] == 4
    assert pooled["mean_positive_over_all_accepted"] == 1
    assert pooled["median_relative_shortfall"] == 0
    assert pooled["nan_relative_count"] == 1
    assert pooled["never_accepting_shows"] == 1
    excluded = summary.loc[("excluding_flagged", "all", "all")]
    assert excluded["n"] == 3
    assert excluded["signed_mean"] == pytest.approx(4 / 3)
    assert excluded["share_below_ev"] == pytest.approx(1 / 3)
    assert excluded["median_relative_shortfall"] == .2
    assert excluded["never_accepting_shows"] == 1
    assert excluded["nan_relative_count"] == 1
    assert summary.loc[("all", "round", 3.), "n"] == 1
    assert np.isnan(summary.loc[("all", "round", 3.), "signed_std"])
    assert ("excluding_flagged", "round", 3.) not in summary.index
    assert ("excluding_flagged", "series", 3.) not in summary.index
    assert np.isnan(summary.loc[("all", "round", 2.), "never_accepting_shows"])
    pd.testing.assert_series_equal(summary.loc[("all", "series", 2.)], summary.loc[("excluding_flagged", "series", 2.)], check_names=False)


@pytest.mark.parametrize("offer, below, positive", [(9.5, False, .5), (10., False, 0.), (9., True, 1.)])
def test_shortfall_tolerance_does_not_clip_small_positive_values(shortfall_rows, offer, below, positive):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    rows = shortfall_rows.iloc[[2]].assign(bank_offer=offer)
    sf = accepted_offer_shortfalls(rows, tol=.5)
    assert sf["below_ev"].tolist() == [below]
    assert sf["positive_shortfall"].tolist() == [positive]
    pooled = summarize_shortfalls(sf).iloc[0]
    assert pooled["share_below_ev"] == float(below)
    assert pooled["mean_positive_over_all_accepted"] == positive
    if positive:
        assert pooled["mean_positive_over_positives"] == positive
    else:
        assert np.isnan(pooled["mean_positive_over_positives"])
    assert np.isnan(pooled["signed_std"])


@pytest.mark.parametrize("empty", [False, True])
def test_shortfalls_without_acceptance_do_not_invent_zero_losses(shortfall_rows, empty):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    rows = shortfall_rows.iloc[:0] if empty else shortfall_rows.loc[shortfall_rows.decision.eq(0)]
    sf = accepted_offer_shortfalls(rows)
    assert not sf["accepted"].any()
    assert sf["signed_shortfall"].isna().all()
    summary = summarize_shortfalls(sf)
    assert summary["n"].eq(0).all()
    assert summary["signed_mean"].isna().all()
    assert summary["share_below_ev"].isna().all()
    assert summary.loc[summary.group_by.eq("all"), "never_accepting_shows"].tolist() == ([0., 0.] if empty else [2., 2.])


def test_shortfalls_reject_second_deal(shortfall_rows):
    from src.evaluation.human_decisions import accepted_offer_shortfalls

    rows = pd.concat([shortfall_rows, shortfall_rows.iloc[[1]].assign(round=4)], ignore_index=True)
    with pytest.raises(ValueError, match="decision: 1 rows.*first Deal"):
        accepted_offer_shortfalls(rows)


@pytest.mark.parametrize("empty", [False, True])
def test_shortfall_figures_retain_signed_data(shortfall_rows, empty):
    from src.evaluation.human_decisions import (
        accepted_offer_shortfalls, plot_signed_shortfalls, plot_shortfalls_by_acceptance_round,
    )

    sf = accepted_offer_shortfalls(shortfall_rows.iloc[:0] if empty else shortfall_rows)
    histogram = plot_signed_shortfalls(sf)
    rounds = plot_shortfalls_by_acceptance_round(sf)
    assert len(histogram.axes) == len(rounds.axes) == 1
    if not empty:
        assert sum(patch.get_height() for patch in histogram.axes[0].patches) == 4
        assert histogram.axes[0].get_xlim()[0] < -10


@pytest.mark.parametrize("column, value, message", [
    ("show_id", np.nan, "missing identifiers"),
    ("show_id", 1, "one first-Deal row"),
    ("accepted", 1, "boolean values"),
    ("accepted", pd.NA, "nonmissing booleans"),
    ("series_id", "two", "real numeric"),
    ("series_id", np.inf, "invalid values"),
    ("round", 0., "positive integers"),
    ("round", 1.5, "positive integers"),
    ("signed_shortfall", np.nan, "invalid values"),
    ("positive_shortfall", -1., "nonnegative"),
    ("relative_shortfall", np.inf, "invalid values"),
    ("below_ev", 1, "boolean values"),
    ("below_ev", pd.NA, "nonmissing booleans"),
    ("offer_above_board_max", 1, "boolean values"),
    ("offer_above_board_max", pd.NA, "nonmissing booleans"),
])
def test_shortfall_summary_rejects_invalid_values(shortfall_rows, column, value, message):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    if isinstance(value, str) or (column in ("accepted", "below_ev", "offer_above_board_max") and value is not pd.NA):
        sf[column] = sf[column].astype(object)
    if column == "accepted" and value is pd.NA:
        sf[column] = sf[column].astype("boolean")
    sf.loc[1, column] = value
    with pytest.raises(ValueError, match=rf"{column}: [0-9]+ rows.*{message}"):
        summarize_shortfalls(sf)


@pytest.mark.parametrize("column", [
    "show_id", "series_id", "round", "accepted", "below_ev", "offer_above_board_max",
    "signed_shortfall", "positive_shortfall", "relative_shortfall", "bank_offer", "board_ev",
])
def test_shortfall_summary_requires_columns(shortfall_rows, column):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows).drop(columns=column)
    with pytest.raises(ValueError, match=rf"{column}: 5 rows missing required columns"):
        summarize_shortfalls(sf)


@pytest.mark.parametrize("column", [
    "round", "bank_offer", "board_ev", "signed_shortfall", "positive_shortfall", "relative_shortfall",
])
def test_never_acceptor_fields_cannot_be_zero_filled(shortfall_rows, column):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    sf.loc[~sf.accepted, column] = 0.
    with pytest.raises(ValueError, match=rf"{column}: 1 rows must be NaN"):
        summarize_shortfalls(sf)


@pytest.mark.parametrize("offer", [0., 1.])
def test_zero_ev_single_acceptance_has_undefined_relative_and_spread(shortfall_rows, offer):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows.iloc[[3]].assign(bank_offer=offer))
    assert np.isnan(sf.iloc[0].relative_shortfall)
    summary = summarize_shortfalls(sf)
    assert summary.signed_std.isna().all()
    pooled = summary.iloc[0]
    assert pooled.nan_relative_count == 1
    assert pooled.signed_mean == -offer
    assert np.isnan(pooled.median_relative_shortfall)


def test_shortfall_summary_validates_series_of_never_acceptors(shortfall_rows):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    sf.loc[~sf.accepted, "series_id"] = np.nan
    with pytest.raises(ValueError, match="series_id: 1 rows have invalid values"):
        summarize_shortfalls(sf)


@pytest.mark.parametrize("has_acceptance", [True, False])
def test_shortfalls_reject_show_assigned_to_conflicting_series(shortfall_rows, has_acceptance):
    from src.evaluation.human_decisions import accepted_offer_shortfalls

    rows = shortfall_rows.copy()
    rows.loc[1, "series_id"] = 2.
    if not has_acceptance:
        rows["decision"] = 0
    with pytest.raises(ValueError, match="series_id: 2 rows have conflicting series within show_id"):
        accepted_offer_shortfalls(rows)


@pytest.mark.parametrize("column, value, message", [
    ("bank_offer", -1., "nonnegative"),
    ("board_ev", -1., "nonnegative"),
    ("bank_offer", np.inf, "invalid values"),
    ("board_ev", np.nan, "invalid values"),
    ("signed_shortfall", 100., "shortfall arithmetic"),
    ("positive_shortfall", 100., "shortfall arithmetic"),
    ("relative_shortfall", 100., "shortfall arithmetic"),
    ("relative_shortfall", np.nan, "incorrect undefined values"),
])
def test_shortfall_summary_rejects_corrupt_arithmetic(shortfall_rows, column, value, message):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    sf.loc[0, column] = value
    with pytest.raises(ValueError, match=rf"{column}: 1 rows.*{message}"):
        summarize_shortfalls(sf)


def test_shortfall_summary_rejects_defined_relative_at_zero_ev(shortfall_rows):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    sf.loc[sf.board_ev.eq(0), "relative_shortfall"] = 0.
    with pytest.raises(ValueError, match="relative_shortfall: 1 rows.*incorrect undefined values"):
        summarize_shortfalls(sf)


@pytest.mark.parametrize("show_id", [1, 2, 3])
def test_shortfall_summary_rejects_below_ev_flag_for_negative_or_tied_gap(shortfall_rows, show_id):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    sf.loc[sf.show_id.eq(show_id), "below_ev"] = True
    with pytest.raises(ValueError, match="below_ev: 1 rows mark nonpositive shortfalls"):
        summarize_shortfalls(sf)


@pytest.mark.parametrize("after_deal", [False, True])
def test_show_series_conflict_is_checked_before_first_deal_boundary(shortfall_rows, after_deal):
    from src.evaluation.human_decisions import accepted_offer_shortfalls

    rows = shortfall_rows.iloc[[0, 0, 1]].assign(
        round=[1, 2, 3], decision=[0, 1, 0] if after_deal else [0, 0, 1],
        series_id=[3., 3., 2.] if after_deal else [3., 2., 3.],
    )
    with pytest.raises(ValueError, match="series_id: 3 rows have conflicting series within show_id"):
        accepted_offer_shortfalls(rows)


@pytest.mark.parametrize("position", [0, 1])
def test_missing_series_in_one_show_row_always_raises(shortfall_rows, position):
    from src.evaluation.human_decisions import accepted_offer_shortfalls

    rows = shortfall_rows.iloc[:2].copy()
    rows.iloc[position, rows.columns.get_loc("series_id")] = np.nan
    with pytest.raises(ValueError, match="series_id: 1 rows have nonfinite or missing values"):
        accepted_offer_shortfalls(rows)


@pytest.mark.parametrize("difference, raises", [(.25, False), (.5, False), (.75, True)])
def test_summary_recomputes_ev_minus_offer_with_configured_absolute_tolerance(shortfall_rows, difference, raises):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    sf.loc[sf.show_id.eq(5), "signed_shortfall"] += difference
    if raises:
        with pytest.raises(ValueError, match="signed_shortfall: 1 rows.*shortfall arithmetic"):
            summarize_shortfalls(sf, tol=.5)
    else:
        assert summarize_shortfalls(sf, tol=.5).iloc[0]["n"] == 4


@pytest.mark.parametrize("column", ["signed_shortfall", "positive_shortfall", "relative_shortfall"])
def test_accepted_positive_ev_cannot_have_missing_shortfalls(shortfall_rows, column):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    sf.loc[sf.show_id.eq(5), column] = np.nan
    with pytest.raises(ValueError, match=rf"{column}: 1 rows"):
        summarize_shortfalls(sf)


def test_count_identity_survives_omitted_empty_groups(shortfall_rows):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    sf.loc[~sf.accepted, "series_id"] = 99.
    summary = summarize_shortfalls(sf)
    for sample in ("all", "excluding_flagged"):
        part = summary.loc[summary["sample"].eq(sample)]
        pooled = part.loc[part.group_by.eq("all")].iloc[0]
        eligible = sf if sample == "all" else sf.loc[~sf.offer_above_board_max.fillna(False)]
        assert pooled["n"] + pooled["never_accepting_shows"] == len(eligible)
        assert part.loc[part.group_by.eq("series") & part.group.eq(99.)].empty
        assert part.loc[part.group_by.eq("series"), "n"].sum() == pooled["n"]
        assert part.loc[part.group_by.eq("round"), "n"].sum() == pooled["n"]
    missing = summary.loc[summary["sample"].eq("excluding_flagged") & summary.group_by.eq("round") & summary.group.eq(3.)]
    assert missing.empty
    assert missing.columns.tolist() == summary.columns.tolist()


@pytest.mark.parametrize("invalid", [False, True])
def test_flagged_sample_is_filtered_only_after_validation(shortfall_rows, invalid):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    sf = accepted_offer_shortfalls(shortfall_rows)
    if invalid:
        sf.loc[sf.offer_above_board_max.fillna(False), "signed_shortfall"] = 100.
        with pytest.raises(ValueError, match="signed_shortfall: 1 rows.*shortfall arithmetic"):
            summarize_shortfalls(sf)
    else:
        pooled = summarize_shortfalls(sf).query('group_by == "all"')
        assert pooled["n"].tolist() == [4, 3]


def test_summary_validates_once_and_aggregation_can_reuse_validated_shows(shortfall_rows, monkeypatch):
    from src.evaluation import human_decisions as module

    sf = module.accepted_offer_shortfalls(shortfall_rows)
    calls = []
    original = module._validate_shortfalls

    def track(frame, tol=module.TOL):
        calls.append(len(frame))
        return original(frame, tol=tol)

    monkeypatch.setattr(module, "_validate_shortfalls", track)
    expected = module.summarize_shortfalls(sf)
    for _ in range(2):
        pd.testing.assert_frame_equal(module._summarize_shortfalls_validated(sf), expected)
    assert calls == [5]


@pytest.mark.parametrize("tol", [-1., np.nan, True])
def test_summary_rejects_invalid_tolerance(shortfall_rows, tol):
    from src.evaluation.human_decisions import accepted_offer_shortfalls, summarize_shortfalls

    with pytest.raises(ValueError, match="tol"):
        summarize_shortfalls(accepted_offer_shortfalls(shortfall_rows), tol=tol)
