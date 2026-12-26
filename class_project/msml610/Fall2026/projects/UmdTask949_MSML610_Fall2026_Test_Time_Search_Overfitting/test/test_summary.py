"""The summary tables only select and reshape rows of the experiment outputs."""

import pandas as pd
from tailcofool.experiments import summary


def test_h2_table_range_ignores_the_full_sample():
    sens = pd.DataFrame(
        {
            "q": [0.9] * 3,
            "contrast": ["same lineage"] * 3,
            "omitted": ["none", "A", "B"],
            "n_pairs": [10, 8, 6],
            "n_files": [8, 8, 8],
            "mean_lift": [5.0, 4.0, 6.5],
            "mean_excess": [0.04, 0.03, 0.05],
            "mean_excess_cal": [0.03, 0.02, 0.04],
        }
    )
    out = summary.h2_table(sens)
    assert len(out) == 1
    row = out.iloc[0]
    assert (row.n_pairs, row.mean_lift) == (10, 5.0)
    assert (row.mean_excess, row.mean_excess_cal) == (0.04, 0.03)
    assert (row.lift_min, row.lift_max) == (4.0, 6.5)


def test_heldout_table_counts_wins_over_directions():
    held = pd.DataFrame(
        {
            "file": ["f"] * 4,
            "reference": ["calibration"] * 4,
            "split": [0, 0, 1, 1],
            "direction": [0, 1, 0, 1],
            "eligible": [400, 410, 420, 430],
            "rho_joint": [-0.6, -0.5, -0.7, -0.4],
            "rho_pair": [-0.5] * 4,
            "rho_global": [-0.4] * 4,
            "delta": [0.2, 0.1, 0.3, 0.0],
            "joint_win": [1, 1, 1, 0],
            "pair_win": [1, 0, 1, 0],
        }
    )
    out = summary.heldout_table(held, seed=1)
    row = out.iloc[0]
    assert (row.seed, row.joint_wins, row.pair_wins, row.comparisons) == (
        1,
        3,
        2,
        4,
    )
    assert abs(row.delta - 0.15) < 1e-12


def test_h1_table_keeps_one_direction_per_listed_pair():
    atlas = pd.DataFrame(
        {
            "file": ["f"] * 4,
            "selector": ["A", "B", "A", "C"],
            "evaluator": ["B", "A", "B", "A"],
            "q": [0.9, 0.9, 0.5, 0.9],
            "n_tail": 100.0,
            "lam": 0.5,
            "lift_ind": 5.0,
            "lift_ind_lo": 4.0,
            "lift_ind_hi": 6.0,
            "rho_z": 0.7,
            "lam_gauss_matched": 0.4,
            "excess_matched": 0.1,
            "excess_matched_lo": 0.05,
            "excess_matched_hi": 0.15,
            "lam_gauss_cal": 0.42,
            "excess_cal": 0.08,
            "excess_cal_lo": 0.03,
            "excess_cal_hi": 0.13,
            "reliable": True,
        }
    )
    pairs = pd.DataFrame(
        {"a": ["A", "A"], "b": ["B", "B"], "kind": ["orm-orm"] * 2}
    )
    out = summary.h1_table(atlas, pairs)
    assert out[["a", "b", "q", "kind"]].values.tolist() == [
        ["A", "B", 0.9, "orm-orm"]
    ]
    assert out[["excess_matched", "excess_cal"]].values.tolist() == [[0.1, 0.08]]
