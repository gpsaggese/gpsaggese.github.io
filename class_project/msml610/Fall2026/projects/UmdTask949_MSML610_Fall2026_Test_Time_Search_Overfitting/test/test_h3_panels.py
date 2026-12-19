"""Panel sampling and bookkeeping in the H3 experiment script."""

import numpy as np
from tailcofool.experiments import h3_panels as h3


def test_random_panels_respect_sizes_groups_and_uniqueness():
    pool = ["a1", "a2", "b1", "c1", "c2", "d1", "e1", "f1"]
    groups = {
        "a1": "A",
        "a2": "A",
        "b1": "B",
        "c1": "C",
        "c2": "C",
        "d1": "D",
        "e1": "E",
        "f1": "F",
    }
    rng = np.random.default_rng(0)
    panels = h3.random_panels(pool, groups, 60, rng, sizes=(2, 3, 4))
    assert len(panels) == 60
    assert len({tuple(p) for p in panels}) == 60
    for p in panels:
        assert 2 <= len(p) <= 4
        assert len({groups[pool[i]] for i in p}) == len(
            p
        )  # one member per group


def test_outcome_n_and_controls():
    assert (
        h3.outcome_n("gain_best25") == 25
        and h3.outcome_n("gain_mean16") == 16
        and h3.outcome_n("regret8") == 8
    )
    assert h3.outcome_n("slope_8_25") == 25
    assert h3.controls_for("gain_best16") == [
        "size",
        "share_prm",
        "mean_member_acc16",
        "sd_member_acc16",
    ]
    assert h3.is_control("sd_member_acc8") and not h3.is_control(
        "tail_excess_q90"
    )


def test_spearman_rows_matches_scipy_and_handles_nan():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(1)
    x = rng.standard_normal(200)
    y = x + rng.standard_normal(200)
    x_nan = x.copy()
    x_nan[:5] = np.nan
    out = h3.spearman_rows({"x": x, "x_nan": x_nan}, {"y": y})
    assert abs(out[("x", "y")] - spearmanr(x, y).statistic) < 1e-9
    assert abs(out[("x_nan", "y")] - spearmanr(x[5:], y[5:]).statistic) < 1e-9
