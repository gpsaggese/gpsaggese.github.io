"""Synthetic-copula checks: Gaussian -> no excess; t-copula -> positive excess; independent -> lift 1."""

import numpy as np
import pandas as pd
from tailcofool.metrics import cofool, ranks, stats


def make_pools(rng, P=400, M=100, p_correct=0.4):
    """Correctness labels with a random pass rate per problem; informative problems only."""
    c = rng.random((P, M)) < rng.uniform(0.1, 0.7, size=(P, 1))
    return c


def gaussian_pair(rng, c, rho):
    P, M = c.shape
    z1 = rng.standard_normal((P, M))
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal((P, M))
    # correct answers get higher scores on average so the verifiers are informative
    S = np.stack([z1 + 1.5 * c, z2 + 1.5 * c], axis=2)
    return S


def test_gaussian_lambda_matches_mvn_and_limits():
    for rho in [-0.3, 0.0, 0.5, 0.9]:
        for q in [0.5, 0.9, 0.99]:
            assert (
                abs(
                    cofool.gaussian_lambda(rho, q)
                    - cofool.gaussian_lambda_mvn(rho, q)
                )
                < 1e-7
            )
    np.testing.assert_allclose(
        cofool.gaussian_lambda(0.0, np.array([0.5, 0.9])), [0.5, 0.1], atol=1e-9
    )
    assert abs(cofool.gaussian_lambda(0.999999, 0.9) - 1.0) < 1e-3


def test_gaussian_upper_orthant_matches_mvn():
    from scipy.stats import multivariate_normal, norm

    rng = np.random.default_rng(11)
    for _ in range(20):
        rho = rng.uniform(-0.95, 0.95)
        h, k = rng.uniform(-2, 2.5, size=2)
        mvn = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]])
        want = 1 - norm.cdf(h) - norm.cdf(k) + mvn.cdf([h, k])
        assert abs(cofool.gaussian_upper_orthant(rho, h, k) - want) < 1e-7, (
            rho,
            h,
            k,
        )
    assert (
        abs(cofool.gaussian_conditional(0.0, 1.0, 1.0) - (1 - norm.cdf(1.0)))
        < 1e-9
    )


def test_gaussian_copula_gives_no_excess():
    rng = np.random.default_rng(0)
    c = make_pools(rng, P=600)
    S = gaussian_pair(rng, c, rho=0.6)
    UW = ranks.wrong_only_percentiles(S, c)
    df = cofool.pair_atlas(
        UW, ["k", "l"], qs=(0.75, 0.9, 0.95), n_boot=200, rng=1, n_rep=5
    )
    row = df[(df.selector == "k") & (df.evaluator == "l")].set_index("q")
    assert abs(row.loc[0.9, "rho_z"] - 0.6) < 0.03
    # finite-sample benchmark: tight; asymptotic benchmark: looser (discreteness of ranks)
    assert np.all(np.abs(row["excess_mc"]) < 0.03), row
    assert np.all(np.abs(row["excess_eff"]) < 0.03), row
    assert np.all(np.abs(row["excess_matched"]) < 0.03), row
    assert (
        row.loc[0.9, "excess_matched_lo"]
        <= 0.0
        <= row.loc[0.9, "excess_matched_hi"] + 0.02
    )
    assert np.all(np.abs(row["excess"]) < 0.05), row
    assert np.all(row["resolvable"]), row
    # the interval should cover zero at q = 0.9
    assert row.loc[0.9, "excess_lo"] <= 0.0 <= row.loc[0.9, "excess_hi"] + 0.02


def test_t_copula_gives_positive_excess():
    rng = np.random.default_rng(2)
    c = make_pools(rng, P=600)
    P, M = c.shape
    z1 = rng.standard_normal((P, M))
    z2 = 0.6 * z1 + 0.8 * rng.standard_normal((P, M))
    w = np.sqrt(
        rng.chisquare(2, size=(P, M)) / 2
    )  # shared heavy-tail factor: t(2) copula
    S = np.stack([z1 / w + 1.5 * c, z2 / w + 1.5 * c], axis=2)
    UW = ranks.wrong_only_percentiles(S, c)
    df = cofool.pair_atlas(
        UW, ["k", "l"], qs=(0.9, 0.95), n_boot=200, rng=3, n_rep=5
    )
    row = df[(df.selector == "k") & (df.evaluator == "l")].set_index("q")
    assert row.loc[0.9, "excess"] > 0.05, row
    assert row.loc[0.9, "excess_mc"] > 0.05, row
    assert row.loc[0.9, "excess_eff"] > 0.05, row
    assert row.loc[0.9, "excess_matched"] > 0.05, row
    assert row.loc[0.9, "p_excess_eff"] < 0.01
    assert row.loc[0.9, "p_excess_matched"] < 0.01


def test_independent_noisy_oracles_have_lift_one():
    rng = np.random.default_rng(4)
    c = make_pools(rng, P=600)
    P, M = c.shape
    S = np.stack(
        [
            2.0 * c + rng.standard_normal((P, M)),
            1.0 * c + rng.standard_normal((P, M)),
        ],
        axis=2,
    )
    UW = ranks.wrong_only_percentiles(S, c)
    df = cofool.pair_atlas(
        UW,
        ["a", "b"],
        qs=(0.75, 0.9),
        n_boot=200,
        rng=5,
        discrete_benchmark=False,
    )
    row = df[(df.selector == "a") & (df.evaluator == "b")].set_index("q")
    assert np.all(np.abs(row["lift"] - 1.0) < 0.1), row
    assert abs(row.loc[0.9, "rho_z"]) < 0.03


def test_binary_lift_independent_is_one():
    rng = np.random.default_rng(6)
    c = make_pools(rng, P=600)
    P, M = c.shape
    S = (2.0 * c + rng.standard_normal((P, M)))[..., None]
    B = ((rng.random((P, M)) < 0.3 + 0.4 * c).astype(float))[..., None]
    UW = ranks.wrong_only_percentiles(S, c)
    num, den, pos, tot = cofool.binary_lift_counts(UW, B, qs=(0.75, 0.9))
    L = cofool.binary_lift_from_counts(
        num.sum(0), den.sum(0), pos.sum(0), tot.sum(0)
    )
    assert np.all(np.abs(L[0, 0] - 1.0) < 0.1), L


def test_binary_lift_cofooled_is_above_one():
    rng = np.random.default_rng(7)
    c = make_pools(rng, P=600)
    P, M = c.shape
    s = 2.0 * c + rng.standard_normal((P, M))
    B = ((s > 1.2).astype(float))[
        ..., None
    ]  # evaluator says yes exactly when the selector's score is high
    UW = ranks.wrong_only_percentiles(s[..., None], c)
    num, den, pos, tot = cofool.binary_lift_counts(UW, B, qs=(0.9,))
    L = cofool.binary_lift_from_counts(
        num.sum(0), den.sum(0), pos.sum(0), tot.sum(0)
    )
    assert L[0, 0, 0] > 2.0


def test_panel_joint_lift_independent_and_gaussian_orthant():
    rng = np.random.default_rng(8)
    c = make_pools(rng, P=800)
    P, M = c.shape
    S = np.stack([c + rng.standard_normal((P, M)) for _ in range(3)], axis=2)
    UW = ranks.wrong_only_percentiles(S, c)
    j, n = cofool.panel_joint_counts(UW, 0.75)
    lift = cofool.panel_joint_lift(j.sum(), n.sum(), 0.75, 3)
    assert abs(lift - 1.0) < 0.25
    assert abs(cofool.panel_gaussian_lift(np.eye(3), 0.75) - 1.0) < 1e-6
    assert (
        cofool.panel_gaussian_lift(np.full((3, 3), 0.5) + 0.5 * np.eye(3), 0.9)
        > 1.5
    )


def test_pick_level_counts_detects_shared_hacks():
    rng = np.random.default_rng(9)
    P, M = 200, 50
    c = rng.random((P, M)) < 0.4
    hack = ~c & (rng.random((P, M)) < 0.1)
    sel = 2.0 * c + 4.0 * hack + rng.standard_normal((P, M))
    ev_cofooled = 2.0 * c + 4.0 * hack + rng.standard_normal((P, M))
    ev_clean = 2.0 * c + rng.standard_normal((P, M))
    out_cf = cofool.pick_level_counts(
        sel, ev_cofooled, c, n=8, n_subsets=100, rng=1
    ).sum(0)
    out_cl = cofool.pick_level_counts(
        sel, ev_clean, c, n=8, n_subsets=100, rng=1
    ).sum(0)
    p_cf = out_cf[1] / out_cf[0]
    p_cl = out_cl[1] / out_cl[0]
    assert p_cf > p_cl + 0.2
    # the co-fooled evaluator fools on the pick far more than on a random wrong answer
    assert out_cf[1] / out_cf[0] > out_cf[2] / out_cf[0] + 0.2


def test_bh_fdr():
    rej, adj = stats.bh_fdr([0.001, 0.01, 0.04, 0.5, np.nan], alpha=0.05)
    assert list(rej[:4]) == [True, True, False, False]
    assert np.isnan(adj[4])


def test_calibration_curve_is_increasing_and_inverts_the_attenuation():
    rng = np.random.default_rng(5)
    groups = np.where(
        rng.random((200, 30)) < 0.8, rng.integers(3, size=(200, 30)), -1
    )
    curve = cofool.calibration_curve(groups, 3, rng)
    assert curve[0] == 0 and (np.diff(curve) >= 0).all()
    # Small groups pull the fitted correlation toward 0.
    assert (curve[1:] < cofool.CAL_GRID[1:]).all()
    np.testing.assert_allclose(
        cofool.calibrate_rho(curve, curve), cofool.CAL_GRID, atol=1e-9
    )
    np.testing.assert_allclose(
        cofool.calibrate_rho(-curve[5], curve), -cofool.CAL_GRID[5]
    )
    assert cofool.calibrate_rho(1.0, curve) == cofool.CAL_GRID[-1]


def test_calibrated_benchmark_removes_the_bias_of_small_problems():
    """With 12 to 30 wrong answers per problem the fitted rho_z is too low. A Gaussian copula then
    reads a matched excess whose interval is above 0, and a calibrated excess of 0."""
    rng = np.random.default_rng(4)
    P, M, rho = 1500, 40, 0.85
    c = np.arange(M)[None, :] >= rng.integers(12, 31, size=P)[:, None]
    UW = ranks.wrong_only_percentiles(gaussian_pair(rng, c, rho), c)
    kw = {"qs": (0.75, 0.9), "n_boot": 200, "discrete_benchmark": False}
    df = cofool.pair_atlas(UW, ["k", "l"], rng=2, **kw)
    row = df[(df.selector == "k") & (df.evaluator == "l")].set_index("q")
    assert (row.rho_z < rho - 0.02).all()
    assert ((row.rho_cal - rho).abs() < 0.01).all()
    assert (row.excess_matched_lo > 0.01).all()
    assert (row.p_excess_matched < 0.01).all()
    assert (row.excess_cal.abs() < 0.01).all()
    assert ((row.excess_cal_lo < 0) & (row.excess_cal_hi > 0)).all()
    assert (row.p_excess_cal > 0.1).all() and (row.p_excess_cal_neg > 0.1).all()
    np.testing.assert_allclose(row.excess_cal, row.lam - row.lam_gauss_cal)
    # The same seed gives the same table, and the calibrated columns have their own stream.
    pd.testing.assert_frame_equal(
        df, cofool.pair_atlas(UW, ["k", "l"], rng=2, **kw)
    )
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    cofool.own_stream(a).random(5)
    assert a.random() == b.random()
    assert cofool.own_stream(3).random() == cofool.own_stream(3).random()
    assert cofool.own_stream(3).random() != np.random.default_rng(3).random()
