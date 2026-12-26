"""Controls at realistic sample sizes.

Floor: two independent uniforms per problem must read lift_ind = 1 and matched excess 0 at every q,
including problems with very few wrong answers, where the nominal lift lambda / (1 - q) is biased
downward by rank discreteness (the marginal tail rate is (m - floor(q (m + 1))) / m, not 1 - q) and
the pooled-margin Gaussian benchmark (`excess_eff`) is biased by heterogeneity in m. Ceiling: a
verifier against a jittered copy of itself. Near-duplicate: between floor and ceiling.
"""

import numpy as np
from tailcofool.metrics import cofool, ranks


def mixed_m_pools(rng, P=6000, M=100, lo=3, hi=30):
    """Correctness matrices whose problems have lo..hi wrong answers (the 70B-generator regime)."""
    m = rng.integers(lo, hi + 1, size=P)
    c = np.ones((P, M), bool)
    for i in range(P):
        c[i, rng.choice(M, size=m[i], replace=False)] = False
    return c


def test_marginal_tail_rate_formula():
    # m = 4 wrong answers: percentiles 1/5 .. 4/5; none exceeds 0.9, one exceeds 0.75, two exceed 0.5
    np.testing.assert_allclose(cofool.marginal_tail_rate(4, 0.9), 0.0)
    np.testing.assert_allclose(cofool.marginal_tail_rate(4, 0.75), 1 / 4)
    np.testing.assert_allclose(cofool.marginal_tail_rate(4, 0.5), 2 / 4)
    np.testing.assert_allclose(
        cofool.marginal_tail_rate(19, 0.95), 0.0
    )  # 19/20 is not > 0.95
    np.testing.assert_allclose(cofool.marginal_tail_rate(20, 0.95), 1 / 20)
    assert (
        abs(cofool.marginal_tail_rate(10000, 0.9) - 0.1) < 1e-3
    )  # large m: approaches 1 - q
    # matches the realized rate of average-rank percentiles on tie-free problems
    rng = np.random.default_rng(0)
    for m in [3, 7, 12, 19, 20, 40]:
        u = ranks.percentiles(rng.standard_normal((1, m)))[0]
        for q in [0.5, 0.75, 0.9, 0.95]:
            assert (
                abs(np.mean(u > q) - cofool.marginal_tail_rate(m, q)) < 1e-12
            ), (m, q)


def test_independence_expectation_matches_permutation_average():
    """E[joint] under independence equals n_k n_l / m: check by averaging over random relabelings."""
    rng = np.random.default_rng(1)
    m, q = 9, 0.75
    u_k = ranks.percentiles(rng.standard_normal((1, m)))[0]
    u_l = ranks.percentiles(rng.standard_normal((1, m)))[0]
    joint = [
        np.sum((u_k > q) & (rng.permutation(u_l) > q)) for _ in range(20000)
    ]
    expect = np.sum(u_k > q) * np.sum(u_l > q) / m
    assert abs(np.mean(joint) - expect) < 0.03
    tail = np.array(
        [[[np.sum(u_k > q)], [np.sum(u_l > q)]]], float
    )  # (P=1, K=2, Q=1)
    ind = cofool.independence_expectation(tail, np.full((1, 2, 2), m, float))
    assert abs(ind[0, 0, 1, 0] - expect) < 1e-12


def test_matched_benchmark_reduces_to_independence_at_rho_zero_and_to_tail_at_rho_one():
    rng = np.random.default_rng(2)
    P = 400
    m = rng.integers(3, 40, size=P)
    tail = np.minimum(
        rng.integers(0, 6, size=(P, 3, 2)), m[:, None, None]
    ).astype(float)  # (P, K=3, Q=2) counts <= m
    eg0 = cofool.gaussian_expected_joint_mc(tail, m, np.eye(3), n_rep=200, rng=3)
    ind = cofool.independence_expectation(
        tail, np.broadcast_to(m[:, None, None], (P, 3, 3)).astype(float)
    )
    off = ~np.eye(3, dtype=bool)
    np.testing.assert_allclose(
        eg0[:, off, :].sum(0), ind[:, off, :].sum(0), rtol=0.03
    )
    eg1 = cofool.gaussian_expected_joint_mc(
        tail, m, np.ones((3, 3)), n_rep=20, rng=4
    )
    # (almost) perfectly correlated: the overlap of the top n_k and top n_l sets is min(n_k, n_l),
    # up to the rare near-ties flipped by the residual noise sqrt(1 - 0.999999^2)
    want = np.minimum(tail[:, :, None, :], tail[:, None, :, :])
    assert np.mean(np.abs(eg1 - want)) < 0.05
    np.testing.assert_allclose(eg1.sum(0), want.sum(0), rtol=0.02)


def test_floor_mixed_m_exact_baselines_read_one_and_pooled_ones_do_not():
    rng = np.random.default_rng(5)
    c = mixed_m_pools(rng)
    P, M = c.shape
    S = rng.random((P, M, 2))  # two independent uniforms
    UW = ranks.wrong_only_percentiles(S, c)
    df = cofool.pair_atlas(
        UW,
        ["a", "b"],
        qs=(0.5, 0.75, 0.9, 0.95),
        n_boot=300,
        rng=6,
        n_rep=5,
        n_rep_matched=10,
    )
    row = df[(df.selector == "a") & (df.evaluator == "b")].set_index("q")
    # exact independence baseline: 1.0 at every q, interval covers 1
    assert np.all(np.abs(row["lift_ind"] - 1.0) < 0.1), row[["lift", "lift_ind"]]
    assert np.all((row["lift_ind_lo"] <= 1.0) & (1.0 <= row["lift_ind_hi"])), row
    # matched Gaussian benchmark: zero excess at every q
    assert np.all(np.abs(row["excess_matched"]) < 0.015), row[
        ["lam", "lam_gauss_matched", "excess_matched"]
    ]
    assert np.all(
        (row["excess_matched_lo"] <= 0.0) & (0.0 <= row["excess_matched_hi"])
    ), row
    # nominal lift is biased low by discreteness at high q (what the Oct-13 and Nov-8 pilots saw) ...
    assert row.loc[0.95, "lift"] < 0.9, row["lift"]
    assert row.loc[0.95, "lift_ind"] - row.loc[0.95, "lift"] > 0.08
    # ... and the pooled-margin Gaussian benchmark is biased by heterogeneity in m at high q
    assert row.loc[0.95, "excess_eff"] > 0.01, row[
        ["excess_eff", "excess_matched"]
    ]
    assert abs(row.loc[0.9, "rho_z"]) < 0.03


def test_ceiling_jittered_copy_and_near_duplicate_ordering():
    rng = np.random.default_rng(7)
    c = rng.random((600, 100)) < rng.uniform(0.1, 0.7, size=(600, 1))
    base = rng.standard_normal(c.shape) + 1.5 * c
    S = np.stack(
        [
            base,
            base + 0.05 * rng.standard_normal(c.shape),
            base + 0.7 * rng.standard_normal(c.shape),
            rng.standard_normal(c.shape) + 1.5 * c,
        ],
        axis=2,
    )
    UW = ranks.wrong_only_percentiles(S, c)
    df = cofool.pair_atlas(
        UW,
        ["v", "v_jitter", "v_near", "indep"],
        qs=(0.9,),
        n_boot=100,
        rng=8,
        discrete_benchmark=False,
        n_rep_matched=5,
    )
    g = df.set_index(["selector", "evaluator"])
    ceiling, near, floor = (
        g.loc[("v", "v_jitter"), "lift_ind"],
        g.loc[("v", "v_near"), "lift_ind"],
        g.loc[("v", "indep"), "lift_ind"],
    )
    assert ceiling > 8.0, (
        ceiling
    )  # a jittered copy shares almost the whole tail (max possible ~ 1 / (1 - q) = 10)
    assert ceiling > near > floor
    assert abs(floor - 1.0) < 0.1, floor
    # the jittered copy is Gaussian-dependent, so the matched benchmark explains it: small excess
    assert abs(g.loc[("v", "v_near"), "excess_matched"]) < 0.05
