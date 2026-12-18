"""Panel-level helpers: independence expectation, shared Gaussian top sets, joint counts."""

import numpy as np
from tailcofool.metrics import cofool, ranks


def test_panel_independence_expectation_matches_permutations():
    rng = np.random.default_rng(0)
    m, q = 12, 0.5
    U = ranks.percentiles(rng.standard_normal((1, m, 3)))[0]  # (m, 3)
    T = U > q
    tail = T.sum(axis=0)[None, :, None].astype(float)  # (P=1, K=3, Q=1)
    expect = cofool.panel_independence_expectation(
        tail, np.array([m]), [0, 1, 2]
    )[0, 0]
    joint = []
    for _ in range(20000):
        A = T[:, 0] & T[rng.permutation(m), 1] & T[rng.permutation(m), 2]
        joint.append(A.sum())
    assert abs(np.mean(joint) - expect) < 0.03
    assert abs(expect - m * np.prod(tail[0, :, 0] / m)) < 1e-12


def test_gaussian_top_sets_independent_reduce_to_independence_and_pairs_match_pairwise_mc():
    rng = np.random.default_rng(1)
    P = 300
    m = rng.integers(5, 40, size=P)
    tail = np.minimum(
        rng.integers(1, 6, size=(P, 3, 2)), m[:, None, None]
    ).astype(float)
    T = cofool.gaussian_top_sets_mc(tail, m, np.eye(3), n_rep=100, rng=2)
    assert T.shape == (3, P, m.max(), 100, 2)
    # each verifier's set has exactly tail[p, k, q] members
    np.testing.assert_array_equal(
        T.sum(axis=2)[:, :, 0, :], np.moveaxis(tail, 1, 0)
    )
    G = cofool.panel_joint_counts_from_sets(T, [0, 1, 2])
    I = cofool.panel_independence_expectation(tail, m, [0, 1, 2])
    np.testing.assert_allclose(G.sum(0), I.sum(0), rtol=0.05)
    # pairwise product matches the pairwise matched benchmark
    G01 = cofool.panel_joint_counts_from_sets(T, [0, 1])
    eg = cofool.gaussian_expected_joint_mc(tail, m, np.eye(3), n_rep=100, rng=3)
    np.testing.assert_allclose(G01.sum(0), eg[:, 0, 1, :].sum(0), rtol=0.05)


def test_gaussian_top_sets_correlated_exceed_independence():
    rng = np.random.default_rng(4)
    P = 300
    m = rng.integers(10, 40, size=P)
    tail = np.minimum(np.full((P, 3, 1), 3), m[:, None, None]).astype(float)
    R = np.full((3, 3), 0.8) + 0.2 * np.eye(3)
    T = cofool.gaussian_top_sets_mc(tail, m, R, n_rep=50, rng=5)
    G = cofool.panel_joint_counts_from_sets(T, [0, 1, 2]).sum()
    I = cofool.panel_independence_expectation(tail, m, [0, 1, 2]).sum()
    assert G > 3 * I


def test_nearest_correlation_repairs_indefinite_matrix():
    R = np.array(
        [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]
    )  # not PSD
    R2 = cofool.nearest_correlation(R)
    assert np.all(np.linalg.eigvalsh(R2) > 0)
    np.testing.assert_allclose(np.diag(R2), 1.0)
    np.linalg.cholesky(R2)
