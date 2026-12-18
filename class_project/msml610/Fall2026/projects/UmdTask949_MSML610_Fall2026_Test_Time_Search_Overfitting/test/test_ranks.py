import numpy as np
from tailcofool.metrics import ranks


def test_percentiles_average_ranks_and_nan():
    S = np.array([[3.0, 1.0, 2.0, 2.0, np.nan]])
    u = ranks.percentiles(S)
    # ranks among 4 finite: 1->1, 2,2 -> 2.5, 3 -> 4 ; divided by 5
    np.testing.assert_allclose(u[0], [4 / 5, 1 / 5, 2.5 / 5, 2.5 / 5, np.nan])


def test_wrong_only_percentiles_exclude_correct():
    S = np.array([[0.1, 0.9, 0.5, 0.7]])
    correct = np.array([[False, True, False, False]])
    u = ranks.wrong_only_percentiles(S, correct)
    np.testing.assert_allclose(u[0], [1 / 4, np.nan, 2 / 4, 3 / 4])


def test_3d_layout():
    rng = np.random.default_rng(0)
    S = rng.standard_normal((5, 10, 3))
    u = ranks.percentiles(S)
    assert u.shape == S.shape
    assert np.all((u > 0) & (u < 1))
    # each verifier column is a permutation of k/11
    for p in range(5):
        for k in range(3):
            np.testing.assert_allclose(
                np.sort(u[p, :, k]), np.arange(1, 11) / 11
            )


def test_helpers():
    correct = np.array([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]], bool)
    np.testing.assert_array_equal(ranks.n_wrong(correct), [2, 0, 4])
    np.testing.assert_array_equal(
        ranks.informative(correct), [True, False, False]
    )
    S = np.array([[1.0, 1.0, 0.5, np.nan]])
    assert ranks.top_tie_size(S)[0] == 2
    assert ranks.n_unique(S)[0] == 2
    assert abs(ranks.max_resolvable_q(19) - 0.95) < 1e-12
