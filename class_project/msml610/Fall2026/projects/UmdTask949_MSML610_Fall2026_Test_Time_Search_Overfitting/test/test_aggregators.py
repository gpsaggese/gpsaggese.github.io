import numpy as np
from tailcofool import aggregators as agg


def test_shapes_and_ranges():
    rng = np.random.default_rng(0)
    P, M, K = 12, 20, 4
    c = rng.random((P, M)) < 0.4
    S = c[..., None] * np.array([0.5, 1.0, 1.5, 2.0]) + rng.standard_normal(
        (P, M, K)
    )
    S[0, 0, 0] = np.nan
    for name, fn in agg.AGGREGATORS.items():
        out = fn(S)
        assert out.shape == (P, M), name
        assert np.isfinite(out).all(), name
    assert np.all((agg.rank_mean(S) > 0) & (agg.rank_mean(S) < 1))
    assert np.all((agg.minmax_mean(S) >= -1) & (agg.minmax_mean(S) <= 1))
    calib = np.arange(P) < 8
    for out in [
        agg.logreg(S, c, calib),
        agg.naive_bayes(S, c, calib),
        agg.cov_weighted_mean(S, calib),
    ]:
        assert out.shape == (P, M) and np.isfinite(out).all()
    k = agg.best_single(S, c, 4, calib)
    assert k == K - 1  # the verifier with the largest separation


def test_rank_mean_is_scale_invariant():
    rng = np.random.default_rng(1)
    S = rng.standard_normal((5, 30, 3))
    S2 = S * np.array([1.0, 100.0, 0.01]) + np.array([0.0, 5.0, -3.0])
    np.testing.assert_allclose(agg.rank_mean(S), agg.rank_mean(S2))
    assert not np.allclose(agg.raw_mean(S), agg.raw_mean(S2))
