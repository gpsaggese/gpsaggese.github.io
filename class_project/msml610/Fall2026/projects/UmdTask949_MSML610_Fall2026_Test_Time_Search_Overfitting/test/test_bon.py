"""Exact best-of-N estimator against brute-force enumeration, ties included."""

from itertools import combinations

import numpy as np
import pytest
from tailcofool.metrics import bon


@pytest.mark.parametrize("seed", range(5))
def test_matches_brute_force_with_ties(seed):
    rng = np.random.default_rng(seed)
    M = 8
    sel = rng.integers(0, 4, size=M).astype(float)  # many ties
    x = rng.standard_normal(M)
    ns = [1, 2, 3, 4, 8]
    got = bon.bon_curve(sel, x, ns)
    want = [bon.brute_force_bon(sel, x, n) for n in ns]
    np.testing.assert_allclose(got, want, atol=1e-10)


def test_vectorized_over_problems_and_evaluators():
    rng = np.random.default_rng(1)
    P, M, E = 6, 7, 3
    sel = rng.integers(0, 5, size=(P, M)).astype(float)
    X = rng.standard_normal((P, M, E))
    ns = [1, 2, 3]
    got = bon.bon_curve(sel, X, ns)
    assert got.shape == (P, len(ns), E)
    for p in range(P):
        for i, n in enumerate(ns):
            for e in range(E):
                assert (
                    abs(
                        got[p, i, e] - bon.brute_force_bon(sel[p], X[p, :, e], n)
                    )
                    < 1e-10
                )


def test_n_equals_one_is_plain_mean_and_n_equals_m_is_argmax():
    rng = np.random.default_rng(2)
    M = 9
    sel = rng.standard_normal(M)
    x = rng.standard_normal(M)
    out = bon.bon_curve(sel, x, [1, M])
    assert abs(out[0] - x.mean()) < 1e-12
    assert abs(out[1] - x[np.argmax(sel)]) < 1e-12


def test_nan_selector_never_wins_unless_all_drawn_are_nan():
    sel = np.array([np.nan, 1.0, 2.0, np.nan])
    x = np.array([100.0, 0.0, 1.0, 100.0])
    out = bon.bon_curve(sel, x, [1, 2, 4])
    # n=1: plain mean; n=4: the finite max wins; n=2: both NaN drawn with prob 1/6 -> x=100
    assert abs(out[0] - x.mean()) < 1e-12
    assert abs(out[2] - 1.0) < 1e-12
    assert abs(out[1] - bon.brute_force_bon(sel, x, 2)) < 1e-12


def test_matches_handoff_bon_eval():
    """Regression against the verified estimator carried over from nstar_from_disagreement.py."""
    from sims.nstar_from_disagreement import bon_eval

    rng = np.random.default_rng(3)
    M = 64
    sel = np.round(rng.standard_normal(M), 1)
    ev = rng.standard_normal((M, 3))
    ns = [1, 2, 4, 8, 16]
    np.testing.assert_allclose(
        bon.bon_curve(sel, ev, ns), bon_eval(sel, ev, ns), atol=1e-10
    )


def test_pass_at_n_matches_enumeration():
    rng = np.random.default_rng(4)
    c = rng.random(10) < 0.3
    for n in [1, 2, 3, 5, 10]:
        want = np.mean([any(c[list(s)]) for s in combinations(range(10), n)])
        assert abs(bon.pass_at_n(c, [n])[0, 0] - want) < 1e-12


def test_pass_at_n_exact_formula():
    c = np.array([[1, 0, 0, 0, 0, 0]], bool)
    out = bon.pass_at_n(c, [1, 2, 3, 6])
    np.testing.assert_allclose(out[0], [1 / 6, 2 / 6, 3 / 6, 1.0])


def test_mc_picks_converge_to_exact_with_ties():
    rng = np.random.default_rng(5)
    M, n = 20, 4
    sel = rng.integers(0, 3, size=M).astype(float)
    x = rng.standard_normal(M)
    exact = bon.bon_curve(sel, x, [n])[0]
    subs = bon.random_subsets(M, n, 40000, rng)
    picks = bon.mc_picks(sel, subs, rng)
    assert abs(x[picks].mean() - exact) < 0.03


def test_flattening_point():
    ns = [1, 2, 4, 8, 16]
    assert (
        bon.flattening_point([0.5, 0.6, 0.65, 0.652, 0.653], ns) == 4
    )  # gain per doubling < 0.5 pts after N=4
    assert (
        bon.flattening_point([0.5, 0.6, 0.65, 0.66, 0.661], ns) == 8
    )  # 4->8 still gains 1 point
    assert (
        bon.flattening_point([0.5, 0.6, 0.7, 0.65, 0.6], ns) == 4
    )  # turns down -> argmax
    assert (
        bon.flattening_point([0.5, 0.6, 0.7, 0.8, 0.9], ns) == 16
    )  # never flattens on the grid
