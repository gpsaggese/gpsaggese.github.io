"""Greedy tail-aware selection on synthetic calibration statistics."""

import numpy as np
from tailcofool.experiments import h4_selection as h4


def toy_stats():
    """Five verifiers: 0 and 1 co-fool heavily (shared tail), 2 is tail-independent of both, 3 and 4 are
    weak (below the median calibration accuracy, so the quality filter removes them)."""
    K = 5
    joint = np.ones((K, K, 2)) * 10.0
    ind = np.ones((K, K, 2)) * 10.0
    joint[0, 1] = joint[1, 0] = (
        40.0  # lift 4 for the (0, 1) pair at both quantiles
    )
    joint[0, 3] = joint[3, 0] = (
        5.0  # the weak verifier 3 would look tail-independent, but is filtered out
    )
    rho = np.eye(K)
    rho[0, 1] = rho[1, 0] = 0.8
    rho[0, 3] = rho[3, 0] = rho[1, 3] = rho[3, 1] = 0.1
    acc = np.array([0.60, 0.59, 0.58, 0.40, 0.41])
    P, M = 30, 20
    tail = np.full((P, K, 2), 5.0)
    T = np.zeros((K, P, M, 1), bool)
    return {
        "acc": acc,
        "joint": joint,
        "ind": ind,
        "rho": rho,
        "tail": tail,
        "m": np.full(P, 10),
        "T": T,
    }


def test_forward_select_prefers_tail_independent_partner():
    st = toy_stats()
    assert h4.forward_select(st, 2, h4.crit_pairwise) == [
        0,
        2,
    ]  # not 1, despite 1's higher accuracy
    assert h4.forward_select(st, 2, h4.crit_rho) == [0, 2]
    # without the diversity criterion the second pick is the next most accurate
    assert sorted(h4.forward_select(st, 2, lambda S, st: 0.0)) == [0, 1]
    # the weak verifier is filtered out even when a third member is requested
    assert 3 not in h4.forward_select(st, 3, h4.crit_pairwise)
    assert len(h4.forward_select(st, 10, h4.crit_pairwise)) == 3


def test_pairwise_criterion_values():
    st = toy_stats()
    assert abs(h4.crit_pairwise([0, 1], st) - np.log(4.0)) < 1e-12
    assert abs(h4.crit_pairwise([0, 2], st) - 0.0) < 1e-12
    assert h4.crit_pairwise([0], st) == 0.0
    assert abs(h4.crit_rho([0, 1], st) - 0.8) < 1e-12


def test_joint_criterion_falls_back_when_counts_are_small():
    st = toy_stats()  # independence expectation at q = 0.5: 30 * 10 * (0.5)^2 = 75 >= 10, so no fallback for pairs
    v = h4.crit_joint([0, 1], st)
    assert np.isfinite(v)
    # with tiny tail counts the expectation drops below MIN_EXPECTED and the pairwise criterion is used
    st["tail"][:] = 1.0
    assert abs(h4.crit_joint([0, 1], st) - h4.crit_pairwise([0, 1], st)) < 1e-12
