"""Small, independent checks for both the intervention and prediction estimands."""

import itertools
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from tailcofool.experiments import step2_pairs as s
from tailcofool.metrics import bon


@pytest.mark.skipif(
    shutil.which("cc") is None
    or not Path(s.__file__).with_name("_rank_curve.c").exists(),
    reason="Optional native estimator requires a C compiler and the source checkout",
)
def test_counting_curve_matches_tie_aware_reference():
    rng = np.random.default_rng(9)
    scores = rng.integers(4, 401, size=(33, 100), dtype=np.int16)
    scores[0] = 400
    scores[1] = 4
    c = rng.random(scores.shape) < 0.35
    np.testing.assert_allclose(
        s.Curve(100, True)(scores, c),
        bon.bon_accuracy(scores, c, s.NS),
        atol=1e-12,
    )


def test_shuffle_preserves_class_histograms_and_standalone_curve():
    rng = np.random.default_rng(32)
    c = rng.random((9, 40)) < 0.4
    c[0], c[1] = True, False
    b = rng.integers(0, 12, c.shape)
    orig = bon.bon_accuracy(b, c, s.NS)
    wrong, right, both = s.modified(b, c, s.permutations(c, rng))
    np.testing.assert_array_equal(wrong[c], b[c])
    np.testing.assert_array_equal(right[~c], b[~c])
    np.testing.assert_array_equal(np.where(c, right, wrong), both)
    for moved in (wrong, right, both):
        for x in (c, ~c):
            np.testing.assert_array_equal(
                np.sort(np.where(x, moved, -1)), np.sort(np.where(x, b, -1))
            )
        np.testing.assert_allclose(bon.bon_accuracy(moved, c, s.NS), orig)


def test_endorsements_match_enumeration_including_ties():
    rng = np.random.default_rng(97)
    c = rng.random((3, 20, 6)) < 0.5
    c[:, 0], c[:, 1] = True, False
    scores = rng.integers(4, size=c.shape + (4,))
    count, *values = s.endorsements(scores, c)
    for row, a, b in itertools.product(range(3), range(4), range(4)):
        expected = np.zeros(5)
        for x, y in zip(scores[row], c[row]):
            if not y.any() or y.all():
                continue
            winners = np.flatnonzero(x[:, a] == x[:, a].max())
            best = x[y, b].max()
            for winner in winners:
                if y[winner]:
                    continue
                expected += np.array(
                    [
                        1,
                        x[winner, b] > best,
                        (x[~y, b] > best).mean(),
                        x[winner, b] >= best,
                        (x[~y, b] >= best).mean(),
                    ]
                ) / len(winners)
        np.testing.assert_allclose(
            [count[row, a], *(v[row, a, b] for v in values)], expected
        )


def test_subset_ranks_and_permutations_match_scalar():
    rng = np.random.default_rng(201)
    scores = rng.integers(0, 8, size=(3, 4, 7, 5))
    labels = rng.random(scores.shape[:3]) < 0.5
    a, b = np.triu_indices(5, k=1)
    actual = s.local_changes(scores, labels, a, b, np.random.default_rng(42))
    perm = s.permutations(
        labels.reshape(-1, 7), np.random.default_rng(42)
    ).reshape(labels.shape)
    for i, j in np.ndindex((3, 4)):
        x, c = rankdata(scores[i, j], axis=0), labels[i, j]
        for k, (left, right) in enumerate(zip(a, b)):
            for z, mask in enumerate([np.zeros_like(c), ~c, c, np.ones_like(c)]):
                t = x[:, left] + np.where(
                    mask, x[perm[i, j], right], x[:, right]
                )
                assert actual[i, j, k, z] == pytest.approx(
                    c[t == t.max()].mean()
                )


def test_split_disjoint_and_lineage_exclusion():
    groups = np.repeat(np.arange(19), 2)
    for masks in s.split_masks(groups, 0):
        np.testing.assert_array_equal(
            np.sum(masks, axis=0), np.ones(len(groups))
        )
        for u, v in itertools.combinations(masks, 2):
            assert not set(groups[u]) & set(groups[v])
    frame = pd.DataFrame({"root_a": list("aabc"), "root_b": list("abcd")})
    for root, train, test in s.lineage_folds(frame):
        assert root not in frame[train].values
        assert (frame[test] == root).any(axis=1).all()


def test_calibration_features_ignore_future_labels():
    rng = np.random.default_rng(46)
    x = rng.random((120, 30, 4))
    y = rng.random(x.shape[:2]) < 0.5
    cal = np.arange(120) < 60
    a, b = np.triu_indices(4, k=1)
    frame = pd.DataFrame({"kind": ["orm-orm"] * 6, "root_a": a, "root_b": b})

    def get(labels):
        return s.calibration_frame(
            frame, a, b, s.problem_stats(x, labels, a, b), cal
        )

    first, choice = get(y)
    y[~cal] = ~y[~cal]
    second, updated = get(y)
    pd.testing.assert_frame_equal(first, second)
    np.testing.assert_array_equal(choice, updated)


def test_lift_at_zero_correlation_and_zero_overlap():
    counts = np.array([[2, 3], [0, 1], [1, 2]])
    stats = np.array([[1, 0], [0, 0], [0, 0]]), counts, np.array([10, 8, 5])
    lift, expected, gauss = s.class_lift(
        stats, np.ones(3, bool), [0, 1], [1, 0], np.zeros(2)
    )
    np.testing.assert_allclose(lift, [1.0, 0.0])
    np.testing.assert_allclose(expected, 1.0)
    np.testing.assert_allclose(gauss, 1.0, atol=1e-9)


def test_ridge_ignores_heldout_targets():
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((40, 5)), rng.standard_normal(40)
    train = np.arange(40) < 24
    pred = s.ridge(x, y, train, ~train)
    y[~train] += 500
    np.testing.assert_array_equal(pred, s.ridge(x, y, train, ~train))
