"""Small, independent checks of the exploratory length check, on synthetic data."""

import numpy as np
import pandas as pd
import pytest
from tailcofool.experiments import deep_tail as dt
from tailcofool.experiments import length_check as lc
from tailcofool.experiments import step2_pairs as s2
from tailcofool.metrics import cofool, ranks


def toy_pairs(scores, correct, roles):
    """The tuple of `step2_pairs.load_pairs` for a score array, one prompt per problem."""
    roles = np.array(roles)
    names = np.array([f"v{i}" for i in range(len(roles))])
    meta = pd.DataFrame({"role": roles}, index=pd.Index(names, name="name"))
    left, right = np.triu_indices(len(roles), k=1)
    kind = np.where(
        roles[left] == roles[right], roles[left] + "-" + roles[right], "orm-prm"
    )
    pairs = pd.DataFrame(
        {"file": "toy", "a": names[left], "b": names[right], "kind": kind}
    )
    return scores, correct, np.arange(len(scores)), meta, left, right, pairs


def length_taste_data(p, m, n_correct=1, seed=0):
    """Four verifiers and the length of the answers. Verifiers 0 and 1 share only a taste for
    short answers, which acts through the third of the wrong answers that an answer is in.
    Verifiers 2 and 3 share a factor that has nothing to do with length."""
    rng = np.random.default_rng(seed)
    correct = np.zeros((p, m), bool)
    correct[:, :n_correct] = True
    length = np.argsort(rng.random((p, m)), axis=1)
    third = lc.length_bands(length, correct, 3)
    factor = rng.normal(size=(p, m))
    noise = rng.normal(size=(p, m, 4))
    scores = noise.copy()
    scores[:, :, :2] -= 3.0 * third[:, :, None]
    scores[:, :, 2:] = factor[:, :, None] + 0.6 * noise[:, :, 2:]
    # A correct answer scores like a wrong answer of middle length for verifiers 0 and 1, and
    # like a good wrong answer for verifiers 2 and 3.
    scores[correct, :2] = noise[correct, :2] - 3.0
    scores[correct, 2:] = noise[correct, 2:] + 1.0
    data = toy_pairs(scores, correct, ["orm", "orm", "prm", "prm"])
    return data, length


def step2_subsets(p, m, n, draws):
    """The subsets of size `n` as Step 2 draws them: one generator, the budgets in the order of
    `s2.NS`, 8 problems at a time."""
    seed = np.random.default_rng(s2.SEED)
    for size in s2.NS:
        idx = np.concatenate(
            [
                np.argpartition(
                    seed.random((min(8, p - start), draws, m)), size - 1, axis=2
                )[:, :, :size]
                for start in range(0, p, 8)
            ]
        )
        if size == n:
            return idx
    raise ValueError(n)


def enumerate_subset(x, y, bd, a, b):
    """Endorsement counts of one subset for the selector `a` and the evaluator `b`, by loops.
    x (n, K) scores, y (n,) labels, bd (n,) length bands."""
    out = dict.fromkeys(
        (
            "events",
            "picked",
            "random",
            "events_band",
            "picked_band",
            "others",
            "others_band",
        ),
        0.0,
    )
    if not y.any():
        return out
    winners = np.flatnonzero(x[:, a] == x[:, a].max())
    fooled = (x[:, b] > x[y, b].max()) & ~y
    for winner in winners[~y[winners]]:
        share = 1 / len(winners)
        rest = ~y & (np.arange(len(y)) != winner)
        same = rest & (bd == bd[winner])
        out["events"] += share
        out["picked"] += share * fooled[winner]
        out["random"] += share * fooled[~y].mean()
        if same.any():
            out["events_band"] += share
            out["picked_band"] += share * fooled[winner]
            out["others"] += share * fooled[rest].mean()
            out["others_band"] += share * fooled[same].mean()
    return out


def test_length_bands_are_even_and_ordered_by_length():
    rng = np.random.default_rng(4)
    length = rng.integers(0, 50, (6, 31))
    correct = rng.random(length.shape) < 0.3
    correct[0] = True  # no wrong answer
    correct[1, 2:] = True  # fewer wrong answers than bands
    for n_bands in (2, 3, 5):
        band = lc.length_bands(length, correct, n_bands)
        np.testing.assert_array_equal(band >= 0, ~correct)
        assert band.max() == n_bands - 1
        for p in range(len(length)):
            wrong = ~correct[p]
            sizes = np.bincount(band[p, wrong], minlength=n_bands)
            assert sizes.sum() == wrong.sum()
            assert sizes.max() - sizes.min() <= 1
            # A shorter answer is never in a later band, and ties follow the sample order.
            order = np.argsort(length[p, wrong], kind="stable")
            assert (np.diff(band[p, wrong][order]) >= 0).all()


def test_random_bands_keep_the_sizes_and_the_expected_counts_of_the_length_bands():
    rng = np.random.default_rng(5)
    data, length = length_taste_data(p=30, m=63, n_correct=3)
    correct = data[1]
    band = lc.length_bands(length, correct, 5)
    moved = dt.shuffle_bands(band, rng)
    np.testing.assert_array_equal(moved >= 0, ~correct)
    assert (moved != band).any()
    for p in range(len(band)):
        np.testing.assert_array_equal(
            np.bincount(moved[p, ~correct[p]], minlength=5),
            np.bincount(band[p, ~correct[p]], minlength=5),
        )
    # Without ties a tail count depends on the size of the band only, so the two versions of
    # the lift have the same expected counts under independence.
    pairs, _ = lc.lift_check("toy", data, length, 5, rng)
    np.testing.assert_allclose(pairs.expect_rand, pairs.expect_len)
    assert (pairs.expect_len > 0).all()


def test_whole_problem_lift_matches_the_h1_counts():
    data, length = length_taste_data(p=40, m=41, n_correct=4, seed=2)
    scores, correct, _groups, _meta, left, right, _pairs = data
    pairs, _ = lc.lift_check("toy", data, length, 3, np.random.default_rng(0))
    u = ranks.wrong_only_percentiles(scores, correct)
    tail, joint = cofool.tail_counts(u, lc.QS)
    _s, _d, n = cofool.cross_moments(ranks.normal_scores(u))
    expect = cofool.independence_expectation(tail, n)
    for qi, q in enumerate(lc.QS):
        sub = pairs[pairs.q == q]
        np.testing.assert_allclose(
            sub.lift_orig,
            joint[:, left, right, qi].sum(0) / expect[:, left, right, qi].sum(0),
        )
        np.testing.assert_allclose(
            sub.expect_orig, expect[:, left, right, qi].sum(0)
        )


def test_length_bands_remove_the_lift_of_a_shared_taste_for_length_only():
    data, length = length_taste_data(p=300, m=61)
    pairs, kinds = lc.lift_check(
        "toy", data, length, 3, np.random.default_rng(8)
    )
    assert pairs.usable.all() and set(pairs.bands) == {3}
    by_pair = pairs.set_index(["a", "b", "q"])
    taste, other, cross = ("v0", "v1"), ("v2", "v3"), ("v0", "v2")
    for q, tol in ((0.75, 0.1), (0.9, 0.25)):
        row = by_pair.loc[(*taste, q)]
        # Above 1 over the whole problem and in random bands, about 1 inside length bands.
        assert row.lift_orig > 1.8 and row.lift_rand > 1.8
        assert abs(row.lift_len - 1) < tol
        assert row.rho_orig > 0.5 and abs(row.rho_len) < 0.05
        # A factor that is not length stays, and unrelated verifiers have no lift anywhere.
        row = by_pair.loc[(*other, q)]
        assert row.lift_orig > 1.8 and row.lift_len > 0.85 * row.lift_rand
        row = by_pair.loc[(*cross, q)]
        assert abs(row.lift_orig - 1) < tol and abs(row.lift_len - 1) < tol
    # Share of the excess over independence that is kept: (len - 1) / (rand - 1).
    kinds = kinds.set_index(["kind", "q"])
    np.testing.assert_allclose(
        kinds.kept, (kinds.lift_len - 1) / (kinds.lift_rand - 1)
    )
    assert list(kinds.pairs.loc[:, 0.9]) == [1, 4, 1]
    for q in lc.QS:
        assert abs(kinds.kept[("orm-orm", q)]) < 0.15
        assert kinds.kept[("prm-prm", q)] > 0.8
        row = kinds.loc[("orm-orm", q)]
        assert row.lift_len_lo < row.lift_len < row.lift_len_hi
        assert row.kept_lo < row.kept < row.kept_hi < 0.3


def test_subset_counts_match_enumeration_inside_the_length_band():
    rng = np.random.default_rng(97)
    p, m, k, n, draws, n_bands = 10, 12, 3, 8, 5, 2
    correct = rng.random((p, m)) < 0.4
    correct[:, 0], correct[:, 1] = True, False
    scores = rng.integers(4, size=(p, m, k)).astype(float)  # with ties
    band = np.where(correct, -1, rng.integers(n_bands, size=(p, m)))
    out = lc.subset_counts(scores, correct, band, n_bands, n, draws)
    # The budget of 8 comes second in Step 2, so its draws follow those of the budget of 4.
    idx = step2_subsets(p, m, n, draws)
    assert idx.shape == (p, draws, n)
    for row, a, b in np.ndindex(p, k, k):
        expected = [
            enumerate_subset(
                scores[row, sub], correct[row, sub], band[row, sub], a, b
            )
            for sub in idx[row]
        ]
        for name, values in out.items():
            total = sum(e[name] for e in expected)
            got = values[row, a] if values.ndim == 2 else values[row, a, b]
            assert got == pytest.approx(total), name
    assert out["events_band"].sum() > 0
    assert (out["events_band"] <= out["events"] + 1e-12).all()
    assert (out["events_band"] < out["events"] - 1e-9).any()


def test_endorsement_replays_the_subsets_and_the_rates_of_step2():
    data, length = length_taste_data(p=20, m=40, n_correct=6, seed=3)
    scores, correct, *_ = data
    draws = 6
    pairs, kinds = lc.endorsement_check(
        "toy", data, length, 3, np.random.default_rng(1), draws
    )
    idx = step2_subsets(len(scores), scores.shape[1], lc.N, draws)
    row = np.arange(len(scores))[:, None, None]
    count, picked, random, *_ = s2.endorsements(
        scores[row, idx], correct[row, idx]
    )
    k = scores.shape[2]
    a, b = np.where(~np.eye(k, dtype=bool))
    assert list(pairs.selector) == [f"v{i}" for i in a]
    assert list(pairs.evaluator) == [f"v{i}" for i in b]
    den = count.sum(0)[a]
    assert (den > 0).all()
    np.testing.assert_allclose(pairs.event_rate, den / (len(scores) * draws))
    np.testing.assert_allclose(pairs.selected, picked.sum(0)[a, b] / den)
    np.testing.assert_allclose(pairs["random"], random.sum(0)[a, b] / den)
    assert ((pairs.coverage > 0.5) & (pairs.coverage <= 1)).all()
    np.testing.assert_allclose(
        pairs.gap_band, 100 * (pairs.selected_v - pairs.others_band)
    )
    # By kind: means over the ordered pairs, and the share of the gap that is kept.
    assert list(kinds.kind) == ["orm-orm", "orm-prm", "prm-orm", "prm-prm"]
    assert list(kinds.pairs) == [2, 4, 4, 2]
    means = pairs.groupby("kind")[["gap_all", "gap_band"]].mean()
    np.testing.assert_allclose(kinds.gap_all, means.gap_all)
    np.testing.assert_allclose(kinds.kept, means.gap_band / means.gap_all)


def test_same_band_control_removes_the_endorsement_of_a_shared_taste_for_length():
    data, length = length_taste_data(p=60, m=60, n_correct=12, seed=6)
    _, kinds = lc.endorsement_check(
        "toy", data, length, 3, np.random.default_rng(2), draws=16
    )
    kinds = kinds.set_index("kind")
    # Verifiers 0 and 1 endorse the short wrong answers that the other one picks, and no more
    # than the other short wrong answers of the subset.
    taste = kinds.loc["orm-orm"]
    assert taste.gap_all > 15 and taste.gap_all_lo > 10
    assert abs(taste.gap_band) < 5
    assert taste.gap_band_lo < taste.gap_band < taste.gap_band_hi < 10
    assert abs(taste.kept) < 0.25
    # Verifiers 2 and 3 share a factor inside every band, so their gap stays.
    other = kinds.loc["prm-prm"]
    assert other.gap_band > 15 and other.kept > 0.8


def test_gaussian_parts_agree_on_the_benchmark_of_h1_and_calibrate_upwards():
    rng = np.random.default_rng(7)
    p, m, rho = 150, 41, 0.8
    correct = np.zeros((p, m), bool)
    correct[:, 0] = True
    z = rng.normal(size=(p, m, 3))
    # Verifiers 0 and 1 are a Gaussian copula with correlation 0.8, verifier 2 is independent.
    z[:, :, 1] = rho * z[:, :, 0] + np.sqrt(1 - rho**2) * z[:, :, 1]
    length = np.argsort(rng.random((p, m)), axis=1)
    data = toy_pairs(z, correct, ["orm", "orm", "orm"])
    index = pd.MultiIndex.from_tuples(
        [("v0", "v1"), ("v0", "v2")], names=["selector", "evaluator"]
    )
    h1 = pd.DataFrame(
        {"excess_matched": [0.5, 0.25], "reliable": [True, False]}, index=index
    )
    pairs, by_file = lc.gauss_check("toy", data, length, h1, bands=(3,))
    cal, cal_file = lc.gauss_cal_check("toy", data, length)
    assert (
        list(pairs.a + pairs.b)
        == list(cal.a + cal.b)
        == ["v0v1", "v0v2", "v1v2"]
    )
    # Both parts count the same overlap and fit the same correlation.
    u = ranks.wrong_only_percentiles(z, correct)
    tail, joint = cofool.tail_counts(u, [lc.Q])
    left, right = np.triu_indices(3, k=1)
    lam = joint[:, left, right, 0].sum(0) / tail[:, left, 0].sum(0)
    for frame in (pairs, cal):
        np.testing.assert_allclose(frame.lam_whole, lam)
        assert frame.eligible.all()
    # The two parts draw their own random bands, so only the other versions are the same.
    for name in ("whole", "len3"):
        np.testing.assert_allclose(pairs["lam_" + name], cal["lam_" + name])
        np.testing.assert_allclose(pairs["rho_" + name], cal["rho_" + name])
        # Two simulations of the same benchmark.
        np.testing.assert_allclose(
            pairs["excess_" + name], cal["excess_h1_" + name], atol=0.02
        )
        np.testing.assert_allclose(
            pairs["lam_" + name] - pairs["gauss_" + name],
            pairs["excess_" + name],
        )
    pair = cal.iloc[0]
    # The fitted correlation is too low, most of all inside the bands, and the calibrated
    # benchmark expects more overlap than the benchmark of H1.
    assert pair.rho_len3 < pair.rho_whole < rho
    assert abs(pair.rho_cal_whole - rho) < 0.03
    assert abs(pair.rho_cal_len3 - rho) < 0.03
    assert pair.excess_cal_len3 < pair.excess_h1_len3
    assert abs(pair.excess_cal_whole) < 0.06 and abs(pair.excess_cal_len3) < 0.07
    # The rows of the file, and the stored H1 values next to the recomputed ones.
    assert by_file.pairs.item() == cal_file.pairs.item() == 3
    assert cal_file.answers_per_problem.item() == m - 1
    np.testing.assert_allclose(pairs.excess_stored[:2], [0.5, 0.25])
    assert np.isnan(pairs.excess_stored[2])
    assert by_file.stored_abs_diff.item() == pytest.approx(
        np.abs(pairs.excess_whole - pairs.excess_stored)[:2].mean()
    )
    assert by_file.drop3.item() == pytest.approx(
        by_file.excess_len3.item() - by_file.excess_rand3.item()
    )
    assert cal_file.cal_len_minus_rand.item() == pytest.approx(
        cal_file.cal_len3.item() - cal_file.cal_rand3.item()
    )
