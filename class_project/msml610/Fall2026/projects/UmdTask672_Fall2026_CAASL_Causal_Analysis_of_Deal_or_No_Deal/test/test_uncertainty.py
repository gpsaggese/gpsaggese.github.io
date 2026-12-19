"""Show-resampling engines checked against plain statistics and direct resampling."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.uncertainty import (
    BootstrapResult, bootstrap_e2, bootstrap_median, bootstrap_ratio, make_indices,
)


@pytest.fixture
def show_shortfalls():
    return pd.DataFrame({
        "show_id": [1, 2, 3], "series_id": [2., 2., 2.],
        "accepted": [True, True, False], "round": [1., 1., np.nan],
        "bank_offer": [8., 14., np.nan], "board_ev": [10., 10., np.nan],
        "signed_shortfall": [2., -4., np.nan], "positive_shortfall": [2., 0., np.nan],
        "relative_shortfall": [.2, -.4, np.nan],
        "below_ev": pd.array([True, False, None], dtype="boolean"),
        "offer_above_board_max": pd.array([False, True, None], dtype="boolean"),
    })


def test_indices_use_local_generator_and_are_repeatable():
    first = make_indices(5, 7, 42)
    np.testing.assert_array_equal(first, make_indices(5, 7, 42))
    assert first.shape == (7, 5)
    assert not np.array_equal(first, make_indices(5, 7, 43))


@pytest.mark.parametrize("n,reps,seed,name", [
    (0, 2, 42, "n_shows"), (-1, 2, 42, "n_shows"), (True, 2, 42, "n_shows"),
    (2., 2, 42, "n_shows"), (2, 0, 42, "reps"), (2, -1, 42, "reps"),
    (2, True, 42, "reps"), (2, 2., 42, "reps"), (2, 2, -1, "seed"),
    (2, 2, True, "seed"), (2, 2, 42., "seed"),
])
def test_indices_reject_invalid_settings(n, reps, seed, name):
    with pytest.raises(ValueError, match=name):
        make_indices(n, reps, seed)


def test_result_has_named_immutable_fields_and_identity_reproduces_plain_statistic():
    indices = np.arange(3)[None, :]
    ratio = bootstrap_ratio([2., 8., 0.], [1, 1, 0], indices)
    median = bootstrap_median([2., 8., np.nan], [True, True, False], indices)
    assert BootstrapResult._fields == ("estimate", "lower", "upper", "dropped")
    assert ratio == median == BootstrapResult(5., 5., 5., 0)
    with pytest.raises(AttributeError):
        ratio.estimate = 0.


def test_repeated_show_retains_multiplicity_and_estimate_is_not_draw_mean():
    indices = np.array([[0, 0, 1]])
    ratio = bootstrap_ratio([2., 8., 0.], [True, True, False], indices)
    median = bootstrap_median([2., 8., np.nan], [True, True, False], indices)
    assert ratio == BootstrapResult(5., 4., 4., 0)
    assert median == BootstrapResult(5., 2., 2., 0)


def test_single_show_gives_degenerate_intervals():
    indices = make_indices(1, 10, 42)
    np.testing.assert_array_equal(indices, np.zeros((10, 1), dtype=int))
    assert bootstrap_ratio([-4.], [1.], indices) == BootstrapResult(-4., -4., -4., 0)
    assert bootstrap_median([-4.], [True], indices) == BootstrapResult(-4., -4., -4., 0)


def test_zero_denominators_and_empty_masks_drop_every_draw():
    indices = make_indices(3, 10, 42)
    for result in (
        bootstrap_ratio([0., 0., 0.], [0., 0., 0.], indices),
        bootstrap_median([np.nan] * 3, [False] * 3, indices),
    ):
        assert np.isnan(result.estimate)
        assert np.isnan(result.lower) and np.isnan(result.upper)
        assert result.dropped == 10


def test_every_resample_can_be_dropped_even_when_original_estimate_is_defined():
    indices = np.array([[1, 1], [1, 1]])
    for result in (
        bootstrap_ratio([4., 0.], [1., 0.], indices),
        bootstrap_median([4., np.nan], [True, False], indices),
    ):
        assert result.estimate == 4.
        assert np.isnan(result.lower) and np.isnan(result.upper)
        assert result.dropped == 2


def test_acceptor_denominator_varies_and_zero_draw_is_counted():
    indices = np.array([[0, 1, 2], [0, 2, 2], [0, 0, 1], [2, 2, 2]])
    den = np.array([1., 1., 0.])
    assert den[indices].sum(axis=1).tolist() == [2., 1., 3., 0.]
    result = bootstrap_ratio([2., -4., 0.], den, indices)
    assert result.estimate == -1.
    assert result.lower == pytest.approx(-.95)
    assert result.upper == pytest.approx(1.9)
    assert result.dropped == 1


def test_median_exactly_matches_brute_force_on_random_small_cases():
    for case in range(200):
        try:
            rng = np.random.default_rng(case)
            n = int(rng.integers(1, 7))
            values = rng.normal(size=n) if case % 2 else rng.integers(-3, 4, size=n).astype(float)
            mask = rng.random(n) < .6
            values[~mask] = np.nan
            indices = rng.integers(0, n, size=(7, n))
            brute = []
            for draw in indices:
                sampled = values[draw][mask[draw]]
                direct = np.median(sampled) if len(sampled) else np.nan
                single = bootstrap_median(values, mask, draw[None, :])
                np.testing.assert_equal([single.lower, single.upper], [direct, direct])
                assert single.dropped == int(not len(sampled))
                brute.append(direct)
            valid = np.array(brute)[~np.isnan(brute)]
            result = bootstrap_median(values, mask, indices)
            np.testing.assert_equal(result.estimate, np.median(values[mask]) if mask.any() else np.nan)
            expected = np.percentile(valid, [2.5, 97.5], method="linear") if len(valid) else [np.nan, np.nan]
            np.testing.assert_array_equal([result.lower, result.upper], expected)
            assert result.dropped == int(np.isnan(brute).sum())
        except AssertionError as error:
            raise AssertionError(f"seed={case}: {error}") from error


def test_chunk_boundaries_do_not_change_results(monkeypatch):
    from src.evaluation import uncertainty as module

    indices = make_indices(3, 17, 42)
    expected_ratio = bootstrap_ratio([2., 8., 0.], [1., 1., 0.], indices)
    expected_median = bootstrap_median([2., 8., np.nan], [True, True, False], indices)
    monkeypatch.setattr(module, "MAX_CHUNK_ELEMENTS", 2)
    assert bootstrap_ratio([2., 8., 0.], [1., 1., 0.], indices) == expected_ratio
    assert bootstrap_median([2., 8., np.nan], [True, True, False], indices) == expected_median


def test_wrapper_uses_all_eligible_shows_and_matches_f7_identity(show_shortfalls):
    from src.evaluation.human_decisions import summarize_shortfalls

    indices = np.arange(3)[None, :]
    result = bootstrap_e2(show_shortfalls, indices).set_index("statistic")
    f7 = summarize_shortfalls(show_shortfalls).iloc[0]
    assert result.loc["signed_mean", "estimate"] == f7.signed_mean == -1.
    assert result.loc["signed_median", "estimate"] == f7.signed_median == -1.
    assert result.loc["share_below_ev", "estimate"] == f7.share_below_ev == .5
    assert result.estimate.equals(result.lower) and result.estimate.equals(result.upper)
    assert result.dropped.eq(0).all()
    pd.testing.assert_frame_equal(bootstrap_e2(show_shortfalls, make_indices(3, 100, 42)), bootstrap_e2(show_shortfalls, make_indices(3, 100, 42)))


def test_wrapper_validates_once_without_reentering_public_engine_validation(show_shortfalls, monkeypatch):
    from src.evaluation import uncertainty as module

    calls = []
    original = module._validate_shortfalls

    def track(frame, tol):
        calls.append(tol)
        original(frame, tol=tol)

    def unexpected(*args, **kwargs):
        raise AssertionError("wrapper must use validated kernels")

    monkeypatch.setattr(module, "_validate_shortfalls", track)
    monkeypatch.setattr(module, "_vector", unexpected)
    result = module.bootstrap_e2(show_shortfalls, make_indices(3, 10, 42), tol=.5)
    assert result.shape == (3, 5)
    assert calls == [.5]


def test_wrapper_all_never_accepting_returns_nan_with_all_draws_dropped(show_shortfalls):
    never = show_shortfalls.iloc[[2]]
    result = bootstrap_e2(never, make_indices(1, 10, 42))
    assert result[["estimate", "lower", "upper"]].isna().all().all()
    assert result.dropped.eq(10).all()


def test_wrapper_supports_excluding_flagged_frame(show_shortfalls):
    frame = show_shortfalls.loc[~show_shortfalls.offer_above_board_max.fillna(False)]
    result = bootstrap_e2(frame, np.arange(2)[None, :]).set_index("statistic")
    assert result.loc["signed_mean", "estimate"] == 2.
    assert result.loc["signed_median", "estimate"] == 2.
    assert result.loc["share_below_ev", "estimate"] == 1.


@pytest.mark.parametrize("idx", [np.array([0, 1]), np.zeros((0, 2), dtype=int), np.array([[0]]), np.array([[0., 1.]]), np.array([[False, True]]), np.array([[0, 2]]), np.array([[-1, 1]])])
@pytest.mark.parametrize("engine", ["ratio", "median", "wrapper"])
def test_engines_reject_invalid_indices(idx, engine, show_shortfalls):
    with pytest.raises(ValueError, match="idx"):
        if engine == "ratio":
            bootstrap_ratio([2., 8.], [1., 1.], idx)
        elif engine == "median":
            bootstrap_median([2., 8.], [True, True], idx)
        else:
            bootstrap_e2(show_shortfalls.iloc[:2], idx)


@pytest.mark.parametrize("num,den,name", [
    ([[1.]], [1.], "num"), ([1.], [[1.]], "den"), (["1"], [1.], "num"),
    ([1j], [1.], "num"), ([np.nan], [1.], "num"), ([np.inf], [1.], "num"),
    ([1.], [-1.], "den"), ([1.], [np.inf], "den"), ([1.], [1., 1.], "den"),
])
def test_ratio_rejects_invalid_vectors(num, den, name):
    with pytest.raises(ValueError, match=name):
        bootstrap_ratio(num, den, np.array([[0]]))


@pytest.mark.parametrize("values,mask,name", [
    ([1.], [1], "mask"), ([1.], [[True]], "mask"), ([1.], [], "mask"),
    ([np.nan], [True], "values"), ([np.inf], [False], "values"),
    ([[1.]], [True], "values"), (["1"], [True], "values"),
    ([1j], [True], "values"),
])
def test_median_rejects_invalid_vectors(values, mask, name):
    with pytest.raises(ValueError, match=name):
        bootstrap_median(values, mask, np.array([[0]]))


@pytest.mark.parametrize("engine", ["ratio", "median", "wrapper"])
def test_empty_show_population_raises(engine, show_shortfalls):
    with pytest.raises(ValueError, match="n_shows"):
        if engine == "ratio":
            bootstrap_ratio([], [], np.zeros((2, 0), dtype=int))
        elif engine == "median":
            bootstrap_median([], np.array([], dtype=bool), np.zeros((2, 0), dtype=int))
        else:
            bootstrap_e2(show_shortfalls.iloc[:0], np.zeros((2, 0), dtype=int))


def test_shared_indices_support_paired_comparisons_without_mutation():
    indices = make_indices(3, 30, 42)
    original = indices.copy()
    num, den = np.array([2., 8., 0.]), np.array([1., 1., 0.])
    first = bootstrap_ratio(num, den, indices)
    second = bootstrap_ratio(num + 3 * den, den, indices)
    np.testing.assert_allclose(second[:3], np.array(first[:3]) + 3, rtol=0, atol=1e-12)
    assert first.dropped == second.dropped
    np.testing.assert_array_equal(indices, original)
    assert num.tolist() == [2., 8., 0.] and den.tolist() == [1., 1., 0.]


@pytest.mark.parametrize("case", ["original_sum", "draw_sum", "draw_ratio", "original_ratio"])
def test_ratio_overflow_raises_instead_of_being_counted_as_a_dropped_draw(case):
    maximum = np.finfo(float).max
    tiny = np.nextafter(0., 1.)
    if case == "original_sum":
        num, den, indices = [maximum, maximum], [1., 1.], np.array([[0, 1]])
    elif case == "draw_sum":
        num, den, indices = [-maximum, maximum, maximum], [1., 1., 1.], np.array([[1, 1, 1]])
    elif case == "draw_ratio":
        num, den, indices = [maximum], [tiny], np.array([[0]])
    else:
        num, den, indices = [maximum, 0.], [tiny, 0.], np.array([[1, 1]])
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="overflowed"):
        bootstrap_ratio(num, den, indices)


def test_wrapper_rejects_invalid_source_shortfalls_before_calculation(show_shortfalls):
    show_shortfalls.loc[0, "signed_shortfall"] = np.nan
    with pytest.raises(ValueError, match="signed_shortfall: 1 rows"):
        bootstrap_e2(show_shortfalls, make_indices(3, 10, 42))



def test_chunked_engines_accept_readonly_unsigned_indices_without_mutation(monkeypatch):
    from src.evaluation import uncertainty as module

    indices = np.array([[0, 0, 1], [1, 1, 0]], dtype=np.uint32)
    indices.flags.writeable = False
    original = indices.copy()
    monkeypatch.setattr(module, "MAX_CHUNK_ELEMENTS", 2)
    ratio = bootstrap_ratio([2., 8., 0.], [1., 1., 0.], indices)
    median = bootstrap_median([2., 8., np.nan], [True, True, False], indices)
    assert ratio.estimate == median.estimate == 5.
    assert ratio.dropped == median.dropped == 0
    np.testing.assert_array_equal(indices, original)


@pytest.mark.parametrize("case", ["draw", "original"])
def test_median_overflow_raises_instead_of_dropping_draws(case):
    maximum = np.finfo(float).max
    if case == "draw":
        values, indices, message = [-maximum, 0., maximum, maximum], [[2, 2, 2, 2]], "draws: 1 rows overflowed"
    else:
        values, indices, message = [maximum, maximum, maximum, 0.], [[3, 3, 3, 3]], "estimate: 1 rows overflowed"
    with np.errstate(over="ignore"), pytest.raises(ValueError, match=message):
        bootstrap_median(values, [True] * 4, np.array(indices))


def test_ratio_supports_nonbinary_denominators():
    result = bootstrap_ratio(
        [4., 16., 0.], [2., 4., 0.], np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]]),
    )
    assert result.estimate == pytest.approx(10 / 3)
    assert result.lower == pytest.approx(2.05)
    assert result.upper == pytest.approx(3.95)
    assert result.dropped == 1
