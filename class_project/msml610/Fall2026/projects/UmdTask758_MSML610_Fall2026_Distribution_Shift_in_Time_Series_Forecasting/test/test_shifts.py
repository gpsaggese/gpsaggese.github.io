import numpy as np
import pandas as pd
import pytest

import tsshift.config as tconfig
import tsshift.models as tmodels
import tsshift.shifts as tshifts

CONFIG = tshifts.SynthConfig()


def _real_like(n: int = 1500) -> pd.Series:
    rng = np.random.default_rng(0)
    t = np.arange(n)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 3)
    y = 100 + 10 * np.sin(2 * np.pi * t / 7) + noise
    return pd.Series(y, index=pd.date_range("2020-01-01", periods=n))


@pytest.mark.parametrize("shift", tconfig.SERIES_SHIFTS)
def test_synthetic_past_is_unchanged(shift):
    twin = tshifts.make_series(CONFIG, 1)
    shifted = tshifts.make_series(CONFIG, 1, shift=shift, severity=1.0)
    np.testing.assert_array_equal(shifted[: CONFIG.t0], twin[: CONFIG.t0])
    assert not np.allclose(shifted[CONFIG.t0 :], twin[CONFIG.t0 :])
    same = tshifts.make_series(CONFIG, 1, shift=shift, severity=0.0)
    np.testing.assert_allclose(same, twin)


def test_synthetic_concept_keeps_the_variance():
    config = tshifts.SynthConfig(n=60_000, t0=30_000, season_amp=0.0)
    y = (
        tshifts.make_series(config, 4, shift="concept", severity=1.0)
        - config.level
    )
    before, after = y[: config.t0], y[config.t0 :]
    assert after.std() == pytest.approx(before.std(), rel=0.05)
    assert tshifts.ar_coef(before) == pytest.approx(0.8, abs=0.03)
    assert tshifts.ar_coef(after) == pytest.approx(-0.8, abs=0.03)


@pytest.mark.parametrize("severity,coef", [(0.0, 0.8), (0.25, 0.4)])
def test_oracle_matches_simulation(severity, coef):
    config = tshifts.SynthConfig(n=80_000, t0=10, season_amp=0.0)
    y = tshifts.make_series(config, 6, shift="concept", severity=severity)
    history, target = tshifts.make_windows(
        y - config.level, np.arange(1000, 79_000, 5), 1, 5
    )
    simulated = np.abs(history * coef ** np.arange(1, 6) - target).mean()
    expected = tshifts.oracle_mae(config, 5, shift="concept", severity=severity)
    assert simulated == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("dataset", ["energy", "finance", "weather"])
@pytest.mark.parametrize("shift", tconfig.SERIES_SHIFTS)
def test_injected_shift_starts_at_t0(dataset, shift):
    series = _real_like()
    out = tshifts.inject_shift(series, 1000, dataset, shift, 1.0)
    np.testing.assert_array_equal(out[:1000], series.to_numpy()[:1000])
    assert not np.allclose(out[1000:], series.to_numpy()[1000:])
    assert np.isfinite(out).all()


def test_injection_does_not_depend_on_the_future_of_the_estimates():
    # The seasonality to remove is estimated only before t0.
    series = _real_like()
    changed = series.copy()
    changed.iloc[1200:] += 50
    a = tshifts.inject_shift(series, 1000, "energy", "temporal", 1.0)
    b = tshifts.inject_shift(changed, 1000, "energy", "temporal", 1.0)
    np.testing.assert_allclose(a[:1200], b[:1200])


def test_injected_concept_flips_the_dependence():
    series = _real_like(6000)
    out = tshifts.inject_shift(series, 3000, "energy", "concept", 1.0)
    season = 10 * np.sin(2 * np.pi * np.arange(len(out)) / 7)
    residual = out - season - tshifts._past_mean(series.to_numpy() - season)
    assert tshifts.ar_coef(residual[:3000]) > 0.5
    assert tshifts.ar_coef(residual[3000:]) < -0.3


def test_injected_concept_does_not_leak_the_future():
    # Innovations of the original series can't be predicted, so the past of the
    # shifted series must not predict them either.
    rng = np.random.default_rng(0)
    n, t0 = 12_000, 2000
    innovation = rng.normal(size=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + innovation[t]
    x += 100 + np.cumsum(rng.normal(0, 0.1, n))
    series = pd.Series(x, index=pd.date_range("1990-01-01", periods=n))
    out = tshifts.inject_shift(series, t0, "energy", "concept", 1.0)
    idx = np.arange(t0 + 50, n - 10)
    past = np.column_stack(
        [out[idx - k] for k in range(20)] + [np.ones(len(idx))]
    )
    future = np.mean([innovation[idx + k] for k in range(1, 8)], axis=0)
    half = len(idx) // 2
    beta = np.linalg.lstsq(past[:half], future[:half], rcond=None)[0]
    error = future[half:] - past[half:] @ beta
    assert 1 - (error**2).mean() / future[half:].var() < 0.02


@pytest.mark.parametrize("shift", tconfig.SERIES_SHIFTS)
@pytest.mark.parametrize("dataset", ["energy", "finance", "weather"])
def test_shifted_past_does_not_depend_on_the_future(dataset, shift):
    series = _real_like()
    changed = series.copy()
    changed.iloc[1200:] *= 1.5
    a = tshifts.inject_shift(series, 1000, dataset, shift, 1.0)
    b = tshifts.inject_shift(changed, 1000, dataset, shift, 1.0)
    np.testing.assert_allclose(a[:1200], b[:1200])


def test_label_weights():
    target = np.random.default_rng(0).normal(size=20_000)
    weights = tshifts.label_weights(target, 1.0)
    assert weights.sum() == pytest.approx(1.0)
    # Tilting a standard normal by exp(z) moves its mean to 1.
    assert (weights * target).sum() == pytest.approx(1.0, abs=0.1)


def test_label_weights_with_heavy_tails_use_many_windows():
    target = np.random.default_rng(0).standard_t(2, size=371)
    weights = tshifts.label_weights(target, 1.0)
    effective_share = 1 / (weights**2).sum() / len(weights)
    # The limit of a unit tilt of a normal is exp(-1).
    assert effective_share > 0.3


def test_windows_do_not_see_the_future():
    history, target = tshifts.make_windows(
        np.arange(50.0), np.array([20]), 10, 5
    )
    assert history.max() == 19
    assert target.min() == 20
    with pytest.raises(ValueError):
        tshifts.make_windows(np.arange(50.0), np.array([48]), 10, 5)


@pytest.mark.parametrize("name", ["snaive", "arima", "esn"])
def test_models_are_deterministic_and_learn_seasonality(name):
    t = np.arange(1000)
    rng = np.random.default_rng(0)
    y = 100 + 10 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.5, 1000)
    series = pd.Series(y, index=pd.date_range("2020-01-01", periods=1000))
    origins = np.arange(800, 900, 10)
    history, target = tshifts.make_windows(y, origins, 128, 7)
    dates = series.index.to_numpy()[origins[:, None] + np.arange(7)]
    runs = [
        tmodels.REGISTRY[name]().fit(series[:800], 7).predict(history, 7, dates)
        for _ in range(2)
    ]
    np.testing.assert_allclose(runs[0], runs[1])
    assert np.abs(runs[0] - target).mean() < 1.5
