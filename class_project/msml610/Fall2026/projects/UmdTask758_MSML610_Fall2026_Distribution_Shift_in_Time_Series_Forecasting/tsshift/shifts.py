"""
Create shifted series with a known type, onset, and severity.

Import as:

import tsshift.shifts as tshifts
"""

import dataclasses
import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats

import tsshift.config as tconfig

_LOG = logging.getLogger(__name__)


# #############################################################################
# Synthetic series
# #############################################################################


@dataclasses.dataclass(frozen=True)
class SynthConfig:
    """
    Parameters of one synthetic series.
    """

    n: int = tconfig.SYNTH_LENGTH
    t0: int = tconfig.SYNTH_T0
    level: float = 100.0
    period: int = 7
    season_amp: float = 10.0
    ar_coef: float = 0.8
    noise_std: float = 8.0


def drifted_coef(coef: float, severity: float) -> float:
    """
    Return the autoregressive coefficient after a concept drift.

    Severity 0 leaves it unchanged, 0.5 removes it, and 1 flips its sign.
    """
    return coef * (1 - 2 * severity)


def make_series(
    config: SynthConfig, seed: int, *, shift: str = "none", severity: float = 0.0
) -> np.ndarray:
    """
    Generate a level + seasonality + AR(1) series with a shift at `config.t0`.

    Series with the same seed share the same random draws, so a shifted series
    and its `none` twin differ only because of the shift.

    :param config: parameters of the process
    :param seed: random seed
    :param shift: `none` or one of the series shifts
    :param severity: 0 means no change
    :return: series with `config.n` values
    """
    if shift not in ("none",) + tconfig.SERIES_SHIFTS:
        raise ValueError(f"Invalid shift='{shift}'")
    draws = np.random.default_rng(seed).standard_normal(config.n)
    time = np.arange(config.n)
    after = time >= config.t0
    # Build the noise, keeping its marginal variance fixed for any coefficient.
    # This is exact here, since the noise is an AR(1); for real series it is not
    # (see `inject_shift()`).
    coef = np.full(config.n, config.ar_coef)
    if shift == "concept":
        coef[after] = drifted_coef(config.ar_coef, severity)
    noise = np.zeros(config.n)
    noise[0] = config.noise_std * draws[0]
    for t in range(1, config.n):
        innovation_std = config.noise_std * np.sqrt(1 - coef[t] ** 2)
        noise[t] = coef[t] * noise[t - 1] + innovation_std * draws[t]
    amp = np.full(config.n, config.season_amp)
    if shift == "temporal":
        amp[after] *= 1 - 2 * severity
    series = (
        config.level + amp * np.sin(2 * np.pi * time / config.period) + noise
    )
    if shift == "covariate":
        series = np.where(after, series * (1 + severity), series)
    return series


def oracle_mae(
    config: SynthConfig,
    horizon: int,
    *,
    shift: str = "none",
    severity: float = 0.0,
) -> float:
    """
    Compute the MAE after `t0` of a forecaster that knows the new process.

    No model can remove this error, so it separates a harder problem from a
    worse model.
    """
    coef = config.ar_coef
    if shift == "concept":
        coef = drifted_coef(coef, severity)
    # The h-step error of an AR(1) accumulates the innovations.
    variances = (
        config.noise_std**2
        * (1 - coef**2)
        * np.cumsum(coef ** (2.0 * np.arange(horizon)))
    )
    # The MAE of a Gaussian is sqrt(2 / pi) times its standard deviation.
    mae = float(np.mean(np.sqrt(2 / np.pi * variances)))
    return mae * (1 + severity) if shift == "covariate" else mae


# #############################################################################
# Shifts injected in real series
# #############################################################################


def _seasonal_profile(
    y: np.ndarray, dates: pd.DatetimeIndex, t0: int, period: int
) -> np.ndarray:
    """
    Estimate the seasonal pattern only from the data before `t0`.
    """
    if period == 365:
        # Use two annual harmonics, since each calendar day has few samples.
        angle = 2 * np.pi * np.asarray(dates.dayofyear) / 365.25
        design = np.column_stack(
            [f(k * angle) for k in (1, 2) for f in (np.sin, np.cos)]
        )
        full = np.column_stack([np.ones(len(y)), design])
        beta = np.linalg.lstsq(full[:t0], y[:t0], rcond=None)[0]
        return design @ beta[1:]
    phase = np.asarray(dates.dayofweek)
    trend = (
        pd.Series(y[:t0]).rolling(4 * period + 1, center=True).mean().to_numpy()
    )
    profile = pd.Series(y[:t0] - trend).groupby(phase[:t0]).mean()
    profile = profile - profile.mean()
    return profile.reindex(phase).fillna(0.0).to_numpy()


def _past_mean(x: np.ndarray, window: int = 28) -> np.ndarray:
    """
    Compute the mean of the values strictly before each position.
    """
    return (
        pd.Series(x)
        .shift(1)
        .rolling(window, min_periods=1)
        .mean()
        .bfill()
        .to_numpy()
    )


def concept_residuals(
    z: np.ndarray,
    dates: pd.DatetimeIndex,
    t0: int,
    dataset: str,
    severity: float,
    *,
    keep_variance: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Change the lag-1 dependence of the residual of a series from `t0`.

    The innovations are rescaled as for a stationary AR(1), so that its variance
    would not change. Real residuals are not AR(1), and their variance does
    change
    (see `experiments/run_concept_variance.py`).

    :param z: values of the series (logarithms for finance)
    :param keep_variance: rescale the drifted residual after `t0` so that its
        variance over the evaluated span equals the one of the original residual
    :return: season + smooth part, original residual, drifted residual
    """
    season = _seasonal_profile(z, dates, t0, tconfig.PERIOD[dataset])
    # Use only past values: a centered mean would put the future of the
    # original series in the past of the shifted one.
    smooth = _past_mean(z - season)
    residual = z - season - smooth
    coef = ar_coef(residual[:t0])
    new_coef = drifted_coef(coef, severity)
    scale = np.sqrt((1 - new_coef**2) / (1 - coef**2))
    drifted = residual.copy()
    for t in range(t0, len(z)):
        innovation = residual[t] - coef * residual[t - 1]
        drifted[t] = new_coef * drifted[t - 1] + scale * innovation
    if keep_variance:
        span = slice(t0, EVALUATED_SPAN + t0)
        drifted[t0:] *= residual[span].std() / drifted[span].std()
    return season + smooth, residual, drifted


# Steps after `t0` that the targets of the shifted windows cover.
EVALUATED_SPAN = tconfig.CONTEXT + tconfig.SETTLED + tconfig.HORIZON


def inject_shift(
    series: pd.Series,
    t0: int,
    dataset: str,
    shift: str,
    severity: float,
    *,
    keep_variance: bool = False,
) -> np.ndarray:
    """
    Inject a shift in a real series from position `t0`.

    - `covariate`: multiply the series by `1 + severity`
    - `temporal`: shrink (severity < 0.5) or reverse (> 0.5) the main seasonality
    - `concept`: change the lag-1 dependence of the deseasonalized, detrended
      residual. The innovations are rescaled as for an AR(1), but the variance of
      a real residual still changes, unless `keep_variance` is set

    :param keep_variance: only for `concept`, see `concept_residuals()`
    :return: values of the shifted series, equal to the original ones before `t0`
    """
    y = series.to_numpy(dtype=float)
    out = y.copy()
    if shift == "none" or severity == 0:
        return out
    if shift == "covariate":
        out[t0:] = y[t0:] * (1 + severity)
        return out
    # Volatility is positive, so its additive structure is in the logarithms.
    use_log = dataset == "finance"
    z = np.log(y) if use_log else y
    dates = pd.DatetimeIndex(series.index)
    if shift == "temporal":
        period = tconfig.TEMPORAL_PERIOD[dataset]
        season = _seasonal_profile(z, dates, t0, period)
        new = z - 2 * severity * season
    elif shift == "concept":
        base, _, drifted = concept_residuals(
            z, dates, t0, dataset, severity, keep_variance=keep_variance
        )
        new = base + drifted
    else:
        raise ValueError(f"Invalid shift='{shift}'")
    new = np.exp(new) if use_log else new
    out[t0:] = new[t0:]
    return out


def ar_coef(x: np.ndarray) -> float:
    """
    Estimate the lag-1 autocorrelation.
    """
    x = x - x.mean()
    return float((x[1:] * x[:-1]).sum() / (x**2).sum())


# #############################################################################
# Windows and label shift
# #############################################################################


def make_windows(
    y: np.ndarray, origins: np.ndarray, context: int, horizon: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cut (history, target) windows.

    :param origins: position of the first target value of each window
    :return: histories (n, context) and targets (n, horizon)
    """
    origins = np.asarray(origins)
    if len(origins) == 0:
        raise ValueError("No origins")
    if origins.min() < context or origins.max() + horizon > len(y):
        raise ValueError("A window falls outside of the series")
    # The history ends right before the origin, so the future is never visible.
    history = y[origins[:, None] + np.arange(-context, 0)]
    target = y[origins[:, None] + np.arange(horizon)]
    return history, target


def label_weights(target: np.ndarray, severity: float) -> np.ndarray:
    """
    Compute the sampling weights of the windows under a label shift.

    The weights depend only on the target, so P(target) changes and
    P(history | target) does not. They are used as importance weights, which has
    no sampling noise. They tilt the normal scores of the ranks: tilting the
    values gives almost all the weight to few windows when tails are heavy.

    :param target: one value for each window
    :param severity: 0 gives equal weights, larger favors high targets
    :return: weights with sum 1
    """
    ranks = scipy.stats.rankdata(target)
    z_score = scipy.stats.norm.ppf(ranks / (len(target) + 1))
    weights = np.exp(severity * z_score)
    return weights / weights.sum()


def get_series(
    dataset: str,
    uid: str,
    shift: str,
    severity: float,
    *,
    real: Optional[pd.Series] = None,
    t0: Optional[int] = None,
) -> np.ndarray:
    """
    Return a series from its recipe.
    """
    if dataset == "synthetic":
        return make_series(
            SynthConfig(), int(uid), shift=shift, severity=severity
        )
    assert real is not None and t0 is not None
    return inject_shift(real, t0, dataset, shift, severity)
