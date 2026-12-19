"""
Drift detectors on the stream of the one-step forecast errors.

Each detector returns a score for each step, and an alarm is a score above a
threshold. A common form lets us give all of them the same false-alarm rate.

DDM and ADWIN are simplified versions of the published methods, not the ones of
the `river` library: see `experiments/compare_river.py` for how much they agree.

Import as:

import tsshift.detect as tdetect
"""

import logging
from typing import Callable, Dict, Optional

import numpy as np
import scipy.stats

import tsshift.config as tconfig

_LOG = logging.getLogger(__name__)


def standardize(
    reference: np.ndarray, stream: np.ndarray
) -> "tuple[np.ndarray, ...]":
    """
    Standardize both the errors by the mean and the std dev of the reference.
    """
    mean, std = reference.mean(), reference.std()
    return (reference - mean) / std, (stream - mean) / std


def ks_score(reference: np.ndarray, stream: np.ndarray) -> np.ndarray:
    """
    Kolmogorov-Smirnov statistic between the reference and the recent errors.
    """
    values = np.concatenate([reference[-tconfig.RECENT + 1 :], stream])
    return np.array(
        [
            scipy.stats.ks_2samp(
                reference, values[t : t + tconfig.RECENT], method="asymp"
            ).statistic
            for t in range(len(stream))
        ]
    )


def wasserstein_score(reference: np.ndarray, stream: np.ndarray) -> np.ndarray:
    """
    Wasserstein distance between the reference and the recent errors.
    """
    values = np.concatenate([reference[-tconfig.RECENT + 1 :], stream])
    return np.array(
        [
            scipy.stats.wasserstein_distance(
                reference, values[t : t + tconfig.RECENT]
            )
            for t in range(len(stream))
        ]
    )


def adwin_score(
    reference: np.ndarray, stream: np.ndarray, *, delta: float = 0.002
) -> np.ndarray:
    """
    ADWIN: largest ratio of the difference of the means of two sub-windows to
    the cut threshold (Eq. 3.1 of Bifet and Gavalda). ADWIN alarms at 1.

    ADWIN needs values in [0, 1], so the absolute errors are clipped at 6 and
    divided by 6. All the splits are checked, and the window is not cut, since
    only the first alarm matters.
    """
    x = np.clip(np.abs(np.concatenate([reference, stream])), 0, 6) / 6
    min_size = 5
    scores = []
    for t in range(len(reference), len(x)):
        window = x[: t + 1]
        n = len(window)
        n0 = np.arange(min_size, n - min_size + 1)
        n1 = n - n0
        cumsum = np.cumsum(window)
        diff = np.abs(cumsum[n0 - 1] / n0 - (cumsum[-1] - cumsum[n0 - 1]) / n1)
        m = 1 / (1 / n0 + 1 / n1)
        log_term = np.log(2 * np.log(n) / delta)
        cut = np.sqrt(2 / m * window.var() * log_term) + 2 / (3 * m) * log_term
        scores.append((diff / cut).max())
    return np.array(scores)


def ddm_score(reference: np.ndarray, stream: np.ndarray) -> np.ndarray:
    """
    DDM: (p + s - p_min - s_min) / s_min for a binary error. DDM alarms at 2,
    which is the `p_min + 3 s_min` rule.

    The errors are real, so a step is wrong if its absolute error is above the
    95th percentile of the reference.
    """
    threshold = np.quantile(np.abs(reference), 0.95)
    wrong = np.abs(np.concatenate([reference, stream])) > threshold
    n = np.arange(1, len(wrong) + 1)
    p = np.cumsum(wrong) / n
    s = np.sqrt(p * (1 - p) / n)
    scores = []
    start = 30
    for t in range(len(reference), len(wrong)):
        level = p[start : t + 1] + s[start : t + 1]
        valid = s[start : t + 1] > 0
        if not valid.any():
            scores.append(0.0)
            continue
        best = np.argmin(np.where(valid, level, np.inf)) + start
        scores.append((p[t] + s[t] - p[best] - s[best]) / s[best])
    return np.array(scores)


def rolling_mae_score(reference: np.ndarray, stream: np.ndarray) -> np.ndarray:
    """
    Mean of the last 7 absolute errors over that of the reference: this is how
    the rise of the error becomes visible.
    """
    values = np.abs(np.concatenate([reference[-6:], stream]))
    rolling = np.convolve(values, np.ones(7) / 7, mode="valid")
    return rolling / np.abs(reference).mean()


DETECTORS: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "ks": ks_score,
    "wasserstein": wasserstein_score,
    "adwin": adwin_score,
    "ddm": ddm_score,
    "visible": rolling_mae_score,
}


def first_alarm(scores: np.ndarray, threshold: float) -> Optional[int]:
    """
    Return the first step with a score above the threshold.
    """
    above = np.flatnonzero(scores > threshold)
    return int(above[0]) if len(above) > 0 else None


def calibrate(max_scores: np.ndarray, fpr: float) -> float:
    """
    Return the threshold that at most `fpr` of the clean streams exceed.

    It uses the conservative order statistic, as in conformal prediction.
    """
    ordered = np.sort(max_scores)
    rank = int(np.ceil((len(ordered) + 1) * (1 - fpr)))
    return float(ordered[min(rank, len(ordered)) - 1])
