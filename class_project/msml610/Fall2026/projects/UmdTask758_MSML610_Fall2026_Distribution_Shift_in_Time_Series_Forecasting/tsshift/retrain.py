"""
Simulate retraining policies on a stream with a shift.

Import as:

import tsshift.retrain as tretrai
"""

import concurrent.futures
import logging
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.detect as tdetect
import tsshift.models as tmodels
import tsshift.shifts as tshifts

_LOG = logging.getLogger(__name__)

POLICIES = ("never", "schedule", "alarm")
# Values of the new reference after a retrain.
NEW_REFERENCE = tconfig.RECENT + 10
# Origins of the stream after the shift.
STREAM = tconfig.CONTEXT + tconfig.SETTLED


def alarm_threshold(
    dataset: str,
    model: str,
    uid: str,
    *,
    reference: int = tconfig.REFERENCE,
    monitor: int = tconfig.MONITOR,
    step: Optional[int] = None,
) -> float:
    """
    Calibrate the Wasserstein threshold on the clean streams of other series.

    The original calibration uses the streams of question 3: 90 reference values
    and 60 monitored steps. The retraining stream is longer, so it has more
    chances
    of a false alarm: `reference` and `monitor` allow matching it.

    :param step: distance between the starts of the clean streams, `monitor` by
        default (no overlap)
    """
    forecasts = tbackte.load(dataset, model)
    step = monitor if step is None else step
    values = []
    for task in tbackte.make_tasks(dataset):
        if task.uid == uid:
            continue
        error = (
            forecasts[tbackte._key(task.uid, "none", 0.0)][:, 0]
            - tbackte.targets(task, "none", 0.0)[:, 0]
        )
        for start in range(0, tconfig.CLEAN - reference - monitor + 1, step):
            a, b = tdetect.standardize(
                error[start : start + reference],
                error[start + reference : start + reference + monitor],
            )
            values.append(tdetect.wasserstein_score(a, b).max())
    return tdetect.calibrate(np.array(values), tconfig.TARGET_FPR)


def matched_thresholds(
    dataset: str, model: str, uid: str
) -> Tuple[float, float]:
    """
    Calibrate on clean streams with the length and the reference of the
    retraining.

    :return: threshold before the first retrain (90 reference values) and after
        it
        (30 reference values), both for streams of 228 steps
    """
    return (
        alarm_threshold(dataset, model, uid, monitor=STREAM, step=10),
        alarm_threshold(
            dataset, model, uid, reference=NEW_REFERENCE, monitor=STREAM, step=10
        ),
    )


def simulate(
    task: tbackte.Task,
    model_name: str,
    shift: str,
    severity: float,
    policy: str,
    threshold: float,
    clean_error: np.ndarray,
    threshold_after: Optional[float] = None,
) -> Tuple[float, int]:
    """
    Run one policy over the stream that starts at the shift.

    - `never`: keep the initial model
    - `schedule`: retrain every `RETRAIN_EVERY` steps
    - `alarm`: retrain `RETRAIN_DELAY` steps after an alarm, and then collect
      new reference errors before monitoring again
    - All the policies retrain on the last `RETRAIN_WINDOW` values

    :param clean_error: one-step errors before the shift
    :param threshold_after: threshold after the first retrain, `threshold` by
        default
    :return: mean error of the main horizon, and number of retrains
    """
    period = tconfig.PERIOD[task.dataset]
    y = task.values(shift, severity)
    index = task.series.index
    model = tmodels.REGISTRY[model_name]().fit(task.train, period)
    origins = np.arange(task.t0, task.end)
    horizon = tconfig.MAIN_HORIZON
    history, target = tshifts.make_windows(y, origins, tconfig.CONTEXT, horizon)
    dates = index.to_numpy()[origins[:, None] + np.arange(horizon)]
    forecast = np.empty_like(target)
    reference = clean_error[-tconfig.REFERENCE :]
    monitor_from = 0
    pos, n_retrains = 0, 0
    while pos < len(origins):
        forecast[pos:] = model.predict(history[pos:], horizon, dates[pos:])
        if policy == "never":
            break
        if policy == "schedule":
            next_pos = pos + tconfig.RETRAIN_EVERY
        else:
            error = forecast[:, 0] - target[:, 0]
            if monitor_from > pos:
                # The model is new: its first errors are the new reference.
                reference = error[pos:monitor_from]
            if monitor_from >= len(origins) or len(reference) < 5:
                break
            a, b = tdetect.standardize(reference, error[monitor_from:])
            current = threshold
            if n_retrains > 0 and threshold_after is not None:
                current = threshold_after
            alarm = tdetect.first_alarm(tdetect.wasserstein_score(a, b), current)
            if alarm is None:
                break
            next_pos = monitor_from + alarm + 1 + tconfig.RETRAIN_DELAY
        if next_pos >= len(origins):
            break
        # Retrain only with values before the next origin.
        origin = origins[next_pos]
        window = slice(origin - tconfig.RETRAIN_WINDOW, origin)
        model = tmodels.REGISTRY[model_name]()
        model.fit(pd.Series(y[window], index=index[window]), period)
        n_retrains += 1
        pos = next_pos
        monitor_from = pos + NEW_REFERENCE
    return float(np.abs(forecast - target).mean()), n_retrains


def _run(args: Tuple) -> List[Dict]:
    task, model_name, thresholds, policies = args
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    clean = (
        tbackte.load(task.dataset, model_name)[
            tbackte._key(task.uid, "none", 0.0)
        ][:, 0]
        - tbackte.targets(task, "none", 0.0)[:, 0]
    )[: tconfig.CLEAN]
    train = task.train.to_numpy()
    period = tconfig.PERIOD[task.dataset]
    scale = np.abs(train[period:] - train[:-period]).mean()
    rows = []
    for shift in ("none",) + tconfig.SERIES_SHIFTS:
        severity = 0.0 if shift == "none" else 1.0
        ratio = 1 + severity if shift == "covariate" else 1.0
        for policy in policies:
            mae, n = simulate(
                task,
                model_name,
                shift,
                severity,
                policy,
                thresholds[0],
                clean,
                thresholds[1] if len(thresholds) > 1 else None,
            )
            rows.append(
                {
                    "dataset": task.dataset,
                    "uid": task.uid,
                    "model": model_name,
                    "shift": shift,
                    "policy": policy,
                    "mase": mae / scale / ratio,
                    "retrains": n,
                }
            )
    return rows


def run_all(
    datasets: Sequence[str],
    *,
    calibration: str = "original",
    policies: Sequence[str] = POLICIES,
) -> pd.DataFrame:
    """
    Run the policies for the classical models.

    :param calibration: `original` (streams of question 3) or `matched` (streams
        like the retraining one, see `matched_thresholds()`)
    """
    args = []
    for dataset in datasets:
        tasks = [t for t in tbackte.make_tasks(dataset) if not t.only_clean]
        for model in tconfig.CLASSICAL:
            for task in tasks:
                if calibration == "original":
                    thresholds: Tuple[float, ...] = (
                        alarm_threshold(dataset, model, task.uid),
                    )
                elif calibration == "matched":
                    thresholds = matched_thresholds(dataset, model, task.uid)
                else:
                    raise ValueError(f"Invalid calibration='{calibration}'")
                args.append((task, model, thresholds, tuple(policies)))
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(_run, args))
    return pd.DataFrame([row for part in parts for row in part])
