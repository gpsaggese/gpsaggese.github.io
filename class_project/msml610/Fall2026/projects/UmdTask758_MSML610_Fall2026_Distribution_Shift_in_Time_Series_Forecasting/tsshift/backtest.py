"""
Run the models on clean and shifted series and store the forecasts.

Import as:

import tsshift.backtest as tbackte
"""

import concurrent.futures
import dataclasses
import logging
import os
import pathlib
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import tsshift.config as tconfig
import tsshift.data as tdata
import tsshift.models as tmodels
import tsshift.shifts as tshifts

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Task:
    """
    One series of a dataset with its shift time.
    """

    dataset: str
    uid: str
    series: pd.Series
    t0: int
    # Series used only to estimate the false alarms have no shifted version.
    only_clean: bool = False

    @property
    def train_end(self) -> int:
        return self.t0 - tconfig.CLEAN

    @property
    def train(self) -> pd.Series:
        return self.series.iloc[: self.train_end]

    @property
    def end(self) -> int:
        """
        Position after the last origin.
        """
        return self.t0 + tconfig.CONTEXT + tconfig.SETTLED

    def origins(self, shift: str) -> np.ndarray:
        start = self.train_end if shift == "none" else self.t0
        return np.arange(start, self.end)

    def recipes(self) -> List[Tuple[str, float]]:
        if self.only_clean:
            return [("none", 0.0)]
        return [("none", 0.0)] + [
            (shift, severity)
            for shift in tconfig.SERIES_SHIFTS
            for severity in tconfig.SEVERITIES
        ]

    def values(self, shift: str, severity: float) -> np.ndarray:
        return tshifts.get_series(
            self.dataset, self.uid, shift, severity, real=self.series, t0=self.t0
        )


def make_tasks(dataset: str, *, t0_date: str = tconfig.T0_DATE) -> List[Task]:
    """
    List the series of a dataset.
    """
    tasks = []
    if dataset == "synthetic":
        config = tshifts.SynthConfig()
        dates = pd.date_range("2021-01-01", periods=config.n)
        for seed in range(tconfig.N_SYNTH_SHIFT * 3):
            series = pd.Series(tshifts.make_series(config, seed), index=dates)
            only_clean = seed >= tconfig.N_SYNTH_SHIFT
            tasks.append(Task(dataset, str(seed), series, config.t0, only_clean))
        return tasks
    for uid, series in tdata.load(dataset).items():
        t0 = int(series.index.searchsorted(pd.Timestamp(t0_date)))
        task = Task(dataset, uid, series, t0)
        if task.end + tconfig.HORIZON > len(series):
            raise ValueError(f"{dataset} {uid} is too short")
        tasks.append(task)
    return tasks


def _key(uid: str, shift: str, severity: float) -> str:
    return f"{uid}|{shift}|{severity}"


def _run_task(args: Tuple[Task, str]) -> Dict[str, np.ndarray]:
    task, model_name = args
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    model = tmodels.REGISTRY[model_name]()
    model.fit(task.train, tconfig.PERIOD[task.dataset])
    all_dates = task.series.index.to_numpy()
    out = {}
    for shift, severity in task.recipes():
        y = task.values(shift, severity)
        origins = task.origins(shift)
        history, _ = tshifts.make_windows(
            y, origins, tconfig.CONTEXT, tconfig.HORIZON
        )
        dates = all_dates[origins[:, None] + np.arange(tconfig.HORIZON)]
        forecast = model.predict(history, tconfig.HORIZON, dates)
        if not np.isfinite(forecast).all():
            raise ValueError(
                f"Invalid forecast for {task.uid} {shift} {severity}"
            )
        out[_key(task.uid, shift, severity)] = forecast.astype(np.float32)
    return out


def cache_path(dataset: str, model: str, tag: str = "main") -> pathlib.Path:
    return tconfig.CACHE_DIR / tag / f"{dataset}__{model}.npz"


def run(
    dataset: str,
    model: str,
    *,
    tag: str = "main",
    t0_date: str = tconfig.T0_DATE,
) -> None:
    """
    Forecast all the series of a dataset with a model, unless already done.
    """
    path = cache_path(dataset, model, tag)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    tasks = make_tasks(dataset, t0_date=t0_date)
    args = [(task, model) for task in tasks]
    if model in tconfig.CLASSICAL + tconfig.SCALED:
        # The classical models run on one core each.
        with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
            parts = list(pool.map(_run_task, args))
    else:
        parts = [_run_task(arg) for arg in args]
    merged = {key: value for part in parts for key, value in part.items()}
    np.savez_compressed(path, **merged)
    logging.disable(logging.NOTSET)
    _LOG.info("%s %s %s: %.0fs", tag, dataset, model, time.time() - start)


def load(dataset: str, model: str, tag: str = "main") -> Dict[str, np.ndarray]:
    """
    Load the forecasts, as a dict `uid|shift|severity` -> (n_origins, horizon).
    """
    with np.load(cache_path(dataset, model, tag)) as data:
        return dict(data)


def targets(task: Task, shift: str, severity: float) -> np.ndarray:
    y = task.values(shift, severity)
    origins = task.origins(shift)
    return tshifts.make_windows(y, origins, tconfig.CONTEXT, tconfig.HORIZON)[1]
