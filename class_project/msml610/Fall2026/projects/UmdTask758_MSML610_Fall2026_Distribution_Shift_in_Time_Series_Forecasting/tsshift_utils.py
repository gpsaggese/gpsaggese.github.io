"""
Utility functions that support the notebooks.

The logic is in the package `tsshift`. This file exposes what the notebooks use,
so that the notebooks contain no raw logic.

Import as:

import tsshift_utils as utils
"""

import logging
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.data as tdata
import tsshift.detect as tdetect
import tsshift.models as tmodels
import tsshift.plots as tplots
import tsshift.shifts as tshifts

_LOG = logging.getLogger(__name__)

# #############################################################################
# Data and shifts
# #############################################################################


def make_synthetic(seed: int = 0) -> pd.Series:
    """
    Generate a synthetic series without shift.

    :param seed: random seed
    :return: daily series
    """
    config = tshifts.SynthConfig()
    index = pd.date_range("2021-01-01", periods=config.n)
    return pd.Series(tshifts.make_series(config, seed), index=index)


def synthetic_task(seed: int = 0) -> tbackte.Task:
    """
    Build the task of a synthetic series.
    """
    config = tshifts.SynthConfig()
    return tbackte.Task("synthetic", str(seed), make_synthetic(seed), config.t0)


def has_real_data() -> bool:
    """
    Check if the real data was downloaded.
    """
    return all(
        (tconfig.DATA_DIR / f"{name}.parquet").exists()
        for name in tconfig.REAL_DATASETS
    )


def load_real(name: str) -> Dict[str, pd.Series]:
    """
    Load a real dataset.
    """
    return tdata.load(name)


def plot_examples(
    data: Dict[str, Dict[str, pd.Series]], uids: Sequence[str]
) -> None:
    """
    Plot one series for each dataset.
    """
    _, axes = plt.subplots(len(data), 1, figsize=(10, 2 * len(data)))
    for ax, (name, series), uid in zip(
        np.atleast_1d(axes), data.items(), uids, strict=False
    ):
        ax.plot(series[uid], lw=0.8, color="#2a78d6")
        ax.axvline(pd.Timestamp(tconfig.T0_DATE), color="k", ls=":", lw=1)
        ax.set_title(f"{name}: {uid} (dotted line: shift date)")
    plt.tight_layout()


# #############################################################################
# Models and errors
# #############################################################################


def forecast_task(
    task: tbackte.Task,
    model: str,
    *,
    shift: str = "none",
    severity: float = 0.0,
    step: int = 1,
) -> pd.DataFrame:
    """
    Fit a model before the shift and forecast the main horizon from each origin.

    :param task: series and shift time
    :param model: name in `tmodels.REGISTRY`
    :param step: distance between the origins
    :return: one row per origin with the first-step error and the mean error
    """
    forecaster = tmodels.REGISTRY[model]()
    forecaster.fit(task.train, tconfig.PERIOD[task.dataset])
    y = task.values(shift, severity)
    origins = np.arange(task.train_end, task.end, step)
    h = tconfig.MAIN_HORIZON
    history, target = tshifts.make_windows(y, origins, tconfig.CONTEXT, h)
    dates = task.series.index.to_numpy()[origins[:, None] + np.arange(h)]
    forecast = forecaster.predict(history, h, dates)
    return pd.DataFrame(
        {
            "step": origins - task.t0,
            "actual": target[:, 0],
            "forecast": forecast[:, 0],
            "error": forecast[:, 0] - target[:, 0],
            "mae": np.abs(forecast - target).mean(axis=1),
        }
    )


def summarize_phases(
    df: pd.DataFrame, twin: pd.DataFrame, ratio: float
) -> pd.DataFrame:
    """
    Compare the errors of a shifted series and of its twin in each phase.

    :param ratio: how much harder the shifted problem is for any model
    """
    phases = {
        "transition": (0, tconfig.TRANSITION),
        "settled": (tconfig.CONTEXT, np.inf),
    }
    rows = []
    for name, (low, high) in phases.items():
        a = df[(df["step"] >= low) & (df["step"] < high)]["mae"].mean()
        b = twin[(twin["step"] >= low) & (twin["step"] < high)]["mae"].mean()
        rows.append(
            {
                "phase": name,
                "mae_twin": b,
                "mae_shifted": a,
                "delta_raw": a / b - 1,
                "delta_adj": a / b / ratio - 1,
            }
        )
    return pd.DataFrame(rows)


def detector_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the score of each detector on the errors after the shift.

    :param df: output of `forecast_task()` with `step=1`
    """
    reference = df[(df["step"] < 0)]["error"].to_numpy()[-tconfig.REFERENCE :]
    stream = df[df["step"] >= 0]["error"].to_numpy()[: tconfig.MONITOR]
    a, b = tdetect.standardize(reference, stream)
    return pd.DataFrame({name: f(a, b) for name, f in tdetect.DETECTORS.items()})


def plot_stream(df: pd.DataFrame, scores: pd.DataFrame) -> None:
    """
    Plot the actual values, the errors, and the Wasserstein score.
    """
    view = df[(df["step"] >= -60) & (df["step"] < tconfig.MONITOR)]
    _, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(view["step"], view["actual"], color="#6b6b6b", label="actual")
    axes[0].plot(
        view["step"], view["forecast"], color="#eb6834", label="forecast"
    )
    axes[0].legend()
    axes[1].plot(view["step"], view["error"], color="#2a78d6")
    axes[1].set_ylabel("error")
    axes[2].plot(scores.index, scores["wasserstein"], color="#2a78d6")
    axes[2].set_ylabel("Wasserstein")
    axes[2].set_xlabel("steps after the shift")
    for ax in axes:
        ax.axvline(0, color="k", ls=":", lw=1)
    plt.tight_layout()


# #############################################################################
# Stored results
# #############################################################################


def read_table(name: str) -> pd.DataFrame:
    """
    Read a table of the results.
    """
    return pd.read_csv(tconfig.TABLES_DIR / f"{name}.csv")


def list_models() -> List[str]:
    """
    List the names of the models.
    """
    return list(tmodels.REGISTRY)


def set_style() -> None:
    """
    Set the style of the plots.
    """
    tplots.set_style()


def plot_shifts(task: tbackte.Task, severity: float = 1.0) -> None:
    """
    Plot the shifts of a series next to its twin.
    """
    tplots.plot_shifts(task, severity=severity)


def label_weights(target: np.ndarray, severity: float) -> np.ndarray:
    """
    Compute the window weights of a label shift.
    """
    return tshifts.label_weights(target, severity)
