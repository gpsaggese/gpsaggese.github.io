"""
Monitoring dashboard: replay a stream and see when each detector alarms.

It uses the stored forecasts of `run_backtest` if they exist. Otherwise it uses
the small demo files in `results/demo` (two models on synthetic data), so it runs
from a fresh clone. Set `TSSHIFT_DASHBOARD_DEMO=1` to force the demo files.

> streamlit run dashboard_app.py
"""

import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.detect as tdetect
import tsshift.plots as tplots

DEMO_DIR = tconfig.RESULTS_DIR / "demo"


def _demo() -> bool:
    forced = os.environ.get("TSSHIFT_DASHBOARD_DEMO") == "1"
    return forced or not tbackte.cache_path("synthetic", "snaive").exists()


def _path(dataset: str, model: str) -> pathlib.Path:
    if _demo():
        return DEMO_DIR / f"{dataset}__{model}.npz"
    return tbackte.cache_path(dataset, model)


@st.cache_data
def load(dataset: str, model: str) -> "dict[str, np.ndarray]":
    """
    Load the forecasts; the demo files have only the one-step forecasts.
    """
    with np.load(_path(dataset, model)) as data:
        return dict(data)


@st.cache_resource
def get_tasks(dataset: str) -> "dict[str, tbackte.Task]":
    return {t.uid: t for t in tbackte.make_tasks(dataset)}


@st.cache_data
def get_errors(dataset: str, model: str, uid: str, shift: str, severity: float):
    """
    Return the errors before the shift and the stream after it.
    """
    task = get_tasks(dataset)[uid]
    forecasts = load(dataset, model)
    twin_target = tbackte.targets(task, "none", 0.0)[:, 0]
    twin = forecasts[tbackte._key(uid, "none", 0.0)][:, 0]
    target = tbackte.targets(task, shift, severity)[:, 0]
    forecast = forecasts[tbackte._key(uid, shift, severity)][:, 0]
    if shift == "none":
        target, forecast = target[tconfig.CLEAN :], forecast[tconfig.CLEAN :]
    return (
        twin_target[: tconfig.CLEAN],
        twin[: tconfig.CLEAN],
        target,
        forecast,
    )


@st.cache_data
def get_thresholds(dataset: str, model: str, uid: str, fpr: float):
    """
    Calibrate the thresholds on the clean streams of the other series.

    For speed it uses at most 30 other series: all 11 for a real dataset, but 30
    of the 59 for the synthetic one, while the analysis uses all of them. So the
    alarms can differ a little from the ones of question 3.
    """
    ref, mon = tconfig.REFERENCE, tconfig.MONITOR
    values: "dict[str, list[float]]" = {name: [] for name in tdetect.DETECTORS}
    others = [u for u in get_tasks(dataset) if u != uid][:30]
    for other in others:
        target, forecast, _, _ = get_errors(dataset, model, other, "none", 0.0)
        error = forecast - target
        for start in range(0, tconfig.CLEAN - ref - mon + 1, mon):
            a, b = tdetect.standardize(
                error[start : start + ref],
                error[start + ref : start + ref + mon],
            )
            for name, func in tdetect.DETECTORS.items():
                values[name].append(func(a, b).max())
    return {k: tdetect.calibrate(np.array(v), fpr) for k, v in values.items()}


def main() -> None:
    st.set_page_config(page_title="Forecast drift monitor", layout="wide")
    tplots.set_style()
    st.title("Forecast drift monitor")
    datasets = [
        d
        for d in tconfig.DATASETS
        if any(_path(d, m).exists() for m in tconfig.MODELS)
    ]
    if not datasets:
        st.error("No forecasts: run `python -m experiments.run_backtest`.")
        return
    if _demo():
        st.info(
            "Demo: one-step forecasts of two models on synthetic data. Run "
            "`python -m experiments.run_backtest` for all the models and "
            "datasets."
        )
    cols = st.columns(6)
    default = datasets.index("energy") if "energy" in datasets else 0
    dataset = cols[0].selectbox("Dataset", datasets, index=default)
    models = [m for m in tconfig.MODELS if _path(dataset, m).exists()]
    model = cols[1].selectbox(
        "Model", models, format_func=lambda m: tplots.LABELS.get(m, m)
    )
    uids = [u for u, t in get_tasks(dataset).items() if not t.only_clean]
    uid = cols[2].selectbox("Series", uids)
    if model is None or uid is None:
        st.error("No model or series to show for this dataset.")
        return
    shift = cols[3].selectbox(
        "Shift", ("none",) + tconfig.SERIES_SHIFTS, index=1
    )
    severity = 0.0
    if shift != "none":
        severity = cols[4].selectbox("Severity", tconfig.SEVERITIES, index=2)
    fpr = cols[5].select_slider(
        "False alarms", (0.02, 0.05, 0.10, 0.20), value=0.05
    )
    past_y, past_f, y, f = get_errors(dataset, model, uid, shift, severity)
    thresholds = get_thresholds(dataset, model, uid, fpr)
    a, b = tdetect.standardize(
        (past_f - past_y)[-tconfig.REFERENCE :], (f - y)[: tconfig.MONITOR]
    )
    rows, scores = [], {}
    for name, func in tdetect.DETECTORS.items():
        scores[name] = func(a, b) / thresholds[name]
        alarm = tdetect.first_alarm(scores[name], 1.0)
        rows.append(
            {
                "detector": tplots.DETECTOR_LABELS[name],
                "status": "no alarm" if alarm is None else "ALARM",
                "steps after the shift": "" if alarm is None else str(alarm),
            }
        )
    before = np.abs(past_f - past_y)[-tconfig.REFERENCE :].mean()
    after = np.abs(f - y)[: tconfig.TRANSITION].mean()
    tiles = st.columns(3)
    tiles[0].metric("Error before", f"{before:.3g}")
    tiles[1].metric(
        "Error after the shift (not adjusted)",
        f"{after:.3g}",
        f"{after / before - 1:+.0%}",
        delta_color="inverse",
    )
    tiles[2].metric(
        "Detectors in alarm", sum(r["status"] == "ALARM" for r in rows[:-1])
    )
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    n_past, n = 60, tconfig.MONITOR
    x = np.arange(-n_past, n)
    axes[0].plot(
        x, np.r_[past_y[-n_past:], y[:n]], color="#6b6b6b", label="actual"
    )
    axes[0].plot(
        x, np.r_[past_f[-n_past:], f[:n]], color="#eb6834", label="forecast"
    )
    axes[0].set_title("One-step forecast")
    for name, score in scores.items():
        axes[1].plot(
            score,
            color=tplots.DETECTOR_COLORS[name],
            label=tplots.DETECTOR_LABELS[name],
        )
    axes[1].axhline(1, color="k", lw=0.8)
    axes[1].set_title("Score over threshold (alarm above 1)")
    axes[1].set_xlabel("steps after the shift")
    for ax in axes:
        ax.axvline(0, color="k", ls=":", lw=1)
        ax.legend()
    st.pyplot(fig)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "The error after the shift is not adjusted: a covariate shift of "
        "severity 1 "
        "doubles the error of any model. The thresholds use at most 30 other "
        "series, "
        "so the alarms can differ a little from the ones of the report."
    )


main()
