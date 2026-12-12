"""
Plots of the study. The color is the family, the line style is the model.

Import as:

import tsshift.plots as tplots
"""

import logging
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tsshift.backtest as tbackte
import tsshift.config as tconfig

_LOG = logging.getLogger(__name__)

_BLUE, _ORANGE, _GRAY = "#2a78d6", "#eb6834", "#6b6b6b"
LABELS = {
    "snaive": "Seasonal Naive",
    "arima": "ARIMA",
    "prophet": "Prophet",
    "esn": "ESN",
    "chronos_bolt": "Chronos-Bolt",
    "timesfm": "TimesFM 2.5",
    "moirai": "Moirai 1.1",
}
_STYLES = ["-", "--", ":"]
STYLE = {"snaive": (_GRAY, "-", "o")}
for _i, _m in enumerate(tconfig.CLASSICAL):
    STYLE[_m] = (_BLUE, _STYLES[_i], "os^"[_i])
for _i, _m in enumerate(tconfig.FOUNDATION):
    STYLE[_m] = (_ORANGE, _STYLES[_i], "os^"[_i])
DETECTOR_LABELS = {
    "ks": "KS",
    "wasserstein": "Wasserstein",
    "adwin": "ADWIN",
    "ddm": "DDM",
    "visible": "Rolling MAE (reference)",
}
DETECTOR_COLORS = dict(
    zip(
        DETECTOR_LABELS,
        ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", _GRAY],
        strict=False,
    )
)


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 100,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "font.size": 9,
            "legend.frameon": False,
        }
    )


def save(name: str) -> None:
    tconfig.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(tconfig.FIGURES_DIR / f"{name}.png")


def plot_shifts(task: tbackte.Task, *, severity: float = 1.0) -> None:
    """
    Plot the three shifts of a series next to its unshifted twin.
    """
    shifts = tconfig.SERIES_SHIFTS
    _, axes = plt.subplots(1, 3, figsize=(12, 2.8))
    view = np.arange(task.t0 - 70, task.t0 + 70)
    for ax, shift in zip(axes, shifts, strict=False):
        ax.plot(
            view - task.t0,
            task.values("none", 0.0)[view],
            color="#b5b5b5",
            lw=1.5,
            label="no shift",
        )
        ax.plot(
            view - task.t0,
            task.values(shift, severity)[view],
            color=_BLUE,
            lw=1.5,
            label="shifted",
        )
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_title(f"{shift}, {task.dataset} {task.uid}")
        ax.set_xlabel("steps after the shift")
    axes[0].legend()
    plt.tight_layout()


def plot_heatmap(degradation: pd.DataFrame, *, severity: float = 1.0) -> None:
    """
    Plot the adjusted degradation: models in the rows, shifts in the columns.
    """
    cases = [
        (s, p) for s in tconfig.SERIES_SHIFTS for p in ("transition", "settled")
    ]
    cases.append(("label", "label"))
    df = degradation[
        (degradation["severity"] == severity)
        & (degradation["horizon"] == tconfig.MAIN_HORIZON)
    ]
    _, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    for ax, dataset in zip(axes, tconfig.DATASETS, strict=False):
        table = df[df["dataset"] == dataset].pivot_table(
            index="model", columns=["shift", "phase"], values="delta_adj"
        )
        z = table.loc[list(tconfig.MODELS), cases].to_numpy() * 100
        # Use a fixed range, so that the colors are comparable across panels.
        ax.imshow(z, cmap="RdBu_r", vmin=-150, vmax=150, aspect="auto")
        for i, j in np.ndindex(z.shape):
            color = "white" if abs(z[i, j]) > 100 else "black"
            ax.text(
                j,
                i,
                f"{z[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )
        ax.set_xticks(
            range(len(cases)),
            [f"{s}\n{p}" if s != p else s for s, p in cases],
            rotation=60,
            fontsize=7,
        )
        ax.set_yticks(
            range(len(tconfig.MODELS)), [LABELS[m] for m in tconfig.MODELS]
        )
        ax.set_title(dataset)
        ax.grid(False)
    plt.suptitle(
        "Adjusted degradation (%) at the strongest severity, 7 steps ahead"
    )
    plt.tight_layout()


def plot_curves(degradation: pd.DataFrame, *, phase: str = "transition") -> None:
    """
    Plot the degradation by severity.
    """
    _, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True)
    df = degradation[
        (degradation["horizon"] == tconfig.MAIN_HORIZON)
        & (degradation["phase"] == phase)
    ]
    for row, shift in zip(axes, tconfig.SERIES_SHIFTS, strict=False):
        for ax, dataset in zip(row, tconfig.DATASETS, strict=False):
            for model in tconfig.MODELS:
                part = df[
                    (df["shift"] == shift)
                    & (df["dataset"] == dataset)
                    & (df["model"] == model)
                ].sort_values("severity")
                color, style, marker = STYLE[model]
                ax.plot(
                    part["severity"],
                    100 * part["delta_adj"],
                    color=color,
                    ls=style,
                    marker=marker,
                    ms=4,
                    label=LABELS[model],
                )
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title(f"{shift}, {dataset}", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("severity")
    for ax in axes[:, 0]:
        ax.set_ylabel("degradation (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    plt.gcf().legend(handles, labels, loc="lower center", ncol=7)
    plt.tight_layout(rect=(0, 0.04, 1, 1))


def plot_recovery(recovery: pd.DataFrame) -> None:
    """
    Plot the error relative to the twin by steps after the shift.
    """
    _, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True)
    for row, shift in zip(axes, tconfig.SERIES_SHIFTS, strict=False):
        for ax, dataset in zip(row, tconfig.DATASETS, strict=False):
            for model in tconfig.MODELS:
                part = recovery[
                    (recovery["shift"] == shift)
                    & (recovery["dataset"] == dataset)
                    & (recovery["model"] == model)
                ]
                color, style, _ = STYLE[model]
                ax.plot(
                    part["step"],
                    part["ratio"],
                    color=color,
                    ls=style,
                    lw=1.5,
                    label=LABELS[model],
                )
            ax.axhline(1, color="k", lw=0.6)
            ax.axvline(tconfig.CONTEXT, color="k", lw=0.6, ls=":")
            ax.set_yscale("log")
            ax.set_title(f"{shift}, {dataset}", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("steps after the shift")
    for ax in axes[:, 0]:
        ax.set_ylabel("error / error without shift")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    plt.gcf().legend(handles, labels, loc="lower center", ncol=7)
    plt.tight_layout(rect=(0, 0.04, 1, 1))


def plot_families(question2: pd.DataFrame) -> None:
    """
    Plot the difference between the families with its interval.
    """
    _, ax = plt.subplots(figsize=(7, 3.2))
    names = [
        f"{s}, {p}" if s != p else s
        for s, p in zip(question2["shift"], question2["phase"], strict=False)
    ]
    y = np.arange(len(names))[::-1]
    ax.axvspan(
        -100 * tconfig.Q2_EQUIVALENCE,
        100 * tconfig.Q2_EQUIVALENCE,
        color="#eeeeee",
        label="equivalence range",
    )
    ax.errorbar(
        100 * question2["diff"],
        y,
        xerr=100
        * np.vstack(
            [
                question2["diff"] - question2["diff_low"],
                question2["diff_high"] - question2["diff"],
            ]
        ),
        fmt="o",
        color=_ORANGE,
        ms=8,
    )
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, names)
    ax.set_xlabel(
        "foundation minus classical degradation (points); negative = "
        "foundation better"
    )
    ax.legend(loc="best")
    plt.tight_layout()


def plot_alarm_tradeoff(sweep: pd.DataFrame, datasets: Sequence[str]) -> None:
    """
    Plot lead time against the measured false-alarm rate.
    """
    _, axes = plt.subplots(
        1, len(datasets), figsize=(3.4 * len(datasets), 3.2), sharey=True
    )
    for ax, dataset in zip(np.atleast_1d(axes), datasets, strict=False):
        for detector in tconfig.DETECTORS:
            part = sweep[
                (sweep["dataset"] == dataset) & (sweep["detector"] == detector)
            ].sort_values("target_fpr")
            ax.plot(
                100 * part["fpr"],
                part["mean_lead"],
                marker="o",
                color=DETECTOR_COLORS[detector],
                label=DETECTOR_LABELS[detector],
            )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(dataset)
        ax.set_xlabel("measured false alarms (%)")
    np.atleast_1d(axes)[0].set_ylabel("mean lead over rolling MAE (steps)")
    np.atleast_1d(axes)[0].legend()
    plt.tight_layout()


def plot_context(context: pd.DataFrame) -> None:
    """
    Plot the recovery of Chronos-Bolt by context length.
    """
    _, axes = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
    # One hue, from light to dark as the context grows.
    colors = ["#9ec5f4", "#5598e7", "#2a78d6", "#104281"]
    for ax, dataset in zip(axes, tconfig.DATASETS, strict=False):
        part = context[(context["dataset"] == dataset)]
        for color, (length, group) in zip(
            colors,
            part[part["shift"] == "covariate"].groupby("context"),
            strict=False,
        ):
            twin = part[
                (part["shift"] == "none") & (part["context"] == length)
            ].set_index("step")["mase"]
            ratio = group.set_index("step")["mase"] / twin / 2
            ax.plot(ratio.index, ratio, color=color, label=f"{length}")
        ax.axhline(1, color="k", lw=0.6)
        ax.set_title(dataset)
        ax.set_xlabel("steps after the shift")
    axes[0].set_ylabel("adjusted error ratio")
    axes[0].legend(title="context")
    plt.tight_layout()


def plot_retrain(summary: pd.DataFrame) -> None:
    """
    Plot the error of the policies against the number of retrains.
    """
    _, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    markers = {"never": "o", "schedule": "s", "alarm": "^"}
    for ax, shift in zip(axes, ("none",) + tconfig.SERIES_SHIFTS, strict=False):
        for policy, marker in markers.items():
            part = summary[
                (summary["shift"] == shift) & (summary["policy"] == policy)
            ]
            ax.scatter(
                part["retrains"],
                part["mase"],
                marker=marker,
                s=60,
                color=_BLUE,
                label=policy,
            )
            for _, row in part.iterrows():
                ax.annotate(
                    LABELS[row["model"]],
                    (row["retrains"], row["mase"]),
                    xytext=(5, 3),
                    textcoords="offset points",
                    fontsize=7,
                )
        ax.set_title(shift)
        ax.set_xlabel("retrains per series")
    axes[0].set_ylabel("MASE after the shift")
    axes[0].legend()
    plt.tight_layout()
