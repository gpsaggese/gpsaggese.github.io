"""
Redraw the four figures of the paper with the legend on top, in a single row.

The figures are drawn by the functions of `tsshift/plots.py`, from the stored
tables of `results/tables/` and from the local data of Fig. 1. Only the position
of the legend changes: the data, the axes, and the styles are the same as in
`results/figures/`.

Usage, from the root of the project repo:
> python paper/make_figs.py paper/figs
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.plots as tplots


def _legend_on_top() -> None:
    """
    Move all the legends of the current figure into one row above it.
    """
    fig = plt.gcf()
    handles: list = []
    labels: list = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            ax_handles, ax_labels = ax.get_legend_handles_labels()
            handles += ax_handles
            labels += ax_labels
            legend.remove()
    for legend in list(fig.legends):
        handles += [h for h in legend.legend_handles if h is not None]
        labels += [t.get_text() for t in legend.get_texts()]
        legend.remove()
    # Tight layout first, without the old room for a bottom legend.
    plt.tight_layout()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(labels),
        frameon=False,
    )


def _save(out_dir: Path, name: str) -> None:
    _legend_on_top()
    plt.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    plt.close("all")


def main() -> None:
    out_dir = Path(sys.argv[1])
    tables = tconfig.TABLES_DIR
    tplots.set_style()
    # Fig. 1: the same task as `experiments/run_analysis.py`.
    task = tbackte.make_tasks("energy")[8]
    tplots.plot_shifts(task)
    _save(out_dir, "shifts_energy")
    # Fig. 2.
    degradation = pd.read_csv(tables / "degradation.csv")
    tplots.plot_curves(degradation, phase="settled")
    _save(out_dir, "curves_settled")
    # Fig. 3.
    tplots.plot_families(pd.read_csv(tables / "q2_families_real.csv"))
    _save(out_dir, "families")
    # Fig. 4.
    sweep = pd.read_csv(tables / "q3_sweep.csv")
    tplots.plot_alarm_tradeoff(sweep, tconfig.DATASETS)
    _save(out_dir, "alarms")


if __name__ == "__main__":
    main()
