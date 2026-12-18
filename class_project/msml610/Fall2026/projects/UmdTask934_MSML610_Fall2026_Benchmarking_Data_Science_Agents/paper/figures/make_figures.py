"""
Generate the figures referenced from `paper.tex`.

Every figure is drawn by a plotting function of `benchmarking_agents_utils.py`
from the committed data in `data/`, so the paper and the notebooks show the
same results.

Run from the `paper` directory, inside the project Docker image:
> python figures/make_figures.py
"""

import os
import sys

import matplotlib
import matplotlib.transforms as mtransforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# The project directory holds the utilities and the data.
_PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
_FIG_DIR = os.path.join(_PROJECT_DIR, "paper", "figures")
sys.path.append(_PROJECT_DIR)

import benchmarking_agents_utils as bagutil  # noqa: E402

# One overall split per benchmark, as in Part 2 of the example notebook.
_SPLITS = {
    "swe_bench": "verified",
    "gaia": "test",
    "mle_bench": "main",
    "dsbench": "data_analysis",
}


def _save(ax: "matplotlib.axes.Axes", name: str) -> None:
    """
    Save the figure of `ax` under `paper/figures/`.

    :param ax: axes to save
    :param name: file name, e.g. `fig_taxonomy.png`
    """
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG_DIR, name), dpi=150)
    plt.close(fig)
    print("Wrote", name)


def _spread_labels(ax: "matplotlib.axes.Axes") -> None:
    """
    Move the point labels of `ax` so that they overlap no label and no point.

    Labels are placed from top to bottom. Each label takes the first
    candidate offset whose box is free; a label placed away from its point
    gets a thin leader line.

    :param ax: axes whose `annotate()` labels are moved in place
    """
    fig = ax.get_figure()
    renderer = fig.canvas.get_renderer()
    labels = [child for child in ax.texts if hasattr(child, "xy")]
    # The points are obstacles too: a square of 10 pixels around each.
    placed = []
    for label in labels:
        x, y = ax.transData.transform(label.xy)
        placed.append(mtransforms.Bbox([[x - 5, y - 5], [x + 5, y + 5]]))
    # Offsets in points, tried in order: next to the point, then further away.
    near = [(6, 3), (-6, 3), (6, -11), (-6, -11)]
    far = [
        (sign * dx, dy)
        for dy in (14, -14, 24, -24, 34, -34)
        for dx in (8, 24)
        for sign in (1, -1)
    ]
    labels.sort(key=lambda label: -label.xy[1])
    for label in labels:
        for dx, dy in near + far:
            label.set_position((dx, dy))
            label.set_ha("left" if dx >= 0 else "right")
            box = label.get_window_extent(renderer).expanded(1.04, 1.1)
            if not any(box.overlaps(other) for other in placed):
                break
        placed.append(box)
        if (dx, dy) in far:
            # Draw the leader line to the near end of the label.
            ax.annotate(
                "",
                xy=label.xy,
                xytext=(dx, dy + 4),
                textcoords="offset points",
                arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.6},
            )


def _main() -> None:
    os.chdir(_PROJECT_DIR)
    scores = pd.read_csv(
        "data/scores.csv.gz", keep_default_na=False, na_values=[""]
    )
    # Figure 1: tools each benchmark requires.
    taxonomy = bagutil.load_taxonomy("data/taxonomy.csv")
    _save(bagutil.plot_taxonomy_heatmap(taxonomy), "fig_taxonomy.png")
    # Figure 2: pairwise Spearman correlations, best agent per model.
    model_scores = bagutil.get_model_scores(scores, splits=_SPLITS, agg="max")
    corr = bagutil.compute_rank_correlations(
        model_scores, min_n=5, n_boot=1000, seed=0
    )
    _save(bagutil.plot_correlation_heatmap(corr), "fig_correlation.png")
    # Figure 3: models shared by SWE-bench Verified and GAIA test.
    ax = bagutil.plot_capability_scatter(model_scores, x="swe_bench", y="gaia")
    _spread_labels(ax)
    _save(ax, "fig_swe_gaia_scatter.png")
    # Figure 4: adapted GAIA audit against the published reference.
    audit = bagutil.summarize_audit_results("data/audit/gaia_audit.csv").iloc[0]
    ref_low, ref_high = bagutil.wilson_interval(16, 53)
    comparison = pd.DataFrame(
        {
            "label": [
                "2024 Llama-3-70B reference (16/53)",
                f"Adapted gpt-oss-120b audit ({int(audit.n_correct)}/"
                f"{int(audit.n_questions)})",
            ],
            "accuracy": [16 / 53, audit.accuracy],
            "ci_low": [ref_low, audit.ci_low],
            "ci_high": [ref_high, audit.ci_high],
        }
    )
    _save(bagutil.plot_audit_comparison(comparison), "fig_audit.png")


if __name__ == "__main__":
    _main()
