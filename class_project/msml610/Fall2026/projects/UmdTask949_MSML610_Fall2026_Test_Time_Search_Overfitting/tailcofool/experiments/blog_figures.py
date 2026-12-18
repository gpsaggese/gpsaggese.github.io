"""Figures of the blog post, drawn from the tables of `results_summary/`.

The post is `tailcofool.blog.md` in the project directory. Each figure has a
function that returns the rows it plots, read from a committed table, and a
function that draws them, so that a number of a figure can be traced to a table.
No figure computes a new statistic.

- Figure 1 (`lift_groups`): mean lift at the top 10% of groups of pairs of
  verifiers on the released Weaver scores, from `h2_contrasts.csv`. The figure
  has 6 of the 11 groups of that table.
- Figure 2 (`reading_lifts`): lift at the top 10% on the replication, for the
  reward pair and for the mixed pairs with the process model read by its last
  step and by its mean, from `fresh/gpu_process_model_last_detail.csv` and
  `fresh/gpu_process_model_detail.csv`.
- Figure 3 (`partner_gains`): change in accuracy at N = 25 on the replication
  when a reward model joins the process model, for the two readings, with the
  95% intervals of `fresh/gpu_process_followup.csv`.

    python -m tailcofool.experiments.blog_figures --out tailcofool.blog.md.figs
"""

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath

from . import common

# Colors of the two kinds of selectors, and of the text and the rules.
OUTCOME = "#257de0"  # every verifier scores the whole answer
PROCESS = "#f47230"  # at least one verifier scores each step
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
PAIR_KINDS = {
    OUTCOME: "Both verifiers score the whole answer (outcome)",
    PROCESS: "At least one verifier scores each step (process)",
}
# A white box behind a value, so that no rule crosses its digits.
BOX = {"fc": "white", "ec": "none", "pad": 1.5}
DPI = 200
WIDTH = 7.2  # inches
# Subtitle of the figures 1 and 2, before the name of their data.
SHARED = (
    "How often two verifiers both rank the same wrong answer in their top 10%"
)
# Folder of the tables of the replication inside the folder of the tables.
FRESH = "fresh"
BUDGET = 25
# The minus sign of the labels of a figure.
MINUS = "\u2212"
FIGURES = {
    1: "fig1.lift_by_group.png",
    2: "fig2.shared_mistakes_by_reading.png",
    3: "fig3.partner_gain.png",
}
# Figure 1: code of the group in `h2_contrasts.csv`, label, and kind.
GROUPS = (
    ("C3", "Same training recipe,\ndifferent base model family", OUTCOME),
    ("C2b-ORM", "Fine-tuned from the\nsame reward model", OUTCOME),
    ("C5b", "Different family,\nno recorded shared data", OUTCOME),
    ("C2", "Same base model, different\nlineage (the exception)", OUTCOME),
    ("C5", "One scores the whole answer,\none scores each step", PROCESS),
    ("C5c", "Both score each step,\ndifferent groups", PROCESS),
)
# Figure 2: label of the reward pair, then label of each reading of the process
# model and suffix of its detail table of `process_model.py`.
REWARD_PAIR = "Two outcome verifiers"
READINGS = (
    ("Outcome and process verifier,\nlast step score", "_last"),
    ("Outcome and process verifier,\nmean of the step scores", ""),
)
# Figure 3: name of the partner in `gpu_process_followup.csv`, and its heading.
PARTNERS = (
    ("0.6B", "Adding the small verifier (0.6B)"),
    ("8B", "Adding the large verifier (8B)"),
)
# Figure 3: name of the reading in `gpu_process_followup.csv`, and its label.
SUMMARIES = (
    ("mean", "Mean of the step scores"),
    ("last", "Last step score"),
)


def lift_groups(summary):
    """Rows of figure 1: `label`, `kind`, `lift` and `pairs` of each group."""
    table = pd.read_csv(Path(summary) / "h2_contrasts.csv")
    table = table[table["q"] == 0.9]
    code = table["contrast"].str.split(" ", n=1).str[0]
    rows = []
    for key, label, kind in GROUPS:
        row = table[code == key].iloc[0]
        rows.append(
            {
                "label": label,
                "kind": kind,
                "lift": float(row["mean_lift"]),
                "pairs": int(row["n_pairs"]),
            }
        )
    return pd.DataFrame(rows)


def _mixed_lift(table):
    """The row of a detail table of `process_model.py` with the lift of the
    mixed pairs at the top 10% of the finished wrong answers inside length
    bands."""
    keep = (
        (table["readout"] == "lift")
        & (table["population"] == "finished")
        & (table["control"] == "length bands")
        & (table["level"] == "top 10%")
        & (table["group"] == "mixed pairs")
    )
    if keep.sum() != 1:
        raise ValueError("Expected one row of the lift of the mixed pairs")
    return table[keep].iloc[0]


def reading_lifts(summary):
    """Rows of figure 2: `label`, `kind` and `lift` of the reward pair and of
    the mixed pairs with each reading of the process model, on the
    replication."""
    source = Path(summary) / FRESH
    rows = []
    for label, tag in READINGS:
        table = pd.read_csv(source / f"gpu_process_model{tag}_detail.csv")
        row = _mixed_lift(table)
        rows.append(
            {"label": label, "kind": PROCESS, "lift": float(row["estimate"])}
        )
    # The lift of the reward pair is the same in the two tables: take the last.
    pair = {
        "label": REWARD_PAIR,
        "kind": OUTCOME,
        "lift": float(row["reward_pair"]),
    }
    return pd.DataFrame([pair] + rows)


def partner_gains(summary):
    """Rows of figure 3: `partner`, `reading`, and the `gain` in points of
    accuracy at N = 25 with its interval `lo`, `hi`, on the replication."""
    table = pd.read_csv(Path(summary) / FRESH / "gpu_process_followup.csv")
    table = table[table["n"] == BUDGET].set_index("comparison")
    rows = []
    for partner, heading in PARTNERS:
        for reading, label in SUMMARIES:
            row = table.loc[f"gain from adding {partner}: {reading}"]
            rows.append(
                {
                    "partner": heading,
                    "reading": label,
                    "gain": float(row["diff"]),
                    "lo": float(row["lo"]),
                    "hi": float(row["hi"]),
                }
            )
    return pd.DataFrame(rows)


def _figure(height):
    """A figure of the width of the post with its own canvas."""
    fig = Figure(figsize=(WIDTH, height), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)


def _corner(ax, points=3.0):
    """The radius of the rounded end of a bar, in the units of each axis."""
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    pixels = points * ax.figure.dpi / 72
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return pixels * abs(x1 - x0) / box.width, pixels * abs(y1 - y0) / box.height


def _bar(ax, center, value, thickness, color, horizontal):
    """A bar from 0 to `value`, square at the baseline and rounded at the end."""
    rx, ry = _corner(ax)
    along, across = (rx, ry) if horizontal else (ry, rx)
    sign = 1 if value >= 0 else -1
    along = min(along, abs(value)) * sign
    across = min(across, thickness / 2)
    lo, hi = center - thickness / 2, center + thickness / 2
    points = [
        (0, lo),
        (value - along, lo),
        (value, lo),
        (value, lo + across),
        (value, hi - across),
        (value, hi),
        (value - along, hi),
        (0, hi),
        (0, lo),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    if not horizontal:
        points = [(b, a) for a, b in points]
    ax.add_patch(
        PathPatch(MplPath(points, codes), fc=color, ec="none", zorder=3)
    )


def _reference(ax, value, horizontal_bars):
    """A dashed rule at a reference value, across the bars."""
    line = ax.axvline if horizontal_bars else ax.axhline
    line(value, color=MUTED, lw=1.1, dashes=(4, 3), zorder=4)


def _titles(fig, title, subtitle, top):
    fig.text(0.02, top, title, fontsize=12, color=INK, weight="bold", va="top")
    fig.text(
        0.02, top - 0.075, subtitle, fontsize=9, color=MUTED, va="top", wrap=True
    )


def _legend(fig, kinds, y):
    handles = [
        Patch(fc=color, ec="none", label=text) for color, text in kinds.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.012, y),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        labelcolor=MUTED,
        handlelength=1.0,
        handleheight=0.9,
        columnspacing=1.6,
    )


def _signed(value, digits=0):
    """A number with its sign, and 0 without a sign."""
    text = f"{value:+.{digits}f}"
    if float(text) == 0:
        return text[1:]
    return text.replace("-", MINUS)


def _lift_bars(rows, path, height, box, limit, top, title, subtitle):
    """Horizontal bars of the lift of each row, with the reference of 1."""
    fig = _figure(height)
    ax = fig.add_axes(box)
    _style(ax)
    # A wider gap separates the two kinds of rows.
    first = rows["kind"].iloc[0]
    slots = [
        i + (0.5 if kind != first else 0) for i, kind in enumerate(rows["kind"])
    ]
    ax.set_xlim(0, limit)
    ax.set_ylim(max(slots) + 0.6, -0.6)
    ax.set_xticks(range(limit + 1))
    ax.set_yticks(slots, rows["label"], fontsize=9, color=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel(
        "Shared top wrong answers, as a multiple of chance",
        fontsize=9,
        color=MUTED,
        labelpad=6,
    )
    for slot, row in zip(slots, rows.itertuples()):
        _bar(ax, slot, row.lift, 0.46, row.kind, horizontal=True)
        ax.annotate(
            f"{row.lift:.2f}",
            (row.lift, slot),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
            bbox=BOX,
            zorder=5,
        )
    _reference(ax, 1, horizontal_bars=True)
    ax.annotate(
        "Independent verifiers: 1",
        (1, -0.6),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
        color=MUTED,
        annotation_clip=False,
    )
    _titles(fig, title, subtitle, top)
    _legend(fig, PAIR_KINDS, top - 0.11)
    fig.savefig(path, dpi=DPI, facecolor="white")


def draw_lift(rows, path):
    """Figure 1: horizontal bars of the mean lift of each group."""
    _lift_bars(
        rows,
        path,
        4.3,
        (0.36, 0.13, 0.60, 0.62),
        6,
        0.975,
        "Outcome verifiers share their top mistakes",
        f"{SHARED} (Weaver scores, 8 files)",
    )


def draw_readings(rows, path):
    """Figure 2: horizontal bars of the lift of the reward pair and of the
    mixed pairs with each reading of the process model."""
    _lift_bars(
        rows,
        path,
        3.3,
        (0.36, 0.17, 0.60, 0.50),
        7,
        0.97,
        "The last step score shares more mistakes with a partner",
        f"{SHARED} (500 new problems)",
    )


def draw_gains(rows, path):
    """Figure 3: the gain from each partner with its interval, one row per
    reading of the process model."""
    fig = _figure(3.9)
    ax = fig.add_axes((0.36, 0.15, 0.60, 0.58))
    _style(ax)
    # A wider gap separates the two partners, with room for a heading.
    size = len(SUMMARIES)
    slots = [i + 1.1 * (i // size) for i in range(len(rows))]
    ax.set_xlim(-3, 3)
    ax.set_ylim(max(slots) + 0.6, -1.25)
    ticks = range(-3, 4)
    ax.set_xticks(ticks, [_signed(tick) for tick in ticks])
    ax.set_yticks(slots, rows["reading"], fontsize=9, color=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel(
        "Change in accuracy, in points (lines: 95% intervals)",
        fontsize=9,
        color=MUTED,
        labelpad=6,
    )
    for slot, row in zip(slots, rows.itertuples()):
        ax.plot(
            [row.lo, row.hi],
            [slot, slot],
            color=PROCESS,
            lw=2,
            solid_capstyle="round",
            zorder=4.5,
        )
        # A white ring keeps the marker apart from its line.
        ax.plot(
            [row.gain],
            [slot],
            marker="o",
            ms=9,
            color=PROCESS,
            mec="white",
            mew=1.5,
            zorder=5,
        )
        ax.annotate(
            _signed(row.gain, 2),
            (row.hi, slot),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
            bbox=BOX,
            zorder=6,
        )
    for slot, heading in zip(slots[::size], rows["partner"][::size]):
        ax.annotate(
            heading,
            (0, slot - 0.78),
            xycoords=("figure fraction", "data"),
            xytext=(14, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
            weight="bold",
            annotation_clip=False,
        )
    _reference(ax, 0, horizontal_bars=True)
    ax.annotate(
        "No change: 0",
        (0, -1.25),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
        color=MUTED,
        annotation_clip=False,
    )
    _titles(
        fig,
        "A partner helps the mean more than the last step",
        "Change in accuracy at 25 samples when an outcome verifier joins the"
        " process verifier (500 new problems)",
        0.975,
    )
    fig.savefig(path, dpi=DPI, facecolor="white")


def make(summary, out):
    """Draw the three figures into `out` and return their paths."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {number: out / name for number, name in FIGURES.items()}
    draw_lift(lift_groups(summary), paths[1])
    draw_readings(reading_lifts(summary), paths[2])
    draw_gains(partner_gains(summary), paths[3])
    return paths


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the tables",
    )
    ap.add_argument(
        "--out",
        default=str(common.ROOT / "tailcofool.blog.md.figs"),
        help="folder of the figures",
    )
    a = ap.parse_args()
    for path in make(a.summary, a.out).values():
        print(path)


if __name__ == "__main__":
    main()
