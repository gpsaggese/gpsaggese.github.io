"""Figure of the paper, drawn from the tables of `results_summary/`.

The figure computes no new statistic: `readout_rows` returns the rows it plots, read from the
tables of the frozen analyses of the two runs, so that a number of the figure can be traced to a
table.

Figure 1 (`readout.pdf`): the process model read as the mean and as the last of its step
rewards, on the first run (tables of `results_summary/`) and on the replication
(`results_summary/fresh/`).
- Panel A, shared top wrong answers: the lift at the top 10% of the finished wrong answers
  inside length bands, mean of the two pairs with a reward model, from
  `gpu_process_model_detail.csv` (mean) and `gpu_process_model_last_detail.csv` (last step).
- Panel B, accuracy at N = 25 with ranks over all the candidates of a problem, mean minus last
  step, from `gpu_process_followup.csv`: alone (the row `last minus mean, alone` with its sign
  changed), in a pair with each reward model, and the same pairs after the process score is
  shuffled among the wrong answers of each problem.
Intervals are the 95% intervals of the tables, over resamples of the problems.

    python -m tailcofool.experiments.paper_figures --out paper/figures
"""

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from . import common

# Two runs: a color and a marker each, so that the runs can be told apart without color.
RUNS = {
    "first run": ("", "First run (MATH-500)", "#257de0", "o"),
    "replication": ("fresh", "Replication (500 new problems)", "#f47230", "s"),
}
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
BAND = "#f3f3f3"
WIDTH = 6.5  # inches, the width of the text of the paper
HEIGHT = 3.3
BUDGET = 25
READOUT = "readout.pdf"
COLUMNS = ["run", "panel", "row", "estimate", "lo", "hi"]
TIMES = "×"
MINUS = "−"
# Panel A: label and suffix of the detail table of `process_model.py`.
LIFTS = (("Mean", ""), ("Last step", "_last"))
# Panel B: label, row of `gpu_process_followup.csv`, sign of the row and height of its line.
ACCURACY = (
    ("Alone", "last minus mean, alone", -1, 0.0),
    ("With 0.6B", "pair with 0.6B: mean minus last", 1, -1.0),
    ("With 8B", "pair with 8B: mean minus last", 1, -2.0),
    (
        "With 0.6B, shuffled",
        "pair with 0.6B, wrong shuffled: mean minus last",
        1,
        -3.7,
    ),
    (
        "With 8B, shuffled",
        "pair with 8B, wrong shuffled: mean minus last",
        1,
        -4.7,
    ),
)
# Panel B: the headings of its two blocks of rows and their heights.
BLOCKS = (
    ("As observed", 0.72),
    ("Process scores shuffled among the wrong answers", -2.98),
)


def readout_rows(summary):
    """The rows of Figure 1: `run`, `panel` (A or B), `row`, `estimate`, `lo`, `hi`."""
    rows = []
    for run, (folder, *_) in RUNS.items():
        source = Path(summary) / folder
        for label, tag in LIFTS:
            t = pd.read_csv(source / f"gpu_process_model{tag}_detail.csv")
            x = t[
                (t.readout == "lift")
                & (t.population == "finished")
                & (t.control == "length bands")
                & (t.level == "top 10%")
                & (t.group == "mixed pairs")
            ]
            if len(x) != 1:
                raise ValueError(
                    f"Expected one row of the lift of the mixed pairs in {source}"
                )
            r = x.iloc[0]
            rows.append((run, "A", label, r.estimate, r.lo, r.hi))
        t = pd.read_csv(source / "gpu_process_followup.csv")
        t = t[t.n == BUDGET].set_index("comparison")
        for label, name, sign, _ in ACCURACY:
            r = t.loc[name]
            lo, hi = sorted((sign * r.lo, sign * r.hi))
            rows.append((run, "B", label, sign * r["diff"], lo, hi))
    return pd.DataFrame(rows, columns=COLUMNS)


def _style(ax):
    ax.tick_params(axis="both", length=0, labelsize=8, labelcolor=MUTED, pad=4)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _points(ax, rows, heights, offset=0.17):
    """One marker with its interval per run, around the height of each row of `heights`."""
    for k, (run, (_, _, color, marker)) in enumerate(RUNS.items()):
        part = rows[rows.run == run].set_index("row")
        for label, y in heights.items():
            r = part.loc[label]
            at = y + offset * (1 - 2 * k)
            ax.plot([r.lo, r.hi], [at, at], color=color, linewidth=1.6)
            ax.plot(
                [r.estimate],
                [at],
                marker=marker,
                markersize=6,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
            yield run, label, r, at


def draw_readout(rows, path):
    """Draw Figure 1 from the rows of `readout_rows` and save it at `path`."""
    fig = Figure(figsize=(WIDTH, HEIGHT))
    left = fig.add_axes([0.115, 0.16, 0.25, 0.60])
    right = fig.add_axes([0.575, 0.16, 0.405, 0.60])
    for ax in (left, right):
        _style(ax)
    # Panel A.
    heights = {label: -1.6 * k for k, (label, _) in enumerate(LIFTS)}
    for _, _, r, at in _points(left, rows[rows.panel == "A"], heights):
        left.text(
            r.hi + 0.07,
            at,
            f"{r.estimate:.2f}{TIMES}",
            va="center",
            fontsize=7.5,
            color=INK,
        )
    left.axvline(1, color=MUTED, linewidth=1)
    left.set_xlim(0.9, 3.75)
    left.set_xticks([1, 2, 3], [f"1{TIMES}", f"2{TIMES}", f"3{TIMES}"])
    left.set_ylim(-2.3, 0.7)
    left.set_yticks(
        list(heights.values()), list(heights), fontsize=8.5, color=INK
    )
    left.set_xlabel(
        "Ratio to the permutation expectation", fontsize=8, color=MUTED
    )
    # Panel B.
    heights = {label: y for label, _, _, y in ACCURACY}
    list(_points(right, rows[rows.panel == "B"], heights))
    right.axhspan(-5.4, -3.2, facecolor=BAND, zorder=-2)
    right.axvline(0, color=MUTED, linewidth=1)
    right.set_xlim(-2.8, 2.8)
    ticks = [-2, -1, 0, 1, 2]
    signed = [f"{t:+d}".replace("-", MINUS) if t else "0" for t in ticks]
    right.set_xticks(ticks, signed)
    right.set_ylim(-5.4, 1.0)
    names = [label.replace(", shuffled", "") for label in heights]
    right.set_yticks(list(heights.values()), names, fontsize=8.5, color=INK)
    right.set_xlabel(
        "Points of accuracy; positive favors the mean", fontsize=8, color=MUTED
    )
    for text, y in BLOCKS:
        right.text(
            -0.40,
            y,
            text,
            transform=right.get_yaxis_transform(),
            fontsize=7.5,
            color=MUTED,
            style="italic",
            va="center",
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
        )
    for x, title in (
        (0.012, "A   Shared top wrong answers"),
        (0.40, f"B   Accuracy at N = {BUDGET}: mean minus last step"),
    ):
        fig.text(x, 0.85, title, fontsize=9.5, fontweight="bold", color=INK)
    handles = [
        Line2D(
            [],
            [],
            color=color,
            marker=marker,
            markersize=6,
            linewidth=1.6,
            markeredgecolor="white",
        )
        for _, _, color, marker in RUNS.values()
    ]
    fig.legend(
        handles,
        [label for _, label, _, _ in RUNS.values()],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
        fontsize=8.5,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.6,
        labelcolor=INK,
    )
    fig.savefig(path, facecolor="white", metadata={"CreationDate": None})


def make(summary, out):
    """Write the figure in the folder `out` from the tables of `summary`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = readout_rows(summary)
    draw_readout(rows, out / READOUT)
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True, help="folder of the figure")
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the tables",
    )
    a = ap.parse_args()
    rows = make(a.summary, a.out)
    print(rows.round(3).to_string(index=False))
    print(f"wrote {READOUT} to {a.out}")


if __name__ == "__main__":
    main()
