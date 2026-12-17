"""
Load result rows from `run_lib`, summarize them and plot recall.

Import as:

import analysis_lib as analib
"""

import logging
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_LOG = logging.getLogger(__name__)

# Sequential blue steps, light to dark, one per document length (short to
# long), so longer documents read as "more".
_L_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
_TEXT = "#52514e"
_GRID = "#e4e3df"


def load_results(*paths: str) -> pd.DataFrame:
    """
    Return the answered rows of one or more results JSONL files.

    Adds a `task` column: the mode, plus the answer format in the fix modes,
    e.g. "list", "fix (edits)", "fix (rewrite)", prefixed by the rule when it
    is not bare_except ("docstring_params: list"). Rows asked the same request
    in several files (same cache key) are kept once.
    """
    df = pd.concat(
        [pd.read_json(p, lines=True) for p in paths], ignore_index=True
    )
    df = df[df["status"] == "ok"].drop_duplicates("key").reset_index(drop=True)
    fmt = df["fmt"] if "fmt" in df else pd.Series([None] * len(df))
    df["task"] = [
        m if pd.isna(f) else f"{m} ({f})" for m, f in zip(df["mode"], fmt)
    ]
    # Rows from before the rule column are bare_except.
    rule = df["rule"].fillna("bare_except") if "rule" in df else "bare_except"
    df["rule"] = rule
    df["task"] = [
        t if r == "bare_except" else f"{r}: {t}"
        for t, r in zip(df["task"], df["rule"])
    ]
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return mean recall, FP rate and other rates per (task, N, L).
    """
    df = df.assign(
        n_broken=df["broken_sites"].map(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        if "broken_sites" in df
        else 0,
        parses=df["parses"].astype(float) if "parses" in df else float("nan"),
    )
    summary = (
        df.groupby(["task", "n", "L"])
        .agg(
            docs=("recall", "size"),
            recall=("recall", "mean"),
            fp_rate=("fp_rate", "mean"),
            all_fixed=("all_fixed", "mean"),
            answer_ok=("answer_ok", "mean"),
            parses=("parses", "mean"),
            broken_sites=("n_broken", "sum"),
            kept_ratio=("kept_ratio", "mean"),
            truncated=("truncated", "mean"),
            input_tokens=("input_tokens", "sum"),
            output_tokens=("output_tokens", "sum"),
        )
        .reset_index()
    )
    return summary


def plot_recall_vs_n(df: pd.DataFrame, out_png: str, title: str) -> None:
    """
    Plot mean recall against N, one line per L, one panel per task.

    Each document's recall is drawn as a small dot behind the mean.
    """
    order = [
        "list",
        "fix (edits)",
        "fix (rewrite)",
        "oracle_fix (edits)",
        "oracle_fix (rewrite)",
    ]
    present = set(df["task"])
    modes: List[str] = [t for t in order if t in present]
    modes += sorted(present - set(order))
    ls = sorted(df["L"].unique())
    ns = sorted(df["n"].unique())
    x_of = {n: i for i, n in enumerate(ns)}
    # Spread the steps evenly over the ramp so lines stay distinct.
    step = (len(_L_COLORS) - 1) / max(len(ls) - 1, 1)
    colors = [_L_COLORS[round(i * step)] for i in range(len(ls))]
    fig, axes = plt.subplots(
        1,
        len(modes),
        figsize=(4.2 * len(modes), 3.6),
        sharey=True,
        squeeze=False,
    )
    for ax, mode in zip(axes[0], modes):
        sub = df[df["task"] == mode]
        for k, (color, n_lines) in enumerate(zip(colors, ls)):
            # Shift each L a little so equal values do not hide each other.
            dx = (k - (len(ls) - 1) / 2) * 0.08
            cell = sub[sub["L"] == n_lines]
            xs = [x_of[n] + dx for n in cell["n"]]
            ax.scatter(
                xs, cell["recall"], s=10, color=color, alpha=0.35, linewidths=0
            )
            mean = cell.groupby("n")["recall"].mean()
            ax.plot(
                [x_of[n] + dx for n in mean.index],
                mean.values,
                color=color,
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=f"L = {n_lines:,}",
            )
        ax.set_title(
            mode.replace("_", "-"), color=_TEXT, fontsize=11, loc="left"
        )
        ax.set_xticks(range(len(ns)))
        ax.set_xlim(-0.5, len(ns) - 0.5)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("N (violations in the document)", color=_TEXT)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_GRID)
        ax.tick_params(colors=_TEXT)
    axes[0][0].set_ylabel("recall", color=_TEXT)
    # One legend entry per L, from whichever panels have it, short to long.
    by_label = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            by_label.setdefault(lab, h)
    labels = [
        f"L = {n_lines:,}" for n_lines in ls if f"L = {n_lines:,}" in by_label
    ]
    handles = [by_label[lab] for lab in labels]
    fig.suptitle(title, color="#0b0b0b", fontsize=12, x=0.01, ha="left")
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=len(ls),
        loc="upper left",
        bbox_to_anchor=(0.0, 0.94),
        labelcolor=_TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out_png, dpi=200, facecolor="white")
    plt.close(fig)


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Summarize and plot a run.")
    parser.add_argument(
        "results", nargs="+", help="JSONL files written by run_lib.py"
    )
    parser.add_argument("--png", required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    df = load_results(*args.results)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summarize(df).round(3).to_string(index=False))
    plot_recall_vs_n(df, args.png, args.title)
    print(f"Wrote {args.png}")


if __name__ == "__main__":
    _main()
