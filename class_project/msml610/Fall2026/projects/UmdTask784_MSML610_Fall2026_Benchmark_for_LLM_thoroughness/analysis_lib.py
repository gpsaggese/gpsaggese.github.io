"""
Load result rows from `run_lib`, summarize them and plot recall.

Plots:
- recall against N, one line per L (`plot_recall_vs_n`)
- recall against L, one line per N, with 95% bootstrap intervals over
  documents (`plot_recall_vs_length`, the E1 surface)
- missed violations by tenth of the document, one bar per N
  (`plot_miss_positions`)
- E2: recall of sites before and after moving the end of the document to
  the front (`plot_rotation`)
- E3: recall and thinking per effort level (`plot_effort`)
- E4: recall and list price of one call against pieces (`plot_chunking`)

Import as:

import analysis_lib as analib
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_LOG = logging.getLogger(__name__)

# Sequential blue steps, light to dark, one per document length (short to
# long), so longer documents read as "more".
_L_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
# The same ramp for N (few to many violations), without the lightest step so
# thin lines keep contrast on white. Markers and hatches also tell N apart,
# so the plots do not depend on color alone.
_N_COLORS = ["#5598e7", "#2a78d6", "#1c5cab", "#104281"]
_N_MARKERS = ["o", "s", "^", "D"]
_N_HATCHES = ["", "////", "\\\\\\\\", "xx"]
_TEXT = "#52514e"
_GRID = "#e4e3df"
# Parts of the document in the miss-position table (tenths).
_N_PARTS = 10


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
    df["base_task"] = df["task"]
    # Variants of a cell stay apart: rotated documents (E2), effort levels
    # (E3), pieces (E4) and self-report prompts (B1) get their own task, e.g.
    # "list, rotated 0.4". `base_task` keeps the name without the variant.
    if "rotate" in df:
        df["task"] = [
            t if pd.isna(r) else f"{t}, rotated {r:g}"
            for t, r in zip(df["task"], df["rotate"])
        ]
    if "effort" in df:
        df["task"] = [
            t if pd.isna(e) else f"{t}, effort {e}"
            for t, e in zip(df["task"], df["effort"])
        ]
    if "chunk_lines" in df:
        df["task"] = [
            t if pd.isna(c) else f"{t}, pieces of {int(c):,} lines"
            for t, c in zip(df["task"], df["chunk_lines"])
        ]
    if "self_report" in df:
        df["task"] = [
            f"{t}, self-report" if pd.notna(s) and bool(s) else t
            for t, s in zip(df["task"], df["self_report"])
        ]
    return df


def _is_set(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Return where a variant column is set (True for self_report).
    """
    if column not in df:
        return pd.Series(False, index=df.index)
    if column == "self_report":
        return df[column].fillna(False).astype(bool)
    return df[column].notna()


def _is_plain(df: pd.DataFrame, *, keep: Sequence[str] = ()) -> pd.Series:
    """
    Return where no variant is set, except the columns in `keep`.
    """
    plain = pd.Series(True, index=df.index)
    for column in ("rotate", "effort", "chunk_lines", "self_report"):
        if column not in keep:
            plain &= ~_is_set(df, column)
    return plain


# Claude Haiku 5.5 list prices in $ per million tokens (Anthropic's pricing
# page): one rate for prompts up to 100,000 input tokens, a higher one above.
_PRICES = {
    "claude-haiku-5-5": {
        "step": 100_000,
        "small": (0.10, 0.50),
        "large": (0.50, 2.50),
    }
}


def call_cost(
    model: str, input_tokens: float, output_tokens: float
) -> Optional[float]:
    """
    Return the list price in $ of one call, or None for a model without
    prices here.
    """
    price = _PRICES.get(model)
    if price is None:
        return None
    big = input_tokens > price["step"]
    rate_in, rate_out = price["large"] if big else price["small"]
    return (input_tokens * rate_in + output_tokens * rate_out) / 1e6


def row_cost(row: pd.Series) -> Optional[float]:
    """
    Return the list price in $ of a row, piece by piece for chunked rows.
    """
    pieces = row.get("piece_input_tokens")
    if isinstance(pieces, list):
        costs = [
            call_cost(row["model"], i, o)
            for i, o in zip(pieces, row["piece_output_tokens"])
        ]
        return None if None in costs else sum(costs)
    return call_cost(row["model"], row["input_tokens"], row["output_tokens"])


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


# #############################################################################
# E1: recall against L, and where the misses are
# #############################################################################


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """
    Return (mean, low, high): the mean and its percentile bootstrap interval.

    The values are resampled with replacement `n_boot` times. NaN values are
    dropped, and an empty input gives three NaN.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    alpha = (1 - level) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(arr.mean()), float(low), float(high)


def summarize_by_length(
    df: pd.DataFrame, *, n_boot: int = 10_000, seed: int = 0
) -> pd.DataFrame:
    """
    Return recall per (model, task, N, L) with its 95% bootstrap interval.

    The interval resamples the documents of the cell. The table also has the
    mean FP rate, the share of truncated answers, and the sites and misses
    summed over the documents.
    """
    rows = []
    keys = ["model", "task", "n", "L"]
    for (model, task, n, n_lines), cell in df.groupby(keys, sort=True):
        mean, low, high = bootstrap_mean_ci(
            cell["recall"], n_boot=n_boot, seed=seed
        )
        rows.append(
            {
                "model": model,
                "task": task,
                "n": n,
                "L": n_lines,
                "docs": len(cell),
                "recall": mean,
                "recall_low": low,
                "recall_high": high,
                "fp_rate": cell["fp_rate"].mean(),
                "truncated": cell["truncated"].astype(float).mean(),
                "sites": int(cell["n_sites"].sum()),
                "missed": int(cell["missed_lines"].map(len).sum()),
            }
        )
    return pd.DataFrame(rows)


def _part(position: float) -> int:
    """
    Return the 0-based tenth of a position in (0, 1], the end in the last.
    """
    return min(int(position * _N_PARTS), _N_PARTS - 1)


def miss_position_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return sites, misses and recall per tenth of the document, per cell.

    A site's position is its line / the document's lines, so tenth 1 is the
    start of the document and tenth 10 the end.
    """
    rows = []
    keys = ["model", "task", "n", "L"]
    for (model, task, n, n_lines), cell in df.groupby(keys, sort=True):
        sites = [0] * _N_PARTS
        missed = [0] * _N_PARTS
        for hits, misses, doc_lines in zip(
            cell["hit_lines"], cell["missed_lines"], cell["doc_lines"]
        ):
            for line in hits:
                sites[_part(line / doc_lines)] += 1
            for line in misses:
                part = _part(line / doc_lines)
                sites[part] += 1
                missed[part] += 1
        for part in range(_N_PARTS):
            rows.append(
                {
                    "model": model,
                    "task": task,
                    "n": n,
                    "L": n_lines,
                    "tenth": part + 1,
                    "sites": sites[part],
                    "missed": missed[part],
                    "recall": 1 - missed[part] / sites[part]
                    if sites[part]
                    else None,
                }
            )
    return pd.DataFrame(rows)


def _panel_title(task: str) -> str:
    """
    Return a panel title, e.g. "bare except (list)" for the task "list".
    """
    rule, _, mode = task.rpartition(": ")
    rule = rule or "bare_except"
    return f"{rule.replace('_', ' ')} ({mode.replace('_', '-')})"


def _n_styles(ns: Sequence[int]) -> Dict[int, Tuple[str, str, str]]:
    """
    Return {N: (color, marker, hatch)}, so each N looks the same in every
    panel.
    """
    step = (len(_N_COLORS) - 1) / max(len(ns) - 1, 1)
    styles = {}
    for i, n in enumerate(sorted(ns)):
        k = round(i * step)
        styles[n] = (_N_COLORS[k], _N_MARKERS[i % 4], _N_HATCHES[i % 4])
    return styles


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_TEXT)


def _finish(
    fig: plt.Figure,
    axes: List[plt.Axes],
    title: str,
    out: str,
    *,
    order: Optional[List[str]] = None,
) -> None:
    """
    Add the title and one legend over all panels, and save.

    :param order: legend labels in order; defaults to "N = ..." labels
        sorted by N
    """
    by_label: Dict[str, object] = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            by_label.setdefault(label, handle)
    if order is None:
        labels = sorted(by_label, key=lambda x: int(x.split("= ")[1]))
    else:
        labels = [x for x in order if x in by_label]
    fig.suptitle(title, color="#0b0b0b", fontsize=12, x=0.01, ha="left")
    fig.legend(
        [by_label[x] for x in labels],
        labels,
        frameon=False,
        ncol=len(labels),
        loc="upper left",
        bbox_to_anchor=(0.0, 0.94),
        labelcolor=_TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def _tasks(df: pd.DataFrame) -> List[str]:
    return sorted(df["task"].unique(), key=lambda t: (t != "list", t))


def plot_recall_vs_length(
    df: pd.DataFrame,
    out_png: str,
    title: str,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Plot recall against L (log scale), one line per N, one panel per task.

    Each point is the mean over the cell's documents, with its 95% bootstrap
    interval. Each document's recall is a faint dot behind it. Each line is
    labeled at its right end.

    :return: the plotted table (`summarize_by_length`)
    :raises ValueError: if the rows come from more than one model
    """
    if df["model"].nunique() > 1:
        raise ValueError("Plot one model at a time")
    summary = summarize_by_length(df, n_boot=n_boot, seed=seed)
    styles = _n_styles(summary["n"].unique())
    tasks = _tasks(summary)
    fig, axes = plt.subplots(
        1,
        len(tasks),
        figsize=(4.6 * len(tasks), 3.6),
        sharey=True,
        squeeze=False,
    )
    for ax, task in zip(axes[0], tasks):
        sub = summary[summary["task"] == task]
        docs = df[df["task"] == task]
        ns = sorted(sub["n"].unique())
        ends = []
        for k, n in enumerate(ns):
            color, marker, _ = styles[n]
            cell = sub[sub["n"] == n].sort_values("L")
            # Shift each N a little (in log space) so equal values stay visible.
            shift = 2 ** ((k - (len(ns) - 1) / 2) * 0.06)
            dots = docs[docs["n"] == n]
            ax.scatter(
                dots["L"] * shift,
                dots["recall"],
                s=10,
                color=color,
                alpha=0.3,
                linewidths=0,
            )
            yerr = [
                cell["recall"] - cell["recall_low"],
                cell["recall_high"] - cell["recall"],
            ]
            ax.errorbar(
                cell["L"] * shift,
                cell["recall"],
                yerr=yerr,
                color=color,
                linewidth=2,
                elinewidth=1.2,
                capsize=3,
                marker=marker,
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=f"N = {n}",
            )
            # Only lines that reach the longest L get a direct label, so a
            # label never sits on another line (the legend names the rest).
            if cell["L"].iloc[-1] == sub["L"].max():
                last_x = cell["L"].iloc[-1] * shift
                ends.append([cell["recall"].iloc[-1], n, last_x])
        # Direct labels at the line ends, pushed apart when they would touch.
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.06)
        for y, n, x in ends:
            ax.annotate(
                f"N = {n}",
                (x, y),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=_TEXT,
            )
        lengths = sorted(sub["L"].unique())
        ax.set_xscale("log", base=2)
        ax.set_xticks(lengths)
        ax.set_xticklabels([f"{x:,}" for x in lengths])
        ax.minorticks_off()
        ax.set_xlim(min(lengths) / 1.3, max(lengths) * 1.9)
        ax.set_xlabel("L (lines in the document)", color=_TEXT)
        ax.set_ylim(-0.03, 1.08)
        ax.set_title(_panel_title(task), color=_TEXT, fontsize=11, loc="left")
        _style_axis(ax)
    axes[0][0].set_ylabel("recall (95% bootstrap interval)", color=_TEXT)
    _finish(fig, list(axes[0]), title, out_png)
    return summary


def plot_miss_positions(
    df: pd.DataFrame,
    out_png: str,
    title: str,
    *,
    n_lines: Optional[int] = None,
) -> pd.DataFrame:
    """
    Plot missed violations per tenth of the document, one bar per N, one
    panel per task, for documents of `n_lines` lines.

    :param n_lines: document length to plot; defaults to the longest
    :return: the plotted rows of `miss_position_table`
    :raises ValueError: if no rows have that length
    """
    table = miss_position_table(df)
    n_lines = int(table["L"].max()) if n_lines is None else n_lines
    table = table[table["L"] == n_lines]
    if table.empty:
        raise ValueError(f"No rows with L = {n_lines}")
    styles = _n_styles(table["n"].unique())
    tasks = _tasks(table)
    fig, axes = plt.subplots(
        1, len(tasks), figsize=(4.6 * len(tasks), 3.4), squeeze=False
    )
    for ax, task in zip(axes[0], tasks):
        sub = table[table["task"] == task]
        ns = sorted(sub["n"].unique())
        width = 0.8 / len(ns)
        for k, n in enumerate(ns):
            color, _, hatch = styles[n]
            cell = sub[sub["n"] == n].sort_values("tenth")
            ax.bar(
                cell["tenth"] + (k - (len(ns) - 1) / 2) * width,
                cell["missed"],
                width=width,
                color=color,
                hatch=hatch,
                edgecolor="white",
                linewidth=1.5,
                label=f"N = {n}",
            )
        ax.set_xticks(range(1, _N_PARTS + 1))
        ax.set_xlabel("tenth of the document (1 = start, 10 = end)", color=_TEXT)
        ax.set_title(_panel_title(task), color=_TEXT, fontsize=11, loc="left")
        _style_axis(ax)
    axes[0][0].set_ylabel(f"missed violations (L = {n_lines:,})", color=_TEXT)
    _finish(fig, list(axes[0]), title, out_png)
    return table


# #############################################################################
# E2: position or sites
# #############################################################################


def rotation_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return one row per site of each rotated document: hit or miss before and
    after the rotation (experiment E2).

    Rows with a `rotate` value are the rotated runs. Each is matched with the
    plain row of the same model, task, N, L and seed (the same document, not
    rotated), and its lines are mapped back to the plain document's lines.
    Positions are line / document lines.

    :raises ValueError: if there are no rotated rows, or a matched pair does
        not have the same sites
    """
    if "rotate" not in df or df["rotate"].isna().all():
        raise ValueError("No rotated rows (run_lib.py --rotate)")
    # `task` differs between the two (", rotated ..."), so match on the rest.
    keys = ["model", "rule", "mode", "n", "L", "seed"]
    plain = {
        tuple(row[k] for k in keys): row
        for _, row in df[_is_plain(df)].iterrows()
    }
    rows = []
    rotated = _is_set(df, "rotate") & _is_plain(df, keep=("rotate",))
    for _, rot in df[rotated].iterrows():
        key = tuple(rot[k] for k in keys)
        if key not in plain:
            _LOG.warning("No plain row for %s, skipped", key)
            continue
        before = plain[key]
        n_lines = int(rot["doc_lines"])
        cut = int(rot["rotate_cut"])
        moved = n_lines - cut + 1

        def back(line: int, cut: int = cut, moved: int = moved) -> int:
            return line + cut - 1 if line <= moved else line - moved

        hits_after = {back(x) for x in rot["hit_lines"]}
        sites_after = hits_after | {back(x) for x in rot["missed_lines"]}
        hits_before = set(before["hit_lines"])
        sites_before = hits_before | set(before["missed_lines"])
        if sites_after != sites_before or n_lines != before["doc_lines"]:
            raise ValueError(f"The rotated and plain documents differ: {key}")
        for line in sorted(sites_before):
            to_front = line >= cut
            new_line = line - cut + 1 if to_front else line + moved
            rows.append(
                {
                    "model": rot["model"],
                    "task": before["task"],
                    "n": rot["n"],
                    "L": rot["L"],
                    "seed": rot["seed"],
                    "line": line,
                    "moved": "to the front" if to_front else "to the back",
                    "position_before": line / n_lines,
                    "position_after": new_line / n_lines,
                    "hit_before": line in hits_before,
                    "hit_after": line in hits_after,
                }
            )
    return pd.DataFrame(rows)


def summarize_rotation(table: pd.DataFrame) -> pd.DataFrame:
    """
    Return recall before and after per (task, N, L, moved), and how many
    sites went from missed to found and back.
    """
    table = table.assign(
        gained=~table["hit_before"] & table["hit_after"],
        lost=table["hit_before"] & ~table["hit_after"],
    )
    return (
        table.groupby(["task", "n", "L", "moved"])
        .agg(
            sites=("line", "size"),
            recall_before=("hit_before", "mean"),
            recall_after=("hit_after", "mean"),
            missed_then_found=("gained", "sum"),
            found_then_missed=("lost", "sum"),
        )
        .reset_index()
    )


def plot_rotation(df: pd.DataFrame, out_png: str, title: str) -> pd.DataFrame:
    """
    Plot recall before and after the rotation for the sites moved to the
    front and the sites moved to the back, one panel per (task, N, L).

    If position decides, sites moved to the front gain and sites moved to the
    back lose. If the sites themselves are hard, both stay where they were.

    :return: the plotted table (`summarize_rotation`)
    """
    summary = summarize_rotation(rotation_table(df))
    panels = list(summary.groupby(["task", "n", "L"]))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.6 * len(panels), 3.6), squeeze=False
    )
    states = [
        ("recall_before", "before the move", _N_COLORS[0], ""),
        ("recall_after", "after the move", _N_COLORS[-1], "////"),
    ]
    for ax, ((task, n, n_lines), sub) in zip(axes[0], panels):
        groups = ["to the front", "to the back"]
        for k, (column, label, color, hatch) in enumerate(states):
            values = [
                sub.loc[sub["moved"] == g, column].iloc[0]
                if (sub["moved"] == g).any()
                else float("nan")
                for g in groups
            ]
            ax.bar(
                [i + (k - 0.5) * 0.38 for i in range(len(groups))],
                values,
                width=0.38,
                color=color,
                hatch=hatch,
                edgecolor="white",
                linewidth=1.5,
                label=label,
            )
        sites = {
            g: int(sub.loc[sub["moved"] == g, "sites"].sum()) for g in groups
        }
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(
            [f"moved {g}\n({sites[g]} sites)" for g in groups], color=_TEXT
        )
        ax.set_ylim(0, 1.05)
        ax.set_title(
            f"{_panel_title(task)}, N = {n}, L = {n_lines:,}",
            color=_TEXT,
            fontsize=11,
            loc="left",
        )
        _style_axis(ax)
    axes[0][0].set_ylabel("recall of these sites", color=_TEXT)
    _finish(
        fig,
        list(axes[0]),
        title,
        out_png,
        order=["before the move", "after the move"],
    )
    return summary


# #############################################################################
# E3: effort, and E4: chunking
# #############################################################################


_EFFORT_ORDER = ["low", "medium", "high", "max"]


def effort_table(df: pd.DataFrame, *, seed: int = 0) -> pd.DataFrame:
    """
    Return recall and thinking per effort level (experiment E3).

    Only cells (model, rule, mode, N, L) with at least one row at a set
    effort are kept. Rows without an effort ran at the API default, which
    is "medium" for claude-haiku-5-5. Thinking is `reasoning_tokens`, or the
    output tokens when a provider does not report it.
    """
    df = df[_is_plain(df, keep=("effort",))].copy()
    df["effort_level"] = (
        df["effort"].fillna("medium") if "effort" in df else "medium"
    )
    keys = ["model", "rule", "mode", "n", "L"]
    if "effort" not in df or df["effort"].isna().all():
        raise ValueError("No rows with a set effort (run_lib.py --effort)")
    cells = set(map(tuple, df.loc[df["effort"].notna(), keys].values))
    df = df[[tuple(x) in cells for x in df[keys].values]]
    thinking = (
        df["reasoning_tokens"].fillna(df["output_tokens"])
        if "reasoning_tokens" in df
        else df["output_tokens"]
    )
    df = df.assign(thinking=thinking, cost=df.apply(row_cost, axis=1))
    rows = []
    for (model, task, n, n_lines, level), cell in df.groupby(
        ["model", "base_task", "n", "L", "effort_level"]
    ):
        mean, low, high = bootstrap_mean_ci(cell["recall"], seed=seed)
        rows.append(
            {
                "model": model,
                "task": task,
                "n": n,
                "L": n_lines,
                "effort": level,
                "docs": len(cell),
                "recall": mean,
                "recall_low": low,
                "recall_high": high,
                "thinking_mean": cell["thinking"].mean(),
                "thinking_max": cell["thinking"].max(),
                "truncated": cell["truncated"].astype(float).mean(),
                "cost": cell["cost"].sum(),
            }
        )
    table = pd.DataFrame(rows)
    order = {e: i for i, e in enumerate(_EFFORT_ORDER)}
    table["_order"] = table["effort"].map(order)
    table = table.sort_values(["task", "n", "L", "_order"]).drop(
        columns="_order"
    )
    return table.reset_index(drop=True)


def plot_effort(df: pd.DataFrame, out_png: str, title: str) -> pd.DataFrame:
    """
    Plot recall per effort level (top) and thinking tokens against recall
    per call (bottom), one column per task (experiment E3).

    :return: the plotted table (`effort_table`)
    """
    table = effort_table(df)
    levels = [e for e in _EFFORT_ORDER if e in set(table["effort"])]
    step = (len(_N_COLORS) - 1) / max(len(levels) - 1, 1)
    style = {
        e: (_N_COLORS[round(i * step)], _N_MARKERS[i % 4])
        for i, e in enumerate(levels)
    }
    calls = df[_is_plain(df, keep=("effort",))]
    calls = calls.assign(
        effort_level=calls["effort"].fillna("medium"),
        thinking=calls["reasoning_tokens"].fillna(calls["output_tokens"]),
    )
    tasks = _tasks(table)
    fig, axes = plt.subplots(
        2, len(tasks), figsize=(4.6 * len(tasks), 6.4), squeeze=False
    )
    for col, task in enumerate(tasks):
        top, bottom = axes[0][col], axes[1][col]
        sub = table[table["task"] == task]
        xs = [levels.index(e) for e in sub["effort"]]
        yerr = [
            sub["recall"] - sub["recall_low"],
            sub["recall_high"] - sub["recall"],
        ]
        top.errorbar(
            xs,
            sub["recall"],
            yerr=yerr,
            color=_N_COLORS[-1],
            linewidth=2,
            elinewidth=1.2,
            capsize=3,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        top.set_xticks(range(len(levels)))
        top.set_xticklabels(levels)
        top.set_xlim(-0.5, len(levels) - 0.5)
        top.set_ylim(-0.03, 1.05)
        cells = sub[["n", "L"]].drop_duplicates()
        where = ", ".join(f"N = {n}, L = {l:,}" for n, l in cells.values)
        top.set_title(
            f"{_panel_title(task)}, {where}",
            color=_TEXT,
            fontsize=11,
            loc="left",
        )
        _style_axis(top)
        mine = calls[calls["base_task"] == task]
        mine = mine[
            [
                tuple(x) in set(map(tuple, cells.values))
                for x in mine[["n", "L"]].values
            ]
        ]
        for level in levels:
            pts = mine[mine["effort_level"] == level]
            color, marker = style[level]
            bottom.scatter(
                pts["thinking"],
                pts["recall"],
                color=color,
                marker=marker,
                s=40,
                edgecolors="white",
                linewidths=1,
                label=f"effort {level}",
            )
        bottom.set_xlabel("thinking tokens in the call", color=_TEXT)
        bottom.set_ylim(-0.03, 1.05)
        _style_axis(bottom)
    axes[0][0].set_ylabel("recall (95% bootstrap interval)", color=_TEXT)
    axes[1][0].set_ylabel("recall of the call", color=_TEXT)
    _finish(
        fig,
        [ax for row in axes for ax in row],
        title,
        out_png,
        order=[f"effort {e}" for e in levels],
    )
    return table


def chunk_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return one row per chunked document next to the single call on the same
    document: recall, false positives and list price (experiment E4).

    Chunked rows are matched to the plain row of the same model, rule, mode,
    N, L and seed, both at the default effort.
    """
    chunked = _is_set(df, "chunk_lines") & _is_plain(df, keep=("chunk_lines",))
    if not chunked.any():
        raise ValueError("No chunked rows (run_lib.py --chunk_lines)")
    keys = ["model", "rule", "mode", "n", "L", "seed"]
    plain = {
        tuple(r[k] for k in keys): r for _, r in df[_is_plain(df)].iterrows()
    }
    rows = []
    for _, ch in df[chunked].iterrows():
        key = tuple(ch[k] for k in keys)
        single = plain.get(key)
        if single is None:
            _LOG.warning("No single-call row for %s, skipped", key)
            continue
        rows.append(
            {
                "model": ch["model"],
                "task": single["task"],
                "n": ch["n"],
                "L": ch["L"],
                "seed": ch["seed"],
                "chunk_lines": int(ch["chunk_lines"]),
                "n_pieces": int(ch["n_pieces"]),
                "pieces_unparsed": int(ch["pieces_unparsed"]),
                "recall_single": single["recall"],
                "recall_pieces": ch["recall"],
                "fp_single": len(single["fp_lines"]),
                "fp_pieces": len(ch["fp_lines"]),
                "cost_single": row_cost(single),
                "cost_pieces": row_cost(ch),
            }
        )
    return pd.DataFrame(rows)


def summarize_chunking(table: pd.DataFrame) -> pd.DataFrame:
    """
    Return mean recall, summed false positives and summed list price per
    (task, N, L, chunk size), single call against pieces.
    """
    return (
        table.groupby(["task", "n", "L", "chunk_lines"])
        .agg(
            docs=("seed", "size"),
            recall_single=("recall_single", "mean"),
            recall_pieces=("recall_pieces", "mean"),
            fp_single=("fp_single", "sum"),
            fp_pieces=("fp_pieces", "sum"),
            cost_single=("cost_single", "sum"),
            cost_pieces=("cost_pieces", "sum"),
            pieces_unparsed=("pieces_unparsed", "sum"),
        )
        .reset_index()
    )


def plot_chunking(df: pd.DataFrame, out_png: str, title: str) -> pd.DataFrame:
    """
    Plot mean recall of the single call and of the pieces, one bar pair per
    N, one panel per (task, L), with the list price per document on top.

    :return: the plotted table (`summarize_chunking`)
    """
    summary = summarize_chunking(chunk_table(df))
    panels = list(summary.groupby(["task", "L"]))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.6 * len(panels), 3.8), squeeze=False
    )
    states = [
        ("single", "one call", _N_COLORS[0], ""),
        ("pieces", "pieces", _N_COLORS[-1], "////"),
    ]
    for ax, ((task, n_lines), sub) in zip(axes[0], panels):
        sub = sub.sort_values("n")
        for k, (name, label, color, hatch) in enumerate(states):
            xs = [i + (k - 0.5) * 0.38 for i in range(len(sub))]
            ax.bar(
                xs,
                sub[f"recall_{name}"],
                width=0.38,
                color=color,
                hatch=hatch,
                edgecolor="white",
                linewidth=1.5,
                label=label,
            )
            for x, recall, cost, docs in zip(
                xs, sub[f"recall_{name}"], sub[f"cost_{name}"], sub["docs"]
            ):
                ax.annotate(
                    f"${cost / docs:.2f}",
                    (x, recall),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=_TEXT,
                )
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([f"N = {n}" for n in sub["n"]], color=_TEXT)
        ax.set_ylim(0, 1.12)
        size = int(sub["chunk_lines"].iloc[0])
        ax.set_title(
            f"{_panel_title(task)}, L = {n_lines:,}, pieces of {size:,}",
            color=_TEXT,
            fontsize=11,
            loc="left",
        )
        _style_axis(ax)
    axes[0][0].set_ylabel("mean recall ($ per document on top)", color=_TEXT)
    _finish(fig, list(axes[0]), title, out_png, order=["one call", "pieces"])
    return summary


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Summarize and plot a run.")
    parser.add_argument(
        "results", nargs="+", help="JSONL files written by run_lib.py"
    )
    parser.add_argument("--png", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument(
        "--plot",
        default="recall_vs_n",
        choices=(
            "recall_vs_n",
            "recall_vs_length",
            "miss_positions",
            "rotation",
            "effort",
            "chunking",
        ),
        help="rotation, effort, chunking: give the plain (E1) result files "
        "too, to compare with",
    )
    parser.add_argument(
        "--L",
        type=int,
        default=None,
        help="miss_positions: document length to plot (default: the longest)",
    )
    parser.add_argument(
        "--table", default=None, help="also write the plotted numbers to a CSV"
    )
    args = parser.parse_args()
    df = load_results(*args.results)
    if args.plot == "recall_vs_length":
        table = plot_recall_vs_length(df, args.png, args.title)
    elif args.plot == "miss_positions":
        table = plot_miss_positions(df, args.png, args.title, n_lines=args.L)
    elif args.plot == "rotation":
        table = plot_rotation(df, args.png, args.title)
    elif args.plot == "effort":
        table = plot_effort(df, args.png, args.title)
    elif args.plot == "chunking":
        table = plot_chunking(df, args.png, args.title)
    else:
        table = summarize(df)
        plot_recall_vs_n(df, args.png, args.title)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))
    if args.table:
        table.to_csv(args.table, index=False)
        print(f"Wrote {args.table}")
    print(f"Wrote {args.png}")


if __name__ == "__main__":
    _main()
