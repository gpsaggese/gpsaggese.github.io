#!/usr/bin/env python
"""
Make the figures of the final report from the saved evaluation results.

Every plotted number is read from files under `results/` and `models/` (evaluation
summaries, per-problem predictions, bootstrap intervals, training cost). The
training curves come from `results/analysis/training_curves.json`, which
`export_training_curves.py` writes from the TensorBoard files of the runs.

The values behind every figure are also written to `figure_data.json`, so each
figure has a table view.

# Usage Example

- Make every figure into `reports/figures/`:
  > make_figures.py

- Make only the scaling and the cost figures:
  > make_figures.py --figures scaling cost

- Write the figures somewhere else, at a lower resolution:
  > make_figures.py --out_dir /tmp/figs --dpi 100
"""

import argparse
import collections
import json
import logging
import os
import re
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import confidence_intervals as ci  # noqa: E402
import logic_slm_scorers as scorers  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

_LOG = logging.getLogger(__name__)

# #############################################################################
# Constants
# #############################################################################

# Colors: the reference palette of the `dataviz` skill, light mode. The first four
# categorical slots were checked with its `validate_palette.js` (adjacent pairs for
# bars and stacks, all pairs for the three-series scatter).
_BLUE = "#257de0"
_ORANGE = "#f47230"
_AQUA = "#00b894"
_YELLOW = "#f2a600"
_INK = "#191919"
_INK_2 = "#666666"
_GRID = "#e7e7e7"
_AXIS = "#c2c2c2"
_MUTED = "#a8a8a8"
# One-hue sequential ramp (blue, steps 100 to 700), light = low, dark = high.
_SEQ_BLUE = [
    "#cce3fd",
    "#b6d5f8",
    "#9dc8f7",
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
]
_BLUE_LIGHT = "#84b9f3"
_BLUE_DARK = "#1b64be"
# One color per model size, light = small, dark = large (steps 300 to 700 of the
# ramp plus the two darkest, so the smallest line stays visible on white).
_SIZE_COLORS = [_SEQ_BLUE[i] for i in (2, 4, 6, 8, 10, 12)]

# Tokens at which the validation loss of the sizes is compared (all six sizes have
# seen this many; the 1M model has seen exactly this many at the end).
_EQUAL_TOKENS = 0.5e9
# Points of the moving average of the GRPO training reward (logged every 5 steps).
_SMOOTH_WINDOW = 9
# Logged GRPO points averaged for the start and the end of a run (50 steps).
_GRPO_EDGE_POINTS = 10

# The expression of an arithmetic prompt, and one operator inside it.
_EXPR_RE = re.compile(r"Problem:\s*(.*?)\s*=\s*\?")
_OPERATOR_RE = re.compile(r" [-+*/] ")
# Number of operations of the arithmetic test sets: 1-4 in the training range and
# 5-8 beyond it.
_OPS = list(range(1, 9))

# (metrics name, label) of the synthetic test sets, grouped by generator.
_SYNTH_ROWS: List[Tuple[str, str]] = [
    ("m1_test_id", "Arithmetic, 1-4 operations"),
    ("m1_test_extrap", "Arithmetic, 5-8 operations"),
    ("m2_test_id", "Symbolic math, 1-4 steps"),
    ("m2_test_extrap", "Symbolic math, 5-8 steps"),
    ("m3_test_id", "Word problems, 1-4 steps"),
    ("m3_test_extrap", "Word problems, 5-8 steps"),
    ("m3_test_heldout", "Word problems, unseen templates"),
    ("l1_test_id", "Propositional logic, depth 1-4"),
    ("l1_test_extrap", "Propositional logic, depth 5-8"),
    ("l2_test_id", "First-order logic, depth 1-4"),
    ("l2_test_extrap", "First-order logic, depth 5-8"),
    ("l3_test_id", "English logic, seen templates"),
    ("l3_test_heldout", "English logic, unseen templates"),
]

# #############################################################################
# Helpers: data
# #############################################################################


def _read_json(path: str) -> dict:
    """
    Read a JSON file.

    :param path: path of the file
    :return: the parsed content
    """
    with open(path, "r") as f:
        return json.load(f)


class _Ctx:
    """
    Paths and cached inputs shared by all the figure functions.
    """

    def __init__(
        self,
        *,
        results_dir: str,
        models_dir: str,
        eval_set_dir: str,
        out_dir: str,
        dpi: int,
        n_boot: int,
    ) -> None:
        """
        Load the inputs that every figure needs.

        :param results_dir: dir with `eval/`, `analysis/` (the evaluation results)
        :param models_dir: dir with one sub-dir per training run
        :param eval_set_dir: dir with the evaluation sets (`*.jsonl`)
        :param out_dir: dir where the figures are written
        :param dpi: resolution of the saved images
        :param n_boot: number of bootstrap resamples for intervals computed here
        """
        self.results_dir = results_dir
        self.models_dir = models_dir
        self.eval_set_dir = eval_set_dir
        self.out_dir = out_dir
        self.dpi = dpi
        self.n_boot = n_boot
        # Bootstrap intervals computed by `confidence_intervals.py`.
        self.conf = _read_json(
            os.path.join(results_dir, "analysis", "confidence.json")
        )
        self.size_labels = [label for label, _ in ci.SIZES]


def _per_set_metrics(
    ctx: _Ctx, run: str, part: str
) -> Dict[str, Dict[str, float]]:
    """
    Read the per-set metrics of one evaluation part of a run.

    :param run: run name, e.g., `pt2_q125m`
    :param part: sub-dir of the run: `real`, `math1024`, `pw-depth5`, `synthetic`
    :return: {set name: {metric: value}}
    """
    path = os.path.join(
        ctx.results_dir, "eval", run, part, "eval_metrics.json"
    )
    return _read_json(path)["per_set"]


def _summary(ctx: _Ctx, run: str, part: str) -> Dict[str, object]:
    """
    Read the summary block (model, parameter count, GPU) of one evaluation part.
    """
    path = os.path.join(
        ctx.results_dir, "eval", run, part, "eval_metrics.json"
    )
    return _read_json(path)["summary"]


def _correct(ctx: _Ctx, run: str, part: str, pred_file: str) -> np.ndarray:
    """
    Read the 0/1 correctness of every greedy prediction of one set.

    :param pred_file: file name of the predictions, e.g., `pred_real_svamp.jsonl`
    :return: boolean vector, one entry per problem
    """
    path = os.path.join(ctx.results_dir, "eval", run, part, pred_file)
    with open(path, "r") as f:
        return np.array([bool(json.loads(x)["correct"]) for x in f if x.strip()])


def _pw_rows(ctx: _Ctx) -> List[dict]:
    """
    Read the ProofWriter depth-5 evaluation set (350 problems per proof depth).
    """
    path = os.path.join(ctx.eval_set_dir, "real_pw-depth5.jsonl")
    with open(path, "r") as f:
        return [json.loads(x) for x in f if x.strip()]


def _pw_by_depth(ctx: _Ctx, run: str) -> List[float]:
    """
    Compute the ProofWriter accuracy (%) for each proof depth 0 to 5.

    The predictions are in the same order as the rows of the evaluation set.

    :param run: run name
    :return: six accuracies, for proof depths 0 to 5
    """
    rows = _pw_rows(ctx)
    path = os.path.join(
        ctx.results_dir, "eval", run, "pw-depth5", "pred_real_pw-depth5.jsonl"
    )
    with open(path, "r") as f:
        preds = [json.loads(x) for x in f if x.strip()]
    if len(preds) != len(rows):
        raise ValueError(
            f"'{run}': {len(preds)} predictions for {len(rows)} problems"
        )
    hits: Dict[int, List[int]] = collections.defaultdict(lambda: [0, 0])
    for row, pred in zip(rows, preds):
        # The rows and the predictions must describe the same problem.
        if row["prompt"] != pred["prompt"]:
            raise ValueError(f"'{run}': predictions are out of order")
        hits[int(row["qdep"])][0] += int(pred["correct"])
        hits[int(row["qdep"])][1] += 1
    return [100.0 * hits[d][0] / hits[d][1] for d in range(6)]


# #############################################################################
# Helpers: drawing
# #############################################################################


def _luminance(rgb: Sequence[float]) -> float:
    """
    Compute the WCAG relative luminance of an RGB color with components in [0, 1].
    """

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = [_lin(c) for c in rgb[:3]]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _text_color_on(fill: object) -> str:
    """
    Pick white or the ink color, whichever has more contrast on the fill.
    """
    lum = _luminance(to_rgb(fill))  # type: ignore[arg-type]
    contrast_white = 1.05 / (lum + 0.05)
    contrast_ink = (lum + 0.05) / (_luminance(to_rgb(_INK)) + 0.05)
    return "white" if contrast_white >= contrast_ink else _INK


def _setup_style() -> None:
    """
    Set the plot defaults: one sans-serif family, recessive text and chrome.
    """
    plt.rcParams.update(
        {
            "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
            "text.color": _INK,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _style_axes(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    """
    Remove the top and right spines and draw solid hairline gridlines.

    :param grid_axis: `x`, `y` or `both`
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=_INK_2, labelsize=9, length=3, width=1)
    ax.grid(axis=grid_axis, color=_GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def _title(ax: plt.Axes, text: str) -> None:
    """
    Put a left-aligned panel title on the axes.
    """
    ax.set_title(text, loc="left", fontsize=10, color=_INK, fontweight="semibold")


def _labels(ax: plt.Axes, *, xlabel: str = "", ylabel: str = "") -> None:
    """
    Set the axis labels in the secondary ink.
    """
    if xlabel:
        ax.set_xlabel(xlabel, color=_INK_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=_INK_2, fontsize=9)


def _log_size_axis(
    ax: plt.Axes, params: Sequence[float], labels: Sequence[str]
) -> None:
    """
    Use a log x axis with one tick per model size, named by the size label.
    """
    ax.set_xscale("log")
    ax.set_xticks(list(params))
    ax.set_xticklabels(list(labels))
    ax.xaxis.set_minor_locator(NullLocator())


def _heatmap(
    ax: plt.Axes,
    values: Sequence[Sequence[float]],
    *,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    show_row_labels: bool = True,
    vmax: float = 100.0,
) -> None:
    """
    Draw a one-hue heatmap with the value printed in every cell.

    :param values: rows x columns, in percent; NaN draws an empty cell
    :param row_labels: label of each row
    :param col_labels: label of each column
    :param show_row_labels: if False, leave the row ticks empty (second panel)
    :param vmax: value that gets the darkest color
    """
    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQ_BLUE)
    arr = np.array(values, dtype=float)
    n_rows, n_cols = arr.shape
    # A white edge is the 2px gap that separates the cells.
    ax.pcolormesh(
        np.ma.masked_invalid(arr),
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        edgecolors="white",
        linewidth=2,
    )
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(list(col_labels))
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(list(row_labels) if show_row_labels else [])
    ax.tick_params(length=0, colors=_INK_2, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(n_rows):
        for j in range(n_cols):
            if np.isnan(arr[i, j]):
                continue
            fill = cmap(arr[i, j] / vmax)
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{arr[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color=_text_color_on(fill),
            )


def _save(ctx: _Ctx, fig: plt.Figure, name: str) -> None:
    """
    Save a figure as `<out_dir>/<name>.png` and close it.
    """
    path = os.path.join(ctx.out_dir, f"{name}.png")
    fig.savefig(path, dpi=ctx.dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    _LOG.info("wrote '%s'", path)


# #############################################################################
# Figures
# #############################################################################


def _loss_at_tokens(val: Dict[str, List[float]], tokens: float) -> float:
    """
    Validation loss of a run after `tokens` training tokens, by linear
    interpolation between its logged points.

    :param val: the `tokens` and `loss` lists of a run's validation curve
    """
    return float(np.interp(tokens, val["tokens"], val["loss"]))


def _power_law_fit(
    params: Sequence[float], losses: Sequence[float]
) -> Dict[str, float]:
    """
    Fit `loss = coefficient * params ** -exponent` by least squares on the logs.

    There is no irreducible-loss term: a third parameter cannot be identified
    from six points, so the fit is descriptive.

    :return: the exponent, the coefficient and the R^2 of the fit in log space
    """
    if len(params) != len(losses) or len(params) < 3:
        raise ValueError(
            f"Need at least 3 matching points, got {len(params)} sizes and "
            f"{len(losses)} losses"
        )
    x = np.log(np.asarray(params, dtype=float))
    y = np.log(np.asarray(losses, dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    r2 = 1.0 - float(np.sum(resid**2) / np.sum((y - y.mean()) ** 2))
    return {
        "exponent": float(-slope),
        "coefficient": float(np.exp(intercept)),
        "r2": r2,
    }


def _fig_scaling(ctx: _Ctx) -> dict:
    """
    Pretraining loss and GSM8K accuracy against model size (research question 1).

    The data also holds a descriptive power-law fit of the validation loss
    against size, at the end of training and at a fixed number of tokens.
    """
    params: List[int] = []
    val_loss: List[float] = []
    tokens: List[int] = []
    for _, key in ci.SIZES:
        metrics = _read_json(
            os.path.join(ctx.models_dir, f"pt2_{key}", "metrics.json")
        )
        args = _read_json(os.path.join(ctx.models_dir, f"pt2_{key}", "args.json"))
        params.append(metrics["non_embedding_params"])
        val_loss.append(metrics["val_loss"])
        tokens.append(args["tokens"])
    labels = ctx.size_labels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    # Left: validation loss at the end of pretraining.
    _style_axes(ax1)
    ax1.plot(
        params,
        val_loss,
        "-o",
        color=_BLUE,
        lw=2,
        ms=6,
        mec="white",
        mew=1.5,
    )
    _log_size_axis(ax1, params, labels)
    _title(ax1, "Pretraining validation loss")
    _labels(
        ax1,
        xlabel="Non-embedding parameters (log scale)",
        ylabel="Validation loss",
    )
    # Right: GSM8K greedy accuracy before and after post-training.
    _style_axes(ax2)
    data: Dict[str, object] = {}
    for stage, color, name in [
        ("pretrained", _BLUE, "Pretrained"),
        ("grpo", _ORANGE, "After GRPO"),
    ]:
        cells = [ctx.conf["accuracy"]["GSM8K"][lab][stage] for lab in labels]
        acc = np.array([c["acc"] for c in cells])
        lo = np.array([c["lo"] for c in cells])
        hi = np.array([c["hi"] for c in cells])
        # The interval is drawn apart from the line, so the legend key stays clean.
        ax2.errorbar(
            params, acc, yerr=[acc - lo, hi - acc], fmt="none", ecolor=color, elinewidth=1.2
        )
        ax2.plot(
            params,
            acc,
            "-o",
            color=color,
            lw=2,
            ms=6,
            mec="white",
            mew=1.5,
            label=name,
        )
        data[stage] = {"acc": acc.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
    _log_size_axis(ax2, params, labels)
    ax2.set_ylim(bottom=0)
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    _title(ax2, "GSM8K accuracy (greedy, 95% interval)")
    _labels(
        ax2,
        xlabel="Non-embedding parameters (log scale)",
        ylabel="Accuracy (%)",
    )
    fig.tight_layout()
    _save(ctx, fig, "fig1_scaling")
    curves = _read_json(
        os.path.join(ctx.results_dir, "analysis", "training_curves.json")
    )
    equal = [
        _loss_at_tokens(curves["pretraining"][label]["val"], _EQUAL_TOKENS)
        for label in labels
    ]
    return {
        "sizes": labels,
        "non_embedding_params": params,
        "val_loss": val_loss,
        "pretraining_tokens": tokens,
        "gsm8k_greedy_percent": data,
        "power_law": {
            "note": (
                "Descriptive: larger models also saw more tokens, and at the "
                "compared tokens the runs are at different points of their "
                "learning-rate schedules."
            ),
            "tokens_compared_billion": _EQUAL_TOKENS / 1e9,
            "val_loss_at_compared_tokens": equal,
            "final_val_loss": {
                "all_sizes": _power_law_fit(params, val_loss),
                "from_10M": _power_law_fit(params[1:], val_loss[1:]),
            },
            "val_loss_at_equal_tokens": {
                "all_sizes": _power_law_fit(params, equal),
                "from_10M": _power_law_fit(params[1:], equal[1:]),
            },
        },
    }


def _ops_matrix(ctx: _Ctx, stage: str) -> List[List[float]]:
    """
    Arithmetic accuracy (%) by number of operations, one row per model size.

    Operations 1 to 4 come from the in-distribution set, 5 to 8 from the longer set.
    """
    rows: List[List[float]] = []
    for _, key in ci.SIZES:
        syn = _per_set_metrics(ctx, ci.run_name(stage, key), "synthetic")
        row = [100 * syn["m1_test_id"][f"exact_match@ops={k}"] for k in range(1, 5)]
        row += [
            100 * syn["m1_test_extrap"][f"exact_match@ops={k}"]
            for k in range(5, 9)
        ]
        rows.append(row)
    return rows


def _fig_arithmetic(ctx: _Ctx) -> dict:
    """
    Arithmetic accuracy by number of operations and model size (questions 1 and 5).
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    data: Dict[str, object] = {}
    for i, (ax, (stage, title)) in enumerate(
        zip(
            axes,
            [("pretrained", "Pretrained"), ("sft_fixes", "After SFT + fixes")],
        )
    ):
        mat = _ops_matrix(ctx, stage)
        _heatmap(
            ax,
            mat,
            row_labels=ctx.size_labels,
            col_labels=[str(k) for k in range(1, 9)],
            show_row_labels=(i == 0),
        )
        # Separator between the lengths seen in training and the longer ones.
        ax.axvline(4, color=_INK, lw=1.5)
        ax.text(2, -0.25, "in training range", ha="center", fontsize=8.5, color=_INK_2)
        ax.text(6, -0.25, "longer than training", ha="center", fontsize=8.5, color=_INK_2)
        ax.set_xlabel("Number of operations", color=_INK_2, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10, fontweight="semibold", pad=22)
        data[stage] = mat
    fig.tight_layout()
    _save(ctx, fig, "fig2_arithmetic_by_steps")
    return {"sizes": ctx.size_labels, "operations": list(range(1, 9)), **data}


def _fig_proofwriter(ctx: _Ctx) -> dict:
    """
    ProofWriter before and after SFT + fixes, and by proof depth (question 5).
    """
    rows = _pw_rows(ctx)
    answers = collections.Counter(r["answer"] for r in rows)
    majority = 100.0 * max(answers.values()) / len(rows)
    labels = ctx.size_labels
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1]}
    )
    # Left: dumbbell per size, before -> after SFT + fixes.
    _style_axes(ax1, grid_axis="x")
    pre = [ctx.conf["accuracy"]["ProofWriter-d5"][l]["pretrained"]["acc"] for l in labels]
    post = [ctx.conf["accuracy"]["ProofWriter-d5"][l]["sft_fixes"]["acc"] for l in labels]
    for y, (a, b) in enumerate(zip(pre, post)):
        ax1.plot([a, b], [y, y], color=_AXIS, lw=2, zorder=1)
        ax1.plot(a, y, "o", color=_BLUE_LIGHT, ms=7, mec="white", mew=1.5, zorder=2)
        ax1.plot(b, y, "o", color=_BLUE_DARK, ms=7, mec="white", mew=1.5, zorder=2)
    ax1.axvline(majority, color=_INK_2, lw=1)
    # Label the reference line at the top, clear of the rows and of the x axis.
    ax1.text(majority + 1.5, -0.5, f"always the same label ({majority:.0f}%)", fontsize=8, color=_INK_2, va="center")
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels)
    ax1.set_ylim(len(labels) - 0.4, -0.9)
    ax1.set_xlim(-2, 100)
    ax1.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=_BLUE_LIGHT, ms=7, mec="white", label="Pretrained"),
            Line2D([], [], marker="o", ls="", color=_BLUE_DARK, ms=7, mec="white", label="After SFT + fixes"),
        ],
        frameon=False,
        fontsize=9,
        loc="lower right",
    )
    _title(ax1, "ProofWriter, all proof depths")
    _labels(ax1, xlabel="Accuracy (%)")
    # Right: accuracy by proof depth of the final (GRPO) models. The label mix
    # changes with the depth ("unknown" is 70% of depth 0 and 2% of depth 5), so the
    # last row is the accuracy of always guessing the most frequent label of each depth.
    by_depth = [_pw_by_depth(ctx, ci.run_name("grpo", key)) for _, key in ci.SIZES]
    depth_majority = []
    for d in range(6):
        counts = collections.Counter(r["answer"] for r in rows if int(r["qdep"]) == d)
        depth_majority.append(100.0 * max(counts.values()) / sum(counts.values()))
    _heatmap(
        ax2,
        by_depth + [depth_majority],
        row_labels=labels + ["Best guess\nper depth"],
        col_labels=[str(d) for d in range(6)],
    )
    # Separate the reference row from the models.
    ax2.axhline(len(labels), color="white", lw=6)
    ax2.set_xlabel("Proof depth (SFT proofs go to depth 3)", color=_INK_2, fontsize=9)
    ax2.set_title("After GRPO, by proof depth", loc="left", fontsize=10, fontweight="semibold")
    fig.tight_layout()
    _save(ctx, fig, "fig3_proofwriter")
    return {
        "sizes": labels,
        "pretrained": pre,
        "sft_fixes": post,
        "most_frequent_answer_percent": majority,
        "grpo_by_depth": by_depth,
        "most_frequent_label_by_depth": depth_majority,
    }


def _fig_stages(ctx: _Ctx) -> dict:
    """
    Paired change in accuracy from each stage to the next (question 2).
    """
    pairs = [
        ("sft_fixes-pretrained", "SFT + fixes vs pretrained"),
        ("rft-sft_fixes", "RFT vs SFT + fixes"),
        ("grpo-rft", "GRPO vs RFT"),
    ]
    sets = [("GSM8K", "GSM8K"), ("ProofWriter-d5", "ProofWriter, depth 0-5")]
    labels = ctx.size_labels
    fig, axes = plt.subplots(len(sets), len(pairs), figsize=(10, 6.2), sharey=True)
    data: Dict[str, object] = {}
    for r, (set_name, set_title) in enumerate(sets):
        diffs = ctx.conf["paired_difference"][set_name]
        # Panels that share an x scale. For ProofWriter the first change (+45 to
        # +62 points) gets its own scale, so the two small changes stay readable.
        shared = [[0, 1, 2]] if set_name == "GSM8K" else [[0], [1, 2]]
        limits: Dict[int, Tuple[float, float]] = {}
        for group in shared:
            lo_all = min(diffs[l][pairs[c][0]]["lo"] for l in labels for c in group)
            hi_all = max(diffs[l][pairs[c][0]]["hi"] for l in labels for c in group)
            pad = 0.08 * (hi_all - lo_all)
            for c in group:
                limits[c] = (min(lo_all, 0) - pad, max(hi_all, 0) + pad)
        for c, (pair, pair_title) in enumerate(pairs):
            ax = axes[r][c]
            _style_axes(ax, grid_axis="x")
            for y, lab in enumerate(labels):
                d = diffs[lab][pair]
                color = _BLUE if d["significant"] else _MUTED
                ax.plot([d["lo"], d["hi"]], [y, y], color=color, lw=2, zorder=1)
                ax.plot(d["diff"], y, "o", color=color, ms=7, mec="white", mew=1.5, zorder=2)
            ax.axvline(0, color=_INK_2, lw=1)
            ax.set_xlim(*limits[c])
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels)
            ax.set_ylim(len(labels) - 0.4, -0.6)
            _title(ax, f"{set_title}: {pair_title}" if c == 0 else pair_title)
            if r == len(sets) - 1:
                _labels(ax, xlabel="Change in accuracy (points)")
        data[set_name] = {
            lab: {p: diffs[lab][p] for p, _ in pairs} for lab in labels
        }
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="-", color=_BLUE, ms=7, lw=2, mec="white", label="95% interval excludes 0"),
            Line2D([], [], marker="o", ls="-", color=_MUTED, ms=7, lw=2, mec="white", label="95% interval includes 0 (within noise)"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(ctx, fig, "fig4_stage_effects")
    return data


def _fig_grpo(ctx: _Ctx) -> dict:
    """
    GRPO against supervised training with the same compute (question 4).
    """
    sets = [
        ("GSM8K", "GSM8K"),
        ("SVAMP", "SVAMP"),
        ("MATH-500", "MATH-500"),
        ("ProofWriter-d5", "ProofWriter"),
    ]
    series = [
        ("rft", "RFT (starting point)", _BLUE),
        ("e11", "Supervised control", _ORANGE),
        ("grpo", "GRPO", _AQUA),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    data: Dict[str, object] = {}
    width = 0.22
    x = np.arange(len(sets))
    for ax, size in zip(axes, ["119M", "358M"]):
        _style_axes(ax)
        data[size] = {}
        for j, (stage, name, color) in enumerate(series):
            cells = [ctx.conf["accuracy"][s][size][stage] for s, _ in sets]
            acc = np.array([c["acc"] for c in cells])
            lo = np.array([c["lo"] for c in cells])
            hi = np.array([c["hi"] for c in cells])
            pos = x + (j - 1) * width
            ax.bar(
                pos,
                acc,
                width=width,
                color=color,
                edgecolor="white",
                linewidth=1.5,
                label=name,
                yerr=[acc - lo, hi - acc],
                error_kw={"ecolor": _INK_2, "lw": 1, "capsize": 0},
            )
            # Label only the headline benchmark (GSM8K), the first group.
            ax.text(pos[0], hi[0] + 1.2, f"{acc[0]:.1f}", ha="center", fontsize=8, color=_INK)
            data[size][stage] = acc.tolist()
        ax.set_xticks(x)
        ax.set_xticklabels([t for _, t in sets])
        ax.set_ylim(0, 85)
        _title(ax, f"{size} model, greedy accuracy (95% interval)")
    _labels(axes[0], ylabel="Accuracy (%)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=1)
    fig.tight_layout()
    _save(ctx, fig, "fig5_grpo_vs_supervised")
    return data


def _fig_generalization(ctx: _Ctx) -> dict:
    """
    Accuracy on all 13 synthetic test sets, before and after post-training (question 5).
    """
    names = [n for n, _ in _SYNTH_ROWS]
    row_labels = [t for _, t in _SYNTH_ROWS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
    data: Dict[str, object] = {}
    for i, (ax, (stage, title)) in enumerate(
        zip(axes, [("pretrained", "Pretrained"), ("grpo", "After GRPO")])
    ):
        # One column per size, one row per test set.
        cols = []
        for _, key in ci.SIZES:
            syn = _per_set_metrics(ctx, ci.run_name(stage, key), "synthetic")
            cols.append([100 * syn[n]["exact_match"] for n in names])
        mat = np.array(cols).T.tolist()
        _heatmap(
            ax,
            mat,
            row_labels=row_labels,
            col_labels=ctx.size_labels,
            show_row_labels=(i == 0),
        )
        ax.set_title(title, loc="left", fontsize=10, fontweight="semibold")
        data[stage] = {n: row for n, row in zip(names, mat)}
    fig.tight_layout()
    _save(ctx, fig, "fig6_generalization")
    return {"sizes": ctx.size_labels, **data}


def _fig_ablations(ctx: _Ctx) -> dict:
    """
    Curriculum and no-logic ablations at 10M and 50M (questions 6 and 7).
    """
    groups = [
        ("GSM8K", "real", "pred_real_gsm8k-test.jsonl"),
        ("SVAMP", "real", "pred_real_svamp.jsonl"),
        ("Arithmetic\n1-4 ops", "synthetic", "pred_m1_test_id.jsonl"),
        ("Arithmetic\n5-8 ops", "synthetic", "pred_m1_test_extrap.jsonl"),
    ]
    variants = [
        ("pt2_{k}", "Fixed mixture", _BLUE),
        ("pt2_{k}_cur", "Curriculum", _ORANGE),
        ("pt2_{k}_nologic", "No logic data", _AQUA),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    data: Dict[str, object] = {}
    width = 0.22
    x = np.arange(len(groups))
    for ax, (label, key) in zip(axes, [("10M", "q10m"), ("50M", "q50m")]):
        _style_axes(ax)
        data[label] = {}
        for j, (pattern, name, color) in enumerate(variants):
            run = pattern.format(k=key)
            stats = [
                ci.bootstrap_ci(_correct(ctx, run, part, f), n_boot=ctx.n_boot)
                for _, part, f in groups
            ]
            acc = np.array([s[0] for s in stats])
            lo = np.array([s[1] for s in stats])
            hi = np.array([s[2] for s in stats])
            ax.bar(
                x + (j - 1) * width,
                acc,
                width=width,
                color=color,
                edgecolor="white",
                linewidth=1.5,
                label=name,
                yerr=[acc - lo, hi - acc],
                error_kw={"ecolor": _INK_2, "lw": 1, "capsize": 0},
            )
            data[label][name] = {
                g[0].replace("\n", " "): [round(float(v), 2) for v in s]
                for g, s in zip(groups, stats)
            }
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylim(0, 105)
        _title(ax, f"{label} model, pretrained (greedy, 95% interval)")
    _labels(axes[0], ylabel="Accuracy (%)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    _save(ctx, fig, "fig7_ablations")
    return data


def _fig_baselines(ctx: _Ctx) -> dict:
    """
    Our models against open models of similar size, few-shot (context for question 1).
    """
    panels = [
        ("GSM8K", "real", "real_gsm8k-test"),
        ("SVAMP", "real", "real_svamp"),
        ("ProofWriter, depth 0-5", "pw-depth5", "real_pw-depth5"),
    ]
    ours = [ci.run_name("grpo", key) for _, key in ci.SIZES]
    families = [
        ("Ours (GRPO)", _BLUE, ours),
        ("SmolLM2", _ORANGE, ["base_smollm2-135m", "base_smollm2-360m", "base_smollm2-1.7b"]),
        ("Qwen2.5", _AQUA, ["base_qwen2.5-0.5b", "base_qwen2.5-1.5b"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=False)
    data: Dict[str, object] = {}
    for ax, (title, part, set_name) in zip(axes, panels):
        _style_axes(ax, grid_axis="both")
        data[title] = {}
        for fam, color, runs in families:
            xs, ys = [], []
            for run in runs:
                xs.append(_summary(ctx, run, part)["params_total"])
                ys.append(100 * _per_set_metrics(ctx, run, part)[set_name]["exact_match"])
            ax.plot(xs, ys, "-o", color=color, lw=2, ms=7, mec="white", mew=1.5, label=fam)
            data[title][fam] = {"runs": runs, "total_params": xs, "accuracy": ys}
        ax.set_xscale("log")
        ax.set_ylim(0, 80)
        _title(ax, title)
        _labels(ax, xlabel="Total parameters (log scale)")
    _labels(axes[0], ylabel="Accuracy (%)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    _save(ctx, fig, "fig8_open_models")
    return data


def _fig_cost(ctx: _Ctx) -> dict:
    """
    Share of each training stage in the compute of every model.
    """
    cost = _read_json(os.path.join(ctx.results_dir, "analysis", "training_cost.json"))
    stages = [
        ("pretrain", "Pretraining", _BLUE),
        ("sft_fixes", "SFT + fixes", _ORANGE),
        ("rft", "RFT", _AQUA),
        ("grpo", "GRPO", _YELLOW),
    ]
    labels = ctx.size_labels
    fig, ax1 = plt.subplots(figsize=(7, 3.9))
    # Share of each stage in the total compute of every size.
    _style_axes(ax1, grid_axis="x")
    totals = [cost["models"][l]["total"]["su"] for l in labels]
    data: Dict[str, object] = {"total_su": dict(zip(labels, totals))}
    left = np.zeros(len(labels))
    for stage, name, color in stages:
        su = np.array([cost["models"][l][stage]["su"] for l in labels])
        share = 100 * su / np.array(totals)
        ax1.barh(
            range(len(labels)),
            share,
            left=left,
            height=0.55,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            label=name,
        )
        for y, (s, l0) in enumerate(zip(share, left)):
            # Print a share only where it fits inside the segment.
            if s >= 9:
                ax1.text(l0 + s / 2, y, f"{s:.0f}%", ha="center", va="center", fontsize=8, color=_text_color_on(color))
        left = left + share
        data[stage] = {l: float(v) for l, v in zip(labels, su)}
    for y, t in enumerate(totals):
        ax1.text(101.5, y, f"{t:,.0f} SU", va="center", fontsize=8.5, color=_INK)
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels)
    ax1.set_ylim(len(labels) - 0.4, -0.6)
    ax1.set_xlim(0, 120)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=4)
    _title(ax1, "Share of each stage in a model's compute")
    _labels(ax1, xlabel="Share of the compute of the model (%)")
    fig.tight_layout()
    _save(ctx, fig, "fig9_cost")
    return data


def _smooth(values: Sequence[float], window: int) -> np.ndarray:
    """
    Moving average whose window shrinks at the two ends of the series.

    :param window: number of points of the window, odd
    """
    arr = np.asarray(values, dtype=float)
    half = window // 2
    return np.array(
        [arr[max(0, i - half) : i + half + 1].mean() for i in range(len(arr))]
    )


def _fig_training_curves(ctx: _Ctx) -> dict:
    """
    Pretraining validation loss against tokens and GRPO training reward against
    steps, for the six sizes (research questions 1 and 3).
    """
    curves = _read_json(
        os.path.join(ctx.results_dir, "analysis", "training_curves.json")
    )
    labels = ctx.size_labels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    loss_at_equal: Dict[str, float] = {}
    final_loss: Dict[str, float] = {}
    # Left: validation loss against the tokens seen. The dashed line marks the
    # tokens at which the sizes are compared in the text.
    _style_axes(ax1, grid_axis="both")
    ax1.axvline(_EQUAL_TOKENS / 1e9, color=_MUTED, lw=1, ls=(0, (4, 3)))
    for label, color in zip(labels, _SIZE_COLORS):
        val = curves["pretraining"][label]["val"]
        tokens = np.array(val["tokens"]) / 1e9
        loss = np.array(val["loss"])
        ax1.plot(tokens, loss, "-", color=color, lw=2)
        loss_at_equal[label] = float(np.interp(_EQUAL_TOKENS / 1e9, tokens, loss))
        final_loss[label] = float(loss[-1])
        ax1.plot(
            [_EQUAL_TOKENS / 1e9],
            [loss_at_equal[label]],
            "o",
            color=color,
            ms=5,
            mec="white",
            mew=1.2,
        )
        ax1.text(
            tokens[-1] * 1.07,
            loss[-1],
            label,
            color=color,
            fontsize=8.5,
            va="center",
            fontweight="semibold",
        )
    ax1.set_xscale("log")
    ax1.set_xticks([0.1, 0.5, 1, 2, 5, 12])
    ax1.set_xticklabels(["0.1B", "0.5B", "1B", "2B", "5B", "12B"])
    ax1.xaxis.set_minor_locator(NullLocator())
    # The first validation points (loss above 3) would squeeze the rest.
    ax1.set_xlim(0.045, 20)
    ax1.set_ylim(1.0, 3.2)
    _title(ax1, "Validation loss while pretraining")
    _labels(ax1, xlabel="Tokens seen (log scale)", ylabel="Validation loss")
    # Right: share of correct answers in the GRPO training batches (32 problems with
    # 8 answers each per step), raw and smoothed.
    _style_axes(ax2)
    grpo: Dict[str, Dict[str, float]] = {}
    for label, color in zip(labels, _SIZE_COLORS):
        run = curves["grpo"][label]
        step = np.array(run["step"])
        correct = 100 * np.array(run["correctness"])
        smooth = _smooth(correct, _SMOOTH_WINDOW)
        ax2.plot(step, correct, "-", color=color, lw=0.8, alpha=0.25)
        ax2.plot(step, smooth, "-", color=color, lw=2)
        ax2.text(
            step[-1] + 12,
            smooth[-1],
            label,
            color=color,
            fontsize=8.5,
            va="center",
            fontweight="semibold",
        )
        grpo[label] = {
            "first_50_steps": float(correct[:_GRPO_EDGE_POINTS].mean()),
            "last_50_steps": float(correct[-_GRPO_EDGE_POINTS:].mean()),
            "learning_rate": run["learning_rate"],
        }
    ax2.set_xlim(0, 1100)
    ax2.set_ylim(bottom=0)
    _title(ax2, "GRPO training reward")
    _labels(
        ax2, xlabel="GRPO step", ylabel="Correct answers in the batch (%)"
    )
    fig.tight_layout()
    _save(ctx, fig, "fig10_training_curves")
    return {
        "sizes": labels,
        "tokens_compared_billion": _EQUAL_TOKENS / 1e9,
        "val_loss_at_compared_tokens": loss_at_equal,
        "final_val_loss": final_loss,
        "grpo_training_correct_percent": grpo,
    }


def _ops_of(prompt: str) -> int:
    """
    Count the operations of an arithmetic prompt.

    E.g., `Problem: 1 + 2 * 3 = ?` has 2 operations.
    """
    match = _EXPR_RE.search(prompt)
    if match is None:
        raise ValueError(f"not an arithmetic prompt: '{prompt[:60]}'")
    return len(_OPERATOR_RE.findall(match.group(1)))


def _ops_correct_and_valid(
    ctx: _Ctx, run: str
) -> Tuple[List[float], List[float]]:
    """
    Share (%) of arithmetic problems with a correct final answer, and with every
    step correct, for each number of operations 1 to 8.

    The answers come from the saved greedy predictions. They are checked against
    the accuracy by operations that the evaluation saved.

    :param run: run name, e.g., `pt2_q125m`
    :return: (final answer correct, every step correct), eight values each
    """
    correct: Dict[int, List[bool]] = {k: [] for k in _OPS}
    valid: Dict[int, List[bool]] = {k: [] for k in _OPS}
    for part in ("m1_test_id", "m1_test_extrap"):
        path = os.path.join(
            ctx.results_dir, "eval", run, "synthetic", f"pred_{part}.jsonl"
        )
        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                k = _ops_of(row["prompt"])
                correct[k].append(bool(row["correct"]))
                valid[k].append(scorers.math_steps_valid(row["completion"]))
    per_set = _per_set_metrics(ctx, run, "synthetic")
    for k in _OPS:
        part = "m1_test_id" if k <= 4 else "m1_test_extrap"
        saved = per_set[part][f"exact_match@ops={k}"]
        if abs(np.mean(correct[k]) - saved) > 1e-6:
            raise ValueError(f"'{run}': accuracy at {k} operations differs")
    return (
        [100 * float(np.mean(correct[k])) for k in _OPS],
        [100 * float(np.mean(valid[k])) for k in _OPS],
    )


def _fig_failure_mode(ctx: _Ctx) -> dict:
    """
    Arithmetic problems solved with every step correct against problems with the
    right answer, by number of operations, for the pretrained models.

    Only the pretrained models are drawn: the step checker reads one step per
    line as `a op b = c`, and the models after SFT write the rest of the
    expression on the same line, which it counts as invalid.
    """
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharex=True, sharey=True)
    data: Dict[str, object] = {}
    for ax, (label, key) in zip(axes.flat, ci.SIZES):
        correct, valid = _ops_correct_and_valid(
            ctx, ci.run_name("pretrained", key)
        )
        _style_axes(ax)
        # Dashed line: the end of the training range (1-4 operations).
        ax.axvline(4.5, color=_AXIS, lw=1, ls=(0, (4, 3)))
        ax.fill_between(
            _OPS,
            correct,
            valid,
            where=np.array(valid) >= np.array(correct),
            interpolate=True,
            color=_ORANGE,
            alpha=0.18,
            lw=0,
            label="Steps right, answer wrong",
        )
        ax.plot(
            _OPS,
            valid,
            "-o",
            color=_ORANGE,
            lw=2,
            ms=4.5,
            mec="white",
            mew=1,
            label="Every step correct",
        )
        ax.plot(
            _OPS,
            correct,
            "-o",
            color=_BLUE,
            lw=2,
            ms=4.5,
            mec="white",
            mew=1,
            label="Final answer correct",
        )
        ax.set_xticks(_OPS)
        ax.set_ylim(0, 103)
        _title(ax, label)
        data[label] = {
            "operations": _OPS,
            "final_answer_correct_percent": correct,
            "every_step_correct_percent": valid,
        }
    axes[0][0].legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in axes[1]:
        _labels(ax, xlabel="Number of operations")
    for ax in axes[:, 0]:
        _labels(ax, ylabel="Problems (%)")
    fig.tight_layout()
    _save(ctx, fig, "fig11_failure_mode")
    return data


def _table_inference_modes(ctx: _Ctx) -> dict:
    """
    Greedy, majority-of-8 and pass@8 accuracy (%) of the final models.

    This entry has no image: it is the data of a table of the paper.
    """
    out: Dict[str, object] = {}
    for label, key in ci.SIZES:
        per_set = _per_set_metrics(ctx, ci.run_name("grpo", key), "real")
        out[label] = {
            name: {
                "greedy": 100 * per_set[metrics_set]["exact_match"],
                "majority@8": 100 * per_set[metrics_set]["majority@8"],
                "pass@8": 100 * per_set[metrics_set]["pass@8"],
            }
            for name, metrics_set in (
                ("GSM8K", "real_gsm8k-test"),
                ("SVAMP", "real_svamp"),
            )
        }
    return out


def _table_hyperparameters(ctx: _Ctx) -> dict:
    """
    Training settings of the six final models, as exported by
    `export_training_curves.py` from the run configs.

    This entry has no image: it is the data of a table of the paper.
    """
    curves = _read_json(
        os.path.join(ctx.results_dir, "analysis", "training_curves.json")
    )
    return {label: curves["settings"][label] for label in ctx.size_labels}


# Figure key -> function.
_FIGURES: Dict[str, Callable[[_Ctx], dict]] = {
    "scaling": _fig_scaling,
    "arithmetic": _fig_arithmetic,
    "proofwriter": _fig_proofwriter,
    "stages": _fig_stages,
    "grpo": _fig_grpo,
    "generalization": _fig_generalization,
    "ablations": _fig_ablations,
    "baselines": _fig_baselines,
    "cost": _fig_cost,
    "training_curves": _fig_training_curves,
    "failure_mode": _fig_failure_mode,
    "inference_modes": _table_inference_modes,
    "hyperparameters": _table_hyperparameters,
}

# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    """
    Build the argument parser.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results_dir", default="results", help="Evaluation results")
    parser.add_argument("--models_dir", default="models", help="Training runs")
    parser.add_argument(
        "--eval_set_dir",
        default="data/processed/corpus_v2/eval",
        help="Evaluation sets",
    )
    parser.add_argument("--out_dir", default="reports/figures", help="Output dir")
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=sorted(_FIGURES),
        default=sorted(_FIGURES),
        help="Figures to make",
    )
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--n_boot", type=int, default=2000, help="Bootstrap resamples")
    parser.add_argument(
        "-v",
        dest="log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Verbosity",
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    """
    Make the selected figures and write the table view of their data.
    """
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    _setup_style()
    os.makedirs(args.out_dir, exist_ok=True)
    ctx = _Ctx(
        results_dir=args.results_dir,
        models_dir=args.models_dir,
        eval_set_dir=args.eval_set_dir,
        out_dir=args.out_dir,
        dpi=args.dpi,
        n_boot=args.n_boot,
    )
    table: Dict[str, object] = {}
    for key in args.figures:
        _LOG.info("making figure '%s'", key)
        table[key] = _FIGURES[key](ctx)
    # Merge with the data of figures made earlier, so a partial run keeps them.
    path = os.path.join(args.out_dir, "figure_data.json")
    if os.path.exists(path):
        table = {**_read_json(path), **table}
    with open(path, "w") as f:
        json.dump(table, f, indent=2)
    _LOG.info("wrote '%s'", path)


if __name__ == "__main__":
    _main(_parse())
