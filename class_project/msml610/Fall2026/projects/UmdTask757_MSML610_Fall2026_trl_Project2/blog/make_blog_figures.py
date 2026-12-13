"""
Make the blog post figures from the saved training logs and summaries.

Every number is read from `results/`, except the v1 to v3 pair counts and
reward model accuracies: only v4 kept its training logs in the repo, so those
values are copied from the cluster logs as reported in `trl.example.ipynb`
(Parts 3 to 5).

Usage, from the project folder:

    python blog/make_blog_figures.py

Import as:

import blog.make_blog_figures as bmblfi
"""

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = Path(__file__).resolve().parent / "figures"
DPI = 200

# Light mode palette: categorical slots 1 and 2, neutral gray for base models.
SIZE_COLORS = {"0.5b": "#257de0", "1.5b": "#f47230"}
SIZE_LABELS = {"0.5b": "Qwen2.5-0.5B", "1.5b": "Qwen2.5-1.5B"}
BASE_COLOR = "#9c9c9c"
TUNED_COLOR = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

# From the cluster logs, as reported in trl.example.ipynb Parts 3 to 5 (v1 to
# v3) and in results/train_v4/*/metrics.json (v4).
PAIRS_BY_VERSION = [
    ("v1: keyword rule", 1755),
    ("v2: LLM judge (Qwen3-8B)", 908),
    ("v3: expert vs base", 8828),
    ("v4: one verified fact", 537),
]
RM_ACC_V1_V3 = [
    ("v1: keyword rule", 75.6),
    ("v2: LLM judge (Qwen3-8B)", 67.0),
    ("v3: expert vs base", 99.9),
]


def _style() -> None:
    """
    Set a quiet, consistent matplotlib style for every figure.
    """
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, name: str, note: str = "") -> Path:
    """
    Add a source note and save a figure as PNG.

    :param fig: figure to save
    :param name: file name without folder
    :param note: source note printed under the figure
    :return: path of the saved file
    """
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=TEXT_2, va="bottom")
    path = FIG_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _log_history(stage: str, size: str) -> pd.DataFrame:
    """
    Load the TRL `log_history.json` of one v4 training run.

    :param stage: `sft`, `dpo` or `reward`
    :param size: `0.5b` or `1.5b`
    :return: one row per logged training step, without eval and summary rows
    """
    path = RESULTS_DIR / "train_v4" / f"{stage}_model_v4_{size}"
    with open(path / "log_history.json") as f:
        df = pd.DataFrame(json.load(f))
    df = df[df["loss"].notna()] if "loss" in df else df
    return df.reset_index(drop=True)


def _metrics(stage: str, size: str) -> Dict:
    """
    Load the `metrics.json` of one v4 training run.

    :param stage: `sft`, `dpo` or `reward`
    :param size: `0.5b` or `1.5b`
    :return: the saved metrics
    """
    path = RESULTS_DIR / "train_v4" / f"{stage}_model_v4_{size}"
    with open(path / "metrics.json") as f:
        return json.load(f)


def _end_label(
    ax: plt.Axes, x: float, y: float, text: str, color: str, dy: float = 0
) -> None:
    """
    Write a direct label just right of a line end.

    :param ax: axes to draw on
    :param x: x of the line end
    :param y: y of the line end
    :param text: label text
    :param color: color of the small marker beside the label
    :param dy: vertical text offset in points, to separate close labels
    """
    ax.plot([x], [y], "o", color=color, markersize=5)
    ax.annotate(
        text,
        (x, y),
        xytext=(6, dy),
        textcoords="offset points",
        va="center",
        fontsize=8.5,
        color=TEXT,
    )


def _bar_values(
    ax: plt.Axes, ys: Sequence[float], xs: Sequence[float], fmt: str
) -> None:
    """
    Write each horizontal bar's value at its end.

    :param ax: axes to draw on
    :param ys: bar positions
    :param xs: bar values
    :param fmt: format string for the value
    """
    for y, x in zip(ys, xs):
        ax.annotate(
            fmt.format(x),
            (x, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=TEXT,
        )


# #############################################################################
# Figures
# #############################################################################


def fig_sft_training() -> Path:
    """
    Plot v4 SFT loss and token accuracy for both student sizes.

    :return: path of the saved figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    panels = [
        ("loss", "Training loss (cross-entropy, answer tokens)"),
        ("mean_token_accuracy", "Next-token accuracy on answer tokens"),
    ]
    epoch2 = None
    for ax, (key, title) in zip(axes, panels):
        for size, color in SIZE_COLORS.items():
            df = _log_history("sft", size)
            ax.plot(df["step"], df[key], color=color)
            last = df.iloc[-1]
            _end_label(
                ax,
                last["step"],
                last[key],
                f"{SIZE_LABELS[size]}  {last[key]:.2f}",
                color,
            )
            epoch2 = int(df.loc[df["epoch"] >= 1.0, "step"].iloc[0])
        ax.axvline(epoch2, color=TEXT_2, linestyle="--", linewidth=1)
        ax.annotate(
            "epoch 2 starts",
            (epoch2, 0.5),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            color=TEXT_2,
        )
        ax.set_title(title)
        ax.set_xlabel("optimizer step (effective batch 16)")
        ax.set_xlim(0, 1400)
    m5, m15 = _metrics("sft", "0.5b"), _metrics("sft", "1.5b")
    fig.suptitle(
        "SFT on 8,770 grounded teacher answers: 2 epochs, lr 1e-5, "
        "full fine-tuning",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    note = (
        "Source: results/train_v4/sft_model_v4_*/log_history.json. "
        f"Peak GPU memory {m5['peak_gpu_mem_gb']} GB (0.5B), "
        f"{m15['peak_gpu_mem_gb']} GB (1.5B), Adafactor, bf16."
    )
    return _save(fig, "01_sft_training.png", note)


def fig_preference_signals() -> Path:
    """
    Compare the four preference signals: pair count and reward model accuracy.

    :return: path of the saved figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    # Pair counts.
    ax = axes[0]
    names = [n for n, _ in PAIRS_BY_VERSION][::-1]
    vals = [v for _, v in PAIRS_BY_VERSION][::-1]
    ys = range(len(names))
    ax.barh(ys, vals, height=0.55, color=TUNED_COLOR)
    _bar_values(ax, ys, vals, "{:,}")
    ax.set_yticks(list(ys), names)
    ax.set_xlim(0, 10500)
    ax.set_title("Preference pairs built")
    ax.set_xlabel("pairs (before the held-out split)")
    ax.grid(axis="y", visible=False)
    # Reward model held-out accuracy.
    ax = axes[1]
    rows = list(RM_ACC_V1_V3)
    for size in ["0.5b", "1.5b"]:
        acc = 100 * _metrics("reward", size)["eval"]["eval_accuracy"]
        rows.append((f"v4: one verified fact ({size.upper()})", acc))
    names = [n for n, _ in rows][::-1]
    vals = [v for _, v in rows][::-1]
    ys = range(len(names))
    ax.barh(ys, vals, height=0.55, color=TUNED_COLOR)
    _bar_values(ax, ys, vals, "{:.1f}%")
    ax.axvline(50, color=TEXT_2, linestyle="--", linewidth=1)
    ax.annotate(
        "chance",
        (50, len(names) - 0.4),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_2,
    )
    ax.set_yticks(list(ys), names)
    ax.set_xlim(0, 112)
    ax.set_title("Reward model accuracy on held-out pairs")
    ax.set_xlabel("pairs ordered correctly (%)")
    ax.grid(axis="y", visible=False)
    fig.suptitle(
        "Four ways to say which answer is better",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    note = (
        "v1 to v3: cluster logs as reported in trl.example.ipynb Parts 3 to 5. "
        "v4: results/train_v4/reward_model_v4_*/metrics.json (54 held-out "
        "pairs). High accuracy can mean an easy shortcut (v3: style)."
    )
    return _save(fig, "02_preference_signals.png", note)


def fig_v1_v2_reward_hacking() -> Path:
    """
    Show that v1 and v2 moved the proxies but not the judge score.

    :return: path of the saved figure
    """
    df = pd.read_csv(RESULTS_DIR / "final" / "summary.csv").set_index("model")
    models = [
        ("base", "Base 0.5B"),
        ("v1_keyword", "v1 keyword"),
        ("v2_judge", "v2 judge labels"),
    ]
    colors = [BASE_COLOR, TUNED_COLOR, TUNED_COLOR]
    panels = [
        (
            "keyword_caution_score",
            "v1 keyword reward\n(what v1 optimized)",
            "{:.2f}",
            1.0,
            (0, 6.5),
        ),
        (
            "disclaimer_rate",
            "Answers with a disclaimer",
            "{:.0f}%",
            100.0,
            (0, 60),
        ),
        (
            "judge_score",
            "LLM judge score, 1 to 10\n(OLMo-2-7B)",
            "{:.2f}",
            1.0,
            (0, 10),
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (col, title, fmt, scale, lim) in zip(axes, panels):
        vals = [scale * df.loc[m, col] for m, _ in models]
        ys = list(range(len(models)))[::-1]
        ax.barh(ys, vals, height=0.55, color=colors)
        _bar_values(ax, ys, vals, fmt)
        ax.set_yticks(ys, [n for _, n in models])
        ax.set_xlim(*lim)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle(
        "v1 and v2: the proxies moved, the judge barely did",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    note = (
        "Source: results/final/summary.csv, 200 test questions. "
        "v1's own reward model preferred v1 answers 85.5% of the time "
        "(results/final/eval_summary.csv)."
    )
    return _save(fig, "03_v1_v2_reward_hacking.png", note)


def fig_v3_quiz() -> Path:
    """
    Show the v3 DPO quiz collapse next to the v4 quiz results.

    :return: path of the saved figure
    """
    v3 = pd.read_csv(RESULTS_DIR / "final_v3" / "summary.csv").set_index("model")
    v4 = pd.read_csv(RESULTS_DIR / "final_v4" / "summary.csv").set_index("model")
    left = [
        ("base", "Base 0.5B", 100 * v3.loc["base", "quiz_accuracy"]),
        ("v3_sft", "v3 SFT", 100 * v3.loc["v3_sft", "quiz_accuracy"]),
        (
            "v3_sft_dpo",
            "v3 SFT + DPO",
            100 * v3.loc["v3_sft_dpo", "quiz_accuracy"],
        ),
    ]
    right = [
        (m, n, v4.loc[m, "quiz_pct"])
        for m, n in [
            ("base_0.5b_rag", "Base 0.5B + passages"),
            ("v4_sft_0.5b", "v4 SFT 0.5B"),
            ("v4_dpo_0.5b", "v4 SFT + DPO 0.5B"),
            ("base_1.5b_rag", "Base 1.5B + passages"),
            ("v4_sft_1.5b", "v4 SFT 1.5B"),
            ("v4_dpo_1.5b", "v4 SFT + DPO 1.5B"),
        ]
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.4]}
    )
    unparsed = int(v3.loc["v3_sft_dpo", "quiz_unparsed"])
    for ax, rows, title in [
        (axes[0], left, "v3 (graded by OLMo-2-7B)"),
        (axes[1], right, "v4 (graded by phi-4)"),
    ]:
        ys = list(range(len(rows)))[::-1]
        vals = [v for _, _, v in rows]
        colors = [
            BASE_COLOR if m.startswith("base") else TUNED_COLOR
            for m, _, _ in rows
        ]
        ax.barh(ys, vals, height=0.55, color=colors)
        _bar_values(ax, ys, vals, "{:.0f}%")
        ax.set_yticks(ys, [n for _, n, _ in rows])
        ax.set_xlim(0, 112)
        ax.set_title(title)
        ax.set_xlabel("quiz accuracy, 30 true or false statements (%)")
        ax.grid(axis="y", visible=False)
    axes[0].annotate(
        f"{unparsed} of 30 answers did not\nstart with True or False",
        (100 * v3.loc["v3_sft_dpo", "quiz_accuracy"], 0),
        xytext=(40, -2),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_2,
        va="center",
    )
    fig.suptitle(
        "Style pairs (v3) broke instruction following; fact pairs (v4) "
        "did not",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    note = (
        "Sources: results/final_v3/summary.csv and "
        "results/final_v4/summary.csv. Graders differ between panels."
    )
    return _save(fig, "04_v3_v4_quiz.png", note)


def fig_v4_fact_pairs() -> Path:
    """
    Plot the v4 fact pairs by corruption type, before and after the filter.

    :return: path of the saved figure
    """
    m = _metrics("dpo", "0.5b")["pair_filter"]
    by_type = m["by_type"]
    types = ["negation", "dollar", "percent", "year", "age"]
    labels = {
        "negation": "Negation (can / cannot)",
        "dollar": "Dollar amount",
        "percent": "Percent",
        "year": "Year",
        "age": "Age",
    }
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ys = list(range(len(types)))[::-1]
    before = [by_type[t]["before"] for t in types]
    after = [by_type[t]["after"] for t in types]
    h = 0.36
    ax.barh(
        [y + h / 2 + 0.02 for y in ys],
        before,
        height=h,
        color=BASE_COLOR,
        label="Built (842)",
    )
    ax.barh(
        [y - h / 2 - 0.02 for y in ys],
        after,
        height=h,
        color=TUNED_COLOR,
        label="Kept after filter (537)",
    )
    _bar_values(ax, [y + h / 2 + 0.02 for y in ys], before, "{:,}")
    _bar_values(ax, [y - h / 2 - 0.02 for y in ys], after, "{:,}")
    ax.set_yticks(ys, [labels[t] for t in types])
    ax.set_xlim(0, 790)
    ax.set_xlabel("preference pairs")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    r = m["drop_reasons"]
    ax.set_title("v4 fact pairs by the kind of fact that was changed")
    fig.tight_layout()
    note = (
        f"Dropped: {r['low_entail_before']} with NLI support below 0.9 before "
        f"the edit, {r['advice_negation']} negations of advice "
        f"({r['both']} both). Source: results/train_v4/*/metrics.json."
    )
    return _save(fig, "05_v4_fact_pairs.png", note)


def _smooth_plot(
    ax: plt.Axes, df: pd.DataFrame, key: str, size: str, window: int = 5
) -> Tuple[float, float]:
    """
    Plot a noisy per-step series faintly with its rolling mean on top.

    :param ax: axes to draw on
    :param df: training log
    :param key: column to plot
    :param size: student size, for the color
    :param window: rolling mean window in logged steps
    :return: the last step and last smoothed value
    """
    color = SIZE_COLORS[size]
    ax.plot(df["step"], df[key], color=color, alpha=0.25, linewidth=1)
    sm = df[key].rolling(window, min_periods=1).mean()
    ax.plot(df["step"], sm, color=color)
    return float(df["step"].iloc[-1]), float(sm.iloc[-1])


def fig_v4_dpo_training() -> Path:
    """
    Plot v4 DPO loss, reward accuracy and margin, and reward model accuracy.

    :return: path of the saved figure
    """
    panels: List[Tuple[str, str, str]] = [
        ("dpo", "loss", "DPO loss"),
        ("dpo", "rewards/accuracies", "DPO: chosen beats rejected (train)"),
        ("dpo", "rewards/margins", "DPO reward margin (train)"),
        ("reward", "accuracy", "Reward model accuracy (train)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (stage, key, title) in zip(axes, panels):
        ends = {}
        for size in SIZE_COLORS:
            df = _log_history(stage, size)
            ends[size] = _smooth_plot(ax, df, key, size)
        # Push the higher end label up and the lower one down.
        top = max(ends, key=lambda s: ends[s][1])
        fmt = "{:.0%}" if "acc" in key else "{:.2f}"
        for size, (x, y) in ends.items():
            _end_label(
                ax,
                x,
                y,
                f"{size.upper()} {fmt.format(y)}",
                SIZE_COLORS[size],
                dy=7 if size == top else -7,
            )
        if key == "loss":
            ax.axhline(0.693, color=TEXT_2, linestyle="--", linewidth=1)
            ax.annotate(
                "ln 2: no preference",
                (35, 0.693),
                xytext=(0, 4),
                textcoords="offset points",
                fontsize=8,
                color=TEXT_2,
            )
        if "acc" in key:
            ax.set_ylim(-0.05, 1.08)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlim(0, ax.get_xlim()[1] * 1.3)
        ax.set_title(title)
        ax.set_xlabel("optimizer step (16 pairs each)")
    d5, d15 = (_metrics("dpo", s)["eval"] for s in ["0.5b", "1.5b"])
    fig.suptitle(
        "v4 DPO on 483 fact pairs: beta 0.3, lr 5e-7, 2 epochs, starting "
        "from the SFT model",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    note = (
        "Thin lines: each logged step; bold: 5-step mean. Held-out (54 pairs):"
        f" DPO accuracy {d5['eval_rewards/accuracies']:.1%} (0.5B), "
        f"{d15['eval_rewards/accuracies']:.1%} (1.5B). "
        "Source: results/train_v4/{dpo,reward}_model_v4_*/log_history.json."
    )
    return _save(fig, "06_v4_dpo_training.png", note)


def fig_results_by_judge() -> Path:
    """
    Plot each evaluation's scores in its own panel, one per judge setup.

    :return: path of the saved figure
    """
    e1 = pd.read_csv(RESULTS_DIR / "final" / "summary.csv").set_index("model")
    e2 = pd.read_csv(RESULTS_DIR / "final_v3" / "summary.csv").set_index("model")
    e3 = pd.read_csv(RESULTS_DIR / "final_v4" / "summary.csv").set_index("model")
    p1 = [
        ("base", "Base 0.5B"),
        ("v1_keyword", "v1 keyword"),
        ("v2_judge", "v2 judge labels"),
    ]
    p2 = [
        ("base", "Base 0.5B"),
        ("v1_keyword", "v1 keyword"),
        ("v2_judge", "v2 judge labels"),
        ("v3_sft", "v3 SFT"),
        ("v3_sft_dpo", "v3 SFT + DPO"),
    ]
    p3 = [
        ("base_0.5b_rag", "Base 0.5B + passages"),
        ("v3_dpo_0.5b", "v3 SFT + DPO 0.5B"),
        ("v4_sft_0.5b", "v4 SFT 0.5B"),
        ("v4_dpo_0.5b", "v4 SFT + DPO 0.5B"),
        ("base_1.5b_rag", "Base 1.5B + passages"),
        ("v4_sft_1.5b", "v4 SFT 1.5B"),
        ("v4_dpo_1.5b", "v4 SFT + DPO 1.5B"),
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.25]}
    )
    specs = [
        (axes[0], e1, p1, "judge_score", None, "Eval 1: OLMo-2-7B\n(v1, v2)"),
        (
            axes[1],
            e2,
            p2,
            "judge_score",
            None,
            "Eval 2: OLMo-2-7B, new prompt\n(adds missing information)",
        ),
        (
            axes[2],
            e3,
            p3,
            "overall_mean",
            ("overall_lo", "overall_hi"),
            "Eval 3: phi-4, with 95% bootstrap CI\n(final, all v4 models)",
        ),
    ]
    for ax, df, rows, col, ci, title in specs:
        ys = list(range(len(rows)))[::-1]
        for y, (m, _) in zip(ys, rows):
            color = BASE_COLOR if m.startswith("base") else TUNED_COLOR
            v = df.loc[m, col]
            if ci:
                ax.plot(
                    [df.loc[m, ci[0]], df.loc[m, ci[1]]],
                    [y, y],
                    color=color,
                    linewidth=2,
                )
            ax.plot(
                [v],
                [y],
                "o",
                color=color,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=2,
            )
            ax.annotate(
                f"{v:.2f}",
                (v, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=TEXT,
            )
        ax.set_yticks(ys, [n for _, n in rows])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_title(title)
        ax.set_xlabel("mean score, 1 to 10")
    axes[0].set_xlim(7.2, 8.2)
    axes[1].set_xlim(7.6, 9.0)
    axes[2].set_xlim(5.2, 9.0)
    fig.suptitle(
        "Results on the 200 test questions (scales differ by judge: compare "
        "within a panel only)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    note = (
        "Sources: results/final/summary.csv, results/final_v3/summary.csv,"
        " results/final_v4/summary.csv. Gray: base models."
    )
    return _save(fig, "07_results_by_judge.png", note)


def main() -> None:
    """
    Make every blog figure into `blog/figures/`.
    """
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for make in [
        fig_sft_training,
        fig_preference_signals,
        fig_v1_v2_reward_hacking,
        fig_v3_quiz,
        fig_v4_fact_pairs,
        fig_v4_dpo_training,
        fig_results_by_judge,
    ]:
        print("saved", make().relative_to(PROJECT_DIR))


if __name__ == "__main__":
    main()
