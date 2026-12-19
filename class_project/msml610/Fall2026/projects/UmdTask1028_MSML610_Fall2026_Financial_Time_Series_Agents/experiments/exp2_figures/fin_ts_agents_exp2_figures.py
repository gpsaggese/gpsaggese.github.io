#!/usr/bin/env python
"""
Draw the research figures of Experiment 2 from the saved results.

The figures read only `experiments/exp2_trials/results.json`,
`experiments/exp2_trials/metrics.json`, and, when present,
`experiments/exp2_regrade/results.json`; no number is typed by hand.
- `fig1_outcome_pipeline`: per framework, the trials that reach each stage, from a
  submitted script to strict success, out of the scheduled trials
- `fig2_task_by_framework`: verifier tests passed per task and framework, per attempt
- `fig3_numerical_accuracy`: numerical coverage and accuracy on the visible input
- `fig4_failure_labels`: first-failure labels per framework
- `fig5_runtime`: agent execution time per trial, with the 600 s limit
- `fig6_consistency`: the outcome classes of the 2 attempts per instance
- `fig7_strict_vs_diagnostic`: per trial, numerical coverage and accuracy, by
  strict reward
- No historical versus synthetic figure: the experiment has no historical data (`D89`)

Colors: the framework identity takes the first 3 validated categorical slots;
count grids take one sequential blue ramp. Static PNG (200 dpi) and PDF.

Usage, from the project dir, with matplotlib (not in the benchmark images):
> ~/.local/share/fin_ts_agents/analysis_venv/bin/python \
    experiments/exp2_figures/fin_ts_agents_exp2_figures.py

Import as:

import experiments.exp2_figures.fin_ts_agents_exp2_figures as eeffaef
"""

import collections
import json
import math
import os
import random
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
_TRIALS_DIR = os.path.join(_PROJECT_DIR, "experiments", "exp2_trials")
# Dir where `_save()` writes the figures; `render_figures()` sets it.
_output_dir = _THIS_DIR
FIGURE_NAMES = [
    "fig1_outcome_pipeline",
    "fig2_task_by_framework",
    "fig3_numerical_accuracy",
    "fig4_failure_labels",
    "fig5_runtime",
    "fig6_consistency",
    "fig7_strict_vs_diagnostic",
]

CONFIGS = ["A5i16", "A7i16", "A8b"]
NAMES = {"A5i16": "Goose", "A7i16": "OpenCode", "A8b": "OpenHands"}
COLORS = {"A5i16": "#257de0", "A7i16": "#f47230", "A8b": "#00b894"}
CASES = [
    "FTS-01A",
    "FTS-01B",
    "FTS-02A",
    "FTS-03A",
    "FTS-04A",
    "FTS-05A",
    "FTS-07A",
    "FTS-09A",
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = mcolors.LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
)
LABELS = [
    "infrastructure_failure",
    "timeout",
    "no_submission",
    "tool_use_failure",
    "contract_violation",
    "numerical_error",
    "execution_error",
    "generalization_failure",
    "financial_methodology_error",
    "temporal_leakage",
    "passed",
]


def _load(path: str) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": TEXT2,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "text.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.dpi": 100,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def _save(fig: Any, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(_output_dir, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def _note(fig: Any, text: str) -> None:
    fig.text(
        0.0, -0.02, text, fontsize=8, color=TEXT2, ha="left", va="top", wrap=True
    )


def _ran(trials: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [t for t in trials if t.get("scored")]


def fig1_pipeline(trials: List[Dict[str, Any]]) -> None:
    stages = [
        ("Script submitted", lambda t: t["submission"]["script_present"]),
        (
            "Script runs on visible input",
            lambda t: (
                t["submission"]["rerun_on_visible_input"]
                in ("reproduced", "ran")
            ),
        ),
        (
            "All required outputs",
            lambda t: (
                t["submission"]["required_outputs_present"]
                == t["submission"]["required_outputs"]
            ),
        ),
        (
            "Format test T2 passed",
            lambda t: (
                not any(f["group"] == "T2" for f in t["failed_tests"])
                and t["tests_total"] > 0
            ),
        ),
        (
            "Visible values T3 passed",
            lambda t: (
                not any(f["group"] == "T3" for f in t["failed_tests"])
                and t["tests_total"] > 0
            ),
        ),
        (
            "Hidden variants T5 passed",
            lambda t: (
                not any(f["group"] == "T5" for f in t["failed_tests"])
                and t["tests_total"] > 0
            ),
        ),
        ("Strict success (reward 1)", lambda t: t.get("reward") == 1),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    height = 0.26
    sched = {c: sum(1 for t in trials if t["config"] == c) for c in CONFIGS}
    for i, c in enumerate(CONFIGS):
        rows = [t for t in _ran(trials) if t["config"] == c]
        counts = [sum(1 for t in rows if pred(t)) for _, pred in stages]
        ys = [k + (i - 1) * height for k in range(len(stages))]
        ax.barh(
            ys,
            counts,
            height=height - 0.04,
            color=COLORS[c],
            label=f"{NAMES[c]} (n={sched[c]} scheduled)",
        )
        for y, n in zip(ys, counts):
            ax.text(
                n + 0.15,
                y,
                f"{n}/{sched[c]}",
                va="center",
                fontsize=7.5,
                color=TEXT,
            )
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels([s for s, _ in stages])
    ax.invert_yaxis()
    ax.set_xlim(0, max(sched.values()) + 2)
    ax.set_xlabel("Trials reaching the stage (count)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("Where trials stop: from a submitted script to strict success")
    _note(
        fig,
        "Each stage counts trials independently (a later stage can exceed an earlier one only when its test runs on collected files). Unscored or unrun trials count in n but in no stage.",
    )
    _save(fig, "fig1_outcome_pipeline")


def fig2_heatmap(trials: List[Dict[str, Any]]) -> None:
    cell = {}
    for t in _ran(trials):
        cell.setdefault((t["case"], t["config"]), {})[t["attempt"]] = t
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    grid = []
    for case in CASES:
        row = []
        for c in CONFIGS:
            ts = cell.get((case, c), {})
            fr = [
                ts[a]["tests_passed"] / ts[a]["tests_total"]
                for a in ts
                if ts[a]["tests_total"]
            ]
            row.append(sum(fr) / len(fr) if fr else float("nan"))
        grid.append(row)
    im = ax.imshow(grid, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i, case in enumerate(CASES):
        for j, c in enumerate(CONFIGS):
            ts = cell.get((case, c), {})
            parts = []
            for a in (1, 2):
                if a in ts:
                    t = ts[a]
                    mark = " PASS" if t.get("reward") == 1 else ""
                    parts.append(
                        f"a{a}: {t['tests_passed']}/{t['tests_total']}{mark}"
                    )
                else:
                    parts.append(f"a{a}: not run")
            v = grid[i][j]
            color = "white" if not math.isnan(v) and v > 0.6 else TEXT
            ax.text(
                j,
                i,
                "\n".join(parts),
                ha="center",
                va="center",
                fontsize=7,
                color=color,
            )
    ax.set_xticks(range(len(CONFIGS)))
    ax.set_xticklabels([NAMES[c] for c in CONFIGS])
    ax.set_yticks(range(len(CASES)))
    ax.set_yticklabels(CASES)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Share of verifier tests passed (mean of attempts)")
    ax.set_title(
        "Verifier tests passed per task and framework (2 attempts each)"
    )
    _note(
        fig,
        "Cell text: tests passed / tests run, per attempt; PASS marks a strict reward of 1. Synthetic instances only.",
    )
    _save(fig, "fig2_task_by_framework")


def fig3_numerical(metrics: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=False)
    for ax, key, title in (
        (axes[0], "coverage", "Coverage: comparable / expected values"),
        (axes[1], "accuracy", "Accuracy: matched / comparable values"),
    ):
        for j, c in enumerate(CONFIGS):
            na = (
                metrics["by_config"]["configs"]
                .get(c, {})
                .get("numerical_accuracy", {})
            )
            v = na.get(key)
            if v is None:
                ax.text(
                    j,
                    2,
                    "not\nassessable",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=TEXT2,
                )
                continue
            ax.bar(j, 100 * v, color=COLORS[c], width=0.6)
            num = na["comparable"] if key == "coverage" else na["matched"]
            den = (
                na["expected_defined"] if key == "coverage" else na["comparable"]
            )
            ax.text(
                j,
                100 * v + 2,
                f"{100 * v:.1f}%\n{num:,}/{den:,}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax.set_xticks(range(len(CONFIGS)))
        ax.set_xticklabels([NAMES[c] for c in CONFIGS])
        ax.set_ylim(0, 115)
        ax.set_ylabel("Percent of values")
        ax.set_title(title, fontsize=10)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Partial numerical correctness on the visible input (pooled over scored trials)",
        fontsize=11,
    )
    _note(
        fig,
        "Values align by the documented keys with the task tolerances; a missing file, column, or row lowers coverage and never counts as an error.",
    )
    fig.tight_layout()
    _save(fig, "fig3_numerical_accuracy")


def fig4_failures(metrics: Dict[str, Any], trials: List[Dict[str, Any]]) -> None:
    fails = metrics["by_config"]["failures"]
    counts = collections.Counter()
    for t in _ran(trials):
        first = fails.get(t["slot"], {}).get("first") or "passed"
        counts[(t["config"], first)] += 1
    used = [lab for lab in LABELS if any(counts[(c, lab)] for c in CONFIGS)]
    grid = [[counts[(c, lab)] for lab in used] for c in CONFIGS]
    vmax = max([max(r) for r in grid] + [1])
    fig, ax = plt.subplots(figsize=(1.1 * len(used) + 2.4, 2.9))
    # Keep the 2-line tick labels inside the figure, above the note.
    fig.subplots_adjust(bottom=0.24)
    ax.imshow(grid, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(CONFIGS)):
        for j in range(len(used)):
            v = grid[i][j]
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if v > 0.6 * vmax else TEXT,
            )
    ax.set_xticks(range(len(used)))
    ax.set_xticklabels([u.replace("_", "\n") for u in used], fontsize=8)
    n = {c: sum(1 for t in _ran(trials) if t["config"] == c) for c in CONFIGS}
    ax.set_yticks(range(len(CONFIGS)))
    ax.set_yticklabels([f"{NAMES[c]} (n={n[c]})" for c in CONFIGS])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("First-failure label per scored trial")
    _note(
        fig,
        "One first-failure label per trial, in the precedence order of fin_ts_agents_diagnostics.FAILURE_LABELS; 'passed' is a strict reward of 1.",
    )
    _save(fig, "fig4_failure_labels")


def fig5_runtime(trials: List[Dict[str, Any]]) -> None:
    rnd = random.Random(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for j, c in enumerate(CONFIGS):
        rows = [
            t
            for t in _ran(trials)
            if t["config"] == c and t["runtime_s"]["agent_execution"] is not None
        ]
        xs = [j + rnd.uniform(-0.18, 0.18) for _ in rows]
        ys = [t["runtime_s"]["agent_execution"] for t in rows]
        ax.scatter(
            xs,
            ys,
            s=36,
            color=COLORS[c],
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
        )
        if ys:
            med = (
                sorted(ys)[len(ys) // 2]
                if len(ys) % 2
                else sum(sorted(ys)[len(ys) // 2 - 1 : len(ys) // 2 + 1]) / 2
            )
            ax.hlines(med, j - 0.28, j + 0.28, color=TEXT, linewidth=2, zorder=4)
            to = sum(1 for t in rows if t["agent_timeout"])
            ax.text(
                j,
                660,
                f"median {med:.0f} s\ntimeouts {to}/{len(rows)}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.axhline(600, color=TEXT2, linestyle="--", linewidth=1)
    ax.text(
        len(CONFIGS) - 0.5,
        600,
        "600 s agent limit",
        ha="right",
        va="bottom",
        fontsize=8,
        color=TEXT2,
    )
    ax.set_xticks(range(len(CONFIGS)))
    ax.set_xticklabels([NAMES[c] for c in CONFIGS])
    ax.set_xlim(-0.6, len(CONFIGS) - 0.4)
    ax.set_ylim(0, 760)
    ax.set_ylabel("Agent execution time (s)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Agent execution time per scored trial")
    _note(
        fig,
        "Dots: trials (horizontal jitter only); bar: median. Harbor stops the agent at 600 s and grades what it left.",
    )
    _save(fig, "fig5_runtime")


def fig6_consistency(metrics: Dict[str, Any]) -> None:
    cons = metrics["consistency_by_config"]
    cols = ["both_pass", "mixed", "both_fail"]
    grid = [[cons[c].get(k, 0) for k in cols] for c in CONFIGS]
    vmax = max([max(r) for r in grid] + [1])
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.imshow(grid, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    for i, c in enumerate(CONFIGS):
        for j, k in enumerate(cols):
            v = grid[i][j]
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                fontsize=10,
                color="white" if v > 0.6 * vmax else TEXT,
            )
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["Both attempts pass", "Mixed", "Both attempts fail"])
    ax.set_yticks(range(len(CONFIGS)))
    labels = []
    for c in CONFIGS:
        fca = cons[c].get("failure_category_agreement")
        fca_s = "n/a" if fca is None else f"{100 * fca:.0f}%"
        labels.append(
            f"{NAMES[c]} ({cons[c].get('pairs', 0)} pairs)\nsame first failure: {fca_s}"
        )
    ax.set_yticklabels(labels, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Repeatability: outcome of attempts 1 and 2 per task")
    _note(
        fig,
        "A pair counts only when both attempts are scored. 'Same first failure' is among both-fail pairs.",
    )
    _save(fig, "fig6_consistency")


def fig7_strict_vs_diag(trials: List[Dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = []
    for i, c in enumerate(CONFIGS):
        rows = [t for t in _ran(trials) if t["config"] == c]
        pts = [
            t
            for t in rows
            if (t.get("numerical_total") or {}).get("accuracy") is not None
        ]
        labels.append(
            f"{NAMES[c]}\n{len(pts)} with values,\n"
            f"{len(rows) - len(pts)} without"
        )
        # Trials whose accuracy rounds to the same whole percent are drawn
        # once, with their count, their passes, and their lowest coverage.
        groups: Dict[int, List[Any]] = collections.defaultdict(
            lambda: [0, 0, 1.0]
        )
        for t in pts:
            nt = t["numerical_total"]
            g = groups[round(100 * nt["accuracy"])]
            g[0] += 1
            g[1] += t.get("reward") == 1
            g[2] = min(g[2], nt["coverage"])
        for acc, (n, n_pass, cov) in sorted(groups.items()):
            ax.scatter(
                i,
                acc,
                s=70,
                facecolor=COLORS[c] if n_pass else "white",
                edgecolor=COLORS[c],
                linewidth=2,
                zorder=3,
            )
            text = f"{n} trial" + ("s" if n > 1 else "")
            if n_pass:
                text += f", {n_pass} pass"
            if cov < 0.95:
                text += f"; coverage {100 * cov:.0f}%"
            ax.annotate(
                text,
                (i, acc),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
                color=TEXT2,
            )
    ax.set_xticks(range(len(CONFIGS)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlim(-0.4, len(CONFIGS) - 0.1)
    ax.set_ylim(-6, 108)
    ax.set_ylabel("Numerical accuracy of comparable values (%)")
    ax.grid(True, axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Strict reward versus partial numerical correctness, per trial")
    _note(
        fig,
        "Filled marker: at least 1 trial of the point has a strict reward of 1; hollow: all have reward 0. Accuracy is over the values that could be compared on the visible input; coverage, shown when under 95%, is their share of the expected values. A trial with no comparable value is counted under its framework, not placed.",
    )
    _save(fig, "fig7_strict_vs_diagnostic")


def render_figures(output_dir: str = _THIS_DIR) -> List[str]:
    """
    Draw the 7 figures from the committed results into a dir.

    :param output_dir: the dir of the PNG and PDF files; the committed figures
        are in this script's dir
    :return: the paths of the PNG files, in figure order
    """
    global _output_dir
    _output_dir = output_dir
    try:
        _style()
        trials = _load(os.path.join(_TRIALS_DIR, "results.json"))["trials"]
        metrics = _load(os.path.join(_TRIALS_DIR, "metrics.json"))
        fig1_pipeline(trials)
        fig2_heatmap(trials)
        fig3_numerical(metrics)
        fig4_failures(metrics, trials)
        fig5_runtime(trials)
        fig6_consistency(metrics)
        fig7_strict_vs_diag(trials)
    finally:
        _output_dir = _THIS_DIR
    return [os.path.join(output_dir, f"{n}.png") for n in FIGURE_NAMES]


def main() -> int:
    render_figures(_THIS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
