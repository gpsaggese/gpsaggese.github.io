"""
Generate the figures referenced from `paper.md`.

Run with:
> python3 figures/make_figures.py

The numbers come from `run_benchmarks.py --summary` on the full sample of
2026-12-22 (`research/agentic_data_science/bakeoff/`).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "figure.dpi": 200,
    }
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_INK = "#0b0b0b"
_INK_2 = "#52514e"

# #############################################################################
# Figure 1: accuracy of each agent per benchmark, with 95% bootstrap
# confidence intervals (Results section).
# #############################################################################

BENCHMARKS = ["DABench\nn=50", "QRData\nn=50", "DA-Code\nn=48", "DABstep\nn=10"]
# agent, color (Okabe-Ito, readable with color-vision deficiency), then
# (accuracy, CI low, CI high) per benchmark in the order above
AGENTS = [
    ("smolagents", "#0072B2",
     [(0.84, 0.74, 0.92), (0.74, 0.62, 0.86), (0.50, 0.38, 0.65), (0.50, 0.20, 0.80)]),
    ("Claude Code", "#E69F00",
     [(0.78, 0.66, 0.88), (0.70, 0.56, 0.82), (0.52, 0.38, 0.67), (0.60, 0.30, 0.90)]),
    ("DA-Agent", "#009E73",
     [(0.82, 0.70, 0.92), (0.66, 0.54, 0.80), (0.38, 0.25, 0.52), (0.20, 0.00, 0.50)]),
    ("OpenDsStar", "#D55E00",
     [(0.84, 0.74, 0.94), (0.62, 0.48, 0.76), (0.42, 0.29, 0.56), (0.10, 0.00, 0.30)]),
]

fig, ax = plt.subplots(figsize=(3.5, 2.5))
width = 0.19
for i, (name, color, vals) in enumerate(AGENTS):
    xs = [b + (i - 1.5) * width for b in range(len(BENCHMARKS))]
    acc = [v[0] for v in vals]
    err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]
    # A thin surface-colored edge keeps adjacent bars apart.
    ax.bar(xs, acc, width=width, color=color, edgecolor="white", linewidth=0.6,
           label=name, zorder=2)
    ax.errorbar(xs, acc, yerr=err, fmt="none", ecolor=_INK, elinewidth=0.6,
                capsize=1.5, zorder=3)
ax.set_xticks(range(len(BENCHMARKS)))
ax.set_xticklabels(BENCHMARKS)
ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy (95% CI)", color=_INK_2)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#b5b4ae")
ax.tick_params(colors=_INK_2)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
          handlelength=1.0, columnspacing=0.8, handletextpad=0.4)
fig.tight_layout()
fig.savefig(os.path.join(_HERE, "accuracy_by_benchmark.png"))
print("wrote figures/accuracy_by_benchmark.png")

# #############################################################################
# Figure 2: overall accuracy against cost per correct answer (Results
# section). Cost from tokens at each model's OpenRouter rate; log scale.
# #############################################################################

# agent, color, correct out of 158, dollars per correct answer
OVERALL = [
    ("smolagents", "#0072B2", 108, 0.028),
    ("Claude Code", "#E69F00", 105, 0.374),
    ("DA-Agent", "#009E73", 94, 0.016),
    ("OpenDsStar", "#D55E00", 94, 0.022),
]
fig, ax = plt.subplots(figsize=(3.5, 2.2))
for name, color, correct, cost in OVERALL:
    # A white ring keeps overlapping markers apart.
    ax.scatter(cost, correct / 158, s=40, color=color, edgecolor="white",
               linewidth=1.2, zorder=3)
    # DA-Agent and OpenDsStar sit close together: label one left, one right.
    dx, ha = (0.88, "right") if name == "DA-Agent" else (1.12, "left")
    dy = 0.012 if name == "OpenDsStar" else 0
    ax.text(cost * dx, correct / 158 + dy, name, va="center", ha=ha, fontsize=7,
            color=_INK)
ax.set_xscale("log")
ax.set_xlim(0.006, 1.0)
ax.set_ylim(0.5, 0.75)
ax.set_xlabel("Cost per correct answer (US$, log scale)", color=_INK_2)
ax.set_ylabel("Correct (of 158)", color=_INK_2)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
ax.grid(color="#e4e3df", linewidth=0.6, zorder=0)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#b5b4ae")
ax.tick_params(colors=_INK_2)
fig.tight_layout()
fig.savefig(os.path.join(_HERE, "accuracy_vs_cost.png"))
print("wrote figures/accuracy_vs_cost.png")
