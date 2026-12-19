"""Regenerate the paper's vector figures from project artifacts.

Run from any directory with Python, matplotlib and numpy installed:
    python paper/figures/generate_figures.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from math import comb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.colors import LinearSegmentedColormap


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
EVAL = ROOT / "eval"
HELD = EVAL / "heldout"
INK = "#203348"
MUTED = "#586b79"
GRID = "#d9e3e7"
INPUT = "#f9dfc3"
PROCESS = "#d1ebe7"
DATA = "#dcebd5"
OUTPUT = "#d9e7f7"
BLUE = "#4691bd"
TEAL = "#257b76"
GRAY = "#a5b1b8"
PURPLE = "#8b72a9"
ORANGE = "#b86c35"
WHITE = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#a8b7bf",
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "figure.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def canvas(width=7.3, height=3.8, xmax=10, ymax=10):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.025, top=0.975)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, label, fill, *, fontsize=10, bold=False):
    rect = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.025,rounding_size=0.10",
        ec="#78919b", lw=0.85, fc=fill, zorder=3,
    )
    ax.add_patch(rect)
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize,
            weight="bold" if bold else "normal", zorder=4, linespacing=1.22)


def arrow(ax, start, end, *, color=MUTED, rad=0.0, dashed=False, lw=1.15):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=10,
        connectionstyle=f"arc3,rad={rad}", color=color, lw=lw,
        linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0, zorder=2,
    ))


def lane(ax, y, text):
    ax.text(0.13, y, text, fontsize=11, weight="bold", ha="left", va="center")


def pipeline():
    fig, ax = canvas(height=4.55)
    lane(ax, 9.68, "Offline preparation")
    box(ax, 1.25, 8.20, 2.25, 1.55, "Pinned repository\nADRs, code, Git history", INPUT, fontsize=9.6)
    box(ax, 3.80, 8.20, 2.10, 1.55, "Parse fields\nand detect links", PROCESS)
    box(ax, 6.55, 8.85, 2.75, 1.15, "Decision graph\nand change/gap signals", DATA, fontsize=9.3)
    box(ax, 6.55, 7.35, 2.75, 1.15, "Hybrid search index\nBM25 + embeddings", DATA, fontsize=9.3)
    box(ax, 9.03, 8.10, 1.65, 2.38, "Prepared\nevidence\nartifacts", DATA, bold=True, fontsize=9.3)
    arrow(ax, (2.40, 8.20), (2.73, 8.20))
    arrow(ax, (4.87, 8.32), (5.15, 8.85))
    arrow(ax, (4.87, 8.08), (5.15, 7.35))
    arrow(ax, (7.95, 8.85), (8.18, 8.45))
    arrow(ax, (7.95, 7.35), (8.18, 7.75))
    ax.plot([0.12, 9.88], [6.28, 6.28], color=GRID, lw=1.2)
    lane(ax, 5.91, "Online question answering")
    ax.text(9.88, 5.90, "uses prepared evidence", color=MUTED, ha="right",
            va="center", fontsize=9, style="italic")
    box(ax, 1.12, 4.43, 1.85, 1.20, "Developer\nquestion", INPUT)
    box(ax, 3.43, 4.43, 1.85, 1.20, "Route\nquestion", PROCESS)
    box(ax, 6.00, 4.93, 2.45, 1.05, "Direct graph lookup", PROCESS, fontsize=9.4)
    box(ax, 8.90, 4.93, 1.83, 1.05, "Graph result", OUTPUT, bold=True, fontsize=9.4)
    arrow(ax, (2.06, 4.43), (2.48, 4.43))
    arrow(ax, (4.37, 4.58), (4.75, 4.93))
    arrow(ax, (7.24, 4.93), (7.96, 4.93))
    # The retrieval route branches down and runs left to right.
    ax.plot([3.43, 3.43, 1.13], [3.81, 3.30, 3.30],
            color=MUTED, lw=1.15, zorder=1)
    arrow(ax, (1.13, 3.30), (1.13, 2.72))
    box(ax, 1.13, 2.05, 2.05, 1.30, "Retrieve and\nexpand context", PROCESS, fontsize=9.5)
    box(ax, 3.70, 2.05, 1.95, 1.30, "Generate\ncited claims", PROCESS, fontsize=9.5)
    box(ax, 6.15, 2.05, 1.95, 1.30, "Screen claims\n(optional)", PROCESS, fontsize=9.5)
    box(ax, 8.86, 2.05, 2.10, 1.30, "Cited answer\nor abstention", OUTPUT, bold=True, fontsize=9.5)
    for x1, x2 in [(2.18, 2.70), (4.69, 5.14), (7.15, 7.79)]:
        arrow(ax, (x1, 2.05), (x2, 2.05))
    ax.text(5.0, 0.70,
            "Source citations, change warnings, and the pipeline trace remain inspectable",
            ha="center", va="center", fontsize=9.5, color=MUTED)
    save(fig, "pipeline")


def experiment_design():
    corpus = read_json(EVAL / "corpus_summary.json")
    fig, ax = canvas(height=4.05)
    box(ax, 5.0, 8.93, 6.0, 1.48,
        "Eclipse EDC Connector\n113 available architecture decision records", INPUT, bold=True)
    box(ax, 2.42, 6.50, 4.45, 1.65,
        "10 selected ADRs\nDevelopment and architecture tuning", PROCESS, fontsize=9.5)
    box(ax, 7.58, 6.50, 4.45, 1.65,
        "20 additional ADRs\nRandom draw from 101 unused dated records", PROCESS, fontsize=8.9)
    arrow(ax, (3.75, 8.16), (2.42, 7.35))
    arrow(ax, (6.25, 8.16), (7.58, 7.35))
    box(ax, 2.42, 3.90, 4.45, 1.70,
        "Development experiment\n16 questions × 5 configurations\n= 80 answers (draft grades)", OUTPUT, fontsize=9.3)
    box(ax, 7.58, 3.90, 4.45, 1.70,
        f"Final graph + search index\n{corpus['indexed_adrs']} ADRs + repository code\n"
        f"{corpus['graph_nodes_total']:,} nodes | {corpus['graph_edges_total']:,} typed edges",
        DATA, bold=True, fontsize=9.4)
    arrow(ax, (2.42, 5.65), (2.42, 4.77))
    arrow(ax, (7.58, 5.65), (7.58, 4.77))
    ax.plot([4.66,5.0,5.0], [6.50,6.50,3.90], color=MUTED,lw=1.15,zorder=1)
    arrow(ax, (5.0,3.90), (5.33,3.90))
    box(ax, 7.58, 1.25, 4.45, 1.82,
        "Held-out experiment (no further tuning)\n20 new questions × 2 configurations\n= 40 answers (two human annotators)",
        OUTPUT, fontsize=8.8)
    arrow(ax, (7.58, 3.03), (7.58, 2.18))
    save(fig, "experiment_design")


def graph_excerpt():
    # A selected real subgraph, not an invented illustrative relationship.
    graph = read_json(ROOT / "data" / "graph.json")
    old = "2025-08-26-participant-context"
    new = "2026-09-22-per-participant-resource-ids"
    edge = next(e for e in graph["edges"]
                if e["source"] == new and e["target"] == old and e["kind"] == "supersedes")
    assert edge["scope"] == "partial"
    files = {
        source: {e["target"] for e in graph["edges"]
                 if e["source"] == source and e["kind"] == "governs"}
        for source in (old, new)
    }
    shared = next(p for p in sorted(files[old] & files[new]) if p.endswith("/ParticipantContext.java"))
    left = next(p for p in sorted(files[old]) if p.endswith("/ParticipantContextService.java"))
    right = next(p for p in sorted(files[new]) if p.endswith("/SingleParticipantContextSupplier.java"))
    fig, ax = canvas(height=3.25)
    box(ax, 2.45, 8.18, 3.85, 1.88, "Earlier ADR\nParticipant Context\n26 Aug 2025", INPUT, bold=True, fontsize=9.6)
    box(ax, 7.55, 8.18, 3.85, 1.88, "Newer ADR\nPer-participant resource IDs\n22 Sep 2026", INPUT, bold=True, fontsize=9.6)
    arrow(ax, (5.60, 8.18), (4.42, 8.18), color=ORANGE, lw=1.5)
    ax.text(5.0, 9.34, "Partial\nsupersedes", ha="center", va="center",
            fontsize=9, weight="bold", color=ORANGE, linespacing=1.05)
    for x, label in (
        (1.71, left.rsplit("/", 1)[-1].replace("Service.java", "\nService.java")),
        (5.0, shared.rsplit("/", 1)[-1]),
        (8.27, right.rsplit("/", 1)[-1].replace("ContextSupplier.java", "\nContextSupplier.java")),
    ):
        box(ax, x, 2.62, 3.0, 1.60, label, DATA, fontsize=9.1)
    # Draw only actual associations from the stored graph.
    for x1, x2 in [(1.71, 1.71), (3.65, 4.35), (6.35, 5.65), (8.27, 8.27)]:
        ax.plot([x1, x1], [7.20, 5.80], color="#78919b", lw=1.05,
                zorder=1)
        arrow(ax, (x1, 5.80), (x2, 3.45), color=TEAL, lw=1.1)
    ax.text(5, 1.12, "Teal arrows: detected ADR-to-file association (governs)",
            ha="center", fontsize=9.2, color=TEAL)
    ax.text(5, 0.42, "Replaced statement: store and service interfaces would not change",
            ha="center", color=MUTED, fontsize=9, style="italic")
    save(fig, "decision_graph_excerpt")


def axes_style(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.tick_params(length=3, pad=3)


def development_metrics():
    grades = {int(r["answer_id"]): int(r["grade_0_1_2"])
              for r in read_csv(EVAL / "grades.csv")}
    key = read_csv(EVAL / "grading_key.csv")
    scores = read_json(EVAL / "scores.json")
    configs = [f"B{i}" for i in range(5)]
    labels = ["Code\nonly", "Plain\ndocuments", "Linked\ndocuments", "Decision\naware", "Screened\nanswers"]
    g = [mean(grades[int(k["answer_id"])] for k in key if k["config"] == c) for c in configs]
    retrieval = [mean(r["retrieval_recall"] for r in scores
                      if r["config"] == c and r["retrieval_recall"] is not None) for c in configs]
    context = [mean(r["context_recall"] for r in scores
                    if r["config"] == c and r["context_recall"] is not None) for c in configs]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 5.35), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 1]})
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.13, top=0.92, hspace=0.37)
    x = np.arange(5)
    colors = [GRAY, BLUE, BLUE, TEAL, PURPLE]
    bars = ax.bar(x, g, width=0.58, color=colors, edgecolor=WHITE, linewidth=0.6)
    ax.set_title("(a) Mean answer grade", loc="left")
    ax.set_ylabel("Grade (0–2)")
    ax.set_ylim(0, 2.26)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in g], padding=3, fontsize=10)
    axes_style(ax)
    w = 0.34
    a = ax2.bar(x-w/2, retrieval, w, color=BLUE, label="Initial retrieval recall@8")
    b = ax2.bar(x+w/2, context, w, color=TEAL, label="Context recall after expansion")
    for bars2, values in [(a, retrieval), (b, context)]:
        ax2.bar_label(bars2, labels=[f"{v:.2f}" if v else "" for v in values],
                      padding=2, fontsize=8)
    ax2.set_title("(b) Recovery of reference evidence", loc="left")
    ax2.set_ylabel("Recall (0–1)")
    ax2.set_ylim(0, 1.22)
    ax2.set_yticks([0, .25, .5, .75, 1])
    ax2.set_xticks(x, labels)
    ax2.legend(loc="upper left", fontsize=8.6, frameon=False)
    axes_style(ax2)
    save(fig, "development_metrics")


def heldout_comparison():
    key = read_csv(HELD / "grading_key.csv")
    g1 = {int(r["answer_id"]): int(r["grade"]) for r in read_csv(HELD / "grades_human_annotator1.csv")}
    g2 = {int(r["answer_id"]): int(r["grade"]) for r in read_csv(HELD / "grades_human_annotator2.csv")}
    q = defaultdict(dict)
    for r in key:
        i = int(r["answer_id"])
        q[r["question_id"]][r["config"]] = (g1[i] + g2[i]) / 2
    differences = [s["B3"] - s["B1"] for s in q.values()]
    wins = sum(d > 0 for d in differences)
    losses = sum(d < 0 for d in differences)
    ties = len(differences) - wins - losses
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)
    dgrades = {int(r["answer_id"]): int(r["grade_0_1_2"]) for r in read_csv(EVAL / "grades.csv")}
    dk = read_csv(EVAL / "grading_key.csv")
    dev = {c: mean(dgrades[int(r["answer_id"])] for r in dk if r["config"] == c) for c in ("B1", "B3")}
    held = {c: mean(s[c] for s in q.values()) for c in ("B1", "B3")}
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.45, 4.7),
                                  gridspec_kw={"height_ratios": [2.6, 1]})
    fig.subplots_adjust(left=0.115, right=0.985, top=0.90, bottom=0.14, hspace=0.68)
    x = np.arange(2)
    w = 0.31
    a = ax.bar(x-w/2, [dev["B1"], held["B1"]], w, color=BLUE, label="Plain documents")
    b = ax.bar(x+w/2, [dev["B3"], held["B3"]], w, color=TEAL, label="Decision aware")
    for bars in (a, b):
        ax.bar_label(bars, labels=[f"{bar.get_height():.2f}" for bar in bars],
                     padding=3, fontsize=10)
    ax.set_xticks(x, ["Development\n16 questions (draft grades)", "Held-out\n20 questions (human grades)"])
    ax.set_ylabel("Mean grade (0–2)")
    ax.set_ylim(0, 2.58)
    ax.set_yticks([0,.5,1,1.5,2])
    ax.set_title("(a) Development results vs. held-out comparison", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,1.02), ncol=2, frameon=False, fontsize=9)
    axes_style(ax)
    ax2.set_title("(b) Paired held-out question outcomes", loc="left")
    left_edge = 0
    for count, color, label in [(wins, TEAL, "Decision aware wins"), (ties, GRAY, "Ties"), (losses, ORANGE, "Plain wins")]:
        ax2.barh(0, count, left=left_edge, color=color, height=0.60)
        ax2.text(left_edge+count/2, 0, str(count), ha="center", va="center",
                 color=WHITE if color != GRAY else INK, weight="bold", fontsize=11)
        left_edge += count
    ax2.set_xlim(0, len(q))
    ax2.set_yticks([])
    ax2.set_xticks([0,5,10,15,20])
    ax2.set_xlabel(f"Questions (paired sign test, p = {p:.2f})")
    ax2.spines[["top","right","left"]].set_visible(False)
    ax2.legend(handles=[Patch(fc=TEAL,label="Decision aware wins"),Patch(fc=GRAY,label="Ties"),
                        Patch(fc=ORANGE,label="Plain wins")],
               loc="upper center", bbox_to_anchor=(.5,-.66), ncol=3, frameon=False, fontsize=8.7)
    save(fig, "heldout_comparison")


def agreement_matrix():
    rows1 = read_csv(HELD / "grades_human_annotator1.csv")
    rows2 = read_csv(HELD / "grades_human_annotator2.csv")
    g1 = {int(r["answer_id"]): int(r["grade"]) for r in rows1}
    g2 = {int(r["answer_id"]): int(r["grade"]) for r in rows2}
    matrix = np.zeros((3,3), dtype=int)
    for i,v in g1.items():
        matrix[v,g2[i]] += 1
    n = matrix.sum()
    po = np.trace(matrix) / n
    pe = np.dot(matrix.sum(axis=1), matrix.sum(axis=0)) / n**2
    k = (po-pe)/(1-pe)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.25, 3.05),
                                  gridspec_kw={"width_ratios":[1,1.0]})
    fig.subplots_adjust(left=0.10,right=0.98,bottom=0.16,top=0.91,wspace=0.26)
    cmap = LinearSegmentedColormap.from_list("support", [WHITE, "#a9d6cd", TEAL])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max())
    for i in range(3):
        for j in range(3):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=15,
                    weight="bold" if i==j else "normal",color=WHITE if matrix[i,j]>17 else INK)
    ax.set_xticks(range(3), ["0", "1", "2"])
    ax.set_yticks(range(3), ["0", "1", "2"])
    ax.set_xticks(np.arange(-.5,3,1),minor=True)
    ax.set_yticks(np.arange(-.5,3,1),minor=True)
    ax.grid(which="minor",color="#c6d5d9",lw=.7)
    ax.tick_params(which="minor", bottom=False,left=False)
    ax.set_xlabel("Human annotator 2 grade")
    ax.set_ylabel("Human annotator 1 grade")
    ax.set_title("Agreement counts (40 answers)", fontsize=10.5)
    ax2.axis("off")
    ax2.text(.08,.88,f"{int(np.trace(matrix))}/{n}", fontsize=25, color=TEAL,weight="bold",transform=ax2.transAxes)
    ax2.text(.08,.76,f"{po:.0%} exact agreement",fontsize=11,transform=ax2.transAxes)
    ax2.text(.08,.52,f"{pe:.2%}",fontsize=19,weight="bold",transform=ax2.transAxes)
    ax2.text(.08,.41,"Expected chance agreement",fontsize=9.5,transform=ax2.transAxes)
    ax2.text(.08,.17,f"κ = {k:.2f}",fontsize=21,weight="bold",color=TEAL,transform=ax2.transAxes)
    ax2.text(.08,.055,"Moderate chance-corrected agreement",fontsize=9.2,transform=ax2.transAxes)
    save(fig, "agreement_matrix")


if __name__ == "__main__":
    pipeline()
    experiment_design()
    graph_excerpt()
    development_metrics()
    heldout_comparison()
    agreement_matrix()
    print("Generated six vector PDF figures in", OUT)
