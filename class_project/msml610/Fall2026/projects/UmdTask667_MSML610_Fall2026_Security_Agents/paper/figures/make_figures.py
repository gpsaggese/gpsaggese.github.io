"""
Generate the figures (`figures/*.png`) and LaTeX tables (`tables/*.tex`) of the
paper from the snapshot in `data/` (see `tools/export_data.py`).

Run from the paper dir:
> python3 figures/make_figures.py

It reads only `data/`, so it works wherever the paper dir is copied.
Needs: pandas, numpy, matplotlib.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
DATA = os.path.join(PAPER, "data")
FIG = os.path.join(PAPER, "figures")
TAB = os.path.join(PAPER, "tables")
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "figure.dpi": 200})
def disp(n):
    return n.replace(" (", "\n(")


BLUE, GREEN, ORANGE = "#1a5276", "#1e8449", "#d68910"

scores = pd.read_csv(f"{DATA}/scores.csv").set_index(["agent", "run_id"])
flags = pd.read_csv(f"{DATA}/flags.csv")
runs = pd.read_csv(f"{DATA}/runs.csv").set_index("name")
abl = pd.read_csv(f"{DATA}/qwen_ablation.csv")
# Paper label -> row of scores.csv.
S = pd.DataFrame({n: scores.loc[(r.agent, r.run_id)] for n, r in runs.iterrows()}).T
for c in S.columns:
    S[c] = pd.to_numeric(S[c], errors="coerce")
ORDER = ["Bandit", "Semgrep", "Cisco quick", "gpt-oss-120b (plain prompt)", "Vulnhuntr", "VulnLLM-R",
         "VulnLLM-R +line", "Qwen3.5-4B (single call)", "Qwen3.5-9B (single call)", "LangGraph Qwen3.5-4B (CoT+FS)", "LangGraph Qwen3.5-9B (CoT)", "RepoAudit"]
S = S.loc[ORDER]


# Table 1: headline.
t1 = S[["tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr", "mcc"]].copy()
for c in ["tp", "fp", "fn", "tn"]:
    t1[c] = t1[c].astype(int)
open(f"{TAB}/headline.tex", "w").write(
    t1.rename_axis("Agent").reset_index().to_latex(index=False, header=["Agent", "TP", "FP", "FN", "TN", "Prec.", "Recall", "F1", "FPR", "MCC"],
                column_format="lrrrrrrrrr", float_format=lambda x: f"{x:.2f}", escape=True))

# Table 2: localization and CWE.
t2 = S[["recall", "recall_line", "recall_strict", "cwe_accuracy", "paired_accuracy"]].copy()
open(f"{TAB}/localization.tex", "w").write(
    t2.rename_axis("Agent").reset_index().to_latex(index=False, header=["Agent", "Recall", "Line", "Strict", "CWE acc.", "Paired"],
                column_format="lrrrrr", float_format=lambda x: f"{x:.2f}", na_rep="--", escape=True))

# Table 3: flag rate by pile.
piles = ["Seeded", "CVE before", "Secure", "CVE after"]
t3 = flags.groupby("pile")[ORDER].mean().loc[piles].T
t3.index.name = None
open(f"{TAB}/piles.tex", "w").write(
    t3.rename_axis("Agent").reset_index().to_latex(index=False, header=["Agent", "Seeded (20)", "CVE before (12)", "Secure (18)", "CVE after (12)"],
                column_format="lrrrr", float_format=lambda x: f"{x:.2f}", na_rep="--", escape=True))

# Table 4: cost.
t4 = runs.loc[ORDER, ["seconds", "tokens_in", "tokens_out", "n_findings"]].copy()
t4["minutes"] = t4.seconds / 60
t4 = t4[["minutes", "tokens_in", "tokens_out", "n_findings"]]
open(f"{TAB}/cost.tex", "w").write(
    t4.rename_axis("Agent").reset_index().to_latex(index=False, header=["Agent", "Minutes", "Tokens in", "Tokens out", "Findings"],
                column_format="lrrrr", na_rep="--", escape=True,
                formatters={"minutes": "{:.1f}".format, "tokens_in": "{:,.0f}".format,
                            "tokens_out": "{:,.0f}".format, "n_findings": "{:d}".format}))

# Table 5: Qwen ablation F1 / strict recall.
rows = []
for (m, p), g in abl.groupby(["model", "prompt"], sort=False):
    g = g.set_index("variant")
    rows.append(["Qwen3.5-" + m.replace("qwen3.5:", "").upper(), p] +
                [f"{g.loc[v, 'f1']:.2f} / {g.loc[v, 'strict_recall']:.2f}" for v in ["base", "+A1", "+A2", "+A1+A2"]])
t5 = pd.DataFrame(rows, columns=["Model", "Prompt", "Base", "+A1", "+A2", "+A1+A2"])
open(f"{TAB}/qwen_ablation.tex", "w").write(
    t5.to_latex(index=False, column_format="llrrrr", escape=True))

# Figure 1: precision / recall / F1.
fig, ax = plt.subplots(figsize=(6.6, 3.3))
x = np.arange(len(ORDER)); w = 0.27
for i, (m, c) in enumerate([("precision", BLUE), ("recall", GREEN), ("f1", ORANGE)]):
    ax.bar(x + (i - 1) * w, S[m], w, label=m.upper() if m == "f1" else m.capitalize(), color=c)
ax.set_xticks(x); ax.set_xticklabels([disp(n) for n in ORDER], rotation=35, ha="right", fontsize=7); ax.set_ylim(0, 1)
ax.legend(ncol=3, frameon=False, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{FIG}/headline.png", dpi=300); plt.close(fig)

# Figure 2: recall vs FPR.
fig, ax = plt.subplots(figsize=(3.4, 3.0))
ax.scatter(S.fpr, S.recall, s=22, color=BLUE, zorder=3)
NAMES = {"gpt-oss-120b (plain prompt)": "gpt-oss-120b plain", "LangGraph Qwen3.5-4B (CoT+FS)": "LG Qwen-4B", "LangGraph Qwen3.5-9B (CoT)": "LG Qwen-9B",
         "Qwen3.5-4B (single call)": "Qwen-4B 1-call", "Qwen3.5-9B (single call)": "Qwen-9B 1-call"}
off = {"Cisco quick": (3, -9), "Vulnhuntr": (3, 3), "LangGraph Qwen3.5-9B (CoT)": (-5, -10), "Semgrep": (3, -9),
       "VulnLLM-R": (3, -9), "VulnLLM-R +line": (3, 3), "LangGraph Qwen3.5-4B (CoT+FS)": (3, 4)}
for n, r in S.iterrows():
    ax.annotate(NAMES.get(n, n), (r.fpr, r.recall), fontsize=5.5, xytext=off.get(n, (3, 3)), textcoords="offset points")
ax.plot([0, 0.6], [0, 0.6], ls="--", color="grey", lw=0.8)
ax.set_xlabel("False positive rate"); ax.set_ylabel("Recall")
ax.set_xlim(-0.02, 0.6); ax.set_ylim(0, 0.95); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{FIG}/recall_vs_fpr.png", dpi=300); plt.close(fig)

# Figure 3: flag rate by pile.
fig, ax = plt.subplots(figsize=(3.9, 3.4))
im = ax.imshow(t3.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(4)); ax.set_xticklabels(["Seeded", "CVE\nbefore", "Secure", "CVE\nafter"])
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([disp(n) for n in ORDER], fontsize=6.5)
for i in range(t3.shape[0]):
    for j in range(t3.shape[1]):
        v = t3.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else "black")
fig.tight_layout(); fig.savefig(f"{FIG}/piles.png", dpi=300); plt.close(fig)

# Figure: recall by OWASP 2025 category (vulnerable snippets only).
V = flags[flags.vulnerable.astype(bool)]
cat = V.groupby("owasp_2025")[ORDER].mean()
cnt = V.groupby("owasp_2025").size()
short = cat.index.str.replace(":2025", "").str.replace(r"^(A\d+) ", r"\1 ", regex=True)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.imshow(cat.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([disp(n) for n in ORDER], rotation=35, ha="right", fontsize=6.5)
ax.set_yticks(range(len(cat))); ax.set_yticklabels([f"{i} (n={cnt[i0]})" for i, i0 in zip(short, cat.index)], fontsize=6.5)
for i in range(cat.shape[0]):
    for j in range(cat.shape[1]):
        v = cat.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.55 else "black")
fig.tight_layout(); fig.savefig(f"{FIG}/owasp_recall.png", dpi=300); plt.close(fig)

# Figure 4: Qwen F1 by prompt and graph variant.
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
V = ["base", "+A1", "+A2", "+A1+A2"]
P = ["plain", "+CoT", "+few-shot", "+CoT+few-shot"]
for ax, (m, g) in zip(axs, abl.groupby("model")):
    piv = g.pivot(index="prompt", columns="variant", values="f1").loc[P, V]
    im = ax.imshow(piv.values, cmap="YlGnBu", vmin=0.4, vmax=0.85, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(V); ax.set_title("LangGraph agent, " + ("Qwen3.5-4B" if "4b" in m else "Qwen3.5-9B"))
    ax.set_yticks(range(4)); ax.set_yticklabels(P)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/qwen_f1.png", dpi=300); plt.close(fig)
# Table 6 and Figure 6: effect of the LangGraph graph (Exp 0 vs Exp 1 vs best).
G = [("4B", "single call", "e0_m4b_plain"), ("4B", "graph, plain prompt", "m4b_plain"),
     ("4B", "graph, CoT+FS", "m4b_cotfs"), ("9B", "single call", "e0_m9b_plain"),
     ("9B", "graph, plain prompt", "m9b_plain"), ("9B", "graph, CoT", "m9b_cot")]
rows = []
for m, c, rid in G:
    r = scores.loc[("qwen_agent", rid)]
    rows.append([m, c, int(r.tp), int(r.fp), r.precision, r.recall, r.f1, r.fpr, r.mcc, r.recall_strict])
tg = pd.DataFrame(rows, columns=["Model", "Condition", "TP", "FP", "Prec.", "Recall", "F1", "FPR", "MCC", "Strict"])
open(f"{TAB}/graph_effect.tex", "w").write(
    tg.to_latex(index=False, column_format="llrrrrrrrr", float_format=lambda x: f"{x:.2f}", escape=True))
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
for ax, (m, g) in zip(axs, tg.groupby("Model")):
    x = np.arange(len(g)); w = 0.2
    for i, (c, col) in enumerate([("Recall", GREEN), ("FPR", ORANGE), ("F1", BLUE), ("MCC", "#7f8c8d")]):
        ax.bar(x + (i - 1.5) * w, g[c], w, label=c, color=col)
    ax.set_xticks(x); ax.set_xticklabels([c.replace(", ", ",\n") for c in g.Condition], fontsize=7)
    ax.set_title(f"Qwen3.5-{m}"); ax.axhline(0, color="k", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylim(-0.1, 1.0); axs[0].legend(ncol=4, frameon=False, loc="upper left", fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{FIG}/graph_effect.png", dpi=300); plt.close(fig)
print("Wrote figures and tables")
