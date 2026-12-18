"""
Build the figure of mean recall by OWASP category for the blog post.

Reads `../paper/data/flags.csv` (the paper's data snapshot, so the `paper/` dir
must sit next to this `blog/` dir) and writes
`Comparing_AI_Security_Agents.figs/fig5.owasp_mean_recall.png`.

> python3 tools/make_blog_figures.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BLOG = os.path.dirname(HERE)
FLAGS = os.path.join(BLOG, "..", "paper", "data", "flags.csv")
OUT = os.path.join(BLOG, "Comparing_AI_Security_Agents.figs", "fig5.owasp_mean_recall.png")
# Flags almost every snippet (57 of 62), so its recall says nothing about the category.
EXCLUDE = "Qwen3.5-9B (single call)"

f = pd.read_csv(FLAGS)
v = f[f.vulnerable]
tools = [c for c in f.columns[5:] if c != EXCLUDE]
rec = v.groupby("owasp_2025")[tools].mean()
n = v.groupby("owasp_2025").size()
mean = rec.mean(axis=1).sort_values()
labels = [f"{i[:3]} {i[9:]} (n={n[i]})" for i in mean.index]

fig, ax = plt.subplots(figsize=(6.6, 3.2))
colors = ["#1a5276" if n[i] >= 4 else "#a9b7c6" for i in mean.index]
ax.barh(labels, mean.values, color=colors)
for y, i in enumerate(mean.index):
    lo, hi = rec.loc[i].min(), rec.loc[i].max()
    ax.errorbar(mean[i], y, xerr=[[mean[i] - lo], [hi - mean[i]]], color="#d68910", lw=1.4,
                capsize=3, marker="o", ms=3)
    ax.text(1.04, y, f"{mean[i]:.2f}", va="center", fontsize=7)
ax.set_xlim(0, 1.12)
ax.set_xlabel("Recall")
ax.tick_params(labelsize=7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT, dpi=300)
print("Wrote", OUT)
