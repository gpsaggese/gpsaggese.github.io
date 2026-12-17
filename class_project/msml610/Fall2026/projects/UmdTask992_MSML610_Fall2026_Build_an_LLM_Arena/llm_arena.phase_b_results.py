# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # LLM Arena, Phase B: what decoding settings do to a small model
#
# In Phase A we rebuilt the MT-Bench arena and checked that our pipeline
# reproduces the paper. In Phase B we use the arena for a question of our own:
# **how do temperature and truncation change the answers of a small model, as
# judged by another small model running on the same laptop?**
#
# - **Contestant:** Llama 3.2 3B Instruct (8-bit). It answered all 80 MT-Bench
#   questions, both turns, under 17 decoding settings: greedy, and five
#   temperatures (0.6 to 2.2) under three truncation rules (none, top-p 0.9,
#   min-p 0.1), plus a placebo copy of one setting with another seed.
# - **Judge:** Qwen2.5 7B Instruct (4-bit), with FastChat's MT-Bench pairwise
#   prompts. Every match is judged in both orders.
# - **Data:** everything is read from the committed files. How they were made
#   and checked is in `llm_arena.phase_b_reproduce.ipynb`.
# - **Statistics:** intervals are 95% bootstrap intervals that resample whole
#   questions, because the votes on one question reuse the same answers.
#   p-values are two-sided bootstrap p-values. When we test several settings
#   at once, we correct with Holm's method.

# %% [markdown]
# ## Findings at a glance
#
# 1. **The truncation rule matters more than the temperature.**
#    - Raising the temperature by 1.0 costs top-p 0.9 about 95 rating points on
#      turn 1 (interval 60-135).
#    - It costs min-p 0.1 nothing measurable: +10 points (-18 to +36).
#    - The difference between the two slopes, 105 points (61 to 151,
#      p < 0.001), is our main test, and it holds on turn 2 (82 points,
#      p < 0.001) and on both open-ended and closed-ended questions (Figures 6
#      and 7).
# 2. **Without truncation the model collapses from temperature 1.4.**
#    - These settings lose 307-357 points to greedy decoding (all
#      Holm-adjusted p = 0.015, the smallest our bootstrap can give).
#    - So they would win only 11-15% of their matches against greedy.
# 3. **Min-p at temperature 2.2 is as good as greedy decoding.**
#    - We can rule out a deficit of more than 11 points (one-sided 95%
#      bound): at worst, it wins 48% of its matches against greedy.
#    - No setting beats greedy decoding after correction.
# 4. **A 7B judge works for this when both orders are merged.**
#    - It favours the answer shown first (59% of decisive verdicts on turn 1,
#      p < 0.001), mostly on close calls, where it gives the same verdict in
#      both orders only about half the time.
#    - Merging the two orders turns those verdicts into ties.
#    - On MT-Bench it agrees with the experts 83% of the time when it picks a
#      winner, against 85% for GPT-4 (difference -2 points, not
#      significant).
# 5. **A stronger judge, Claude Opus 5.5, agrees with Qwen on direction** (87%
#    of items where both pick a winner).
#    - It decides twice as many close calls, so part of the tie at the top is
#      the small judge's indecision.
#    - It also found four wrong MT-Bench reference answers. Dropping those
#      questions changes nothing.
# 6. **Separating the coherent settings would take nearly 4 times our judging
#    budget:** about 31 questions per pair, against 8, to resolve 25-point
#    gaps (Figure 9).
#
# | Section | Question |
# | --- | --- |
# | 0 | What data do we have? |
# | 1 | What does each setting do to the text? |
# | 2 | Can we trust the judge? |
# | 3 | Which settings give the best answers, and which differences are significant? |
# | 4 | Does the second turn change the picture? |
# | 5 | Does the kind of question matter? |
# | 6 | Is the judge rewarding length? |
# | 7 | How many questions would separate the top settings? |
# | 8 | Are the results robust? |
# | 9 | Discussion and limitations |
# | 10 | Summary |

# %%
# %pip install --quiet --root-user-action=ignore pyarrow==23.0.1

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_run as larun
import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils

_LOG = logging.getLogger(__name__)
lautils.init_loggers(_LOG)
lautils.use_phase_b_style()

CONFIG_PATH = "configs/phase_b.json"
RESULTS_DIR = "results/phase_b"
# Bootstrap replicates and random seed of every interval and p-value.
N_BOOT = 2000
SEED = 0
# Requests slower than this were stalls while the laptop slept, not generation.
MAX_SECONDS = 3600.0
EXAMPLE_QUESTION = 81
# MT-Bench questions whose GPT-4 reference answer is wrong. The reference judge
# flagged them and we checked each by hand (Section 2).
WRONG_REFERENCES = [104, 105, 111, 128]
# Question categories, grouped by whether a question has one right answer.
OPEN_ENDED = ["writing", "roleplay", "humanities", "stem"]
CLOSED_ENDED = ["math", "reasoning", "coding", "extraction"]
# Questions per pair tried in the vote-budget analysis (Section 7).
BUDGETS = [2, 4, 6, 8]
# Table style shared by every table in this notebook.
TABLE_STYLE = [
    {"selector": "caption", "props": "caption-side: top; text-align: left; font-weight: 600; font-size: 13px; color: #111827; padding: 0 0 8px 0;"},
    {"selector": "th", "props": "text-align: right; font-weight: 600; color: #374151; border-bottom: 1px solid #9CA3AF; padding: 4px 12px;"},
    {"selector": "td", "props": "text-align: right; color: #111827; padding: 4px 12px; border-bottom: 1px solid #F3F4F6;"},
    {"selector": "th:first-child, td:first-child", "props": "text-align: left;"},
]

config = larun.load_config(CONFIG_PATH)
paths = larun.get_paths(config)
store = lautils.load_responses(config["store"])
settings = lautils.describe_settings(store)
judgments = lautils.load_judgments(paths["judgments"])
votes = lautils.judgments_to_votes(judgments, store)
merged = lautils.combine_orders(votes)
main = larun.get_main_contestants(config)
placebo = tuple(config["extra_pairs"][0])
greedy = lautils.make_contestant_id(config["contestants"][0]["model"], "greedy")
judged_turns = sorted(int(t) for t in judgments["turn"].unique())
setting_info = settings.set_index("contestant")[["setting", "truncation", "temperature"]]
contrast_spec = lautils.decoding_contrasts(settings[settings["contestant"].isin(main)], greedy)
os.makedirs(RESULTS_DIR, exist_ok=True)


def save(fig: plt.Figure, name: str) -> None:
    """
    Save a figure to the results folder as PNG and show it.
    """
    fig.savefig(os.path.join(RESULTS_DIR, f"{name}.png"))
    plt.show()


def show(table: pd.DataFrame, caption: str, formats: Optional[dict] = None) -> None:
    """
    Display a table in the notebook's shared style: a caption, no index, and the given column formats.
    """
    styler = table.style.format(formats or {}, na_rep="").hide(axis="index").set_caption(caption)
    display(styler.set_table_styles(TABLE_STYLE))


def format_p(p: float) -> str:
    """
    Format a p-value: three decimals, or "<0.001".
    """
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def with_interval(estimate: float, low: float, high: float, percent: bool = False) -> str:
    """
    Format an estimate with its interval, e.g. "59% (56-62)" or "-46 (-91 to -5)".
    """
    if percent:
        return f"{estimate:.0%} ({100 * low:.0f}-{100 * high:.0f})"
    return f"{estimate:+.0f} ({low:+.0f} to {high:+.0f})"


def main_votes(log: pd.DataFrame, turn: int) -> pd.DataFrame:
    """
    Return the votes of one turn between two of the 16 main settings.
    """
    keep = (log["turn"] == turn) & log["contestant_a"].isin(main) & log["contestant_b"].isin(main)
    return log[keep]


def pair_kinds(table: pd.DataFrame, first: str = "contestant_a", second: str = "contestant_b") -> pd.Series:
    """
    Label each row by its pair: "both complete", "one cut", "both cut" (at the token cap) or "placebo".
    """
    kinds = lautils.get_pair_kind(table.rename(columns={first: "first", second: "second"}), store)
    is_placebo = table[first].isin(placebo) & table[second].isin(placebo)
    return kinds.where(~is_placebo, "placebo")


def setting_label(contestant: str) -> str:
    """
    Name a setting for figures and tables, e.g. "top-p 0.9, T 1.4" or "greedy".
    """
    row = setting_info.loc[contestant]
    return "greedy" if row["truncation"] == "greedy" else f"{row['truncation'].replace('none', 'no truncation')}, T {row['temperature']:.1f}"


def legend_below(fig: plt.Figure, ax: plt.Axes) -> None:
    """
    Move the legend of one panel below the figure and drop the legends of all panels.
    """
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        legend = ax.get_legend()
        handles, labels = legend.legend_handles, [text.get_text() for text in legend.get_texts()]
    for panel in fig.axes:
        if panel.get_legend():
            panel.get_legend().remove()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)


def judge_metrics(table: pd.DataFrame) -> pd.DataFrame:
    """
    Measure a judge per turn and pair kind (and "all"): single-verdict ties, first-shown wins among decisive verdicts (tested against 50%), consistency across orders, and ties after merging orders.
    """
    single = lautils.judgments_to_votes(table, store)
    single["pair_kind"] = pair_kinds(single)
    merged_votes = lautils.combine_orders(single.drop(columns="pair_kind"))
    merged_votes["pair_kind"] = pair_kinds(merged_votes)
    table = table.assign(pair_kind=pair_kinds(table, "first", "second"))
    rows = []
    for turn in sorted(table["turn"].unique()):
        for kind in ["all", *sorted(table["pair_kind"].unique())]:
            pick = (table["turn"] == turn) & ((table["pair_kind"] == kind) | (kind == "all"))
            calls = table[pick]
            decisive = calls[calls["verdict"].isin(["a", "b"])]
            in_single = single[(single["turn"] == turn) & ((single["pair_kind"] == kind) | (kind == "all"))]
            consistent = in_single.groupby(lautils.ITEM_COLUMNS)["winner"].agg(lambda w: float(len(w) == 2 and w.nunique() == 1))
            in_merged = merged_votes[(merged_votes["turn"] == turn) & ((merged_votes["pair_kind"] == kind) | (kind == "all"))]
            measures = {
                "ties": (calls["verdict"].eq("tie").astype(float), calls["question_id"]),
                "first shown wins": (decisive["verdict"].eq("a").astype(float), decisive["question_id"]),
                "consistent": (consistent.reset_index(drop=True), pd.Series(consistent.index.get_level_values("question_id"))),
                "ties after merging": (in_merged["winner"].eq("tie").astype(float), in_merged["question_id"]),
            }
            for metric, (values, clusters) in measures.items():
                test = lautils.cluster_mean_test(values.reset_index(drop=True), clusters.reset_index(drop=True), null=0.5, n_boot=N_BOOT, seed=SEED)
                rows.append({"turn": int(turn), "pair_kind": kind, "metric": metric, "calls": len(calls), **test.to_dict()})
    return pd.DataFrame(rows)


# %% [markdown]
# ## 0. What data do we have?

# %%
counts = pd.DataFrame(
    {
        "answers": store.groupby("turn").size(),
        "judge calls": judgments.groupby("turn").size(),
        "merged votes": merged.groupby("turn").size(),
    }
).rename_axis("turn").reset_index()
show(counts, "Table 0. Answers, judge calls and merged votes per turn")

# %% [markdown]
# - Every setting answered all 80 questions on both turns: 17 x 80 = 1,360
#   answers per turn.
# - The judge compares two settings on one question. Each of the 120 pairs of
#   main settings meets on 8 questions, one or two per category, in both
#   orders; the placebo pair meets on all 80. That is 2,080 judge calls per
#   turn.
# - The two orders of a match are merged into one vote the way FastChat
#   merged GPT-4's: if both orders pick the same answer it wins, otherwise the
#   vote is a tie. This removes the judge's position bias from the votes
#   (Section 2) and leaves 1,040 votes per turn.

# %% [markdown]
# ## 1. What does each setting do to the text?
#
# Before asking the judge, we look at the answers themselves. Four simple
# measures, computed on every answer:
#
# - **Cut at the cap:** the answer hit the 1,024-token limit instead of ending
#   on its own.
# - **Words** per answer.
# - **Compression ratio:** zlib-compressed size over raw size. Fluent English
#   compresses to about 0.45; a soup of unrelated tokens compresses much less.
# - **Non-ASCII share:** characters outside ASCII, which appear when sampling
#   drifts into other scripts.

# %%
generation = lautils.generation_table(store, max_seconds=MAX_SECONDS)
grid = generation[generation["seed"] == config["seed"]]
panels = [
    ("cut_share", "Share of answers cut at 1,024 tokens"),
    ("words", "Mean words per answer"),
    ("compression", "Compressed size / raw size (median)"),
    ("non_ascii", "Share of non-ASCII characters"),
]
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
for ax, (column, label) in zip(axes.flat, panels):
    lautils.plot_by_temperature(grid[grid["turn"] == 1], column, title=label, ax=ax)
    ax.set_ylabel("")
legend_below(fig, axes[0, 0])
for ax in (axes[0, 0], axes[1, 1]):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
fig.suptitle("Figure 1. What temperature and truncation do to the answers (turn 1)", x=0.01, ha="left")
save(fig, "fig1_text_measures")

# %%
cut_table = grid.pivot_table(index=["turn", "truncation"], columns="temperature", values="cut_share")
cut_table.columns = [f"T {t:g}" for t in cut_table.columns]
show(
    cut_table.reset_index(),
    "Table 1a. Share of answers cut at the 1,024-token cap",
    {column: "{:.0%}" for column in cut_table.columns},
)
measures = grid[grid["turn"] == 1].assign(setting=lambda t: t["setting"].map(lambda s: setting_label(lautils.make_contestant_id(config["contestants"][0]["model"], s))))
show(
    measures[["setting", "cut_share", "words", "compression", "distinct_2", "non_ascii"]].rename(
        columns={"cut_share": "cut at cap", "compression": "compression ratio", "distinct_2": "distinct word pairs", "non_ascii": "non-ASCII"}
    ),
    "Table 1b. Text measures per setting, turn 1 (compression and distinct pairs: medians; others: means)",
    {"cut at cap": "{:.0%}", "words": "{:.0f}", "compression ratio": "{:.2f}", "distinct word pairs": "{:.2f}", "non-ASCII": "{:.1%}"},
)
cut = store[store["finish_reason"] == "length"]
print(f"Answers cut at the cap whose compression ratio is 0.5 or more (token soup): {(lautils.measure_text(cut['answer'])['compression'] >= 0.5).sum()} of {len(cut)}")

# %% [markdown]
# The same question answered greedily and at high temperature under each
# truncation rule (first 400 characters):

# %%
shown = ["greedy", "t1.4", "t2.2", "t2.2-topp0.9", "t2.2-minp0.1"]
examples = store[(store["question_id"] == EXAMPLE_QUESTION) & (store["turn"] == 1)].set_index("setting")
print(f"Question {EXAMPLE_QUESTION}: {examples['prompt'].iloc[0]}\n")
for setting in shown:
    row = examples.loc[setting]
    print(f"--- {setting}: {len(row['answer'].split())} words, stopped by {row['finish_reason']} ---")
    print(row["answer"][:400] + "\n")

# %% [markdown]
# **What this shows**
#
# - **Without truncation the model breaks between temperature 1.0 and 1.4.**
#   On turn 1 the share of answers cut at the cap goes from 6% at 1.0 to 88% at
#   1.4, and at 1.8 and 2.2 every answer runs to the cap.
# - **The broken answers are not repetition loops.** Almost no word pair
#   repeats (distinct word pairs: 1.00), the compression ratio rises from about
#   0.45 to 0.64-0.69, and 2-6% of the characters are not ASCII. The model is
#   drawing from the long tail of its vocabulary: the answer at 1.4 starts
#   fluently and derails mid-sentence into fragments of code and other
#   scripts. Of the 552 answers cut at the cap, 529 are this kind of token
#   soup, so in our grid "cut at the cap" almost always means "broken".
# - **Top-p 0.9 delays the collapse but does not stop it.** Its cut share is
#   4%, 9% and 25% at 1.4, 1.8 and 2.2, and the mean length grows from about
#   260 to 400 words.
# - **Min-p 0.1 keeps every measure flat up to 2.2.** No answer is cut at 1.4
#   or above, the length stays at 240-260 words and the compression ratio at
#   0.45-0.46, the same as greedy decoding (244 words, 0.45).
# - Turn 2 shows the same pattern, with top-p slightly worse (15% and 30% cut
#   at 1.8 and 2.2).
#
# This is what the min-p paper predicts (Nguyen et al., 2024). Top-p keeps the
# smallest set of tokens that covers 90% of the probability, so when the
# distribution is flat that set fills up with unlikely tokens. Min-p keeps only
# tokens at least a tenth as likely as the best one, so the set stays small
# whenever the model is confident about the next token. These measures only
# say that the text stays fluent, not that it answers the question well. That
# is the judge's job.

# %% [markdown]
# ## 2. Can we trust the judge?
#
# A 7B judge is much weaker than GPT-4. Before reading its ratings we check
# four things:
#
# 1. Does it always give a verdict?
# 2. Does it favour the answer shown first?
# 3. Does it give the same verdict when the order is swapped?
# 4. How big a gap can it produce between two settings that are actually the
#    same?
#
# We split the judge calls by how many of the two answers were cut at the
# token cap. A cut answer is almost always broken text (Section 1), so "one
# cut" pairs are easy calls and "both complete" pairs are the close ones.

# %%
qwen_metrics = judge_metrics(judgments)
wide = qwen_metrics.pivot_table(index=["turn", "pair_kind", "calls"], columns="metric", values=["mean", "ci_low", "ci_high", "p_value"]).reset_index()
diagnostics = pd.DataFrame(
    {
        "turn": wide["turn"],
        "pair kind": wide["pair_kind"],
        "judge calls": wide["calls"],
        "ties": wide[("mean", "ties")],
        "first shown wins": [with_interval(m, lo, hi, percent=True) for m, lo, hi in zip(wide[("mean", "first shown wins")], wide[("ci_low", "first shown wins")], wide[("ci_high", "first shown wins")])],
        "p (vs 50%)": wide[("p_value", "first shown wins")].map(format_p),
        "consistent across orders": [with_interval(m, lo, hi, percent=True) for m, lo, hi in zip(wide[("mean", "consistent")], wide[("ci_low", "consistent")], wide[("ci_high", "consistent")])],
        "ties after merging": wide[("mean", "ties after merging")],
    }
)
show(diagnostics, "Table 2a. Qwen2.5 7B as a judge: no failed verdicts; bias and consistency by pair kind", {"ties": "{:.0%}", "ties after merging": "{:.0%}"})
print(f"Judge calls without a verdict: {(judgments['verdict'] == 'error').sum()} of {len(judgments)}")

# %% [markdown]
# What the judge writes when one answer has collapsed (first 600 characters):

# %%
broken = settings.loc[(settings["truncation"] == "none") & (settings["temperature"] >= 1.4), "contestant"]
one_broken = judgments["first"].isin(broken) != judgments["second"].isin(broken)
example = judgments[one_broken & (judgments["question_id"] == EXAMPLE_QUESTION) & (judgments["turn"] == 1)].iloc[0]
print(f"Question {EXAMPLE_QUESTION}: {example['first']} (shown first) vs {example['second']}, verdict {example['verdict']}\n")
print(example["judgment"][:600])

# %% [markdown]
# **What this shows**
#
# - **Every one of the 4,160 judge calls ended with a verdict.**
# - **The judge favours the answer shown first, moderately.**
#   - On turn 1 the first answer wins 59% of decisive verdicts (56-62%,
#     p < 0.001 against 50%).
#   - On turn 2 it wins 54%: 51-58%, p = 0.03.
# - **The bias and the inconsistency sit in the close calls.**
#   - When one answer is broken, the judge gives the same verdict in both
#     orders 91% of the time and favours the first answer only slightly (52%
#     and 50%).
#   - When both answers are complete, consistency falls to 57% on turn 1 and
#     48% on turn 2, and the first answer wins 63% and 58% of decisive
#     verdicts.
#   - The MT-Bench paper reports about 65% consistency for GPT-4 on the same
#     test (Zheng et al., 2023), on different answers.
# - **On turn 1, two broken answers are mostly called a tie** (82% of single
#   verdicts), which is the right call.
#
# This is why every match is judged in both orders and merged: an
# order-dependent verdict becomes a tie, so the bias cannot move a rating. The
# cost is more ties in exactly the close calls, where 70% (turn 1) and 76%
# (turn 2) of the merged votes end up as ties.

# %% [markdown]
# ### The placebo pair: how large is noise?
#
# `t0.6-topp0.9` and `t0.6-topp0.9-seed1` are the same setting with two seeds,
# so any rating gap between them is noise, from sampling and from the judge.
# They meet on all 80 questions, ten times more often than any pair of main
# settings. Figure 5 shows this gap next to the real ones.

# %%
rows = []
for turn in judged_turns:
    for label, log in (("merged orders", merged), ("both orders", votes)):
        result = lautils.compare_pair(log[log["turn"] == turn], placebo[1], placebo[0], n_boot=N_BOOT, seed=SEED)
        rows.append({"turn": turn, "votes": label, "seed 1 wins": result["first_wins"], "seed 0 wins": result["second_wins"], "ties": result["ties"], "gap (points)": with_interval(result["gap"], result["gap_low"], result["gap_high"])})
show(pd.DataFrame(rows), "Table 2b. Placebo pair: the same setting under two seeds", {"seed 1 wins": "{:.0f}", "seed 0 wins": "{:.0f}", "ties": "{:.0f}"})

# %% [markdown]
# **What this shows**
#
# - With merged orders the two seeds win 10 votes each on turn 1 and tie the
#   other 60, a gap of 0 points (-39 to +39). On turn 2 the gap is +13 (-26 to
#   +52).
# - Both intervals contain 0, as they should: the intervals behave correctly
#   on a pair where we know the truth. They also show that, on 80 questions,
#   noise alone can produce gaps of up to about 40 points.
# - The judge calls 71-75% of the placebo matches a tie. Two answers
#   from the same setting usually look equally good to it.

# %% [markdown]
# ### Calibration against the experts
#
# We also ran the judge on 300 MT-Bench items that human experts voted on.
# These are the same answer pairs GPT-4 judged in the paper, from GPT-4,
# GPT-3.5, Claude v1, Vicuna, Alpaca and LLaMA, which puts our judge on the
# scale of Phase A. Figure 2 compares four pairs of voters on exactly these
# items:
#
# - Qwen and the experts;
# - GPT-4 and the experts;
# - the experts with each other, where two experts voted on the same item;
# - Qwen with GPT-4.
#
# Table 3b then tests whether Qwen and GPT-4 differ, on the same expert votes.

# %%
calibration = lautils.load_judgments(paths["calibration"])
raw = lautils.load_mt_bench(config["data_dir"])
calibration_pairs = lautils.calibration_pairs(calibration, raw)
agreement = lautils.agreement_table(calibration_pairs, seed=SEED)
agreement["comparison"] = agreement["comparison"].str.replace("qwen2.5-7b", "Qwen2.5 7B").str.replace("GPT-4 judge", "GPT-4").str.replace("vs.", "vs")
rows = agreement.assign(
    label=agreement["comparison"],
    color=lautils.INK_COLOR,
    shape=np.where(agreement["ties"] == "with ties", "o", "s"),
)
fig, ax = plt.subplots(figsize=(9.5, 4.0), layout="constrained")
lautils.plot_intervals(rows, value="agreement", series="ties", color="color", marker="shape", reference=None, xlabel="share of vote pairs that agree", ax=ax)
for chance, text in ((1 / 3, "chance with ties"), (0.5, "chance without ties")):
    ax.axvline(chance, color=lautils.GREEDY_COLOR, linestyle=":", linewidth=1)
    ax.text(chance + 0.005, -0.6, text, fontsize=8, color=lautils.GREEDY_COLOR, va="bottom")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlim(0.3, 1.0)
legend_below(fig, ax)
fig.suptitle("Figure 2. Agreement on 300 expert-voted MT-Bench items (95% CIs)", x=0.01, ha="left")
save(fig, "fig2_calibration")
show(
    agreement.assign(agreement=[with_interval(a, lo, hi, percent=True) for a, lo, hi in zip(agreement["agreement"], agreement["ci_low"], agreement["ci_high"])])[["comparison", "ties", "agree", "total", "agreement"]],
    "Table 3a. Agreement on the calibration items",
)
qwen_label, gpt4_label = next(iter(calibration_pairs)), "GPT-4 judge vs. experts"
rows = []
for ties in (True, False):
    test = lautils.paired_agreement_difference(calibration_pairs[qwen_label], calibration_pairs[gpt4_label], ties=ties, n_boot=N_BOOT, seed=SEED)
    rows.append(
        {
            "votes": "with ties" if ties else "without ties",
            "Qwen vs experts": test["agreement_x"],
            "GPT-4 vs experts": test["agreement_y"],
            "difference (points)": f"{100 * test['difference']:+.1f} ({100 * test['ci_low']:+.1f} to {100 * test['ci_high']:+.1f})",
            "p": format_p(test["p_value"]),
        }
    )
show(pd.DataFrame(rows), "Table 3b. Does Qwen agree with the experts less than GPT-4 does? (paired test on the same questions)", {"Qwen vs experts": "{:.1%}", "GPT-4 vs experts": "{:.1%}"})

# %% [markdown]
# **What this shows**
#
# - **When it commits to a winner, Qwen agrees with the experts as often as
#   GPT-4 does:** 83% against 85%. The paired difference is -2.4 points (-5.7
#   to +0.6, p = 0.11). The experts agree with each other 85% of the time on
#   these items.
# - **Counting ties, Qwen falls behind:** 60% against 66% for GPT-4, a
#   difference of -6.1 points (-11.0 to -1.6, p = 0.01).
#   - Qwen calls more matches a tie, and a tie disagrees with any expert who
#     picked a winner.
#   - The experts agree with each other 70% of the time on these items.
# - **Qwen and GPT-4 almost never disagree on a winner:** 98% agreement when
#   both pick one.
#
# One caution: MT-Bench's GPT-4 judgments and expert votes have been public
# since 2023, and Qwen2.5 was trained after that. Part of its agreement with
# GPT-4 may come from having learned GPT-4-style judgments, so this
# calibration is an upper bound on how well the judge transfers to new
# answers such as ours.

# %% [markdown]
# ### A second opinion: Claude as a reference judge
#
# Calibration shows how the judge does on MT-Bench's answers, not on ours. To
# check Qwen on our own close calls, we asked a much stronger model, Claude
# Opus 5.5, to judge a sample of the same turn-1 matches with the same
# FastChat prompts.
#
# - **The sample:** 200 items drawn at random: 140 where both answers are
#   complete, 30 with one cut answer and 30 from the placebo pair. Each item
#   was judged in both orders.
# - **Blinding:** the settings were hidden, and the two orders of an item went
#   to separate Claude sessions, so no session saw both.
# - **Status:** Claude is a reference, not our judge of record. Its runs cannot
#   be pinned and repeated like a local greedy model. Its verdict texts are
#   committed in `runs/phase_b/reference_judgments.csv`.
#
# Figure 3 compares the two judges on exactly these 200 items.

# %%
reference = lautils.load_judgments(os.path.join(config["out_dir"], "reference_judgments.csv"))
sample_keys = reference[["question_id", "turn", "first", "second"]]
both_judges = pd.concat(
    {
        "Qwen2.5 7B": judge_metrics(judgments.merge(sample_keys, on=["question_id", "turn", "first", "second"])),
        "Claude Opus 5.5": judge_metrics(reference),
    },
    names=["judge"],
).reset_index(level=0)
shown_kinds = ["both complete", "one cut", "placebo"]
plotted = both_judges[both_judges["pair_kind"].isin(shown_kinds)].copy()
plotted["color"] = plotted["judge"].map(lambda j: lautils.JUDGE_STYLES[j][0])
plotted["shape"] = plotted["judge"].map(lambda j: lautils.JUDGE_STYLES[j][1])
panel_titles = {
    "consistent": "Same verdict in both orders",
    "first shown wins": "First answer wins (decisive verdicts)",
    "ties after merging": "Ties after merging the two orders",
}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True, layout="constrained")
for ax, (metric, reference_line) in zip(axes, [("consistent", None), ("first shown wins", 0.5), ("ties after merging", None)]):
    rows = plotted[plotted["metric"] == metric]
    lautils.plot_intervals(rows, value="mean", label="pair_kind", series="judge", color="color", marker="shape", reference=reference_line, title=panel_titles[metric], ax=ax)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(-0.05, 1.05)
legend_below(fig, axes[0])
fig.suptitle("Figure 3. Two judges on the same 200 turn-1 items (95% CIs)", x=0.01, ha="left")
save(fig, "fig3_judges")

# %%
claude_votes = lautils.combine_orders(lautils.judgments_to_votes(reference, store))
qwen_votes = merged.merge(claude_votes[lautils.ITEM_COLUMNS], on=lautils.ITEM_COLUMNS)
claude_kind = pair_kinds(claude_votes)
comparisons = {"all items": lautils.match_votes(claude_votes, qwen_votes)}
for kind in shown_kinds:
    comparisons[kind] = lautils.match_votes(claude_votes[claude_kind == kind], qwen_votes)
reference_agreement = lautils.agreement_table(comparisons, seed=SEED)
show(
    reference_agreement.assign(agreement=[with_interval(a, lo, hi, percent=True) for a, lo, hi in zip(reference_agreement["agreement"], reference_agreement["ci_low"], reference_agreement["ci_high"])])[
        ["comparison", "ties", "agree", "total", "agreement"]
    ].rename(columns={"comparison": "items"}),
    "Table 4a. How often Claude and Qwen agree on the same merged votes",
)
paired = claude_votes[lautils.ITEM_COLUMNS + ["winner"]].assign(pair_kind=claude_kind.to_numpy()).merge(
    qwen_votes[lautils.ITEM_COLUMNS + ["winner"]], on=lautils.ITEM_COLUMNS, suffixes=("_claude", "_qwen")
)
rows = []
for kind in shown_kinds:
    part = paired[paired["pair_kind"] == kind]
    difference = part["winner_qwen"].eq("tie").astype(float) - part["winner_claude"].eq("tie").astype(float)
    test = lautils.cluster_mean_test(difference.reset_index(drop=True), part["question_id"].reset_index(drop=True), null=0.0, n_boot=N_BOOT, seed=SEED)
    rows.append(
        {
            "pair kind": kind,
            "items": len(part),
            "Qwen ties": part["winner_qwen"].eq("tie").mean(),
            "Claude ties": part["winner_claude"].eq("tie").mean(),
            "difference (points)": f"{100 * test['mean']:+.0f} ({100 * test['ci_low']:+.0f} to {100 * test['ci_high']:+.0f})",
            "p": format_p(test["p_value"]),
        }
    )
show(pd.DataFrame(rows), "Table 4b. Ties after merging the two orders: Qwen against Claude on the same items", {"Qwen ties": "{:.0%}", "Claude ties": "{:.0%}"})
claude_placebo = lautils.compare_pair(claude_votes, placebo[1], placebo[0], n_boot=N_BOOT, seed=SEED)
print(
    f"Claude on the placebo items: seed 1 wins {claude_placebo['first_wins']:.0f}, seed 0 wins {claude_placebo['second_wins']:.0f}, "
    f"ties {claude_placebo['ties']:.0f}; gap {with_interval(claude_placebo['gap'], claude_placebo['gap_low'], claude_placebo['gap_high'])} points"
)

# %% [markdown]
# **What this shows**
#
# - **Claude is far more consistent on the close calls.** When both answers are
#   complete, it gives the same verdict in both orders 89% of the time,
#   against 59% for Qwen on the same items. The first answer wins 48% of its
#   decisive verdicts (p = 0.26), against 59% for Qwen: no position bias.
# - **When both judges pick a winner, they agree:**
#   - 87% of the time overall (80-94%);
#   - 77% on close calls (61-89%);
#   - 100% when one answer is broken.
#
#   Qwen's direction is mostly right.
# - **The difference is ties.** After merging the two orders, Qwen calls 66% of
#   the sampled close calls a tie, because its two verdicts disagree; Claude
#   calls 31% a tie. The difference, 36 points (25-47, p < 0.001), means that
#   much of the tie at the top in Section 3 comes from the 7B judge being
#   unable to decide, not from the answers being equal.
# - **Claude's decisiveness does not by itself show that settings differ.**
#   - On the placebo pair, where the two settings are identical by
#     construction, Claude picks a winner on 70% of the items. The wins split
#     12 to 9 and the gap is +34 points (-68 to +142).
#   - Two answers from the same setting can differ in quality; a decisive
#     judge sees that, and only many questions average it out.
# - **Claude flagged four MT-Bench reference answers as wrong, and we checked
#   each by hand:**
#   - Question 104: David has no brothers, not one.
#   - Question 105: the secretary in the parking puzzle is Alice, not Cheryl.
#   - Question 111: the triangle's area is 3, not 0.
#   - Question 128: the reference code counts the full binary trees as 0 for
#     every n of 3 or more.
#
#   The pairwise prompt tells the judge to grade against the reference, so a
#   judge that follows it is misled on these questions. They account for 4%
#   of our judge calls; Section 8 shows that dropping them changes nothing.

# %% [markdown]
# ## 3. Which settings give the best answers, and which differences are significant?
#
# We fit Bradley-Terry ratings to the merged votes of the 16 main settings,
# separately for each turn. The ratings are on an Elo-like scale centred at
# 1000: a gap of 100 points means the higher setting wins about 64% of its
# matches, and a gap of 300 points about 85%.

# %%
ratings = {turn: lautils.rate_settings(main_votes(merged, turn), settings, n_boot=N_BOOT, seed=SEED) for turn in judged_turns}
fig, axes = plt.subplots(1, len(judged_turns), figsize=(13, 4.6), sharey=True, layout="constrained")
for ax, turn in zip(np.atleast_1d(axes), judged_turns):
    lautils.plot_by_temperature(ratings[turn], "rating", low="ci_low", high="ci_high", ylabel="rating (Elo scale)", title=f"Turn {turn}", ax=ax)
for ax in np.atleast_1d(axes)[1:]:
    ax.set_ylabel("")
legend_below(fig, np.atleast_1d(axes)[0])
fig.suptitle("Figure 4. Ratings by temperature and truncation (95% CIs; gray band: greedy decoding)", x=0.01, ha="left")
save(fig, "fig4_ratings")
table = pd.concat({turn: ratings[turn] for turn in judged_turns}).rename_axis(["turn", "contestant"]).reset_index()
table["setting"] = table["contestant"].map(setting_label)
table["rating"] = [with_interval(r, lo, hi).replace("+", "") for r, lo, hi in zip(table["rating"], table["ci_low"], table["ci_high"])]
table["rank range"] = [f"{b:.0f}-{w:.0f}" for b, w in zip(table["rank_best"], table["rank_worst"])]
show(table[["turn", "rank", "setting", "rating", "rank range"]], "Table 5a. Ratings with 95% CIs and the range of ranks across bootstrap replicates", {"rank": "{:.0f}"})

# %% [markdown]
# **Which settings differ from greedy decoding?** Two ratings with overlapping
# intervals can still differ clearly, because the intervals move together
# across bootstrap replicates. So we test each setting's gap to greedy
# decoding within each replicate.
#
# Testing 15 settings at once would produce false positives by chance, so we
# adjust the p-values with Holm's method, which keeps the chance of any false
# positive in the family below 5%. Figure 5 marks the gaps that survive the
# correction, and adds the placebo pair for scale.

# %%
tests = {}
for turn in judged_turns:
    result = lautils.bootstrap_contrasts(main_votes(merged, turn), contrast_spec["weights"].to_dict(), n_boot=N_BOOT, seed=SEED).join(contrast_spec.drop(columns="weights"))
    for kind in ["gap", "slope"]:
        family = result["kind"] == kind if kind == "gap" else result["kind"] != "gap"
        result.loc[family, "p_holm"] = lautils.holm_adjust(result.loc[family, "p_value"])
    tests[turn] = result
family_order = {name: k for k, name in enumerate(["none", "top-p 0.9", "min-p 0.1"])}
fig, axes = plt.subplots(1, len(judged_turns), figsize=(13, 6.2), sharex=True, sharey=True, layout="constrained")
for ax, turn in zip(np.atleast_1d(axes), judged_turns):
    gaps = tests[turn][tests[turn]["kind"] == "gap"].copy()
    gaps["order"] = gaps["truncation"].map(family_order)
    gaps = gaps.sort_values(["order", "temperature"])
    gaps["label"] = [f"{t.replace('none', 'no truncation')}, T {temp:.1f}" for t, temp in zip(gaps["truncation"], gaps["temperature"])]
    gaps["color"] = gaps["truncation"].map(lambda t: lautils.TRUNCATION_STYLES[t.split(" ")[0]][0])
    gaps["significant"] = gaps["p_holm"] < 0.05
    noise = lautils.compare_pair(merged[merged["turn"] == turn], placebo[1], placebo[0], n_boot=N_BOOT, seed=SEED)
    gaps = pd.concat(
        [gaps, pd.DataFrame([{"label": "placebo: same setting, seed 1 vs 0", "estimate": noise["gap"], "ci_low": noise["gap_low"], "ci_high": noise["gap_high"], "color": lautils.GREEDY_COLOR, "significant": False}])],
        ignore_index=True,
    )
    lautils.plot_intervals(gaps, color="color", filled="significant", xlabel="gap to greedy decoding (rating points)", title=f"Turn {turn}", ax=ax)
    for boundary in (10.5, 5.5, 0.5):
        ax.axhline(boundary, color="#E5E7EB", linewidth=1)
fig.suptitle("Figure 5. Each setting against greedy decoding (95% CIs; filled: significant after Holm correction)", x=0.01, ha="left")
save(fig, "fig5_gaps")
rows = []
for turn in judged_turns:
    gaps = tests[turn][tests[turn]["kind"] == "gap"]
    for name, row in gaps.iterrows():
        rows.append(
            {
                "turn": turn,
                "setting": f"{row['truncation'].replace('none', 'no truncation')}, T {row['temperature']:.1f}",
                "gap": with_interval(row["estimate"], row["ci_low"], row["ci_high"]),
                "p": format_p(row["p_value"]),
                "p (Holm)": format_p(row["p_holm"]),
                "one-sided bound": row["bound"],
                "worst-case win share": 1 / (1 + 10 ** (-row["bound"] / 400)),
            }
        )
show(
    pd.DataFrame(rows),
    "Table 5b. Gaps to greedy decoding: estimate (95% CI), p-values, and the largest deficit the data rule out",
    {"one-sided bound": "{:+.0f}", "worst-case win share": "{:.0%}"},
)

# %% [markdown]
# The last two columns of Table 5b answer the opposite question: how much worse
# than greedy decoding could a setting be? The one-sided bound is the 5th
# percentile of the gap across replicates. A bound of -11 means the data rule
# out, at the 95% level, a deficit larger than 11 points; the worst-case win
# share turns that into the share of matches the setting would still win
# against greedy.

# %% [markdown]
# **Does temperature hurt each truncation rule?** Our main claim is about the
# shape of the curves in Figure 4, so we test it directly. For each truncation
# rule we fit the least-squares slope of rating against temperature, in rating
# points per +1.0 of temperature. Then we test whether the slopes of two rules
# differ. These six contrasts form a second family, also corrected with Holm.

# %%
slope_labels = {
    "slope: none": "no truncation",
    "slope: top-p 0.9": "top-p 0.9",
    "slope: min-p 0.1": "min-p 0.1",
    "slope: top-p 0.9 minus min-p 0.1": "top-p 0.9 minus min-p 0.1",
    "slope: none minus top-p 0.9": "no truncation minus top-p 0.9",
    "slope: none minus min-p 0.1": "no truncation minus min-p 0.1",
}
slope_colors = {
    "slope: none": lautils.TRUNCATION_STYLES["none"][0],
    "slope: top-p 0.9": lautils.TRUNCATION_STYLES["top-p"][0],
    "slope: min-p 0.1": lautils.TRUNCATION_STYLES["min-p"][0],
}
fig, axes = plt.subplots(1, len(judged_turns), figsize=(13, 3.6), sharex=True, sharey=True, layout="constrained")
rows = []
for ax, turn in zip(np.atleast_1d(axes), judged_turns):
    slopes = tests[turn].loc[list(slope_labels)].copy()
    slopes["label"] = slopes.index.map(slope_labels)
    slopes["color"] = [slope_colors.get(name, lautils.INK_COLOR) for name in slopes.index]
    slopes["significant"] = slopes["p_holm"] < 0.05
    lautils.plot_intervals(slopes, color="color", filled="significant", xlabel="rating points per +1.0 temperature", title=f"Turn {turn}", ax=ax)
    ax.axhline(2.5, color="#E5E7EB", linewidth=1)
    for name, row in slopes.iterrows():
        rows.append({"turn": turn, "contrast": slope_labels[name], "estimate": with_interval(row["estimate"], row["ci_low"], row["ci_high"]), "p": format_p(row["p_value"]), "p (Holm)": format_p(row["p_holm"])})
fig.suptitle("Figure 6. Effect of temperature within each truncation rule (95% CIs; filled: significant after Holm correction)", x=0.01, ha="left")
save(fig, "fig6_slopes")
show(pd.DataFrame(rows), "Table 5c. Slope of rating against temperature, and differences between rules")

# %% [markdown]
# **What this shows**
#
# - **The headline claim survives a direct test.**
#   - Per +1.0 of temperature, top-p 0.9 loses 95 points on turn 1 (60-135),
#     while min-p 0.1 changes by +10 (-18 to +36).
#   - The difference between the two slopes is 105 points (61-151),
#     Holm-adjusted p < 0.01. On turn 2 it is 82 points (40-124).
#   - Without truncation the slope is -255 points per +1.0 (-301 to -212).
# - **Which single settings are worse than greedy decoding?**
#   - After correcting for 15 tests: no truncation at 1.4, 1.8 and 2.2 on
#     both turns (307-401 points below), and top-p at 1.8 and 2.2 on turn 1
#     (76 and 128 points below).
#   - Top-p at 1.4 (-46, raw p = 0.03) does not survive the correction, and
#     neither does top-p at 2.2 on turn 2 (-74, raw p = 0.015).
#   - The slope test above is the stronger evidence about top-p, because it
#     uses all five temperatures at once.
# - **No setting is significantly better than greedy decoding.** The best gaps
#   are +28 points for top-p at 1.0 (turn 1) and +39 for min-p at 2.2 (turn
#   2); neither is significant even before correction.
# - **Min-p costs at most a little.**
#   - On turn 1 the one-sided bounds rule out a deficit larger than 11 to 62
#     points, depending on the temperature. On turn 2 the bounds lie between
#     -33 and +3: at 1.8 and 2.2 they rule out any deficit at all.
#   - At 2.2, min-p wins at worst 48% of its matches against greedy on turn
#     1, and 50% on turn 2.
# - **The 9 best settings on turn 1, greedy included, cannot be told apart.**
#   Their ratings span 47 points, none differs significantly from greedy
#   decoding, and their rank ranges overlap almost completely (Table 5a).
#
# This is the pattern the min-p paper reports on other models and benchmarks
# (Nguyen et al., 2024). We see it on a 3B model judged by a 7B model on a
# laptop, with a formal test of the temperature-by-truncation interaction.

# %% [markdown]
# ## 4. Does the second turn change the picture?
#
# On turn 2 the model continues its own turn-1 answer, so a setting that
# derailed on turn 1 starts turn 2 from a broken conversation. Figures 4 to 6
# already show both turns side by side; here we compare the two rankings
# directly.

# %%
correlation = lautils.rank_correlation_ci(main_votes(merged, 1), main_votes(merged, 2), n_boot=500, seed=SEED)
print(f"Spearman correlation of the turn-1 and turn-2 rankings: {correlation['spearman']:.2f} ({correlation['ci_low']:.2f}-{correlation['ci_high']:.2f})")

# %% [markdown]
# **What this shows**
#
# - **The ranking carries over:** Spearman 0.90 (0.67-0.96). The interval
#   resamples questions for both turns at once.
# - **Pure sampling at 1.4 and above does even worse on turn 2,** 337-401
#   points below greedy, because its second answer continues a broken first
#   one.
# - **Top-p degrades less steeply on turn 2:** 66 points per +1.0 against 95
#   on turn 1, and no single top-p setting stays significant after
#   correction.
# - **Min-p at 1.8 and 2.2 are the top two settings on turn 2,** 36-39 points
#   above greedy (raw p = 0.08). The data hint that high temperature with
#   min-p helps a follow-up answer, but do not establish it.

# %% [markdown]
# ## 5. Does the kind of question matter?
#
# High temperature is often recommended for creative writing and discouraged
# for math and code. We split MT-Bench's 8 categories into two groups:
#
# - **Open-ended questions,** which have no single right answer: writing,
#   roleplay, humanities, STEM explanations.
# - **Closed-ended questions,** which do: math, reasoning, coding, extraction.
#
# We re-run the slope tests within each category and each group (turn 1).
# Each category has only 120 merged votes, one per pair of settings, so the
# per-category intervals are wide; the two groups have 480 votes each. With
# one vote per pair, the rating prior (one virtual tie per pair) weighs as
# much as the data and pulls a category's ratings together. So the
# per-category slopes are smaller than the group slopes: compare the
# categories with each other, not with the groups.

# %%
categories = OPEN_ENDED + CLOSED_ENDED
slope_names = ["slope: top-p 0.9", "slope: min-p 0.1"]
rows = []
for name in categories + ["open-ended", "closed-ended"]:
    members = OPEN_ENDED if name == "open-ended" else CLOSED_ENDED if name == "closed-ended" else [name]
    subset = main_votes(merged, 1)
    subset = subset[subset["category"].isin(members)]
    result = lautils.bootstrap_contrasts(subset, contrast_spec["weights"].to_dict(), n_boot=N_BOOT, seed=SEED)
    for contrast in slope_names + ["slope: top-p 0.9 minus min-p 0.1"]:
        row = result.loc[contrast]
        rows.append({"questions": name, "votes": len(subset), "contrast": contrast.replace("slope: ", ""), **row.to_dict()})
by_category = pd.DataFrame(rows)
plotted = by_category[by_category["contrast"].isin(["top-p 0.9", "min-p 0.1"])].copy()
plotted["label"] = plotted["questions"].map(lambda q: f"{q}, all 4 categories" if q.endswith("ended") else q)
plotted["color"] = plotted["contrast"].map(lambda c: lautils.TRUNCATION_STYLES[c.split(" ")[0]][0])
plotted["shape"] = plotted["contrast"].map(lambda c: lautils.TRUNCATION_STYLES[c.split(" ")[0]][1])
order = ["open-ended, all 4 categories", *OPEN_ENDED, "closed-ended, all 4 categories", *CLOSED_ENDED]
plotted["order"] = plotted["label"].map(order.index)
plotted["series_order"] = plotted["contrast"].map(["top-p 0.9", "min-p 0.1"].index)
fig, ax = plt.subplots(figsize=(9.5, 6.4), layout="constrained")
lautils.plot_intervals(plotted.sort_values(["order", "series_order"]), series="contrast", color="color", marker="shape", xlabel="rating points per +1.0 temperature", ax=ax)
ax.axhline(4.5, color="#D1D5DB", linewidth=1)
for tick in ax.get_yticklabels():
    if tick.get_text().endswith("categories"):
        tick.set_fontweight("semibold")
legend_below(fig, ax)
fig.suptitle("Figure 7. Effect of temperature by question category, turn 1 (95% CIs)", x=0.01, ha="left")
save(fig, "fig7_categories")
groups = by_category[by_category["questions"].str.endswith("ended")]
show(
    pd.DataFrame(
        {
            "questions": groups["questions"],
            "votes": groups["votes"],
            "contrast": groups["contrast"],
            "points per +1.0 T": [with_interval(e, lo, hi) for e, lo, hi in zip(groups["estimate"], groups["ci_low"], groups["ci_high"])],
            "p": groups["p_value"].map(format_p),
        }
    ),
    "Table 6. Temperature slopes for open-ended and closed-ended questions, turn 1",
)

# %% [markdown]
# **What this shows**
#
# - **The pattern holds in both groups.**
#   - Top-p loses 95 points per +1.0 of temperature on open-ended questions
#     and 74 on closed-ended ones; both intervals exclude 0.
#   - Min-p stays flat in both (+10 and +7).
#   - The difference between the two rules is significant in both groups
#     (105 and 81 points).
# - **No category shows min-p clearly gaining or losing with temperature.**
#   All eight per-category intervals include 0.
# - **Top-p's decline shows up in six of the eight categories.** It is
#   steepest on roleplay and reasoning (about -93 points per +1.0) and absent
#   on math and extraction, where the intervals include 0.
# - **We find no sign that high temperature helps creative questions in
#   particular.** With min-p it neither helps nor hurts on either kind of
#   question, as far as this judge can tell. With top-p it hurts both.

# %% [markdown]
# ## 6. Is the judge rewarding length?
#
# In Phase A, GPT-4 picked the longer answer in 72% of its disagreements with
# the experts. Here the long answers are mostly broken ones, so we look at the
# matches where both answers ended on their own, where length is not a sign of
# derailment. We count the decisive single-order verdicts that went to the
# longer answer.

# %%
single = votes.assign(pair_kind=pair_kinds(votes))
picked = single[(single["winner"] != "tie") & (single["words_a"] != single["words_b"])].copy()
picked["longer_won"] = ((picked["words_a"] > picked["words_b"]) == (picked["winner"] == "a")).astype(float)
picked["ratio"] = picked[["words_a", "words_b"]].max(axis=1) / picked[["words_a", "words_b"]].min(axis=1)
picked["ratio bin"] = pd.cut(picked["ratio"], [1.0, 1.25, 1.5, 2.0, 3.0, np.inf], labels=["1-1.25x", "1.25-1.5x", "1.5-2x", "2-3x", "3x or more"], right=False)
rows = []
for turn in judged_turns:
    for kind in ["both complete", "one cut"]:
        part = picked[(picked["turn"] == turn) & (picked["pair_kind"] == kind)]
        test = lautils.cluster_mean_test(part["longer_won"].reset_index(drop=True), part["question_id"].reset_index(drop=True), null=0.5, n_boot=N_BOOT, seed=SEED)
        rows.append({"turn": turn, "pair kind": kind, "decisive verdicts": len(part), "longer answer wins": with_interval(test["mean"], test["ci_low"], test["ci_high"], percent=True), "p (vs 50%)": format_p(test["p_value"])})
show(pd.DataFrame(rows), "Table 7. How often the longer answer wins a decisive verdict")
rows = []
complete = picked[picked["pair_kind"] == "both complete"]
for turn in judged_turns:
    for ratio_bin, part in complete[complete["turn"] == turn].groupby("ratio bin", observed=True):
        test = lautils.cluster_mean_test(part["longer_won"].reset_index(drop=True), part["question_id"].reset_index(drop=True), null=0.5, n_boot=N_BOOT, seed=SEED)
        rows.append({"label": str(ratio_bin), "turn": f"turn {turn}", **test.to_dict()})
by_ratio = pd.DataFrame(rows)
by_ratio["color"] = np.where(by_ratio["turn"] == "turn 1", lautils.INK_COLOR, lautils.GREEDY_COLOR)
by_ratio["shape"] = np.where(by_ratio["turn"] == "turn 1", "o", "s")
fig, ax = plt.subplots(figsize=(9.5, 4.0), layout="constrained")
lautils.plot_intervals(by_ratio, value="mean", series="turn", color="color", marker="shape", reference=0.5, xlabel="share of decisive verdicts for the longer answer", ax=ax)
ax.set_ylabel("longer answer / shorter answer, in words")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
legend_below(fig, ax)
fig.suptitle("Figure 8. Length preference when both answers are complete, by length ratio (95% CIs)", x=0.01, ha="left")
save(fig, "fig8_length")

# %% [markdown]
# **What this shows**
#
# - **Among complete answers, the preference for the longer one is weak and
#   not significant:** 55% of decisive verdicts on turn 1 (49-61%, p = 0.12)
#   and 53% on turn 2 (49-58%, p = 0.13).
# - **It may be larger when one answer is two or more times longer** (63% on
#   turn 1 at 2-3x; 68% and 71% on turn 2). Only 19-54 verdicts fall in each
#   of those bins, and none differs significantly from 50%.
# - **In pairs with one broken answer, the longer answer wins only 4-5% of
#   decisive verdicts:** the broken one is usually the longer one, and it
#   loses. So the collapse of the untruncated settings in Section 3 is not a
#   length artefact. If anything, a length bias would have worked in their
#   favour.

# %% [markdown]
# ## 7. How many questions would separate the top settings?
#
# Our budget, 8 questions per pair, separates the broken and degraded settings
# but not the coherent ones (Section 3). To see what a larger study would
# need, we re-fit the turn-1 ratings with fewer questions per pair (random
# subsets, five per budget). For each fit we measure the average half-width
# of the 95% intervals of the gaps to greedy. Precision then improves with
# the square root of the number of questions, which lets us project the
# budget a target precision needs.

# %%
budget = lautils.budget_precision(main_votes(merged, 1), greedy, BUDGETS, n_rep=5, n_boot=300, seed=SEED)
fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
lautils.plot_budget(budget, targets=[25.0, 50.0], current=max(BUDGETS), max_budget=45, ax=ax)
fig.suptitle("Figure 9. Precision of the gaps to greedy against questions per pair (turn 1)", x=0.01, ha="left")
save(fig, "fig9_budget")
scale = budget.groupby("budget")["mean_half_width"].mean().iloc[-1] * np.sqrt(max(BUDGETS))
rows = []
for target in [50.0, 25.0, 15.0]:
    per_pair = int(np.ceil((scale / target) ** 2))
    rows.append({"target half-width (points)": target, "questions per pair": per_pair, "judge calls per turn": 120 * min(per_pair, 80) * 2 + 160, "feasible with 80 questions": per_pair <= 80})
show(pd.DataFrame(rows), "Table 8. Judging budget needed for a given precision", {"target half-width (points)": "{:.0f}", "judge calls per turn": "{:,.0f}"})

# %% [markdown]
# **What this shows**
#
# - **With 8 questions per pair, a gap to greedy is known to about +/-49
#   points.** That is enough to detect the collapsed and degraded settings,
#   which are 75 or more points below.
# - **Resolving 25-point differences would take about 31 questions per pair,**
#   7,600 judge calls per turn, nearly 4 times our 2,080. Resolving 15-point
#   differences would take more questions than MT-Bench has.
# - **A more decisive judge would need fewer questions.** Qwen turns 70-76%
#   of the close calls into ties, and each tie carries less
#   information than a win (Section 2). This is also where human votes would
#   add the most.
# - At small budgets the measured intervals shrink more slowly than the
#   projection, because the rating prior (one virtual tie per pair) narrows
#   them when data are scarce. That is why the projection is anchored at 8
#   questions.

# %% [markdown]
# ## 8. Are the results robust?

# %%
turn1 = main_votes(merged, 1)
separate = lautils.bootstrap_ratings(main_votes(votes, 1), n_boot=N_BOOT, seed=SEED, cluster="question_id")
by_vote = lautils.bootstrap_ratings(turn1, n_boot=N_BOOT, seed=SEED)
coherent = turn1[~turn1["contestant_a"].isin(broken) & ~turn1["contestant_b"].isin(broken)]
halves_all = lautils.split_half_agreement(turn1, n_splits=200, seed=SEED)
halves_coherent = lautils.split_half_agreement(coherent, n_splits=200, seed=SEED)
rows = [
    {"check": "Both orders as separate votes instead of merged", "result": f"Spearman {lautils.rank_correlation(ratings[1]['rating'], separate['rating']):.2f} with the main ranking"},
    {
        "check": "Resampling single votes instead of questions",
        "result": f"intervals {1 - (by_vote['ci_high'] - by_vote['ci_low']).mean() / (ratings[1]['ci_high'] - ratings[1]['ci_low']).mean():.0%} narrower, which would overstate the precision",
    },
    {"check": "Two random halves of the questions, 16 settings", "result": f"mean Spearman {halves_all['spearman'].mean():.2f} (min {halves_all['spearman'].min():.2f})"},
    {"check": "Two random halves of the questions, 13 coherent settings", "result": f"mean Spearman {halves_coherent['spearman'].mean():.2f} (min {halves_coherent['spearman'].min():.2f})"},
]
for turn in judged_turns:
    turn_votes = main_votes(merged, turn)
    kept = turn_votes[~turn_votes["question_id"].isin(WRONG_REFERENCES)]
    with_all = lautils.fit_bradley_terry(turn_votes)
    without = lautils.fit_bradley_terry(kept)
    rows.append(
        {
            "check": f"Without the 4 questions with a wrong reference answer, turn {turn}",
            "result": f"Spearman {lautils.rank_correlation(with_all, without):.2f}; largest rating change {(with_all - without).abs().max():.0f} points; {len(turn_votes) - len(kept)} votes dropped",
        }
    )
show(pd.DataFrame(rows), "Table 9. Robustness checks (turn 1 unless stated)")

# %% [markdown]
# **What this shows**
#
# - **Merging the orders does not drive the ranking:** ratings from the two
#   orders as separate votes rank the settings almost the same way.
# - **Resampling questions matters.** Treating votes as independent would
#   make the intervals about 15% narrower than they should be.
# - **The coarse ranking is stable; the order at the top is not.** Across
#   random halves of the questions, the full ranking correlates at about 0.76,
#   mostly because the collapsed settings stay at the bottom. Among the 13
#   settings that do not collapse, the correlation drops to about 0.5.
# - **The wrong MT-Bench reference answers do not matter here:** dropping
#   those 4 questions changes no rating by more than about 15 points.

# %% [markdown]
# ## 9. Discussion and limitations
#
# **What we found.** For Llama 3.2 3B on MT-Bench, judged by Qwen2.5 7B:
#
# 1. **The choice of truncation rule matters far more than the temperature.**
#    - Without truncation the model is usable up to temperature 1.0 and
#      collapses at 1.4.
#    - Top-p 0.9 degrades steadily with temperature.
#    - Min-p 0.1 shows no measurable cost up to 2.2, on either turn, on both
#      open-ended and closed-ended questions, both in simple text measures and
#      in the judge's ratings.
#    - The difference between the top-p and min-p slopes is significant on
#      both turns (p < 0.01 after correction).
# 2. **Among the 13 settings that do not collapse, the judge cannot tell the
#    settings apart with this budget.** No setting beats greedy decoding, and
#    the order at the top changes with the questions. Resolving 25-point
#    differences would take nearly 4 times our judging budget.
# 3. **A 7B judge is usable for this when its two orders are merged.**
#    - It is reliable on the easy calls (91% consistent) and much less so on
#      the hard ones (48-57% consistent), where merging turns its position
#      bias into ties.
#    - On MT-Bench items it agrees with the experts as often as GPT-4 when it
#      commits to a winner.
#    - On our own close calls, a much stronger judge (Claude Opus 5.5) agrees
#      with its winners 77% of the time but decides twice as many of them.
#      Part of the tie at the top is the small judge's indecision.
#
# **Limitations.**
#
# - **One contestant, one judge.** Both are small and quantized. The pattern
#   may differ for larger models, which are often more robust to high
#   temperature.
# - **8 questions per pair.** This is enough to separate the collapsed and
#   degraded settings, not to rank the coherent ones (Section 7).
# - **One seed per setting.** Only the placebo setting has a second seed.
#   Sampled answers cannot be regenerated exactly (see the reproducibility
#   notebook), so the store is the record.
# - **The 1,024-token cap.** It cuts broken answers short and, rarely,
#   complete ones: 23 of the 552 cut answers are fluent. A cut answer may
#   lose partly for being unfinished.
# - **Calibration is on public data.** Qwen may have seen GPT-4-style
#   MT-Bench judgments in training, so its calibration is an upper bound for
#   new answers. No human has yet voted on our own answers.
# - **Some MT-Bench reference answers are wrong.** We found four (questions
#   104, 105, 111 and 128), and there may be more among the 30 questions that
#   use a reference. Dropping the four changes nothing here, but a judge told
#   to trust the reference is misled wherever it is wrong.
# - **The reference judge covers only a sample.** It judged 200 of the 1,040
#   turn-1 items. A hosted model cannot be pinned to a seed and a build, so
#   its verdicts are a record, not something one can regenerate exactly.
# - **The order of sampling steps in Ollama is unverified.** We did not check
#   whether Ollama 0.40.21 applies temperature before or after truncation.
#   The explanation in Section 1 holds either way, but the temperature at
#   which top-p starts to degrade may depend on it.
# - **The p-values come from a bootstrap with 2,000 replicates,** so the
#   smallest raw p-value it can show is about 0.001.
#
# **Next.** Human votes on the closest pairs would help most, because that is
# where the small judge is weakest. More questions per pair,
# or a more decisive judge, would be needed to rank the coherent settings.

# %% [markdown]
# ## 10. Summary
#
# | Question | Answer |
# | --- | --- |
# | What do the settings do to the text? | Without truncation the answers turn into token soup from temperature 1.4 (88-100% cut at 1,024 tokens). Top-p 0.9 degrades slowly (25% cut at 2.2). Min-p 0.1 stays at greedy's level up to 2.2. |
# | Can we trust a 7B judge? | Yes, with both orders merged. It never fails to give a verdict. The first answer wins 59% of decisive verdicts (p < 0.001). It is 91% consistent on easy pairs and 48-57% on close ones. On MT-Bench it agrees with the experts 83% of the time when it picks a winner (GPT-4: 85%, difference not significant). |
# | What does a stronger judge say? | Claude Opus 5.5, on 200 sampled items, agrees with Qwen's winners 87% of the time (77% on close calls), but calls far fewer close calls a tie (31% against 66%, p < 0.001). |
# | How large is noise? | The placebo pair (one setting, two seeds) differs by 0 points (-39 to +34) on 80 questions. |
# | Does temperature hurt? | It depends on truncation. Per +1.0 of temperature: no truncation -255 points, top-p -95, min-p +10 (not significant). The min-p vs top-p difference is 105 points (p < 0.01 after correction), 82 on turn 2. |
# | Which settings are best? | Greedy and 8 sampled settings tie at the top; none is significantly better than greedy. Min-p at 2.2 is at most 11 points worse than greedy (one-sided 95%). |
# | Does turn 2 differ? | Same ranking (Spearman 0.90, 0.67-0.96). The collapsed settings fall further; min-p at 1.8-2.2 lead (not significant). |
# | Does the question type matter? | No. The pattern holds on open-ended and closed-ended questions alike. |
# | Is it a length effect? | No. Between complete answers the longer one wins 53-55% of decisive verdicts (not significant). In pairs with one broken answer the longer one loses 95-96% of the time. |
# | What would a bigger study need? | About 31 questions per pair (nearly 4 times our budget) to resolve 25-point gaps among the coherent settings. |
#
# **References**
#
# - Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*,
#   NeurIPS 2023 Datasets and Benchmarks.
# - Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020
#   (top-p sampling).
# - Nguyen et al., *Min P Sampling: Balancing Creativity and Coherence at High
#   Temperature*, arXiv:2407.01082, 2024.
# - Holm, *A Simple Sequentially Rejective Multiple Test Procedure*,
#   Scandinavian Journal of Statistics 6(2), 1979.
