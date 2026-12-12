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
# # LLM Arena: results by research question
#
# This notebook collects the Phase A results in one place, one section per
# research question. Each section has a figure, a table and a short note in
# plain English saying what the result means.
#
# - **Data:** MT-Bench (80 questions, 6 models). It has expert votes and GPT-4
#   judge votes on the same answer pairs. We use turn 1 unless a section says
#   otherwise.
# - **Method:** every number comes from one call to `lautils.run_study()`. The
#   functions are introduced in `llm_arena.API.ipynb`, and the step-by-step
#   version of the study is in `llm_arena.example.ipynb`.
# - **Brackets** are 95% bootstrap intervals that resample whole questions,
#   because votes on the same question are not independent.
#
# The notes quote the numbers from our run with seed 0. Running the notebook
# again with the same settings gives the same numbers.
#
# | Section | Question |
# | --- | --- |
# | 0 | Is our data pipeline correct? |
# | 1 | What do the two leaderboards look like? |
# | 2 | **Q1.** How many votes does a stable ranking need? |
# | 3 | **Q2.** Does an LLM judge vote like human experts? |
# | 4 | **Q3.** Does the winner change by category? |
# | 5 | Are the results robust? |
# | 6 | What does this mean for Phase B and the human evaluation? |
# | 7 | Our own votes (pilot) |
# | 8 | Summary |

# %%
# %pip install --quiet --root-user-action=ignore pyarrow==23.0.1

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import os
import time

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils

_LOG = logging.getLogger(__name__)
lautils.init_loggers(_LOG)

DATA_DIR = "data"
VOTES_PATH = "votes/arena_votes.csv"
RESULTS_DIR = "results"
# Settings of the study: bootstrap replicates, random subsets per budget, runs
# per pair-selection strategy and the random seed. These are the settings of
# the run the notes quote.
N_BOOT = 1000
N_REP = 200
N_RUNS = 100
SEED = 0

os.makedirs(RESULTS_DIR, exist_ok=True)
pd.set_option("display.precision", 3)


def save(fig: plt.Figure, name: str) -> None:
    """
    Save a figure to the results folder as PNG and show it.
    """
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.show()


# %%
start = time.time()
raw = lautils.load_mt_bench(DATA_DIR)
votes = lautils.build_vote_log(raw)
arena = lautils.load_arena_votes(VOTES_PATH)
study = lautils.run_study(votes, arena_votes=arena, n_boot=N_BOOT, n_rep=N_REP, n_runs=N_RUNS, seed=SEED)
h = study["headline"]
print(f"Study finished in {time.time() - start:.0f} seconds.")

# %%
counts = votes.assign(group=lautils.get_judge_group(votes)).groupby(["group", "turn"]).size().unstack()
counts.columns = [f"turn {t}" for t in counts.columns]
counts

# %%
check = study["paper_check"].rename(
    columns={
        "agreement_paper": "agreement (paper)",
        "agreement_ours": "agreement (ours)",
        "total_paper": "vote pairs (paper)",
        "total_ours": "vote pairs (ours)",
    }
)
check.to_csv(os.path.join(RESULTS_DIR, "paper_check.csv"), index=False)
display(check.round(3))
print(
    f"Vote-pair counts match the paper in {h['paper_counts_match']} of {h['paper_cells']} cells; "
    f"agreement rates match to the paper's rounding in {h['paper_rates_match']} of {h['paper_cells']}."
)

# %% [markdown]
# **What this shows**
#
# - The human votes come from two groups: domain **experts** and the paper's
#   **authors**. Like the paper, we use the experts as the human reference. The
#   authors' votes are only used in a robustness check (Section 5).
# - GPT-4 voted once on every item, so every expert vote has a GPT-4 vote to
#   compare with.
# - **Our numbers match the paper in all 8 cells**, both the number of vote
#   pairs and the agreement rates. So our data loading, the expert filter and
#   the way we pair votes all work exactly like the original authors' code.
#   Every result below builds on this.

# %% [markdown]
# ## 1. What do the two leaderboards look like?
#
# We fit a Bradley–Terry ranking separately to the experts' votes and to
# GPT-4's votes. The ratings are on an Elo-like scale centred at 1000.

# %%
fig, ax = plt.subplots(figsize=(9, 5))
lautils.plot_rating_comparison(
    {"Experts": study["expert_ratings"], "GPT-4 judge": study["gpt4_ratings"]},
    title="MT-Bench turn 1: experts vs. GPT-4 judge",
    ax=ax,
)
save(fig, "leaderboards")

# %%
cols = ["rating", "ci_low", "ci_high", "rank", "top1_share"]
leaderboards = pd.concat(
    {"Experts": study["expert_ratings"][cols], "GPT-4 judge": study["gpt4_ratings"][cols]}, axis=1
)
leaderboards.to_csv(os.path.join(RESULTS_DIR, "leaderboards.csv"))
display(leaderboards)
print(f"Expert order: {' > '.join(h['expert_order'])}")
print(f"GPT-4 order:  {' > '.join(h['gpt4_order'])}")
print(f"Spearman rank correlation between the two leaderboards: {h['same_order']:.2f}")

# %% [markdown]
# **What this shows**
#
# - Both judges put **gpt-4 first** and **llama-13b last**, and they agree on
#   the bottom three.
# - The only difference is that GPT-4 swaps **gpt-3.5-turbo and claude-v1**
#   (ranks 2 and 3). The rank correlation is 0.94.
# - The intervals of these two models overlap a lot. As Section 2 shows, this
#   is the one pair the experts' votes can't separate. So the two leaderboards
#   **agree on every pair that the data can actually order**.

# %% [markdown]
# ## 2. Q1. How many votes does a stable ranking need?
#
# We take the ranking from all 1,343 expert votes on turn 1 as the reference
# and ask how many votes a smaller arena would need to reproduce it. We look at
# it in three ways:
#
# 1. Which pairs does the full data settle?
# 2. How often do random subsets of the votes get the ranking right?
# 3. Does choosing the next pair cleverly (active pairing) need fewer votes?
#
# Then we simulate contestants that are closer together, as decoding settings
# will be in Phase B.

# %% [markdown]
# ### 2.1 Which pairs does the full data settle?
#
# A pair is **settled** when the full data puts it in the same order in at
# least 95% of bootstrap replicates. An unsettled pair is a statistical tie, so
# we don't expect a smaller sample to order it.

# %%
settled = study["settled"].copy()
settled.to_csv(os.path.join(RESULTS_DIR, "settled_pairs.csv"), index=False)
display(settled.round(3))
print(f"{h['settled_pairs']} of {h['all_pairs']} pairs are settled. Not settled: {', '.join(h['unsettled']) or 'none'}.")

# %% [markdown]
# **What this shows:** **14 of the 15 pairs are settled.** The only open pair
# is gpt-3.5-turbo vs. claude-v1. The MT-Bench models are far apart, so most
# pairs are easy to order.

# %% [markdown]
# ### 2.2 Random subsets and active pairing

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
lautils.plot_stability(study["stability"], title="Random subsets of the expert votes (turn 1)", ax=axes[0])
lautils.plot_replay(study["replay"], metric="settled_accuracy", ax=axes[1])
save(fig, "q1_vote_budget")


# %%
def as_text(value, cap: int) -> str:
    """
    Show a vote count, or 'more than cap' when the level was never reached.
    """
    return str(value) if value is not None else f"more than {cap}"


names = {"random": "Random pairs", "uncertain": "Most uncertain pair", "mixed": "Most uncertain pair + 20% random"}
q1_table = pd.DataFrame(
    [
        ("Random subsets", "Same first place in 95% of subsets", as_text(h["votes_top1_95"], h["max_subset"])),
        ("Random subsets", "95% of settled pairs right, on average", as_text(h["votes_settled_95"], h["max_subset"])),
        ("Random subsets", "Every settled pair right in 90% of subsets", as_text(h["votes_all_settled_90"], h["max_subset"])),
    ]
    + [
        (f"Replay: {names.get(k, k)}", "95% of settled pairs right, on average", as_text(v, h["replay_max"]))
        for k, v in h["replay_settled_95"].items()
    ],
    columns=["method", "target", "votes needed"],
)
q1_table.to_csv(os.path.join(RESULTS_DIR, "q1_votes_needed.csv"), index=False)
q1_table

# %% [markdown]
# **What this shows**
#
# - **Left figure, random subsets:** with only **100 votes**, 95% of the
#   settled pairs are already in the right order on average. Getting
#   **every** settled pair right in 90% of subsets takes **300 votes**, and so
#   does a stable first place.
# - **Right figure, choosing the next pair:** if the arena always shows the
#   pair it is least sure about, it reaches 95% with **60 votes instead of
#   90** with random pairs. Mixing in 20% random pairs needs 70. The mixed rule
#   is there because a true tie never becomes "certain", so the pure rule
#   would keep feeding it votes.
# - **Caveat:** the 60 vs. 90 comparison has no interval yet, so treat it as a
#   sign rather than a settled result.
# - **In short:** for contestants as different as the MT-Bench models, a few
#   hundred votes are enough.

# %% [markdown]
# ### 2.3 Closer contestants: what Phase B will face
#
# Decoding settings of one model will be much closer to each other than these
# models. We simulate arenas of five contestants spaced 25, 50 and 100 Elo
# points apart, with ties at the experts' rate, and count random-pair votes
# until the whole order is right in 90% of arenas.

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
lautils.plot_budget_by_gap(study["gap_budget"], ax=ax)
save(fig, "q1_budget_by_gap")

# %%
gaps = (25, 50, 100)
gap_table = pd.DataFrame(
    {
        "gap (Elo points)": gaps,
        "chance the stronger one wins": [round(lautils.predict_win_prob(g, 0), 3) for g in gaps],
        "votes to separate one pair": [round(h["votes_per_pair"][g]) for g in gaps],
        "votes for the whole order (simulated)": [as_text(h["gap_votes_90"][g], h["gap_max"]) for g in gaps],
    }
)
gap_table.to_csv(os.path.join(RESULTS_DIR, "q1_budget_by_gap.csv"), index=False)
gap_table

# %% [markdown]
# **What this shows**
#
# - The cost grows very fast as contestants get closer. At **100 points**
#   apart, about **500 votes** order all five. At **50 points** it takes about
#   **1,000**, and at **25 points** about **5,000**.
# - Separating one pair alone takes about 45 votes at 100 points, 184 at 50
#   points and 741 at 25 points.
# - The vote counts come from a fixed grid (…, 1,000, 2,000, 5,000, …). So
#   "5,000" means the order was not yet right at 2,000 votes but was by 5,000.
# - **For Phase B:** if decoding settings are 25–50 points apart, ranking
#   them from human votes alone would take thousands of votes. That is out of
#   reach for our team, which is why Section 6 proposes that humans audit an
#   LLM judge instead.

# %% [markdown]
# ## 3. Q2. Does an LLM judge vote like human experts?
#
# We pair every expert vote with GPT-4's vote on the same item (same question,
# turn and pair of models). As a ceiling, we also pair two experts who voted
# on the same item. Agreement is the share of pairs that pick the same winner,
# reported two ways:
#
# - **With ties:** a tie only agrees with a tie. Chance level is 33%.
# - **Without ties:** pairs with a tie are dropped. Chance level is 50%.

# %% [markdown]
# ### 3.1 Agreement and length preference

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
lautils.plot_agreement(study["agreement"], turn=1, ax=axes[0])
lautils.plot_length_preference(study["length_by_ratio"], ax=axes[1])
save(fig, "q2_agreement_length")

# %%
agreement = study["agreement"].copy()
agreement["agreement [95% CI]"] = agreement.apply(
    lambda r: f"{r['agreement']:.0%} [{r['ci_low']:.0%}–{r['ci_high']:.0%}]", axis=1
)
agreement_table = agreement.pivot_table(
    index=["comparison", "ties"], columns="turn", values="agreement [95% CI]", aggfunc="first"
)
agreement_table.columns = [f"turn {t}" for t in agreement_table.columns]
pairs_table = agreement.pivot_table(index=["comparison", "ties"], columns="turn", values="total", aggfunc="first")
agreement_table["vote pairs (turn 1)"] = pairs_table[1].astype(int)
agreement_table.to_csv(os.path.join(RESULTS_DIR, "q2_agreement.csv"))
display(agreement_table)

ties = study["ties"].pivot(index="group", columns="turn", values="tie_share")
ties.columns = [f"tie share, turn {t}" for t in ties.columns]
ties.index = [lautils.GROUP_LABELS.get(g, g) for g in ties.index]
display(ties.round(3))
for label, kappa in study["kappa"].items():
    print(f"Cohen's kappa, turn 1, with ties: {label} {kappa:.2f}")

# %% [markdown]
# **What this shows**
#
# - **Left figure, agreement:** GPT-4 agrees with an expert **66% [62–70]** of
#   the time counting ties, and **85% [81–88]** without ties. Two experts
#   agree with each other 63% [58–68] and 81% [76–86] of the time. **So on
#   average, GPT-4 is as good as one more expert.** Cohen's kappa, which
#   corrects for chance, tells the same story: 0.48 for GPT-4 vs. experts,
#   0.43 for experts vs. experts.
# - Turn 2 gives the same agreement (66% with ties), so this is not specific
#   to first answers.
# - **Ties:** GPT-4 calls a tie in 26% of turn-1 votes, the experts in 22%.
# - **Right figure, length:** how often each judge picks the longer answer,
#   split by how much longer it is. On the same items, experts pick the
#   longer answer in **69%** of decided votes and GPT-4 in **76%**. Longer
#   answers are often better, so preferring them is not a bias by itself.
#   Section 3.2 checks whether length explains the disagreements.

# %% [markdown]
# ### 3.2 Where does GPT-4 disagree with the experts?

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
lautils.plot_win_rate_shift(study["win_shift"], ax=axes[0])
overall = h["agreement"][("GPT-4 judge vs. experts", 1, "without ties")][0]
lautils.plot_agreement_by_group(
    study["agreement_by_category"], overall=overall, title="GPT-4 vs. experts by category, without ties", ax=axes[1]
)
save(fig, "q2_self_preference_category")

# %%
shift = study["win_shift"].rename(
    columns={"win_rate_x": "win rate (experts)", "win_rate_y": "win rate (GPT-4 judge)", "shift": "change"}
)
shift.to_csv(os.path.join(RESULTS_DIR, "q2_win_rate_shift.csv"))
display(shift.round(3))
by_category = study["agreement_by_category"][["category", "agreement", "ci_low", "ci_high", "total"]]
by_category.to_csv(os.path.join(RESULTS_DIR, "q2_agreement_by_category.csv"), index=False)
display(by_category.round(3))
share_d, n_d = h["disagreement_longer"]
print(f"When GPT-4 and an expert pick different winners ({n_d} pairs), GPT-4's pick is the longer answer {share_d:.0%} of the time.")

# %% [markdown]
# **What this shows:** GPT-4's disagreements with the experts are not random.
# They lean in three directions:
#
# 1. **Length.** When GPT-4 and an expert pick different winners, GPT-4's
#    pick is the longer answer **72%** of the time (129 pairs). In a
#    disagreement exactly one side picked the longer answer, so 50% would mean
#    no length effect. Length is what pulls GPT-4 away from the experts.
# 2. **Its own model (left figure).** On the same items, GPT-4 gives **gpt-4 a
#    win rate 9.5 points higher** than the experts do. No other model moves by
#    more than 4.9 points. A stricter judge would raise all strong models a
#    little, but gpt-4 gains about twice as much as any other model.
# 3. **Open-ended prompts (right figure).** Agreement without ties is **96% on
#    math** but only **72% on writing**. The judge is reliable when answers can
#    be checked, and much less so when quality is a matter of taste.
#
# **One limitation:** MT-Bench asked GPT-4 twice, once in each answer order,
# and released one combined verdict. So we **can't measure position bias**
# here. That moves to Phase B, where we run the judge ourselves.
#
# **In short:** GPT-4 is as good as an expert on average, but it has
# predictable biases toward length and its own answers, and it is weakest on
# open-ended prompts.

# %% [markdown]
# ## 4. Q3. Does the winner change by category?
#
# We fit a separate ranking for each of the 8 categories. Each cell of the
# heatmap shows a model's rating (colour) and rank (number) in that category.

# %%
fig, axes = plt.subplots(1, 2, figsize=(18, 5))
lautils.plot_group_ratings(study["category_experts"], title="Experts, turn 1", ax=axes[0])
lautils.plot_group_ratings(study["category_gpt4"], title="GPT-4 judge, turn 1", ax=axes[1])
save(fig, "q3_categories")

# %%
leaders = h["category_leaders_experts"].merge(
    h["category_leaders_gpt4"], on="category", suffixes=(" (experts)", " (GPT-4)")
)
leaders.to_csv(os.path.join(RESULTS_DIR, "q3_category_leaders.csv"), index=False)
display(leaders.round(3))
correlation = study["category_correlation"].rename(
    columns={"experts": "Spearman vs. overall (experts)", "gpt4_judge": "Spearman vs. overall (GPT-4)"}
)
correlation.to_csv(os.path.join(RESULTS_DIR, "q3_category_correlation.csv"), index=False)
display(correlation.round(2))

# %% [markdown]
# **What this shows**
#
# - For the experts, the overall winner **gpt-4 leads 6 of the 8
#   categories**.
# - The two exceptions are **coding**, led by gpt-3.5-turbo (first in 92% of
#   replicates), and **writing**, led by claude-v1 (75%).
# - Each category has only about 170 expert votes, so **neither change is
#   settled** (a settled leader needs at least 95%). First place is settled in
#   only 3 of the 8 categories.
# - Each category's ranking correlates **0.77 to 1.00** with the overall
#   ranking for the experts, but **0.93 to 1.00** for GPT-4. GPT-4's rankings
#   change less from category to category than the experts' do. The judge may
#   be smoothing over real differences between kinds of prompts.
# - **In short:** for these models, one overall score is mostly fine, but
#   there are signs that the winner depends on the kind of prompt. We have too
#   few votes per category to be sure.

# %% [markdown]
# ## 5. Are the results robust?
#
# We refit the expert ranking in two other ways and compare it with the main
# turn-1 expert ranking.

# %%
robustness = pd.Series(
    {
        "Experts, turn 2 instead of turn 1": h["robustness"]["turn2_vs_turn1"],
        "Experts plus the paper authors' votes": h["robustness"]["with_authors_vs_experts"],
        "GPT-4 judge instead of experts": h["robustness"]["gpt4_vs_experts"],
    },
    name="Spearman vs. turn-1 expert ranking",
).round(2)
robustness.to_frame()

# %% [markdown]
# **What this shows:** all three correlations are **0.94**. The ranking hardly
# changes when we use second-turn answers or add the authors' votes. The main
# results don't depend on these choices.

# %% [markdown]
# ## 6. What does this mean for Phase B and the human evaluation?
#
# In Phase B the contestants are decoding settings of one model. Section 2.3
# showed that ranking close contestants from human votes alone needs thousands
# of votes. The alternative is to let an LLM judge do the ranking and use human
# votes to **audit** the judge. This table shows how many human votes the audit
# needs to measure judge–human agreement to a given precision.

# %%
audit = study["audit_budget"].rename(
    columns={
        "margin": "margin (±)",
        "agreement": "agreement used",
        "design_effect": "design effect",
        "votes_needed": "human votes needed",
    }
)
audit.to_csv(os.path.join(RESULTS_DIR, "phase_b_audit_budget.csv"), index=False)
audit.round(3)

# %% [markdown]
# **What this shows**
#
# - The formula is n = deff × A(1 − A) × (1.96 / margin)². Here A = 0.66 is
#   the GPT-4–expert agreement we measured (counting ties).
# - The **design effect** (deff = 2.33) corrects for votes on the same
#   question being correlated, which makes each vote worth less than an
#   independent one. Without it, the numbers would be less than half as large
#   and too optimistic.
# - Measuring agreement to within **±10 points needs about 200 human votes**,
#   ±7.5 points about 360, and ±5 points about 800.
# - **Proposal:** about 200–360 human votes to audit the judge is within reach
#   for our team, while ranking the settings directly (thousands of votes) is
#   not.
# - Section 3 says what the audit should focus on. The judge favours longer
#   answers and is weakest on open-ended prompts, and decoding settings change
#   exactly those things. So the audit should report agreement **by category
#   and by answer length**, not only overall.

# %% [markdown]
# ## 7. Our own votes (pilot)
#
# The votes we collect with the voting panel in `llm_arena.example.ipynb` are
# compared with the experts' and GPT-4's votes on the same items.

# %%
if study["arena"] is not None:
    print(f"{study['arena']['votes']} votes from {study['arena']['voters']} voters.")
    display(study["arena"]["agreement"].round(3))
else:
    print("No votes collected yet. Vote in llm_arena.example.ipynb, then rerun this notebook.")

# %% [markdown]
# **What this shows:** this is a pilot to test the voting panel end to end.
# With votes from only two people, the agreement numbers will have wide
# intervals. Read them as a check that the pipeline works, not as a finding.

# %% [markdown]
# ## 8. Summary
#
# The text below is generated from the results, and is also saved to
# `results/summary.txt` for the README and emails.

# %%
summary = lautils.format_summary(study)
with open(os.path.join(RESULTS_DIR, "summary.txt"), "w") as f:
    f.write(summary + "\n")
print(summary)

# %% [markdown]
# **Main takeaways in plain English**
#
# 1. **The pipeline is right.** We reproduce the MT-Bench paper's Table 5
#    exactly.
# 2. **Q1:** for very different models, a few hundred votes give a stable
#    ranking, and active pairing may save about a third of them. For close
#    contestants like decoding settings, it would take thousands.
# 3. **Q2:** GPT-4 agrees with experts as often as experts agree with each
#    other. Its mistakes lean toward longer answers and its own model, and it
#    is least reliable on open-ended prompts.
# 4. **Q3:** one overall score mostly works for the MT-Bench models, but the
#    winner may change in coding and writing. More votes per category are
#    needed to know.
# 5. **Phase B plan:** rank the decoding settings with an LLM judge, and use
#    about 200–360 human votes to audit it, broken down by category and answer
#    length.

# %%

# %%

# %%

# %%

# %%

# %%

# %%

# %%

# %%

# %%

# %%
