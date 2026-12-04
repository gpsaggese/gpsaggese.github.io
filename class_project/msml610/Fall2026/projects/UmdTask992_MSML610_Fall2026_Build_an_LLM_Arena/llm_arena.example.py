# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # LLM Arena: end-to-end study
#
# In this notebook I run our arena from votes to answers. The arena ranks
# contestants from blind pairwise votes; Phase A uses the six models in MT-Bench,
# whose public data has expert votes and GPT-4 votes on the same answer pairs. I
# use it to answer three questions:
#
# 1. **Q1, vote budget**: how many votes does a stable ranking need, and does
#    choosing the most uncertain pairs first reduce that number?
# 2. **Q2, judge vs. humans**: does GPT-4 as a judge vote like the experts, and
#    where does it differ (ties, length, its own answers)?
# 3. **Q3, category flips**: does the winner change from one kind of prompt to
#    another?
#
# The order of the notebook: setup, a voting session with our own panel, the two
# leaderboards, then Q2, Q1 and Q3, robustness checks, and our own votes. Q2 comes
# before Q1 because its replication of the MT-Bench paper also validates the
# data pipeline the other questions rely on.
#
# ![Architecture of the LLM Arena](figures/architecture.svg)
#
# All functions come from `llm_arena_utils.py` and are introduced in
# `llm_arena.API.ipynb`. The findings, with a plain-text summary, are collected in
# `llm_arena.results.ipynb`.

# %%
# %pip install --quiet --root-user-action=ignore pyarrow==23.0.1

# %%
# %load_ext autoreload
# %autoreload 2

import logging
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils

_LOG = logging.getLogger(__name__)
lautils.init_loggers(_LOG)

DATA_DIR = "data"
VOTES_PATH = "votes/arena_votes.csv"
# Settings of the study: bootstrap replicates, random subsets per budget, runs
# per pair-selection strategy and the random seed.
N_BOOT = 1000
N_REP = 200
N_RUNS = 100
SEED = 0

# %%
raw = lautils.load_mt_bench(DATA_DIR)
bank = lautils.build_answer_bank(raw)
votes = lautils.build_vote_log(raw)
votes.assign(group=lautils.get_judge_group(votes)).groupby(["group", "turn"]).size().unstack()

# %% [markdown]
# The human votes come from two groups: domain experts, and the authors of the
# MT-Bench paper. Like the paper, I use the experts as the human reference and
# keep the authors' votes for a robustness check. GPT-4 voted once on every item
# (question, turn and pair of models), so it covers every item the experts saw.

# %%
experts = lautils.select_group(votes, "expert")
gpt4 = lautils.select_group(votes, "gpt4_pair")
authors = lautils.select_group(votes, "author")
experts_t1 = experts[experts["turn"] == 1]
gpt4_t1 = gpt4[gpt4["turn"] == 1]

# %% [markdown]
# ## 1. Voting session
#
# ![How the voting widget collects a vote](figures/voting_flow.svg)
#
# Each of us votes under our own id. The panel shows two anonymous answers to an
# MT-Bench question (turn 1) and stores every vote in `votes/arena_votes.csv`,
# which we commit, so the analyses can be rerun without us. A voter never sees
# the same question and pair twice, also across sessions, and nothing about the
# models is revealed after a vote. "Skip" is there for questions we cannot judge,
# for example code we cannot check.
#
# To vote, set `VOTER` to your id and run the cell.

# %%
VOTER = "amey"
session = lautils.ArenaSession(bank, VOTES_PATH, voter=VOTER)
panel = lautils.VotingWidget(session)
display(panel.box)

# %%
arena = lautils.load_arena_votes(VOTES_PATH)
arena.groupby("judge_id").size().rename("votes")

# %% [markdown]
# ## 2. Two leaderboards: experts and GPT-4
#
# Before comparing votes one by one, I fit a Bradley–Terry ranking to each judge's
# turn-1 votes. The ranking from all expert votes is the reference for the
# vote-budget study in Section 4.

# %%
expert_table = lautils.bootstrap_ratings(experts_t1, n_boot=N_BOOT, seed=SEED)
gpt4_table = lautils.bootstrap_ratings(gpt4_t1, n_boot=N_BOOT, seed=SEED)
expert_table

# %%
lautils.plot_rating_comparison(
    {"Experts": expert_table, "GPT-4 judge": gpt4_table},
    title="MT-Bench turn 1: experts vs. GPT-4 judge",
)
plt.show()

# %%
rho = lautils.rank_correlation(gpt4_table["rating"], expert_table["rating"])
print(f"Expert order: {' > '.join(expert_table.index)}")
print(f"GPT-4 order:  {' > '.join(gpt4_table.index)}")
print(f"Spearman rank correlation between the two leaderboards: {rho:.2f}")
print(
    f"Rating spread, first to last: experts {expert_table['rating'].max() - expert_table['rating'].min():.0f} "
    f"points, GPT-4 {gpt4_table['rating'].max() - gpt4_table['rating'].min():.0f} points"
)

# %% [markdown]
# Two leaderboards can have the same order and still disagree on many individual
# votes, and a judge can spread ratings wider simply by calling fewer ties. The
# rest of the study looks at the votes themselves.

# %% [markdown]
# ## 3. Q2: Does GPT-4 vote like the experts?
#
# ![How the judge audit pairs votes](figures/agreement_flow.svg)
#
# I pair every expert vote with GPT-4's vote on the same item, and every two
# expert votes on the same item. Agreement is the share of pairs that pick the
# same winner. I report it in the paper's two setups: with ties, where a tie only
# agrees with a tie and chance is 33%, and without ties, where pairs containing a
# tie are dropped and chance is 50%. The intervals resample whole questions,
# because votes on the same question are not independent.

# %% [markdown]
# ### 3.1 Checking our counting against the paper
#
# The MT-Bench authors report agreement and the number of vote pairs for each
# setup and turn (Table 5 of their paper). If my loader, the expert filter and the
# pairing work like theirs, the counts must match exactly.

# %%
judge_pairs = lautils.match_votes(experts, gpt4)
expert_pairs = lautils.match_votes(experts)
agreement = lautils.agreement_table(
    {"GPT-4 judge vs. experts": judge_pairs, "Experts vs. experts": expert_pairs},
    n_boot=N_BOOT,
    seed=SEED,
)
paper_check = lautils.compare_with_paper(agreement)
paper_check

# %%
print(
    f"Vote-pair counts identical to the paper in {paper_check['same_count'].sum()} of {len(paper_check)} cells; "
    f"agreement rates equal to the paper's rounding in {paper_check['same_rate'].sum()} of {len(paper_check)}."
)

# %% [markdown]
# ### 3.2 Agreement with intervals
#
# The question is not whether GPT-4 agrees with the experts perfectly, but
# whether it agrees with them about as often as two experts agree with each
# other. That is the ceiling a judge can reasonably reach.

# %%
lautils.plot_agreement(agreement, turn=1)
plt.show()

# %%
cells = agreement.set_index(["comparison", "turn", "ties"])
for ties in ("with ties", "without ties"):
    g = cells.loc[("GPT-4 judge vs. experts", 1, ties)]
    x = cells.loc[("Experts vs. experts", 1, ties)]
    print(
        f"Turn 1, {ties}: GPT-4 vs. experts {g['agreement']:.0%} ({g['ci_low']:.0%}-{g['ci_high']:.0%}, "
        f"{int(g['total'])} pairs); experts vs. experts {x['agreement']:.0%} ({x['ci_low']:.0%}-{x['ci_high']:.0%}, "
        f"{int(x['total'])} pairs)."
    )
judge_t1 = judge_pairs[judge_pairs["turn"] == 1]
expert_t1_pairs = expert_pairs[expert_pairs["turn"] == 1]
print(
    f"Cohen's kappa, turn 1 with ties: GPT-4 vs. experts {lautils.cohen_kappa(judge_t1):.2f}, "
    f"experts vs. experts {lautils.cohen_kappa(expert_t1_pairs):.2f}."
)

# %% [markdown]
# Kappa corrects for agreement expected by chance from how often each side says
# A, B or tie; 0 is chance level and 1 is perfect agreement.

# %% [markdown]
# ### 3.3 Ties
#
# A judge that rarely calls ties produces more one-sided results, which stretches
# the rating scale and lowers agreement "with ties" against humans who do call
# them.

# %%
ties = lautils.tie_shares(votes)
ties.pivot(index="group", columns="turn", values="tie_share").round(3)

# %% [markdown]
# ### 3.4 Length
#
# LLM judges are known to favour longer answers. On the same matched items, I
# compare how often the experts and GPT-4 pick the longer answer, as the length
# gap between the two answers grows.

# %%
length = lautils.length_preference_by_ratio({"Experts": (judge_t1, "winner_x"), "GPT-4 judge": (judge_t1, "winner_y")})
lautils.plot_length_preference(length)
plt.show()

# %%
share_e, n_e = lautils.longer_answer_share(judge_t1, winner_column="winner_x")
share_g, n_g = lautils.longer_answer_share(judge_t1, winner_column="winner_y")
share_d, n_d = lautils.disagreement_length_share(judge_t1)
print(f"Experts pick the longer answer in {share_e:.0%} of {n_e} decided votes; GPT-4 in {share_g:.0%} of {n_g}.")
print(f"When the two pick different winners ({n_d} pairs), GPT-4's pick is the longer answer {share_d:.0%} of the time.")

# %% [markdown]
# Preferring the longer answer is not a bias by itself, since longer answers are
# often better. The informative number is the last one: when GPT-4 and an expert
# disagree, exactly one of them picked the longer answer, so a share well above
# 50% means length is what pulls GPT-4 away from the experts.

# %% [markdown]
# ### 3.5 Self-preference
#
# On the same matched items, I compare each model's win rate under GPT-4 and under
# the experts. If GPT-4 favours its own answers, gpt-4 should gain more than the
# other strong models do.

# %%
shift = lautils.win_rate_shift(judge_t1)
lautils.plot_win_rate_shift(shift)
plt.show()

# %%
own = shift.loc["gpt-4", "shift"]
others = shift.drop(index="gpt-4")["shift"]
print(
    f"gpt-4's win rate is {abs(own) * 100:.1f} points {'higher' if own >= 0 else 'lower'} under the GPT-4 judge; "
    f"the other models range from {others.min() * 100:+.1f} to {others.max() * 100:+.1f} points."
)

# %% [markdown]
# Because both judges see the same items, a difference here comes from the
# judges. A judge that is more decisive raises the win rates of all strong models
# and lowers those of weak ones, so gpt-4's change should be read against the
# change for the other strong models, not against zero.

# %% [markdown]
# ### 3.6 Agreement by category
#
# Some categories have answers that can be checked (math, coding, reasoning),
# others are open-ended (writing, roleplay). I look at whether agreement, without
# ties, depends on the kind of question.

# %%
by_category = lautils.agreement_by_group(judge_t1, "category", ties=False, n_boot=N_BOOT, seed=SEED)
overall = cells.loc[("GPT-4 judge vs. experts", 1, "without ties"), "agreement"]
lautils.plot_agreement_by_group(by_category, overall=overall, title="GPT-4 vs. experts by category, turn 1, without ties")
plt.show()

# %% [markdown]
# ## 4. Q1: How many votes does a stable ranking need?
#
# ![Three ways to study the vote budget](figures/budget_flow.svg)
#
# I take the ranking from all expert votes on turn 1 as the reference and ask how
# many votes a smaller arena would need to reproduce it. Three methods: random
# subsets of the real votes, a replay of the real votes with different ways of
# choosing the next pair, and a simulation of contestants closer together than
# the MT-Bench models, which is what Phase B will face.

# %% [markdown]
# ### 4.1 Which pairs does the full data settle?
#
# A pair is settled when the full data puts it in the same order in at least 95%
# of bootstrap replicates. A pair that the full data cannot order is a
# statistical tie, so I do not ask smaller samples to order it.

# %%
settled = lautils.get_settled_pairs(experts_t1, n_boot=N_BOOT, seed=SEED)
settled

# %%
unsettled = settled.loc[~settled["settled"]]
print(f"{settled['settled'].sum()} of {len(settled)} pairs are settled by {len(experts_t1)} expert votes.")
for row in unsettled.itertuples():
    print(f"Not settled: {row.stronger} vs. {row.weaker}, {row.gap:.0f} points apart, ahead in {row.share:.0%} of replicates.")

# %% [markdown]
# ### 4.2 Random subsets of the votes

# %%
stability = lautils.subsample_stability(
    experts_t1, [50, 100, 150, 200, 300, 400, 600, 800, 1000, 1200], n_rep=N_REP, seed=SEED, settled=settled
)
lautils.plot_stability(stability, title="Random subsets of the expert votes (turn 1)")
plt.show()

# %%
def votes_needed(table: pd.DataFrame, metric: str, level: float, by: Optional[str] = None) -> Dict[object, str]:
    """
    Return the smallest number of votes at which a metric reaches a level, as text per curve.
    """
    found = lautils.first_budget_reaching(table, metric, level, by=by)
    cap = int(table["votes"].max())
    return {k: (str(v) if v is not None else f"more than {cap}") for k, v in found.items()}


print(f"Same first place in 95% of subsets from {votes_needed(stability, 'top1', 0.95)['all']} votes.")
print(f"95% of settled pairs right on average from {votes_needed(stability, 'settled_accuracy', 0.95)['all']} votes.")
print(f"Every settled pair right in 90% of subsets from {votes_needed(stability, 'all_settled', 0.90)['all']} votes.")

# %% [markdown]
# ### 4.3 Choosing which pair to show next
#
# An arena decides which pair each voter sees. I replay the real expert votes in
# three orders: random, always the pair whose order is least certain, and the
# least certain pair with 20% random picks mixed in. "Least certain" is the
# smallest z = |logit gap| · sqrt(n · p · (1 − p)), the strength of the evidence
# that the pair is ordered as the current fit says.

# %%
replay = lautils.replay_pairing(experts_t1, n_runs=N_RUNS, seed=SEED, settled=settled)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
lautils.plot_replay(replay, metric="settled_accuracy", ax=axes[0])
lautils.plot_replay(replay, metric="top1", ax=axes[1])
plt.show()

# %%
for strategy, votes_at in votes_needed(replay, "settled_accuracy", 0.95, by="strategy").items():
    print(f"{strategy}: 95% of settled pairs right from {votes_at} votes")

# %% [markdown]
# The pure "least certain" rule has a known weakness: a pair that is a real tie
# never becomes certain, so the rule keeps feeding it votes. The mixed rule
# guards against that, which matters for Phase B, where some decoding settings
# may be practically equal.

# %% [markdown]
# ### 4.4 Closer contestants: planning the human votes for Phase B
#
# Decoding settings of one model will be much closer to each other than the
# MT-Bench models. I simulate arenas of five contestants spaced 25, 50 and 100
# Elo points apart, with ties at the experts' rate, and count the random-pair
# votes until the full order is right in 90% of arenas.

# %%
expert_tie_share = float((experts_t1["winner"] == "tie").mean())
gap_budget = lautils.simulate_vote_budget(
    (25, 50, 100),
    (100, 200, 500, 1000, 2000, 5000, 10000, 20000),
    n_rep=N_REP,
    tie_prob=expert_tie_share,
    seed=SEED,
)
lautils.plot_budget_by_gap(gap_budget)
plt.show()

# %%
reached = votes_needed(gap_budget, "all_adjacent", 0.90, by="gap")
pd.DataFrame(
    {
        "gap (Elo points)": [25, 50, 100],
        "win probability": [round(lautils.predict_win_prob(g, 0), 3) for g in (25, 50, 100)],
        "votes for one pair": [round(lautils.votes_per_pair_needed(g)) for g in (25, 50, 100)],
        "votes for the whole order (simulated)": [reached[g] for g in (25, 50, 100)],
    }
)

# %% [markdown]
# Ranking close contestants with human votes alone quickly becomes expensive.
# Measuring how well a judge agrees with humans is much cheaper, because it only
# needs enough human votes to estimate one rate:

# %%
audit = lautils.audit_sample_size(judge_t1, n_boot=N_BOOT, seed=SEED)
audit

# %% [markdown]
# The design effect is above 1 when votes on the same question are correlated;
# it inflates the binomial sample size accordingly.

# %% [markdown]
# ## 5. Q3: Does the winner change by category?
#
# ![Ratings per question category](figures/group_flow.svg)

# %%
category_experts = lautils.ratings_by_group(experts_t1, "category", n_boot=N_BOOT // 3, seed=SEED)
category_gpt4 = lautils.ratings_by_group(gpt4_t1, "category", n_boot=N_BOOT // 3, seed=SEED)
fig, axes = plt.subplots(1, 2, figsize=(18, 5))
lautils.plot_group_ratings(category_experts, title="Experts, turn 1", ax=axes[0])
lautils.plot_group_ratings(category_gpt4, title="GPT-4 judge, turn 1", ax=axes[1])
plt.tight_layout()
plt.show()

# %%
leaders = lautils.top_by_group(category_experts).merge(
    lautils.top_by_group(category_gpt4), on="category", suffixes=("_experts", "_gpt4")
)
leaders.round(3)

# %%
overall_leader = expert_table.index[0]
flips = leaders[leaders["leader_experts"] != overall_leader]
open_top = leaders[leaders["top1_share_experts"] < 0.95]
print(f"The overall leader ({overall_leader}) leads {len(leaders) - len(flips)} of {len(leaders)} categories for the experts.")
for row in flips.itertuples():
    print(f"Different leader in {row.category}: {row.leader_experts} (first in {row.top1_share_experts:.0%} of replicates).")
print(f"First place is settled (top-1 share >= 95%) in {len(leaders) - len(open_top)} of {len(leaders)} categories.")

# %% [markdown]
# With about 170 expert votes per category, a different leader in one category
# only counts as a flip if it holds first place in most bootstrap replicates;
# otherwise it is within the noise.

# %% [markdown]
# ## 6. Robustness
#
# Two checks of the main ranking: the second turn, where each model continues its
# own conversation, and adding the paper authors' votes to the experts'.

# %%
experts_t2 = experts[experts["turn"] == 2]
turn2_table = lautils.bootstrap_ratings(experts_t2, n_boot=N_BOOT // 3, seed=SEED)
with_authors = lautils.bootstrap_ratings(
    pd.concat([experts_t1, authors[authors["turn"] == 1]]), n_boot=N_BOOT // 3, seed=SEED
)
print(f"Turn 2 order: {' > '.join(turn2_table.index)}")
print(f"Spearman, turn 2 vs. turn 1: {lautils.rank_correlation(turn2_table['rating'], expert_table['rating']):.2f}")
print(f"Spearman, experts and authors vs. experts only: {lautils.rank_correlation(with_authors['rating'], expert_table['rating']):.2f}")
g2 = cells.loc[("GPT-4 judge vs. experts", 2, "with ties")]
print(f"Turn 2 agreement, GPT-4 vs. experts with ties: {g2['agreement']:.0%} ({int(g2['total'])} pairs)")

# %% [markdown]
# ## 7. Our own votes
#
# The votes we collect with the panel go through the same functions. With a few
# hundred votes this is a pilot, not a result: it tells us whether non-expert
# voters agree with the experts about as often as GPT-4 does.

# %%
arena = lautils.load_arena_votes(VOTES_PATH)
if len(arena):
    arena_t1 = arena[arena["turn"] == 1]
    arena_agreement = lautils.agreement_table(
        {
            "Our voters vs. experts": lautils.match_votes(arena_t1, experts_t1),
            "Our voters vs. GPT-4 judge": lautils.match_votes(arena_t1, gpt4_t1),
        },
        n_boot=N_BOOT,
        seed=SEED,
    )
    display(arena_agreement)
else:
    print("No votes collected yet; run the voting session in Section 1 first.")

# %% [markdown]
# ## 8. Summary
#
# `run_study()` repeats the analyses above in one call and `format_summary()`
# writes the key numbers as plain text; the results notebook presents them.

# %%
study = lautils.run_study(votes, arena_votes=arena, n_boot=N_BOOT, n_rep=N_REP, n_runs=N_RUNS, seed=SEED)
print(lautils.format_summary(study))
