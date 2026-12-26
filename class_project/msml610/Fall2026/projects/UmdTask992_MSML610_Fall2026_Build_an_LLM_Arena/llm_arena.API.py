# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.0
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # LLM Arena: a tour of `llm_arena_utils`
#
# In this notebook I walk through the code behind our LLM Arena. The arena ranks
# contestants from blind pairwise votes and lets us check how far an LLM judge
# agrees with human voters. In Phase A the contestants are the six models in
# MT-Bench; in Phase B they will be one open-weight model run at several decoding
# settings.
#
# The notebook follows the code in `llm_arena_utils.py`, section by section:
#
# 1. Setup
# 2. From MT-Bench judgments to an answer bank and a vote log
# 3. Bradley–Terry ratings with bootstrap confidence intervals
# 4. Collecting human votes
# 5. Tools for the study: agreement, ranking stability, ratings per group
# 6. What comes next
#
# The figure shows how the pieces fit together. Solid boxes are done; dashed
# boxes come in the next iterations.
#
# ![Architecture of the LLM Arena](figures/architecture.svg)
#
# All the logic lives in `llm_arena_utils.py` and this notebook only calls it, so
# the end-to-end study in `llm_arena.example.ipynb` reuses exactly the same
# functions.

# %% [markdown]
# ## 1. Setup
#
# The Docker image has pandas but no parquet reader, so I install a pinned
# `pyarrow` here. GP's dependency guide recommends this for a single extra
# package instead of changing `requirements.txt` or the Dockerfile.

# %%
# %pip install --quiet --root-user-action=ignore pyarrow==23.0.1

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import os

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils

_LOG = logging.getLogger(__name__)
lautils.init_loggers(_LOG)

# The data is cached next to this notebook and ignored by git.
DATA_DIR = "data"

# %% [markdown]
# ## 2. From MT-Bench judgments to an answer bank and a vote log
#
# ![From the MT-Bench files to the answer bank and the vote log](figures/data_flow.svg)
#
# MT-Bench (Zheng et al., 2023) has 80 questions in 8 categories, each answered
# by 6 models over two turns. Experts compared pairs of answers (3,355 votes),
# and GPT-4 judged pairs of answers as well (2,400 votes). I turn both into two
# tables:
#
# - **Answer bank**: one row per answer, keyed by question, turn and contestant.
#   The voting widget will sample blind pairs from it, and in Phase B we will fill
#   it with one model's answers at several decoding settings.
# - **Vote log**: one row per vote, whoever cast it. Every analysis reads only
#   this table, so new votes from our widget or from a Phase B judge plug straight
#   in.
#
# | Column | Meaning |
# |---|---|
# | `contestant_a`, `contestant_b` | the pair, stored in alphabetical order so A-vs-B and B-vs-A count as one pair |
# | `winner` | `a`, `b` or `tie` |
# | `judge_type`, `judge_id` | `human` with the annotator id, or `llm` with `gpt4_pair` |
# | `shown_first` | which answer the judge saw first; MT-Bench does not record it, our widget and the Phase B judge will |
# | `answer_a`, `answer_b`, `words_a`, `words_b` | the two answers and their length in words, for the length-bias analysis |
#
# I pin the dataset to its latest commit, so anyone rerunning this notebook gets
# the same votes.

# %%
raw = lautils.load_mt_bench(DATA_DIR)
{split: len(df) for split, df in raw.items()}

# %%
raw["human"][["question_id", "model_a", "model_b", "winner", "judge", "turn"]].head()

# %% [markdown]
# I first build the answer bank. Each MT-Bench row holds the full two-turn
# conversation of both models, so the same answer appears in many rows; I keep
# one copy per question, turn and contestant.

# %%
bank = lautils.build_answer_bank(raw)
print(
    f"{len(bank)} answers: {bank['question_id'].nunique()} questions, "
    f"{bank['contestant'].nunique()} contestants, turns {sorted(bank['turn'].unique().tolist())}"
)
bank.head(3)

# %% [markdown]
# Then the vote log. `build_vote_log()` sends every row through `make_vote()`,
# the same function the voting widget will use, and `check_vote_log()` stops
# the notebook if a row breaks the format.

# %%
votes = lautils.build_vote_log(raw)
votes.drop(columns=["answer_a", "answer_b"]).head()

# %%
lautils.summarize_votes(votes)

# %% [markdown]
# Each pair needs enough votes for its ratings to mean anything, so I check how
# the turn-1 votes are spread over the 15 pairs, for humans and for GPT-4.

# %%
lautils.plot_pair_counts(votes[votes["turn"] == 1])
plt.show()

# %% [markdown]
# ## 3. Bradley–Terry ratings with bootstrap confidence intervals
#
# ![How ratings and their intervals are computed](figures/bt_flow.svg)
#
# The Bradley–Terry model gives each contestant a strength $p_i$ such that
#
# $$P(i \text{ beats } j) = \frac{p_i}{p_i + p_j}.$$
#
# I fit it with the minorization–maximization (MM) algorithm of Hunter (2004),
# which repeats
#
# $$p_i \leftarrow \frac{W_i}{\sum_{j \ne i} N_{ij} / (p_i + p_j)}$$
#
# until the strengths stop moving. $W_i$ is the number of wins of $i$, with a tie
# counted as half a win for each side, and $N_{ij}$ is the number of games
# between $i$ and $j$. After each update I rescale the strengths to a geometric
# mean of 1. I also add one virtual tied game to every pair (`prior=1`), which
# keeps ratings finite when a contestant never wins in a small sample; that
# matters for the vote-budget study, and on thousands of votes its effect is
# negligible.
#
# I report ratings on the Elo scale, $1000 + 400 \log_{10} p_i$, so a 100-point
# gap means the stronger contestant wins about 64% of the time. I wrote the fit in
# numpy instead of adding a library, because it is short and I want to be able
# to defend every step of it.

# %% [markdown]
# ### 3.1 Checking the fit on simulated votes
#
# Before trusting the fit on real votes, I check that it recovers ratings I chose
# myself. `simulate_votes()` draws random pairs and decides each vote with the
# Bradley–Terry probability of the true ratings. With 5,000 votes the fitted
# ratings should land within about 15 points of the truth; the small gaps come
# from sampling noise and from the prior, which pulls ratings slightly together.

# %%
true_ratings = pd.Series({"A": 1150.0, "B": 1050.0, "C": 1000.0, "D": 950.0, "E": 850.0})
simulated = lautils.simulate_votes(true_ratings, 5000, seed=0)
fitted = lautils.fit_bradley_terry(simulated)
pd.DataFrame(
    {
        "true": true_ratings - true_ratings.mean(),
        "fitted": fitted - fitted.mean(),
    }
).round(1)

# %% [markdown]
# ### 3.2 Human ratings on MT-Bench
#
# I use turn 1 as the main analysis, because the second turn depends on each
# model's own first answer; turn 2 serves as a robustness check. The heatmap
# shows the raw material of the fit: how often each model beat each other one.
#
# In this tour I use all MT-Bench human votes, which come from domain experts and
# from the paper's authors. In the study notebooks I follow the MT-Bench paper and
# use the experts' votes alone as the human reference, keeping the authors'
# votes apart.

# %%
turn1 = votes[votes["turn"] == 1]
human = turn1[turn1["judge_type"] == "human"]
gpt4 = turn1[turn1["judge_type"] == "llm"]
lautils.plot_win_rates(human, title="Human judges, turn 1: observed win rates")
plt.show()

# %% [markdown]
# What I take from the win rates:
#
# - GPT-4 beats every other model. Its closest rivals, Claude-v1 and
#   GPT-3.5-Turbo, still lose to it about 6 times out of 10.
# - Claude-v1 against GPT-3.5-Turbo is close to a coin flip (48% to 52%).
# - LLaMA-13B, the only base model among the six (the others are instruction
#   tuned or chat models), wins only 10% to 16% of its games against the four
#   strongest models.
# - The head-to-head results are consistent with one ordering: GPT-4 beats
#   everyone, GPT-3.5-Turbo beats everyone but GPT-4, and so on down to
#   LLaMA-13B. There are no rock-paper-scissors cycles, which is what the
#   Bradley–Terry model assumes, so a single rating per model is a fair summary
#   here.

# %%
human_table = lautils.bootstrap_ratings(human, n_boot=1000, seed=0)
human_table

# %% [markdown]
# Besides the 95% interval of each rating, the table gives the range of ranks
# a model takes across the bootstrap replicates (`rank_best` to `rank_worst`)
# and `top1_share`, the fraction of replicates in which it comes first. These two
# columns are what the vote-budget study will track as votes are added.
#
# On the human votes, GPT-4's interval does not overlap any other model's, so
# it comes first in essentially every replicate. Claude-v1 and GPT-3.5-Turbo are
# rated within a few points of each other and their intervals overlap almost
# completely: about 1,700 human votes are not enough to order them. Bradley–Terry
# even puts Claude-v1 a few points ahead although GPT-3.5-Turbo won their direct
# meetings 52% to 48%, because the fit pools every game, including both models'
# results against the other four.

# %% [markdown]
# ### 3.3 A first look at human vs. GPT-4 rankings
#
# Fitting the same model to GPT-4's votes gives a second leaderboard. Contestants
# are ordered by the human ranking, so a disagreement shows up as intervals that
# cross.

# %%
gpt4_table = lautils.bootstrap_ratings(gpt4, n_boot=1000, seed=0)
lautils.plot_rating_comparison(
    {"Human judges": human_table, "GPT-4 judge": gpt4_table},
    title="MT-Bench turn 1: human vs. GPT-4 judge",
)
plt.show()

# %% [markdown]
# What I take from the comparison:
#
# - **Same order.** Human judges and GPT-4 rank the six models identically:
#   GPT-4, Claude-v1, GPT-3.5-Turbo, Vicuna-13B, Alpaca-13B, LLaMA-13B.
# - **One real disagreement.** The human judges cannot separate Claude-v1 from
#   GPT-3.5-Turbo, while GPT-4 rates Claude-v1 clearly higher, with intervals
#   that do not overlap.
# - **A wider scale.** GPT-4's ratings span about 570 points from first to last,
#   against about 400 for the human judges. Two explanations are plausible: a
#   judge that calls fewer ties produces more one-sided results, which stretches
#   the scale, and GPT-4 judged every pair on every question while the human
#   judges covered a subset. The tie shares in the summary table of Section 2 are
#   the first thing to check.
# - **GPT-4 rates itself higher than the human judges do**, by about 95 points.
#   Part of this is the wider scale. Whether any of it is self-preference cannot
#   be read off two separate fits, because each fit is centred on its own
#   average, so only the gaps between models are comparable, not the absolute
#   numbers.
#
# These leaderboard-level differences motivate the judge audit, which matches
# individual votes (same question, same pair, same turn) to measure agreement,
# ties, length preference and self-preference directly. Section 5 introduces the
# tools; the study itself is in `llm_arena.example.ipynb`.

# %% [markdown]
# ## 4. Collecting human votes
#
# ![How the voting widget collects a vote](figures/voting_flow.svg)
#
# GP's spec makes the blind voting interface the first deliverable of the arena,
# and human evaluation is the point of the project, so we collect our own votes
# on top of the MT-Bench ones. I split this into two parts:
#
# - `ArenaSession` holds the logic. It lists every (question, pair) this voter
#   has not voted on yet, picks one at random, puts the two answers in random
#   left/right order, and appends each vote to a CSV file through `make_vote()`.
#   The left answer is recorded as shown first, which MT-Bench never recorded and
#   which we need to measure position bias.
# - `VotingWidget` is a thin ipywidgets panel on top: the prompt, the two answers
#   side by side, and buttons for "A is better", "Tie", "B is better" and "Skip".
#
# Keeping the logic out of the panel means the Gradio app we plan for Phase B can
# reuse the session as it is.
#
# A design choice I want to flag: after a vote, the panel shows nothing by
# default. If voters saw the model names, or how the experts and GPT-4 voted,
# they could start leaning toward those answers during a session, which would
# inflate exactly the human–judge agreement we want to measure. Revealing is an
# option for demos only.

# %% [markdown]
# Here I drive a session from code to show what it stores. The votes go to a
# scratch file in `data/`, which git ignores; real votes go to
# `votes/arena_votes.csv` from the example notebook.

# %%
demo_path = f"{DATA_DIR}/demo_votes.csv"
if os.path.exists(demo_path):
    os.remove(demo_path)
session = lautils.ArenaSession(bank, demo_path, voter="demo", seed=0)
print(f"{session.n_left} blind pairs available for turn 1")
pair = session.next_pair()
{key: pair[key] for key in ("question_id", "category", "left", "right")}

# %%
session.record("left")
lautils.load_arena_votes(demo_path).drop(columns=["answer_a", "answer_b"])

# %% [markdown]
# The stored row follows the vote log format: the pair is in alphabetical order,
# `winner` is flipped if the left answer was the second contestant, and
# `shown_first` says which one sat on the left. Below is the panel itself, in
# demo mode, so it reveals the models and the MT-Bench verdicts after each vote.
# The panel only responds to clicks in a live notebook.

# %%
panel = lautils.VotingWidget(session, reveal=True, reference=votes)
display(panel.box)

# %% [markdown]
# ## 5. Tools for the study
#
# The study asks three questions: how many votes a stable ranking needs (Q1),
# whether an LLM judge votes like humans (Q2), and whether the winner changes
# with the kind of prompt (Q3). This section shows the functions behind each
# question on small inputs; `llm_arena.example.ipynb` runs them on the full data
# and `llm_arena.results.ipynb` collects the findings.

# %% [markdown]
# ### 5.1 Pairing votes and measuring agreement
#
# ![How the judge audit pairs votes](figures/agreement_flow.svg)
#
# `get_judge_group()` separates the experts, the paper's authors and GPT-4.
# `match_votes()` pairs every expert vote with GPT-4's vote on the same item
# (question, turn and pair), or every two expert votes on the same item, which is
# how the MT-Bench authors count in their `compute_agreement.py`.
# `get_agreement()` counts agreeing pairs with ties (a tie only agrees with a tie)
# or without them.

# %%
lautils.get_judge_group(votes).value_counts()

# %%
experts = lautils.select_group(votes, "expert")
gpt4_votes = lautils.select_group(votes, "gpt4_pair")
judge_pairs = lautils.match_votes(experts, gpt4_votes)
judge_pairs.head(3)

# %%
turn1_pairs = judge_pairs[judge_pairs["turn"] == 1]
for ties in (True, False):
    agree, total = lautils.get_agreement(turn1_pairs, ties=ties)
    print(f"ties={ties}: {agree} of {total} vote pairs agree ({agree / total:.0%})")

# %% [markdown]
# Because I count the same way as the authors, I can check my numbers against
# Table 5 of their paper, cell by cell. Matching counts mean the loader, the
# expert filter and the pairing all behave like theirs.

# %%
agreement = lautils.agreement_table(
    {
        "GPT-4 judge vs. experts": judge_pairs,
        "Experts vs. experts": lautils.match_votes(experts),
    },
    n_boot=500,
)
lautils.compare_with_paper(agreement)

# %% [markdown]
# ### 5.2 Measuring ranking stability
#
# ![Three ways to study the vote budget](figures/budget_flow.svg)
#
# To try the stability tools I use simulated votes from four contestants whose
# ratings I chose, with a 20% tie rate. `get_settled_pairs()` finds the pairs the
# full data orders reliably; `subsample_stability()` checks how often smaller
# random samples get those pairs right; `replay_pairing()` compares ways of
# choosing which pair to show next.

# %%
true_ratings = pd.Series({"A": 1150.0, "B": 1050.0, "C": 1000.0, "D": 900.0})
sim_votes = lautils.simulate_votes(true_ratings, 1500, seed=1, tie_prob=0.2)
settled = lautils.get_settled_pairs(sim_votes, n_boot=300)
settled

# %%
stability = lautils.subsample_stability(sim_votes, [50, 100, 200, 400, 800], n_rep=100, settled=settled)
lautils.plot_stability(stability, title="Simulated votes: stability against the number of votes")
plt.show()

# %%
replay = lautils.replay_pairing(sim_votes, max_votes=400, n_runs=20, settled=settled)
lautils.plot_replay(replay)
plt.show()

# %% [markdown]
# For planning, `votes_per_pair_needed()` gives the votes one pair needs before
# its win rate is significantly above 50%, and `simulate_vote_budget()` does the
# same for a whole arena of contestants a fixed gap apart.

# %%
gaps = [25, 50, 100, 200]
pd.DataFrame(
    {
        "gap (Elo points)": gaps,
        "win probability": [round(lautils.predict_win_prob(g, 0), 3) for g in gaps],
        "votes per pair": [round(lautils.votes_per_pair_needed(g)) for g in gaps],
    }
)

# %% [markdown]
# ### 5.3 Ratings per group
#
# ![Ratings per question category](figures/group_flow.svg)
#
# `ratings_by_group()` fits and bootstraps the ratings separately for each value
# of a column, here the MT-Bench category of the question, and
# `plot_group_ratings()` shows them side by side with each model's rank.

# %%
gpt4_turn1 = gpt4_votes[gpt4_votes["turn"] == 1]
by_category = lautils.ratings_by_group(gpt4_turn1, "category", n_boot=100)
lautils.plot_group_ratings(by_category, title="GPT-4 judge, turn 1: ratings per category")
plt.show()

# %% [markdown]
# ### 5.4 The whole study in one call
#
# `run_study()` runs every analysis on the MT-Bench vote log (plus our own votes,
# if any) and `format_summary()` turns the key numbers into plain-text bullets.
# The results notebook uses these two functions.

# %% [markdown]
# ## 6. What comes next
#
# - **Gradio app**: the same `ArenaSession` behind a web page, so voters do not
#   need to run the repository.
# - **Phase B**: answers from one open-weight model at several decoding settings,
#   added to the same answer bank and judged by an LLM judge in both orders, so
#   every analysis above runs on them unchanged.
#
# ## References
#
# - L. Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*,
#   NeurIPS 2023 Datasets and Benchmarks. Data: `lmsys/mt_bench_human_judgments`
#   on Hugging Face (CC BY 4.0).
# - D. R. Hunter, *MM algorithms for generalized Bradley–Terry models*, The Annals
#   of Statistics 32(1), 2004.
# - W.-L. Chiang et al., *Chatbot Arena: An Open Platform for Evaluating LLMs by
#   Human Preference*, ICML 2024.
