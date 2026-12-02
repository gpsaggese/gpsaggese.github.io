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
# # LLM Arena: a tour of `llm_arena_utils`
#
# In this notebook I walk through the code behind our LLM Arena. The arena ranks
# contestants from blind pairwise votes and lets us check how far an LLM judge
# agrees with human voters. In Phase A the contestants are the six models in
# MT-Bench; in Phase B they will be one open-weight model run at several decoding
# settings.
#
# This first iteration of the PR covers the data layer and the rating model:
#
# 1. Setup
# 2. From MT-Bench judgments to an answer bank and a vote log
# 3. Bradley–Terry ratings with bootstrap confidence intervals
# 4. What comes next
#
# The figure shows how the pieces fit together. Solid boxes are in this iteration;
# dashed boxes come in the next ones.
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

import matplotlib.pyplot as plt
import pandas as pd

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
# model's own first answer; turn 2 will serve as a robustness check. The heatmap
# shows the raw material of the fit: how often each model beat each other one.

# %%
turn1 = votes[votes["turn"] == 1]
human = turn1[turn1["judge_type"] == "human"]
gpt4 = turn1[turn1["judge_type"] == "llm"]
lautils.plot_win_rates(human, title="Human experts, turn 1: observed win rates")
plt.show()

# %%
human_table = lautils.bootstrap_ratings(human, n_boot=1000, seed=0)
human_table

# %% [markdown]
# Besides the 95% interval of each rating, the table gives the range of ranks
# a model takes across the bootstrap replicates (`rank_best` to `rank_worst`)
# and `top1_share`, the fraction of replicates in which it comes first. These two
# columns are what the vote-budget study will track as votes are added.

# %% [markdown]
# ### 3.3 A first look at human vs. GPT-4 rankings
#
# Fitting the same model to GPT-4's votes gives a second leaderboard. Contestants
# are ordered by the human ranking, so a disagreement shows up as intervals that
# cross.

# %%
gpt4_table = lautils.bootstrap_ratings(gpt4, n_boot=1000, seed=0)
lautils.plot_rating_comparison(
    {"Human experts": human_table, "GPT-4 judge": gpt4_table},
    title="MT-Bench turn 1: human vs. GPT-4 judge",
)
plt.show()

# %% [markdown]
# This only compares the two final leaderboards. The judge audit in a later
# iteration will match individual votes (same question, same pair) to measure
# agreement and length bias directly.

# %% [markdown]
# ## 4. What comes next
#
# The next iterations of this PR build on the two tables above:
#
# - **Voting widget**: an ipywidgets panel that samples blind pairs from the
#   answer bank, shuffles left and right, and writes votes through `make_vote()`,
#   including which answer was shown first.
# - **Vote budget (Q1)**: how many votes the ranking needs before the top model
#   and the full order stop changing, and how much picking the most uncertain
#   pairs first saves compared with random pairs.
# - **Judge audit (Q2)**: vote-level agreement between GPT-4 and the experts,
#   with and without ties, compared with agreement between experts, plus length
#   bias.
# - **Category flips (Q3)**: whether the ranking changes across the 8 MT-Bench
#   categories.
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

# %%
