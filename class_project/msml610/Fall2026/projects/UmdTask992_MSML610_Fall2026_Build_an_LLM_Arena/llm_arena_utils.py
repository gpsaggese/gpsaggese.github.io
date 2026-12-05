"""
llm_arena_utils.py

Code behind the LLM Arena notebooks.

- Section 1 turns MT-Bench judgments into the two tables everything else reads:
  an answer bank (one row per contestant answer) and a vote log (one row per
  pairwise vote, cast by a human or by an LLM judge).
- Section 2 fits Bradley-Terry ratings to a vote log and bootstraps confidence
  intervals.
- Section 3 collects new human votes: an `ArenaSession` serves blind pairs from
  the answer bank and appends votes to a CSV file, and `VotingWidget` puts an
  ipywidgets panel on top of it.
- Section 4 audits a judge against humans: agreement on the same items (checked
  against the MT-Bench paper), ties, length preference and self-preference.
- Section 5 studies the vote budget: how many votes a stable ranking needs, how
  the choice of pairs changes that, and what close contestants would need.
- Section 6 fits ratings per group, e.g. per question category.
- Section 7 runs the whole study in one call and writes a plain-text summary.

A contestant is just a string. In Phase A it is an MT-Bench model name; in
Phase B it will be a "<model>|<decoding setting>" id, and the same functions
apply unchanged.

Import as:

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils
"""

import datetime
import html
import itertools
import logging
import os
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import helpers.hnotebook as hnotebo

_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Send log messages from this module to the notebook output.

    :param notebook_log: logger of the calling notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Section 1: answer bank and vote log
# #############################################################################


MT_BENCH_REPO = "lmsys/mt_bench_human_judgments"
# Latest commit of the dataset (2023-07-20), pinned for reproducibility.
MT_BENCH_REVISION = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"
MT_BENCH_FILES = {
    "human": "data/human-00000-of-00001-25f4910818759289.parquet",
    "gpt4_pair": "data/gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet",
}
# Row counts listed on the dataset card.
MT_BENCH_ROWS = {"human": 3355, "gpt4_pair": 2400}
# Question ids per category, checked against FastChat's
# `fastchat/llm_judge/data/mt_bench/question.jsonl`.
MT_BENCH_CATEGORIES = {
    "writing": (81, 90),
    "roleplay": (91, 100),
    "reasoning": (101, 110),
    "math": (111, 120),
    "coding": (121, 130),
    "extraction": (131, 140),
    "stem": (141, 150),
    "humanities": (151, 160),
}
ANSWER_BANK_COLUMNS = [
    "source",
    "question_id",
    "category",
    "turn",
    "contestant",
    "prompt",
    "answer",
]
VOTE_LOG_COLUMNS = [
    "vote_id",
    "source",
    "question_id",
    "category",
    "turn",
    "contestant_a",
    "contestant_b",
    "winner",
    "judge_type",
    "judge_id",
    "shown_first",
    "answer_a",
    "answer_b",
    "words_a",
    "words_b",
]
WINNERS = ("a", "b", "tie")


def download_mt_bench(
    cache_dir: str, *, revision: str = MT_BENCH_REVISION
) -> Dict[str, str]:
    """
    Download the MT-Bench judgment files once and return their local paths.

    Files are cached under `cache_dir` with the revision in the name, so a
    second call reads from disk and a change of revision downloads again.

    :param cache_dir: directory for the cached parquet files
    :param revision: dataset commit to download
    :return: split name -> local file path
    """
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for split, remote_path in MT_BENCH_FILES.items():
        path = os.path.join(cache_dir, f"mt_bench_{split}_{revision[:7]}.parquet")
        if not os.path.exists(path):
            url = (
                f"https://huggingface.co/datasets/{MT_BENCH_REPO}/resolve/"
                f"{revision}/{remote_path}"
            )
            _LOG.info("Downloading %s", url)
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
        paths[split] = path
    return paths


def load_mt_bench(cache_dir: str) -> Dict[str, pd.DataFrame]:
    """
    Load the raw MT-Bench judgments and check their row counts.

    :param cache_dir: directory for the cached parquet files
    :return: split name ("human" or "gpt4_pair") -> raw data frame
    """
    raw = {}
    for split, path in download_mt_bench(cache_dir).items():
        df = pd.read_parquet(path)
        if len(df) != MT_BENCH_ROWS[split]:
            raise ValueError(
                f"Expected {MT_BENCH_ROWS[split]} rows in '{split}', got {len(df)}"
            )
        raw[split] = df
    return raw


def get_category(question_id: int) -> str:
    """
    Return the MT-Bench category of a question id.

    :param question_id: MT-Bench question id (81 to 160)
    :return: category name, e.g. "math"
    """
    for name, (first, last) in MT_BENCH_CATEGORIES.items():
        if first <= question_id <= last:
            return name
    raise ValueError(f"{question_id} is not an MT-Bench question id")


def get_turn_text(conversation: Sequence[dict], turn: int) -> Tuple[str, str]:
    """
    Return the user prompt and the assistant answer of one turn.

    :param conversation: list of {"role", "content"} messages
    :param turn: 1-based turn number
    :return: (prompt, answer)
    """
    prompts = [m["content"] for m in conversation if m["role"] == "user"]
    answers = [m["content"] for m in conversation if m["role"] == "assistant"]
    if turn > min(len(prompts), len(answers)):
        raise ValueError(f"The conversation has no turn {turn}")
    return prompts[turn - 1], answers[turn - 1]


def make_vote(
    *,
    vote_id: str,
    source: str,
    question_id: int,
    category: str,
    turn: int,
    contestants: Tuple[str, str],
    answers: Tuple[str, str],
    winner: str,
    judge_type: str,
    judge_id: str,
    shown_first: Optional[int] = None,
) -> dict:
    """
    Build one vote log row, storing the two contestants in alphabetical order.

    Sorting makes an A-vs-B vote and a B-vs-A vote land on the same pair; the
    winner and `shown_first` are flipped to match. Every source of votes (MT-Bench,
    the voting widget, the Phase B judge) goes through this function.

    :param contestants: the two contestants, in any order
    :param answers: their answers, in the same order as `contestants`
    :param winner: "a" or "b" for the first or second of `contestants`, or "tie"
    :param shown_first: 0 or 1 if we know which answer the judge saw first,
        None otherwise
    :return: dict with the `VOTE_LOG_COLUMNS` keys
    """
    if winner not in WINNERS:
        raise ValueError(f"winner must be one of {WINNERS}, got '{winner}'")
    contestant_a, contestant_b = contestants
    answer_a, answer_b = answers
    if contestant_a == contestant_b:
        raise ValueError(f"A vote needs two different contestants: {contestants}")
    if contestant_a > contestant_b:
        contestant_a, contestant_b = contestant_b, contestant_a
        answer_a, answer_b = answer_b, answer_a
        winner = {"a": "b", "b": "a", "tie": "tie"}[winner]
        if shown_first is not None:
            shown_first = 1 - shown_first
    return {
        "vote_id": vote_id,
        "source": source,
        "question_id": question_id,
        "category": category,
        "turn": turn,
        "contestant_a": contestant_a,
        "contestant_b": contestant_b,
        "winner": winner,
        "judge_type": judge_type,
        "judge_id": judge_id,
        "shown_first": None if shown_first is None else "ab"[shown_first],
        "answer_a": answer_a,
        "answer_b": answer_b,
        "words_a": len(answer_a.split()),
        "words_b": len(answer_b.split()),
    }


def _parse_mt_bench_winner(value: str) -> str:
    if value == "model_a":
        return "a"
    if value == "model_b":
        return "b"
    if value.startswith("tie"):
        return "tie"
    raise ValueError(f"Unknown MT-Bench winner value '{value}'")


def build_answer_bank(raw: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Collect every distinct answer (question, turn, contestant) in the judgments.

    The voting widget draws its blind pairs from this table. In Phase B the same
    table is filled with one model's answers at several decoding settings.

    :param raw: output of `load_mt_bench()`
    :return: data frame with `ANSWER_BANK_COLUMNS`
    """
    rows = []
    for df in raw.values():
        for r in df.itertuples(index=False):
            turn = int(r.turn)
            for model, conversation in (
                (r.model_a, r.conversation_a),
                (r.model_b, r.conversation_b),
            ):
                prompt, answer = get_turn_text(conversation, turn)
                rows.append(
                    {
                        "source": "mt_bench",
                        "question_id": int(r.question_id),
                        "category": get_category(int(r.question_id)),
                        "turn": turn,
                        "contestant": model,
                        "prompt": prompt,
                        "answer": answer,
                    }
                )
    bank = pd.DataFrame(rows, columns=ANSWER_BANK_COLUMNS)
    bank = bank.drop_duplicates(["question_id", "turn", "contestant"])
    bank = bank.sort_values(["question_id", "turn", "contestant"])
    return bank.reset_index(drop=True)


def build_vote_log(raw: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Convert both MT-Bench splits into one vote log.

    Human votes get `judge_type="human"` and the annotator id; GPT-4 votes get
    `judge_type="llm"`. MT-Bench does not record which answer was shown first,
    so `shown_first` is empty for all of them.

    :param raw: output of `load_mt_bench()`
    :return: data frame with `VOTE_LOG_COLUMNS`, one row per vote
    """
    rows = []
    for split, df in raw.items():
        judge_type = "human" if split == "human" else "llm"
        for i, r in enumerate(df.itertuples(index=False)):
            turn = int(r.turn)
            _, answer_a = get_turn_text(r.conversation_a, turn)
            _, answer_b = get_turn_text(r.conversation_b, turn)
            rows.append(
                make_vote(
                    vote_id=f"mt_bench-{split}-{i}",
                    source="mt_bench",
                    question_id=int(r.question_id),
                    category=get_category(int(r.question_id)),
                    turn=turn,
                    contestants=(r.model_a, r.model_b),
                    answers=(answer_a, answer_b),
                    winner=_parse_mt_bench_winner(r.winner),
                    judge_type=judge_type,
                    judge_id=str(r.judge),
                )
            )
    votes = pd.DataFrame(rows, columns=VOTE_LOG_COLUMNS)
    check_vote_log(votes)
    return votes


def check_vote_log(votes: pd.DataFrame) -> None:
    """
    Raise an error if a vote log breaks the format the analyses rely on.

    :param votes: vote log to check
    """
    missing = [c for c in VOTE_LOG_COLUMNS if c not in votes.columns]
    if missing:
        raise ValueError(f"Vote log is missing columns {missing}")
    bad_winner = set(votes["winner"]) - set(WINNERS)
    if bad_winner:
        raise ValueError(f"Unexpected winner values {sorted(bad_winner)}")
    if (votes["contestant_a"] >= votes["contestant_b"]).any():
        raise ValueError("Contestants must be stored in alphabetical order")
    if votes["vote_id"].duplicated().any():
        raise ValueError("Vote ids must be unique")


def summarize_votes(votes: pd.DataFrame) -> pd.DataFrame:
    """
    Count votes, questions, judges and ties per judge type and turn.

    :param votes: vote log
    :return: one row per (judge_type, turn)
    """
    summary = votes.groupby(["judge_type", "turn"]).agg(
        votes=("vote_id", "size"),
        questions=("question_id", "nunique"),
        judges=("judge_id", "nunique"),
        tie_share=("winner", lambda w: round((w == "tie").mean(), 3)),
    )
    return summary


def plot_pair_counts(votes: pd.DataFrame, *, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot how many votes each contestant pair received, by judge type.

    :param votes: vote log
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    pair = votes["contestant_a"] + " vs " + votes["contestant_b"]
    counts = pd.crosstab(pair, votes["judge_type"]).sort_index()
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    colors = {"human": "#2457D6", "llm": "#D97706", "simulated": "#6B7280"}
    counts.plot.barh(ax=ax, color=[colors.get(c, "#6B7280") for c in counts.columns])
    ax.set_xlabel("Number of votes")
    ax.set_ylabel("")
    ax.set_title("Votes per contestant pair")
    ax.invert_yaxis()
    return ax


# #############################################################################
# Section 2: Bradley-Terry ratings
# #############################################################################


def get_contestants(votes: pd.DataFrame) -> List[str]:
    """
    Return the sorted list of contestants that appear in a vote log.

    :param votes: vote log
    :return: contestant names
    """
    return sorted(set(votes["contestant_a"]) | set(votes["contestant_b"]))


def _encode_votes(
    votes: pd.DataFrame, contestants: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    index = {c: i for i, c in enumerate(contestants)}
    first = votes["contestant_a"].map(index).to_numpy()
    second = votes["contestant_b"].map(index).to_numpy()
    score = votes["winner"].map({"a": 1.0, "b": 0.0, "tie": 0.5}).to_numpy()
    return first, second, score


def _win_matrix(
    first: np.ndarray, second: np.ndarray, score: np.ndarray, n: int, prior: float
) -> np.ndarray:
    wins = np.full((n, n), prior / 2)
    np.fill_diagonal(wins, 0.0)
    np.add.at(wins, (first, second), score)
    np.add.at(wins, (second, first), 1.0 - score)
    return wins


def _mm_strengths(
    wins: np.ndarray,
    max_iter: int = 10000,
    tol: float = 1e-10,
    start: Optional[np.ndarray] = None,
) -> np.ndarray:
    games = wins + wins.T
    total_wins = wins.sum(axis=1)
    strength = np.ones(len(wins)) if start is None else start.copy()
    for _ in range(max_iter):
        new = total_wins / (games / (strength[:, None] + strength[None, :])).sum(axis=1)
        new /= np.exp(np.log(new).mean())
        converged = np.max(np.abs(np.log(new) - np.log(strength))) < tol
        strength = new
        if converged:
            break
    return strength


def get_win_matrix(
    votes: pd.DataFrame, contestants: Optional[List[str]] = None, *, prior: float = 0.0
) -> pd.DataFrame:
    """
    Count how often each contestant beat each other one, with ties as half wins.

    :param votes: vote log
    :param contestants: row and column order; all contestants if None
    :param prior: virtual tied games added to every pair
    :return: square data frame, entry (i, j) = wins of i over j
    """
    if contestants is None:
        contestants = get_contestants(votes)
    wins = _win_matrix(*_encode_votes(votes, contestants), len(contestants), prior)
    return pd.DataFrame(wins, index=contestants, columns=contestants)


def fit_bradley_terry(
    votes: pd.DataFrame,
    *,
    contestants: Optional[List[str]] = None,
    prior: float = 1.0,
    max_iter: int = 10000,
    tol: float = 1e-10,
) -> pd.Series:
    """
    Fit Bradley-Terry ratings with the MM algorithm (Hunter, 2004).

    The model is P(i beats j) = p_i / (p_i + p_j). Each iteration updates
    p_i = W_i / sum_j (N_ij / (p_i + p_j)), where W_i is the number of wins of i
    (ties count half) and N_ij the number of games between i and j, then
    rescales p to a geometric mean of 1. `prior` adds that many virtual tied
    games to every pair, which keeps ratings finite when a contestant never wins
    in a small sample. Ratings use the Elo scale, 1000 + 400 * log10(p_i), so a
    100-point gap means the stronger contestant wins about 64% of the time.

    :param votes: vote log
    :param contestants: contestants to rate; all contestants in `votes` if None
    :param prior: virtual tied games per pair
    :param max_iter: maximum number of MM iterations
    :param tol: stop when no log-strength changes by more than this
    :return: ratings indexed by contestant, highest first
    """
    if contestants is None:
        contestants = get_contestants(votes)
    wins = _win_matrix(*_encode_votes(votes, contestants), len(contestants), prior)
    if prior == 0 and (wins.sum(axis=1) == 0).any():
        raise ValueError("A contestant has no wins; use prior > 0")
    strength = _mm_strengths(wins, max_iter, tol)
    ratings = pd.Series(1000 + 400 * np.log10(strength), index=contestants)
    return ratings.rename("rating").sort_values(ascending=False)


def predict_win_prob(rating_a: float, rating_b: float) -> float:
    """
    Return the probability that a contestant rated `rating_a` beats one rated `rating_b`.

    :param rating_a: Elo-scale rating of the first contestant
    :param rating_b: Elo-scale rating of the second contestant
    :return: win probability of the first contestant
    """
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))


def _bootstrap_samples(
    votes: pd.DataFrame, contestants: List[str], n_boot: int, seed: int, prior: float
) -> np.ndarray:
    n = len(contestants)
    first, second, score = _encode_votes(votes, contestants)
    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, n))
    strength = None
    for k in range(n_boot):
        idx = rng.integers(0, len(votes), len(votes))
        wins = _win_matrix(first[idx], second[idx], score[idx], n, prior)
        strength = _mm_strengths(wins, tol=1e-8, start=strength)
        samples[k] = 1000 + 400 * np.log10(strength)
    return samples


def bootstrap_ratings(
    votes: pd.DataFrame,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
    prior: float = 1.0,
) -> pd.DataFrame:
    """
    Fit ratings and bootstrap confidence intervals for ratings and ranks.

    Each replicate resamples the votes with replacement and refits the model.
    `top1_share` is the fraction of replicates in which a contestant ranks
    first, a direct measure of how settled the top of the leaderboard is.

    :param votes: vote log
    :param n_boot: number of bootstrap replicates
    :param seed: random seed
    :param ci: confidence level of the intervals
    :param prior: virtual tied games per pair, as in `fit_bradley_terry()`
    :return: one row per contestant with rating, ci_low, ci_high, rank,
        rank_best, rank_worst and top1_share, sorted by rating
    """
    contestants = get_contestants(votes)
    samples = _bootstrap_samples(votes, contestants, n_boot, seed, prior)
    ranks = (-samples).argsort(axis=1).argsort(axis=1) + 1
    alpha = (1 - ci) / 2
    full = fit_bradley_terry(votes, contestants=contestants, prior=prior)
    table = pd.DataFrame(
        {
            "rating": full.reindex(contestants).to_numpy(),
            "ci_low": np.quantile(samples, alpha, axis=0),
            "ci_high": np.quantile(samples, 1 - alpha, axis=0),
            "rank_best": np.quantile(ranks, alpha, axis=0, method="lower").astype(int),
            "rank_worst": np.quantile(ranks, 1 - alpha, axis=0, method="higher").astype(int),
            "top1_share": (ranks == 1).mean(axis=0),
        },
        index=contestants,
    )
    table.insert(3, "rank", table["rating"].rank(ascending=False, method="min").astype(int))
    return table.sort_values("rating", ascending=False).round(
        {"rating": 1, "ci_low": 1, "ci_high": 1, "top1_share": 3}
    )


def simulate_votes(
    true_ratings: pd.Series,
    n_votes: int,
    *,
    seed: int = 0,
    tie_prob: float = 0.0,
) -> pd.DataFrame:
    """
    Simulate a vote log from known ratings, with pairs drawn uniformly at random.

    Used to check that `fit_bradley_terry()` recovers known ratings, and later to
    study how many votes a stable ranking needs.

    :param true_ratings: Elo-scale ratings indexed by contestant
    :param n_votes: number of votes to draw
    :param seed: random seed
    :param tie_prob: probability that a vote is a tie
    :return: vote log with `source="simulated"`
    """
    rng = np.random.default_rng(seed)
    contestants = sorted(true_ratings.index)
    rating = true_ratings.reindex(contestants).to_numpy()
    n = len(contestants)
    first = rng.integers(0, n, n_votes)
    second = (first + rng.integers(1, n, n_votes)) % n
    first, second = np.minimum(first, second), np.maximum(first, second)
    p_first = 1.0 / (1.0 + 10 ** ((rating[second] - rating[first]) / 400))
    draw = rng.random(n_votes)
    winner = np.where(draw < p_first, "a", "b")
    winner = np.where(rng.random(n_votes) < tie_prob, "tie", winner)
    names = np.array(contestants)
    votes = pd.DataFrame(
        {
            "vote_id": [f"sim-{seed}-{i}" for i in range(n_votes)],
            "source": "simulated",
            "question_id": -1,
            "category": "simulated",
            "turn": 1,
            "contestant_a": names[first],
            "contestant_b": names[second],
            "winner": winner,
            "judge_type": "simulated",
            "judge_id": "simulator",
            "shown_first": None,
            "answer_a": "",
            "answer_b": "",
            "words_a": 0,
            "words_b": 0,
        },
        columns=VOTE_LOG_COLUMNS,
    )
    return votes


def plot_win_rates(votes: pd.DataFrame, *, title: str = "", ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot the observed win rate of each row contestant against each column one.

    :param votes: vote log
    :param title: plot title
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    wins = get_win_matrix(votes)
    games = wins + wins.T
    rate = (wins / games.where(games > 0)).to_numpy()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(rate, cmap="RdBu", vmin=0, vmax=1)
    ax.grid(False)
    labels = list(wins.index)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and not np.isnan(rate[i, j]):
                ax.text(j, i, f"{rate[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.figure.colorbar(image, ax=ax, label="Win rate of row over column")
    ax.set_title(title or "Observed win rates (ties count half)")
    return ax


def plot_rating_comparison(
    tables: Dict[str, pd.DataFrame],
    *,
    title: str = "",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot ratings with confidence intervals for one or more bootstrap tables.

    Contestants are ordered by the first table, so rank differences between
    tables (for example human vs. LLM judge) show up as crossing intervals.

    :param tables: label -> output of `bootstrap_ratings()`
    :param title: plot title
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    order = list(next(iter(tables.values())).index)
    colors = ["#2457D6", "#D97706", "#0F766E", "#6D28D9"]
    markers = ["o", "D", "s", "^"]
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 0.6 * len(order) + 1.5))
    offsets = np.linspace(-0.15, 0.15, len(tables)) if len(tables) > 1 else [0.0]
    for k, (label, table) in enumerate(tables.items()):
        table = table.reindex(order)
        y = np.arange(len(order)) + offsets[k]
        err = [table["rating"] - table["ci_low"], table["ci_high"] - table["rating"]]
        ax.errorbar(
            table["rating"],
            y,
            xerr=err,
            fmt=markers[k % 4],
            color=colors[k % 4],
            capsize=3,
            label=label,
        )
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlabel("Bradley-Terry rating (Elo scale) with 95% bootstrap interval")
    ax.set_title(title or "Ratings")
    ax.grid(axis="x", alpha=0.3)
    if len(tables) > 1:
        ax.legend(loc="lower right")
    return ax


# #############################################################################
# Section 3: collecting human votes
# #############################################################################


def load_arena_votes(path: str) -> pd.DataFrame:
    """
    Load the votes collected with `ArenaSession`, or an empty vote log if there are none yet.

    :param path: CSV file written by `ArenaSession.record()`
    :return: vote log with `VOTE_LOG_COLUMNS`
    """
    if not os.path.exists(path):
        return pd.DataFrame(columns=VOTE_LOG_COLUMNS)
    votes = pd.read_csv(path, keep_default_na=False, na_values={"shown_first": [""]})
    votes = votes.astype({"question_id": int, "turn": int, "words_a": int, "words_b": int})
    check_vote_log(votes)
    return votes


def get_reference_verdicts(
    reference: pd.DataFrame, question_id: int, turn: int, pair: Tuple[str, str]
) -> str:
    """
    Describe how the MT-Bench experts and GPT-4 voted on one question and pair.

    The paper authors' votes are listed only when there are some.

    :param reference: vote log with MT-Bench votes
    :param question_id: question id
    :param turn: turn number
    :param pair: the two contestants, in any order
    :return: one line of text, e.g. "Experts: gpt-4 2, tie 1. GPT-4 judge: gpt-4 1."
    """
    contestant_a, contestant_b = sorted(pair)
    rows = reference[
        (reference["question_id"] == question_id)
        & (reference["turn"] == turn)
        & (reference["contestant_a"] == contestant_a)
        & (reference["contestant_b"] == contestant_b)
    ]
    groups = get_judge_group(rows)
    names = {"a": contestant_a, "b": contestant_b, "tie": "tie"}
    parts = []
    for group, label in (("expert", "Experts"), ("author", "Paper authors"), ("gpt4_pair", "GPT-4 judge")):
        winners = rows.loc[groups == group, "winner"].map(names)
        if not winners.empty:
            counts = winners.value_counts()
            parts.append(f"{label}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        elif group != "author":
            parts.append(f"{label}: no vote")
    return ". ".join(parts) + "."


class ArenaSession:
    """
    Serve blind pairs from an answer bank and append votes to a CSV file.

    The session has no user interface, so the ipywidgets panel below and a later
    Gradio app can share it. Each voter sees every (question, pair) at most once,
    across sessions, because pairs already in the CSV file are skipped.
    """

    def __init__(
        self,
        bank: pd.DataFrame,
        votes_path: str,
        *,
        voter: str,
        turn: int = 1,
        seed: Optional[int] = None,
        source: str = "arena",
    ) -> None:
        """
        Prepare the list of pairs this voter has not voted on yet.

        :param bank: answer bank with `ANSWER_BANK_COLUMNS`
        :param votes_path: CSV file the votes are appended to, created on the first vote
        :param voter: voter id, stored as `judge_id`
        :param turn: turn to vote on; turn 2 answers only make sense after turn 1
        :param seed: random seed for the order of pairs, None for a fresh order
        :param source: value stored in the `source` column
        """
        if not voter.strip():
            raise ValueError("Give the voter a non-empty id")
        self.voter = voter.strip()
        self.turn = turn
        self.votes_path = votes_path
        self.source = source
        self._rng = np.random.default_rng(seed)
        self._bank = bank[bank["turn"] == turn].set_index(["question_id", "contestant"])
        done = load_arena_votes(votes_path)
        done = done[(done["judge_id"] == self.voter) & (done["turn"] == turn)]
        seen = set(zip(done["question_id"], done["contestant_a"], done["contestant_b"]))
        self._todo = []
        for question_id, group in bank[bank["turn"] == turn].groupby("question_id"):
            for pair in itertools.combinations(sorted(group["contestant"]), 2):
                if (question_id, *pair) not in seen:
                    self._todo.append((question_id, pair))
        self.current: Optional[dict] = None
        self.n_votes = 0

    @property
    def n_left(self) -> int:
        """
        Return the number of pairs this voter has not voted on or skipped yet.
        """
        return len(self._todo)

    def next_pair(self) -> Optional[dict]:
        """
        Pick a random unvoted pair and put its two answers in random left/right order.

        :return: dict with question_id, category, prompt, left, right,
            answer_left and answer_right, or None when no pairs are left
        """
        if not self._todo:
            self.current = None
            return None
        question_id, pair = self._todo.pop(self._rng.integers(len(self._todo)))
        left, right = pair if self._rng.random() < 0.5 else pair[::-1]
        row_left = self._bank.loc[(question_id, left)]
        row_right = self._bank.loc[(question_id, right)]
        self.current = {
            "question_id": int(question_id),
            "category": row_left["category"],
            "prompt": row_left["prompt"],
            "left": left,
            "right": right,
            "answer_left": row_left["answer"],
            "answer_right": row_right["answer"],
        }
        return self.current

    def record(self, choice: str) -> dict:
        """
        Store the vote on the current pair and append it to the CSV file.

        :param choice: "left", "right" or "tie"
        :return: the vote log row that was written
        """
        if self.current is None:
            raise RuntimeError("Call next_pair() before record()")
        winner = {"left": "a", "right": "b", "tie": "tie"}[choice]
        pair = self.current
        stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S%f")
        vote = make_vote(
            vote_id=f"{self.source}-{self.voter}-{stamp}",
            source=self.source,
            question_id=pair["question_id"],
            category=pair["category"],
            turn=self.turn,
            contestants=(pair["left"], pair["right"]),
            answers=(pair["answer_left"], pair["answer_right"]),
            winner=winner,
            judge_type="human",
            judge_id=self.voter,
            shown_first=0,
        )
        folder = os.path.dirname(self.votes_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        pd.DataFrame([vote], columns=VOTE_LOG_COLUMNS).to_csv(
            self.votes_path,
            mode="a",
            header=not os.path.exists(self.votes_path),
            index=False,
        )
        self.n_votes += 1
        self.current = None
        return vote


def _answer_box(title: str) -> Tuple[widgets.HTML, widgets.VBox]:
    body = widgets.HTML(layout=widgets.Layout(max_height="420px", overflow="auto"))
    box = widgets.VBox(
        [widgets.HTML(f"<b>{title}</b>"), body],
        layout=widgets.Layout(
            width="50%", border="1px solid #D1D5DB", padding="8px", margin="4px"
        ),
    )
    return body, box


def _as_html(text: str) -> str:
    return (
        '<div style="white-space: pre-wrap; font-size: 14px; line-height: 1.5">'
        f"{html.escape(text)}</div>"
    )


class VotingWidget:
    """
    Show blind pairs side by side in the notebook and record a vote for each.

    By default nothing is revealed after a vote. Showing model names or the
    MT-Bench verdicts would let voters drift toward them over a session and
    inflate the human-judge agreement we want to measure, so `reveal=True` is
    meant for demos only.
    """

    def __init__(
        self,
        session: ArenaSession,
        *,
        reveal: bool = False,
        reference: Optional[pd.DataFrame] = None,
    ) -> None:
        """
        Build the panel and load the first pair.

        :param session: session that serves pairs and stores votes
        :param reveal: show model names after each vote
        :param reference: MT-Bench vote log; with `reveal=True`, also show how the
            experts and GPT-4 voted on the same pair
        """
        self.session = session
        self.reveal = reveal
        self.reference = reference
        self._status = widgets.HTML()
        self._prompt = widgets.HTML()
        self._left, left_box = _answer_box("Response A")
        self._right, right_box = _answer_box("Response B")
        self._buttons = [
            widgets.Button(description="A is better", button_style="info"),
            widgets.Button(description="Tie"),
            widgets.Button(description="B is better", button_style="info"),
        ]
        for button, choice in zip(self._buttons, ("left", "tie", "right")):
            button.on_click(lambda _, c=choice: self._on_vote(c))
        self._skip = widgets.Button(description="Skip this pair")
        self._skip.on_click(lambda _: self._load_pair())
        self._next = widgets.Button(description="Next pair", disabled=True)
        self._next.on_click(lambda _: self._load_pair())
        self._result = widgets.HTML()
        self.box = widgets.VBox(
            [
                self._status,
                self._prompt,
                widgets.HBox([left_box, right_box]),
                widgets.HBox(self._buttons + [self._skip]),
                self._result,
                self._next,
            ]
        )
        self._load_pair()

    def _load_pair(self) -> None:
        pair = self.session.next_pair()
        self._result.value = ""
        self._next.disabled = True
        if pair is None:
            self._status.value = (
                f"<b>No pairs left for {html.escape(self.session.voter)}.</b> "
                f"Votes this session: {self.session.n_votes}."
            )
            self._prompt.value = self._left.value = self._right.value = ""
            for button in self._buttons + [self._skip]:
                button.disabled = True
            return
        self._status.value = (
            f"Voter <b>{html.escape(self.session.voter)}</b> · votes this session: "
            f"{self.session.n_votes} · pairs left: {self.session.n_left + 1} · "
            f"category: {pair['category']}"
        )
        self._prompt.value = "<b>Prompt</b>" + _as_html(pair["prompt"])
        self._left.value = _as_html(pair["answer_left"])
        self._right.value = _as_html(pair["answer_right"])
        for button in self._buttons + [self._skip]:
            button.disabled = False

    def _on_vote(self, choice: str) -> None:
        pair = dict(self.session.current)
        self.session.record(choice)
        for button in self._buttons + [self._skip]:
            button.disabled = True
        self._next.disabled = False
        message = "Vote saved."
        if self.reveal:
            message += (
                f" A was <b>{html.escape(pair['left'])}</b>, "
                f"B was <b>{html.escape(pair['right'])}</b>."
            )
            if self.reference is not None:
                verdicts = get_reference_verdicts(
                    self.reference,
                    pair["question_id"],
                    self.session.turn,
                    (pair["left"], pair["right"]),
                )
                message += " " + html.escape(verdicts)
        self._result.value = message


# #############################################################################
# Section 4: judge audit
# #############################################################################


ITEM_COLUMNS = ["question_id", "turn", "contestant_a", "contestant_b"]
GROUP_LABELS = {
    "expert": "Experts",
    "author": "Paper authors",
    "gpt4_pair": "GPT-4 judge",
    "arena": "Our voters",
}
# Table 5 of Zheng et al. (2023): agreement with the experts on MT-Bench, as the
# share of agreeing vote pairs and the number of vote pairs.
MT_BENCH_PAPER_AGREEMENT = pd.DataFrame(
    [
        ("GPT-4 judge vs. experts", 1, "with ties", 0.66, 1343),
        ("GPT-4 judge vs. experts", 1, "without ties", 0.85, 859),
        ("GPT-4 judge vs. experts", 2, "with ties", 0.66, 1325),
        ("GPT-4 judge vs. experts", 2, "without ties", 0.85, 864),
        ("Experts vs. experts", 1, "with ties", 0.63, 721),
        ("Experts vs. experts", 1, "without ties", 0.81, 479),
        ("Experts vs. experts", 2, "with ties", 0.67, 707),
        ("Experts vs. experts", 2, "without ties", 0.82, 474),
    ],
    columns=["comparison", "turn", "ties", "agreement", "total"],
)


def get_judge_group(votes: pd.DataFrame) -> pd.Series:
    """
    Name the group of judges each vote comes from.

    MT-Bench human votes come from experts (`expert_*`) and from the paper's
    authors (`author_*`); like the MT-Bench paper, we keep the two apart. LLM
    votes are grouped by judge id (e.g. "gpt4_pair") and our own votes by source
    (e.g. "arena").

    :param votes: vote log
    :return: group name per vote
    """
    judge = votes["judge_id"].astype(str)
    group = np.where(
        judge.str.startswith("expert_"),
        "expert",
        np.where(
            judge.str.startswith("author_"),
            "author",
            np.where(votes["judge_type"] == "llm", judge, votes["source"]),
        ),
    )
    return pd.Series(group, index=votes.index, name="group")


def select_group(votes: pd.DataFrame, group: str) -> pd.DataFrame:
    """
    Return the votes of one group of judges.

    :param votes: vote log
    :param group: group name, e.g. "expert", "author", "gpt4_pair" or "arena"
    :return: the matching rows
    """
    return votes[get_judge_group(votes) == group]


def match_votes(
    votes_x: pd.DataFrame, votes_y: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Pair up votes cast on the same item (question, turn and contestant pair).

    With two vote logs, every vote of `votes_x` is paired with every vote of
    `votes_y` on the same item. With one, every two different votes on the same
    item are paired once. This is how `compute_agreement.py` from the MT-Bench
    authors counts, so our numbers can be checked against their paper.

    :param votes_x: first vote log
    :param votes_y: second vote log, or None to pair `votes_x` with itself
    :return: one row per pair of votes, with the item columns, `category`,
        `words_a`, `words_b`, `judge_x`, `judge_y`, `winner_x` and `winner_y`
    """
    columns = ITEM_COLUMNS + ["category", "vote_id", "winner", "judge_id", "words_a", "words_b"]
    x = votes_x[columns]
    if votes_y is None:
        pairs = x.merge(x, on=ITEM_COLUMNS, suffixes=("_x", "_y"))
        pairs = pairs[pairs["vote_id_x"] < pairs["vote_id_y"]]
    else:
        pairs = x.merge(votes_y[columns], on=ITEM_COLUMNS, suffixes=("_x", "_y"))
    pairs = pairs.rename(
        columns={
            "category_x": "category",
            "words_a_x": "words_a",
            "words_b_x": "words_b",
            "judge_id_x": "judge_x",
            "judge_id_y": "judge_y",
        }
    )
    keep = ITEM_COLUMNS + ["category", "words_a", "words_b", "judge_x", "judge_y", "winner_x", "winner_y"]
    return pairs[keep].reset_index(drop=True)


def _drop_ties(pairs: pd.DataFrame) -> pd.DataFrame:
    return pairs[(pairs["winner_x"] != "tie") & (pairs["winner_y"] != "tie")]


def get_agreement(pairs: pd.DataFrame, *, ties: bool = True) -> Tuple[int, int]:
    """
    Count the pairs of votes that agree.

    With `ties=True` a tie agrees only with a tie (setup S1 in the MT-Bench
    paper); with `ties=False` pairs with a tie on either side are dropped (S2).

    :param pairs: output of `match_votes()`
    :param ties: keep pairs that contain a tie
    :return: (agreeing pairs, all pairs)
    """
    if not ties:
        pairs = _drop_ties(pairs)
    return int((pairs["winner_x"] == pairs["winner_y"]).sum()), len(pairs)


def agreement_interval(
    pairs: pd.DataFrame,
    *,
    ties: bool = True,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Return the agreement rate with a bootstrap interval that resamples questions.

    Votes on the same question are not independent (a hard question can split
    judges on every pair), so the bootstrap draws whole questions with
    replacement instead of single pairs of votes.

    :param pairs: output of `match_votes()`
    :param ties: keep pairs that contain a tie
    :param n_boot: number of bootstrap replicates
    :param seed: random seed
    :param ci: confidence level
    :return: (agreement, lower bound, upper bound); NaNs if there are no pairs
    """
    if not ties:
        pairs = _drop_ties(pairs)
    if pairs.empty:
        return np.nan, np.nan, np.nan
    per_question = (
        pairs.assign(agree=pairs["winner_x"] == pairs["winner_y"])
        .groupby("question_id")["agree"]
        .agg(["sum", "count"])
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(per_question), (n_boot, len(per_question)))
    rates = per_question["sum"].to_numpy()[draws].sum(axis=1) / per_question["count"].to_numpy()[draws].sum(axis=1)
    alpha = (1 - ci) / 2
    rate = per_question["sum"].sum() / per_question["count"].sum()
    return rate, np.quantile(rates, alpha), np.quantile(rates, 1 - alpha)


def agreement_table(
    pairs_by_label: Dict[str, pd.DataFrame], *, n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """
    Compute agreement with and without ties, per turn, for several comparisons.

    :param pairs_by_label: comparison name -> output of `match_votes()`
    :param n_boot: number of bootstrap replicates for the intervals
    :param seed: random seed
    :return: one row per (comparison, turn, ties); comparisons without pairs
        have no rows
    """
    columns = ["comparison", "turn", "ties", "agree", "total", "agreement", "ci_low", "ci_high"]
    rows = []
    for label, pairs in pairs_by_label.items():
        for turn in sorted(pairs["turn"].unique()):
            per_turn = pairs[pairs["turn"] == turn]
            for ties in (True, False):
                agree, total = get_agreement(per_turn, ties=ties)
                rate, low, high = agreement_interval(per_turn, ties=ties, n_boot=n_boot, seed=seed)
                rows.append(
                    {
                        "comparison": label,
                        "turn": int(turn),
                        "ties": "with ties" if ties else "without ties",
                        "agree": agree,
                        "total": total,
                        "agreement": rate,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
    return pd.DataFrame(rows, columns=columns)


def compare_with_paper(table: pd.DataFrame) -> pd.DataFrame:
    """
    Put our agreement numbers next to Table 5 of the MT-Bench paper.

    :param table: output of `agreement_table()` with the comparisons
        "GPT-4 judge vs. experts" and "Experts vs. experts"
    :return: one row per cell of the paper's table, with both values and
        whether the counts and the rounded rates match
    """
    merged = MT_BENCH_PAPER_AGREEMENT.merge(
        table[["comparison", "turn", "ties", "agreement", "total"]],
        on=["comparison", "turn", "ties"],
        how="left",
        suffixes=("_paper", "_ours"),
    )
    merged["same_count"] = merged["total_ours"] == merged["total_paper"]
    merged["same_rate"] = (merged["agreement_ours"] - merged["agreement_paper"]).abs() <= 0.005 + 1e-9
    return merged


def cohen_kappa(pairs: pd.DataFrame) -> float:
    """
    Return Cohen's kappa between the two sides of the pairs, with ties as a third outcome.

    Kappa corrects raw agreement for the agreement expected by chance given how
    often each side says "a", "b" and "tie": 0 is chance level, 1 is perfect.

    :param pairs: output of `match_votes()`
    :return: kappa
    """
    observed = (pairs["winner_x"] == pairs["winner_y"]).mean()
    share_x = pairs["winner_x"].value_counts(normalize=True)
    share_y = pairs["winner_y"].value_counts(normalize=True)
    expected = sum(share_x.get(w, 0.0) * share_y.get(w, 0.0) for w in WINNERS)
    return (observed - expected) / (1 - expected)


def tie_shares(votes: pd.DataFrame) -> pd.DataFrame:
    """
    Return the share of tie votes per group of judges and turn.

    :param votes: vote log
    :return: one row per (group, turn) with the number of votes and the tie share
    """
    return (
        votes.assign(group=get_judge_group(votes), tie=votes["winner"] == "tie")
        .groupby(["group", "turn"])
        .agg(votes=("tie", "size"), tie_share=("tie", "mean"))
        .reset_index()
    )


def _picked_longer(df: pd.DataFrame, winner_column: str) -> pd.Series:
    decided = df[(df[winner_column] != "tie") & (df["words_a"] != df["words_b"])]
    longer = np.where(decided["words_a"] > decided["words_b"], "a", "b")
    return pd.Series(decided[winner_column].to_numpy() == longer, index=decided.index)


def longer_answer_share(votes: pd.DataFrame, *, winner_column: str = "winner") -> Tuple[float, int]:
    """
    Return how often a judge picks the longer answer, among votes with a winner.

    Votes with a tie or with two answers of the same length are left out.

    :param votes: vote log, or pairs from `match_votes()` with `winner_column`
        set to "winner_x" or "winner_y"
    :param winner_column: column holding the winner
    :return: (share that picked the longer answer, number of votes counted)
    """
    picked = _picked_longer(votes, winner_column)
    return (picked.mean() if len(picked) else np.nan), len(picked)


def length_preference_by_ratio(
    views: Dict[str, Tuple[pd.DataFrame, str]],
    *,
    edges: Sequence[float] = (1.0, 1.25, 1.5, 2.0, 3.0, np.inf),
) -> pd.DataFrame:
    """
    Show how the preference for the longer answer grows with the length ratio.

    :param views: label -> (data frame, winner column), e.g. the same matched
        pairs seen through "winner_x" (experts) and "winner_y" (GPT-4)
    :param edges: bin edges for longer / shorter length ratio
    :return: one row per (label, ratio bin) with the share that picked the
        longer answer and the number of votes
    """
    rows = []
    for label, (df, winner_column) in views.items():
        picked = _picked_longer(df, winner_column)
        decided = df.loc[picked.index]
        ratio = decided[["words_a", "words_b"]].max(axis=1) / decided[["words_a", "words_b"]].min(axis=1).clip(lower=1)
        bins = pd.cut(ratio, list(edges), right=False)
        grouped = picked.groupby(bins, observed=False).agg(["mean", "size"])
        for interval, row in grouped.iterrows():
            upper = "" if np.isinf(interval.right) else f"{interval.right:g}"
            rows.append(
                {
                    "label": label,
                    "ratio_bin": f"{interval.left:g}-{upper}" if upper else f"{interval.left:g}+",
                    "share_longer": row["mean"],
                    "votes": int(row["size"]),
                }
            )
    return pd.DataFrame(rows)


def disagreement_length_share(pairs: pd.DataFrame) -> Tuple[float, int]:
    """
    Among pairs where both sides pick different winners, return how often side y picked the longer answer.

    In such a pair one side always picked the longer answer, so a value well
    above 0.5 means side y wins disagreements by preferring length.

    :param pairs: output of `match_votes()`
    :return: (share where y picked the longer answer, number of disagreements)
    """
    split = _drop_ties(pairs)
    split = split[(split["winner_x"] != split["winner_y"]) & (split["words_a"] != split["words_b"])]
    picked = _picked_longer(split, "winner_y")
    return (picked.mean() if len(picked) else np.nan), len(picked)


def win_rate_shift(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Compare each contestant's win rate under two judges on exactly the same items.

    Every pair of votes is one item seen by both judges, so differences come from
    the judges, not from which questions they happened to judge. Ties count half.
    A judge that rates its own model above the other judge does, more than it does
    for similar models, shows self-preference.

    :param pairs: output of `match_votes()`
    :return: one row per contestant with `win_rate_x`, `win_rate_y`, `shift`
        (y minus x) and `items`
    """
    score = {"a": 1.0, "b": 0.0, "tie": 0.5}
    as_a = pd.DataFrame(
        {
            "contestant": pairs["contestant_a"],
            "x": pairs["winner_x"].map(score),
            "y": pairs["winner_y"].map(score),
        }
    )
    as_b = pd.DataFrame(
        {
            "contestant": pairs["contestant_b"],
            "x": 1 - pairs["winner_x"].map(score),
            "y": 1 - pairs["winner_y"].map(score),
        }
    )
    both = pd.concat([as_a, as_b], ignore_index=True)
    table = both.groupby("contestant").agg(win_rate_x=("x", "mean"), win_rate_y=("y", "mean"), items=("x", "size"))
    table["shift"] = table["win_rate_y"] - table["win_rate_x"]
    return table.sort_values("shift", ascending=False)


def agreement_by_group(
    pairs: pd.DataFrame,
    by: str = "category",
    *,
    ties: bool = True,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Compute agreement separately for each value of a column, e.g. per category.

    :param pairs: output of `match_votes()`
    :param by: column to split on
    :param ties: keep pairs that contain a tie
    :param n_boot: number of bootstrap replicates for the intervals
    :param seed: random seed
    :return: one row per group with agree, total, agreement, ci_low, ci_high
    """
    rows = []
    for value, group in pairs.groupby(by):
        agree, total = get_agreement(group, ties=ties)
        rate, low, high = agreement_interval(group, ties=ties, n_boot=n_boot, seed=seed)
        rows.append({by: value, "agree": agree, "total": total, "agreement": rate, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows).sort_values("agreement", ascending=False).reset_index(drop=True)


def plot_agreement(table: pd.DataFrame, *, turn: int = 1, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot agreement with and without ties for each comparison, with intervals.

    The dashed lines mark chance agreement as defined in the MT-Bench paper:
    33% with ties (three outcomes) and 50% without.

    :param table: output of `agreement_table()`
    :param turn: turn to plot
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    data = table[table["turn"] == turn]
    labels = list(dict.fromkeys(data["comparison"]))
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.38
    for k, (setting, color) in enumerate((("with ties", "#6B7280"), ("without ties", "#2457D6"))):
        rows = data[data["ties"] == setting].set_index("comparison").reindex(labels)
        x = np.arange(len(labels)) + (k - 0.5) * width
        err = [rows["agreement"] - rows["ci_low"], rows["ci_high"] - rows["agreement"]]
        ax.bar(x, rows["agreement"], width, yerr=err, capsize=4, color=color, label=setting)
        for xi, value in zip(x, rows["agreement"]):
            ax.text(xi, value + 0.03, f"{value:.0%}", ha="center", fontsize=10)
    ax.axhline(1 / 3, color="#6B7280", linestyle="--", linewidth=1)
    ax.axhline(0.5, color="#2457D6", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of vote pairs that agree")
    ax.set_title(f"Agreement on MT-Bench, turn {turn} (95% question-level bootstrap)")
    ax.legend(loc="lower right")
    return ax


def plot_length_preference(prefs: pd.DataFrame, *, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot the share of votes that picked the longer answer against the length ratio.

    :param prefs: output of `length_preference_by_ratio()`
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2457D6", "#D97706", "#0F766E", "#6D28D9"]
    markers = ["o", "D", "s", "^"]
    for k, (label, rows) in enumerate(prefs.groupby("label", sort=False)):
        ax.plot(rows["ratio_bin"], rows["share_longer"], marker=markers[k % 4], color=colors[k % 4], label=label)
    ax.axhline(0.5, color="#6B7280", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Length ratio, longer answer / shorter answer (words)")
    ax.set_ylabel("Share of votes for the longer answer")
    ax.set_title("Preference for the longer answer, votes with a winner")
    ax.legend()
    return ax


def plot_win_rate_shift(
    shift: pd.DataFrame, *, label: str = "GPT-4 judge minus experts", ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """
    Plot how much each contestant's win rate changes between two judges on the same items.

    :param shift: output of `win_rate_shift()`
    :param label: description of the difference, for the axis
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    colors = np.where(shift["shift"] >= 0, "#D97706", "#2457D6")
    ax.barh(shift.index, shift["shift"] * 100, color=colors)
    for y, value in enumerate(shift["shift"] * 100):
        ax.text(value + (0.3 if value >= 0 else -0.3), y, f"{value:+.1f}", va="center", ha="left" if value >= 0 else "right", fontsize=10)
    ax.axvline(0, color="#374151", linewidth=1)
    reach = max(abs(shift["shift"]).max() * 100, 1.0)
    ax.set_xlim(-1.3 * reach, 1.3 * reach)
    ax.invert_yaxis()
    ax.set_xlabel(f"Win-rate change in points ({label})")
    ax.set_title("Same items, two judges: who gains and who loses")
    return ax


def plot_agreement_by_group(
    table: pd.DataFrame, *, by: str = "category", overall: Optional[float] = None, title: str = "", ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """
    Plot agreement per group with intervals, best agreement at the top.

    :param table: output of `agreement_by_group()`
    :param by: the column the table was split on
    :param overall: overall agreement, drawn as a vertical line
    :param title: plot title
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.45 * len(table) + 1.5))
    err = [table["agreement"] - table["ci_low"], table["ci_high"] - table["agreement"]]
    ax.errorbar(table["agreement"], table[by], xerr=err, fmt="o", color="#2457D6", capsize=3)
    if overall is not None:
        ax.axvline(overall, color="#6B7280", linestyle="--", linewidth=1, label="all categories")
        ax.legend(loc="lower left")
    ax.invert_yaxis()
    ax.set_xlim(max(0.0, np.floor(10 * table["ci_low"].min()) / 10 - 0.1), 1)
    ax.set_xlabel("Share of vote pairs that agree (95% interval)")
    ax.set_title(title or f"Agreement by {by}")
    return ax


# #############################################################################
# Section 5: vote budget
# #############################################################################


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    upper = np.triu_indices(len(x), 1)
    sx = np.sign(x[:, None] - x[None, :])[upper]
    sy = np.sign(y[:, None] - y[None, :])[upper]
    return float((sx * sy).sum() / len(sx))


def get_settled_pairs(
    votes: pd.DataFrame, *, n_boot: int = 1000, seed: int = 0, level: float = 0.95, prior: float = 1.0
) -> pd.DataFrame:
    """
    Find the pairs whose order the full vote log settles.

    A pair is settled when the stronger contestant (by the full-data rating) is
    ahead in at least `level` of the bootstrap replicates. Pairs that are not
    settled are statistical ties, and asking a smaller sample to order them
    would be asking for noise.

    :param votes: vote log
    :param n_boot: number of bootstrap replicates
    :param seed: random seed
    :param level: share of replicates needed to call a pair settled
    :param prior: virtual tied games per pair
    :return: one row per pair with stronger, weaker, gap, share and settled
    """
    contestants = get_contestants(votes)
    samples = _bootstrap_samples(votes, contestants, n_boot, seed, prior)
    full = fit_bradley_terry(votes, contestants=contestants, prior=prior).reindex(contestants).to_numpy()
    rows = []
    for i, j in itertools.combinations(range(len(contestants)), 2):
        strong, weak = (i, j) if full[i] >= full[j] else (j, i)
        share = float((samples[:, strong] > samples[:, weak]).mean())
        rows.append(
            {
                "stronger": contestants[strong],
                "weaker": contestants[weak],
                "gap": full[strong] - full[weak],
                "share": share,
                "settled": share >= level,
            }
        )
    return pd.DataFrame(rows).sort_values("gap", ascending=False).reset_index(drop=True)


def _settled_index(settled: pd.DataFrame, contestants: List[str]) -> List[Tuple[int, int]]:
    index = {c: i for i, c in enumerate(contestants)}
    rows = settled[settled["settled"]]
    return [(index[s], index[w]) for s, w in zip(rows["stronger"], rows["weaker"])]


def _ranking_metrics(
    rating: np.ndarray, reference: np.ndarray, settled_index: List[Tuple[int, int]]
) -> Tuple[float, float, float, float]:
    top1 = float(rating.argmax() == reference.argmax())
    correct = [rating[s] > rating[w] for s, w in settled_index]
    settled_accuracy = float(np.mean(correct)) if correct else np.nan
    all_settled = float(all(correct)) if correct else np.nan
    return top1, settled_accuracy, all_settled, _kendall_tau(rating, reference)


def subsample_stability(
    votes: pd.DataFrame,
    budgets: Sequence[int],
    *,
    n_rep: int = 200,
    seed: int = 0,
    prior: float = 1.0,
    settled: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Measure how often a random subset of the votes recovers the full ranking.

    For each budget, `n_rep` subsets of that many votes are drawn without
    replacement and refitted. Each fit is compared with the ranking from all
    votes:

    - `top1`: share of subsets with the same first place
    - `settled_accuracy`: average share of settled pairs ordered correctly
    - `all_settled`: share of subsets that order every settled pair correctly
    - `kendall_tau`: average rank correlation with the full ranking

    :param votes: vote log
    :param budgets: subset sizes; sizes above the number of votes are skipped
    :param n_rep: subsets per budget
    :param seed: random seed
    :param prior: virtual tied games per pair
    :param settled: output of `get_settled_pairs()`, computed if None
    :return: one row per budget
    """
    contestants = get_contestants(votes)
    n = len(contestants)
    first, second, score = _encode_votes(votes, contestants)
    reference = np.log(_mm_strengths(_win_matrix(first, second, score, n, prior)))
    if settled is None:
        settled = get_settled_pairs(votes, seed=seed, prior=prior)
    settled_index = _settled_index(settled, contestants)
    rng = np.random.default_rng(seed)
    rows = []
    for budget in budgets:
        if budget > len(votes):
            continue
        metrics = []
        strength = None
        for _ in range(n_rep):
            idx = rng.choice(len(votes), budget, replace=False)
            strength = _mm_strengths(_win_matrix(first[idx], second[idx], score[idx], n, prior), tol=1e-8, start=strength)
            metrics.append(_ranking_metrics(np.log(strength), reference, settled_index))
        top1, accuracy, all_settled, tau = np.nanmean(np.array(metrics, dtype=float), axis=0)
        rows.append({"votes": budget, "top1": top1, "settled_accuracy": accuracy, "all_settled": all_settled, "kendall_tau": tau})
    return pd.DataFrame(rows)


def replay_pairing(
    votes: pd.DataFrame,
    *,
    strategies: Sequence[str] = ("random", "uncertain", "mixed"),
    max_votes: int = 800,
    step: int = 10,
    n_runs: int = 100,
    seed: int = 0,
    seed_votes_per_pair: int = 2,
    explore: float = 0.2,
    prior: float = 1.0,
    settled: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Replay the collected votes in different orders to compare ways of choosing pairs.

    Each run starts with `seed_votes_per_pair` random votes on every pair, then
    adds votes in batches of `step`, always taking real votes from the log:

    - "random": a random remaining vote, like random arena traffic.
    - "uncertain": a vote on the pair whose order is least certain, i.e. with the
      smallest z = |logit gap| * sqrt(n_ij * p * (1 - p)), where p is the
      predicted win probability and n_ij the votes on that pair so far.
    - "mixed": like "uncertain", but a random remaining vote with probability
      `explore`, so near-ties cannot absorb the whole budget.

    After each batch the ratings are refitted and compared with the ranking from
    all votes, with the same metrics as `subsample_stability()`.

    :param votes: vote log
    :param strategies: strategies to compare
    :param max_votes: stop each run at this many votes
    :param step: votes added between refits
    :param n_runs: runs per strategy, each with its own random order
    :param seed: random seed
    :param seed_votes_per_pair: random votes per pair before the strategy starts
    :param explore: share of random picks in the "mixed" strategy
    :param prior: virtual tied games per pair
    :param settled: output of `get_settled_pairs()`, computed if None
    :return: one row per (strategy, number of votes) with metrics averaged over runs
    """
    contestants = get_contestants(votes)
    n = len(contestants)
    first, second, score = _encode_votes(votes, contestants)
    reference = np.log(_mm_strengths(_win_matrix(first, second, score, n, prior)))
    if settled is None:
        settled = get_settled_pairs(votes, seed=seed, prior=prior)
    settled_index = _settled_index(settled, contestants)
    pair_of_vote = first * n + second
    pair_ids = np.unique(pair_of_vote)
    max_votes = min(max_votes, len(votes))
    traces = []
    for strategy in strategies:
        for run in range(n_runs):
            rng = np.random.default_rng([seed, run])
            pools = {p: list(rng.permutation(np.flatnonzero(pair_of_vote == p))) for p in pair_ids}
            wins = np.full((n, n), prior / 2)
            np.fill_diagonal(wins, 0.0)
            games = np.zeros((n, n))
            taken = 0

            def take(pair: int) -> None:
                v = pools[pair].pop()
                i, j, s = first[v], second[v], score[v]
                wins[i, j] += s
                wins[j, i] += 1 - s
                games[i, j] += 1
                games[j, i] += 1

            for pair in pair_ids:
                for _ in range(min(seed_votes_per_pair, len(pools[pair]))):
                    take(pair)
                    taken += 1
            strength = _mm_strengths(wins, tol=1e-6)
            traces.append((strategy, run, taken, *_ranking_metrics(np.log(strength), reference, settled_index)))
            while taken < max_votes:
                logit = np.log(strength)
                added = 0
                while added < step and taken < max_votes:
                    open_pairs = np.array([p for p in pair_ids if pools[p]])
                    if len(open_pairs) == 0:
                        break
                    if strategy == "random" or (strategy == "mixed" and rng.random() < explore):
                        sizes = np.array([len(pools[p]) for p in open_pairs], dtype=float)
                        pair = open_pairs[rng.choice(len(open_pairs), p=sizes / sizes.sum())]
                    else:
                        i, j = open_pairs // n, open_pairs % n
                        gap = logit[i] - logit[j]
                        prob = 1 / (1 + np.exp(-gap))
                        z = np.abs(gap) * np.sqrt(games[i, j] * prob * (1 - prob))
                        pair = open_pairs[rng.choice(np.flatnonzero(z <= z.min() + 1e-12))]
                    take(pair)
                    taken += 1
                    added += 1
                if added == 0:
                    break
                strength = _mm_strengths(wins, tol=1e-6, start=strength)
                traces.append((strategy, run, taken, *_ranking_metrics(np.log(strength), reference, settled_index)))
    trace = pd.DataFrame(
        traces, columns=["strategy", "run", "votes", "top1", "settled_accuracy", "all_settled", "kendall_tau"]
    )
    return (
        trace.groupby(["strategy", "votes"], sort=False)[["top1", "settled_accuracy", "all_settled", "kendall_tau"]]
        .mean()
        .reset_index()
    )


def simulate_vote_budget(
    gaps: Sequence[float],
    budgets: Sequence[int],
    *,
    n_contestants: int = 5,
    n_rep: int = 200,
    tie_prob: float = 0.0,
    seed: int = 0,
    prior: float = 1.0,
) -> pd.DataFrame:
    """
    Simulate how many random-pair votes it takes to order contestants a fixed gap apart.

    The contestants' true ratings are equally spaced by `gap` Elo points; votes go
    to uniformly random pairs, and a share `tie_prob` of votes are ties regardless
    of the pair, as real voters produce. This is the planning tool for Phase B,
    where decoding settings of one model are expected to be close.

    :param gaps: rating gaps between neighbouring contestants
    :param budgets: numbers of votes to try
    :param n_contestants: number of contestants
    :param n_rep: simulated arenas per (gap, budget)
    :param tie_prob: share of tie votes
    :param seed: random seed
    :param prior: virtual tied games per pair
    :return: one row per (gap, budget) with `top1`, `all_adjacent` (share of
        arenas that order every neighbouring pair correctly) and `kendall_tau`
    """
    rng = np.random.default_rng(seed)
    k = n_contestants
    pairs = np.array(list(itertools.combinations(range(k), 2)))
    rows = []
    for gap in gaps:
        true = gap * ((k - 1) / 2 - np.arange(k))
        for budget in budgets:
            stats = []
            for _ in range(n_rep):
                chosen = pairs[rng.integers(0, len(pairs), budget)]
                i, j = chosen[:, 0], chosen[:, 1]
                p_win = 1 / (1 + 10 ** ((true[j] - true[i]) / 400))
                score = (rng.random(budget) < p_win).astype(float)
                score[rng.random(budget) < tie_prob] = 0.5
                rating = np.log(_mm_strengths(_win_matrix(i, j, score, k, prior), tol=1e-8))
                adjacent = all(rating[m] > rating[m + 1] for m in range(k - 1))
                stats.append((rating.argmax() == 0, adjacent, _kendall_tau(rating, true)))
            top1, adjacent, tau = np.mean(np.array(stats, dtype=float), axis=0)
            rows.append({"gap": gap, "votes": budget, "top1": top1, "all_adjacent": adjacent, "kendall_tau": tau})
    return pd.DataFrame(rows)


def first_budget_reaching(
    df: pd.DataFrame, metric: str, level: float, *, by: Optional[str] = None
) -> Dict[object, Optional[int]]:
    """
    Return the smallest number of votes at which a metric reaches a level.

    :param df: output of `subsample_stability()`, `replay_pairing()` or
        `simulate_vote_budget()`
    :param metric: column to check, e.g. "top1"
    :param level: level to reach, e.g. 0.95
    :param by: column that splits the curves, e.g. "strategy" or "gap"
    :return: curve name (or "all") -> votes, None when the level is never reached
    """
    groups = df.groupby(by, sort=False) if by else [("all", df)]
    result = {}
    for name, rows in groups:
        reached = rows.loc[rows[metric] >= level, "votes"]
        result[name] = int(reached.min()) if len(reached) else None
    return result


def votes_per_pair_needed(gap: float, *, z: float = 1.96) -> float:
    """
    Return how many votes one pair needs before its win rate is significantly above 50%.

    Solves z * sqrt(p * (1 - p) / n) = p - 0.5 for n, where p is the win
    probability that the Elo gap implies. Ties would raise the number further.

    :param gap: rating gap in Elo points
    :param z: normal quantile of the test (1.96 for 95%)
    :return: votes needed on that pair
    """
    p = predict_win_prob(gap, 0.0)
    return z**2 * p * (1 - p) / (p - 0.5) ** 2


def audit_sample_size(
    pairs: pd.DataFrame,
    margins: Sequence[float] = (0.05, 0.075, 0.10),
    *,
    ties: bool = True,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Estimate how many human votes are needed to measure human-judge agreement to a given margin.

    Uses n = deff * p * (1 - p) * (1.96 / margin)^2, where p is the observed
    agreement and deff the design effect: the question-level bootstrap variance
    divided by the variance of a simple random sample of the same size. deff
    is above 1 when votes on the same question are correlated.

    :param pairs: output of `match_votes()` between humans and the judge
    :param margins: half-widths of the 95% interval, as fractions
    :param ties: keep pairs that contain a tie
    :param n_boot: number of bootstrap replicates
    :param seed: random seed
    :return: one row per margin with p, deff and the votes needed
    """
    data = pairs if ties else _drop_ties(pairs)
    agree, total = get_agreement(data, ties=True)
    p = agree / total
    rate, low, high = agreement_interval(data, ties=True, n_boot=n_boot, seed=seed)
    boot_se = (high - low) / (2 * 1.96)
    deff = max(1.0, boot_se**2 / (p * (1 - p) / total))
    rows = [
        {
            "margin": m,
            "agreement": p,
            "design_effect": deff,
            "votes_needed": int(np.ceil(deff * p * (1 - p) * (1.96 / m) ** 2)),
        }
        for m in margins
    ]
    return pd.DataFrame(rows)


def plot_stability(df: pd.DataFrame, *, title: str = "", ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot ranking stability against the number of votes.

    :param df: output of `subsample_stability()`
    :param title: plot title
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    curves = (
        ("top1", "Same first place", "#2457D6", "o"),
        ("settled_accuracy", "Settled pairs ordered correctly (mean)", "#0F766E", "s"),
        ("all_settled", "All settled pairs correct", "#D97706", "D"),
    )
    for column, label, color, marker in curves:
        ax.plot(df["votes"], df[column], marker=marker, color=color, label=label)
    ax.axhline(0.95, color="#6B7280", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of votes")
    ax.set_ylabel("Share of random subsets")
    ax.set_title(title or "How many votes until the ranking stops changing?")
    ax.legend(loc="lower right")
    return ax


def plot_replay(df: pd.DataFrame, *, metric: str = "settled_accuracy", ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot one stability metric against the number of votes for each pair-selection strategy.

    :param df: output of `replay_pairing()`
    :param metric: metric to plot
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    styles = {"random": ("#6B7280", "o"), "uncertain": ("#D97706", "D"), "mixed": ("#2457D6", "s")}
    names = {"random": "Random pairs", "uncertain": "Most uncertain pair", "mixed": "Most uncertain, 20% random"}
    for strategy, rows in df.groupby("strategy", sort=False):
        color, marker = styles.get(strategy, ("#0F766E", "^"))
        ax.plot(rows["votes"], rows[metric], color=color, marker=marker, markevery=10, label=names.get(strategy, strategy))
    ax.axhline(0.95, color="#6B7280", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of votes")
    labels = {
        "settled_accuracy": "Settled pairs ordered correctly (mean)",
        "top1": "Same first place",
        "all_settled": "All settled pairs correct",
        "kendall_tau": "Kendall tau with the full ranking",
    }
    ax.set_ylabel(labels.get(metric, metric))
    ax.set_title("Replaying the expert votes with different pair-selection strategies")
    ax.legend(loc="lower right")
    return ax


def plot_budget_by_gap(df: pd.DataFrame, *, metric: str = "all_adjacent", ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot simulated ranking accuracy against the number of votes, one line per rating gap.

    :param df: output of `simulate_vote_budget()`
    :param metric: metric to plot
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#D97706", "#2457D6", "#0F766E", "#6D28D9"]
    for k, (gap, rows) in enumerate(df.groupby("gap")):
        ax.plot(rows["votes"], rows[metric], marker="o", color=colors[k % 4], label=f"{gap:g} Elo points apart")
    ax.axhline(0.9, color="#6B7280", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of votes (random pairs, log scale)")
    ax.set_ylabel("Share of simulated arenas with the full order right")
    ax.set_title("Votes needed to order contestants that are close together")
    ax.legend(loc="lower right")
    return ax


# #############################################################################
# Section 6: ratings per group
# #############################################################################


def ratings_by_group(
    votes: pd.DataFrame,
    by: str = "category",
    *,
    n_boot: int = 300,
    seed: int = 0,
    prior: float = 1.0,
) -> pd.DataFrame:
    """
    Fit and bootstrap ratings separately for each value of a column, e.g. per category.

    :param votes: vote log
    :param by: column to split on
    :param n_boot: bootstrap replicates per group
    :param seed: random seed
    :param prior: virtual tied games per pair
    :return: long table, one row per (group, contestant), with the columns of
        `bootstrap_ratings()`
    """
    tables = []
    for value, group in votes.groupby(by):
        table = bootstrap_ratings(group, n_boot=n_boot, seed=seed, prior=prior)
        tables.append(table.rename_axis("contestant").reset_index().assign(**{by: value}))
    return pd.concat(tables, ignore_index=True)


def rank_correlation(a: pd.Series, b: pd.Series) -> float:
    """
    Return the Spearman rank correlation between two sets of ratings.

    :param a: ratings indexed by contestant
    :param b: ratings indexed by contestant
    :return: correlation over the contestants both contain
    """
    common = a.index.intersection(b.index)
    return float(np.corrcoef(a[common].rank(), b[common].rank())[0, 1])


def top_by_group(ratings: pd.DataFrame, by: str = "category") -> pd.DataFrame:
    """
    Return the leader of each group and how settled its first place is.

    :param ratings: output of `ratings_by_group()`
    :param by: the column the ratings were split on
    :return: one row per group with leader, its top1_share, runner_up and gap
    """
    rows = []
    for value, group in ratings.groupby(by, sort=False):
        group = group.sort_values("rating", ascending=False)
        rows.append(
            {
                by: value,
                "leader": group["contestant"].iloc[0],
                "top1_share": group["top1_share"].iloc[0],
                "runner_up": group["contestant"].iloc[1],
                "gap": group["rating"].iloc[0] - group["rating"].iloc[1],
            }
        )
    return pd.DataFrame(rows)


def plot_group_ratings(
    ratings: pd.DataFrame,
    by: str = "category",
    *,
    order: Optional[List[str]] = None,
    title: str = "",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Show ratings per group as a heatmap, with each contestant's rank in its cell.

    :param ratings: output of `ratings_by_group()`
    :param by: the column the ratings were split on
    :param order: column order; MT-Bench category order if None and `by` is "category"
    :param title: plot title
    :param ax: axes to draw on; a new figure is created if None
    :return: the axes
    """
    table = ratings.pivot(index="contestant", columns=by, values="rating")
    ranks = ratings.pivot(index="contestant", columns=by, values="rank")
    if order is None:
        order = [c for c in MT_BENCH_CATEGORIES if c in table.columns] if by == "category" else list(table.columns)
    rows = table.mean(axis=1).sort_values(ascending=False).index
    table, ranks = table.loc[rows, order], ranks.loc[rows, order]
    if ax is None:
        _, ax = plt.subplots(figsize=(1.1 * len(order) + 3, 0.6 * len(rows) + 1.5))
    spread = np.nanmax(np.abs(table.to_numpy() - 1000))
    image = ax.imshow(table.to_numpy(), cmap="RdBu", vmin=1000 - spread, vmax=1000 + spread, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    for i in range(len(rows)):
        for j in range(len(order)):
            if not np.isnan(ranks.iloc[i, j]):
                ax.text(j, i, f"{int(ranks.iloc[i, j])}", ha="center", va="center", fontsize=10)
    ax.figure.colorbar(image, ax=ax, label="Rating (Elo scale); number = rank")
    ax.set_title(title or f"Ratings by {by}")
    return ax


# #############################################################################
# Section 7: the whole study in one call
# #############################################################################


def run_study(
    votes: pd.DataFrame,
    *,
    arena_votes: Optional[pd.DataFrame] = None,
    n_boot: int = 1000,
    n_rep: int = 200,
    n_runs: int = 100,
    seed: int = 0,
) -> Dict[str, object]:
    """
    Run every analysis of the study on the MT-Bench vote log.

    The human reference is the expert votes, as in the MT-Bench paper; the
    authors' votes are only used in a robustness check. Rankings and the vote
    budget use turn 1; agreement is reported for both turns.

    :param votes: vote log from `build_vote_log()`
    :param arena_votes: our own votes from `load_arena_votes()`, if any
    :param n_boot: bootstrap replicates for ratings and intervals
    :param n_rep: random subsets or simulated arenas per budget
    :param n_runs: runs per strategy in the pairing replay
    :param seed: random seed
    :return: dict of tables and a `headline` dict of key numbers, read by
        `format_summary()`
    """
    experts = select_group(votes, "expert")
    gpt4 = select_group(votes, "gpt4_pair")
    authors = select_group(votes, "author")
    experts_t1 = experts[experts["turn"] == 1]
    gpt4_t1 = gpt4[gpt4["turn"] == 1]
    study: Dict[str, object] = {"n_votes": {"experts_t1": len(experts_t1), "gpt4_t1": len(gpt4_t1)}}
    # Q2: judge audit.
    judge_pairs = match_votes(experts, gpt4)
    expert_pairs = match_votes(experts)
    agreement = agreement_table(
        {"GPT-4 judge vs. experts": judge_pairs, "Experts vs. experts": expert_pairs},
        n_boot=n_boot,
        seed=seed,
    )
    study["agreement"] = agreement
    study["paper_check"] = compare_with_paper(agreement)
    judge_t1 = judge_pairs[judge_pairs["turn"] == 1]
    study["kappa"] = {
        "GPT-4 judge vs. experts": cohen_kappa(judge_t1),
        "Experts vs. experts": cohen_kappa(expert_pairs[expert_pairs["turn"] == 1]),
    }
    study["ties"] = tie_shares(votes)
    study["length_by_ratio"] = length_preference_by_ratio(
        {"Experts": (judge_t1, "winner_x"), "GPT-4 judge": (judge_t1, "winner_y")}
    )
    study["longer_share"] = {
        "Experts": longer_answer_share(judge_t1, winner_column="winner_x"),
        "GPT-4 judge": longer_answer_share(judge_t1, winner_column="winner_y"),
    }
    study["disagreement_longer"] = disagreement_length_share(judge_t1)
    study["win_shift"] = win_rate_shift(judge_t1)
    study["agreement_by_category"] = agreement_by_group(judge_t1, "category", ties=False, n_boot=n_boot, seed=seed)
    # Leaderboards and Q1: vote budget.
    expert_table = bootstrap_ratings(experts_t1, n_boot=n_boot, seed=seed)
    gpt4_table = bootstrap_ratings(gpt4_t1, n_boot=n_boot, seed=seed)
    study["expert_ratings"] = expert_table
    study["gpt4_ratings"] = gpt4_table
    settled = get_settled_pairs(experts_t1, n_boot=n_boot, seed=seed)
    study["settled"] = settled
    study["stability"] = subsample_stability(
        experts_t1, [50, 100, 150, 200, 300, 400, 600, 800, 1000, 1200], n_rep=n_rep, seed=seed, settled=settled
    )
    study["replay"] = replay_pairing(experts_t1, n_runs=n_runs, seed=seed, settled=settled)
    expert_tie_share = float((experts_t1["winner"] == "tie").mean())
    study["gap_budget"] = simulate_vote_budget(
        (25, 50, 100),
        (100, 200, 500, 1000, 2000, 5000, 10000, 20000),
        n_rep=n_rep,
        tie_prob=expert_tie_share,
        seed=seed,
    )
    study["audit_budget"] = audit_sample_size(judge_t1, n_boot=n_boot, seed=seed)
    # Q3: categories.
    n_boot_group = max(100, n_boot // 3)
    study["category_experts"] = ratings_by_group(experts_t1, "category", n_boot=n_boot_group, seed=seed)
    study["category_gpt4"] = ratings_by_group(gpt4_t1, "category", n_boot=n_boot_group, seed=seed)
    overall_experts = expert_table["rating"]
    category_gpt4 = study["category_gpt4"]
    rows = []
    for category, group in study["category_experts"].groupby("category"):
        judge_group = category_gpt4[category_gpt4["category"] == category]
        rows.append(
            {
                "category": category,
                "experts": rank_correlation(group.set_index("contestant")["rating"], overall_experts),
                "gpt4_judge": rank_correlation(judge_group.set_index("contestant")["rating"], gpt4_table["rating"]),
            }
        )
    study["category_correlation"] = pd.DataFrame(rows)
    # Robustness: turn 2 and the authors' votes.
    experts_t2 = experts[experts["turn"] == 2]
    turn2_table = bootstrap_ratings(experts_t2, n_boot=n_boot_group, seed=seed)
    with_authors = bootstrap_ratings(
        pd.concat([experts_t1, authors[authors["turn"] == 1]]), n_boot=n_boot_group, seed=seed
    )
    study["turn2_ratings"] = turn2_table
    study["robustness"] = {
        "turn2_vs_turn1": rank_correlation(turn2_table["rating"], overall_experts),
        "with_authors_vs_experts": rank_correlation(with_authors["rating"], overall_experts),
        "gpt4_vs_experts": rank_correlation(gpt4_table["rating"], overall_experts),
    }
    # Our own votes.
    if arena_votes is not None and len(arena_votes):
        arena_t1 = arena_votes[arena_votes["turn"] == 1]
        arena_pairs = {
            "Our voters vs. experts": match_votes(arena_t1, experts_t1),
            "Our voters vs. GPT-4 judge": match_votes(arena_t1, gpt4_t1),
        }
        study["arena"] = {
            "votes": len(arena_t1),
            "voters": arena_t1["judge_id"].nunique(),
            "agreement": agreement_table(arena_pairs, n_boot=n_boot, seed=seed),
        }
    else:
        study["arena"] = None
    study["headline"] = _headline(study)
    return study


def _headline(study: Dict[str, object]) -> Dict[str, object]:
    agreement = study["agreement"].set_index(["comparison", "turn", "ties"])
    ties = study["ties"].set_index(["group", "turn"])["tie_share"]
    shift = study["win_shift"]
    settled = study["settled"]
    stability = study["stability"]
    replay = study["replay"]
    gap_budget = study["gap_budget"]
    check = study["paper_check"]
    headline = {
        "paper_counts_match": int(check["same_count"].sum()),
        "paper_rates_match": int(check["same_rate"].sum()),
        "paper_cells": len(check),
        "agreement": {k: tuple(v) for k, v in agreement[["agreement", "ci_low", "ci_high", "total"]].iterrows()},
        "kappa": study["kappa"],
        "tie_share": {"experts": ties.get(("expert", 1), np.nan), "gpt4": ties.get(("gpt4_pair", 1), np.nan)},
        "longer_share": study["longer_share"],
        "disagreement_longer": study["disagreement_longer"],
        "self_shift": float(shift.loc["gpt-4", "shift"]) if "gpt-4" in shift.index else np.nan,
        "largest_other_shift": shift.drop(index="gpt-4", errors="ignore")["shift"].abs().max(),
        "same_order": study["robustness"]["gpt4_vs_experts"],
        "expert_order": list(study["expert_ratings"].index),
        "gpt4_order": list(study["gpt4_ratings"].index),
        "settled_pairs": int(settled["settled"].sum()),
        "all_pairs": len(settled),
        "unsettled": [f"{s} vs {w}" for s, w in settled.loc[~settled["settled"], ["stronger", "weaker"]].to_numpy()],
        "votes_top1_95": first_budget_reaching(stability, "top1", 0.95)["all"],
        "votes_settled_95": first_budget_reaching(stability, "settled_accuracy", 0.95)["all"],
        "votes_all_settled_90": first_budget_reaching(stability, "all_settled", 0.90)["all"],
        "max_subset": int(stability["votes"].max()),
        "replay_settled_95": first_budget_reaching(replay, "settled_accuracy", 0.95, by="strategy"),
        "replay_max": int(replay["votes"].max()),
        "gap_votes_90": first_budget_reaching(gap_budget, "all_adjacent", 0.90, by="gap"),
        "gap_max": int(gap_budget["votes"].max()),
        "votes_per_pair": {gap: votes_per_pair_needed(gap) for gap in (25, 50, 100)},
        "audit_budget": study["audit_budget"].set_index("margin")["votes_needed"].to_dict(),
        "design_effect": float(study["audit_budget"]["design_effect"].iloc[0]),
        "category_leaders_experts": top_by_group(study["category_experts"]),
        "category_leaders_gpt4": top_by_group(study["category_gpt4"]),
        "category_correlation": study["category_correlation"],
        "category_agreement": study["agreement_by_category"],
        "robustness": study["robustness"],
        "n_votes": study["n_votes"],
    }
    return headline


def _pct(value: float) -> str:
    return "n/a" if value is None or np.isnan(value) else f"{100 * value:.0f}%"


def format_summary(study: Dict[str, object]) -> str:
    """
    Write the key findings of `run_study()` as plain text, grouped by research question.

    The text is meant to be pasted into an email or the README, so every number
    comes with what it measures.

    :param study: output of `run_study()`
    :return: the summary text
    """
    h = study["headline"]
    a = h["agreement"]

    def agree(label: str, turn: int, ties: str) -> str:
        rate, low, high, total = a[(label, turn, ties)]
        return f"{_pct(rate)} [{_pct(low)}-{_pct(high)}], {int(total)} vote pairs"

    def votes_text(value: Optional[int], cap: int) -> str:
        return f"{value}" if value is not None else f"more than {cap}"

    lines = ["Pipeline check"]
    lines.append(
        f"- Our code reproduces the vote-pair counts of Table 5 of the MT-Bench paper in "
        f"{h['paper_counts_match']} of {h['paper_cells']} cells, and the agreement rates "
        f"(to the paper's rounding) in {h['paper_rates_match']} of {h['paper_cells']}."
    )
    lines += ["", "Leaderboards (turn 1, Bradley-Terry)"]
    lines.append(f"- Experts ({h['n_votes']['experts_t1']} votes): {' > '.join(h['expert_order'])}.")
    lines.append(
        f"- GPT-4 judge ({h['n_votes']['gpt4_t1']} votes): {' > '.join(h['gpt4_order'])}; "
        f"Spearman correlation with the expert ranking {h['same_order']:.2f}."
    )
    lines += ["", "Q1. How many votes does a stable ranking need?"]
    lines.append(
        f"- {h['settled_pairs']} of {h['all_pairs']} pairs are settled by all expert votes (same order in "
        "95% of bootstrap replicates)"
        + (f"; not settled: {', '.join(h['unsettled'])}." if h["unsettled"] else ".")
    )
    lines.append(
        "- Random subsets of the expert votes: the first place is stable (95% of subsets) from "
        f"{votes_text(h['votes_top1_95'], h['max_subset'])} votes; settled pairs are ordered correctly 95% "
        f"of the time from {votes_text(h['votes_settled_95'], h['max_subset'])} votes; every settled pair is "
        f"right in 90% of subsets from {votes_text(h['votes_all_settled_90'], h['max_subset'])} votes."
    )
    names = {"random": "random pairs", "uncertain": "most uncertain pair", "mixed": "most uncertain pair with 20% random"}
    replay = ", ".join(
        f"{names.get(name, name)} {votes_text(v, h['replay_max'])}" for name, v in h["replay_settled_95"].items()
    )
    lines.append(f"- Choosing the next pair (votes until 95% of settled pairs are right): {replay}.")
    lines += ["", "Q2. Does GPT-4 as a judge vote like human experts?"]
    lines.append(
        "- Agreement on turn 1, GPT-4 vs. experts: "
        f"{agree('GPT-4 judge vs. experts', 1, 'with ties')} counting ties; "
        f"{agree('GPT-4 judge vs. experts', 1, 'without ties')} without ties. Experts vs. experts: "
        f"{agree('Experts vs. experts', 1, 'with ties')}; {agree('Experts vs. experts', 1, 'without ties')}."
    )
    lines.append(
        f"- Cohen's kappa (turn 1, with ties): {h['kappa']['GPT-4 judge vs. experts']:.2f} GPT-4 vs. experts, "
        f"{h['kappa']['Experts vs. experts']:.2f} experts vs. experts. Turn 2, GPT-4 vs. experts: "
        f"{agree('GPT-4 judge vs. experts', 2, 'with ties')} counting ties."
    )
    lines.append(
        f"- Ties: experts call {_pct(h['tie_share']['experts'])} of turn-1 votes a tie, "
        f"GPT-4 {_pct(h['tie_share']['gpt4'])}."
    )
    (share_e, n_e), (share_g, n_g) = h["longer_share"]["Experts"], h["longer_share"]["GPT-4 judge"]
    share_d, n_d = h["disagreement_longer"]
    lines.append(
        f"- Length: on the same items, experts pick the longer answer in {_pct(share_e)} of {n_e} decided votes "
        f"and GPT-4 in {_pct(share_g)} of {n_g}. When the two pick different winners ({n_d} pairs), GPT-4's "
        f"pick is the longer answer {_pct(share_d)} of the time."
    )
    direction = "higher" if h["self_shift"] >= 0 else "lower"
    lines.append(
        f"- Self-preference: on the same items, GPT-4 as judge gives gpt-4 a win rate "
        f"{abs(100 * h['self_shift']):.1f} points {direction} than the experts do; the largest change for "
        f"any other model is {100 * h['largest_other_shift']:.1f} points."
    )
    cat = h["category_agreement"]
    lines.append(
        f"- Agreement by category (turn 1, without ties): highest in {cat['category'].iloc[0]} "
        f"({_pct(cat['agreement'].iloc[0])}), lowest in {cat['category'].iloc[-1]} ({_pct(cat['agreement'].iloc[-1])})."
    )
    lines += ["", "Q3. Does the winner change by category?"]
    leaders = h["category_leaders_experts"]
    flips = leaders[leaders["leader"] != h["expert_order"][0]]
    open_top = leaders[leaders["top1_share"] < 0.95]
    text = (
        f"- Experts, turn 1: the overall leader ({h['expert_order'][0]}) leads {len(leaders) - len(flips)} of "
        f"{len(leaders)} categories"
    )
    if len(flips):
        text += "; other leaders: " + ", ".join(
            f"{c} ({l}, first in {_pct(s)} of replicates)"
            for c, l, s in zip(flips["category"], flips["leader"], flips["top1_share"])
        )
    text += f". First place is settled (top-1 share of at least 95%) in {len(leaders) - len(open_top)} categories."
    lines.append(text)
    corr = h["category_correlation"]
    lines.append(
        f"- Spearman correlation between each category's ranking and the overall one: {corr['experts'].min():.2f} "
        f"to {corr['experts'].max():.2f} for the experts, {corr['gpt4_judge'].min():.2f} to "
        f"{corr['gpt4_judge'].max():.2f} for GPT-4."
    )
    rob = h["robustness"]
    lines += ["", "Robustness"]
    lines.append(
        f"- Spearman correlation with the turn-1 expert ranking: turn 2 {rob['turn2_vs_turn1']:.2f}; "
        f"experts plus the paper authors {rob['with_authors_vs_experts']:.2f}."
    )
    lines += ["", "What this means for Phase B"]
    gaps = "; ".join(
        f"{gap:g} Elo points apart: {votes_text(v, h['gap_max'])} votes "
        f"(about {h['votes_per_pair'][gap]:.0f} on one pair to separate it)"
        for gap, v in h["gap_votes_90"].items()
    )
    lines.append(
        "- Simulation with 5 contestants, random pairs and the experts' tie rate; votes until the full order is "
        f"right in 90% of arenas: {gaps}."
    )
    audit = ", ".join(f"within ±{100 * m:g} points: {n}" for m, n in h["audit_budget"].items())
    lines.append(
        f"- Human votes needed to measure judge-human agreement {audit} "
        f"(design effect {h['design_effect']:.2f})."
    )
    if study["arena"] is not None:
        arena = study["arena"]["agreement"].set_index(["comparison", "turn", "ties"])
        parts = []
        for label in ("Our voters vs. experts", "Our voters vs. GPT-4 judge"):
            key = (label, 1, "without ties")
            if key in arena.index and arena.loc[key, "total"] > 0:
                parts.append(f"{label.split(' vs. ')[1]} {_pct(arena.loc[key, 'agreement'])} ({int(arena.loc[key, 'total'])} pairs)")
        lines += ["", "Our own votes (pilot)"]
        lines.append(
            f"- {study['arena']['votes']} votes from {study['arena']['voters']} voters; agreement without ties with "
            + ("; ".join(parts) if parts else "no overlapping items yet")
            + "."
        )
    return "\n".join(lines)
