"""
llm_arena_utils.py

Code behind the LLM Arena notebooks.

- Section 1 turns MT-Bench judgments into the two tables everything else reads:
  an answer bank (one row per contestant answer) and a vote log (one row per
  pairwise vote, cast by a human or by an LLM judge).
- Section 2 fits Bradley-Terry ratings to a vote log and bootstraps confidence
  intervals.

A contestant is just a string. In Phase A it is an MT-Bench model name; in
Phase B it will be a "<model>|<decoding setting>" id, and the same functions
apply unchanged.

Import as:

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils
"""

import logging
import os
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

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


def _mm_strengths(wins: np.ndarray, max_iter: int, tol: float) -> np.ndarray:
    games = wins + wins.T
    total_wins = wins.sum(axis=1)
    strength = np.ones(len(wins))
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
    n = len(contestants)
    first, second, score = _encode_votes(votes, contestants)
    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, n))
    for k in range(n_boot):
        idx = rng.integers(0, len(votes), len(votes))
        wins = _win_matrix(first[idx], second[idx], score[idx], n, prior)
        samples[k] = 1000 + 400 * np.log10(_mm_strengths(wins, 10000, 1e-10))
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
