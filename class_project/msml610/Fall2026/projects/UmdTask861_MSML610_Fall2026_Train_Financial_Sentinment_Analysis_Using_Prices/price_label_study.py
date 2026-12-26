"""
Recompute the 2026 price-label study from the published derived data.

The package ships derived inputs, and neither article text nor prices:
- `data/price_label_test_ranks.csv.gz`: within-session ranks of labels and of
  model scores for every out-of-sample event
- `data/attribution_daily_counts.csv`: daily counts of large and calm moves
- `data/reversal_daily.csv`, `data/reversal_trades.csv`: simulated equity and
  trade returns of the reversal strategy
- `data/reversal_candidates.csv`: every stock that passes the price conditions of the
  reversal strategy, with its return, and whether the strategy selects it
- `data/price_label_study.json`, `data/reversal_study.json`: the numbers
  reported in the paper

Import as:

import price_label_study as plst
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_LOG = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"

# Column of the rank file -> name used in the paper.
MODELS = {
    "ridge_gap_ex": "Price-label ridge",
    "ridge_unseen_gap_ex": "Price-label ridge, unseen firms",
    "finbert_headline": "FinBERT (headline)",
    "lm": "Loughran-McDonald",
    "firm_gap_ex": "Firm average only",
    "ret1": "Previous-day return",
    "ret5": "Previous 5-day return",
}
LABELS = {
    "gap_ex": "Reaction: previous close to open",
    "o1_ex": "After the reaction: open to close",
}
# A session needs this many events for a meaningful cross-section.
MIN_EVENTS_PER_SESSION = 30

# #############################################################################
# Price-label comparison.
# #############################################################################


def load_ranks(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the within-session ranks and check their integrity.
    """
    path = Path(data_dir or DATA_DIR) / "price_label_test_ranks.csv.gz"
    # "NA" is a valid ticker, so only empty numeric cells count as missing.
    df = pd.read_csv(path, dtype={"symbol": str}, keep_default_na=False)
    ranks = [c for c in df.columns if c.endswith("_rank")]
    df[ranks] = df[ranks].apply(pd.to_numeric, errors="coerce")
    if df.duplicated(["symbol", "session"]).any():
        raise ValueError("Each (symbol, session) pair must appear once")
    return df


def load_reported(name: str, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load a JSON file with the reported numbers.

    :param name: `price_label_study`, `attribution_study`, or `human_review`
    """
    path = Path(data_dir or DATA_DIR) / f"{name}.json"
    return json.loads(path.read_text())


def daily_rank_ic(df: pd.DataFrame, score: str, label: str) -> pd.Series:
    """
    Compute the cross-sectional Spearman correlation in each session.

    Ranks are recomputed after dropping events where either value is missing,
    so the result equals the correlation computed from the raw values.

    :param df: output of `load_ranks()`
    :param score: model column without the `_rank` suffix
    :param label: label column without the `_rank` suffix
    :return: one rank correlation per session
    """
    cols = [f"{score}_rank", f"{label}_rank"]
    data = df[["session"] + cols].dropna()
    size = data.groupby("session")["session"].transform("size")
    data = data[size >= MIN_EVENTS_PER_SESSION]
    res = {
        session: np.corrcoef(group[cols].rank().to_numpy().T)[0, 1]
        for session, group in data.groupby("session")
        # A constant score has no defined correlation.
        if group[cols].nunique().min() > 1
    }
    return pd.Series(res, name=score, dtype=float)


def newey_west_tstat(values: Sequence[float], lag: int = 0) -> float:
    """
    Compute the t-statistic of the mean with Bartlett-weighted lags.

    :param values: time-ordered observations
    :param lag: number of lags, i.e., the label horizon in sessions minus one
    """
    x = np.asarray(values, dtype=float)
    if lag < 0 or len(x) <= lag + 1 or not np.isfinite(x).all():
        raise ValueError("Need finite observations and more of them than lags")
    centered = x - x.mean()
    variance = centered @ centered / len(x)
    for k in range(1, lag + 1):
        weight = 1 - k / (lag + 1)
        variance += 2 * weight * (centered[k:] @ centered[:-k]) / len(x)
    return float(x.mean() / np.sqrt(variance / len(x)))


def compare_models(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    Compare all the models on one label.

    :return: one row per model with mean IC, t-statistic, share of positive days
    """
    rows = []
    for score, name in MODELS.items():
        ic = daily_rank_ic(df, score, label)
        rows.append(
            {
                "model": name,
                "mean_rank_ic": ic.mean(),
                "t_stat": newey_west_tstat(ic),
                "positive_days": (ic > 0).mean(),
                "sessions": len(ic),
            }
        )
    return pd.DataFrame(rows).set_index("model")


# #############################################################################
# Move attribution.
# #############################################################################


def load_attribution_counts(data_dir: Optional[Path] = None) -> pd.DataFrame:
    path = Path(data_dir or DATA_DIR) / "attribution_daily_counts.csv"
    df = pd.read_csv(path, index_col="session")
    for kind in ("large", "calm"):
        nested = (df[f"{kind}_flagged"] <= df[f"{kind}_with_news"]) & (
            df[f"{kind}_with_news"] <= df[kind]
        )
        if not nested.all():
            raise ValueError(f"Inconsistent counts for {kind} moves")
    return df


def attribution_rates(counts: pd.DataFrame) -> Dict[str, float]:
    """
    Compute explained, unexplained and false-attribution rates.
    """
    total = counts.sum()
    explained = total["large_flagged"] / total["large"]
    return {
        "large_moves": int(total["large"]),
        "large_with_news": total["large_with_news"] / total["large"],
        "calm_with_news": total["calm_with_news"] / total["calm"],
        "explained": explained,
        "unexplained": 1 - explained,
        "false_attribution": total["calm_flagged"] / total["calm"],
    }


def bootstrap_rates(
    counts: pd.DataFrame, *, draws: int = 2000, seed: int = 610
) -> pd.DataFrame:
    """
    Compute 95% intervals by resampling whole sessions.

    Moves on the same day share market news, so sessions are the sampling unit.
    """
    rng = np.random.default_rng(seed)
    samples = [
        attribution_rates(
            counts.iloc[rng.integers(0, len(counts), len(counts))]
        )
        for _ in range(draws)
    ]
    rates = pd.DataFrame(samples).drop(columns="large_moves")
    return rates.quantile([0.025, 0.975]).T.set_axis(["low", "high"], axis=1)


# #############################################################################
# Figures.
# #############################################################################

_BLUE, _ORANGE, _GRAY = "#2a6fbb", "#d9822b", "#8a8f98"


def _strip(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def plot_model_comparison(
    gap: pd.DataFrame, after: pd.DataFrame
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot mean IC with 95% intervals before and after the opening reaction.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
    y = np.arange(len(gap))[::-1]
    for table, color, marker, shift, name in (
        (gap, _BLUE, "o", 0.14, "Reaction (close to open)"),
        (after, _ORANGE, "s", -0.14, "After the reaction (open to close)"),
    ):
        mean = table["mean_rank_ic"]
        half = 1.96 * (mean / table["t_stat"]).abs()
        ax.errorbar(
            mean,
            y + shift,
            xerr=half,
            fmt=marker,
            color=color,
            capsize=2,
            markersize=5,
            label=name,
        )
    ax.axvline(0, color=_GRAY, linewidth=0.8)
    ax.set_yticks(y, gap.index)
    ax.set_xlabel("Mean daily rank correlation, 95% interval")
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2
    )
    _strip(ax)
    return fig, ax


def plot_cumulative_ic(
    df: pd.DataFrame, scores: Sequence[str], label: str = "gap_ex"
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot the running sum of daily ICs, where a steady slope means stability.
    """
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    styles = [(_BLUE, "-"), (_ORANGE, "--"), (_GRAY, "-."), ("#3a8f5c", ":")]
    for score, (color, style) in zip(scores, styles):
        ic = daily_rank_ic(df, score, label).cumsum()
        ax.plot(
            pd.to_datetime(ic.index),
            ic.to_numpy(),
            color=color,
            linestyle=style,
            linewidth=1.8,
            label=MODELS[score],
        )
    ax.axhline(0, color=_GRAY, linewidth=0.8)
    ax.set_ylabel("Cumulative daily rank correlation")
    ax.legend(frameon=False)
    _strip(ax)
    return fig, ax


def plot_attribution(
    reported: Dict[str, Any],
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot explained share by move size and by month.
    """
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.2), layout="constrained", sharey=True
    )
    size = reported["by_threshold"]
    month = reported["by_month"]
    labels = [f"{k} sd" for k in size], [
        pd.Timestamp(m).strftime("%b") for m in month
    ]
    for ax, names, rows, title in zip(
        axes, labels, (size, month), ("Minimum move size", "Month of 2026")
    ):
        values = [100 * row["explained"] for row in rows.values()]
        bars = ax.bar(names, values, color=_BLUE, width=0.65)
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
        ax.set_xlabel(title)
        _strip(ax)
    axes[0].set_ylabel("Explained large moves (%)")
    return fig, axes


# #############################################################################
# Reversal strategy.
# #############################################################################


def load_reversal(
    data_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the simulated daily equity and the trades of the reversal strategy.
    """
    folder = Path(data_dir or DATA_DIR)
    daily = pd.read_csv(
        folder / "reversal_daily.csv", parse_dates=["session"]
    ).set_index("session")
    trades = pd.read_csv(
        folder / "reversal_trades.csv", parse_dates=["entry_date", "exit_date"]
    )
    return daily, trades


def reversal_summary(
    daily: pd.DataFrame, trades: pd.DataFrame, start: float = 100_000.0
) -> Dict[str, float]:
    """
    Compute return, drawdown, and trade statistics from the daily equity.
    """
    equity = daily["strategy"]
    peak = equity.cummax().clip(lower=start)
    return {
        "total_return_pct": 100 * (equity.iloc[-1] / start - 1),
        "spy_return_pct": 100 * (daily["spy"].iloc[-1] / start - 1),
        "max_drawdown_pct": 100 * (equity / peak - 1).min(),
        "trades": len(trades),
        "win_rate_pct": 100 * (trades["return_pct"] > 0).mean(),
        "mean_trade_pct": trades["return_pct"].mean(),
    }


def load_candidates(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the stocks that pass the price conditions, with the selected ones marked.
    """
    path = Path(data_dir or DATA_DIR) / "reversal_candidates.csv"
    # "NA" is a valid ticker.
    return pd.read_csv(path, keep_default_na=False)


def same_day_random_test(
    candidates: pd.DataFrame, *, draws: int = 5000, seed: int = 610
) -> Dict[str, float]:
    """
    Compare the selected stocks with random candidates of the same mornings.

    Each draw keeps the number of signals of every morning, so market moves and
    the timing of the strategy cancel out and only the choice of stocks is tested.

    :param candidates: output of `load_candidates()`
    :return: observed mean return, mean of the random draws, one-sided p-value
    """
    rng = np.random.default_rng(seed)
    groups = [
        (group["return_pct"].to_numpy(), int(group["selected"].sum()))
        for _, group in candidates.groupby("entry_date")
        if group["selected"].any()
    ]
    size = sum(k for _, k in groups)
    observed = candidates.loc[candidates["selected"] == 1, "return_pct"].mean()
    random = np.array(
        [
            sum(rng.permutation(values)[:k].sum() for values, k in groups)
            / size
            for _ in range(draws)
        ]
    )
    return {
        "observed_mean_pct": float(observed),
        "random_mean_pct": float(random.mean()),
        "p_one_sided": float((1 + (random >= observed).sum()) / (draws + 1)),
    }


def plot_reversal(
    daily: pd.DataFrame, reported: Dict[str, Any]
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot the return after the open by sentiment group, and simulated equity.
    """
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.5]},
    )
    groups = reported["after_open_5_sessions"]["excess_return_pct_by_quintile"]
    bars = axes[0].bar(
        ["Low", "2", "3", "4", "High"], groups, color=_BLUE, width=0.65
    )
    axes[0].bar_label(bars, fmt="%+.2f", fontsize=8, padding=2)
    axes[0].axhline(0, color=_GRAY, linewidth=0.8)
    axes[0].margins(y=0.15)
    axes[0].set_xlabel("Accumulated sentiment group")
    axes[0].set_ylabel("Five-session return minus SPY (%)")
    for column, name, color, style in (
        ("strategy", "Reversal strategy", _BLUE, "-"),
        ("spy", "SPY", _GRAY, "--"),
    ):
        axes[1].plot(
            daily.index,
            daily[column] / 1000,
            color=color,
            linestyle=style,
            linewidth=1.8,
            label=name,
        )
    axes[1].set_ylabel("Simulated capital ($1,000)")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[1].legend(frameon=False)
    for ax in axes:
        _strip(ax)
    return fig, axes
