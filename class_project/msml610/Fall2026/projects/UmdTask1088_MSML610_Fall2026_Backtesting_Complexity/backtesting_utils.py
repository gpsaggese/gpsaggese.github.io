"""Measure Sharpe ratios and study selection bias in backtests."""

from math import ceil, comb
from pathlib import Path
from typing import Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

TRADING_DAYS = 252
SEARCH_SIZES = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
FACTOR_POOL_SIZES = (1, 2, 5, 10, 20, 50, 100, 200, 300, 360)


def annualized_sharpe(returns: np.ndarray) -> np.ndarray:
    """
    Compute a Sharpe ratio for each row of daily excess returns.
    """
    volatility = returns.std(axis=-1, ddof=1)
    if np.any(volatility == 0):
        raise ValueError("Sharpe is undefined for constant returns")
    return np.sqrt(TRADING_DAYS) * returns.mean(axis=-1) / volatility


def load_factor_returns(path: Path) -> pd.DataFrame:
    """Read daily net returns with trading dates as rows and factors as columns."""
    # Convert the original decimal strings once to preserve close scores.
    returns = pd.read_csv(
        path,
        index_col="trddt",
        parse_dates=["trddt"],
        date_format="%Y%m%d",
        dtype=str,
    ).astype(float)
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("Trading dates must be unique and increasing")
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Daily net returns must be finite")
    return returns


def factor_sharpes(returns: pd.DataFrame) -> pd.Series:
    """Compute one annualized Sharpe per factor for the supplied dates."""
    # annualized_sharpe expects the trading days along the last axis.
    scores = annualized_sharpe(returns.to_numpy().T)
    return pd.Series(scores, index=returns.columns, name="sharpe")


def training_representatives(training: pd.DataFrame) -> pd.Series:
    """Map each factor to the first name with exactly the same daily returns."""
    first_name = {}
    representatives = {}
    for factor in sorted(training.columns):
        path = tuple(training[factor])
        representatives[factor] = first_name.setdefault(path, factor)
    return pd.Series(representatives, name="representative").rename_axis("factor")


def correlation_summary(training: pd.DataFrame) -> dict:
    """Summarize signed Pearson correlations, counting each pair once."""
    corr = training.corr().to_numpy()
    pairs = corr[np.triu_indices_from(corr, k=1)]
    return {
        "factors": training.shape[1],
        "pairs": len(pairs),
        "median_rho": np.median(pairs),
        "rho_ge_0.90": (pairs >= 0.90).sum(),
        "rho_le_-0.90": (pairs <= -0.90).sum(),
    }


def winner_probabilities(
    train_scores: pd.Series, sizes: Sequence[int]
) -> pd.DataFrame:
    """Give each factor's chance of winning a uniform subset of each size."""
    # Stable sorting breaks exact ties by factor name, even for duplicate paths.
    ranked = train_scores.sort_index().sort_values(ascending=False, kind="stable")
    m = len(ranked)
    weights = {}
    for n in sizes:
        if not 1 <= n <= m:
            raise ValueError(f"Pool size must be between 1 and {m}")
        total = comb(m, n)
        # Rank r wins if all n - 1 other factors rank below it.
        weights[n] = [comb(m - r, n - 1) / total for r in range(1, m + 1)]
    return pd.DataFrame.from_dict(
        weights, orient="index", columns=ranked.index
    ).rename_axis("N")


def circular_block_indices(
    n_days: int, block_size: int, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw consecutive days with replacement, wrapping within one period."""
    blocks = ceil(n_days / block_size)
    starts = rng.integers(n_days, size=(draws, blocks))
    days = starts[:, :, None] + np.arange(block_size)
    # Trim only the last block, so every resample has the original length.
    return days.reshape(draws, -1)[:, :n_days] % n_days


def bootstrap_winners(
    training: pd.DataFrame, day_indices: np.ndarray
) -> pd.DataFrame:
    """Compare each resampled winner with its own original training score."""
    # With alphabetical columns, argmax breaks ties as in winner_probabilities.
    panel = training.sort_index(axis=1)
    original = factor_sharpes(panel)
    returns = panel.to_numpy()
    records = []
    for days in day_indices:
        scores = annualized_sharpe(returns[days].T)
        j = scores.argmax()
        records.append((panel.columns[j], scores[j], original.iloc[j]))
    results = pd.DataFrame(
        records, columns=["factor", "bootstrap_sharpe", "original_sharpe"],
        index=pd.RangeIndex(1, len(records) + 1, name="draw"),
    )
    results["optimism"] = results["bootstrap_sharpe"] - results["original_sharpe"]
    return results


def plot_training_search(curve: pd.DataFrame) -> Figure:
    """Show the mean in-sample Sharpe of the winner across all subsets."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=0.09, right=0.77, top=0.77, bottom=0.17)
    fig.text(
        0.09, 0.90, "How much does a wider search lift the backtest?",
        fontsize=16, weight="bold", color="#162C41",
    )
    fig.text(
        0.09, 0.83, f"2020–2022  /  {curve.index[-1]} eligible factors  /  Mean winning Sharpe (annualized)",
        fontsize=11, color="#4C6376",
    )
    for pool, color in (("CSI500", "#1D4C79"), ("CSI1000", "#008477")):
        scores = curve[pool]
        ax.plot(curve.index, scores, "o-", color=color, linewidth=2, markersize=5)
        ax.annotate(
            f"CSI {pool[3:]}   {scores.iloc[-1]:.3f}",
            (curve.index[-1], scores.iloc[-1]),
            xytext=(10, 0), textcoords="offset points",
            va="center", color=color, weight="bold",
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, curve.index[-1]])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    ax.margins(x=0.015, y=0.08)
    ax.set_xlabel("Candidate factors (N, log scale)", labelpad=8)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E0E7EC")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BCCBD6")
    return fig


def plot_duplicate_effect(comparison: pd.DataFrame) -> Figure:
    """Show both training curves and their difference at matching search sizes."""
    fig, (levels, shifts) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.19, wspace=0.26)
    fig.suptitle(
        "Do duplicate factors change the winning Sharpe?",
        x=0.07, y=0.96, ha="left", weight="bold", color="#162C41", fontsize=16,
    )
    levels.set_title("Mean training Sharpe", loc="left", weight="bold")
    shifts.set_title("Change after removing copies", loc="left", weight="bold")
    shifts.axhline(0, color="#8294A1", linewidth=1)
    for pool, color in (("CSI500", "#1D4C79"), ("CSI1000", "#008477")):
        rows = comparison.loc[pool]
        label = f"CSI {pool[3:]}"
        levels.plot(rows.index, rows["all"], color=color, label=label, lw=2)
        levels.plot(rows.index, rows["unique"], "o", mfc="white", color=color)
        shifts.plot(rows.index, rows["change"], "o-", color=color, markersize=4)
        peak = rows["change"].abs().idxmax()
        change = rows.at[peak, "change"]
        at_end = peak == rows.index[-1]
        shifts.annotate(
            f"{change:+.4f} at N={peak}", (peak, change),
            xytext=(-4 if at_end else 4, 9), textcoords="offset points",
            ha="right" if at_end else "left", color=color, weight="bold",
        )
    levels.legend(loc="upper left", frameon=False)
    shifts.margins(y=0.15)
    shifts.yaxis.set_major_locator(MultipleLocator(0.005))
    shifts.yaxis.set_major_formatter(StrMethodFormatter("{x:+.3f}"))
    for axis in (levels, shifts):
        axis.set_xscale("log")
        axis.set_xticks([1, 2, 5, 10, 20, 50, 100, 300])
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        axis.minorticks_off()
        axis.set_xlabel("Candidate factors (N, log scale)")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E0E7EC")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#BCCBD6")
    fig.text(
        0.07, 0.03, "2020–2022  /  Lines on the left use all 360 factors. "
        "Circles keep one factor per distinct training return path.",
        color="#4C6376", fontsize=10,
    )
    return fig


def select_winners(
    in_sample: np.ndarray, out_of_sample: np.ndarray, sizes: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Score the in-sample winner of each nested pool on both periods.

    Rows are independent experiments. A column refers to the same strategy
    in each period. Ties go to the earliest candidate in the pool.
    """
    if in_sample.ndim != 2 or in_sample.shape != out_of_sample.shape:
        raise ValueError("Expected matching trials-by-strategies matrices")
    if not 1 <= min(sizes) <= max(sizes) <= in_sample.shape[1]:
        raise ValueError("Search sizes must fit the available candidates")
    winners = np.column_stack(
        [in_sample[:, :size].argmax(axis=1) for size in sizes]
    )
    rows = np.arange(len(in_sample))[:, None]
    return in_sample[rows, winners], out_of_sample[rows, winners]


def simulate_search(
    sizes: Sequence[int],
    *,
    trials: int,
    train_days: int,
    test_days: int,
    seed: int,
) -> pd.DataFrame:
    """
    Estimate the mean winner's Sharpe and paired gap across independent trials.

    Under the Gaussian null, sqrt(T) * mean / sample_std follows Student's
    t with T-1 degrees of freedom. Sampling that statistic directly avoids
    storing a time series for every candidate. Each trial draws independent
    scores for both periods, then reuses them at every search size.
    """
    if trials < 2 or min(train_days, test_days) < 4:
        raise ValueError("Use at least two trials and four days per period")
    if len(sizes) == 0 or min(sizes) < 1:
        raise ValueError("At least one positive search size is required")
    train_seed, test_seed = np.random.SeedSequence(seed).spawn(2)
    train_rng = np.random.default_rng(train_seed)
    test_rng = np.random.default_rng(test_seed)
    selected_is = np.empty((trials, len(sizes)))
    selected_oos = np.empty_like(selected_is)
    batch_size = 64
    for start in range(0, trials, batch_size):
        stop = min(start + batch_size, trials)
        shape = (stop - start, max(sizes))
        scores_is = train_rng.standard_t(train_days - 1, size=shape)
        scores_oos = test_rng.standard_t(test_days - 1, size=shape)
        scores_is *= np.sqrt(TRADING_DAYS / train_days)
        scores_oos *= np.sqrt(TRADING_DAYS / test_days)
        selected_is[start:stop], selected_oos[start:stop] = select_winners(
            scores_is, scores_oos, sizes
        )
    # Pair the two scores before estimating uncertainty in the difference.
    gap = selected_is - selected_oos
    mean_gap = gap.mean(axis=0)
    half_width = 1.96 * gap.std(axis=0, ddof=1) / np.sqrt(trials)
    return pd.DataFrame(
        {
            "N": sizes,
            "mean_is": selected_is.mean(axis=0),
            "mean_oos": selected_oos.mean(axis=0),
            "mean_gap": mean_gap,
            "ci_low": mean_gap - half_width,
            "ci_high": mean_gap + half_width,
        }
    ).set_index("N")


def fit_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Compare two descriptive least-squares fits on the same grid of pool sizes.
    """
    log_n = np.log(summary.index.to_numpy())
    gap = summary["mean_gap"].to_numpy()
    fits = []
    for name, x in (("log N", log_n), ("sqrt(log N)", np.sqrt(log_n))):
        slope, intercept = np.polyfit(x, gap, deg=1)
        errors = gap - (intercept + slope * x)
        fits.append(
            {
                "model": name,
                "intercept": intercept,
                "slope": slope,
                "R2": 1 - np.sum(errors**2) / np.sum((gap - gap.mean()) ** 2),
                "RMSE": np.sqrt(np.mean(errors**2)),
            }
        )
    return pd.DataFrame(fits).set_index("model")


def plot_search(
    summary: pd.DataFrame, fits: pd.DataFrame, *, trials: int
) -> Figure:
    """
    Plot the selected scores and the mean paired gap with pointwise intervals.
    """
    fig, (scores, gaps) = plt.subplots(1, 2, figsize=(12, 5.3), sharey=True)
    fig.subplots_adjust(
        left=0.075, right=0.98, top=0.79, bottom=0.2, wspace=0.13
    )
    navy, teal, orange = "#173B60", "#007D74", "#BA501C"
    fig.text(
        0.075,
        0.925,
        "How much does searching inflate a backtest?",
        fontsize=18,
        weight="bold",
        color="#162C41",
    )
    fig.text(
        0.075,
        0.86,
        f"Zero true Sharpe for every strategy  /  {trials:,} simulations per search size",
        fontsize=11,
        color="#4C6376",
    )
    counts = summary.index.to_numpy()
    scores.plot(counts, summary["mean_is"], "o-", color=navy, label="In sample")
    scores.plot(
        counts, summary["mean_oos"], "o-", color=teal, label="Out of sample"
    )
    scores.set_title("Selected strategy", loc="left", weight="bold")
    scores.set_ylabel("Annualized Sharpe ratio")
    gaps.set_title(
        "In-sample minus out-of-sample Sharpe", loc="left", weight="bold"
    )
    grid = np.geomspace(counts.min(), counts.max(), 201)
    for model, predictor, color, style in (
        ("log N", np.log(grid), orange, "--"),
        ("sqrt(log N)", np.sqrt(np.log(grid)), teal, "-"),
    ):
        fit = fits.loc[model]
        fitted = fit["intercept"] + fit["slope"] * predictor
        gaps.plot(grid, fitted, style, color=color, linewidth=2, label=model)
    gaps.errorbar(
        counts,
        summary["mean_gap"],
        yerr=summary["ci_high"] - summary["mean_gap"],
        fmt="o",
        color=navy,
        capsize=3,
        markersize=4,
        label="Mean gap (95% CI)",
    )
    for axis in (scores, gaps):
        axis.set_xscale("log")
        axis.set_xticks([1, 10, 100, 1000, 10000])
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.minorticks_off()
        axis.set_xlabel("Strategies tested (N, log scale)")
        axis.grid(axis="y", color="#E0E7EC")
        axis.axhline(0, color="#8095A5", linewidth=0.9, zorder=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#BCCBD6")
        axis.legend(loc="upper left", frameon=False, fontsize=10)
    fig.text(
        0.075,
        0.035,
        "Intervals describe Monte Carlo uncertainty in the mean gap at each N.",
        color="#4C6376",
        fontsize=10,
    )
    return fig
