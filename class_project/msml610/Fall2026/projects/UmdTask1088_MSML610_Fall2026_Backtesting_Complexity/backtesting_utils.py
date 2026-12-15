"""Simulate selection bias under independent, zero-mean Gaussian returns."""

from typing import Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

TRADING_DAYS = 252
SEARCH_SIZES = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)


def annualized_sharpe(returns: np.ndarray) -> np.ndarray:
    """
    Compute a Sharpe ratio for each row of daily excess returns.
    """
    volatility = returns.std(axis=-1, ddof=1)
    if np.any(volatility == 0):
        raise ValueError("Sharpe is undefined for constant returns")
    return np.sqrt(TRADING_DAYS) * returns.mean(axis=-1) / volatility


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
