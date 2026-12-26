"""Measure Sharpe ratios and study selection bias in backtests."""

from math import ceil, comb
from pathlib import Path
from statistics import NormalDist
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


def centered_maxima(
    centered: dict[str, pd.DataFrame], day_indices: np.ndarray
) -> pd.DataFrame:
    """Use the same blocks in each centered panel, one maximum per draw."""
    return pd.DataFrame({
        pool: bootstrap_winners(panel, day_indices)["bootstrap_sharpe"]
        for pool, panel in centered.items()
    })


def search_gaps(
    weights: dict[str, pd.DataFrame],
    train_sharpe: pd.DataFrame,
    later_sharpe: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate each training-selected factor at its original win probability."""
    curves = {}
    for pool, probs in weights.items():
        # Training fixes both the eligible names and their selection weights.
        names = probs.columns
        train = probs.dot(train_sharpe.loc[names, pool])
        later = probs.dot(later_sharpe.loc[names, pool])
        gap = train - later
        curves[pool] = pd.DataFrame(
            {
                "train_sharpe": train,
                "oos_sharpe": later,
                "gap": gap,
                "train_gain": train - train.loc[1],
                "oos_gain": later - later.loc[1],
                "incremental_gap": gap - gap.loc[1],
            }
        )
    return pd.concat(curves, names=["universe", "N"])


def compare_duplicate_paths(
    curves: pd.DataFrame, unique_curves: pd.DataFrame
) -> pd.DataFrame:
    """Match search sizes available both before and after training deduplication."""
    comparison = pd.DataFrame(
        {
            "all": curves.loc[unique_curves.index, "oos_sharpe"],
            "unique": unique_curves["oos_sharpe"],
        }
    )
    comparison["change"] = comparison["unique"] - comparison["all"]
    return comparison


def block_mean_se(centered: np.ndarray, block_size: int) -> np.ndarray:
    """Compute the exact conditional SD of each circular bootstrap mean."""
    n_days, n_factors = centered.shape
    count, tail = divmod(n_days, block_size)
    # Prefix sums give the block sum at every possible circular start.
    extended = np.vstack([np.zeros(n_factors), centered, centered[:block_size]])
    sums = extended.cumsum(axis=0)
    full_blocks = sums[block_size : block_size + n_days] - sums[:n_days]
    tail_blocks = sums[tail : tail + n_days] - sums[:n_days]
    # Starts are independent draws from the finite set of n_days positions.
    variance = count * full_blocks.var(axis=0) + tail_blocks.var(axis=0)
    return np.sqrt(variance) / n_days


def joint_mean_test(
    validation: pd.DataFrame,
    *,
    block_size: int,
    draws: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Test for positive means using one joint bootstrap maximum per draw."""
    values = validation.to_numpy()
    means = values.mean(axis=0)
    centered = values - means
    se = block_mean_se(centered, block_size)
    if np.any(se == 0):
        raise ValueError("A zero block standard error makes the test undefined")
    observed = means / se
    # One date sequence per draw, shared across all factors and both pools.
    days = circular_block_indices(len(values), block_size, draws, rng)
    null_stats = np.array([centered[idx].mean(axis=0) for idx in days]) / se
    maxima = null_stats.max(axis=1)
    raw_hits = (null_stats >= observed).sum(axis=0)
    joint_hits = (maxima[:, None] >= observed).sum(axis=0)
    return pd.DataFrame(
        {
            "mean_daily": means,
            "block_se": se,
            "statistic": observed,
            "raw_hits": raw_hits,
            "joint_hits": joint_hits,
            "p_raw": (1 + raw_hits) / (draws + 1),
            "p_adjusted": (1 + joint_hits) / (draws + 1),
        },
        index=validation.columns,
    )


def rademacher_bound(training: pd.DataFrame) -> dict:
    """Return Massart's upper bound for the fixed daily net return paths."""
    days, candidates = training.shape
    rms = np.sqrt((training ** 2).mean(axis=0))
    multiplier = np.sqrt(2 * np.log(candidates) / days)
    max_rms_bps = 10_000 * rms.max()
    return {
        "days": days,
        "candidates": candidates,
        "max_rms_field": rms.idxmax(),
        "max_rms_bps": max_rms_bps,
        "multiplier": multiplier,
        "bound_bps": max_rms_bps * multiplier,
    }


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


def plot_null_maxima(maxima: pd.DataFrame, observed: pd.Series) -> Figure:
    """Show where each original training winner sits in the zero-mean search."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True,
                             layout="constrained")
    bins = np.histogram_bin_edges(maxima.to_numpy(), bins=34)
    for ax, pool in zip(axes, maxima):
        scores = maxima[pool]
        actual = observed[pool]
        share = (scores >= actual).mean()
        ax.hist(scores, bins=bins, color="#487797", edgecolor="white", lw=0.6)
        ax.axvline(actual, lw=2, color="#B34C23", label=f"Observed {actual:.3f}")
        ax.set_title(f"CSI {pool[3:]}   ·   {share:.2%} at or above observed",
                     loc="left", weight="bold", fontsize=12)
        ax.set_xlabel("Highest annualized Sharpe among 360 factors")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("Bootstrap draws")
    fig.suptitle("How high can a zero-mean search score?", weight="bold",
                 fontsize=15, color="#162C41")
    return fig


def plot_validation_search(curves: pd.DataFrame) -> Figure:
    """Compare the training winners' mean Sharpe in the two periods."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.935, top=0.73, bottom=0.18, wspace=0.24)
    fig.text(
        0.075, 0.91, "How much of the training gain carried forward?",
        weight="bold", color="#162C41", fontsize=17,
    )
    axes[0].set_ylabel("Mean annualized Sharpe of the winner")
    for ax, pool in zip(axes, ("CSI500", "CSI1000")):
        rows = curves.loc[pool]
        ax.set_title(f"CSI {pool[3:]}", loc="left", weight="bold", pad=10)
        for column, label, color, marker in (
            ("train_sharpe", "Training 2020–2022", "#1D4C79", "o"),
            ("oos_sharpe", "Validation 2023–2024", "#B34C23", "s"),
        ):
            scores = rows[column]
            ax.plot(rows.index, scores, marker=marker, ms=4, lw=2,
                    color=color, label=label)
            ax.annotate(
                f"{scores.iloc[-1]:.3f}", (rows.index[-1], scores.iloc[-1]),
                xytext=(7, 0), textcoords="offset points",
                color=color, weight="bold", va="center",
            )
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 360])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax.minorticks_off()
        ax.set_xlabel("Candidates searched (N, log scale)", labelpad=8)
        ax.margins(x=0.02, y=0.10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E7EC")
        ax.axhline(0, lw=0.9, color="#8498A6", zorder=1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#BCCBD6")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, frameon=False,
               loc="upper left", bbox_to_anchor=(0.065, 0.89))
    return fig


def plot_time_check(validation: pd.DataFrame, holdout: pd.DataFrame) -> Figure:
    """Follow the same training choices across both later windows."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.11,
                        hspace=0.21, wspace=0.12)
    fig.suptitle("What carried forward from the training search?",
                 fontsize=17, weight="bold", color="#162C41", y=0.98)
    for col, pool in enumerate(("CSI500", "CSI1000")):
        top, bottom = axes[:, col]
        top.set_title(f"CSI {pool[3:]}", loc="left", weight="bold")
        training = validation.loc[pool, "train_sharpe"]
        top.plot(training.index, training, "o-", color="#1D4C79",
                 label="Training 2020–2022", lw=2, ms=4)
        for curves, label, color, marker in (
            (validation, "Validation 2023–2024", "#B34C23", "s"),
            (holdout, "Time check 2025", "#14806C", "^"),
        ):
            rows = curves.loc[pool]
            for ax, key in ((top, "oos_sharpe"), (bottom, "incremental_gap")):
                ax.plot(rows.index, rows[key], color=color, marker=marker,
                        lw=2, ms=4, label=label)
        for ax in (top, bottom):
            ax.axhline(0, lw=0.9, color="#8498A6", zorder=0)
            ax.grid(axis="y", color="#E0E7EC")
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
        bottom.set_xscale("log")
        bottom.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 360])
        bottom.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        bottom.minorticks_off()
        bottom.set_xlabel("Candidates searched (N, log scale)", labelpad=8)
    axes[0, 0].set_ylabel("Mean winning Sharpe")
    axes[1, 0].set_ylabel("Incremental gap vs. N = 1")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=False)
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


def synthetic_benchmarks(sizes: Sequence[int], train_days: int) -> pd.DataFrame:
    """Compare the finite-sample null with the normal approximation."""
    scale = np.sqrt(TRADING_DAYS / train_days)
    # Integrate the scaled t density in equal bins of annualized Sharpe.
    edges = np.linspace(-8, 8, 16001)
    midpoints = (edges[:-1] + edges[1:]) / 2
    t_squared = (midpoints / scale) ** 2
    density = (1 + t_squared / (train_days - 1)) ** (-train_days / 2)
    cdf = np.r_[0.0, np.cumsum(density)]
    cdf /= cdf[-1]
    cdf_at_two = np.interp(2.0, edges, cdf)

    quantile = NormalDist().inv_cdf
    gamma = np.euler_gamma
    rows = []
    for n in sizes:
        expected = normal = 0.0
        if n > 1:
            # Differences of F(x)^n give the mass of the maximum in each bin.
            expected = np.sum(midpoints * np.diff(cdf**n))
            normal = scale * (
                (1 - gamma) * quantile(1 - 1 / n)
                + gamma * quantile(1 - 1 / (np.e * n))
            )
        rows.append((n, expected, normal, 1 - cdf_at_two**n))
    return pd.DataFrame(
        rows, columns=["N", "t_expected", "normal_approx", "prob_above_2"]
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
