"""
Exploratory data analysis and correlation analysis for the housing dataset.

The functions take the features `X` and the target `y` returned by
`housing_data.load_housing_data()` (or any numeric data with the same
shape), so they run unchanged in the notebook, in the Semantic Kernel
plugin, and in tests with synthetic data.

- Tables and summaries return pandas objects or JSON-compatible dicts
- Plot functions return a Matplotlib `Figure` and never call `plt.show()`

Import as:

import housing_eda
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

import housing_data

CORRELATION_METHODS = ("pearson", "spearman")
# Number of decimals in JSON summaries, to keep agent tool results short.
DECIMALS = 4
CORRELATION_NOTES = [
    "Correlation measures association, not causation: a feature correlated "
    "with price may share a common cause with it (e.g., location).",
    "Pearson measures linear association and is sensitive to outliers and "
    "skewed features; Spearman measures monotonic association on ranks.",
    "Correlations are computed on all 414 transactions from one district "
    "in 2012-2013 and may not generalize to other markets or periods.",
]


def _check_inputs(X: pd.DataFrame, y: pd.Series) -> None:
    """Raise if `X` and `y` are not valid housing data."""
    housing_data.validate_housing_data(X, y)


def find_feature(X: pd.DataFrame, keyword: str) -> str:
    """
    Return the single feature whose name contains `keyword`.

    The UCI column names are long (e.g., `X3 distance to the nearest MRT
    station`), so the functions look features up by keyword.

    :param X: features
    :param keyword: case-insensitive part of the column name
    :return: column name
    :raises KeyError: if no feature or more than one feature matches
    """
    matches = [c for c in X.columns if keyword.lower() in str(c).lower()]
    if len(matches) != 1:
        raise KeyError(
            f"Expected one feature matching '{keyword}', found {matches}."
        )
    return matches[0]


def _round(value: float) -> float:
    """Round a float for JSON output."""
    return round(float(value), DECIMALS)


# #############################################################################
# Descriptive statistics.
# #############################################################################


def describe_data(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Compute descriptive statistics of every feature and the target.

    :return: one row per column with count, mean, std, min, quartiles, max,
        skewness, and kurtosis
    """
    _check_inputs(X, y)
    frame = pd.concat([X, y], axis=1)
    summary = frame.describe().T
    summary["skew"] = frame.skew()
    summary["kurtosis"] = frame.kurtosis()
    return summary


def dataset_overview(X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Summarize the size, quality, and target distribution of the dataset.

    :return: JSON-compatible dict
    """
    _check_inputs(X, y)
    duplicates = housing_data.check_duplicates(X, y)
    return {
        "rows": int(len(X)),
        "features": [str(c) for c in X.columns],
        "target": str(y.name),
        "missing_values": int(X.isna().sum().sum() + y.isna().sum()),
        "duplicate_feature_rows": duplicates["duplicate_feature_rows"],
        "duplicate_records": duplicates["duplicate_records"],
        "target_summary": {
            "mean": _round(y.mean()),
            "median": _round(y.median()),
            "std": _round(y.std()),
            "min": _round(y.min()),
            "max": _round(y.max()),
            "skew": _round(y.skew()),
        },
    }


def detect_outliers(
    X: pd.DataFrame, y: pd.Series, iqr_multiplier: float = 1.5
) -> pd.DataFrame:
    """
    Flag values outside the Tukey fences of every column.

    A value is an outlier if it is below `Q1 - k * IQR` or above
    `Q3 + k * IQR`. Outliers are reported, not removed: in this dataset they
    are plausible transactions (e.g., remote or very expensive houses).

    :param iqr_multiplier: fence multiplier `k`
    :return: one row per column with the fences, the outlier count, and the
        outlier share
    """
    _check_inputs(X, y)
    if iqr_multiplier <= 0:
        raise ValueError("iqr_multiplier must be positive.")
    frame = pd.concat([X, y], axis=1)
    q1 = frame.quantile(0.25)
    q3 = frame.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - iqr_multiplier * iqr
    upper = q3 + iqr_multiplier * iqr
    is_outlier = (frame < lower) | (frame > upper)
    return pd.DataFrame(
        {
            "lower_fence": lower,
            "upper_fence": upper,
            "outliers": is_outlier.sum().astype(int),
            "outlier_share": is_outlier.mean(),
        }
    )


def outlier_rows(
    X: pd.DataFrame, y: pd.Series, column: str, iqr_multiplier: float = 1.5
) -> pd.DataFrame:
    """
    Return the transactions whose `column` value is an outlier.

    :param column: feature name or the target name
    :return: matching rows of the features and target, sorted by `column`
    """
    fences = detect_outliers(X, y, iqr_multiplier)
    if column not in fences.index:
        raise KeyError(f"Unknown column '{column}'.")
    frame = pd.concat([X, y], axis=1)
    lower, upper = fences.loc[column, ["lower_fence", "upper_fence"]]
    mask = (frame[column] < lower) | (frame[column] > upper)
    return frame.loc[mask].sort_values(column)


def exploration_summary(X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Summarize the dataset for the agent: overview, statistics, and outliers.

    :return: JSON-compatible dict
    """
    statistics = describe_data(X, y)[
        ["mean", "std", "min", "50%", "max", "skew"]
    ].rename(columns={"50%": "median"})
    outliers = detect_outliers(X, y)
    return {
        "overview": dataset_overview(X, y),
        "statistics": {
            str(column): {k: _round(v) for k, v in row.items()}
            for column, row in statistics.iterrows()
        },
        "outliers": {
            str(column): int(count)
            for column, count in outliers["outliers"].items()
        },
        "notes": [
            "Outliers use the 1.5 x IQR rule and are kept in the data.",
            "A large positive skew means a long right tail (e.g., a few "
            "houses far from an MRT station).",
        ],
    }


# #############################################################################
# Correlation analysis.
# #############################################################################


def correlation_matrix(
    X: pd.DataFrame, y: pd.Series, method: str = "pearson"
) -> pd.DataFrame:
    """
    Compute the correlation matrix of the features and the target.

    :param method: `pearson` or `spearman`
    :return: square matrix including the target as the last column
    """
    _check_inputs(X, y)
    if method not in CORRELATION_METHODS:
        raise ValueError(
            f"method must be one of {CORRELATION_METHODS}, got '{method}'."
        )
    return pd.concat([X, y], axis=1).corr(method=method)


def target_correlations(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Correlate each feature with the target using Pearson and Spearman.

    :return: one row per feature with both coefficients and their p-values,
        sorted by the absolute Pearson coefficient, strongest first
    """
    _check_inputs(X, y)
    rows = []
    for column in X.columns:
        if X[column].nunique() < 2:
            raise ValueError(
                f"Feature '{column}' is constant; correlation is undefined."
            )
        pearson = stats.pearsonr(X[column], y)
        spearman = stats.spearmanr(X[column], y)
        rows.append(
            {
                "feature": column,
                "pearson": float(pearson.statistic),
                "pearson_p_value": float(pearson.pvalue),
                "spearman": float(spearman.statistic),
                "spearman_p_value": float(spearman.pvalue),
            }
        )
    result = pd.DataFrame(rows).set_index("feature")
    order = result["pearson"].abs().sort_values(ascending=False).index
    return result.loc[order]


def strongest_relationships(
    X: pd.DataFrame, y: pd.Series, top_n: int = 2
) -> dict:
    """
    Return the strongest positive and negative feature-target correlations.

    :param top_n: number of features in each list
    :return: dict with `positive` and `negative` lists of
        `(feature, pearson)` pairs, strongest first
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    pearson = target_correlations(X, y)["pearson"]
    positive = pearson[pearson > 0].sort_values(ascending=False)
    negative = pearson[pearson < 0].sort_values()
    return {
        "positive": [(f, float(v)) for f, v in positive.head(top_n).items()],
        "negative": [(f, float(v)) for f, v in negative.head(top_n).items()],
    }


def feature_pair_correlations(
    X: pd.DataFrame, y: pd.Series, threshold: float = 0.5
) -> list[dict]:
    """
    List feature pairs whose absolute Pearson correlation exceeds a threshold.

    Strongly correlated features make individual Linear Regression
    coefficients unstable (collinearity).

    :return: list of dicts with both features and their correlation,
        strongest first
    """
    corr = correlation_matrix(X, y)[list(X.columns)].loc[list(X.columns)]
    pairs = []
    columns = list(X.columns)
    for i, first in enumerate(columns):
        for second in columns[i + 1 :]:
            value = float(corr.loc[first, second])
            if abs(value) >= threshold:
                pairs.append(
                    {"feature_1": first, "feature_2": second, "pearson": value}
                )
    return sorted(pairs, key=lambda p: abs(p["pearson"]), reverse=True)


def correlation_summary(X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Summarize the correlation analysis for the agent and the notebook.

    :return: JSON-compatible dict with the feature-target correlations, the
        strongest positive and negative relationships, strongly correlated
        feature pairs, and interpretation notes
    """
    table = target_correlations(X, y)
    strongest = strongest_relationships(X, y, top_n=1)
    return {
        "target": str(y.name),
        "feature_target_correlations": [
            {
                "feature": str(feature),
                "pearson": _round(row["pearson"]),
                "spearman": _round(row["spearman"]),
                "pearson_p_value": float(f"{row['pearson_p_value']:.3g}"),
            }
            for feature, row in table.iterrows()
        ],
        "strongest_positive": (
            {
                "feature": strongest["positive"][0][0],
                "pearson": _round(strongest["positive"][0][1]),
            }
            if strongest["positive"]
            else None
        ),
        "strongest_negative": (
            {
                "feature": strongest["negative"][0][0],
                "pearson": _round(strongest["negative"][0][1]),
            }
            if strongest["negative"]
            else None
        ),
        "correlated_feature_pairs": [
            {**pair, "pearson": _round(pair["pearson"])}
            for pair in feature_pair_correlations(X, y)
        ],
        "notes": CORRELATION_NOTES,
    }


# #############################################################################
# Plots.
# #############################################################################


def plot_target_distribution(y: pd.Series) -> plt.Figure:
    """Plot the histogram and box plot of the house price."""
    fig, (ax_hist, ax_box) = plt.subplots(
        2,
        1,
        figsize=(8, 5),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1]},
    )
    sns.histplot(y, bins=40, kde=True, ax=ax_hist)
    ax_hist.axvline(
        y.median(),
        color="black",
        linestyle="--",
        label=f"median = {y.median():.1f}",
    )
    ax_hist.set_title("Distribution of house price per unit area")
    ax_hist.legend()
    sns.boxplot(x=y, ax=ax_box)
    ax_box.set_xlabel(str(y.name))
    fig.tight_layout()
    return fig


def plot_feature_distributions(X: pd.DataFrame) -> plt.Figure:
    """Plot one histogram per feature."""
    columns = list(X.columns)
    n_cols = 3
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3.2 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, column in zip(axes, columns):
        sns.histplot(X[column], bins=30, ax=ax)
        ax.set_title(str(column), fontsize=9)
        ax.set_xlabel("")
    for ax in axes[len(columns) :]:
        ax.set_visible(False)
    fig.suptitle("Feature distributions")
    fig.tight_layout()
    return fig


def plot_feature_vs_target(
    X: pd.DataFrame,
    y: pd.Series,
    feature: str,
    *,
    log_x: bool = False,
) -> plt.Figure:
    """
    Scatter one feature against the price with a least-squares trend line.

    :param feature: column name of `X`
    :param log_x: use a logarithmic x-axis (useful for MRT distance)
    """
    if feature not in X.columns:
        raise KeyError(f"Unknown feature '{feature}'.")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.regplot(
        x=X[feature],
        y=y,
        ax=ax,
        logx=log_x,
        scatter_kws={"alpha": 0.5, "s": 15},
        line_kws={"color": "C1"},
    )
    if log_x:
        ax.set_xscale("log")
    rho = stats.spearmanr(X[feature], y).statistic
    ax.set_title(f"{feature} vs. price (Spearman ρ = {rho:.2f})")
    ax.set_ylabel(str(y.name))
    fig.tight_layout()
    return fig


def plot_geography(X: pd.DataFrame, y: pd.Series) -> plt.Figure:
    """Plot the transactions by latitude and longitude, colored by price."""
    latitude = find_feature(X, "latitude")
    longitude = find_feature(X, "longitude")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    points = ax.scatter(
        X[longitude], X[latitude], c=y, cmap="viridis", s=18, alpha=0.8
    )
    fig.colorbar(points, ax=ax, label=str(y.name))
    ax.set_xlabel(longitude)
    ax.set_ylabel(latitude)
    ax.set_title("Transaction locations colored by price")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(
    X: pd.DataFrame, y: pd.Series, method: str = "pearson"
) -> plt.Figure:
    """Plot the correlation matrix of the features and the target."""
    corr = correlation_matrix(X, y, method)
    # Short labels such as `X3` keep the heatmap readable.
    labels = [str(c).split(" ")[0] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(f"{method.capitalize()} correlation matrix")
    fig.tight_layout()
    return fig
