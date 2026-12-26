"""Tests for exploratory data analysis and correlation analysis."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import housing_eda  # noqa: E402

FEATURES = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude",
]
TARGET = "Y house price of unit area"


def _housing_like(n: int = 120, seed: int = 0):
    """Synthetic data with the UCI column names and known relationships."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            FEATURES[0]: rng.uniform(2012.6, 2013.6, n),
            FEATURES[1]: rng.uniform(0, 40, n),
            FEATURES[2]: rng.lognormal(6, 1, n),
            FEATURES[3]: rng.integers(0, 11, n).astype(float),
            FEATURES[4]: rng.uniform(24.93, 25.01, n),
            FEATURES[5]: rng.uniform(121.47, 121.57, n),
        }
    )
    y = pd.Series(
        50 - 0.004 * X[FEATURES[2]] + 1.5 * X[FEATURES[3]] + rng.normal(0, 2, n),
        name=TARGET,
    )
    return X, y


def test_find_feature_by_keyword():
    X, _ = _housing_like()
    assert housing_eda.find_feature(X, "mrt") == FEATURES[2]
    with pytest.raises(KeyError):
        housing_eda.find_feature(X, "X")  # Matches every feature.
    with pytest.raises(KeyError):
        housing_eda.find_feature(X, "bedrooms")


def test_describe_data_includes_target_and_shape_statistics():
    X, y = _housing_like()
    summary = housing_eda.describe_data(X, y)
    assert list(summary.index) == FEATURES + [TARGET]
    assert {"mean", "std", "skew", "kurtosis"} <= set(summary.columns)
    assert summary.loc[TARGET, "mean"] == pytest.approx(y.mean())
    # The log-normal distance has a long right tail.
    assert summary.loc[FEATURES[2], "skew"] > 1


def test_dataset_overview_is_json_serializable():
    X, y = _housing_like()
    X.iloc[1] = X.iloc[0]
    y.iloc[1] = y.iloc[0]
    overview = housing_eda.dataset_overview(X, y)
    json.dumps(overview)
    assert overview["rows"] == 120
    assert overview["missing_values"] == 0
    assert overview["duplicate_records"] == 1
    assert overview["target_summary"]["median"] == pytest.approx(
        y.median(), abs=1e-4
    )


def test_detect_outliers_counts_values_outside_fences():
    X, y = _housing_like()
    y.iloc[:3] = [500.0, 600.0, -400.0]
    table = housing_eda.detect_outliers(X, y)
    assert table.loc[TARGET, "outliers"] >= 3
    rows = housing_eda.outlier_rows(X, y, TARGET)
    assert {500.0, 600.0, -400.0} <= set(rows[TARGET])
    with pytest.raises(ValueError):
        housing_eda.detect_outliers(X, y, iqr_multiplier=0)
    with pytest.raises(KeyError):
        housing_eda.outlier_rows(X, y, "unknown")


def test_correlation_matrix_methods():
    X, y = _housing_like()
    pearson = housing_eda.correlation_matrix(X, y)
    spearman = housing_eda.correlation_matrix(X, y, "spearman")
    assert pearson.shape == (7, 7)
    np.testing.assert_allclose(np.diag(pearson), 1.0)
    np.testing.assert_allclose(pearson, pearson.T)
    assert not np.allclose(pearson, spearman)
    with pytest.raises(ValueError, match="method"):
        housing_eda.correlation_matrix(X, y, "kendall")


def test_target_correlations_match_known_relationships():
    X, y = _housing_like()
    table = housing_eda.target_correlations(X, y)
    assert table.loc[FEATURES[2], "pearson"] < -0.5
    assert table.loc[FEATURES[3], "pearson"] > 0.5
    assert table.loc[FEATURES[2], "pearson"] == pytest.approx(
        np.corrcoef(X[FEATURES[2]], y)[0, 1]
    )
    # Sorted by absolute Pearson coefficient.
    assert table["pearson"].abs().is_monotonic_decreasing


def test_target_correlations_reject_constant_feature():
    X, y = _housing_like()
    X[FEATURES[0]] = 2013.0
    with pytest.raises(ValueError, match="constant"):
        housing_eda.target_correlations(X, y)


def test_strongest_relationships():
    X, y = _housing_like()
    result = housing_eda.strongest_relationships(X, y, top_n=1)
    assert result["positive"][0][0] == FEATURES[3]
    assert result["negative"][0][0] == FEATURES[2]
    with pytest.raises(ValueError):
        housing_eda.strongest_relationships(X, y, top_n=0)


def test_feature_pair_correlations_flags_collinear_features():
    X, y = _housing_like()
    X[FEATURES[4]] = X[FEATURES[3]] * 0.01 + 24.9
    pairs = housing_eda.feature_pair_correlations(X, y, threshold=0.9)
    assert pairs[0]["feature_1"] == FEATURES[3]
    assert pairs[0]["feature_2"] == FEATURES[4]
    assert pairs[0]["pearson"] == pytest.approx(1.0)


def test_correlation_summary_is_json_and_mentions_causation():
    X, y = _housing_like()
    summary = housing_eda.correlation_summary(X, y)
    json.dumps(summary)
    assert summary["strongest_negative"]["feature"] == FEATURES[2]
    assert summary["strongest_positive"]["feature"] == FEATURES[3]
    assert len(summary["feature_target_correlations"]) == 6
    assert "causation" in " ".join(summary["notes"])


def test_exploration_summary_is_json_serializable():
    X, y = _housing_like()
    summary = housing_eda.exploration_summary(X, y)
    json.dumps(summary)
    assert set(summary["statistics"]) == set(FEATURES + [TARGET])
    assert set(summary["outliers"]) == set(FEATURES + [TARGET])


def test_eda_functions_reject_invalid_input():
    X, y = _housing_like()
    with pytest.raises(TypeError):
        housing_eda.describe_data(X.to_numpy(), y)
    X.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        housing_eda.target_correlations(X, y)


@pytest.mark.parametrize(
    "plot",
    [
        lambda X, y: housing_eda.plot_target_distribution(y),
        lambda X, y: housing_eda.plot_feature_distributions(X),
        lambda X, y: housing_eda.plot_feature_vs_target(
            X, y, FEATURES[2], log_x=True
        ),
        lambda X, y: housing_eda.plot_geography(X, y),
        lambda X, y: housing_eda.plot_correlation_heatmap(X, y, "spearman"),
    ],
)
def test_plots_return_figures(plot):
    X, y = _housing_like()
    fig = plot(X, y)
    assert isinstance(fig, plt.Figure)
    assert fig.axes
    plt.close(fig)


def test_plot_feature_vs_target_rejects_unknown_feature():
    X, y = _housing_like()
    with pytest.raises(KeyError):
        housing_eda.plot_feature_vs_target(X, y, "unknown")
