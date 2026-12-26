
"""Tests for the Housing Price Analyzer models."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import housing_models  # noqa: E402
from housing_models import train_models  # noqa: E402


def test_train_models():
    """Both models should train and return valid scores."""
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(100, 6)),
        columns=[f"X{i}" for i in range(1, 7)],
    )

    y = pd.Series(
        3 * X["X1"] - 2 * X["X2"]
        + rng.normal(scale=0.1, size=100),
        name="price",
    )

    models, comparison = train_models(X, y)

    assert set(models) == {
        "Linear Regression",
        "Random Forest",
    }
    assert list(comparison.columns) == ["MAE", "RMSE", "R2"]
    assert comparison.shape == (2, 3)
    assert np.isfinite(comparison.to_numpy()).all()
    assert (comparison["MAE"] >= 0).all()
    assert (comparison["RMSE"] >= 0).all()


def test_reproducible_results():
    """A fixed random seed should produce repeatable scores."""
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(100, 6)),
        columns=[f"X{i}" for i in range(1, 7)],
    )
    y = pd.Series(2 * X["X1"] + X["X2"], name="price")

    _, first = train_models(X, y)
    _, second = train_models(X, y)

    pd.testing.assert_frame_equal(first, second)


# #############################################################################
# Training, evaluation, and explanations on synthetic data.
# #############################################################################


def _data(n: int = 150, seed: int = 0):
    """Synthetic data: price depends on X1 (linear) and X3 (nonlinear)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n, 6)), columns=[f"X{i}" for i in range(1, 7)]
    )
    y = pd.Series(
        3 * X["X1"] + 2 * X["X3"] ** 2 + rng.normal(scale=0.3, size=n),
        name="price",
    )
    return X, y


@pytest.fixture(scope="module")
def run():
    X, y = _data()
    return housing_models.fit_and_evaluate(X, y)


def test_fit_and_evaluate_matches_train_models(run):
    X, y = _data()
    _, comparison = train_models(X, y)
    pd.testing.assert_frame_equal(run.comparison, comparison)
    assert len(run.X_test) == 30
    assert run.X_train.index.intersection(run.X_test.index).empty


def test_single_model_trainers_match_comparison(run):
    X, y = _data()
    _, linear = housing_models.train_linear_regression(X, y)
    forest_model, forest = housing_models.train_random_forest(X, y)
    # Multithreaded BLAS and the parallel forest can differ in the last bit.
    assert linear == pytest.approx(
        run.comparison.loc["Linear Regression"].to_dict(), rel=1e-12
    )
    assert forest == pytest.approx(
        run.comparison.loc["Random Forest"].to_dict(), rel=1e-12
    )
    assert forest_model.n_estimators == 100


def test_train_requires_both_x_and_y():
    X, _ = _data()
    with pytest.raises(ValueError, match="both X and y"):
        train_models(X, None)


def test_train_rejects_invalid_data():
    X, y = _data()
    X.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        train_models(X, y)


def test_metrics_on_known_predictions():
    metrics = housing_models._metrics(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 6.0])
    )
    assert metrics["MAE"] == pytest.approx(0.5)
    assert metrics["RMSE"] == pytest.approx(1.0)
    assert metrics["R2"] == pytest.approx(1 - 4 / 5)


def test_cross_validation_scores_and_reproducibility(run):
    first = housing_models.cross_validate_models(run.X_train, run.y_train)
    second = housing_models.cross_validate_models(run.X_train, run.y_train)
    pd.testing.assert_frame_equal(first, second)
    assert list(first.index) == ["Linear Regression", "Random Forest"]
    assert (first[["MAE_mean", "RMSE_mean", "MAE_std"]] > 0).all().all()
    assert (first["RMSE_mean"] >= first["MAE_mean"]).all()
    # The quadratic X3 term favors the Random Forest.
    assert (
        first.loc["Random Forest", "RMSE_mean"]
        < first.loc["Linear Regression", "RMSE_mean"]
    )


@pytest.mark.parametrize("n_splits", [1, 1000])
def test_cross_validation_rejects_invalid_folds(run, n_splits):
    with pytest.raises(ValueError, match="n_splits"):
        housing_models.cross_validate_models(
            run.X_train, run.y_train, n_splits=n_splits
        )


def test_split_stability(run):
    X, y = _data()
    stability = housing_models.split_stability(X, y, seeds=(0, 1, 2))
    assert len(stability) == 6
    assert set(stability["seed"]) == {0, 1, 2}
    summary = housing_models.stability_summary(stability)
    assert summary.loc["Random Forest", ("RMSE", "min")] <= summary.loc[
        "Random Forest", ("RMSE", "max")
    ]
    with pytest.raises(ValueError):
        housing_models.split_stability(X, y, seeds=())


def test_predictions_and_residuals(run):
    predictions = housing_models.prediction_frame(
        run.models, run.X_test, run.y_test
    )
    assert len(predictions) == 2 * len(run.X_test)
    np.testing.assert_allclose(
        predictions["residual"],
        predictions["actual"] - predictions["predicted"],
    )
    summary = housing_models.residual_summary(predictions)
    assert summary["share_within_5"].between(0, 1).all()
    # The mean absolute residual is the test MAE.
    for name, group in predictions.groupby("Model"):
        assert group["residual"].abs().mean() == pytest.approx(
            run.comparison.loc[name, "MAE"]
        )


def test_linear_coefficients_recover_true_effect(run):
    table = housing_models.linear_coefficients(
        run.models["Linear Regression"], run.X_train
    )
    assert table.loc["X1", "coefficient"] == pytest.approx(3, abs=0.5)
    assert table["standardized"].abs().is_monotonic_decreasing


def test_forest_and_permutation_importances(run):
    forest = housing_models.forest_importances(run.models["Random Forest"])
    assert forest.sum() == pytest.approx(1.0)
    assert set(forest.index[:2]) == {"X1", "X3"}
    permutation = housing_models.permutation_importances(
        run.models["Random Forest"], run.X_test, run.y_test, n_repeats=5
    )
    assert set(permutation.index[:2]) == {"X1", "X3"}
    assert permutation["mean"].is_monotonic_decreasing


def test_explain_features(run):
    explanations = housing_models.explain_features(run)
    assert set(explanations["permutation_importances"]) == {
        "Linear Regression", "Random Forest"
    }


def test_evaluation_summary_is_json(run):
    X, y = _data()
    summary = housing_models.evaluation_summary(run, X, y)
    json.dumps(summary)
    assert summary["cross_validation"]["data"] == "training split only"
    assert set(summary["test_residuals"]) == {
        "Linear Regression", "Random Forest"
    }
    assert 0 <= summary["split_stability"][
        "random_forest_lower_RMSE_splits"
    ] <= 10


def test_model_plots_return_figures(run):
    predictions = housing_models.prediction_frame(
        run.models, run.X_test, run.y_test
    )
    explanations = housing_models.explain_features(run)
    figures = [
        housing_models.plot_actual_vs_predicted(predictions),
        housing_models.plot_residuals(predictions),
        housing_models.plot_feature_importances(
            explanations["forest_importances"],
            explanations["permutation_importances"]["Random Forest"],
        ),
    ]
    for fig in figures:
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
