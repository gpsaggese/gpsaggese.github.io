
"""
Model training, evaluation, and explanation for the Housing Price Analyzer.

Evaluation protocol (the same for both models, to keep comparisons fair):

- One fixed 80/20 train/test split (`RANDOM_STATE = 42`). The test set is
  used only for the final scores, residuals, and permutation importance;
  it is never used to choose or tune a model
- 5-fold cross-validation on the training split estimates how much the
  scores vary between folds
- Repeating the train/test split with other seeds shows how sensitive the
  test scores are to the split, which matters with only 414 rows

Import as:

import housing_models
"""

import dataclasses

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split

from housing_data import load_housing_data, validate_housing_data


RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
STABILITY_SEEDS = tuple(range(10))
PERMUTATION_REPEATS = 20
METRICS = ("MAE", "RMSE", "R2")
LINEAR = "Linear Regression"
FOREST = "Random Forest"
# Number of decimals in JSON summaries, to keep agent tool results short.
DECIMALS = 4
METRIC_NOTES = [
    "MAE is the average absolute error and RMSE the square root of the "
    "average squared error, both in the target unit (10,000 New Taiwan "
    "Dollar per ping); RMSE penalizes large errors more. R2 is the share "
    "of the test-set variance explained (1 is perfect, 0 is no better "
    "than predicting the mean).",
    "With 414 transactions the test set has 83 rows, so test scores change "
    "with the split; compare cross-validation and split-stability results "
    "before drawing conclusions.",
]


def get_models():
    """Return the baseline regression models."""
    return {
        LINEAR: LinearRegression(),
        FOREST: RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _metrics(y_true, predictions) -> dict:
    """Compute MAE, RMSE, and R² for one set of predictions."""
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(
            mean_squared_error(y_true, predictions)
        )),
        "R2": float(r2_score(y_true, predictions)),
    }


def evaluate_model(model, X_test, y_test):
    """Calculate regression evaluation metrics."""
    return _metrics(y_test, model.predict(X_test))


def _resolve_data(X, y) -> tuple[pd.DataFrame, pd.Series]:
    """Return `X` and `y`, loading the UCI dataset when both are None."""
    if X is None or y is None:
        if X is not None or y is not None:
            raise ValueError("Provide both X and y, or neither.")
        X, y = load_housing_data()
    validate_housing_data(X, y)
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """
    Split the data into training and test sets.

    :return: `X_train, X_test, y_train, y_test`
    """
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )


@dataclasses.dataclass
class ModelRun:
    """
    Fitted models with the split they were trained and evaluated on.

    :param models: fitted models by name
    :param comparison: test MAE, RMSE, and R² per model
    """

    models: dict[str, RegressorMixin]
    comparison: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def fit_and_evaluate(X=None, y=None) -> ModelRun:
    """
    Train both models on the same split and score them on the test set.

    :param X: features; with `y`, defaults to the UCI dataset
    :param y: target
    :return: fitted models, test scores, and the split
    """
    X, y = _resolve_data(X, y)
    X_train, X_test, y_train, y_test = split_data(X, y)

    trained_models = {}
    results = {}

    for name, model in get_models().items():
        model.fit(X_train, y_train)

        trained_models[name] = model
        results[name] = evaluate_model(model, X_test, y_test)

    comparison = pd.DataFrame.from_dict(
        results, orient="index"
    )
    comparison.index.name = "Model"

    return ModelRun(
        models=trained_models,
        comparison=comparison,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )


def train_models(X=None, y=None):
    """Train and compare models on the same test split."""
    run = fit_and_evaluate(X, y)
    return run.models, run.comparison


def _train_one(name: str, X=None, y=None):
    """Train one model on the standard split and score it."""
    X, y = _resolve_data(X, y)
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = get_models()[name]
    model.fit(X_train, y_train)
    return model, evaluate_model(model, X_test, y_test)


def train_linear_regression(X=None, y=None):
    """
    Train Linear Regression on the standard split.

    Called without arguments, it keeps the original v0.1 behavior and uses
    the UCI dataset.

    :return: fitted model and its test metrics
    """
    return _train_one(LINEAR, X, y)


def train_random_forest(X=None, y=None):
    """
    Train the Random Forest on the standard split.

    :return: fitted model and its test metrics
    """
    return _train_one(FOREST, X, y)


# #############################################################################
# Evaluation.
# #############################################################################


def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Cross-validate both models with the same shuffled K-fold split.

    Pass the training split only, so that the test set stays unseen.

    :return: one row per model with the mean and standard deviation of MAE,
        RMSE, and R² over the folds
    """
    validate_housing_data(X_train, y_train)
    if n_splits < 2 or n_splits > len(X_train):
        raise ValueError(
            f"n_splits must be between 2 and {len(X_train)}, got {n_splits}."
        )
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }
    rows = {}
    for name, model in get_models().items():
        scores = cross_validate(
            clone(model), X_train, y_train, cv=folds, scoring=scoring
        )
        row = {}
        for metric in METRICS:
            values = scores[f"test_{metric}"]
            # Error scores are negated by scikit-learn.
            values = values if metric == "R2" else -values
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
        rows[name] = row
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.name = "Model"
    return result


def split_stability(
    X: pd.DataFrame,
    y: pd.Series,
    seeds=STABILITY_SEEDS,
) -> pd.DataFrame:
    """
    Repeat the train/test split with several seeds and score both models.

    The Random Forest keeps `RANDOM_STATE`, so only the split changes.

    :return: one row per seed and model with MAE, RMSE, and R²
    """
    validate_housing_data(X, y)
    if len(seeds) == 0:
        raise ValueError("seeds must not be empty.")
    rows = []
    for seed in seeds:
        X_train, X_test, y_train, y_test = split_data(
            X, y, random_state=seed
        )
        for name, model in get_models().items():
            model.fit(X_train, y_train)
            rows.append(
                {"seed": seed, "Model": name,
                 **evaluate_model(model, X_test, y_test)}
            )
    return pd.DataFrame(rows)


def stability_summary(stability: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize `split_stability()` results per model.

    :return: mean, std, min, and max of each metric per model
    """
    return stability.groupby("Model")[list(METRICS)].agg(
        ["mean", "std", "min", "max"]
    )


def prediction_frame(
    models: dict[str, RegressorMixin],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Collect test-set predictions of every model in long format.

    :return: columns `Model`, `actual`, `predicted`, and `residual`
        (actual minus predicted)
    """
    frames = []
    for name, model in models.items():
        predicted = model.predict(X_test)
        frames.append(
            pd.DataFrame(
                {
                    "Model": name,
                    "actual": y_test.to_numpy(),
                    "predicted": predicted,
                    "residual": y_test.to_numpy() - predicted,
                },
                index=y_test.index,
            )
        )
    return pd.concat(frames)


def residual_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize the test residuals of every model.

    :param predictions: output of `prediction_frame()`
    :return: per model the mean residual (bias), standard deviation, median
        and maximum absolute residual, skewness, and the share of
        predictions within 5 units of the actual price
    """
    grouped = predictions.groupby("Model")["residual"]
    return pd.DataFrame(
        {
            "mean": grouped.mean(),
            "std": grouped.std(),
            "median_abs": grouped.apply(lambda r: r.abs().median()),
            "max_abs": grouped.apply(lambda r: r.abs().max()),
            "skew": grouped.skew(),
            "share_within_5": grouped.apply(lambda r: (r.abs() <= 5).mean()),
        }
    )


def plot_actual_vs_predicted(predictions: pd.DataFrame) -> plt.Figure:
    """Plot predicted against actual prices, one panel per model."""
    names = list(predictions["Model"].unique())
    fig, axes = plt.subplots(
        1, len(names), figsize=(5.5 * len(names), 5), squeeze=False
    )
    low = predictions[["actual", "predicted"]].min().min()
    high = predictions[["actual", "predicted"]].max().max()
    for ax, name in zip(axes[0], names):
        subset = predictions[predictions["Model"] == name]
        ax.scatter(subset["actual"], subset["predicted"], alpha=0.6, s=18)
        ax.plot([low, high], [low, high], color="black", linestyle="--",
                linewidth=1, label="perfect prediction")
        r2 = r2_score(subset["actual"], subset["predicted"])
        ax.set_title(f"{name} (test R² = {r2:.3f})")
        ax.set_xlabel("Actual price")
        ax.set_ylabel("Predicted price")
        ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_residuals(predictions: pd.DataFrame) -> plt.Figure:
    """Plot residuals against predictions and their distribution."""
    fig, (ax_scatter, ax_hist) = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.scatterplot(
        data=predictions, x="predicted", y="residual", hue="Model",
        alpha=0.6, ax=ax_scatter,
    )
    ax_scatter.axhline(0, color="black", linewidth=1)
    ax_scatter.set_title("Residuals vs. predicted price")
    sns.histplot(
        data=predictions, x="residual", hue="Model", bins=30,
        element="step", ax=ax_hist,
    )
    ax_hist.set_title("Residual distribution (actual - predicted)")
    fig.tight_layout()
    return fig


# #############################################################################
# Feature explanations.
# #############################################################################


def linear_coefficients(
    model: LinearRegression, X_train: pd.DataFrame
) -> pd.DataFrame:
    """
    Report the Linear Regression coefficients.

    A raw coefficient is the change in price for a one-unit increase in the
    feature with the other features fixed; raw coefficients are in
    different units and cannot be compared. The standardized coefficient
    (coefficient times the feature's training standard deviation) is the
    change in price for a one-standard-deviation increase, which makes the
    sizes comparable.

    :return: one row per feature, sorted by absolute standardized value
    """
    result = pd.DataFrame(
        {
            "coefficient": model.coef_,
            "standardized": model.coef_ * X_train.std().to_numpy(),
        },
        index=pd.Index(model.feature_names_in_, name="feature"),
    )
    order = result["standardized"].abs().sort_values(ascending=False).index
    return result.loc[order]


def forest_importances(model: RandomForestRegressor) -> pd.Series:
    """
    Report the impurity-based Random Forest importances.

    They are computed on the training data and favor features with many
    distinct values, so they can overstate continuous features.

    :return: importances sorted from highest to lowest
    """
    return pd.Series(
        model.feature_importances_,
        index=pd.Index(model.feature_names_in_, name="feature"),
        name="importance",
    ).sort_values(ascending=False)


def permutation_importances(
    model: RegressorMixin,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    n_repeats: int = PERMUTATION_REPEATS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Compute permutation importance on the test set.

    The importance of a feature is the mean drop in test R² when its values
    are shuffled. Unlike impurity importance it is measured on unseen data
    and works for any model, but correlated features share credit.

    :return: `mean` and `std` of the R² drop per feature, sorted by `mean`
    """
    result = permutation_importance(
        model, X_test, y_test, n_repeats=n_repeats,
        random_state=random_state, scoring="r2",
    )
    frame = pd.DataFrame(
        {"mean": result.importances_mean, "std": result.importances_std},
        index=pd.Index(X_test.columns, name="feature"),
    )
    return frame.sort_values("mean", ascending=False)


def explain_features(run: ModelRun) -> dict:
    """
    Compute every feature explanation for a `ModelRun`.

    :return: dict with `linear_coefficients`, `forest_importances`, and
        `permutation_importances` (one table per model)
    """
    return {
        "linear_coefficients": linear_coefficients(
            run.models[LINEAR], run.X_train
        ),
        "forest_importances": forest_importances(run.models[FOREST]),
        "permutation_importances": {
            name: permutation_importances(model, run.X_test, run.y_test)
            for name, model in run.models.items()
        },
    }


def plot_feature_importances(
    impurity: pd.Series, permutation: pd.DataFrame
) -> plt.Figure:
    """Compare impurity and permutation importance of the Random Forest."""
    labels = [str(f).split(" ")[0] for f in impurity.index]
    fig, (ax_imp, ax_perm) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_imp.barh(labels[::-1], impurity.to_numpy()[::-1])
    ax_imp.set_title("Impurity importance (training data)")
    ax_imp.set_xlabel("Mean decrease in impurity")
    permutation = permutation.loc[impurity.index]
    ax_perm.barh(
        labels[::-1], permutation["mean"].to_numpy()[::-1],
        xerr=permutation["std"].to_numpy()[::-1],
    )
    ax_perm.set_title("Permutation importance (test data)")
    ax_perm.set_xlabel("Mean decrease in R²")
    fig.suptitle("Random Forest feature importance")
    fig.tight_layout()
    return fig


# #############################################################################
# JSON summaries for the agent.
# #############################################################################


def _round(value: float) -> float:
    """Round a float for JSON output."""
    return round(float(value), DECIMALS)


def evaluation_summary(run: ModelRun, X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Summarize cross-validation, residuals, and split stability as JSON.

    :param run: models trained by `fit_and_evaluate(X, y)`
    :param X: full features, for the split-stability analysis
    :param y: full target
    :return: JSON-compatible dict
    """
    cv = cross_validate_models(run.X_train, run.y_train)
    residuals = residual_summary(
        prediction_frame(run.models, run.X_test, run.y_test)
    )
    stability = split_stability(X, y)
    summary = stability_summary(stability)
    pivot = stability.pivot(index="seed", columns="Model", values="RMSE")
    return {
        "cross_validation": {
            "folds": CV_FOLDS,
            "data": "training split only",
            "scores": {
                name: {k: _round(v) for k, v in row.items()}
                for name, row in cv.iterrows()
            },
        },
        "test_residuals": {
            name: {k: _round(v) for k, v in row.items()}
            for name, row in residuals.iterrows()
        },
        "split_stability": {
            "splits": len(STABILITY_SEEDS),
            "test_RMSE": {
                name: {
                    stat: _round(summary.loc[name, ("RMSE", stat)])
                    for stat in ("mean", "std", "min", "max")
                }
                for name in summary.index
            },
            "random_forest_lower_RMSE_splits": int(
                (pivot[FOREST] < pivot[LINEAR]).sum()
            ),
        },
        "notes": METRIC_NOTES,
    }


if __name__ == "__main__":
    models, comparison = train_models()

    print("\nHousing Price Analyzer - Model Comparison")
    print("-----------------------------------------")
    print(comparison.round(4).to_string())

    print("\nLinear Regression Coefficients:")
    linear_model = models[LINEAR]
    for feature, coefficient in zip(
        linear_model.feature_names_in_,
        linear_model.coef_,
    ):
        print(f"{feature}: {coefficient:.4f}")

    print("\nRandom Forest Feature Importances:")
    forest_model = models[FOREST]
    for feature, importance in zip(
        forest_model.feature_names_in_,
        forest_model.feature_importances_,
    ):
        print(f"{feature}: {importance:.4f}")
