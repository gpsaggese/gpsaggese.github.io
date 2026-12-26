"""
Semantic Kernel plugin for housing price analysis.

Every function returns a JSON string computed by the Part A modules
(`housing_data`, `housing_eda`, `housing_models`); the plugin does not
implement any analysis itself.

| Function | Part A source |
| --- | --- |
| `dataset_summary` | `housing_data.load_housing_data()` |
| `explore_data` | `housing_eda.exploration_summary()` |
| `analyze_correlations` | `housing_eda.correlation_summary()` |
| `compare_models` | `housing_models.train_models()` |
| `evaluate_models` | `housing_models.evaluation_summary()` |
| `explain_models` | fitted models, `housing_models.permutation_importances()` |
"""

import json
import threading
from collections.abc import Callable

import pandas as pd
from semantic_kernel.functions import kernel_function

import housing_eda
import housing_models
from housing_data import load_housing_data
from housing_models import train_models

DataLoader = Callable[[], tuple[pd.DataFrame, pd.Series]]

# Units of the UCI Real Estate Valuation columns; 1 ping is 3.3 m².
UNITS = {
    "X1 transaction date": "year",
    "X2 house age": "year",
    "X3 distance to the nearest MRT station": "meter",
    "X4 number of convenience stores": "store",
    "X5 latitude": "degree",
    "X6 longitude": "degree",
    "Y house price of unit area": "10,000 New Taiwan Dollar per ping",
}
EXPLANATION_NOTES = [
    "Each Linear Regression coefficient is the change in the target for a "
    "one-unit increase in that feature, holding the other features fixed. "
    "Raw coefficients are in different units, so their sizes are not "
    "directly comparable across features.",
    "Random Forest importances are the mean decrease in impurity on the "
    "training data. They show which features the model relies on, not "
    "that a feature causes price changes.",
    "Random Forest permutation importances are the mean decrease in test "
    "R2 when a feature is shuffled. They are measured on unseen data, but "
    "correlated features (e.g., MRT distance and longitude) share credit.",
]


class HousingAnalysisPlugin:
    """
    Expose housing analysis functions to Semantic Kernel.

    Results are cached per plugin instance: the dataset is loaded at most
    once, and the models are trained at most once, however many times the
    agent calls the functions. Failed loads are not cached. Use a new plugin
    instance to start from fresh data.
    """

    def __init__(self, data_loader: DataLoader = load_housing_data) -> None:
        """
        Initialize the plugin.

        :param data_loader: function returning the features `X` and the
            target `y`; defaults to downloading the UCI dataset, and can be
            replaced with a local data source (e.g., synthetic data in tests)
        """
        self._data_loader = data_loader
        self._lock = threading.Lock()
        self._data: tuple[pd.DataFrame, pd.Series] | None = None
        self._comparison: str | None = None
        self._models: dict | None = None
        self._cache: dict[str, str] = {}

    def _load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Return the dataset, loading it on first use."""
        with self._lock:
            if self._data is None:
                self._data = self._data_loader()
            return self._data

    def _train_models(self) -> dict:
        """Return the fitted models, training them and scoring on first use."""
        if self._models is None:
            X, y = self._load_data()
            models, comparison = train_models(X, y)
            result = {
                model_name: {
                    metric: float(value)
                    for metric, value in scores.items()
                }
                for model_name, scores in comparison.to_dict(
                    orient="index"
                ).items()
            }
            self._comparison = json.dumps(result)
            self._models = models
        return self._models

    def _model_run(self) -> housing_models.ModelRun:
        """Return the fitted models with the split they were trained on."""
        models = self._train_models()
        X, y = self._load_data()
        # `split_data()` is deterministic, so this is the split that
        # `train_models()` used.
        X_train, X_test, y_train, y_test = housing_models.split_data(X, y)
        return housing_models.ModelRun(
            models=models,
            comparison=pd.DataFrame(json.loads(self._comparison)).T,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
        )

    def _cached(self, name: str, compute: Callable[[], dict]) -> str:
        """Return the JSON result `name`, computing it on first use."""
        if name not in self._cache:
            self._cache[name] = json.dumps(compute())
        return self._cache[name]

    @kernel_function(
        name="explore_data",
        description=(
            "Exploratory analysis of the housing dataset: duplicate counts, "
            "price distribution, per-column mean, std, min, median, max, "
            "skewness, and IQR outlier counts."
        ),
    )
    def explore_data(self) -> str:
        return self._cached(
            "explore_data",
            lambda: housing_eda.exploration_summary(*self._load_data()),
        )

    @kernel_function(
        name="analyze_correlations",
        description=(
            "Pearson and Spearman correlation of each feature with the "
            "price, the strongest positive and negative relationships, and "
            "strongly correlated feature pairs. Correlation is not causation."
        ),
    )
    def analyze_correlations(self) -> str:
        return self._cached(
            "analyze_correlations",
            lambda: housing_eda.correlation_summary(*self._load_data()),
        )

    @kernel_function(
        name="evaluate_models",
        description=(
            "Check how reliable the model comparison is: 5-fold "
            "cross-validation on the training split, test residual "
            "statistics, and test RMSE over 10 different train/test splits."
        ),
    )
    def evaluate_models(self) -> str:
        return self._cached(
            "evaluate_models",
            lambda: housing_models.evaluation_summary(
                self._model_run(), *self._load_data()
            ),
        )

    @kernel_function(
        name="dataset_summary",
        description=(
            "Get the housing dataset's number of rows, feature names, "
            "target name, and missing-value count."
        ),
    )
    def dataset_summary(self) -> str:
        X, y = self._load_data()

        result = {
            "rows": len(X),
            "features": list(X.columns),
            "target": y.name,
            "missing_values": int(X.isna().sum().sum() + y.isna().sum()),
        }
        return json.dumps(result)

    @kernel_function(
        name="compare_models",
        description=(
            "Train Linear Regression and Random Forest on the same "
            "train/test split and return their test MAE, RMSE, and R2 scores."
        ),
    )
    def compare_models(self) -> str:
        self._train_models()
        return self._comparison

    @kernel_function(
        name="explain_models",
        description=(
            "Explain the models trained by compare_models: Linear Regression "
            "coefficients with feature units, and Random Forest impurity "
            "and permutation importances ranked from highest to lowest. "
            "Coefficients are in different units and cannot rank features; "
            "importances do not show causation."
        ),
    )
    def explain_models(self) -> str:
        models = self._train_models()
        _, y = self._load_data()
        linear = models["Linear Regression"]
        forest = models["Random Forest"]
        target_unit = UNITS.get(y.name)

        coefficients = []
        for feature, coefficient in zip(
            linear.feature_names_in_, linear.coef_
        ):
            feature_unit = UNITS.get(feature)
            coefficients.append({
                "feature": feature,
                "coefficient": float(coefficient),
                "feature_unit": feature_unit,
                "coefficient_unit": (
                    f"{target_unit} per {feature_unit}"
                    if target_unit and feature_unit
                    else None
                ),
            })

        ranked = sorted(
            zip(forest.feature_names_in_, forest.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
        importances = [
            {"rank": rank, "feature": feature, "importance": float(value)}
            for rank, (feature, value) in enumerate(ranked, start=1)
        ]
        if "permutation" not in self._cache:
            run = self._model_run()
            table = housing_models.permutation_importances(
                forest, run.X_test, run.y_test
            )
            self._cache["permutation"] = json.dumps([
                {
                    "rank": rank,
                    "feature": feature,
                    "mean_r2_decrease": round(float(row["mean"]), 4),
                    "std": round(float(row["std"]), 4),
                }
                for rank, (feature, row) in enumerate(
                    table.iterrows(), start=1
                )
            ])

        result = {
            "target": {"name": y.name, "unit": target_unit},
            "linear_regression": {
                "intercept": float(linear.intercept_),
                "coefficients": coefficients,
            },
            "random_forest": {
                "feature_importances": importances,
                "permutation_importances": json.loads(
                    self._cache["permutation"]
                ),
            },
            "notes": EXPLANATION_NOTES,
        }
        return json.dumps(result)
