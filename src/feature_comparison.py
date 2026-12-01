import numpy as np
import pandas as pd

import src.model as model

from src.config import PROCESSED_DIR
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error


def run_variant(events, train, test, categorical_features, variant_name):

    # Configure the existing model functions for this variant
    model.CATEGORICAL_FEATURES = categorical_features

    feature_columns = (
        model.NUMERIC_FEATURES + model.CATEGORICAL_FEATURES
    )

    X_train = train[feature_columns]
    X_test = test[feature_columns]

    y_train = train[model.TARGET]
    y_test = test[model.TARGET]

    print(f"\n{'=' * 55}")
    print(f"EXPERIMENT: {variant_name}")
    print(f"Features: {feature_columns}")
    print(f"{'=' * 55}")

    results = []
    predictions_output = pd.DataFrame({
        "ticker": test["ticker"].values,
        "filing_date": test["filing_date"].values,
        "market_period": test["market_period"].values,
        "actual": y_test.values,
        "variant": variant_name
    })

    # Mean baseline
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    results.append(
        model.evaluate_model(
            f"{variant_name} - Mean baseline",
            y_test,
            baseline_predictions
        )
    )

    predictions_output["baseline_prediction"] = baseline_predictions

    # Ridge chronological cross-validation
    unique_train_dates = np.sort(
        train["filing_date"].unique()
    )

    splitter = TimeSeriesSplit(n_splits=5)
    alpha_values = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    ridge_cv_results = []

    for alpha in alpha_values:

        fold_maes = []

        for train_idx, val_idx in splitter.split(unique_train_dates):

            fold_train_dates = unique_train_dates[train_idx]
            fold_val_dates = unique_train_dates[val_idx]

            fold_train = train[
                train["filing_date"].isin(fold_train_dates)
            ]

            fold_val = train[
                train["filing_date"].isin(fold_val_dates)
            ]

            ridge = model.create_ridge_model(alpha)

            ridge.fit(
                fold_train[feature_columns],
                fold_train[model.TARGET]
            )

            fold_predictions = ridge.predict(
                fold_val[feature_columns]
            )

            fold_maes.append(
                mean_absolute_error(
                    fold_val[model.TARGET],
                    fold_predictions
                )
            )

        ridge_cv_results.append({
            "alpha": alpha,
            "mean_cv_mae": np.mean(fold_maes)
        })

    ridge_cv_results = pd.DataFrame(ridge_cv_results)

    best_alpha = ridge_cv_results.loc[
        ridge_cv_results["mean_cv_mae"].idxmin(),
        "alpha"
    ]

    print("\nBest Ridge alpha:", best_alpha)

    ridge = model.create_ridge_model(best_alpha)
    ridge.fit(X_train, y_train)

    ridge_predictions = ridge.predict(X_test)

    results.append(
        model.evaluate_model(
            f"{variant_name} - Ridge",
            y_test,
            ridge_predictions
        )
    )

    predictions_output["ridge_prediction"] = ridge_predictions

    # Random Forest chronological cross-validation
    rf_cv_results, best_rf_params = model.tune_random_forest(
        X_train,
        y_train,
        unique_train_dates,
        train
    )

    print("\nBest Random Forest parameters:")
    print(best_rf_params)

    if best_rf_params["max_depth"] is not None:
        best_rf_params["max_depth"] = int(best_rf_params["max_depth"])

    random_forest = model.create_random_forest_model(
        n_estimators=300,
        **best_rf_params
    )

    random_forest.fit(X_train, y_train)

    rf_predictions = random_forest.predict(X_test)

    results.append(
        model.evaluate_model(
            f"{variant_name} - Random Forest",
            y_test,
            rf_predictions
        )
    )

    predictions_output["random_forest_prediction"] = rf_predictions

    return results, predictions_output


def main():

    input_path = PROCESSED_DIR / "earnings_features.csv"

    events = pd.read_csv(input_path)

    print("Loaded feature observations:", len(events))

    events["filing_date"] = pd.to_datetime(
        events["filing_date"]
    )

    events = events.dropna(
        subset=[model.TARGET]
    ).copy()

    # Exclude during-market announcements from both experiments
    events = events[
        events["market_period"].isin(
            ["pre_market", "after_hours"]
        )
    ].copy()

    events = events.sort_values(
        "filing_date"
    ).reset_index(drop=True)

    print("Eligible observations:", len(events))

    unique_dates = np.sort(
        events["filing_date"].unique()
    )

    split_index = int(len(unique_dates) * 0.80)
    cutoff_date = unique_dates[split_index]

    train = events[
        events["filing_date"] < cutoff_date
    ].copy()

    test = events[
        events["filing_date"] >= cutoff_date
    ].copy()

    print("\nShared chronological split:")
    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Training end:", train["filing_date"].max())
    print("Testing start:", test["filing_date"].min())

    # Variant A: numeric features plus announcement timing
    results_a, predictions_a = run_variant(
        events,
        train,
        test,
        ["market_period"],
        "with_market_period"
    )

    # Variant B: numeric features only
    results_b, predictions_b = run_variant(
        events,
        train,
        test,
        [],
        "without_market_period"
    )

    # Restore the original model configuration
    model.CATEGORICAL_FEATURES = ["market_period"]

    metrics = pd.DataFrame(results_a + results_b)

    predictions = pd.concat(
        [predictions_a, predictions_b],
        ignore_index=True
    )

    metrics_path = (
        PROCESSED_DIR / "feature_comparison_metrics.csv"
    )

    predictions_path = (
        PROCESSED_DIR / "feature_comparison_predictions.csv"
    )

    metrics.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)

    print("\nFeature comparison results:")
    print(metrics.to_string(index=False))

    print("\nSaved metrics:", metrics_path)
    print("Saved predictions:", predictions_path)


if __name__ == "__main__":
    main()
