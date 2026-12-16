import numpy as np
import pandas as pd

import src.model as model

from src.config import PROCESSED_DIR
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit


def tune_ridge(train, feature_columns):

    unique_dates = np.sort(
        train["filing_date"].unique()
    )

    splitter = TimeSeriesSplit(n_splits=5)
    alpha_values = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    results = []

    for alpha in alpha_values:

        fold_maes = []

        for train_idx, val_idx in splitter.split(unique_dates):

            fold_train_dates = unique_dates[train_idx]
            fold_val_dates = unique_dates[val_idx]

            fold_train = train[
                train["filing_date"].isin(fold_train_dates)
            ]

            fold_val = train[
                train["filing_date"].isin(fold_val_dates)
            ]

            estimator = model.create_ridge_model(alpha)

            estimator.fit(
                fold_train[feature_columns],
                fold_train[model.TARGET]
            )

            predictions = estimator.predict(
                fold_val[feature_columns]
            )

            fold_maes.append(
                mean_absolute_error(
                    fold_val[model.TARGET],
                    predictions
                )
            )

        results.append({
            "alpha": alpha,
            "mean_cv_mae": np.mean(fold_maes)
        })

    results = pd.DataFrame(results)

    return results.loc[
        results["mean_cv_mae"].idxmin(), "alpha"
    ]


def calculate_importance(
    estimator,
    X_test,
    y_test,
    feature_columns,
    variant,
    model_name
):

    importance = permutation_importance(
        estimator,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=30,
        random_state=42,
        n_jobs=-1
    )

    results = pd.DataFrame({
        "variant": variant,
        "model": model_name,
        "feature": feature_columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    })

    return results.sort_values(
        "importance_mean",
        ascending=False
    )


def main():

    events = pd.read_csv(
        PROCESSED_DIR / "earnings_features.csv"
    )

    events["filing_date"] = pd.to_datetime(
        events["filing_date"]
    )

    events = events.dropna(
        subset=[model.TARGET]
    ).copy()

    events = events[
        events["market_period"].isin(
            ["pre_market", "after_hours"]
        )
    ].copy()

    events = events.sort_values(
        "filing_date"
    ).reset_index(drop=True)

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

    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Training end:", train["filing_date"].max())
    print("Testing start:", test["filing_date"].min())

    all_results = []

    variants = [
        ("with_market_period", ["market_period"]),
        ("without_market_period", [])
    ]

    for variant_name, categorical_features in variants:

        print(f"\n{'=' * 55}")
        print("FEATURE IMPORTANCE:", variant_name)
        print(f"{'=' * 55}")

        model.CATEGORICAL_FEATURES = categorical_features

        feature_columns = (
            model.NUMERIC_FEATURES + categorical_features
        )

        X_train = train[feature_columns]
        X_test = test[feature_columns]

        y_train = train[model.TARGET]
        y_test = test[model.TARGET]

        # Tune and fit Ridge
        best_alpha = tune_ridge(
            train,
            feature_columns
        )

        print("\nBest Ridge alpha:", best_alpha)

        ridge = model.create_ridge_model(best_alpha)
        ridge.fit(X_train, y_train)

        ridge_results = calculate_importance(
            ridge,
            X_test,
            y_test,
            feature_columns,
            variant_name,
            "Ridge"
        )

        all_results.append(ridge_results)

        # Tune and fit Random Forest
        _, best_params = model.tune_random_forest(
            X_train,
            y_train,
            np.sort(train["filing_date"].unique()),
            train
        )

        if best_params["max_depth"] is not None:
            best_params["max_depth"] = int(
                best_params["max_depth"]
            )

        print("\nBest Random Forest parameters:", best_params)

        random_forest = model.create_random_forest_model(
            n_estimators=300,
            **best_params
        )

        random_forest.fit(X_train, y_train)

        rf_results = calculate_importance(
            random_forest,
            X_test,
            y_test,
            feature_columns,
            variant_name,
            "Random Forest"
        )

        all_results.append(rf_results)

        print("\nRidge importance:")
        print(ridge_results.to_string(index=False))

        print("\nRandom Forest importance:")
        print(rf_results.to_string(index=False))

    # Restore the original model configuration
    model.CATEGORICAL_FEATURES = ["market_period"]

    final_results = pd.concat(
        all_results,
        ignore_index=True
    )

    output_path = (
        PROCESSED_DIR / "feature_importance.csv"
    )

    final_results.to_csv(
        output_path,
        index=False
    )

    print("\nSaved feature importance:", output_path)


if __name__ == "__main__":
    main()
