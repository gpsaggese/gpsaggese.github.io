
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROCESSED_DIR


# --------------------------------------------------
# Configuration
# --------------------------------------------------

TARGET = "abs_abnormal_return"

NUMERIC_FEATURES = [
    "volatility_20d",
    "market_volatility_20d",
    "stock_momentum_20d",
    "previous_abs_abnormal_return"
]

CATEGORICAL_FEATURES = [
    "market_period"
]


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

def create_ridge_model(alpha):

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    transformers = [
        ("numeric", numeric_pipeline, NUMERIC_FEATURES)
    ]

    if CATEGORICAL_FEATURES:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=alpha))
        ]
    )


def create_random_forest_model(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    max_features=1.0,
    random_state=42
):

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    transformers = [
        ("numeric", numeric_pipeline, NUMERIC_FEATURES)
    ]

    if CATEGORICAL_FEATURES:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                random_state=random_state,
                n_jobs=2
            ))
        ]
    )


def tune_random_forest(X_train, y_train, train_dates, train):

    parameter_grid = [
        {
            "max_depth": depth,
            "min_samples_leaf": leaf,
            "max_features": features
        }
        for depth in [3, 5, 10, None]
        for leaf in [2, 5, 10]
        for features in [0.7, 1.0]
    ]

    time_splitter = TimeSeriesSplit(n_splits=5)

    cv_results = []

    for params in parameter_grid:

        fold_maes = []

        for train_idx, val_idx in time_splitter.split(train_dates):

            fold_train_dates = train_dates[train_idx]
            fold_val_dates = train_dates[val_idx]

            fold_train = train[
                train["filing_date"].isin(fold_train_dates)
            ]

            fold_val = train[
                train["filing_date"].isin(fold_val_dates)
            ]

            model = create_random_forest_model(
                n_estimators=100,
                max_depth=params["max_depth"],
                min_samples_leaf=params["min_samples_leaf"],
                max_features=params["max_features"]
            )

            model.fit(
                fold_train[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
                fold_train[TARGET]
            )

            predictions = model.predict(
                fold_val[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
            )

            fold_maes.append(
                mean_absolute_error(
                    fold_val[TARGET],
                    predictions
                )
            )

        cv_results.append({
            **params,
            "mean_cv_mae": np.mean(fold_maes)
        })

    results = pd.DataFrame(cv_results)

    best_index = results["mean_cv_mae"].idxmin()

    best_params = {
        key: results.loc[best_index, key]
        for key in ["max_depth", "min_samples_leaf", "max_features"]
    }

    if pd.isna(best_params["max_depth"]):
        best_params["max_depth"] = None
    else:
        best_params["max_depth"] = int(best_params["max_depth"])

    best_params["min_samples_leaf"] = int(
        best_params["min_samples_leaf"]
    )

    best_params["max_features"] = float(
        best_params["max_features"]
    )

    return results.sort_values("mean_cv_mae"), best_params
# --------------------------------------------------
# Main modeling pipeline
# --------------------------------------------------

def main():

    input_path = (
        PROCESSED_DIR / "earnings_features.csv"
    )

    events = pd.read_csv(input_path)

    print("Loaded observations:", len(events))

    # Convert filing dates
    events["filing_date"] = pd.to_datetime(
        events["filing_date"]
    )

    # Remove observations without a target
    events = events.dropna(
        subset=[TARGET]
    ).copy()

    # Sort chronologically
    events = events.sort_values(
        "filing_date"
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Chronological train/test split
    # Keep observations on the same date together
    # --------------------------------------------------

    unique_dates = np.sort(
        events["filing_date"].unique()
    )

    split_index = int(
        len(unique_dates) * 0.80
    )

    cutoff_date = unique_dates[split_index]

    train = events[
        events["filing_date"] < cutoff_date
    ].copy()

    test = events[
        events["filing_date"] >= cutoff_date
    ].copy()

    print("\nTrain/test split:")
    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Training period:",
          train["filing_date"].min(),
          "to",
          train["filing_date"].max())
    print("Testing period:",
          test["filing_date"].min(),
          "to",
          test["filing_date"].max())

    # --------------------------------------------------
    # Prepare predictors and target
    # --------------------------------------------------

    feature_columns = (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    X_train = train[feature_columns]
    X_test = test[feature_columns]

    y_train = train[TARGET]
    y_test = test[TARGET]

    # --------------------------------------------------
    # Preprocessing
    # --------------------------------------------------

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline,
             CATEGORICAL_FEATURES)
        ]
    )

    # --------------------------------------------------
    # Baseline model
    # Predict the training-set mean
    # --------------------------------------------------

    baseline = DummyRegressor(
        strategy="mean"
    )

    baseline.fit(
        X_train,
        y_train
    )

    baseline_predictions = baseline.predict(
        X_test
    )

        # --------------------------------------------------
    # Tune Ridge alpha using chronological CV
    # --------------------------------------------------

    unique_train_dates = np.sort(
        train["filing_date"].unique()
    )

    time_splitter = TimeSeriesSplit(
        n_splits=5
    )

    alpha_values = [
        0.001, 0.01, 0.1, 1.0, 10.0, 100.0
    ]

    cv_results = []

    for alpha in alpha_values:

        fold_maes = []

        for train_idx, val_idx in time_splitter.split(
            unique_train_dates
        ):

            fold_train_dates = unique_train_dates[train_idx]
            fold_val_dates = unique_train_dates[val_idx]

            fold_train = train[
                train["filing_date"].isin(fold_train_dates)
            ]

            fold_val = train[
                train["filing_date"].isin(fold_val_dates)
            ]

            model = create_ridge_model(alpha)

            model.fit(
                fold_train[feature_columns],
                fold_train[TARGET]
            )

            predictions = model.predict(
                fold_val[feature_columns]
            )

            fold_maes.append(
                mean_absolute_error(
                    fold_val[TARGET],
                    predictions
                )
            )

        cv_results.append({
            "alpha": alpha,
            "mean_cv_mae": np.mean(fold_maes)
        })

    cv_results_df = pd.DataFrame(cv_results)

    print("\nRidge cross-validation results:")
    print(cv_results_df.to_string(index=False))

    best_alpha = cv_results_df.loc[
        cv_results_df["mean_cv_mae"].idxmin(),
        "alpha"
    ]

    print("\nBest alpha:", best_alpha)

    # --------------------------------------------------
    # Train final Ridge model using best alpha
    # --------------------------------------------------

    ridge_model = create_ridge_model(best_alpha)

    ridge_model.fit(
        X_train,
        y_train
    )
    # --------------------------------------------------
    # Ridge coefficient analysis
    # --------------------------------------------------

    fitted_preprocessor = ridge_model.named_steps["preprocessor"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    coefficients = ridge_model.named_steps["regressor"].coef_

    coefficient_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients
    })

    coefficient_df["absolute_coefficient"] = (
        coefficient_df["coefficient"].abs()
    )

    coefficient_df = coefficient_df.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    print("\nRidge regression coefficients:")
    print(
        coefficient_df.to_string(index=False)
    )

    ridge_predictions = ridge_model.predict(
        X_test
    )

    # --------------------------------------------------
    # Tune Random Forest using chronological CV
    # --------------------------------------------------

    unique_train_dates = np.sort(
        train["filing_date"].unique()
    )

    rf_cv_results, best_rf_params = tune_random_forest(
        X_train,
        y_train,
        unique_train_dates,
        train
    )

    print("\nRandom Forest cross-validation results:")
    print(rf_cv_results.head(10).to_string(index=False))

    print("\nBest Random Forest parameters:")
    print(best_rf_params)

    # --------------------------------------------------
    # Train final Random Forest model
    # --------------------------------------------------

    random_forest = create_random_forest_model(
        n_estimators=300,
        **best_rf_params
    )

    random_forest.fit(
        X_train,
        y_train
    )

    random_forest_predictions = random_forest.predict(
        X_test
    )


    # --------------------------------------------------
    # Random Forest permutation importance
    # --------------------------------------------------

    importance = permutation_importance(
        random_forest,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=30,
        random_state=42,
        n_jobs=2
    )

    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    }).sort_values(
        "importance_mean",
        ascending=False
    )

    print("\nRandom Forest permutation importance:")
    print(importance_df.to_string(index=False))
    # --------------------------------------------------
    # Evaluate models
    # --------------------------------------------------

    results = []

    results.append(
        evaluate_model(
            "Mean baseline",
            y_test,
            baseline_predictions
        )
    )

    results.append(
        evaluate_model(
            "Ridge regression",
            y_test,
            ridge_predictions
        )
    )

    results.append(
        evaluate_model(
            "Random Forest",
            y_test,
            random_forest_predictions
            )
    )

    results_df = pd.DataFrame(results)

    print("\nModel performance:")
    print(results_df.to_string(index=False))

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    metrics_path = (
        PROCESSED_DIR / "model_metrics.csv"
    )

    results_df.to_csv(
        metrics_path,
        index=False
    )

    predictions_df = pd.DataFrame({
        "ticker": test["ticker"].values,
        "filing_date": test["filing_date"].values,
        "actual": y_test.values,
        "baseline_prediction": baseline_predictions,
        "ridge_prediction": ridge_predictions,
        "random_forest_prediction": random_forest_predictions
    })

    predictions_path = (
        PROCESSED_DIR / "test_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print("\nSaved metrics:", metrics_path)
    print("Saved predictions:", predictions_path)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(9, 7))

    plt.scatter(
        y_test,
        ridge_predictions,
        alpha=0.6,
        label="Ridge"
    )

    plt.scatter(
        y_test,
        random_forest_predictions,
        alpha=0.6,
        label="Random Forest"
    )

    max_value = max(
        y_test.max(),
        ridge_predictions.max(),
        random_forest_predictions.max()
    )

    plt.plot(
        [0, max_value],
        [0, max_value],
        linestyle="--",
        label="Perfect predictions"
    )

    plt.xlabel("Actual Absolute Abnormal Return")
    plt.ylabel("Predicted Absolute Abnormal Return")
    plt.title("Predicted vs. Actual Earnings Reactions")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "outputs/predicted_vs_actual.png",
        dpi=300
    )

    plt.close()

if __name__ == "__main__":
    main()
