
import pandas as pd
import numpy as np

from pathlib import Path

from src.config import PROCESSED_DIR

PREDICTIONS_PATH = PROCESSED_DIR / "test_predictions.csv"
FEATURES_PATH = PROCESSED_DIR / "earnings_features.csv"


def main():

    predictions = pd.read_csv(PREDICTIONS_PATH)
    features = pd.read_csv(FEATURES_PATH)

    # Join test predictions to their original observations.
    # Use ticker and filing_date as the event identifiers.
    predictions["filing_date"] = pd.to_datetime(
        predictions["filing_date"]
    )

    features["filing_date"] = pd.to_datetime(
        features["filing_date"]
    )

    data = predictions.merge(
        features[
            [
                "ticker",
                "filing_date",
                "market_period",
                "abs_abnormal_return"
            ]
        ],
        on=["ticker", "filing_date"],
        how="left",
        validate="one_to_one"
    )

    # Calculate residuals for both models.
    for model in ["ridge", "random_forest"]:

        prediction_column = f"{model}_prediction"

        data[f"{model}_residual"] = (
            data["abs_abnormal_return"]
            - data[prediction_column]
        )

        data[f"{model}_absolute_error"] = (
            data[f"{model}_residual"].abs()
        )

    print("\nPrediction dataset:")
    print(data.shape)

    print("\nPerformance by announcement period:")

    period_summary = data.groupby("market_period").agg(
        observations=("ticker", "count"),

        mean_actual_reaction=(
            "abs_abnormal_return",
            "mean"
        ),

        ridge_mae=(
            "ridge_absolute_error",
            "mean"
        ),

        random_forest_mae=(
            "random_forest_absolute_error",
            "mean"
        )
    )

    print(period_summary.round(4))
    print(
        data.groupby("market_period")[
            [
                "ridge_absolute_error",
                "random_forest_absolute_error"
            ]
        ].mean().round(4)
    )

    print("\nLargest Ridge prediction errors:")

    print(
        data.nlargest(10, "ridge_absolute_error")[
            [
                "ticker",
                "filing_date",
                "market_period",
                "abs_abnormal_return",
                "ridge_prediction",
                "ridge_absolute_error"
            ]
        ].to_string(index=False)
    )

    print("\nLargest Random Forest prediction errors:")

    print(
        data.nlargest(10, "random_forest_absolute_error")[
            [
                "ticker",
                "filing_date",
                "market_period",
                "abs_abnormal_return",
                "random_forest_prediction",
                "random_forest_absolute_error"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
