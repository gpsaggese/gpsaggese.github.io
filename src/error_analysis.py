
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

PREDICTIONS_FILE = PROCESSED_DIR / "test_predictions.csv"
FEATURES_FILE = PROCESSED_DIR / "earnings_features.csv"

MODEL_COLUMNS = {
    "Mean Baseline": "baseline_prediction",
    "Ridge": "ridge_prediction",
    "Random Forest": "random_forest_prediction",
}


def load_predictions():
    """Load held-out predictions and validate required columns."""
    df = pd.read_csv(PREDICTIONS_FILE)

    required = [
        "ticker",
        "filing_date",
        "actual",
        *MODEL_COLUMNS.values(),
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required prediction columns: {missing}")

    df["filing_date"] = pd.to_datetime(df["filing_date"])

    for column in ["actual", *MODEL_COLUMNS.values()]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["actual", *MODEL_COLUMNS.values()])

    return df


def add_market_period(df):
    """Attach announcement timing information when available."""
    if not FEATURES_FILE.exists():
        print("\nFeature file not found. Skipping market-period analysis.")
        return df

    features = pd.read_csv(FEATURES_FILE)

    required = {"ticker", "filing_date", "market_period"}

    if not required.issubset(features.columns):
        print("\nMarket-period columns unavailable. Skipping that analysis.")
        return df

    features["filing_date"] = pd.to_datetime(features["filing_date"])

    features = features[
        ["ticker", "filing_date", "market_period"]
    ].drop_duplicates(subset=["ticker", "filing_date"])

    return df.merge(
        features,
        on=["ticker", "filing_date"],
        how="left",
    )


def create_long_errors(df):
    """Convert predictions into one row per observation and model."""
    results = []

    for model_name, prediction_column in MODEL_COLUMNS.items():
        temp = df[
            ["ticker", "filing_date", "actual", prediction_column]
        ].copy()

        temp = temp.rename(
            columns={prediction_column: "prediction"}
        )

        temp["model"] = model_name

        # Positive error means overprediction.
        temp["error"] = temp["prediction"] - temp["actual"]
        temp["absolute_error"] = temp["error"].abs()
        temp["squared_error"] = temp["error"] ** 2

        results.append(temp)

    return pd.concat(results, ignore_index=True)


def summarize_errors(df, group_columns):
    """Calculate error metrics for each group."""
    records = []

    grouped = df.groupby(group_columns, observed=True)

    for group_key, group in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        record = dict(zip(group_columns, group_key))

        record.update({
            "observations": len(group),
            "mean_actual": group["actual"].mean(),
            "mean_prediction": group["prediction"].mean(),
            "mae": group["absolute_error"].mean(),
            "rmse": np.sqrt(group["squared_error"].mean()),
            "mean_error": group["error"].mean(),
            "median_absolute_error": group["absolute_error"].median(),
            "overprediction_rate": (group["error"] > 0).mean(),
        })

        records.append(record)

    return pd.DataFrame(records)


def main():
    print("Loading held-out predictions...")

    predictions = load_predictions()
    predictions = add_market_period(predictions)

    errors = create_long_errors(predictions)

    print(f"Loaded observations: {len(predictions)}")
    print(f"Models evaluated: {len(MODEL_COLUMNS)}")

    # 1. Overall model performance
    overall = summarize_errors(errors, ["model"])

    overall = overall.sort_values("mae")

    print("\n" + "=" * 65)
    print("OVERALL ERROR SUMMARY")
    print("=" * 65)
    print(overall.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    overall.to_csv(
        PROCESSED_DIR / "error_summary.csv",
        index=False,
    )

    # 2. Error by actual reaction size
    predictions["reaction_quartile"] = pd.qcut(
        predictions["actual"].rank(method="first"),
        q=4,
        labels=["Q1 - Smallest", "Q2", "Q3", "Q4 - Largest"],
    )

    quartile_data = predictions[
        ["ticker", "filing_date", "actual", "reaction_quartile"]
    ]

    quartile_errors = errors.merge(
        quartile_data,
        on=["ticker", "filing_date", "actual"],
        how="left",
    )

    by_quartile = summarize_errors(
        quartile_errors,
        ["model", "reaction_quartile"],
    )

    print("\n" + "=" * 65)
    print("ERROR BY ACTUAL REACTION SIZE")
    print("=" * 65)
    print(by_quartile.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    by_quartile.to_csv(
        PROCESSED_DIR / "error_by_reaction_size.csv",
        index=False,
    )

    # 3. Error by announcement period
    if "market_period" in predictions.columns:
        period_data = predictions[
            ["ticker", "filing_date", "market_period"]
        ]

        period_errors = errors.merge(
            period_data,
            on=["ticker", "filing_date"],
            how="left",
        ).dropna(subset=["market_period"])

        if not period_errors.empty:
            by_period = summarize_errors(
                period_errors,
                ["model", "market_period"],
            )

            print("\n" + "=" * 65)
            print("ERROR BY ANNOUNCEMENT PERIOD")
            print("=" * 65)
            print(by_period.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

            by_period.to_csv(
                PROCESSED_DIR / "error_by_market_period.csv",
                index=False,
            )

    # 4. Error by ticker
    by_ticker = summarize_errors(
        errors,
        ["model", "ticker"],
    )

    by_ticker = by_ticker.sort_values(
        ["model", "mae"],
        ascending=[True, False],
    )

    print("\n" + "=" * 65)
    print("TICKERS WITH HIGHEST AVERAGE ABSOLUTE ERROR")
    print("=" * 65)

    for model_name in MODEL_COLUMNS:
        print(f"\n{model_name}:")
        print(
            by_ticker[by_ticker["model"] == model_name]
            .head(10)
            .to_string(index=False, float_format=lambda x: f"{x:.5f}")
        )

    by_ticker.to_csv(
        PROCESSED_DIR / "error_by_ticker.csv",
        index=False,
    )

    # 5. Largest individual prediction errors
    largest_errors = (
        errors.sort_values("absolute_error", ascending=False)
        .groupby("model", group_keys=False)
        .head(15)
    )

    print("\n" + "=" * 65)
    print("15 LARGEST INDIVIDUAL PREDICTION ERRORS")
    print("=" * 65)

    for model_name in MODEL_COLUMNS:
        print(f"\n{model_name}:")
        print(
            largest_errors[largest_errors["model"] == model_name][
                [
                    "ticker",
                    "filing_date",
                    "actual",
                    "prediction",
                    "error",
                    "absolute_error",
                ]
            ].to_string(index=False, float_format=lambda x: f"{x:.5f}")
        )

    largest_errors.to_csv(
        PROCESSED_DIR / "largest_prediction_errors.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("ERROR ANALYSIS COMPLETE")
    print("=" * 65)
    print(f"Results saved in: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
