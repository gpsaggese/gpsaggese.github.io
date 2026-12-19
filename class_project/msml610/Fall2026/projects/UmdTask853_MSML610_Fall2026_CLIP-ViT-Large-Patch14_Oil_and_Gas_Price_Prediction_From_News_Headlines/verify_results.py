"""Independent verification of saved GeoEnergy evaluation artifacts."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


HORIZONS = (1, 5, 21, 63, 126, 252)
ASSETS = {"WTI", "Brent", "HenryHub"}
MODELS = {
    "price_full",
    "zero",
    "gated_price_residual",
    "gated_clip_only",
    "gated_counts",
    "gated_news",
    "ungated_news",
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify(root):
    results = []
    common_origins = {}

    for h in HORIZONS:
        forecasts = pd.read_csv(
            root / str(h) / "forecasts.csv"
        )
        reference = pd.read_csv(
            root / str(h) / "metrics.csv"
        )

        keys = ["asset", "model", "origin"]

        require(
            not forecasts.duplicated(keys).any(),
            f"H{h}: duplicate predictions",
        )

        require(
            set(forecasts["asset"]) == ASSETS,
            f"H{h}: unexpected assets",
        )

        require(
            np.isfinite(
                forecasts[["actual", "prediction"]]
            ).all().all(),
            f"H{h}: non-finite values",
        )

        origins = pd.to_datetime(forecasts["origin"])
        targets = pd.to_datetime(forecasts["target_end"])

        require(
            (targets > origins).all(),
            f"H{h}: invalid target dates",
        )

        weights = forecasts.filter(regex=r"^weight_")

        require(
            np.isfinite(weights).all().all()
            and ((weights >= 0) & (weights <= 1)).all().all(),
            f"H{h}: invalid gate weights",
        )

        for asset, data in forecasts.groupby("asset"):
            require(
                set(data["model"]) == MODELS,
                f"H{h} {asset}: unexpected model names",
            )

            baseline = data[
                data["model"] == "price_full"
            ].set_index("origin").sort_index()

            require(
                len(baseline) == 237,
                f"H{h} {asset}: expected 237 origins",
            )

            origin_set = set(baseline.index)

            if asset in common_origins:
                require(
                    origin_set == common_origins[asset],
                    f"H{h} {asset}: cross-horizon mismatch",
                )
            else:
                common_origins[asset] = origin_set

            base_rmse = np.sqrt(
                np.mean(
                    (baseline["actual"]
                     - baseline["prediction"]) ** 2
                )
            )

            for model, group in data.groupby("model"):
                group = group.set_index("origin").sort_index()

                require(
                    group.index.equals(baseline.index),
                    f"H{h} {asset} {model}: origin mismatch",
                )

                require(
                    np.allclose(
                        group["actual"],
                        baseline["actual"],
                        rtol=0,
                        atol=1e-12,
                    ),
                    f"H{h} {asset} {model}: target mismatch",
                )

                require(
                    group["target_end"].equals(
                        baseline["target_end"]
                    ),
                    f"H{h} {asset} {model}: date mismatch",
                )

                y = group["actual"].to_numpy()
                p = group["prediction"].to_numpy()

                rmse = np.sqrt(np.mean((y - p) ** 2))
                mae = np.mean(np.abs(y - p))
                direction = np.mean(np.sign(y) == np.sign(p))

                results.append({
                    "h": h,
                    "asset": asset,
                    "model": model,
                    "n": len(group),
                    "rmse": rmse,
                    "mae": mae,
                    "baseline": base_rmse,
                    "gain_pct": 100 * (1 - rmse / base_rmse),
                    "directional_accuracy": direction,
                })

        calculated = pd.DataFrame([
            row for row in results if row["h"] == h
        ])

        merged = calculated.merge(
            reference,
            on=["asset", "model"],
            suffixes=("_calc", "_ref"),
            validate="one_to_one",
        )

        require(
            len(merged) == len(reference) == len(calculated) == 21,
            f"H{h}: incomplete configuration coverage",
        )

        for metric in ["n", "rmse", "mae", "baseline", "gain_pct"]:
            np.testing.assert_allclose(
                merged[f"{metric}_calc"],
                merged[f"{metric}_ref"],
                rtol=1e-8,
                atol=1e-10,
                err_msg=f"H{h}: {metric} mismatch",
            )

        print(
            f"PASS | H={h:3d} | "
            f"{len(calculated)} configurations | "
            f"{len(forecasts)} predictions"
        )

    final = pd.DataFrame(results)

    require(len(final) == 126, "Expected 126 configurations")
    require(final["n"].sum() == 29862, "Expected 29,862 predictions")

    output = Path("validation")
    output.mkdir(exist_ok=True)

    final.to_csv(
        output / "verified_metrics.csv",
        index=False,
    )

    print("\nGATED NEWS PERFORMANCE")
    print(
        final[final["model"] == "gated_news"][
            ["h", "asset", "n", "rmse", "mae", "gain_pct"]
        ].to_string(index=False)
    )

    print("\nPASS: 126/126 evaluation configurations")
    print("PASS: 29,862/29,862 forecast records")
    print("PASS: RMSE, MAE and relative gain verification")
    print("PASS: Common origins and target consistency")
    print("PASS: Saved gate weight bounds")
    print("Saved: validation/verified_metrics.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    verify(args.results_dir)
