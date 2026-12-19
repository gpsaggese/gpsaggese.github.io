"""Build the primary airline/shock/WTI monthly analysis table locally."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dowhy_oil_utils import sha256_file, validate_dataset, validate_months


AIRLINE_RETURNS = ("dal_return_pct", "ual_return_pct", "luv_return_pct")


def prepare(prices_path: Path, shock_wti_path: Path, output_path: Path,
            manifest_path: Path = ROOT / "data/manifest.json") -> dict:
    prices = pd.read_csv(prices_path)
    context = pd.read_csv(shock_wti_path)
    required_prices = {"month", *AIRLINE_RETURNS}
    required_context = {"month", "supply_news_shock", "wti_price_usd"}
    if not required_prices.issubset(prices.columns):
        raise ValueError(f"airline input must include {sorted(required_prices)}")
    if not required_context.issubset(context.columns):
        raise ValueError(f"shock/WTI input must include {sorted(required_context)}")
    validate_months(prices["month"])
    validate_months(context["month"])

    table = context[["month", "supply_news_shock", "wti_price_usd"]].merge(
        prices[["month", *AIRLINE_RETURNS]],
        on="month",
        how="inner",
        validate="one_to_one",
    ).sort_values("month")
    if table.empty or table.isna().any().any():
        raise ValueError("joined airline analysis table must have complete observations")
    periods = pd.PeriodIndex(table["month"], freq="M")
    if len(periods) > 1 and not ((periods.asi8[1:] - periods.asi8[:-1]) == 1).all():
        raise ValueError("joined analysis months must be consecutive")

    numeric = ["supply_news_shock", "wti_price_usd", *AIRLINE_RETURNS]
    for column in numeric:
        values = pd.to_numeric(table[column], errors="coerce")
        if values.isna().any() or not all(math.isfinite(float(x)) for x in values):
            raise ValueError(f"{column} contains missing, nonnumeric, or nonfinite values")
        table[column] = values.astype(float)
    manifest = json.loads(manifest_path.read_text())
    reference = manifest["airline_price_source"]["analysis_panel"]
    shock_mean = reference["shock_sample_mean"]
    shock_sd = reference["shock_sample_standard_deviation_ddof_1"]
    if not math.isfinite(shock_sd) or shock_sd <= 0:
        raise ValueError("supply shock must have positive finite sample standard deviation")
    table["shock_sd"] = (table["supply_news_shock"] - shock_mean) / shock_sd
    # Fixed universe with monthly rebalancing to one-third per airline.
    table["portfolio_return_pct"] = table[list(AIRLINE_RETURNS)].mean(axis=1)
    table = table[
        [
            "month",
            "supply_news_shock",
            "shock_sd",
            *AIRLINE_RETURNS,
            "portfolio_return_pct",
            "wti_price_usd",
        ]
    ]
    coverage = reference["coverage"]
    validation = validate_dataset(table, {
        "shock_mean": shock_mean, "shock_sd": shock_sd,
        "sample_start": coverage["start"] + "-01",
        "sample_end": coverage["end"] + "-01", "n_months": coverage["observations"],
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False, float_format="%.10g")
    return {
        "rows": len(table),
        "start": table["month"].iloc[0],
        "end": table["month"].iloc[-1],
        "columns": list(table.columns),
        "shock_standardization": {
            "sample_mean": shock_mean,
            "sample_standard_deviation_ddof_1": shock_sd,
            "frozen_full_panel_scale": True,
            "zero_represents": "full-panel source shock mean",
        },
        "portfolio_rule": "equal-weighted monthly rebalanced mean of DAL, UAL, and LUV total returns",
        "wti_role": "descriptive context only",
        "output": output_path.name,
        "output_sha256": sha256_file(output_path),
        "validation": validation,
        "excluded_context_months": int((~context["month"].isin(table["month"])).sum()),
        "excluded_return_months": int((~prices["month"].isin(table["month"])).sum()),
        "storage_note": "local-only; do not commit or redistribute Tiingo-derived prices or returns",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prices",
        type=Path,
        default=ROOT / "data" / "processed" / "airline_monthly_prices_returns.csv",
    )
    parser.add_argument(
        "--shock-wti",
        type=Path,
        default=ROOT / "data" / "processed" / "shock_wti_context_monthly.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "airline_shock_panel_monthly.csv",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.prices, args.shock_wti, args.output), indent=2))


if __name__ == "__main__":
    main()
