"""Estimate and validate the airline response using local Yahoo adjusted closes."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dowhy_oil_robustness import plot_hidden_confounding, run_robustness
from dowhy_oil_utils import (
    AIRLINE_RETURNS,
    _horizon_design,
    dowhy_backdoor_estimate,
    estimate_effects,
    estimation_config,
    sha256_file,
    validate_dataset,
    validate_months,
)
from prepare_shock_data import prepare as prepare_shocks
from prepare_wti_context import prepare as prepare_wti


CONTEXT_FILE = ROOT / "data/processed/shock_wti_context_monthly.csv"
OUTPUT_DIR = ROOT / "results/generated/yahoo_airline_validation"
PORTFOLIO = "portfolio_return_pct"


def validate_holdout(panel: pd.DataFrame, config: dict, split: str) -> pd.DataFrame:
    """Compare frozen training predictions and independently fitted slopes."""
    train = panel.loc[panel["month"] < split].copy()
    test = panel.loc[panel["month"] >= split].copy()
    mean = train["supply_news_shock"].mean()
    sd = train["supply_news_shock"].std(ddof=1)
    for sample in (train, test):
        sample["training_scaled_shock"] = (sample["supply_news_shock"] - mean) / sd
    spec = {**config, "treatment": "training_scaled_shock", "outcomes": (PORTFOLIO,)}
    training_estimates = estimate_effects(train, spec).set_index("horizon_months")
    test_estimates = estimate_effects(test, spec).set_index("horizon_months")
    rows = []
    for horizon in config["horizons"]:
        early = _horizon_design(train, spec["treatment"], PORTFOLIO, (), horizon)
        later = _horizon_design(test, spec["treatment"], PORTFOLIO, (), horizon)
        training_fit = training_estimates.loc[horizon]
        test_fit = test_estimates.loc[horizon]
        baseline = early["_outcome"].mean()
        slope = training_fit["estimate"]
        prediction = baseline + slope * (later["_treatment"] - early["_treatment"].mean())
        observed = later["_outcome"]
        rows.append({
            "horizon_months": horizon,
            "training_estimate": slope,
            "training_ci_lower": training_fit["ci_lower"],
            "training_ci_upper": training_fit["ci_upper"],
            "holdout_estimate": test_fit["estimate"],
            "holdout_ci_lower": test_fit["ci_lower"],
            "holdout_ci_upper": test_fit["ci_upper"],
            "training_n_months": len(early),
            "holdout_n_months": len(later),
            "shock_model_rmse_pp": np.sqrt(((observed - prediction) ** 2).mean()),
            "training_mean_rmse_pp": np.sqrt(((observed - baseline) ** 2).mean()),
            "training_shock_mean": mean,
            "training_shock_sd": sd,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-revised-prices", action="store_true", help="Run with a revised Yahoo price snapshot")
    args = parser.parse_args()

    manifest_path = ROOT / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    yahoo = manifest["yahoo_airline_prices"]
    price_file = ROOT / yahoo["normalized_file"]
    price_hash = sha256_file(price_file)
    matches_reference = price_hash == yahoo["normalized_sha256"]
    if not matches_reference and not args.allow_revised_prices:
        raise ValueError("Yahoo prices differ from the reference checksum. Review the prices before using --allow-revised-prices.")

    prices = pd.read_csv(price_file)
    months = validate_months(prices["month"])
    expected_months = pd.date_range("2007-12-01", "2025-12-01", freq="MS")
    closes = prices[["DAL", "UAL", "LUV"]].apply(pd.to_numeric, errors="raise")
    if not months.equals(expected_months) or not (np.isfinite(closes) & closes.gt(0)).all().all():
        raise ValueError("Expected positive, finite adjusted closes from Dec 2007 to Dec 2025")
    returns = closes.pct_change(fill_method=None).mul(100).iloc[1:]
    returns.columns = AIRLINE_RETURNS
    returns = returns.assign(month=prices["month"].iloc[1:], **{PORTFOLIO: returns.mean(axis=1)})

    shock_source = ROOT / "data/raw" / manifest["file"]
    wti_source = ROOT / manifest["auxiliary_sources"][0]["file"]
    shock_file = CONTEXT_FILE.with_name("oil_supply_news_monthly.csv")
    shock_record = prepare_shocks(shock_source, shock_file)
    wti_record = prepare_wti(wti_source, shock_file, CONTEXT_FILE)
    context = pd.read_csv(CONTEXT_FILE, usecols=["month", "supply_news_shock", "wti_price_usd"])
    panel = context.merge(returns, on="month", how="inner", validate="one_to_one")
    reference = manifest["airline_price_source"]["analysis_panel"]
    scale = {
        "shock_mean": reference["shock_sample_mean"],
        "shock_sd": reference["shock_sample_standard_deviation_ddof_1"],
    }
    panel["shock_sd"] = (panel["supply_news_shock"] - scale["shock_mean"]) / scale["shock_sd"]
    coverage = validate_dataset(panel, {
        **scale, "n_months": 216, "sample_start": "2008-01-01", "sample_end": "2025-12-01",
    })

    config = estimation_config(
        outcomes=(PORTFOLIO, *AIRLINE_RETURNS), data_manifest_id=f"yahoo-adjusted-monthly:{price_hash}",
    )
    estimates = estimate_effects(panel, config)
    same_month = estimates.loc[
        (estimates["outcome"] == PORTFOLIO) & (estimates["horizon_months"] == 0), "estimate"
    ].item()
    dowhy = dowhy_backdoor_estimate(panel, config, PORTFOLIO, 0)["point"]
    if not isclose(same_month, dowhy, rel_tol=0, abs_tol=1e-6):
        raise ValueError("Same-month portfolio estimates from DoWhy and OLS disagree")
    holdout = validate_holdout(panel, config, yahoo["holdout_start"])
    robustness, sensitivity = run_robustness(panel, {**config, **scale})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(OUTPUT_DIR / "estimates.csv", index=False)
    holdout.to_csv(OUTPUT_DIR / "holdout.csv", index=False)
    robustness.to_csv(OUTPUT_DIR / "robustness.csv", index=False)
    sensitivity.to_csv(OUTPUT_DIR / "hidden_confounding.csv", index=False)
    plot_hidden_confounding(sensitivity, OUTPUT_DIR / "hidden_confounding.png")
    (OUTPUT_DIR / "run_details.json").write_text(json.dumps({
        "price_source_urls": yahoo["urls"],
        "price_input_sha256": price_hash,
        "matches_reference_prices": matches_reference,
        "manifest_sha256": sha256_file(manifest_path),
        "oil_shock_source_sha256": shock_record["source_sha256"],
        "wti_source_sha256": sha256_file(wti_source),
        "wti_daily_observations": wti_record["wti_observations"],
        "shock_wti_context_sha256": sha256_file(CONTEXT_FILE),
        "coverage": coverage,
        "training_ends": "2019-12",
        "holdout_begins": yahoo["holdout_start"][:7],
        "same_month_ols": same_month,
        "same_month_dowhy": dowhy,
        "python_version": platform.python_version(),
        "package_versions": {
            name: version(name) for name in ("dowhy", "matplotlib", "numpy", "openpyxl", "pandas", "statsmodels")
        },
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
