"""Create local-only descriptive summaries and plots for the airline panel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dowhy_oil_utils import validate_dataset


RETURNS = [
    "dal_return_pct",
    "ual_return_pct",
    "luv_return_pct",
    "portfolio_return_pct",
]


def describe(panel_path: Path, output_dir: Path) -> dict[str, Path]:
    panel = pd.read_csv(panel_path)
    reference = json.loads((ROOT / "data/manifest.json").read_text())["airline_price_source"]["analysis_panel"]
    validate_dataset(panel, {"shock_mean": reference["shock_sample_mean"],
                             "shock_sd": reference["shock_sample_standard_deviation_ddof_1"]})
    panel["month"] = pd.to_datetime(panel["month"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in [*RETURNS, "supply_news_shock", "shock_sd"]:
        if name not in panel or panel[name].isna().any():
            raise ValueError(f"missing or incomplete required field: {name}")

    summary = panel[[*RETURNS, "supply_news_shock", "shock_sd"]].describe(
        percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
    ).T
    summary.index.name = "series"
    summary.to_csv(output_dir / "airline_descriptive_summary.csv", float_format="%.8g")

    subperiods = {
        "full_sample": pd.Series(True, index=panel.index),
        "pre_UAL_transition": panel["month"] < "2010-10-01",
        "post_UAL_transition": panel["month"] >= "2010-10-01",
        "excluding_2020_03_through_2021_12": ~panel["month"].between(
            "2020-03-01", "2021-12-01"
        ),
    }
    period_rows = []
    for label, mask in subperiods.items():
        sample = panel.loc[mask]
        period_rows.append(
            {
                "period": label,
                "n_months": len(sample),
                "start": sample["month"].min().strftime("%Y-%m"),
                "end": sample["month"].max().strftime("%Y-%m"),
                "portfolio_mean_pct": sample["portfolio_return_pct"].mean(),
                "portfolio_sd_pct": sample["portfolio_return_pct"].std(ddof=1),
                "shock_mean_source_units": sample["supply_news_shock"].mean(),
                "shock_sd_source_units": sample["supply_news_shock"].std(ddof=1),
                "same_month_correlation": sample["portfolio_return_pct"].corr(
                    sample["supply_news_shock"]
                ),
            }
        )
    pd.DataFrame(period_rows).to_csv(
        output_dir / "airline_period_sensitivity.csv", index=False, float_format="%.8g"
    )

    panel["wti_change_usd"] = panel["wti_price_usd"].diff()
    associations = []
    for predictor, unit in (("shock_sd", "one full-panel shock SD"),
                            ("wti_change_usd", "one dollar per barrel monthly WTI change")):
        sample = panel[["portfolio_return_pct", predictor]].dropna()
        fit = sm.OLS(sample["portfolio_return_pct"], sm.add_constant(sample[predictor])).fit(
            cov_type="HAC", cov_kwds={"maxlags": 12}
        )
        for term in fit.params.index:
            associations.append({
                "predictor": predictor, "predictor_unit": unit, "term": term,
                "estimate": fit.params[term], "hac_se_lags_12": fit.bse[term],
                "ci95_low": fit.conf_int().loc[term, 0], "ci95_high": fit.conf_int().loc[term, 1],
                "p_value": fit.pvalues[term], "n_months": len(sample),
                "sample_start": panel.loc[sample.index, "month"].min().strftime("%Y-%m-%d"),
                "sample_end": panel.loc[sample.index, "month"].max().strftime("%Y-%m-%d"),
                "interpretation": "descriptive association; no causal identification",
            })
    pd.DataFrame(associations).to_csv(output_dir / "airline_descriptive_association.csv", index=False)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    for col in RETURNS[:3]:
        axes[0].plot(panel["month"], panel[col], label=col[:3].upper(), linewidth=0.8)
    axes[0].set_ylabel("Monthly return (%)")
    axes[0].legend(ncol=3, frameon=False)
    axes[0].axhline(0, color="black", linewidth=0.6)
    axes[1].plot(panel["month"], panel["portfolio_return_pct"], color="#275D8C", linewidth=0.8)
    axes[1].set_ylabel("Equal-weight return (%)")
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[2].plot(panel["month"], panel["shock_sd"], color="#B05035", linewidth=0.8)
    axes[2].set_ylabel("Shock (sample SD units)")
    axes[2].set_xlabel("Month")
    axes[2].axhline(0, color="black", linewidth=0.6)
    fig.suptitle("Airline returns and oil supply news shock")
    fig.savefig(output_dir / "airline_panel_descriptive.png", dpi=160,
                metadata={"Software": "Matplotlib"})
    plt.close(fig)

    return {
        "summary": output_dir / "airline_descriptive_summary.csv",
        "periods": output_dir / "airline_period_sensitivity.csv",
        "association": output_dir / "airline_descriptive_association.csv",
        "plot": output_dir / "airline_panel_descriptive.png",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", type=Path,
        default=ROOT / "data" / "processed" / "airline_shock_panel_monthly.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "generated"
    )
    args = parser.parse_args()
    outputs = describe(args.panel, args.output_dir)
    print("Created local-only descriptive outputs:")
    for path in outputs.values():
        print(path)


if __name__ == "__main__":
    main()
