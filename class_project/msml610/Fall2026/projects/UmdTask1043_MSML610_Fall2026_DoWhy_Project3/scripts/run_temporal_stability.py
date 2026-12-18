"""Run the exploratory chronological stability supplement on the frozen panel."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dowhy_oil_temporal import DEFAULT_SPLIT, plot_temporal_estimates, temporal_stability
from dowhy_oil_utils import AIRLINE_RETURNS, estimation_config, sha256_file


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify inputs, save the supplement, and return its two result tables."""
    manifest_path = ROOT / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reference = manifest["airline_price_source"]["analysis_panel"]
    panel_path = ROOT / reference["file"]
    if sha256_file(panel_path) != reference["sha256"]:
        raise ValueError("panel checksum differs from the frozen reference")
    panel = pd.read_csv(panel_path, dtype={"month": str})
    config = estimation_config(
        outcomes=("portfolio_return_pct", *AIRLINE_RETURNS),
        data_manifest_id=reference["sha256"],
        shock_mean=reference["shock_sample_mean"],
        shock_sd=reference["shock_sample_standard_deviation_ddof_1"],
        sample_start=reference["coverage"]["start"] + "-01",
        sample_end=reference["coverage"]["end"] + "-01",
        n_months=reference["coverage"]["observations"],
    )
    estimates, changes = temporal_stability(panel, config)
    output = ROOT / "results/generated/temporal"
    output.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(output / "temporal_estimates.csv", index=False)
    changes.to_csv(output / "temporal_changes.csv", index=False)
    plot_temporal_estimates(estimates, output / "temporal_stability.png")
    paths = [ROOT / "dowhy_oil_temporal.py", Path(__file__), ROOT / "dowhy_oil_utils.py",
             ROOT / "requirements.txt", ROOT / "docs/TEMPORAL_STABILITY.md",
             ROOT / "README.md", ROOT / "dowhy_oil.example.ipynb"]
    report = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "exploratory retrospective temporal stability",
        "previously_examined_data": True,
        "untouched_holdout": False,
        "split_month": DEFAULT_SPLIT,
        "split_reason": "compare the pre-pandemic period with 2020 onward",
        "shock_scale": "frozen full-panel units, shared across all periods",
        "forward_window_rule": "each window lies entirely within its fitted period",
        "config": config,
        "panel_sha256": sha256_file(panel_path),
        "manifest_sha256": sha256_file(manifest_path),
        "code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "working_tree_has_changes": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pandas", "statsmodels", "dowhy")},
        "outputs_sha256": {p.name: sha256_file(p) for p in
                           sorted([*output.glob("*.csv"), output / "temporal_stability.png"])},
        "interpretation": "stability of historical coefficients; no forecasting or trading-performance claim",
    }
    (output / "temporal_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return estimates, changes


def main() -> None:
    estimates, changes = run()
    primary = estimates.loc[estimates["outcome"] == "portfolio_return_pct",
                            ["period", "horizon_months", "estimate", "ci_lower", "ci_upper", "n_months"]]
    print(primary.to_string(index=False))
    print("\nLater-minus-earlier portfolio changes:")
    print(changes.loc[changes["outcome"] == "portfolio_return_pct",
                      ["horizon_months", "later_minus_earlier", "ci_lower", "ci_upper",
                       "n_earlier", "n_later", "boundary_windows_omitted"]].to_string(index=False))
    print("\nExploratory stability check on previously examined data; not an untouched backtest.")


if __name__ == "__main__":
    main()
