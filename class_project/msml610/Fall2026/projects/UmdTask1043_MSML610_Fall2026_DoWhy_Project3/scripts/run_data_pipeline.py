"""Rebuild and check the monthly panel from the frozen local source files."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dowhy_oil_utils import sha256_file
from prepare_shock_data import prepare as prepare_shocks
from prepare_wti_context import prepare as prepare_wti
from prepare_airline_prices import prepare as prepare_prices
from prepare_airline_panel import prepare as prepare_panel
from describe_airline_panel import describe


def run(output_dir: Path, results_dir: Path) -> dict:
    raw = ROOT / "data/raw"
    manifest_path = ROOT / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    stages = {}
    stages["shocks"] = prepare_shocks(raw / manifest["file"], output_dir / "oil_supply_news_monthly.csv")
    stages["wti"] = prepare_wti(raw / "market/DCOILWTICO_daily.csv",
                                output_dir / "oil_supply_news_monthly.csv",
                                output_dir / "shock_wti_context_monthly.csv")
    stages["airline_prices"] = prepare_prices(
        "2007-12-01", "2025-12-31", None, raw / "market/tiingo",
        output_dir / "airline_monthly_prices_returns.csv", from_cache=True,
    )
    panel_path = output_dir / "airline_shock_panel_monthly.csv"
    stages["panel"] = prepare_panel(output_dir / "airline_monthly_prices_returns.csv",
                                    output_dir / "shock_wti_context_monthly.csv", panel_path)
    reference_hash = manifest["airline_price_source"]["analysis_panel"]["sha256"]
    if sha256_file(panel_path) != reference_hash:
        raise ValueError("rebuilt panel checksum differs from the frozen reference; review before analysis")
    outputs = describe(panel_path, results_dir)
    source_paths = [raw / manifest["file"], raw / "market/DCOILWTICO_daily.csv",
                    *sorted((raw / "market/tiingo").glob("tiingo_*_daily.json"))]
    code_paths = [ROOT / "dowhy_oil_utils.py", ROOT / "requirements.txt", ROOT / "Dockerfile",
                  *sorted((ROOT / "scripts").glob("*.py"))]
    source_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in source_paths}
    code_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in code_paths}
    generated = [output_dir / name for name in ("oil_supply_news_monthly.csv",
                 "shock_wti_context_monthly.csv", "airline_monthly_prices_returns.csv",
                 "airline_shock_panel_monthly.csv")] + list(outputs.values())
    base_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout.strip()
    report = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": base_commit,
        "working_tree_has_changes": bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
            text=True, check=True).stdout.strip()),
        "code_sha256": code_hashes,
        "manifest_sha256": sha256_file(manifest_path),
        "source_sha256": source_hashes,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "installed_packages": dict(sorted((d.metadata["Name"], d.version)
                                           for d in importlib.metadata.distributions())),
        "packages": {n: importlib.metadata.version(n) for n in
                     ("numpy", "pandas", "matplotlib", "statsmodels", "openpyxl", "dowhy", "networkx")},
        "stages": stages,
        "generated_sha256": {p.name: sha256_file(p) for p in generated},
        "panel_matches_reference_sha256": sha256_file(panel_path) ==
            manifest["airline_price_source"]["analysis_panel"]["sha256"],
        "claim": "data validation and descriptive analysis only",
    }
    # Keep run records portable: source summaries need filenames, not machine paths.
    for stage in stages.values():
        for key in ("source_file", "output"):
            if key in stage:
                stage[key] = Path(stage[key]).name
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "data_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"validation": stages["panel"]["validation"],
                      "panel_sha256": sha256_file(panel_path),
                      "matches_reference": report["panel_matches_reference_sha256"],
                      "report": "data_validation.json"}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/generated")
    args = parser.parse_args()
    run(args.output_dir, args.results_dir)


if __name__ == "__main__":
    main()
