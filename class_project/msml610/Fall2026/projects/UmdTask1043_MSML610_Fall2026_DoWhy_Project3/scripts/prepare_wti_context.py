"""Join the verified oil-supply shock table with monthly-average WTI prices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(wti_path: Path, shock_path: Path, output_path: Path) -> dict[str, object]:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    wti_source = manifest["auxiliary_sources"][0]
    if sha256_file(wti_path) != wti_source["sha256"]:
        raise ValueError("WTI source checksum does not match data/manifest.json")

    daily = pd.read_csv(wti_path, na_values=["."], parse_dates=["observation_date"])
    if list(daily.columns) != ["observation_date", "DCOILWTICO"]:
        raise ValueError("unexpected FRED WTI CSV schema")
    if daily["observation_date"].isna().any() or daily["observation_date"].duplicated().any():
        raise ValueError("WTI dates must be valid and unique")
    daily["DCOILWTICO"] = pd.to_numeric(daily["DCOILWTICO"], errors="coerce")
    observed = daily.dropna(subset=["DCOILWTICO"]).copy()
    if observed.empty or not all(math.isfinite(float(value)) for value in observed["DCOILWTICO"]):
        raise ValueError("WTI observations must be finite numeric prices")

    observed["month"] = observed["observation_date"].dt.to_period("M").dt.to_timestamp()
    monthly_wti = (
        observed.groupby("month", as_index=False)["DCOILWTICO"]
        .mean()
        .rename(columns={"DCOILWTICO": "wti_price_usd"})
    )
    monthly_wti["month"] = monthly_wti["month"].dt.strftime("%Y-%m-%d")

    shocks = pd.read_csv(shock_path, parse_dates=["month"])
    shocks["month"] = shocks["month"].dt.strftime("%Y-%m-%d")
    joined = shocks.merge(monthly_wti, on="month", how="inner", validate="one_to_one")
    if joined.empty or joined["month"].duplicated().any():
        raise ValueError("shock and WTI sources have no unique overlapping monthly sample")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(output_path, index=False)
    return {
        "rows": len(joined),
        "start": joined["month"].iloc[0],
        "end": joined["month"].iloc[-1],
        "columns": list(joined.columns),
        "wti_observations": len(observed),
        "wti_missing_daily_rows": int(daily["DCOILWTICO"].isna().sum()),
        "wti_aggregation": "arithmetic mean of available daily observations in each calendar month",
        "output": str(output_path),
        "status": "shock-WTI context only; airline returns are not included",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wti",
        type=Path,
        default=ROOT / "data" / "raw" / "market" / "DCOILWTICO_daily.csv",
    )
    parser.add_argument(
        "--shocks",
        type=Path,
        default=ROOT / "data" / "processed" / "oil_supply_news_monthly.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "shock_wti_context_monthly.csv",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.wti, args.shocks, args.output), indent=2))


if __name__ == "__main__":
    main()
