"""Prepare the source-only monthly Känzig shock table from its frozen workbook."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK_NAME = "oilSupplyNewsShocks_2025M12.xlsx"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(input_path: Path, output_path: Path) -> dict[str, object]:
    manifest_path = ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if input_path.name != manifest["file"]:
        raise ValueError(f"expected frozen source file {manifest['file']!r}")

    actual_digest = sha256_file(input_path)
    if actual_digest != manifest["sha256"]:
        raise ValueError("source workbook checksum does not match data/manifest.json")

    raw = pd.read_excel(input_path, sheet_name=manifest["sheet"])
    expected_columns = manifest["columns"]
    if list(raw.columns) != expected_columns:
        raise ValueError(f"unexpected source columns: {list(raw.columns)!r}")

    parts = raw["Date"].astype(str).str.extract(r"^(?P<year>\d{4})M(?P<month>\d{2})$")
    if parts.isna().any().any():
        raise ValueError("source contains a date outside the documented YYYY M MM format")
    month = pd.to_datetime(
        parts["year"] + "-" + parts["month"] + "-01",
        format="%Y-%m-%d",
        errors="coerce",
    )
    if month.isna().any():
        raise ValueError("source contains an invalid calendar month")

    table = pd.DataFrame(
        {
            "month": month.dt.strftime("%Y-%m-%d"),
            "oil_supply_surprise_series": pd.to_numeric(
                raw["Oil supply surprise series"], errors="coerce"
            ),
            "supply_news_shock": pd.to_numeric(
                raw["Oil supply news shock"], errors="coerce"
            ),
        }
    )
    if table.isna().any().any():
        raise ValueError("source-only monthly table contains missing or nonnumeric values")
    if table["month"].duplicated().any() or not table["month"].is_monotonic_increasing:
        raise ValueError("source months must be unique and sorted")
    periods = pd.PeriodIndex(table["month"], freq="M")
    if len(periods) > 1 and not ((periods.asi8[1:] - periods.asi8[:-1]) == 1).all():
        raise ValueError("source months are not consecutive")

    expected_coverage = manifest["coverage"]
    if len(table) != manifest["observations"]:
        raise ValueError("source row count does not match the frozen manifest")
    if table["month"].iloc[0] != expected_coverage["start"].replace("M", "-") + "-01":
        raise ValueError("source start month does not match the frozen manifest")
    if table["month"].iloc[-1] != expected_coverage["end"].replace("M", "-") + "-01":
        raise ValueError("source end month does not match the frozen manifest")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)
    return {
        "source_file": str(input_path),
        "source_sha256": actual_digest,
        "sheet": manifest["sheet"],
        "rows": len(table),
        "start": table["month"].iloc[0],
        "end": table["month"].iloc[-1],
        "columns": list(table.columns),
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "raw" / WORKBOOK_NAME,
        help="path to the frozen source workbook",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "oil_supply_news_monthly.csv",
        help="path for the local-only, source-derived CSV",
    )
    args = parser.parse_args()
    summary = prepare(args.input, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
