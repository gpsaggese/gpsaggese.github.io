"""Fetch split/dividend-adjusted airline EOD prices and derive monthly returns.

Requires a personal Tiingo API token in TIINGO_TOKEN. Raw data and derived
prices are written under ignored data/raw and data/processed directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TICKERS = ("DAL", "UAL", "LUV")
API_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_daily(ticker: str, token: str, start: str, end: str) -> list[dict]:
    params = urlencode({"startDate": start, "endDate": end, "format": "json"})
    request = Request(
        f"{API_URL.format(ticker=ticker)}?{params}",
        headers={"Authorization": f"Token {token}", "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=45) as response:
            payload = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Tiingo request for {ticker} failed with HTTP {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError(f"Tiingo request for {ticker} failed: {exc.reason}") from exc
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(f"Tiingo returned no daily rows for {ticker}")
    return payload


def monthly_prices(rows: list[dict], ticker: str) -> pd.Series:
    daily = pd.DataFrame(rows)
    required = {"date", "adjClose"}
    if not required.issubset(daily.columns):
        raise ValueError(f"Tiingo {ticker} response lacks date or adjClose")
    daily["date"] = pd.to_datetime(daily["date"], utc=True, errors="coerce").dt.tz_convert(None)
    daily["adjClose"] = pd.to_numeric(daily["adjClose"], errors="coerce")
    if daily["date"].isna().any() or daily["date"].duplicated().any():
        raise ValueError(f"Tiingo {ticker} dates must be valid and unique")
    if (daily["adjClose"].isna().any() or not (daily["adjClose"] > 0).all()
            or not daily["adjClose"].map(math.isfinite).all()):
        raise ValueError(f"Tiingo {ticker} adjusted closes must be positive numeric values")
    daily = daily.sort_values("date")
    daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp()
    last_trading_day = daily.groupby("month", sort=True).tail(1).set_index("month")
    result = last_trading_day["adjClose"].astype(float)
    expected = pd.date_range(result.index[0], result.index[-1], freq="MS")
    if not result.index.equals(expected):
        raise ValueError(f"Tiingo {ticker} has missing calendar months; returns would span a gap")
    result.name = f"{ticker.lower()}_adjusted_month_end_close"
    return result


def prepare(start: str, end: str, token: str | None, raw_dir: Path, output: Path,
            *, from_cache: bool = False, manifest_path: Path = ROOT / "data/manifest.json") -> dict:
    monthly = []
    source_files = {}
    reference_dates = None
    fetched_at = None if from_cache else datetime.now(timezone.utc).isoformat()
    manifest = json.loads(manifest_path.read_text())
    frozen = manifest["airline_price_source"]["daily_snapshots"]["files"]
    requested_months = pd.date_range(pd.Timestamp(start).to_period("M").start_time,
                                     pd.Timestamp(end).to_period("M").start_time, freq="MS")
    for ticker in TICKERS:
        raw_path = raw_dir / f"tiingo_{ticker.lower()}_daily.json"
        if from_cache:
            if sha256_file(raw_path) != frozen[ticker]["sha256"]:
                raise ValueError(f"cached {ticker} checksum does not match the frozen manifest")
            rows = json.loads(raw_path.read_text())
        else:
            if not token:
                raise ValueError("set TIINGO_TOKEN or use --from-cache with verified local snapshots")
            if raw_path.exists():
                raise ValueError(f"{ticker} snapshot already exists; use --from-cache or a new --raw-dir")
            rows = fetch_daily(ticker, token, start, end)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
        daily_dates = pd.DatetimeIndex(pd.to_datetime([row["date"] for row in rows], utc=True)).sort_values()
        if reference_dates is None:
            reference_dates = daily_dates
        elif not daily_dates.equals(reference_dates):
            raise ValueError(f"{ticker} trading dates differ from the other airline snapshots; investigate gaps")
        source_files[ticker] = {
            "path": str(raw_path.relative_to(ROOT)) if raw_path.is_relative_to(ROOT) else raw_path.name,
            "sha256": sha256_file(raw_path),
            "daily_rows": len(rows),
            "daily_start": daily_dates[0].strftime("%Y-%m-%d"),
            "daily_end": daily_dates[-1].strftime("%Y-%m-%d"),
            "same_daily_dates_across_tickers": True,
        }
        series = monthly_prices(rows, ticker)
        if not requested_months.isin(series.index).all():
            raise ValueError(f"{ticker} does not cover every requested month including the prior price")
        monthly.append(series.reindex(requested_months))

    prices = pd.concat(monthly, axis=1).sort_index()
    returns = prices.pct_change(fill_method=None) * 100.0
    returns.columns = [f"{ticker.lower()}_return_pct" for ticker in TICKERS]
    price_cols = [f"{ticker.lower()}_adjusted_month_end_close" for ticker in TICKERS]
    return_cols = [f"{ticker.lower()}_return_pct" for ticker in TICKERS]
    combined = pd.concat([prices, returns], axis=1)
    # A return is retained only when this month and the prior month have prices
    # for every member of the fixed primary airline universe.
    combined = combined.dropna(subset=price_cols + return_cols)
    combined.index.name = "month"
    combined = combined.reset_index()
    combined["month"] = combined["month"].dt.strftime("%Y-%m-%d")
    if not combined.empty and not combined[price_cols + return_cols].map(math.isfinite).all().all():
        raise ValueError("derived prices and returns must be finite")
    if combined.empty:
        raise ValueError("The tickers have no common months with prior-month prices")

    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False, float_format="%.10g")
    return {
        "provider": "Tiingo End-of-Day",
        "retrieved_at_utc": manifest["airline_price_source"]["daily_snapshots"]["retrieved_at"] if from_cache else fetched_at,
        "input_mode": "verified_local_snapshots" if from_cache else "provider_download",
        "requested_start": start,
        "requested_end": end,
        "rows": len(combined),
        "common_return_coverage": {
            "start": combined["month"].iloc[0],
            "end": combined["month"].iloc[-1],
        },
        "price_field": "adjClose",
        "monthly_price_rule": "last observed trading-day adjusted close in each calendar month",
        "return_rule": "100 * (adjusted_month_end_close[t] / adjusted_month_end_close[t-1] - 1)",
        "tickers": list(TICKERS),
        "source_files": source_files,
        "output": output.name,
        "output_sha256": sha256_file(output),
        "initial_price_month_excluded": requested_months[0].strftime("%Y-%m"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2007-12-01", help="inclusive daily start date")
    parser.add_argument("--end", default="2025-12-31", help="inclusive daily end date")
    parser.add_argument(
        "--raw-dir", type=Path, default=ROOT / "data" / "raw" / "market" / "tiingo"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "airline_monthly_prices_returns.csv",
    )
    parser.add_argument("--from-cache", action="store_true", help="rebuild from checksum-verified local snapshots without a token")
    args = parser.parse_args()
    token = os.environ.get("TIINGO_TOKEN")
    if not token and not args.from_cache:
        raise SystemExit("Set TIINGO_TOKEN in the environment; the token is never saved to disk.")
    print(json.dumps(prepare(args.start, args.end, token, args.raw_dir, args.output, from_cache=args.from_cache), indent=2))


if __name__ == "__main__":
    main()
