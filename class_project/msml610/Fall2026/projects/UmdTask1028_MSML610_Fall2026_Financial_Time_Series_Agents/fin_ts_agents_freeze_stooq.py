#!/usr/bin/env python
"""
Build the frozen SPY file of Experiment 2 from one manual Stooq download.

The Stooq daily history is backward adjusted for dividends: open, high, low,
and close share one multiplicative factor (`D80`). This script:
- Reads the downloaded daily CSV (`Date,Open,High,Low,Close,Volume`) and the
  event list of the operations page (`ex_date,event,nominal,divisor`)
- Rebuilds the raw prices: `raw_t = adj_t * prod(divisor_e)` over every ex-date
  `e > t`, so open, high, low, and close are checked on one price basis
- Keeps the source's adjusted close as `adj_close`, with no adjustment of its own
  on top of it, so no price is adjusted twice
- Adds the ex-date dividend and a split factor of each row; it refuses any event
  that is not a dividend, since the adjustment of a split is not implemented
- Writes the frozen CSV and a metadata JSON with the SHA-256 of every input and
  output, the method, the validation of `fin_ts_agents_historical.validate()`,
  the return statistics, and the comparison with the official NAV if given

The NAV comparison is the independent check: a dividend missing from the event
list shifts every earlier raw close by the dividend yield, about 0.3%, while the
NAV of an exchange-traded fund stays within a few basis points of its close.

Every file stays private: the source terms forbid redistribution (`D80`).

Usage:
> python fin_ts_agents_freeze_stooq.py --stooq_csv <PRIVATE>/spy_us_d.csv \
    --operations_csv <PRIVATE>/stooq_spy_operations.csv \
    --out_dir <PRIVATE>/frozen --nav_csv <PRIVATE>/nav.csv

Import as:

import fin_ts_agents_freeze_stooq as fitafrst
"""

import argparse
import hashlib
import itertools
import json
import logging
import math
import os
import statistics
import sys
from typing import Any, Dict, List, Optional

import fin_ts_agents_historical as fitahist
import pandas as pd

_LOG = logging.getLogger(__name__)

# The columns of the frozen file, in order.
FROZEN_COLUMNS = (
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "dividend",
    "split_factor",
    "volume",
)
# Bounds of the NAV check: the median and the largest relative gap between the
# raw close and the NAV.
NAV_MEDIAN_BOUND = 0.001
NAV_MAX_BOUND = 0.01
# Bound of the relative gap between the raw close before an ex-date and the
# close implied by the dividend and the divisor of the event.
DIVISOR_BOUND = 0.001


# #############################################################################
# Readers
# #############################################################################


def read_stooq_daily(path: str) -> pd.DataFrame:
    """
    Read a Stooq daily CSV.

    :return: the columns `date`, `open`, `high`, `low`, `close`, `volume`, sorted
        by date
    :raises ValueError: if a column is missing
    """
    df = pd.read_csv(path)
    expected = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(
            f"'{path}' lacks the columns {missing}: {list(df.columns)}"
        )
    df = df[expected].rename(columns={c: c.lower() for c in expected})
    df["date"] = df["date"].astype(str)
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    return df


def read_operations(path: str) -> pd.DataFrame:
    """
    Read the event list of the Stooq operations page.

    :return: the columns `ex_date`, `event`, `nominal`, `divisor`, sorted by date
    :raises ValueError: if an event is not a dividend or a divisor is not above 1
    """
    df = pd.read_csv(path, dtype={"ex_date": str, "event": str})
    for column in ("ex_date", "event", "nominal", "divisor"):
        if column not in df.columns:
            raise ValueError(f"'{path}' has no column '{column}'")
    not_dividends = df[~df["event"].str.startswith("Dividend")]
    if len(not_dividends):
        raise ValueError(
            f"Events other than dividends are not supported: "
            f"{not_dividends['event'].tolist()}"
        )
    if not (df["divisor"] > 1.0).all():
        raise ValueError("Every dividend divisor must be above 1")
    df = df.sort_values("ex_date", kind="stable").reset_index(drop=True)
    return df


def read_nav(path: str) -> pd.DataFrame:
    """
    Read a NAV file with the columns `date` and `nav`.
    """
    df = pd.read_csv(path, dtype={"date": str})
    if list(df.columns[:2]) != ["date", "nav"]:
        raise ValueError(f"'{path}' must start with the columns date, nav")
    return df


# #############################################################################
# Frozen frame
# #############################################################################


def build_frozen(
    daily: pd.DataFrame,
    operations: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Build the frozen frame of the sessions from `start` to `end`, both included.

    :param daily: the frame of `read_stooq_daily()`, adjusted prices
    :param operations: the frame of `read_operations()`; it must list every
        event up to the download date, since each one scales the earlier prices
    :return: the columns of `FROZEN_COLUMNS`
    """
    rows = daily[(daily["date"] >= start) & (daily["date"] <= end)]
    rows = rows.reset_index(drop=True)
    ex_dates = list(operations["ex_date"])
    divisors = list(operations["divisor"])
    nominal = dict(zip(operations["ex_date"], operations["nominal"]))
    factors = []
    for date in rows["date"]:
        # Product of the divisors of the ex-dates after the session.
        factor = math.prod(d for e, d in zip(ex_dates, divisors) if e > date)
        factors.append(factor)
    frozen = pd.DataFrame({"date": rows["date"]})
    for column in ("open", "high", "low", "close"):
        frozen[column] = rows[column] * pd.Series(factors)
    frozen["adj_close"] = rows["close"]
    frozen["dividend"] = [float(nominal.get(d, 0.0)) for d in rows["date"]]
    frozen["split_factor"] = 1.0
    frozen["volume"] = rows["volume"].astype("int64")
    return frozen[list(FROZEN_COLUMNS)]


def check_divisors(frozen: pd.DataFrame, operations: pd.DataFrame) -> List[str]:
    """
    Compare each divisor with the raw close of the session before its ex-date.

    The source sets `divisor = 1 / (1 - D / P_prev)`, so the close implied by an
    event is `P_prev = D / (1 - 1 / divisor)`.

    :return: one problem per event in the frame whose gap exceeds
        `DIVISOR_BOUND`
    """
    problems = []
    dates = list(frozen["date"])
    for ex_date, d, divisor in zip(
        operations["ex_date"], operations["nominal"], operations["divisor"]
    ):
        if ex_date not in dates or dates.index(ex_date) == 0:
            continue
        prev_close = float(frozen["close"].iloc[dates.index(ex_date) - 1])
        implied = d / (1.0 - 1.0 / divisor)
        gap = abs(prev_close / implied - 1.0)
        if gap > DIVISOR_BOUND:
            problems.append(
                f"{ex_date}: raw close before the ex-date {prev_close:.4f},"
                f" implied by the event {implied:.4f}"
            )
    return problems


def get_return_statistics(
    frozen: pd.DataFrame, *, periods_per_year: int = 252
) -> Dict[str, Any]:
    """
    Return the statistics of the simple returns of `adj_close`.

    - `annualized_return` is the geometric rate
      `(P_N / P_0) ^ (periods_per_year / N) - 1` of `FTS-09A`
    - `return_std` is the sample standard deviation, divisor `N - 1`
    """
    prices = [float(p) for p in frozen["adj_close"]]
    returns = [b / a - 1.0 for a, b in itertools.pairwise(prices)]
    n = len(returns)
    std = statistics.stdev(returns)
    stats = {
        "n_rows": len(frozen),
        "n_returns": n,
        "columns": list(frozen.columns),
        "rows_by_year": frozen["date"]
        .str[:4]
        .value_counts()
        .sort_index()
        .to_dict(),
        "first_date": str(frozen["date"].iloc[0]),
        "last_date": str(frozen["date"].iloc[-1]),
        "adj_close_min": min(prices),
        "adj_close_max": max(prices),
        "close_min": float(frozen["close"].min()),
        "close_max": float(frozen["close"].max()),
        "return_mean": statistics.fmean(returns),
        "return_std": std,
        "annualized_volatility": math.sqrt(periods_per_year) * std,
        "annualized_return": (prices[-1] / prices[0]) ** (periods_per_year / n)
        - 1.0,
        "n_dividends": int((frozen["dividend"] > 0).sum()),
        "dividends_total": float(frozen["dividend"].sum()),
    }
    return stats


def compare_with_nav(frozen: pd.DataFrame, nav: pd.DataFrame) -> Dict[str, Any]:
    """
    Compare the raw close with the official NAV on the common dates.

    :return: the dates on each side only, the median and the largest relative
        gap, and the problems
    """
    nav_by_date = dict(zip(nav["date"], nav["nav"].astype(float)))
    dates = list(frozen["date"])
    common = [d for d in dates if d in nav_by_date]
    gaps = [
        float(c) / nav_by_date[d] - 1.0
        for d, c in zip(frozen["date"], frozen["close"])
        if d in nav_by_date
    ]
    in_range = {d for d in nav_by_date if dates[0] <= d <= dates[-1]}
    result: Dict[str, Any] = {
        "n_common_dates": len(common),
        "dates_only_in_frozen": sorted(set(dates) - in_range),
        "dates_only_in_nav": sorted(in_range - set(dates)),
        "median_gap": statistics.median(gaps) if gaps else None,
        "max_abs_gap": max((abs(g) for g in gaps), default=None),
        "problems": [],
    }
    if result["dates_only_in_frozen"] or result["dates_only_in_nav"]:
        result["problems"].append("the dates differ from the NAV dates")
    if gaps and abs(result["median_gap"]) > NAV_MEDIAN_BOUND:
        result["problems"].append(
            f"median gap {result['median_gap']:.5f} exceeds {NAV_MEDIAN_BOUND}:"
            " an event is missing or extra"
        )
    if gaps and result["max_abs_gap"] > NAV_MAX_BOUND:
        result["problems"].append(
            f"largest gap {result['max_abs_gap']:.5f} exceeds {NAV_MAX_BOUND}"
        )
    return result


def _get_file_sha256(path: str) -> str:
    """
    Return the SHA-256 of a file.
    """
    with open(path, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    return digest


def freeze(
    stooq_csv: str,
    operations_csv: str,
    out_dir: str,
    *,
    nav_csv: Optional[str] = None,
    start: str = fitahist.CALENDAR_START,
    end: str = fitahist.CALENDAR_END,
) -> Dict[str, Any]:
    """
    Write `spy_<start year>_<end year>.csv` and its metadata into `out_dir`.

    :return: the metadata; `problems` is empty for a valid frozen file
    """
    daily = read_stooq_daily(stooq_csv)
    operations = read_operations(operations_csv)
    frozen = build_frozen(daily, operations, start, end)
    os.makedirs(out_dir, exist_ok=True)
    name = f"spy_{start[:4]}_{end[:4]}.csv"
    path = os.path.join(out_dir, name)
    frozen.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    sha256 = _get_file_sha256(path)
    validation = fitahist.validate(fitahist.read_frozen(path, sha256))
    problems = list(validation["problems"])
    problems += check_divisors(frozen, operations)
    metadata: Dict[str, Any] = {
        "provider": "Stooq spy.us daily, manual download (D80)",
        "window": [start, end],
        "method": "raw_t = adj_t * prod(divisor_e for ex-dates e > t);"
        " adj_close is the source close; no other adjustment",
        "inputs": {
            "stooq_csv": _get_file_sha256(stooq_csv),
            "operations_csv": _get_file_sha256(operations_csv),
        },
        "frozen_file": name,
        "frozen_sha256": sha256,
        "validation": validation,
        "statistics": get_return_statistics(frozen),
    }
    if nav_csv:
        metadata["inputs"]["nav_csv"] = _get_file_sha256(nav_csv)
        metadata["nav_comparison"] = compare_with_nav(frozen, read_nav(nav_csv))
        problems += metadata["nav_comparison"]["problems"]
    metadata["problems"] = problems
    with open(
        os.path.join(out_dir, f"{name}.metadata.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=1, sort_keys=True)
        file.write("\n")
    _LOG.info("Wrote %s, SHA-256 %s, %d problems", path, sha256, len(problems))
    return metadata


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stooq_csv", required=True, help="Stooq daily CSV")
    parser.add_argument(
        "--operations_csv", required=True, help="Stooq event list CSV"
    )
    parser.add_argument("--out_dir", required=True, help="Private output dir")
    parser.add_argument("--nav_csv", help="Official NAV CSV: date, nav")
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    metadata = freeze(
        args.stooq_csv, args.operations_csv, args.out_dir, nav_csv=args.nav_csv
    )
    print(json.dumps(metadata["problems"], indent=1))
    return 1 if metadata["problems"] else 0


if __name__ == "__main__":
    sys.exit(_main(_parse()))
