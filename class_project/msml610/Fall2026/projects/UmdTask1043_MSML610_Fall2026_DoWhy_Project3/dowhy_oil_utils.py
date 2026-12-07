"""Shared data checks and research utilities for Group 30's DoWhy project."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


REQUIRED_MONTHLY_COLUMNS = (
    "month",
    "supply_news_shock",
    "shock_sd",
    "dal_return_pct",
    "ual_return_pct",
    "luv_return_pct",
    "portfolio_return_pct",
    "wti_price_usd",
)


def validate_dataset(data: pd.DataFrame) -> dict[str, Any]:
    """Validate the canonical monthly table and return a compact summary.

    This function checks structure and temporal ordering only. It does not
    certify source provenance, causal assumptions, or whether missing values
    are scientifically acceptable; those require explicit project decisions.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("monthly dataset is empty")
    missing_columns = [name for name in REQUIRED_MONTHLY_COLUMNS if name not in data]
    if missing_columns:
        raise ValueError(f"missing required columns: {', '.join(missing_columns)}")

    month = data["month"]
    if not month.map(lambda value: isinstance(value, str)).all():
        raise ValueError("month values must be ISO strings in YYYY-MM-01 format")
    if not month.str.fullmatch(r"\d{4}-\d{2}-01").all():
        raise ValueError("month values must be ISO strings in YYYY-MM-01 format")
    parsed_month = pd.to_datetime(month, format="%Y-%m-%d", errors="coerce")
    if parsed_month.isna().any():
        raise ValueError("month contains an invalid calendar date")
    if parsed_month.duplicated().any():
        raise ValueError("month keys must be unique")
    if not parsed_month.is_monotonic_increasing:
        raise ValueError("rows must be sorted by month in ascending order")

    non_month = data.drop(columns=["month"])
    missing_by_column = non_month.isna().sum()
    missing = {name: int(count) for name, count in missing_by_column.items() if count}
    if missing:
        raise ValueError(f"missing values require documented handling: {missing}")

    for name in non_month.columns:
        values = pd.to_numeric(non_month[name], errors="coerce")
        if values.isna().any():
            raise ValueError(f"column {name!r} must contain numeric values")
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError(f"column {name!r} contains a non-finite value")

    if (pd.to_numeric(data["wti_price_usd"]) <= 0).any():
        raise ValueError("wti_price_usd must be positive for the documented price transform")

    return {
        "rows": int(len(data)),
        "columns": list(data.columns),
        "sample_start": month.iloc[0],
        "sample_end": month.iloc[-1],
    }
