
"""Simple expected-value benchmark for Deal or No Deal."""

import numpy as np
import pandas as pd


BANK_OFFER = "bank_offer"
BOARD_EV = "board_ev"
EV_STRATEGY = "ev_strategy"
TOL = 1e-6


def validate_tolerance(tol: float) -> None:
    """Require a finite nonnegative absolute tolerance in currency units."""
    if (isinstance(tol, bool) or not isinstance(tol, (int, float))
            or not np.isfinite(tol) or tol < 0):
        raise ValueError("tol must be a finite nonnegative number")


def apply_ev_strategy(df: pd.DataFrame, *, tol: float = TOL) -> pd.DataFrame:
    """Recommend Deal when offer >= EV or within absolute tol below EV."""
    validate_tolerance(tol)
    required_columns = {BANK_OFFER, BOARD_EV}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for column in (BANK_OFFER, BOARD_EV):
        values = df[column]
        if (not pd.api.types.is_numeric_dtype(values.dtype)
                or pd.api.types.is_bool_dtype(values.dtype)
                or pd.api.types.is_complex_dtype(values.dtype)):
            raise ValueError(
                f"{column}: expected a real numeric dtype, got {values.dtype} "
                f"({len(values)} rows)"
            )
        invalid = values.isna() | ~np.isfinite(values) | values.lt(0)
        if invalid.any():
            raise ValueError(
                f"{column}: {int(invalid.sum())} rows must have finite, "
                "nonnegative values with no missing values"
            )

    results = df.copy()

    results[EV_STRATEGY] = (
        (results[BANK_OFFER] >= results[BOARD_EV])
        | np.isclose(results[BANK_OFFER], results[BOARD_EV], atol=tol, rtol=0)
    ).astype(int)

    return results
