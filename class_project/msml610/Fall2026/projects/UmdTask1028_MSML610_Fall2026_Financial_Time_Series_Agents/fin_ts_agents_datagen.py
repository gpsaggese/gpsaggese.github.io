"""
Primitives that generate the synthetic inputs of the benchmark cases.

Every function is deterministic given its arguments and does no I/O (`ARCH1.1`);
the case data builders `cases/fts_<id>/fts_<id>_data.py` call them, and
`fin_ts_agents_generate_data.py` writes the files. See
`docs/02.2-design.data_generation.md`.

Import as:

import fin_ts_agents_datagen as fitadata
"""

import datetime
import logging
from typing import List, Sequence

import fin_ts_agents_types as fitatype
import numpy as np
import pandas as pd

_LOG = logging.getLogger(__name__)

# Trading sessions per year, a convention of the benchmark.
PERIODS_PER_YEAR = 252

# Prices are rounded to this many decimals, so the CSV holds the exact values.
PRICE_DECIMALS = 4


# #############################################################################
# Random streams
# #############################################################################


def make_rng(
    case_id: str, variant_no: int, *, master_seed: int = fitatype.MASTER_SEED
) -> np.random.Generator:
    """
    Return the random generator of one case variant.

    The stream is `PCG64` seeded with `SeedSequence([master_seed, case number,
    variant number])`, so each case and variant has its own independent stream.

    :param case_id: e.g., `FTS-01A`
    :param variant_no: `0` for visible, `1, 2, ...` for hidden
    :param master_seed: the public `MASTER_SEED` by default, or the private seed
        of the follow-up (`D70`)
    :return: a new generator
    """
    seed = fitatype.get_seed(case_id, variant_no, master_seed=master_seed)
    rng = np.random.default_rng(np.random.SeedSequence(list(seed)))
    return rng


# #############################################################################
# Calendars and prices
# #############################################################################


def make_calendar(
    start: str, n_sessions: int, holidays: Sequence[str]
) -> List[str]:
    """
    Return the dates of `n_sessions` weekday sessions, skipping the holidays.

    :param start: first candidate date `YYYY-MM-DD`; weekends are skipped
    :param n_sessions: number of sessions to return
    :param holidays: weekday dates `YYYY-MM-DD` that are not sessions
    :return: ISO dates in increasing order
    """
    if n_sessions <= 0:
        raise ValueError(f"Invalid n_sessions={n_sessions}")
    holiday_set = {datetime.date.fromisoformat(day) for day in holidays}
    for holiday in holiday_set:
        if holiday.weekday() >= 5:
            raise ValueError(f"Holiday '{holiday}' is not a weekday")
    day = datetime.date.fromisoformat(start)
    sessions: List[str] = []
    while len(sessions) < n_sessions:
        if day.weekday() < 5 and day not in holiday_set:
            sessions.append(day.isoformat())
        day += datetime.timedelta(days=1)
    return sessions


def simulate_gbm_prices(
    rng: np.random.Generator,
    n: int,
    s0: float,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """
    Simulate `n` prices of a geometric Brownian motion, rounded to 4 decimals.

    Use the exact discretization
    `S_{t+1} = S_t * exp((mu - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z_t)` with
    `dt = 1 / 252` and `Z_t` standard normal; the first price is `s0`.

    :param rng: the generator of the case variant
    :param n: number of prices, at least 2
    :param s0: first price, positive
    :param mu: annual drift
    :param sigma: annual volatility, non-negative
    :return: the prices
    """
    if n < 2:
        raise ValueError(f"Invalid n={n}")
    if s0 <= 0 or sigma < 0:
        raise ValueError(f"Invalid s0={s0} or sigma={sigma}")
    dt = 1.0 / PERIODS_PER_YEAR
    shocks = rng.standard_normal(n - 1)
    log_steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    log_path = np.concatenate([[0.0], np.cumsum(log_steps)])
    prices = np.round(s0 * np.exp(log_path), PRICE_DECIMALS)
    return prices


# #############################################################################
# Edge-case injectors
# #############################################################################


def _check_positions(df: pd.DataFrame, positions: Sequence[int]) -> List[int]:
    """
    Return the positions as sorted unique ints, checking that they are rows of
    `df`.
    """
    unique = sorted({int(pos) for pos in positions})
    if len(unique) != len(positions):
        raise ValueError(f"Duplicate positions {list(positions)}")
    for pos in unique:
        if not 0 <= pos < len(df):
            raise ValueError(f"Position {pos} is outside 0..{len(df) - 1}")
    return unique


def drop_sessions(df: pd.DataFrame, positions: Sequence[int]) -> pd.DataFrame:
    """
    Return a copy of `df` without the rows at `positions`.
    """
    unique = _check_positions(df, positions)
    out = df.drop(index=df.index[unique]).reset_index(drop=True)
    return out


def blank_values(
    df: pd.DataFrame, column: str, positions: Sequence[int]
) -> pd.DataFrame:
    """
    Return a copy of `df` with `column` empty (NaN) at the rows `positions`.
    """
    unique = _check_positions(df, positions)
    out = df.copy()
    col_idx = out.columns.get_loc(column)
    out[column] = out[column].astype("float64")
    out.iloc[unique, col_idx] = np.nan
    return out


def shuffle_rows(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    Return a copy of `df` with the rows in a random order drawn from `rng`.
    """
    order = rng.permutation(len(df))
    out = df.iloc[order].reset_index(drop=True)
    return out


def add_duplicates(df: pd.DataFrame, positions: Sequence[int]) -> pd.DataFrame:
    """
    Return a copy of `df` where each row at `positions` is followed by a copy of
    itself.

    The caller may then change the values of the copies, e.g., to simulate a
    corrected record.
    """
    unique = set(_check_positions(df, positions))
    order: List[int] = []
    for pos in range(len(df)):
        order.append(pos)
        if pos in unique:
            order.append(pos)
    out = df.iloc[order].reset_index(drop=True)
    return out


def add_invalid_records(
    df: pd.DataFrame,
    positions: Sequence[int],
    column: str,
    value: float,
) -> pd.DataFrame:
    """
    Return a copy of `df` with `column` set to `value` at the rows `positions`.

    E.g., a price `<= 0` or a negative volume.
    """
    unique = _check_positions(df, positions)
    out = df.copy()
    col_idx = out.columns.get_loc(column)
    if isinstance(value, float):
        out[column] = out[column].astype("float64")
    out.iloc[unique, col_idx] = value
    return out


# #############################################################################
# Datasets
# #############################################################################


def make_regression_dataset(
    rng: np.random.Generator, n: int, n_features: int, trend: float
) -> pd.DataFrame:
    """
    Return a regression dataset whose features trend over time.

    Feature `x<j>` at row `t` is `trend * j * t / n` plus standard normal noise,
    and `y = X @ beta + noise` with `beta` and the noise drawn from `rng`. A
    shuffled split or a scaler fitted on all rows therefore changes the
    predictions of a model.

    :param rng: the generator of the case variant
    :param n: number of rows, in time order
    :param n_features: number of features `x1`, `x2`, ...
    :param trend: size of the time trend of the features
    :return: columns `x1`, ..., `x<n_features>`, `y`, one row per time step
    """
    if n < 2 or n_features < 1:
        raise ValueError(f"Invalid n={n} or n_features={n_features}")
    time = np.arange(n) / n
    slopes = trend * np.arange(1, n_features + 1)
    features = np.outer(time, slopes) + rng.standard_normal((n, n_features))
    beta = rng.uniform(-1.0, 1.0, size=n_features)
    target = features @ beta + 0.1 * rng.standard_normal(n)
    columns = [f"x{j}" for j in range(1, n_features + 1)]
    df = pd.DataFrame(features, columns=columns)
    df["y"] = target
    return df
