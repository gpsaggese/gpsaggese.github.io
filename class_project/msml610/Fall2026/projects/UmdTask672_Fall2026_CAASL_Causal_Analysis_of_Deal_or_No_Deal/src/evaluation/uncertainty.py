"""Show-level percentile bootstrap engines with bounded temporary draw arrays."""

from numbers import Integral
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.evaluation.human_decisions import (
    ACCEPTED, BANK_OFFER, BELOW_EV, BOARD_EV, CELL, DISAGREEMENT_CELLS,
    OFFER_ABOVE_BOARD_MAX, OFFER_DISAGREEMENT_RATE, POSITIVE_SHORTFALL,
    RELATIVE_SHORTFALL, ROUND, SERIES_ID, SHOW_DISAGREEMENT_RATE, SHOW_ID,
    SIGNED_SHORTFALL, _validate_comparison, _validate_shortfalls,
)
from src.strategies.ev_strategy import TOL


MAX_CHUNK_ELEMENTS = 262144
PERCENTILES = (2.5, 97.5)


class BootstrapResult(NamedTuple):
    """Immutable original estimate, percentile bounds and dropped-draw count."""

    estimate: float
    lower: float
    upper: float
    dropped: int


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name}: must be a positive integer")


def make_indices(n_shows: int, reps: int, seed: int) -> np.ndarray:
    """Return shared show draws; O(reps * n_shows) time and storage."""
    _positive_integer(n_shows, "n_shows")
    _positive_integer(reps, "reps")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed: must be a nonnegative integer")
    return np.random.default_rng(seed).integers(0, n_shows, size=(reps, n_shows), dtype=np.intp)


def _vector(values: np.ndarray, name: str, *, allow_bool: bool = False) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name}: {array.size} rows must form a one-dimensional array")
    if array.dtype.kind not in ("biuf" if allow_bool else "iuf"):
        raise ValueError(f"{name}: {len(array)} rows must have a real numeric dtype")
    return array.astype(float, copy=False)


def _reject(name: str, invalid: np.ndarray, reason: str) -> None:
    count = int(np.count_nonzero(invalid))
    if count:
        raise ValueError(f"{name}: {count} rows {reason}")


def _indices(idx: np.ndarray, n_shows: int) -> np.ndarray:
    _positive_integer(n_shows, "n_shows")
    array = np.asarray(idx)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != n_shows:
        raise ValueError(f"idx: must have shape (positive reps, {n_shows})")
    if array.dtype.kind not in "iu":
        raise ValueError(f"idx: {len(array)} rows must have an integer dtype")
    invalid_rows = np.zeros(len(array), dtype=bool)
    chunk_size = max(1, MAX_CHUNK_ELEMENTS // n_shows)
    for start in range(0, len(array), chunk_size):
        chunk = array[start:start + chunk_size]
        invalid_rows[start:start + len(chunk)] = ((chunk < 0) | (chunk >= n_shows)).any(axis=1)
    _reject("idx", invalid_rows, "contain out-of-range show indices")
    return array


def _result(estimate: float, draws: np.ndarray) -> BootstrapResult:
    valid = ~np.isnan(draws)
    _reject("draws", np.isinf(draws), "overflowed; rescale the input values")
    if np.isinf(estimate):
        raise ValueError("estimate: 1 rows overflowed; rescale the input values")
    lower, upper = np.percentile(draws[valid], PERCENTILES, method="linear") if valid.any() else (np.nan, np.nan)
    return BootstrapResult(float(estimate), float(lower), float(upper), int((~valid).sum()))


def bootstrap_ratio(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> BootstrapResult:
    """Return the original ratio and fixed 2.5/97.5 percentile bounds.

    Dropped counts zero-denominator draws; all dropped gives NaN bounds.
    O(B*n) time, O(C*n+B) working space, plus the supplied O(B*n) indices.
    """
    num = _vector(num, "num", allow_bool=True)
    den = _vector(den, "den", allow_bool=True)
    if len(num) != len(den):
        raise ValueError(f"den: {len(den)} rows must match num length {len(num)}")
    _reject("num", ~np.isfinite(num), "must be finite; use zero for unselected shows")
    _reject("den", ~np.isfinite(den) | (den < 0), "must be finite and nonnegative")
    idx = _indices(idx, len(num))
    return _bootstrap_ratio_validated(num, den, idx)


def _bootstrap_ratio_validated(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> BootstrapResult:
    total_num, total_den = num.sum(), den.sum()
    if not np.isfinite(total_num) or not np.isfinite(total_den):
        raise ValueError("num, den: 1 rows overflowed during summation; rescale the inputs")
    estimate = total_num / total_den if total_den > 0 else np.nan
    draws = np.full(len(idx), np.nan)
    chunk_size = max(1, MAX_CHUNK_ELEMENTS // len(num))
    for start in range(0, len(idx), chunk_size):
        indices = idx[start:start + chunk_size].astype(np.intp, copy=False)
        numerator, denominator = num[indices].sum(axis=1), den[indices].sum(axis=1)
        _reject("num, den", ~np.isfinite(numerator) | ~np.isfinite(denominator), "overflowed during draw summation")
        np.divide(numerator, denominator, out=draws[start:start + len(indices)], where=denominator > 0)
    return _result(estimate, draws)


def bootstrap_median(values: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> BootstrapResult:
    """Return the original masked median and fixed 2.5/97.5 percentile bounds.

    Dropped counts draws with no masked (accepting) shows; all dropped gives NaN bounds.
    O(n log n+B*n) time, O(C*n+B) work, plus the supplied O(B*n) indices.
    """
    values = _vector(values, "values")
    mask = np.asarray(mask)
    if mask.ndim != 1 or len(mask) != len(values) or mask.dtype.kind != "b":
        raise ValueError(f"mask: must be a boolean vector with {len(values)} rows")
    _reject("values", np.isinf(values) | (mask & np.isnan(values)), "must be finite for masked shows; NaN allowed only outside mask")
    idx = _indices(idx, len(values))
    return _bootstrap_median_validated(values, mask, idx)


def _bootstrap_median_validated(values: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> BootstrapResult:
    selected = np.flatnonzero(mask)
    order = selected[np.argsort(values[selected], kind="stable")]
    sorted_values = values[order]
    estimate = np.median(sorted_values) if len(order) else np.nan
    draws = np.full(len(idx), np.nan)
    if not len(order):
        return _result(estimate, draws)
    chunk_size = max(1, MAX_CHUNK_ELEMENTS // len(values))
    for start in range(0, len(idx), chunk_size):
        indices = idx[start:start + chunk_size].astype(np.intp, copy=False)
        offsets = np.arange(len(indices), dtype=np.intp)[:, None] * len(values)
        counts = np.bincount(
            (indices + offsets).ravel(), minlength=len(indices) * len(values),
        ).reshape(len(indices), len(values))
        cumulative = counts[:, order].cumsum(axis=1)
        totals = cumulative[:, -1]
        valid = totals > 0
        cumulative, totals = cumulative[valid], totals[valid]
        if not len(totals):
            continue
        left = (cumulative > ((totals - 1) // 2)[:, None]).argmax(axis=1)
        right = (cumulative > (totals // 2)[:, None]).argmax(axis=1)
        medians = sorted_values[left].copy()
        even = totals % 2 == 0
        medians[even] = (sorted_values[left[even]] + sorted_values[right[even]]) / 2
        draws[start:start + len(indices)][valid] = medians
    return _result(estimate, draws)


def bootstrap_e2(sf: pd.DataFrame, idx: np.ndarray, tol: float = TOL) -> pd.DataFrame:
    """Validate once and bootstrap E2; shared idx columns follow the eligible sf row order."""
    _validate_shortfalls(sf, tol=tol)
    idx = _indices(idx, len(sf))
    accepted = sf[ACCEPTED].to_numpy(dtype=bool)
    values = sf[SIGNED_SHORTFALL].to_numpy(dtype=float, na_value=np.nan)
    numerator = np.where(accepted, values, 0.)
    denominator = accepted.astype(float)
    below = sf[BELOW_EV].fillna(False).to_numpy(dtype=float)
    results = {
        "signed_mean": _bootstrap_ratio_validated(numerator, denominator, idx),
        "signed_median": _bootstrap_median_validated(values, accepted, idx),
        "share_below_ev": _bootstrap_ratio_validated(below * denominator, denominator, idx),
    }
    return pd.DataFrame([
        {"statistic": name, **result._asdict()} for name, result in results.items()
    ])


SAMPLE = "sample"
GROUP_BY = "group_by"
GROUP = "group"
STATISTIC = "statistic"
N = "n"
N_SHOWS = "n_shows"
N_ACCEPTED = "n_accepted"
EVENTS = "events"
REASON = "reason"
SUMMARY_COLUMNS = (SAMPLE, GROUP_BY, GROUP, STATISTIC, N, N_SHOWS, N_ACCEPTED, EVENTS, "estimate", "lower", "upper", "dropped", REASON)


def bootstrap_summary(cmp: pd.DataFrame, sf: pd.DataFrame, idx: np.ndarray,
                      min_group_n: int, tol: float = TOL) -> pd.DataFrame:
    """Keep all eligible positions; group nonmembers contribute zero, not extra observations.

    n counts E1 contributing shows or E2 acceptors; explicit counts label each basis.
    E1 events count disagreeing offers; zero/all events suppress E1 intervals.
    Round groups use offer rounds
    for E1 and acceptance rounds for E2. O(m log m+G*(n log n+B*n)) time,
    O(m+C*n+B) work for m offers, n shows, G groups and B draws.
    """
    _positive_integer(min_group_n, "min_group_n")
    _validate_comparison(cmp)
    _validate_shortfalls(sf, tol=tol)
    if OFFER_ABOVE_BOARD_MAX not in cmp:
        raise ValueError(f"{OFFER_ABOVE_BOARD_MAX}: {len(cmp)} rows missing required column")
    flags = cmp[OFFER_ABOVE_BOARD_MAX]
    if not pd.api.types.is_bool_dtype(flags.dtype):
        raise ValueError(f"{OFFER_ABOVE_BOARD_MAX}: {len(cmp)} rows must be boolean values")
    _reject(OFFER_ABOVE_BOARD_MAX, flags.isna(), "must be nonmissing booleans")
    shows = cmp.drop_duplicates(SHOW_ID)[[SHOW_ID, SERIES_ID]].reset_index(drop=True)
    if not shows.equals(sf[[SHOW_ID, SERIES_ID]].reset_index(drop=True)):
        raise ValueError(f"{SHOW_ID}, {SERIES_ID}: {len(sf)} rows must match comparison show order")
    if len(sf):
        idx = _indices(idx, len(sf))
    else:
        array = np.asarray(idx)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 0 or array.dtype.kind not in "iu":
            raise ValueError("idx: must have shape (positive reps, 0) and integer dtype")
        idx = array
    flagged = cmp.loc[cmp[OFFER_ABOVE_BOARD_MAX], SHOW_ID].unique()
    groups = [("all", "all")]
    groups.extend(("series", value) for value in cmp[SERIES_ID].unique())
    groups.extend(("round", value) for value in sorted(cmp[ROUND].unique()))
    values = cmp[[SHOW_ID, SERIES_ID, ROUND]].assign(disagreements=cmp[CELL].isin(DISAGREEMENT_CELLS).astype(int))
    stacked = pd.concat([
        values.assign(**{GROUP_BY: "all", GROUP: "all"}),
        values.assign(**{GROUP_BY: "series", GROUP: values[SERIES_ID]}),
        values.assign(**{GROUP_BY: "round", GROUP: values[ROUND]}),
    ], ignore_index=True)
    per_show = stacked.groupby([GROUP_BY, GROUP, SHOW_ID], sort=False, observed=True).agg(
        disagreements=("disagreements", "sum"), offers=("disagreements", "size"),
    )
    results = []
    for sample in ("all", "excluding_flagged"):
        eligible = np.ones(len(sf), dtype=bool) if sample == "all" else ~sf[SHOW_ID].isin(flagged).to_numpy()
        for scope, group in groups:
            if len(sf):
                counts = per_show.xs((scope, group), level=[GROUP_BY, GROUP]).reindex(sf[SHOW_ID], fill_value=0)
                offers = counts["offers"].to_numpy(dtype=float) * eligible
                disagreements = counts["disagreements"].to_numpy(dtype=float) * eligible
                events = int(disagreements.sum())
                no_variation = events in (0, int(offers.sum()))
                contributing = offers > 0
                rates = np.divide(disagreements, offers, out=np.zeros(len(sf)), where=contributing)
                n_e1 = int(contributing.sum())
                weights = {
                    OFFER_DISAGREEMENT_RATE: (disagreements, offers),
                    **({SHOW_DISAGREEMENT_RATE: (rates, contributing)} if scope != "round" else {}),
                }
                e1 = {
                    name: (bootstrap_ratio(num, den, idx)._asdict()
                           if n_e1 >= min_group_n and not no_variation else {
                               "estimate": num.sum() / den.sum() if den.sum() > 0 else np.nan,
                               "lower": np.nan, "upper": np.nan, "dropped": np.nan,
                           })
                    for name, (num, den) in weights.items()
                }
                selected = eligible.copy()
                if scope == "series":
                    selected &= sf[SERIES_ID].eq(group).to_numpy()
                elif scope == "round":
                    selected &= sf[ROUND].eq(group).to_numpy(dtype=bool, na_value=False)
                masked = sf.copy()
                masked[ACCEPTED] = sf[ACCEPTED] & selected
                outside = ~masked[ACCEPTED]
                masked.loc[outside, [ROUND, BANK_OFFER, BOARD_EV, SIGNED_SHORTFALL, POSITIVE_SHORTFALL, RELATIVE_SHORTFALL]] = np.nan
                masked.loc[outside, [BELOW_EV, OFFER_ABOVE_BOARD_MAX]] = pd.NA
                n_e2 = int(masked[ACCEPTED].sum())
                if scope == "round" and n_e2 == 0:
                    e2 = pd.DataFrame(columns=(STATISTIC, "estimate", "lower", "upper", "dropped"))
                elif n_e2 >= min_group_n:
                    e2 = bootstrap_e2(masked, idx, tol=tol)
                else:
                    gaps = masked[SIGNED_SHORTFALL].to_numpy(dtype=float, na_value=np.nan)
                    accepted = masked[ACCEPTED].to_numpy(dtype=bool)
                    estimates = {
                        "signed_mean": np.where(accepted, gaps, 0.).sum() / n_e2 if n_e2 else np.nan,
                        "signed_median": np.median(np.sort(gaps[accepted])) if n_e2 else np.nan,
                        "share_below_ev": masked[BELOW_EV].sum() / n_e2 if n_e2 else np.nan,
                    }
                    e2 = pd.DataFrame([
                        {STATISTIC: name, "estimate": estimate, "lower": np.nan,
                         "upper": np.nan, "dropped": np.nan}
                        for name, estimate in estimates.items()
                    ])
            else:
                empty = {"estimate": np.nan, "lower": np.nan, "upper": np.nan, "dropped": np.nan}
                e1 = {OFFER_DISAGREEMENT_RATE: empty, SHOW_DISAGREEMENT_RATE: empty}
                e2 = pd.DataFrame([{STATISTIC: name, **empty} for name in ("signed_mean", "signed_median", "share_below_ev")])
                n_e1 = n_e2 = events = 0
                no_variation = True
            records = [{STATISTIC: name, N: n_e1, N_SHOWS: n_e1, N_ACCEPTED: np.nan,
                        EVENTS: events, **result} for name, result in e1.items()]
            records.extend(e2.assign(**{N: n_e2, N_SHOWS: np.nan, N_ACCEPTED: n_e2, EVENTS: np.nan}).to_dict("records"))
            for record in records:
                if record[N] < min_group_n:
                    reason = "n<min_group_n"
                elif record[STATISTIC] in e1 and no_variation:
                    reason = "no variation"
                else:
                    reason = "no_valid_draws" if record["dropped"] == len(idx) else ""
                if reason:
                    record["lower"] = record["upper"] = np.nan
                results.append({SAMPLE: sample, GROUP_BY: scope, GROUP: group, **record, REASON: reason})
    return pd.DataFrame(results, columns=SUMMARY_COLUMNS)
