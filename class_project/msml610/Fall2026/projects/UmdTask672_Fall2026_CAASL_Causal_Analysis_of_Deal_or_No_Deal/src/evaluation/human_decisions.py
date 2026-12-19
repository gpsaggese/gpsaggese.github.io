"""Validate observed decision rows without changing sample membership."""

from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.strategies.ev_strategy import EV_STRATEGY, TOL, apply_ev_strategy, validate_tolerance

if TYPE_CHECKING:
    from matplotlib.figure import Figure


SHOW_ID = "show_id"
SERIES_ID = "series_id"
ROUND = "round"
DECISION = "decision"
BANK_OFFER = "bank_offer"
BOARD_LIST = "board_list"
BOARD_EV = "board_ev"
N_REMAINING = "n_remaining"
OFFER_ABOVE_BOARD_MAX = "offer_above_board_max"
REQUIRED_COLUMNS = (
    SHOW_ID, SERIES_ID, ROUND, DECISION, BANK_OFFER, BOARD_LIST, BOARD_EV, N_REMAINING,
)
OFFER_EV_RATIO = "offer_ev_ratio"
SCOPE = "scope"
SUMMARY_STATS = ("count", "mean", "median", "std", "q25", "q75")
CELL = "cell"
DECISION_CELLS = ("agree_deal", "agree_no_deal", "accept_below_ev", "reject_at_or_above_ev")
DISAGREEMENT_CELLS = ("accept_below_ev", "reject_at_or_above_ev")
IS_TIE = "is_tie"
RELATIVE_STAKE = "relative_stake"
EV_AGREEMENT_RATE = "ev_agreement_rate"
NO_DEAL_AGREEMENT_RATE = "always_no_deal_agreement_rate"
DISAGREEMENT_COUNT = "disagreement_count"
OFFER_DISAGREEMENT_RATE = "offer_weighted_disagreement_rate"
SHOW_DISAGREEMENT_RATE = "mean_within_show_disagreement_rate"

ACCEPTED = "accepted"
SIGNED_SHORTFALL = "signed_shortfall"
POSITIVE_SHORTFALL = "positive_shortfall"
RELATIVE_SHORTFALL = "relative_shortfall"
BELOW_EV = "below_ev"
SHORTFALL_KEYS = ("sample", "group_by", "group")
SHORTFALL_STATS = (
    "n", "signed_mean", "signed_median", "signed_std", "share_below_ev",
    "mean_positive_over_positives", "mean_positive_over_all_accepted",
    "median_relative_shortfall", "nan_relative_count", "never_accepting_shows",
)


def _reject(column: str, invalid: np.ndarray | pd.Series, reason: str) -> None:
    count = int(np.count_nonzero(invalid))
    if count:
        raise ValueError(f"{column}: {count} rows {reason}")


def validate_decision_rows(df: pd.DataFrame, tol: float = TOL) -> pd.DataFrame:
    """Validate in linear time in rows plus prize entries, retaining flagged rows."""
    validate_tolerance(tol)
    missing = [column for column in REQUIRED_COLUMNS if column not in df]
    if missing:
        raise ValueError(f"{', '.join(missing)}: {len(df)} rows missing required columns")
    if df.empty:
        return df.assign(**{OFFER_ABOVE_BOARD_MAX: pd.Series(index=df.index, dtype=bool)})

    _reject(SHOW_ID, df[SHOW_ID].isna(), "have missing identifiers")
    _reject(SHOW_ID, ~df[SHOW_ID].map(pd.api.types.is_hashable), "have unhashable identifiers")
    if pd.api.types.is_numeric_dtype(df[SHOW_ID].dtype):
        _reject(SHOW_ID, ~np.isfinite(df[SHOW_ID]), "have nonfinite identifiers")

    numbers = {}
    for column in (SERIES_ID, ROUND, DECISION, BANK_OFFER, BOARD_EV, N_REMAINING):
        values = df[column]
        if (not pd.api.types.is_numeric_dtype(values.dtype)
                or pd.api.types.is_complex_dtype(values.dtype)
                or (column != DECISION and pd.api.types.is_bool_dtype(values.dtype))):
            raise ValueError(f"{column}: {len(df)} rows require a real numeric dtype")
        numbers[column] = values.to_numpy(dtype=float, na_value=np.nan)
        _reject(column, ~np.isfinite(numbers[column]), "have nonfinite or missing values")
    show_series = df[[SHOW_ID, SERIES_ID]].drop_duplicates()
    conflicting = show_series.loc[show_series[SHOW_ID].duplicated(keep=False), SHOW_ID]
    _reject(SERIES_ID, df[SHOW_ID].isin(conflicting), "have conflicting series within show_id")
    for column in (BANK_OFFER, BOARD_EV):
        _reject(column, numbers[column] < 0, "have negative values")
    for column in (ROUND, N_REMAINING):
        values = numbers[column]
        _reject(column, (values <= 0) | (values % 1 != 0), "require positive integers")
    _reject(DECISION, ~np.isin(numbers[DECISION], [0, 1]), "must have decision in {0, 1}")
    _reject(
        f"{SHOW_ID}, {ROUND}", df.duplicated([SHOW_ID, ROUND], keep=False),
        "have duplicate decision keys",
    )

    boards = df[BOARD_LIST].reset_index(drop=True)
    _reject(BOARD_LIST, ~boards.map(type).isin([list, tuple, np.ndarray]), "require prize lists")
    sizes = boards.str.len().to_numpy(dtype=float)
    _reject(BOARD_LIST, ~np.isfinite(sizes) | (sizes <= 0), "require nonempty prize lists")
    sizes = sizes.astype(np.intp)
    row_ids = np.repeat(np.arange(len(df)), sizes)
    prizes = boards.explode(ignore_index=True)
    valid_types = prizes.map(
        lambda value: isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
    ).to_numpy(dtype=bool)
    _reject(
        BOARD_LIST, np.bincount(row_ids, weights=~valid_types, minlength=len(df)) > 0,
        "contain nonnumeric or nonreal prizes",
    )
    prizes = prizes.to_numpy(dtype=float)
    invalid_prizes = ~np.isfinite(prizes) | (prizes < 0)
    _reject(
        BOARD_LIST, np.bincount(row_ids, weights=invalid_prizes, minlength=len(df)) > 0,
        "contain nonfinite or negative prizes",
    )
    _reject(N_REMAINING, numbers[N_REMAINING] != sizes, "disagree with board_list lengths")
    means = np.bincount(row_ids, weights=prizes, minlength=len(df)) / sizes
    overflow = ~np.isfinite(means)
    if overflow.any():
        scaled_means = np.bincount(row_ids, weights=prizes / sizes[row_ids], minlength=len(df))
        means[overflow] = scaled_means[overflow]
    _reject(
        BOARD_EV, ~np.isclose(numbers[BOARD_EV], means, atol=tol, rtol=0),
        "disagree with mean(board_list)",
    )
    maxima = np.full(len(df), -np.inf)
    np.maximum.at(maxima, row_ids, prizes)

    deltas = df.groupby(SHOW_ID, sort=False, observed=True)[ROUND].diff()
    _reject(ROUND, deltas.to_numpy(dtype=float, na_value=np.nan) < 0, "are unsorted within show_id")
    codes, shows = pd.factorize(df[SHOW_ID], sort=False)
    first_deals = np.full(len(shows), np.inf)
    np.minimum.at(
        first_deals, codes, np.where(numbers[DECISION] == 1, numbers[ROUND], np.inf),
    )
    _reject(DECISION, numbers[ROUND] > first_deals[codes], "occur after the show's first Deal")

    result = df.copy()
    result[OFFER_ABOVE_BOARD_MAX] = numbers[BANK_OFFER] > maxima
    return result


def _validate_offer_ev_input(df: pd.DataFrame) -> None:
    if len(df) == 0:
        return
    missing = [column for column in (SERIES_ID, ROUND, OFFER_EV_RATIO) if column not in df]
    if missing:
        raise ValueError(f"{', '.join(missing)}: {len(df)} rows missing required columns")
    numbers = {}
    for column in (SERIES_ID, ROUND, OFFER_EV_RATIO):
        values = df[column]
        if (not pd.api.types.is_numeric_dtype(values.dtype)
                or pd.api.types.is_bool_dtype(values.dtype)
                or pd.api.types.is_complex_dtype(values.dtype)):
            raise ValueError(f"{column}: {len(df)} rows require a real numeric dtype")
        numbers[column] = values.to_numpy(dtype=float, na_value=np.nan)
        _reject(column, ~np.isfinite(numbers[column]), "have nonfinite or missing values")
    _reject(OFFER_EV_RATIO, numbers[OFFER_EV_RATIO] < 0, "have negative ratios")
    rounds = numbers[ROUND]
    _reject(ROUND, (rounds <= 0) | (rounds % 1 != 0), "require positive integers")


def offer_ev_by_round(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize pooled/series rounds; O(n log n) time for quartiles, O(n) space."""
    _validate_offer_ev_input(df)
    if df.empty:
        return pd.DataFrame({
            SCOPE: pd.Series(dtype=str), SERIES_ID: pd.Series(dtype=float),
            ROUND: pd.Series(dtype=float), "count": pd.Series(dtype=int),
            **{name: pd.Series(dtype=float) for name in SUMMARY_STATS[1:]},
        })
    values = df[[SERIES_ID, ROUND, OFFER_EV_RATIO]]
    stacked = pd.concat([
        values.assign(**{SCOPE: "round", SERIES_ID: np.nan}),
        values.assign(**{SCOPE: "series_round"}),
    ], ignore_index=True)
    return stacked.groupby([SCOPE, SERIES_ID, ROUND], dropna=False, observed=True).agg(
        count=(OFFER_EV_RATIO, "size"),
        mean=(OFFER_EV_RATIO, "mean"),
        median=(OFFER_EV_RATIO, "median"),
        std=(OFFER_EV_RATIO, "std"),
        q25=(OFFER_EV_RATIO, lambda ratios: ratios.quantile(.25, interpolation="linear")),
        q75=(OFFER_EV_RATIO, lambda ratios: ratios.quantile(.75, interpolation="linear")),
    ).reset_index()


def plot_offer_ev_by_round(df: pd.DataFrame) -> "Figure":
    """Return one boxplot figure with every observed ratio, including flagged rows."""
    from matplotlib.figure import Figure

    _validate_offer_ev_input(df)
    figure = Figure(figsize=(8, 4))
    axes = figure.subplots()
    if not df.empty:
        df.boxplot(column=OFFER_EV_RATIO, by=ROUND, ax=axes, grid=False)
    axes.set_title("Offer/EV by round")
    axes.set_xlabel("Round")
    axes.set_ylabel("Offer / board EV")
    figure.suptitle("")
    figure.tight_layout()
    return figure


def compare_decisions(df: pd.DataFrame, tol: float) -> pd.DataFrame:
    """Compare choices with EV, recording tolerance ties and relative EV gaps."""
    validated = validate_decision_rows(df, tol=tol)
    if validated.empty:
        return validated.assign(**{
            EV_STRATEGY: pd.Series(index=df.index, dtype=int),
            CELL: pd.Series(index=df.index, dtype=str),
            IS_TIE: pd.Series(index=df.index, dtype=bool),
            RELATIVE_STAKE: pd.Series(index=df.index, dtype=float),
        })
    result = apply_ev_strategy(validated, tol=tol)
    ev = result[BOARD_EV].to_numpy(dtype=float)
    absolute_gap = np.abs(result[BANK_OFFER].to_numpy(dtype=float) - ev)
    result[IS_TIE] = absolute_gap <= tol
    result[RELATIVE_STAKE] = np.divide(
        absolute_gap, ev, out=np.full(len(result), np.nan), where=ev > 0,
    )
    actual = result[DECISION].to_numpy(dtype=int)
    recommended = result[EV_STRATEGY].to_numpy(dtype=int)
    result[CELL] = np.select(
        [(actual == 1) & (recommended == 1),
         (actual == 0) & (recommended == 0),
         (actual == 1) & (recommended == 0)],
        ["agree_deal", "agree_no_deal", "accept_below_ev"],
        default="reject_at_or_above_ev",
    )
    return result


def _validate_comparison(cmp: pd.DataFrame) -> None:
    if len(cmp) == 0:
        return
    missing = [
        column for column in (SHOW_ID, SERIES_ID, ROUND, CELL, IS_TIE, BOARD_EV, BANK_OFFER, RELATIVE_STAKE)
        if column not in cmp
    ]
    if missing:
        raise ValueError(f"{', '.join(missing)}: {len(cmp)} rows missing required columns")
    _reject(SHOW_ID, cmp[SHOW_ID].isna(), "have missing identifiers")
    _reject(SHOW_ID, ~cmp[SHOW_ID].map(pd.api.types.is_hashable), "have unhashable identifiers")
    if pd.api.types.is_numeric_dtype(cmp[SHOW_ID].dtype):
        _reject(SHOW_ID, ~np.isfinite(cmp[SHOW_ID]), "have nonfinite identifiers")
    for column in (SERIES_ID, ROUND, BOARD_EV, BANK_OFFER):
        values = cmp[column]
        if (not pd.api.types.is_numeric_dtype(values.dtype)
                or pd.api.types.is_bool_dtype(values.dtype)
                or pd.api.types.is_complex_dtype(values.dtype)):
            raise ValueError(f"{column}: {len(cmp)} rows require a real numeric dtype")
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        _reject(column, ~np.isfinite(numbers), "have nonfinite or missing values")
        if column == ROUND:
            _reject(column, (numbers <= 0) | (numbers % 1 != 0), "require positive integers")
        if column in (BOARD_EV, BANK_OFFER):
            _reject(column, numbers < 0, "have negative values")
    _reject(IS_TIE, cmp[IS_TIE].isna(), "have missing tie flags")
    if not pd.api.types.is_bool_dtype(cmp[IS_TIE].dtype):
        raise ValueError(f"{IS_TIE}: {len(cmp)} rows require a bool dtype")
    stakes = cmp[RELATIVE_STAKE]
    if (not pd.api.types.is_numeric_dtype(stakes.dtype)
            or pd.api.types.is_bool_dtype(stakes.dtype)
            or pd.api.types.is_complex_dtype(stakes.dtype)):
        raise ValueError(f"{RELATIVE_STAKE}: {len(cmp)} rows require a real numeric dtype")
    stake_values = stakes.to_numpy(dtype=float, na_value=np.nan)
    positive_ev = cmp[BOARD_EV].to_numpy(dtype=float) > 0
    _reject(
        RELATIVE_STAKE, (positive_ev & (~np.isfinite(stake_values) | (stake_values < 0)))
        | (~positive_ev & ~np.isnan(stake_values)),
        "require finite nonnegative stakes for positive EV, and NaN for zero EV",
    )
    _reject(CELL, ~cmp[CELL].isin(DECISION_CELLS), "have unknown decision cells")
    _reject(f"{SHOW_ID}, {ROUND}", cmp.duplicated([SHOW_ID, ROUND], keep=False), "have duplicate decision keys")


def summarize_decisions(cmp: pd.DataFrame) -> pd.DataFrame:
    """Summarize choices/ties/stakes in O(n log n) time and O(n) space."""
    _validate_comparison(cmp)
    count_columns = [f"{cell}_count" for cell in DECISION_CELLS]
    rate_columns = [f"{cell}_rate" for cell in DECISION_CELLS]
    tie_columns = [f"{cell}_tie_count" for cell in DECISION_CELLS]
    stake_count_columns = [
        f"{cell}_stake_{name}" for cell in DISAGREEMENT_CELLS for name in ("count", "undefined_count")
    ]
    stake_stat_columns = [
        f"{cell}_stake_{name}" for cell in DISAGREEMENT_CELLS for name in ("median", "q25", "q75")
    ]
    if cmp.empty:
        return pd.DataFrame({
            SCOPE: pd.Series(dtype=str), SERIES_ID: pd.Series(dtype=float), ROUND: pd.Series(dtype=float),
            "offers": pd.Series(dtype=int), "shows": pd.Series(dtype=int),
            **{column: pd.Series(dtype=int) for column in count_columns},
            **{column: pd.Series(dtype=float) for column in rate_columns},
            **{column: pd.Series(dtype=int) for column in tie_columns},
            EV_AGREEMENT_RATE: pd.Series(dtype=float), NO_DEAL_AGREEMENT_RATE: pd.Series(dtype=float),
            DISAGREEMENT_COUNT: pd.Series(dtype=int),
            OFFER_DISAGREEMENT_RATE: pd.Series(dtype=float),
            SHOW_DISAGREEMENT_RATE: pd.Series(dtype=float),
            **{column: pd.Series(dtype=int) for column in stake_count_columns},
            **{column: pd.Series(dtype=float) for column in stake_stat_columns},
        })
    values = cmp[[SHOW_ID, SERIES_ID, ROUND]].assign(**{
        f"{cell}_count": cmp[CELL].eq(cell).to_numpy(dtype=int) for cell in DECISION_CELLS
    })
    values[DISAGREEMENT_COUNT] = values["accept_below_ev_count"] + values["reject_at_or_above_ev_count"]
    for cell in DECISION_CELLS:
        values[f"{cell}_tie_count"] = (cmp[CELL].eq(cell) & cmp[IS_TIE]).to_numpy(dtype=int)
    for cell in DISAGREEMENT_CELLS:
        values[f"{cell}_stake"] = np.where(
            cmp[CELL].eq(cell).to_numpy(dtype=bool),
            cmp[RELATIVE_STAKE].to_numpy(dtype=float, na_value=np.nan), np.nan,
        )
    mean_show_rate = values.groupby(SHOW_ID, sort=False, observed=True)[DISAGREEMENT_COUNT].mean().mean()
    stacked = pd.concat([
        values.assign(**{SCOPE: "overall", SERIES_ID: np.nan, ROUND: np.nan}),
        values.assign(**{SCOPE: "round", SERIES_ID: np.nan}),
        values.assign(**{SCOPE: "series", ROUND: np.nan}),
        values.assign(**{SCOPE: "series_round"}),
    ], ignore_index=True)
    summary = stacked.groupby([SCOPE, SERIES_ID, ROUND], dropna=False, observed=True).agg(
        offers=(SHOW_ID, "size"), shows=(SHOW_ID, "nunique"),
        **{column: (column, "sum") for column in count_columns},
        **{column: (column, "sum") for column in tie_columns},
        disagreement_count=(DISAGREEMENT_COUNT, "sum"),
        **{
            f"{cell}_stake_count": (f"{cell}_stake", "count") for cell in DISAGREEMENT_CELLS
        },
        **{
            f"{cell}_stake_median": (f"{cell}_stake", "median") for cell in DISAGREEMENT_CELLS
        },
        **{
            f"{cell}_stake_q25": (f"{cell}_stake", lambda stakes: stakes.quantile(.25, interpolation="linear"))
            for cell in DISAGREEMENT_CELLS
        },
        **{
            f"{cell}_stake_q75": (f"{cell}_stake", lambda stakes: stakes.quantile(.75, interpolation="linear"))
            for cell in DISAGREEMENT_CELLS
        },
    ).reset_index()
    for count_column, rate_column in zip(count_columns, rate_columns):
        summary[rate_column] = summary[count_column] / summary["offers"]
    summary[OFFER_DISAGREEMENT_RATE] = summary[DISAGREEMENT_COUNT] / summary["offers"]
    summary[SHOW_DISAGREEMENT_RATE] = np.where(summary[SCOPE].eq("overall"), mean_show_rate, np.nan)
    summary[EV_AGREEMENT_RATE] = (summary["agree_deal_count"] + summary["agree_no_deal_count"]) / summary["offers"]
    summary[NO_DEAL_AGREEMENT_RATE] = (summary["agree_no_deal_count"] + summary["reject_at_or_above_ev_count"]) / summary["offers"]
    for cell in DISAGREEMENT_CELLS:
        summary[f"{cell}_stake_undefined_count"] = summary[f"{cell}_count"] - summary[f"{cell}_stake_count"]
    return summary[[
        SCOPE, SERIES_ID, ROUND, "offers", "shows", *count_columns, *rate_columns,
        *tie_columns, EV_AGREEMENT_RATE, NO_DEAL_AGREEMENT_RATE,
        DISAGREEMENT_COUNT, OFFER_DISAGREEMENT_RATE, SHOW_DISAGREEMENT_RATE,
        *stake_count_columns, *stake_stat_columns,
    ]]


def plot_offer_ev_by_decision(cmp: pd.DataFrame) -> "Figure":
    """Return one observed-ratio boxplot by contestant choice, retaining outliers."""
    from matplotlib.figure import Figure

    _validate_comparison(cmp)
    _validate_offer_ev_input(cmp)
    if len(cmp):
        if DECISION not in cmp:
            raise ValueError(f"{DECISION}: {len(cmp)} rows missing required columns")
        _reject(DECISION, ~cmp[DECISION].isin([0, 1]), "must have decision in {0, 1}")
    figure = Figure(figsize=(8, 4))
    axes = figure.subplots()
    if not cmp.empty:
        cmp.assign(**{DECISION: cmp[DECISION].astype(int)}).boxplot(
            column=OFFER_EV_RATIO, by=DECISION, ax=axes, grid=False,
        )
    axes.set_title("Offer/EV by contestant decision")
    axes.set_xlabel("Decision (0 = No Deal, 1 = Deal)")
    axes.set_ylabel("Offer / board EV")
    figure.suptitle("")
    figure.tight_layout()
    return figure


def accepted_offer_shortfalls(df: pd.DataFrame, tol: float = TOL) -> pd.DataFrame:
    """Return every observed eligible show; never-acceptors have NaN acceptance fields."""
    validated = validate_decision_rows(df, tol=tol)
    accepted = validated.loc[validated[DECISION].eq(1)].copy()
    _reject(SHOW_ID, accepted[SHOW_ID].duplicated(keep=False), "must have one first-Deal row")
    signed = accepted[BOARD_EV].to_numpy(dtype=float) - accepted[BANK_OFFER].to_numpy(dtype=float)
    ev = accepted[BOARD_EV].to_numpy(dtype=float)
    accepted[SIGNED_SHORTFALL] = signed
    accepted[POSITIVE_SHORTFALL] = np.maximum(signed, 0.)
    accepted[RELATIVE_SHORTFALL] = np.divide(signed, ev, out=np.full(len(accepted), np.nan), where=ev > 0)
    accepted[BELOW_EV] = signed > tol
    accepted[ACCEPTED] = True
    columns = [
        SHOW_ID, SERIES_ID, ACCEPTED, ROUND, BANK_OFFER, BOARD_EV,
        SIGNED_SHORTFALL, POSITIVE_SHORTFALL, RELATIVE_SHORTFALL,
        BELOW_EV, OFFER_ABOVE_BOARD_MAX,
    ]
    shows = validated.drop_duplicates(SHOW_ID)[[SHOW_ID, SERIES_ID]]
    result = shows.merge(accepted[columns].drop(columns=SERIES_ID), on=SHOW_ID, how="left", validate="one_to_one")
    result[ACCEPTED] = result[SHOW_ID].isin(accepted[SHOW_ID])
    for column in (BELOW_EV, OFFER_ABOVE_BOARD_MAX):
        result[column] = result[column].astype("boolean")
    return result[columns]


def _validate_shortfalls(sf: pd.DataFrame, tol: float = TOL) -> None:
    validate_tolerance(tol)
    required = (
        SHOW_ID, SERIES_ID, ROUND, OFFER_ABOVE_BOARD_MAX, SIGNED_SHORTFALL,
        POSITIVE_SHORTFALL, RELATIVE_SHORTFALL, BELOW_EV, ACCEPTED, BANK_OFFER, BOARD_EV,
    )
    missing = [column for column in required if column not in sf]
    if missing:
        raise ValueError(f"{', '.join(missing)}: {len(sf)} rows missing required columns")
    if sf.empty:
        return
    _reject(SHOW_ID, sf[SHOW_ID].isna(), "have missing identifiers")
    _reject(SHOW_ID, sf[SHOW_ID].duplicated(keep=False), "must have one first-Deal row")
    if not pd.api.types.is_bool_dtype(sf[ACCEPTED].dtype):
        raise ValueError(f"accepted: {len(sf)} rows must be boolean values")
    _reject(ACCEPTED, sf[ACCEPTED].isna(), "must be nonmissing booleans")
    never = sf.loc[~sf[ACCEPTED]]
    for column in (ROUND, BANK_OFFER, BOARD_EV, SIGNED_SHORTFALL, POSITIVE_SHORTFALL, RELATIVE_SHORTFALL):
        _reject(column, never[column].notna(), "must be NaN for never-accepting shows")
    for column in (SERIES_ID, ROUND, BANK_OFFER, BOARD_EV, SIGNED_SHORTFALL, POSITIVE_SHORTFALL, RELATIVE_SHORTFALL):
        values = sf[column] if column == SERIES_ID else sf.loc[sf[ACCEPTED], column]
        if (not pd.api.types.is_numeric_dtype(values.dtype)
                or pd.api.types.is_bool_dtype(values.dtype)
                or pd.api.types.is_complex_dtype(values.dtype)):
            raise ValueError(f"{column}: {len(values)} rows must be real numeric values")
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        invalid = np.isinf(numbers) if column == RELATIVE_SHORTFALL else ~np.isfinite(numbers)
        _reject(column, invalid, "have invalid values")
    sf = sf.loc[sf[ACCEPTED]]
    _reject(ROUND, (sf[ROUND] <= 0) | (sf[ROUND] % 1 != 0), "must be positive integers")
    _reject(POSITIVE_SHORTFALL, sf[POSITIVE_SHORTFALL] < 0, "must be nonnegative")
    for column in (BANK_OFFER, BOARD_EV):
        _reject(column, sf[column] < 0, "must be nonnegative")
    signed = sf[BOARD_EV].to_numpy(dtype=float) - sf[BANK_OFFER].to_numpy(dtype=float)
    ev = sf[BOARD_EV].to_numpy(dtype=float)
    expected = {
        SIGNED_SHORTFALL: signed,
        POSITIVE_SHORTFALL: np.maximum(sf[SIGNED_SHORTFALL].to_numpy(dtype=float), 0.),
        RELATIVE_SHORTFALL: np.divide(
            sf[SIGNED_SHORTFALL].to_numpy(dtype=float), ev,
            out=np.full(len(sf), np.nan), where=ev > 0,
        ),
    }
    _reject(RELATIVE_SHORTFALL, sf[RELATIVE_SHORTFALL].isna() != (ev <= 0), "have incorrect undefined values for board_ev")
    for column, calculated in expected.items():
        _reject(
            column, ~np.isclose(sf[column].to_numpy(dtype=float), calculated, atol=tol, rtol=0, equal_nan=True),
            "disagree with shortfall arithmetic",
        )
    for column in (BELOW_EV, OFFER_ABOVE_BOARD_MAX):
        if not pd.api.types.is_bool_dtype(sf[column].dtype):
            raise ValueError(f"{column}: {len(sf)} rows must be boolean values")
        _reject(column, sf[column].isna(), "must be nonmissing booleans")
    _reject(BELOW_EV, sf[BELOW_EV] & (sf[SIGNED_SHORTFALL] <= 0), "mark nonpositive shortfalls as below EV")


def summarize_shortfalls(sf: pd.DataFrame, tol: float = TOL) -> pd.DataFrame:
    """Validate once, then summarize accepted shows; retain overall counts for empty samples."""
    _validate_shortfalls(sf, tol=tol)
    return _summarize_shortfalls_validated(sf)


def _summarize_shortfalls_validated(sf: pd.DataFrame) -> pd.DataFrame:
    """Aggregate validated shows in O(n log n) time for medians, using O(n) space."""
    accepted = sf.loc[sf[ACCEPTED]]
    values = accepted.assign(
        _positive_only=accepted[POSITIVE_SHORTFALL].where(accepted[POSITIVE_SHORTFALL] > 0),
        _relative_missing=accepted[RELATIVE_SHORTFALL].isna(),
    )
    grouped = pd.concat([
        values.assign(group_by="all", group="all"),
        values.assign(group_by="series", group=values[SERIES_ID]),
        values.assign(group_by="round", group=values[ROUND]),
    ], ignore_index=True)
    samples = pd.concat([
        grouped.assign(sample="all"),
        grouped.loc[~grouped[OFFER_ABOVE_BOARD_MAX]].assign(sample="excluding_flagged"),
    ], ignore_index=True)
    summary = samples.groupby(list(SHORTFALL_KEYS), sort=False, observed=True).agg(
        n=(SHOW_ID, "size"), signed_mean=(SIGNED_SHORTFALL, "mean"),
        signed_median=(SIGNED_SHORTFALL, "median"), signed_std=(SIGNED_SHORTFALL, "std"),
        share_below_ev=(BELOW_EV, "mean"),
        mean_positive_over_positives=("_positive_only", "mean"),
        mean_positive_over_all_accepted=(POSITIVE_SHORTFALL, "mean"),
        median_relative_shortfall=(RELATIVE_SHORTFALL, "median"),
        nan_relative_count=("_relative_missing", "sum"),
    )
    groups = [("all", "all")]
    groups.extend(("series", value) for value in sf[SERIES_ID].unique())
    groups.extend(("round", value) for value in sorted(accepted[ROUND].unique()))
    index = pd.MultiIndex.from_tuples([
        (sample, group_by, group)
        for sample in ("all", "excluding_flagged") for group_by, group in groups
    ], names=SHORTFALL_KEYS)
    summary = summary.reindex(index).reset_index()
    summary = summary.loc[summary["group_by"].eq("all") | summary["n"].gt(0)].copy()
    for column in ("n", "nan_relative_count"):
        summary[column] = summary[column].fillna(0).astype(int)
    never = sf.loc[~sf[ACCEPTED]]
    never_by_series = never.groupby(SERIES_ID, sort=False, observed=True).size()
    summary["never_accepting_shows"] = np.nan
    overall = summary["group_by"].eq("all")
    series = summary["group_by"].eq("series")
    summary.loc[overall, "never_accepting_shows"] = len(never)
    summary.loc[series, "never_accepting_shows"] = summary.loc[series, "group"].map(never_by_series).fillna(0).astype(float)
    return summary[[*SHORTFALL_KEYS, *SHORTFALL_STATS]]


def plot_signed_shortfalls(sf: pd.DataFrame) -> "Figure":
    """Plot all signed accepted-offer shortfalls, including flagged and negative values."""
    from matplotlib.figure import Figure

    _validate_shortfalls(sf)
    figure = Figure(figsize=(8, 4))
    axes = figure.subplots()
    if not sf.empty:
        axes.hist(sf.loc[sf[ACCEPTED], SIGNED_SHORTFALL])
    axes.set_title("Accepted-offer shortfalls: all accepted shows")
    axes.set_xlabel("Board EV minus accepted offer (currency units)")
    axes.set_ylabel("Accepted shows")
    figure.tight_layout()
    return figure


def plot_shortfalls_by_acceptance_round(sf: pd.DataFrame) -> "Figure":
    """Plot signed shortfalls by acceptance round, retaining all accepted shows and outliers."""
    from matplotlib.figure import Figure

    _validate_shortfalls(sf)
    figure = Figure(figsize=(8, 4))
    axes = figure.subplots()
    accepted = sf.loc[sf[ACCEPTED]]
    if not accepted.empty:
        accepted.boxplot(column=SIGNED_SHORTFALL, by=ROUND, ax=axes, grid=False)
    axes.set_title("Accepted-offer shortfalls: all accepted shows")
    axes.set_xlabel("Acceptance round")
    axes.set_ylabel("Board EV minus accepted offer (currency units)")
    figure.suptitle("")
    figure.tight_layout()
    return figure
