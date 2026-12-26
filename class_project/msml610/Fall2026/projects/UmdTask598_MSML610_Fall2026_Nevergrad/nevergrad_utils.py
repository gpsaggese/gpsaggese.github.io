"""
nevergrad_utils.py

Utility functions shared by the Nevergrad tutorial notebooks
(nevergrad.API.ipynb and nevergrad.example.ipynb).

- Notebooks should call these functions instead of writing raw logic inline,
  to keep the notebooks clean, modular, and easier to debug.
- It holds the reusable logic: data loading, walk-forward folds, portfolio
  simulation and statistics, cost-aware losses, Nevergrad optimization and its
  cache, out-of-sample evaluation, robustness, and the plots of the notebook
  cells.

Import as:

import nevergrad_utils as utils
"""

import concurrent.futures
import datetime
import hashlib
import inspect
import io
import logging
import multiprocessing
import os
import textwrap
import urllib.request
import zipfile
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import nevergrad as ng
import nevergrad.optimization.multiobjective as ngmo
import numpy as np
import pandas as pd
import scipy.optimize as spo
import yfinance as yf

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hnotebook as hnotebo

_LOG = logging.getLogger(__name__)


TICKERS = ["SPY", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ", "DBC"]
START_DATE = "2006-01-01"
END_DATE = "2026-01-01"
MAX_WEIGHT = 0.40

# The worst corner of the two losses: Nevergrad's reference point.
REFERENCE_LOSSES = [0.40, 0.10]
# The losses of each objective, in order, as columns of the front tables.
OBJECTIVE_COLUMNS = {
    "volatility": ["volatility", "net_return"],
    "cvar": ["cvar", "net_return"],
    "drawdown": ["volatility", "net_return", "max_drawdown"],
}
# The columns that hold the negative of their loss: the return, and the
# drawdown (<= 0) of `max_drawdown()`.
NEGATED_COLUMNS = ["net_return", "max_drawdown"]
# The reference point of each objective. The CVaR is a daily loss: 40% of
# yearly volatility is 0.40 / sqrt(252) a day, and the daily CVaR of the ETFs
# in the training windows is 2.31 times their daily volatility on average,
# which gives about 0.06. The drawdown's 0.80 is a round number above the
# deepest of any ETF in a training window, VNQ's 73% in 2006-2010.
OBJECTIVE_REFERENCES = {
    "volatility": REFERENCE_LOSSES,
    "cvar": [0.06, 0.10],
    "drawdown": [0.40, 0.10, 0.80],
}

# Optimizer runs take seconds each, so their tables are cached here (git-ignored).
FRONTS_DIR = "data/fronts"
# The budget of the main runs. At 3,000 the fronts still grew about 1% per
# tripling of the budget, and a larger budget helps `RandomSearch` more, so
# 10,000 is the tougher test of `NGOpt`.
MAIN_BUDGET = 10000
# The (optimizer, budget) pairs run on every fold: both optimizers at three
# budgets, for the convergence check.
RUN_PLAN = [
    (name, budget)
    for name in ("NGOpt", "RandomSearch")
    for budget in (1000, 3000, MAIN_BUDGET)
]

PRICES_PATH = "data/etf_prices.csv"
PROVENANCE_PATH = "data_provenance.json"

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip"
FRENCH_ZIP_PATH = "data/10_Industry_Portfolios_daily_CSV.zip"
FRENCH_PROVENANCE_PATH = "data_provenance_french.json"

# The monthly Fama-French factors file, whose `RF` column is the risk-free rate.
RF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
RF_ZIP_PATH = "data/F-F_Research_Data_Factors_CSV.zip"
RF_PROVENANCE_PATH = "data_provenance_rf.json"

# Each walk-forward fold trains on this many calendar years and tests on the
# following year.
NUM_TRAIN_YEARS = 5

# Valid weights can miss 0 or 1 by this much from floating-point error, e.g.,
# after many days of drift or from a numerical solver.
WEIGHT_TOLERANCE = 1e-6
MONTHS_PER_YEAR = 12
TRADING_DAYS_PER_YEAR = 252


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Data acquisition
# #############################################################################


def download_data() -> pd.DataFrame:
    """
    Download adjusted daily close prices for `TICKERS` from Yahoo Finance.
    """
    df = yf.download(
        tickers=TICKERS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False,
    )

    prices = df["Close"][TICKERS]
    return prices


def download_french_data(
    *,
    url: str = FRENCH_URL,
    french_path: str = FRENCH_ZIP_PATH,
    provenance_path: str = FRENCH_PROVENANCE_PATH,
) -> None:
    """
    Download a zip file from the Ken French Data Library and record its provenance.

    By default, download the 10-industry daily returns (backup if Yahoo rejects).
    """
    hio.create_dir(os.path.dirname(french_path), incremental=True)
    urllib.request.urlretrieve(url, french_path)
    provenance = {
        "source": "Ken French",
        "url": url,
        "fetch_date": datetime.date.today().isoformat(),
        "file": french_path,
        "sha256": _compute_sha256(french_path),
    }
    hio.to_json(provenance_path, provenance)


def align_and_clean_data(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only the dates on which every ticker has a price.
    """
    clean = prices.dropna()
    hdbg.dassert_lt(0, len(clean), "No date has a price for every ticker")
    _LOG.info(
        "Dropped '%s' of '%s' rows; data starts on '%s'",
        len(prices) - len(clean),
        len(prices),
        clean.index[0].date(),
    )
    return clean


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily simple returns from prices.

    Simple (not log) returns are used because a portfolio's daily return
    is then exactly the weighted sum `w * r` of its assets' returns.
    """
    hdbg.dassert(not prices.isna().any().any(), "Prices must have no NaNs")
    returns = prices.pct_change(fill_method=None).iloc[1:]
    return returns


def parse_french_returns(
    zip_path: str, *, date_format: str = "%Y%m%d"
) -> pd.DataFrame:
    """
    Parse the first table of returns from a Ken French zip.

    For the 10-industry zip, the first table holds the value-weighted daily
    returns; for the monthly factors zip, it holds the monthly factors.

    :param zip_path: path to the zip downloaded from the Ken French library
    :param date_format: format of the integer dates in the first column
        - `"%Y%m%d"` for daily files (e.g., `20060103`)
        - `"%Y%m"` for monthly files (e.g., `200601`, parsed as 2006-01-01)
    :return: returns as decimals, indexed by date
    """
    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read(zf.namelist()[0]).decode()
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(","))
    # The first table ends at the first blank line, or at the end of the file.
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].strip() == ""),
        len(lines),
    )
    section = "\n".join(lines[start:end])
    returns = pd.read_csv(io.StringIO(section), index_col=0)
    returns.index = pd.to_datetime(returns.index.astype(str), format=date_format)
    returns.index.name = "Date"
    returns = returns.mask(returns.isin([-99.99, -999]))
    returns = returns / 100
    return returns


def check_returns(
    returns: pd.DataFrame, *, max_abs_return: float = 0.25
) -> None:
    """
    Check that the returns are complete and have plausible magnitudes.
    """
    hdbg.dassert(not returns.isna().any().any(), "Returns must have no NaNs")
    hdbg.dassert_no_duplicates(returns.index, "Each date must appear once")
    hdbg.dassert(returns.index.is_monotonic_increasing, "Dates must be in order")
    largest = float(returns.abs().max().max())
    hdbg.dassert_lte(
        largest,
        max_abs_return,
        "A daily return is too large to be plausible; inspect the data",
    )


def _compute_sha256(path: str) -> str:
    """
    Compute the SHA-256 checksum of the file's bytes.
    """
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return digest


def save_data(
    prices: pd.DataFrame,
    *,
    prices_path: str = PRICES_PATH,
    provenance_path: str = PROVENANCE_PATH,
) -> None:
    """
    Save prices to CSV and record where they came from.
    """
    hio.create_dir(os.path.dirname(prices_path), incremental=True)
    prices.to_csv(prices_path)
    _LOG.info("Saved prices to '%s'", prices_path)
    provenance = {
        "source": "yfinance",
        "fetch_date": datetime.date.today().isoformat(),
        "tickers": TICKERS,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "first_date": str(prices.index[0].date()),
        "last_date": str(prices.index[-1].date()),
        "num_rows": len(prices),
        "file": prices_path,
        "sha256": _compute_sha256(prices_path),
    }
    hio.to_json(provenance_path, provenance)
    _LOG.info("Saved provenance to %s", provenance_path)


def load_data(
    *, prices_path: str = PRICES_PATH, provenance_path: str = PROVENANCE_PATH
) -> pd.DataFrame:
    """
    Load the cached prices, downloading them only if no cache exists.
    """
    if not os.path.exists(prices_path):
        _LOG.info("No cache at %s: downloading from Yahoo", prices_path)
        prices = align_and_clean_data(download_data())
        save_data(
            prices, prices_path=prices_path, provenance_path=provenance_path
        )
    provenance = hio.from_json(provenance_path)
    hdbg.dassert_eq(
        _compute_sha256(prices_path),
        provenance["sha256"],
        "Cache '%s' does not match its provenance record; delete it to re-download",
        prices_path,
    )
    prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)
    _LOG.info(
        "Loaded '%s' rows from '%s' (fetched on '%s')",
        len(prices),
        prices_path,
        provenance["fetch_date"],
    )
    return prices


def load_french_returns(
    *,
    url: str = FRENCH_URL,
    french_path: str = FRENCH_ZIP_PATH,
    provenance_path: str = FRENCH_PROVENANCE_PATH,
    date_format: str = "%Y%m%d",
) -> pd.DataFrame:
    """
    Load the cached backup Ken French returns, downloading them only if no cache exists.

    By default, load the 10-industry daily returns; pass `url`, the paths, and
    `date_format` to load another Ken French file (see `load_risk_free_rate()`).
    """
    if not os.path.exists(french_path):
        _LOG.info("No cache at %s; downloading from Web", french_path)
        download_french_data(
            url=url, french_path=french_path, provenance_path=provenance_path
        )
    provenance = hio.from_json(provenance_path)
    hdbg.dassert_eq(
        _compute_sha256(french_path),
        provenance["sha256"],
        "Cache '%s' does not match its provenance record; delete it to re-download",
        french_path,
    )
    returns = parse_french_returns(french_path, date_format=date_format)
    returns = returns[(returns.index >= START_DATE) & (returns.index < END_DATE)]
    _LOG.info(
        "Loaded '%s' rows from '%s' (fetched on '%s')",
        len(returns),
        french_path,
        provenance["fetch_date"],
    )
    return returns


def load_returns(data_source: str) -> pd.DataFrame:
    """
    Load the daily returns of a dataset from its checksummed cache.

    Downloads the data only when no cache exists (`load_data()`,
    `load_french_returns()`), then checks the returns with `check_returns()`.

    :param data_source:
        - "etf": the nine-ETF basket
        - "french": the Ken French 10 industry portfolios, the fallback
    :return: daily returns, one column per asset, indexed by date
    """
    hdbg.dassert_in(
        data_source,
        ["etf", "french"],
        "Source '%s' does not match recognized data source",
        data_source,
    )
    if data_source == "etf":
        df = compute_returns(load_data())
    elif data_source == "french":
        df = load_french_returns()
    check_returns(df)
    return df


def load_risk_free_rate(
    *, rf_path: str = RF_ZIP_PATH, provenance_path: str = RF_PROVENANCE_PATH
) -> pd.Series:
    """
    Load the monthly 1-month T-bill return used as the risk-free rate.
    """
    factors = load_french_returns(
        url=RF_URL,
        french_path=rf_path,
        provenance_path=provenance_path,
        date_format="%Y%m",
    )
    rf = factors["RF"]
    # A 1-month T-bill return above 1% per month (about 12% per year) has not
    # occurred since the early 1980s, so it signals a parsing error.
    check_returns(rf.to_frame(), max_abs_return=0.01)
    return rf


# #############################################################################
# Walk-forward folds
# #############################################################################


def get_test_years(
    index: pd.DatetimeIndex, *, num_train_years: int = NUM_TRAIN_YEARS
) -> List[int]:
    """
    Compute the test year of each walk-forward fold.
    """
    hdbg.dassert_isinstance(index, pd.DatetimeIndex)
    years = sorted(set(index.year))
    hdbg.dassert_lt(
        num_train_years,
        len(years),
        "Need more than '%s' calendar years of data to have a test year",
        num_train_years,
    )
    hdbg.dassert_eq(
        years,
        list(range(years[0], years[-1] + 1)),
        "Every calendar year between the first and last date must have data",
    )
    test_years = years[num_train_years:]
    return test_years


def split_fold(
    df: Union[pd.DataFrame, pd.Series],
    test_year: int,
    *,
    num_train_years: int = NUM_TRAIN_YEARS,
) -> Tuple[Union[pd.DataFrame, pd.Series], Union[pd.DataFrame, pd.Series]]:
    """
    Split date-indexed data into the training and test slices of one fold.
    """
    hdbg.dassert_isinstance(df.index, pd.DatetimeIndex)
    years = df.index.year
    is_train = (years >= test_year - num_train_years) & (years < test_year)
    train = df.loc[is_train]
    test = df.loc[years == test_year]
    hdbg.dassert_lt(0, len(train), "Fold '%s' has no training data", test_year)
    hdbg.dassert_lt(0, len(test), "Fold '%s' has no test data", test_year)
    hdbg.dassert_lt(
        train.index.max(),
        test.index.min(),
        "Training data must strictly precede test data",
    )
    return train, test


def generate_folds(
    returns: pd.DataFrame, *, num_train_years: int = NUM_TRAIN_YEARS
) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Yield the `(train_returns, test_returns)` pair of each walk-forward fold.
    """
    test_years = get_test_years(returns.index, num_train_years=num_train_years)
    for test_year in test_years:
        yield split_fold(returns, test_year, num_train_years=num_train_years)


def get_fold_table(
    returns: pd.DataFrame, *, num_train_years: int = NUM_TRAIN_YEARS
) -> pd.DataFrame:
    """
    Summarize the date boundaries of each walk-forward fold.
    """
    rows = []
    for train, test in generate_folds(returns, num_train_years=num_train_years):
        rows.append(
            {
                "test_year": test.index.min().year,
                "train_start": train.index.min().date(),
                "train_end": train.index.max().date(),
                "train_days": len(train),
                "test_start": test.index.min().date(),
                "test_end": test.index.max().date(),
                "test_days": len(test),
            }
        )
    table = pd.DataFrame(rows).set_index("test_year")
    return table


# #############################################################################
# Portfolio simulation
# #############################################################################


def check_weights(weights: np.ndarray, num_assets: int) -> None:
    """
    Check that weights are long-only and fully invested, with one per asset.
    """
    hdbg.dassert_eq(
        len(weights),
        num_assets,
        "Expected '%s' weights, one per asset, but got '%s'",
        num_assets,
        len(weights),
    )
    hdbg.dassert_lte(
        -WEIGHT_TOLERANCE,
        float(weights.min()),
        "Weights must be non-negative (long-only)",
    )
    hdbg.dassert_lte(
        abs(float(weights.sum()) - 1),
        WEIGHT_TOLERANCE,
        "Weights must sum to 1 (fully invested)",
    )


def compute_turnover(
    target_weights: np.ndarray, current_weights: np.ndarray
) -> float:
    """
    Compute the turnover of trading from the current weights to the target.

    The sum of the absolute weight changes: buying 10% of one asset and selling
    10% of another is a turnover of 0.2.

    :param target_weights: the weights after the trade
    :param current_weights: the weights before it, e.g., after drift
    :return: the turnover, from 0 (no trade) to 2 (selling every holding to buy
        other assets)
    """
    hdbg.dassert_eq(
        len(target_weights),
        len(current_weights),
        "Length '%s' of target_weights and length '%s' of current_weights are not equal",
        len(target_weights),
        len(current_weights),
    )
    return float(np.abs(target_weights - current_weights).sum())


def get_rebalance_days(rebal_freq: str, index: pd.DatetimeIndex) -> np.ndarray:
    """
    Mark the days on which a portfolio trades back to its target weights.

    The first day of `index` is a rebalance day, then the first day of each new
    month, quarter, or year; with "never", no day is.

    :param rebal_freq: "monthly", "quarterly", "annual", or "never"
    :param index: the trading days
    :return: one boolean per day, True on a rebalance day
    """
    hdbg.dassert_isinstance(
        index, pd.DatetimeIndex, "Index must be of type pd.DatetimeIndex"
    )
    freq_map = {"monthly": "M", "quarterly": "Q", "annual": "Y"}
    hdbg.dassert_in(
        rebal_freq,
        [*freq_map, "never"],
        "Rebalance frequency '%s' is not a possible frequency (only monthly, quarterly, annual, or never)",
        rebal_freq,
    )
    if rebal_freq == "never":
        return np.zeros(len(index), dtype=bool)
    periods = index.to_period(freq_map[rebal_freq])
    return np.r_[True, periods[1:] != periods[:-1]]


def simulate_portfolio(
    returns: pd.DataFrame,
    target_weights: np.ndarray,
    *,
    rebal_freq: str = "monthly",
    cost_bps: float = 10.0,
    initial_weights: Optional[np.ndarray] = None,
) -> Tuple[pd.Series, pd.Series, np.ndarray]:
    """
    Simulate a portfolio day by day, with drift, rebalancing, and costs.

    On each rebalance day of `get_rebalance_days()`, the holdings trade back to
    `target_weights` and pay `cost_bps` per unit of turnover; every day, they
    earn the day's returns and drift.

    :param initial_weights: the holdings on the first day, e.g., the end
        weights of the previous test year; by default, `target_weights`
    :return:
        - `net`: the daily net returns, after costs
        - `turnover`: the turnover of each day, 0 outside rebalance days
        - `w`: the drifted weights after the last day
    """
    target_weights = np.asarray(target_weights)
    if initial_weights is None:
        initial_weights = target_weights.copy()
    else:
        initial_weights = np.asarray(initial_weights)

    check_weights(target_weights, returns.shape[1])
    check_weights(initial_weights, returns.shape[1])

    rebalance_days = get_rebalance_days(rebal_freq, returns.index)

    r = returns.to_numpy()
    w = initial_weights.copy()

    net = []
    turnover = []

    for t in range(len(r)):
        if rebalance_days[t]:
            turnover.append(compute_turnover(target_weights, w))
            w = target_weights.copy()
        else:
            turnover.append(0.0)
        gross = w @ r[t]
        net.append(gross - cost_bps / 10000 * turnover[-1])
        w = w * (1 + r[t]) / (1 + gross)

    net = pd.Series(net, index=returns.index)
    turnover = pd.Series(turnover, index=returns.index)
    return net, turnover, w


def annualized_return(returns: pd.Series) -> float:
    """
    Annualize the mean daily return: the mean times 252 trading days.

    :param returns: daily returns, as a Series, or a DataFrame with one column
        per asset
    :return: the yearly return, one per column for a DataFrame
    """
    return returns.mean() * TRADING_DAYS_PER_YEAR


def annualized_volatility(returns: pd.Series) -> float:
    """
    Annualize the standard deviation of daily returns: times sqrt(252).

    :param returns: daily returns
    :return: the yearly volatility, from the sample standard deviation
    """
    return returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def equal_weights(num_assets: int) -> np.ndarray:
    """
    Give every asset the same weight.

    :param num_assets: the number of assets
    :return: `num_assets` weights of 1 / `num_assets` each
    """
    return np.asarray([1 / num_assets for _ in range(num_assets)])


def min_variance_weights(
    train_returns: pd.DataFrame,
    *,
    max_weight: float = 1.0,
    min_return: Optional[float] = None,
) -> np.ndarray:
    """
    Find the long-only weights with the lowest volatility on a training window.

    Minimizes `w' Sigma w` with the SLSQP solver of `scipy`, starting from
    equal weights, where `Sigma` is the yearly covariance of `train_returns`.
    The weights sum to 1, and each lies between 0 and `max_weight`. The
    default leaves the weights uncapped, as for the minimum-variance baseline.

    :param train_returns: daily returns of the training window
    :param max_weight: the largest weight allowed, e.g., 0.40 for a capped
        variant
    :param min_return: if given, the lowest yearly return allowed, to trace the
        efficient frontier with `get_efficient_frontier()`
    :return: one weight per asset
    """
    n = train_returns.shape[1]
    cov = train_returns.cov().to_numpy() * TRADING_DAYS_PER_YEAR
    hdbg.dassert_lte(
        1,
        max_weight * n,
        "No valid portfolio of '%s' assets of maximum weight '%s' exists; weights must sum to 1",
        n,
        max_weight,
    )
    annual_returns = annualized_return(train_returns)
    constraints = [
        {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}
    ]
    if min_return is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: w @ annual_returns - min_return,
                "jac": lambda w: annual_returns,
            }
        )
    result = spo.minimize(
        fun=lambda w: w @ cov @ w,
        jac=lambda w: 2 * cov @ w,
        x0=equal_weights(n),
        method="SLSQP",
        bounds=[(0, max_weight)] * n,
        constraints=constraints,
        options={"ftol": 1e-12},
    )
    hdbg.dassert(result.success, "Optimizer failed: '%s'", result.message)

    check_weights(result.x, n)

    return result.x


def closed_form_min_variance_weights(train_returns: pd.DataFrame) -> np.ndarray:
    """
    Compute the unconstrained minimum-variance weights, proportional to Sigma^-1 1.

    The weights sum to 1 but can be negative, i.e., short positions.
    """
    cov = train_returns.cov().to_numpy() * TRADING_DAYS_PER_YEAR
    inv_ones = np.linalg.solve(cov, np.ones(train_returns.shape[1]))
    return inv_ones / inv_ones.sum()


def clip_and_renormalize(weights: np.ndarray) -> np.ndarray:
    """
    Set negative weights to 0 and rescale the others to sum to 1.

    This is the naive way to make weights long-only; it is not the long-only
    minimum-variance portfolio of `min_variance_weights()`.
    """
    clipped = np.clip(weights, 0, None)
    hdbg.dassert_lt(0, clipped.sum(), "At least one weight must be positive")
    return clipped / clipped.sum()


def annualized_risk_free_rate(rf_monthly: pd.Series) -> float:
    """
    Annualize monthly T-bill returns: their mean times 12.

    :param rf_monthly: monthly 1-month T-bill returns, e.g., of a training
        window or a test year
    :return: the yearly risk-free rate
    """
    hdbg.dassert_lt(0, len(rf_monthly), "Zero risk-free monthly rates provided")
    return rf_monthly.mean() * MONTHS_PER_YEAR


def sharpe_ratio(returns: pd.Series, rf_annual: float) -> float:
    """
    Compute the yearly return above the T-bill rate per unit of volatility.

    :param returns: daily returns, e.g., the net returns of
        `simulate_portfolio()`
    :param rf_annual: the yearly risk-free rate of the same period, from
        `annualized_risk_free_rate()`
    :return: the Sharpe ratio
    """
    m = annualized_return(returns)
    v = annualized_volatility(returns)

    hdbg.dassert_lt(
        0, v, "Volatility computed as '%s'; must be greater than 0", v
    )
    return (m - rf_annual) / v


def cvar(returns: pd.Series, *, alpha: float = 0.95) -> float:
    """
    Compute the average loss on the worst `1 - alpha` of the days.

    E.g., with `alpha = 0.95`, the mean of the returns at or below their 5%
    quantile, with the sign flipped: 0.02 means that the worst 5% of the days
    lost 2% on average. It stays daily: unlike the volatility, it has no rule
    that scales it to a year.

    :return: the conditional value at risk (CVaR), > 0 when the worst days
        lose money
    """
    hdbg.dassert_lt(0, len(returns), "No returns provided")
    hdbg.dassert_lt(0.0, alpha)
    hdbg.dassert_lt(alpha, 1.0)
    cutoff = np.quantile(returns, 1 - alpha)
    return float(-returns[returns <= cutoff].mean())


def cvar_ratio(returns: pd.Series, rf_annual: float) -> float:
    """
    Compute the Sharpe ratio with the daily CVaR in place of the volatility.

    The yearly return above the T-bill rate, per unit of `cvar()`. Scaling the
    CVaR by a constant, e.g., to other units, would scale every score alike,
    so it would not change which portfolio scores highest.
    """
    risk = cvar(returns)
    hdbg.dassert_lt(
        0, risk, "CVaR computed as '%s'; must be greater than 0", risk
    )
    return (annualized_return(returns) - rf_annual) / risk


def calmar_ratio(returns: pd.Series, rf_annual: float) -> float:
    """
    Compute the Sharpe ratio with the drawdown depth in place of the volatility.

    The yearly return above the T-bill rate, per unit of the depth of
    `max_drawdown()`: a single event per window, the worst fall below a peak,
    so a noisy denominator.
    """
    depth = -max_drawdown(returns)
    hdbg.dassert_lt(
        0, depth, "Drawdown depth is '%s'; must be greater than 0", depth
    )
    return (annualized_return(returns) - rf_annual) / depth


def get_baseline_table(
    returns: pd.DataFrame,
    rf_monthly: pd.Series,
    *,
    rebal_freq: str = "monthly",
    cost_bps: float = 10.0,
    num_train_years: int = NUM_TRAIN_YEARS,
) -> pd.DataFrame:
    """
    Score the equal-weight and minimum-variance baselines on every test year.

    In each fold, both take their weights from the training window, then trade
    through the test year at `rebal_freq` and `cost_bps`. Each test year starts
    from the holdings of the year before; the first, from the target weights.

    :param returns: daily returns of all the years
    :param rf_monthly: monthly T-bill returns, for the rate of each test year
    :return: one row per test year: the yearly T-bill rate `rf`, and the Sharpe
        ratio and summed turnover of each baseline, `ew_sharpe`,
        `ew_turnover`, `mv_sharpe`, and `mv_turnover`
    """
    baselines = {
        "ew": lambda train: equal_weights(train.shape[1]),
        "mv": min_variance_weights,
    }
    end_weights = {name: None for name in baselines}
    rows = []

    for test_year in get_test_years(
        returns.index, num_train_years=num_train_years
    ):
        train, test = split_fold(
            returns, test_year, num_train_years=num_train_years
        )
        _, rf_test = split_fold(
            rf_monthly, test_year, num_train_years=num_train_years
        )
        rf = annualized_risk_free_rate(rf_test)
        row = {"test_year": test_year, "rf": rf}
        for name, get_weights in baselines.items():
            weights = get_weights(train)
            net, turnover, end_weights[name] = simulate_portfolio(
                test,
                weights,
                rebal_freq=rebal_freq,
                cost_bps=cost_bps,
                initial_weights=end_weights[name],
            )
            row[f"{name}_sharpe"] = sharpe_ratio(net, rf)
            row[f"{name}_turnover"] = turnover.sum()
        rows.append(row)
    return pd.DataFrame(rows).set_index("test_year")


# #############################################################################
# Search space and objectives
# #############################################################################


def to_weights(x: np.ndarray) -> np.ndarray:
    """
    Map any real vector to long-only weights that sum to 1 (softmax).
    """
    x = x.astype(np.float64)
    hdbg.dassert(
        np.isfinite(x).all(),
        "elements '%s' are non-finite; all elements must be finite",
        np.where(~np.isfinite(x))[0],
    )
    x = x - x.max()
    x = np.exp(x)
    return x / x.sum()


def portfolio_losses(
    weights: np.ndarray,
    rebal_freq: str,
    train_returns: pd.DataFrame,
    cost_bps: float,
    *,
    objective: str = "volatility",
) -> List[float]:
    """
    Compute the losses of a portfolio, e.g., [volatility, -net_return].

    :param objective: a key of `OBJECTIVE_COLUMNS`, which names the losses in
        order; "cvar" replaces the volatility with the `cvar()` of the net
        daily returns, which include the drift and the costs; "drawdown" adds
        the depth of their `max_drawdown()`, >= 0, as a third loss
    """
    hdbg.dassert_in(objective, OBJECTIVE_COLUMNS)
    net, _, _ = simulate_portfolio(
        train_returns, weights, rebal_freq=rebal_freq, cost_bps=cost_bps
    )
    net_annual = annualized_return(net)
    if objective == "cvar":
        risk = cvar(net)
    else:
        sigma = train_returns.cov() * TRADING_DAYS_PER_YEAR
        var = weights @ sigma @ weights
        risk = np.sqrt(var)
    losses = [float(risk), -float(net_annual)]
    if objective == "drawdown":
        losses.append(-max_drawdown(net))
    return losses


def cap_constraint(value: dict) -> float:
    """
    Return the room left under the weight cap; >= 0 means allowed.
    """
    w = to_weights(value["weights"])
    return MAX_WEIGHT - w.max()


def make_parametrization(num_assets: int, seed: int) -> ng.p.Dict:
    """
    Build the seeded search space over weights and rebalancing, with the cap.
    """
    param = ng.p.Dict(
        weights=ng.p.Array(shape=(num_assets,)),
        rebal=ng.p.Choice(["monthly", "quarterly", "annual"]),
    )
    param.register_cheap_constraint(cap_constraint)
    param.random_state.seed(seed)
    return param


def _to_row(
    value: dict,
    losses: List[float],
    tickers: List[str],
    *,
    objective: str = "volatility",
) -> dict:
    """
    Turn candidate into a table row, flipping the signs of `NEGATED_COLUMNS`.

    :param objective: the key of `OBJECTIVE_COLUMNS` that names the losses
    """
    columns = OBJECTIVE_COLUMNS[objective]
    hdbg.dassert_eq(len(losses), len(columns))
    row = {
        column: -float(loss) if column in NEGATED_COLUMNS else float(loss)
        for column, loss in zip(columns, losses)
    }
    row["rebal"] = value["rebal"]
    weights = to_weights(value["weights"])
    row.update(zip(tickers, weights.tolist()))
    return row


def run_optimizer(
    name: str,
    train_returns: pd.DataFrame,
    budget: int,
    cost_bps: float,
    seed: int,
    *,
    objective: str = "volatility",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return every evaluated candidate and the Pareto front.

    Both have one portfolio per row, with the loss columns of `objective` in
    `OBJECTIVE_COLUMNS`, e.g., `volatility` and `net_return`, then `rebal`,
    and one weight per asset.

    :param objective: a key of `OBJECTIVE_COLUMNS`; it also picks the
        reference point in `OBJECTIVE_REFERENCES`
    """
    tickers = list(train_returns.columns)
    param = make_parametrization(len(tickers), seed)
    opt = ng.optimizers.registry[name](parametrization=param, budget=budget)
    opt.tell(ng.p.MultiobjectiveReference(), OBJECTIVE_REFERENCES[objective])
    history = []
    for _ in range(budget):
        cand = opt.ask()
        weights = to_weights(cand.value["weights"])
        losses = portfolio_losses(
            weights,
            cand.value["rebal"],
            train_returns,
            cost_bps,
            objective=objective,
        )
        opt.tell(cand, losses)
        history.append(_to_row(cand.value, losses, tickers, objective=objective))
    front = [
        _to_row(c.value, c.losses, tickers, objective=objective)
        for c in opt.pareto_front()
    ]
    risk = OBJECTIVE_COLUMNS[objective][0]
    front = pd.DataFrame(front).sort_values(risk, ignore_index=True)
    return pd.DataFrame(history), front


def hypervolume_2d(
    front: pd.DataFrame, reference: List[float], *, risk: str = "volatility"
) -> float:
    """
    Compute the area between a front and the worst corner.

    :param risk: the column of the risk loss, e.g., "cvar"
    """
    front = front.sort_values(risk)
    widths = np.diff(front[risk].to_numpy(), append=reference[0])
    best_returns = np.maximum.accumulate(front["net_return"].to_numpy())
    heights = best_returns + reference[1]
    return float(np.sum(widths * heights))


def hypervolume(front: pd.DataFrame, objective: str) -> float:
    """
    Compute the volume a front dominates, up to its objective's reference point.

    Works for any number of losses with Nevergrad's `HypervolumeIndicator`; for
    two losses it equals `hypervolume_2d()`. Points beyond the reference point
    in any loss dominate nothing inside it, so they are left out.

    :param objective: a key of `OBJECTIVE_COLUMNS`, which names the loss
        columns of `front`
    """
    columns = OBJECTIVE_COLUMNS[objective]
    signs = np.array(
        [-1.0 if column in NEGATED_COLUMNS else 1.0 for column in columns]
    )
    losses = front[columns].to_numpy(dtype=float) * signs
    reference = np.asarray(OBJECTIVE_REFERENCES[objective], dtype=float)
    inside = losses[(losses < reference).all(axis=1)]
    volume = 0.0
    if len(inside) > 0:
        volume = float(ngmo.HypervolumeIndicator(reference).compute(inside))
    return volume


# #############################################################################
# Cached optimizer runs
# #############################################################################


def _get_front_paths(
    name: str,
    train_returns: pd.DataFrame,
    budget: int,
    cost_bps: float,
    seed: int,
    cache_dir: str,
    *,
    objective: str = "volatility",
) -> List[str]:
    """
    Return the cache paths of a run's history and front tables.

    The file names hold every input, including a hash of the returns, so other
    data is never served from this cache. Other objectives than "volatility"
    add their name and reference point, which leaves the names of the
    volatility runs, and so their cache, unchanged.
    """
    fingerprint = (
        pd.util.hash_pandas_object(train_returns).to_numpy().tobytes()
        + str(
            (list(train_returns.columns), MAX_WEIGHT, REFERENCE_LOSSES)
        ).encode()
    )
    tag = ""
    if objective != "volatility":
        fingerprint += str((objective, OBJECTIVE_REFERENCES[objective])).encode()
        tag = f"_{objective}"
    data_hash = hashlib.sha256(fingerprint).hexdigest()[:12]
    prefix = (
        f"{name}{tag}_budget{budget}_cost{cost_bps:g}_seed{seed}_{data_hash}"
    )
    paths = [
        os.path.join(cache_dir, f"{prefix}_{part}.csv")
        for part in ("history", "front")
    ]
    return paths


def load_or_run_fronts(
    name: str,
    train_returns: pd.DataFrame,
    budget: int,
    cost_bps: float,
    seed: int,
    *,
    objective: str = "volatility",
    cache_dir: str = FRONTS_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the cached tables of `run_optimizer()`, computing them if missing.

    The file names hold every input, including a hash of the returns, so other
    data is never served from this cache. Delete `cache_dir` after changing the
    optimizer's code.

    :param objective: a key of `OBJECTIVE_COLUMNS`
    """
    paths = _get_front_paths(
        name,
        train_returns,
        budget,
        cost_bps,
        seed,
        cache_dir,
        objective=objective,
    )
    if not all(os.path.exists(path) for path in paths):
        _LOG.info("No cached run '%s': running it", paths[1])
        tables = run_optimizer(
            name, train_returns, budget, cost_bps, seed, objective=objective
        )
        hio.create_dir(cache_dir, incremental=True)
        for table, path in zip(tables, paths):
            # Rename once written, so an interrupted run leaves no partial file.
            table.to_csv(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
    history, front = [
        pd.read_csv(path, float_precision="round_trip") for path in paths
    ]
    return history, front


def run_all_folds(
    returns: pd.DataFrame,
    *,
    run_plan: List[Tuple[str, int]] = RUN_PLAN,
    cost_bps: float = 10.0,
    seed: int = 0,
    cache_dir: str = FRONTS_DIR,
) -> pd.DataFrame:
    """
    Run, or load, every (optimizer, budget) pair on every training window.

    :return: one row per test year and pair, with the front's size and
        hypervolume, and the largest weight of any candidate tried
    """
    rows = []
    for test_year in get_test_years(returns.index):
        train, _ = split_fold(returns, test_year)
        for name, budget in run_plan:
            history, front = load_or_run_fronts(
                name, train, budget, cost_bps, seed, cache_dir=cache_dir
            )
            rows.append(
                {
                    "test_year": test_year,
                    "optimizer": name,
                    "budget": budget,
                    "front_size": len(front),
                    "hypervolume": hypervolume_2d(front, REFERENCE_LOSSES),
                    "max_weight": history[list(train.columns)].to_numpy().max(),
                }
            )
    return pd.DataFrame(rows)


def _run_fronts_job(
    job: Tuple[str, pd.DataFrame, int, float, int, str, str],
) -> None:
    """
    Compute and cache one run of `fill_fronts_cache()`.
    """
    name, train_returns, budget, cost_bps, seed, objective, cache_dir = job
    load_or_run_fronts(
        name,
        train_returns,
        budget,
        cost_bps,
        seed,
        objective=objective,
        cache_dir=cache_dir,
    )


def fill_fronts_cache(
    returns: pd.DataFrame,
    names: List[str],
    seeds: List[int],
    costs: List[float],
    *,
    budget: int = MAIN_BUDGET,
    num_train_years: int = NUM_TRAIN_YEARS,
    num_workers: int = 10,
    objective: str = "volatility",
    cache_dir: str = FRONTS_DIR,
) -> int:
    """
    Run the missing runs of `load_or_run_fronts()` in parallel processes.

    One run per optimizer, seed, cost, and training window. Each run is seeded
    on its own and writes its own files, so the cache is the same as from
    serial calls, which then load it.

    :param num_workers: processes to run in; 1 runs in this process
    :param objective: a key of `OBJECTIVE_COLUMNS`, the same for every run
    :return: the number of runs that were missing, now computed
    """
    hdbg.dassert_lte(1, num_workers)
    trains = [
        split_fold(returns, test_year, num_train_years=num_train_years)[0]
        for test_year in get_test_years(
            returns.index, num_train_years=num_train_years
        )
    ]
    jobs = []
    for name in names:
        for seed in seeds:
            for cost_bps in costs:
                for train in trains:
                    paths = _get_front_paths(
                        name,
                        train,
                        budget,
                        cost_bps,
                        seed,
                        cache_dir,
                        objective=objective,
                    )
                    if not all(os.path.exists(path) for path in paths):
                        jobs.append(
                            (
                                name,
                                train,
                                budget,
                                cost_bps,
                                seed,
                                objective,
                                cache_dir,
                            )
                        )
    if jobs:
        _LOG.info(
            "Running %s missing runs on %s workers", len(jobs), num_workers
        )
    if num_workers == 1:
        for job in jobs:
            _run_fronts_job(job)
    elif jobs:
        # Create the dir once here: workers racing to create it log errors.
        hio.create_dir(cache_dir, incremental=True)
        # Start fresh processes: forking a notebook kernel, which runs
        # threads, can deadlock.
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=num_workers, mp_context=context
        ) as pool:
            # Exhaust the results, so a failed run raises here.
            list(pool.map(_run_fronts_job, jobs))
    return len(jobs)


# #############################################################################
# Efficient frontier
# #############################################################################


def max_return_weights(mean_returns: pd.Series, max_weight: float) -> np.ndarray:
    """
    Put as much weight as allowed on the highest-return assets.
    """
    sorted_returns = mean_returns.sort_values(ascending=False)
    remaining_weight = 1.0
    weights = {}
    for ticker in sorted_returns.index:
        weights[ticker] = min(max_weight, remaining_weight)
        remaining_weight -= weights[ticker]
    weights = np.array([weights[t] for t in mean_returns.index])
    check_weights(weights, len(weights))
    return weights


def get_efficient_frontier(
    train_returns: pd.DataFrame,
    *,
    num_points: int = 101,
    max_weight: float = MAX_WEIGHT,
) -> pd.DataFrame:
    """
    Trace the lowest-volatility portfolios for evenly spaced target returns.

    The curve ignores trading costs and rebalancing, and is sorted by volatility.
    """
    annual_returns = annualized_return(train_returns)
    cov = train_returns.cov().to_numpy() * TRADING_DAYS_PER_YEAR

    targets = np.linspace(
        min_variance_weights(train_returns, max_weight=max_weight)
        @ annual_returns,
        max_return_weights(annual_returns, max_weight) @ annual_returns,
        num=num_points,
    )

    rows = []
    for target in targets:
        w = min_variance_weights(
            train_returns, max_weight=max_weight, min_return=target
        )
        row = {
            "volatility": np.sqrt(w @ cov @ w),
            "gross_return": w @ annual_returns,
        }
        row.update(zip(train_returns.columns, w.tolist()))
        rows.append(row)

    return pd.DataFrame(rows)


def get_frontier_gap(
    front: pd.DataFrame, frontier: pd.DataFrame, train_returns: pd.DataFrame
) -> pd.Series:
    """
    Measure how much more return was possible at each portfolio's volatility.

    Both sides ignore trading costs and drift, so the gap measures only how far
    the search stopped from the best possible portfolio.
    """
    gross_returns = front[train_returns.columns] @ annualized_return(
        train_returns
    )
    best_returns = np.interp(
        front["volatility"], frontier["volatility"], frontier["gross_return"]
    )
    return best_returns - gross_returns


# #############################################################################
# Out-of-sample evaluation
# #############################################################################


def get_train_sharpes(
    front: pd.DataFrame,
    train_returns: pd.DataFrame,
    rf_train: float,
    *,
    cost_bps: float = 10.0,
    ratio: Callable[[pd.Series, float], float] = sharpe_ratio,
) -> pd.Series:
    """
    Training Sharpe of each front point, indexed like `front`.

    :param ratio: the score of a point, from its net training returns and the
        T-bill rate, e.g., `cvar_ratio()` for the CVaR bonus
    :return: the scores, named `train_sharpe`, or after any other `ratio`,
        e.g., `train_cvar_ratio`
    """
    tickers = list(train_returns.columns)
    sharpes = []
    for _, row in front.iterrows():
        weights = row[tickers].to_numpy(dtype=float)
        net, _, _ = simulate_portfolio(
            train_returns, weights, rebal_freq=row["rebal"], cost_bps=cost_bps
        )
        sharpes.append(ratio(net, rf_train))
    name = "train_sharpe" if ratio is sharpe_ratio else f"train_{ratio.__name__}"
    return pd.Series(sharpes, index=front.index, name=name)


def select_max_sharpe(
    front: pd.DataFrame,
    train_returns: pd.DataFrame,
    rf_train: float,
    *,
    cost_bps: float = 10.0,
    ratio: Callable[[pd.Series, float], float] = sharpe_ratio,
) -> pd.Series:
    """
    Select the front point to hold in the test year: the M5 selection rule.

    Each point is scored by its training Sharpe: `sharpe_ratio()` of the net
    returns that `simulate_portfolio()` gives on the training window, at the
    point's own rebalancing frequency and cost, with the training window's
    average T-bill rate. The highest score wins; a tie goes to the first point.

    :param ratio: the score in place of `sharpe_ratio()`, as in
        `get_train_sharpes()`, which also names the score's entry
    """
    sharpes = get_train_sharpes(
        front, train_returns, rf_train, cost_bps=cost_bps, ratio=ratio
    )
    best_point = sharpes.idxmax()
    best = front.loc[best_point].copy()
    best[sharpes.name] = sharpes.loc[best_point]
    return best


def make_front_selector(
    name: str,
    budget: int,
    cost_bps: float,
    seed: int,
    *,
    objective: str = "volatility",
    ratio: Callable[[pd.Series, float], float] = sharpe_ratio,
    cache_dir: str = FRONTS_DIR,
) -> Callable[[pd.DataFrame, float], pd.Series]:
    """
    Build a `select` for `get_walk_forward_returns()` from cached fronts.

    On each training window it loads, or runs, the optimizer's front and
    applies `select_max_sharpe()` at the same cost.

    :param objective: the front's objective, a key of `OBJECTIVE_COLUMNS`
    :param ratio: the score of `select_max_sharpe()`
    """

    def select(train_returns: pd.DataFrame, rf_train: float) -> pd.Series:
        _, front = load_or_run_fronts(
            name,
            train_returns,
            budget,
            cost_bps,
            seed,
            objective=objective,
            cache_dir=cache_dir,
        )
        return select_max_sharpe(
            front, train_returns, rf_train, cost_bps=cost_bps, ratio=ratio
        )

    return select


def get_walk_forward_returns(
    returns: pd.DataFrame,
    rf_monthly: pd.Series,
    select: Callable[[pd.DataFrame, float], pd.Series],
    *,
    cost_bps: float = 10.0,
    num_train_years: int = NUM_TRAIN_YEARS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold each fold's pick through its test year, chained across the folds.

    Each test year starts from the previous test year's drifted holdings, so
    the trade into the new pick is charged; the first test year starts at its
    target. `select` sees only the training slice and the training T-bill rate.

    :return:
        - `daily`: the daily `net` return and `turnover` of all the test years
        - `folds`: one row per test year, the pick of `select`
    """
    tickers = list(returns.columns)
    end_weights = None
    daily_parts = []
    picks = []
    for test_year in get_test_years(
        returns.index, num_train_years=num_train_years
    ):
        train, test = split_fold(
            returns, test_year, num_train_years=num_train_years
        )
        rf_train_monthly, _ = split_fold(
            rf_monthly, test_year, num_train_years=num_train_years
        )
        rf_train = annualized_risk_free_rate(rf_train_monthly)
        pick = select(train, rf_train)
        weights = pick[tickers].to_numpy(dtype=float)
        # Start from last year's test holdings, not from the new target.
        net, turnover, end_weights = simulate_portfolio(
            test,
            weights,
            rebal_freq=pick["rebal"],
            cost_bps=cost_bps,
            initial_weights=end_weights,
        )
        daily_parts.append(pd.DataFrame({"net": net, "turnover": turnover}))
        picks.append(pick.rename(test_year))
    daily = pd.concat(daily_parts)
    folds = pd.DataFrame(picks)
    folds.index.name = "test_year"
    return daily, folds


# #############################################################################
# Out-of-sample metrics
# #############################################################################


def cumulative_return(net: pd.Series) -> float:
    """
    Compounded return of daily net returns over the whole series.
    """
    hdbg.dassert_lt(0, len(net), "No returns provided")
    return float((1 + net).prod() - 1)


def drawdown(net: pd.Series) -> pd.Series:
    """
    Compute the fall of compounded wealth below its running peak on each day, <= 0.
    """
    hdbg.dassert_lt(0, len(net), "No returns provided")
    wealth = (1 + net).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1


def max_drawdown(net: pd.Series) -> float:
    """
    Return maximum drawdown for a given Series of returns.
    """
    hdbg.dassert_lt(0, len(net), "No returns provided")
    d = drawdown(net)
    return float(d.min())


def compound_annual_growth_rate(net: pd.Series) -> float:
    """
    Compute the steady yearly return that compounds to the same final wealth.

    The series spans `len(net) / TRADING_DAYS_PER_YEAR` years, e.g., 3,772
    days are 14.97 years. Swings pull it below the mean of the yearly returns,
    since a loss needs a larger gain to recover.
    """
    total = cumulative_return(net)
    num_years = len(net) / TRADING_DAYS_PER_YEAR
    return float((1 + total) ** (1 / num_years) - 1)


def get_baseline_selectors(
    *, rebal_freq: str = "monthly"
) -> Dict[str, Callable[[pd.DataFrame, float], pd.Series]]:
    """
    Build the `select` of each baseline for `get_walk_forward_returns()`.

    Equal weight and long-only minimum variance are fitted on the training
    slice only, as in `get_baseline_table()`; the T-bill rate is unused.
    """

    def make_select(
        get_weights: Callable[[pd.DataFrame], np.ndarray],
    ) -> Callable[[pd.DataFrame, float], pd.Series]:
        def select(train_returns: pd.DataFrame, rf_train: float) -> pd.Series:
            _ = rf_train
            pick = pd.Series(
                get_weights(train_returns), index=train_returns.columns
            ).astype(object)
            pick["rebal"] = rebal_freq
            return pick

        return select

    selectors = {
        "equal_weight": make_select(lambda train: equal_weights(train.shape[1])),
        "min_variance": make_select(min_variance_weights),
    }
    return selectors


def get_passive_selectors() -> Dict[
    str, Callable[[pd.DataFrame, float], pd.Series]
]:
    """
    Build the `select` of each passive benchmark for `get_walk_forward_returns()`.

    Each buys its weights on the first test day and never trades again: with
    "never" rebalancing, every chained test year starts from the drifted
    holdings of the year before. Neither looks at the training slice.
    - `spy_buy_hold`: 100% SPY
    - `60_40_buy_hold`: 60% SPY and 40% IEF, the classic stock and bond mix
    """

    def make_select(
        weights: Dict[str, float],
    ) -> Callable[[pd.DataFrame, float], pd.Series]:
        def select(train_returns: pd.DataFrame, rf_train: float) -> pd.Series:
            _ = rf_train
            hdbg.dassert_is_subset(
                weights, train_returns.columns, "Benchmark tickers missing"
            )
            pick = pd.Series(0.0, index=train_returns.columns).astype(object)
            for ticker, weight in weights.items():
                pick[ticker] = weight
            pick["rebal"] = "never"
            return pick

        return select

    selectors = {
        "spy_buy_hold": make_select({"SPY": 1.0}),
        "60_40_buy_hold": make_select({"SPY": 0.6, "IEF": 0.4}),
    }
    return selectors


# The metrics of `evaluate_out_of_sample()`, in display order.
OOS_METRICS = [
    "cum_return",
    "sharpe",
    "max_drawdown",
    "turnover",
    "train_sharpe",
    "train_turnover",
]


def evaluate_out_of_sample(
    returns: pd.DataFrame,
    rf_monthly: pd.Series,
    selectors: Dict[str, Callable[[pd.DataFrame, float], pd.Series]],
    *,
    cost_bps: float = 10.0,
    num_train_years: int = NUM_TRAIN_YEARS,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Score each strategy on every test year, next to its training estimate.

    :param selectors: strategy name -> `select` of `get_walk_forward_returns()`
    :return:
        - `metrics`: one row per test year, with the columns
          `(metric, strategy)`:
            - `cum_return`, `sharpe` (with the test year's T-bill rate),
              `max_drawdown`, and `turnover`: the chained test year
            - `train_sharpe` and `train_turnover` (per year): the same pick on
              its training slice, starting at its target, as the optimizer
              scored it
        - `daily`: strategy name -> the `daily` of `get_walk_forward_returns()`
    """
    tickers = list(returns.columns)
    rows = []
    daily_by_name = {}
    for name, select in selectors.items():
        daily, folds = get_walk_forward_returns(
            returns,
            rf_monthly,
            select,
            cost_bps=cost_bps,
            num_train_years=num_train_years,
        )
        daily_by_name[name] = daily
        for test_year, pick in folds.iterrows():
            train, _ = split_fold(
                returns, test_year, num_train_years=num_train_years
            )
            rf_train, rf_test = [
                annualized_risk_free_rate(rf)
                for rf in split_fold(
                    rf_monthly, test_year, num_train_years=num_train_years
                )
            ]
            test_days = daily.loc[daily.index.year == test_year]
            train_net, train_turnover, _ = simulate_portfolio(
                train,
                pick[tickers].to_numpy(dtype=float),
                rebal_freq=pick["rebal"],
                cost_bps=cost_bps,
            )
            rows.append(
                {
                    "test_year": test_year,
                    "strategy": name,
                    "cum_return": cumulative_return(test_days["net"]),
                    "sharpe": sharpe_ratio(test_days["net"], rf_test),
                    "max_drawdown": max_drawdown(test_days["net"]),
                    "turnover": test_days["turnover"].sum(),
                    "train_sharpe": sharpe_ratio(train_net, rf_train),
                    "train_turnover": train_turnover.sum()
                    / (len(train) / TRADING_DAYS_PER_YEAR),
                }
            )
    metrics = (
        pd.DataFrame(rows)
        .set_index(["test_year", "strategy"])
        .unstack("strategy")
        .reindex(
            columns=pd.MultiIndex.from_product(
                [OOS_METRICS, list(selectors)], names=["metric", "strategy"]
            )
        )
    )
    return metrics, daily_by_name


# #############################################################################
# Robustness sweep
# #############################################################################


def run_robustness_sweep(
    returns: pd.DataFrame,
    rf_monthly: pd.Series,
    seeds: List[int],
    costs: List[float],
    *,
    names: Tuple[str, ...] = ("NGOpt", "RandomSearch"),
    budget: int = MAIN_BUDGET,
    num_train_years: int = NUM_TRAIN_YEARS,
    cache_dir: str = FRONTS_DIR,
) -> pd.DataFrame:
    """
    Repeat the out-of-sample evaluation for every seed and cost level.

    Only the seed and the cost change; the data, folds, budget, and selection
    rule stay the same. Each optimizer searches and selects at the cost that
    its test years pay. The baselines have no seed, so they run once per cost.
    Fill the cache with `fill_fronts_cache()` first, or each missing run is
    computed here, one at a time.

    :param names: optimizers, each picked with `make_front_selector()`
    :return: one row per cost, seed, strategy, and test year, with the
        columns `cost_bps`, `seed` (<NA> for the baselines), `strategy`,
        `test_year`, and `OOS_METRICS`
    """
    parts = []
    for cost_bps in costs:
        runs = [(pd.NA, get_baseline_selectors())]
        for seed in seeds:
            selectors = {
                name: make_front_selector(
                    name, budget, cost_bps, seed, cache_dir=cache_dir
                )
                for name in names
            }
            runs.append((seed, selectors))
        for seed, selectors in runs:
            # The same cost as the selectors: the test years pay it too.
            metrics, _ = evaluate_out_of_sample(
                returns,
                rf_monthly,
                selectors,
                cost_bps=cost_bps,
                num_train_years=num_train_years,
            )
            # One row per strategy and test year, in the order of `selectors`.
            part = pd.concat(
                {
                    name: metrics.xs(name, axis=1, level="strategy")
                    for name in selectors
                },
                names=["strategy"],
            ).reset_index()
            part.insert(0, "seed", seed)
            part.insert(0, "cost_bps", cost_bps)
            parts.append(part)
    sweep = pd.concat(parts, ignore_index=True)
    sweep["seed"] = sweep["seed"].astype("Int64")
    sweep.columns.name = None
    return sweep


# #############################################################################
# Weight sensitivity
# #############################################################################


def perturb_weight(weights: np.ndarray, asset: int, delta: float) -> np.ndarray:
    """
    Add `delta` to one weight, floor it at 0, and rescale all weights to sum to 1.
    """
    weights = weights.copy()
    weights[asset] = max(weights[asset] + delta, 0.0)
    weights = weights / weights.sum()
    check_weights(weights, len(weights))
    return weights


def get_weight_sensitivity(
    train_returns: pd.DataFrame,
    weights: np.ndarray,
    rebal_freq: str,
    *,
    delta: float = 0.05,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """
    Nudge each weight up and down by `delta`, and record how the losses move.
    """
    base_vol, base_ret = portfolio_losses(
        weights, rebal_freq, train_returns, cost_bps
    )
    rows = []
    for asset in range(train_returns.shape[1]):
        weights_up = perturb_weight(weights, asset, delta)
        weights_down = perturb_weight(weights, asset, -delta)
        vol_up, ret_up = portfolio_losses(
            weights_up, rebal_freq, train_returns, cost_bps
        )
        vol_down, ret_down = portfolio_losses(
            weights_down, rebal_freq, train_returns, cost_bps
        )
        rows.append(
            {
                "weight": weights[asset],
                "weight_up": weights_up[asset],
                "d_vol_up": vol_up - base_vol,
                "d_return_up": base_ret - ret_up,
                "weight_down": weights_down[asset],
                "d_vol_down": vol_down - base_vol,
                "d_return_down": base_ret - ret_down,
            }
        )
    return pd.DataFrame(rows, index=train_returns.columns)


def _score_weights(
    train_returns: pd.DataFrame,
    weights: np.ndarray,
    rebal_freq: str,
    rf_train: float,
    cost_bps: float,
) -> np.ndarray:
    """
    Score one portfolio: [volatility, net return, training Sharpe].

    The volatility and net return are the two losses of `portfolio_losses()`,
    with the return's sign flipped back; the Sharpe is the selection rule's,
    from the simulated net returns and the training T-bill rate.
    """
    vol, neg_net_return = portfolio_losses(
        weights, rebal_freq, train_returns, cost_bps
    )
    net, _, _ = simulate_portfolio(
        train_returns, weights, rebal_freq=rebal_freq, cost_bps=cost_bps
    )
    return np.array([vol, -neg_net_return, sharpe_ratio(net, rf_train)])


def get_weight_gradients(
    train_returns: pd.DataFrame,
    weights: np.ndarray,
    rebal_freq: str,
    rf_train: float,
    *,
    h: float = 1e-5,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """
    Estimate by finite differences how each asset's nudge moves the losses
    and the training Sharpe.

    :return: one row per asset, with its `weight`, the `method` ("central", or
        "forward" for a weight below `h`), and the slopes per unit of weight of
        the volatility (`d_vol`), the net return (`d_return`), and the training
        Sharpe (`d_sharpe`)
    """
    hdbg.dassert_lt(0, h)
    base = _score_weights(train_returns, weights, rebal_freq, rf_train, cost_bps)
    rows = []
    for asset in range(len(weights)):
        up = _score_weights(
            train_returns,
            perturb_weight(weights, asset, h),
            rebal_freq,
            rf_train,
            cost_bps,
        )
        if weights[asset] >= h:
            method = "central"
            down = _score_weights(
                train_returns,
                perturb_weight(weights, asset, -h),
                rebal_freq,
                rf_train,
                cost_bps,
            )
            slopes = (up - down) / (2 * h)
        else:
            method = "forward"
            slopes = (up - base) / h
        rows.append(
            {
                "weight": weights[asset],
                "method": method,
                "d_vol": slopes[0],
                "d_return": slopes[1],
                "d_sharpe": slopes[2],
            }
        )
    return pd.DataFrame(rows, index=train_returns.columns)


def score_train_test(
    train_returns: pd.DataFrame,
    test_returns: pd.DataFrame,
    weights: np.ndarray,
    rebal_freq: str,
    rf_train: float,
    rf_test: float,
    *,
    cost_bps: float = 10.0,
) -> Dict[str, float]:
    """
    Score one portfolio on its training window and on its test year.

    The test year starts at the target weights, not chained from the year
    before, so portfolios are compared on the same footing.

    :return: `train_vol`, `train_return`, and `train_sharpe` on the training
        window, and `test_sharpe` on the test year
    """
    train_vol, train_return, train_sharpe = _score_weights(
        train_returns, weights, rebal_freq, rf_train, cost_bps
    )
    test_net, _, _ = simulate_portfolio(
        test_returns, weights, rebal_freq=rebal_freq, cost_bps=cost_bps
    )
    scores = {
        "train_vol": train_vol,
        "train_return": train_return,
        "train_sharpe": train_sharpe,
        "test_sharpe": sharpe_ratio(test_net, rf_test),
    }
    return scores


def get_weight_monte_carlo(
    train_returns: pd.DataFrame,
    test_returns: pd.DataFrame,
    weights: np.ndarray,
    rebal_freq: str,
    rf_train: float,
    rf_test: float,
    *,
    noise: float = 0.2,
    num_samples: int = 500,
    seed: int = 0,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """
    Score random variants of a portfolio on its training window and test year.

    Each variant adds normal noise with standard deviation `noise` to the
    softmax scores of the weights, `log(weights)`, and maps them back with
    `to_weights()`. So each weight is multiplied by a random factor: the
    weights stay positive and sum to 1, and a tiny weight stays tiny.

    :return: one row per variant, with `distance` (the sum of the absolute
        weight changes: the turnover of trading to it), `max_weight`, and the
        scores of `score_train_test()`
    """
    hdbg.dassert_lt(0, weights.min(), "Weights must be positive to take logs")
    rng = np.random.default_rng(seed)
    scores = np.log(weights)
    rows = []
    for _ in range(num_samples):
        sample = to_weights(scores + rng.normal(0.0, noise, size=len(weights)))
        row = {
            "distance": np.abs(sample - weights).sum(),
            "max_weight": sample.max(),
        }
        row.update(
            score_train_test(
                train_returns,
                test_returns,
                sample,
                rebal_freq,
                rf_train,
                rf_test,
                cost_bps=cost_bps,
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


# #############################################################################
# Cell 2.2: Why Minimum Variance Needs a Solver
# #############################################################################


def cell2_2_get_min_variance_table(
    returns: pd.DataFrame, *, num_train_years: int = NUM_TRAIN_YEARS
) -> pd.DataFrame:
    """
    Compare the closed form, clipping, and the solver on each training slice.

    :param returns: daily returns, one column per asset
    :param num_train_years: number of calendar years in each training window
    :return: one row per test year, with columns:
        - `num_shorts`: number of negative closed-form weights
        - `min_closed_weight`: most negative closed-form weight
        - `clip_vol`: training volatility after clipping and renormalizing
        - `solver_vol`: training volatility of `min_variance_weights()`
        - `top_asset`, `top_weight`: largest weight of the solver
    """
    rows = []
    for test_year in get_test_years(
        returns.index, num_train_years=num_train_years
    ):
        train, _ = split_fold(
            returns, test_year, num_train_years=num_train_years
        )
        closed = closed_form_min_variance_weights(train)
        clipped = clip_and_renormalize(closed)
        solver = min_variance_weights(train)
        clip_vol = annualized_volatility(train @ clipped)
        solver_vol = annualized_volatility(train @ solver)
        # The solver searches every long-only portfolio, the clipped one included,
        # so it can only lose to clipping if it stopped early.
        hdbg.dassert_lte(
            solver_vol,
            clip_vol + WEIGHT_TOLERANCE,
            "Solver volatility '%s' exceeds clipping's in fold '%s'",
            solver_vol,
            test_year,
        )
        top = int(np.argmax(solver))
        rows.append(
            {
                "test_year": test_year,
                "num_shorts": int((closed < 0).sum()),
                "min_closed_weight": closed.min(),
                "clip_vol": clip_vol,
                "solver_vol": solver_vol,
                "top_asset": returns.columns[top],
                "top_weight": solver[top],
            }
        )
    return pd.DataFrame(rows).set_index("test_year")


# #############################################################################
# Cell 3.1: Map Any Vector to Long-Only Weights
# #############################################################################


def cell3_1_plot_softmax(
    x: np.ndarray,
    scales: List[float],
    tickers: List[str],
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot a raw vector, and its softmax weights at several scales.

    :param x: one unconstrained value per asset
    :param scales: the factors that multiply `x` before `to_weights()`
    """
    fig, (ax_raw, ax_weights) = plt.subplots(
        1, 2, figsize=figsize or (15, 4.5), gridspec_kw={"width_ratios": [2, 3]}
    )
    positions = np.arange(len(tickers))
    ax_raw.bar(positions, x, color="gray")
    ax_raw.axhline(0, color="black", linewidth=0.8)
    ax_raw.set_title("The raw vector x: any real numbers")
    width = 0.8 / len(scales)
    for i, scale in enumerate(scales):
        weights = to_weights(scale * x)
        ax_weights.bar(
            positions + (i - (len(scales) - 1) / 2) * width,
            weights,
            width,
            label=f"scale {scale:g}: largest {weights.max():.1%}, "
            f"smallest {weights.min():.2%}",
        )
    ax_weights.axhline(
        MAX_WEIGHT, color="black", linestyle="--", linewidth=1, label="40% cap"
    )
    ax_weights.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_weights.set_title("Weights = softmax(scale * x): long-only, summing to 1")
    ax_weights.legend(loc="upper left", fontsize="small")
    for ax in (ax_raw, ax_weights):
        ax.set_xticks(positions)
        ax.set_xticklabels(tickers)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    plt.show()


# #############################################################################
# Cell 3.2: Two Losses: Volatility and Net Return
# #############################################################################


def cell3_2_get_loss_table(
    train_returns: pd.DataFrame,
    portfolios: Dict[str, np.ndarray],
    costs: List[float],
    *,
    rebal_freq: str = "monthly",
) -> pd.DataFrame:
    """
    Score each portfolio with `portfolio_losses()` at each cost.

    :param portfolios: label -> weights
    :param costs: costs in basis points per unit of turnover
    :return: one row per portfolio and cost, with the two losses, the yearly
        `gross_return` before costs, and the `turnover_per_year`
    """
    num_years = len(train_returns) / TRADING_DAYS_PER_YEAR
    rows = []
    for label, weights in portfolios.items():
        # The same path without costs: costs change no weight, only returns.
        gross, turnover, _ = simulate_portfolio(
            train_returns, weights, rebal_freq=rebal_freq, cost_bps=0.0
        )
        for cost_bps in costs:
            volatility, return_loss = portfolio_losses(
                weights, rebal_freq, train_returns, cost_bps
            )
            rows.append(
                {
                    "portfolio": label,
                    "cost_bps": cost_bps,
                    "volatility_loss": volatility,
                    "return_loss": return_loss,
                    "gross_return": annualized_return(gross),
                    "turnover_per_year": turnover.sum() / num_years,
                }
            )
    return pd.DataFrame(rows).set_index(["portfolio", "cost_bps"])


# #############################################################################
# Cell 3.3: The 40% Cap as a Cheap Constraint
# #############################################################################


def cell3_3_get_cap_table(
    raw_vectors: Dict[str, np.ndarray],
    portfolios: Dict[str, np.ndarray],
    min_variance_table: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute the room under the cap of candidates and portfolios; < 0 is rejected.

    :param raw_vectors: label -> a raw vector, scored by `cap_constraint()`
    :param portfolios: label -> weights, scored as `MAX_WEIGHT - max(weights)`
    :param min_variance_table: the table of `cell2_2_get_min_variance_table()`,
        whose largest weight per fold is scored the same way
    :return: one row per vector, portfolio, and fold, with `room_under_cap`
    """
    room = {
        label: cap_constraint({"weights": vector})
        for label, vector in raw_vectors.items()
    }
    room.update(
        {
            label: MAX_WEIGHT - float(np.max(weights))
            for label, weights in portfolios.items()
        }
    )
    room.update(
        {
            f"min variance {test_year} ({row['top_asset']})": MAX_WEIGHT
            - row["top_weight"]
            for test_year, row in min_variance_table.iterrows()
        }
    )
    return pd.DataFrame({"room_under_cap": pd.Series(room)})


# #############################################################################
# Cell 4.1: Search Space Over Weights and Rebalancing
# #############################################################################


def cell4_1_get_candidates(
    tickers: List[str], seed: int, *, num_candidates: int = 5
) -> pd.DataFrame:
    """
    Draw candidates from a fresh seeded search space and decode them.

    `sample()` draws from the space's own generator and ignores the cap, which
    the optimizer's `ask()` enforces.

    :return: one row per candidate, with its frequency, its
        `cap_constraint()`, and its weights
    """
    space = make_parametrization(len(tickers), seed)
    rows = []
    for _ in range(num_candidates):
        value = space.sample().value
        rows.append(
            {
                "rebal": value["rebal"],
                "room_under_cap": cap_constraint(value),
                **dict(zip(tickers, to_weights(value["weights"]).tolist())),
            }
        )
    return pd.DataFrame(rows)


# #############################################################################
# Cell 4.2: One Fold With the ask/tell Loop
# #############################################################################


def cell4_2_get_budget_table(
    train_returns: pd.DataFrame,
    budgets: List[int],
    *,
    name: str = "NGOpt",
    cost_bps: float = 10.0,
    seed: int = 0,
    cache_dir: str = FRONTS_DIR,
) -> Tuple[pd.DataFrame, Dict[int, Tuple[pd.DataFrame, pd.DataFrame]]]:
    """
    Load, or run, one optimizer at several budgets, and describe each front.

    :return:
        - `table`: one row per budget, with the front's size, its
          `hypervolume_2d()`, its volatility range, and its largest net return
        - `runs`: budget -> the tables of `load_or_run_fronts()`
    """
    runs = {
        budget: load_or_run_fronts(
            name, train_returns, budget, cost_bps, seed, cache_dir=cache_dir
        )
        for budget in budgets
    }
    table = pd.DataFrame(
        [
            {
                "budget": budget,
                "front_size": len(front),
                "hypervolume": hypervolume_2d(front, REFERENCE_LOSSES),
                "min_volatility": front["volatility"].min(),
                "max_volatility": front["volatility"].max(),
                "max_net_return": front["net_return"].max(),
            }
            for budget, (_, front) in runs.items()
        ]
    ).set_index("budget")
    return table, runs


def cell4_2_plot_candidates(
    history: pd.DataFrame,
    front: pd.DataFrame,
    test_year: int,
    *,
    num_train_years: int = NUM_TRAIN_YEARS,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot every candidate of a run, and its front by rebalancing frequency.

    :param history: the candidates of `run_optimizer()`, in the order tried
    :param front: its front
    :param test_year: the fold of the run, for the title
    """
    _, ax = plt.subplots(figsize=figsize or (9, 5.5))
    ax.scatter(
        history["volatility"],
        history["net_return"],
        s=4,
        color="lightgray",
        label=f"{len(history):,} evaluated candidates",
    )
    for rebal, color in zip(
        ["monthly", "quarterly", "annual"],
        ["tab:blue", "tab:orange", "tab:green"],
    ):
        points = front[front["rebal"] == rebal]
        ax.scatter(
            points["volatility"],
            points["net_return"],
            s=18,
            color=color,
            label=f"front, {rebal} ({len(points)} "
            f"point{'' if len(points) == 1 else 's'})",
        )
    ax.set_xlabel("volatility, per year")
    ax.set_ylabel("net return, per year")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title(
        f"Training window {test_year - num_train_years}-{test_year - 1}: "
        f"{len(front)} of {len(history):,} candidates are on the front"
    )
    plt.show()


# #############################################################################
# Cell 4.3: NGOpt Versus RandomSearch at Equal Budget
# #############################################################################


def cell4_3_get_hypervolume_table(
    returns: pd.DataFrame,
    names: List[str],
    *,
    budget: int = MAIN_BUDGET,
    cost_bps: float = 10.0,
    seed: int = 0,
    num_train_years: int = NUM_TRAIN_YEARS,
    objective: str = "volatility",
    cache_dir: str = FRONTS_DIR,
) -> pd.DataFrame:
    """
    Compute the hypervolume of each optimizer's training front on every fold.

    :param returns: daily returns, one column per asset
    :param names: optimizer names, e.g., `["NGOpt", "RandomSearch"]`
    :param objective: a two-loss key of `OBJECTIVE_COLUMNS`
    :return: one row per test year and one column per optimizer, with the
        `hypervolume_2d()` of its front from `load_or_run_fronts()`, measured
        from the objective's point in `OBJECTIVE_REFERENCES`
    """
    hdbg.dassert_eq(len(OBJECTIVE_COLUMNS[objective]), 2)
    risk = OBJECTIVE_COLUMNS[objective][0]
    rows = []
    for test_year in get_test_years(
        returns.index, num_train_years=num_train_years
    ):
        train, _ = split_fold(
            returns, test_year, num_train_years=num_train_years
        )
        row = {"test_year": test_year}
        for name in names:
            _, front = load_or_run_fronts(
                name,
                train,
                budget,
                cost_bps,
                seed,
                objective=objective,
                cache_dir=cache_dir,
            )
            row[name] = hypervolume_2d(
                front, OBJECTIVE_REFERENCES[objective], risk=risk
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("test_year")


def cell4_3_plot_fronts(
    fronts: Dict[str, pd.DataFrame],
    hypervolumes: pd.DataFrame,
    test_year: int,
    *,
    num_train_years: int = NUM_TRAIN_YEARS,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot two training fronts of one fold, and the hypervolume gap of each fold.

    The shading under each front is the area that `hypervolume_2d()` measures:
    every point the front dominates, up to `REFERENCE_LOSSES`, past the axes.

    :param fronts: optimizer name -> its front on the training window of
        `test_year`, e.g., from `load_or_run_fronts()`; the gap is the first's
        hypervolume over the second's
    :param hypervolumes: the table of `cell4_3_get_hypervolume_table()`, with
        the same two optimizers
    :param test_year: the fold of `fronts`, highlighted among the bars
    """
    hdbg.dassert_eq(len(fronts), 2, "Expected two fronts")
    first, second = fronts
    fig, (ax_front, ax_gap) = plt.subplots(
        1, 2, figsize=figsize or (13, 5), gridspec_kw={"width_ratios": [3, 2]}
    )
    for (name, front), marker in zip(fronts.items(), "oD"):
        points = ax_front.scatter(
            front["volatility"],
            front["net_return"],
            s=24,
            marker=marker,
            label=f"{name}: {len(front)} points, hypervolume "
            f"{hypervolume_2d(front, REFERENCE_LOSSES):.4f}",
        )
        # The best net return reached at or below each volatility, held up to
        # the worst volatility of the reference.
        front = front.sort_values("volatility")
        volatility = np.append(front["volatility"], REFERENCE_LOSSES[0])
        best_return = np.maximum.accumulate(front["net_return"].to_numpy())
        best_return = np.append(best_return, best_return[-1])
        color = points.get_facecolor()[0]
        ax_front.step(
            volatility, best_return, where="post", color=color, linewidth=1
        )
        ax_front.fill_between(
            volatility,
            best_return,
            -REFERENCE_LOSSES[1],
            step="post",
            color=color,
            alpha=0.15,
        )
    # Zoom on the points: the shading runs on to the reference corner.
    all_points = pd.concat(fronts.values())
    limits = []
    for column in ("volatility", "net_return"):
        low, high = all_points[column].min(), all_points[column].max()
        pad = max(0.08 * (high - low), 0.005)
        limits.append((low - pad, high + pad))
    ax_front.set_xlim(limits[0])
    ax_front.set_ylim(limits[1])
    ax_front.set_title(
        f"Training window {test_year - num_train_years}-{test_year - 1}: "
        f"{first} vs {second}\n(shading: the area each front dominates)"
    )
    ax_front.set_xlabel("volatility, per year")
    ax_front.set_ylabel("net return, per year")
    for axis in (ax_front.xaxis, ax_front.yaxis):
        axis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_front.grid(alpha=0.3)
    ax_front.legend(loc="lower right")
    gaps = hypervolumes[first] / hypervolumes[second] - 1
    colors = [
        "tab:blue" if year == test_year else "lightsteelblue"
        for year in gaps.index
    ]
    ax_gap.bar([str(year) for year in gaps.index], gaps, color=colors)
    ax_gap.axhline(0, color="black", linewidth=0.8)
    ax_gap.axhline(
        gaps.mean(),
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"mean {gaps.mean():.1%}",
    )
    ax_gap.set_title(
        f"{first}'s hypervolume above {second}'s\n"
        f"({first} larger in {(gaps > 0).sum()} of {len(gaps)} folds)"
    )
    ax_gap.set_xlabel("test year")
    ax_gap.set_ylabel(f"gap, in % of {second}'s hypervolume")
    ax_gap.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_gap.tick_params(axis="x", rotation=90)
    ax_gap.grid(alpha=0.3, axis="y")
    ax_gap.legend(loc="upper left")
    fig.tight_layout()
    plt.show()


# #############################################################################
# Cell 4.4: How Close to the Best Possible Front
# #############################################################################


def cell4_4_plot_frontier_gap(
    fronts: Dict[str, pd.DataFrame],
    frontier: pd.DataFrame,
    train_returns: pd.DataFrame,
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the analytic frontier over the fronts, and mark each largest gap.

    Every return is before trading costs and drift, unlike the `net_return` that
    the optimizers searched on, so that the fronts and the frontier compare.

    :param fronts: optimizer name -> front, e.g., from `load_or_run_fronts()`
    :param frontier: the curve of `get_efficient_frontier()`
    :param train_returns: the training window of both, one column per asset
    """
    _, ax = plt.subplots(figsize=figsize or (9, 5.5))
    ax.plot(
        frontier["volatility"],
        frontier["gross_return"],
        color="black",
        linewidth=2,
        label="best possible (analytic frontier)",
    )
    for (name, front), marker in zip(fronts.items(), "oDs^"):
        gaps = get_frontier_gap(front, frontier, train_returns)
        gross_returns = front[train_returns.columns] @ annualized_return(
            train_returns
        )
        points = ax.scatter(
            front["volatility"],
            gross_returns,
            s=28,
            marker=marker,
            label=f"{name} (gap: mean {gaps.mean() * 100:.2f}, "
            f"max {gaps.max() * 100:.2f} points)",
        )
        worst = gaps.idxmax()
        ax.vlines(
            front.loc[worst, "volatility"],
            gross_returns[worst],
            gross_returns[worst] + gaps[worst],
            color=points.get_facecolor(),
            linewidth=2,
        )
    years = train_returns.index.year
    ax.set_title(
        f"Training window {years[0]}-{years[-1]}: distance to the best possible front\n"
        "(vertical lines mark each optimizer's largest gap)"
    )
    ax.set_xlabel("volatility, per year")
    ax.set_ylabel("return before costs, per year")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.show()


# #############################################################################
# Cell 5.1: Pick the Highest Training-Sharpe Portfolio
# #############################################################################


def cell5_1_plot_selection(
    front: pd.DataFrame,
    train_sharpes: pd.Series,
    pick: pd.Series,
    rf_train: float,
    tickers: List[str],
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot a training front colored by Sharpe, and the weights of its pick.

    The dashed line runs from the T-bill to the pick. Its slope is close to the
    pick's Sharpe, which uses the simulated volatility instead of the
    `volatility` column on the x-axis.

    :param front: the training front, e.g., from `load_or_run_fronts()`
    :param train_sharpes: the Sharpe of each front point, from
        `get_train_sharpes()`
    :param pick: the selected row, e.g., from `select_max_sharpe()`
    :param rf_train: the training window's T-bill rate, per year
    :param tickers: the weight columns, in plotting order
    """
    fig, (ax_front, ax_weights) = plt.subplots(
        1, 2, figsize=figsize or (13, 5), gridspec_kw={"width_ratios": [3, 2]}
    )
    points = ax_front.scatter(
        front["volatility"],
        front["net_return"],
        c=train_sharpes.loc[front.index],
        cmap="viridis",
        s=24,
    )
    fig.colorbar(points, ax=ax_front, label="training Sharpe")
    ax_front.plot(
        [0.0, pick["volatility"]],
        [rf_train, pick["net_return"]],
        color="gray",
        linestyle="--",
        linewidth=1,
    )
    ax_front.scatter(
        [0.0], [rf_train], color="black", s=30, label=f"T-bill ({rf_train:.2%})"
    )
    ax_front.scatter(
        [pick["volatility"]],
        [pick["net_return"]],
        marker="*",
        s=320,
        color="red",
        edgecolor="black",
        label=f"pick (training Sharpe {pick['train_sharpe']:.2f})",
    )
    ax_front.set_title("Training front, colored by training Sharpe")
    ax_front.set_xlabel("volatility, per year")
    ax_front.set_ylabel("net return, per year")
    for axis in (ax_front.xaxis, ax_front.yaxis):
        axis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_front.grid(alpha=0.3)
    ax_front.legend(loc="lower right")
    weights = pick[tickers].astype(float)
    ax_weights.bar(tickers, weights, color="tab:blue")
    ax_weights.axhline(
        MAX_WEIGHT, color="red", linestyle="--", label=f"{MAX_WEIGHT:.0%} cap"
    )
    ax_weights.set_title(f"Weights of the pick ({pick['rebal']} rebalancing)")
    ax_weights.set_ylim(0, 0.5)
    ax_weights.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_weights.grid(alpha=0.3, axis="y")
    ax_weights.legend(loc="upper right")
    fig.tight_layout()
    plt.show()


# #############################################################################
# Cell 5.2: Test-Year Metrics Versus the Baselines
# #############################################################################


def cell5_2_plot_sharpe_by_year(
    metrics: pd.DataFrame, *, figsize: Optional[Tuple[float, float]] = None
) -> None:
    """
    Plot the test-year Sharpe of each strategy, one group of bars per year.

    :param metrics: the table of `evaluate_out_of_sample()`
    """
    sharpes = metrics["sharpe"]
    labels = [
        f"{name} (mean {sharpes[name].mean():.2f})" for name in sharpes.columns
    ]
    _, ax = plt.subplots(figsize=figsize or (12, 4.5))
    sharpes.set_axis(labels, axis=1).plot.bar(ax=ax, width=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Sharpe ratio in each test year, with that year's T-bill rate")
    ax.set_xlabel("test year")
    ax.set_ylabel("Sharpe ratio")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(alpha=0.3, axis="y")
    # Leave room above the tallest bar for a one-row legend.
    ax.set_ylim(top=sharpes.max().max() + 1.0)
    ax.legend(loc="upper left", ncol=len(labels))
    plt.show()


# #############################################################################
# Cell 5.3: Cumulative Net Return Over 2011-2025
# #############################################################################


def cell5_3_get_path_table(oos_daily: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Summarize the chained path of each strategy over all its test years.

    :param oos_daily: strategy name -> the `daily` of
        `get_walk_forward_returns()`, e.g., from `evaluate_out_of_sample()`
    :return: one row per strategy, with columns:
        - `total_return`: `cumulative_return()` of the whole path
        - `cagr`: `compound_annual_growth_rate()` of the whole path
        - `mean_yearly_return`: mean of the calendar years' returns
        - `max_drawdown`: `max_drawdown()` of the whole path
        - `peak_date`, `trough_date`: where that worst fall starts and ends;
          no peak date when the peak is the starting wealth of 1
        - `recovery_date`: first day back at that peak, if any
    """
    rows = []
    for name, daily in oos_daily.items():
        net = daily["net"]
        wealth = (1 + net).cumprod()
        trough_date = drawdown(net).idxmin()
        before = wealth.loc[:trough_date]
        # As in `drawdown()`, the starting wealth of 1 counts as a peak.
        peak_value = max(before.max(), 1.0)
        after = wealth.loc[trough_date:]
        recovered = after.index[after >= peak_value]
        yearly = net.groupby(net.index.year).apply(cumulative_return)
        rows.append(
            {
                "strategy": name,
                "total_return": cumulative_return(net),
                "cagr": compound_annual_growth_rate(net),
                "mean_yearly_return": yearly.mean(),
                "max_drawdown": max_drawdown(net),
                "peak_date": before.idxmax() if before.max() >= 1.0 else pd.NaT,
                "trough_date": trough_date,
                "recovery_date": recovered[0] if len(recovered) > 0 else pd.NaT,
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def cell5_3_plot_cumulative_returns(
    oos_daily: Dict[str, pd.DataFrame],
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the growth of $1 of each strategy, and its drawdown below.

    The growth uses a log scale, so equal heights are equal percentage changes
    wherever the curve stands.

    :param oos_daily: strategy name -> the `daily` of
        `get_walk_forward_returns()`, e.g., from `evaluate_out_of_sample()`
    """
    fig, (ax_wealth, ax_drawdown) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=figsize or (12, 7),
        gridspec_kw={"height_ratios": [2, 1]},
    )
    for name, daily in oos_daily.items():
        net = daily["net"]
        wealth = (1 + net).cumprod()
        (line,) = ax_wealth.plot(
            wealth.index,
            wealth,
            linewidth=1.2,
            label=f"{name}: ${wealth.iloc[-1]:.2f}, "
            f"{compound_annual_growth_rate(net):.1%} a year",
        )
        drawdowns = drawdown(net)
        trough_date = drawdowns.idxmin()
        ax_drawdown.plot(
            drawdowns.index, drawdowns, color=line.get_color(), linewidth=1
        )
        ax_drawdown.scatter(
            [trough_date],
            [drawdowns.loc[trough_date]],
            color=line.get_color(),
            s=30,
            zorder=3,
        )
    ax_wealth.axhline(1.0, color="black", linewidth=0.8)
    ax_wealth.set_yscale("log")
    ax_wealth.yaxis.set_major_locator(
        mticker.LogLocator(subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0))
    )
    ax_wealth.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda value, _: f"${value:g}")
    )
    ax_wealth.yaxis.set_minor_formatter(mticker.NullFormatter())
    dates = next(iter(oos_daily.values())).index
    ax_wealth.set_title(
        f"Growth of $1 over the test years {dates[0].year}-{dates[-1].year}, "
        "net of costs (log scale)"
    )
    ax_wealth.set_ylabel("wealth")
    ax_wealth.grid(alpha=0.3)
    ax_wealth.legend(loc="upper left")
    ax_drawdown.set_title(
        "Drawdown: the fall below the previous peak (dot: worst)"
    )
    ax_drawdown.set_ylabel("drawdown")
    ax_drawdown.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_drawdown.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


# #############################################################################
# Cell 5.4: Passive Benchmarks That Never Trade
# #############################################################################


def cell5_4_get_annual_reset(
    returns: pd.DataFrame,
    rf_monthly: pd.Series,
    *,
    cost_bps: float = 10.0,
    num_train_years: int = NUM_TRAIN_YEARS,
) -> pd.Series:
    """
    Score the 60/40 SPY/IEF mix when it trades back to 60/40 each January 1.

    The `60_40_buy_hold` selector of `get_passive_selectors()`, with "annual"
    in place of "never" rebalancing: chained through the test years, each
    year starts with a trade back to its weights.

    :return: the scores over the test years:
        - `final_wealth`: the value of $1 at the end of the last test year
        - `mean_return`, `mean_sharpe`, `mean_max_drawdown`, `turnover`: the
          means of the yearly metrics of `evaluate_out_of_sample()`
        - `worst_drawdown`: `max_drawdown()` of the whole path
    """
    buy_hold = get_passive_selectors()["60_40_buy_hold"]

    def select(train_returns: pd.DataFrame, rf_train: float) -> pd.Series:
        """
        Pick 60/40 as `buy_hold` does, rebalanced each year.
        """
        pick = buy_hold(train_returns, rf_train)
        pick["rebal"] = "annual"
        return pick

    metrics, oos_daily = evaluate_out_of_sample(
        returns,
        rf_monthly,
        {"60_40_annual": select},
        cost_bps=cost_bps,
        num_train_years=num_train_years,
    )
    yearly = metrics.xs("60_40_annual", axis=1, level="strategy")
    net = oos_daily["60_40_annual"]["net"]
    scores = pd.Series(
        {
            "final_wealth": 1 + cumulative_return(net),
            "mean_return": yearly["cum_return"].mean(),
            "mean_sharpe": yearly["sharpe"].mean(),
            "mean_max_drawdown": yearly["max_drawdown"].mean(),
            "worst_drawdown": max_drawdown(net),
            "turnover": yearly["turnover"].mean(),
        }
    )
    return scores


# #############################################################################
# Cell 6.1: Seeds Versus Cost Levels
# #############################################################################


def _get_run_means(sweep: pd.DataFrame, metric: str) -> pd.Series:
    """
    Average a metric over the test years of each run of a sweep.

    :param sweep: the table of `run_robustness_sweep()`
    :return: one value per cost, strategy, and seed, in the order of `sweep`;
        the baselines keep their <NA> seed
    """
    hdbg.dassert_in(metric, OOS_METRICS)
    run_means = sweep.groupby(
        ["cost_bps", "strategy", "seed"], dropna=False, sort=False
    )[metric].mean()
    return run_means


def cell6_1_get_robustness_table(
    sweep: pd.DataFrame, *, metric: str = "sharpe"
) -> pd.DataFrame:
    """
    Average a metric over each run's test years, then across the seeds.

    The std across seeds measures optimizer noise only: every seed sees the
    same test years.

    :param sweep: the table of `run_robustness_sweep()`
    :param metric: one of `OOS_METRICS`
    :return: one row per cost and strategy, in the order of `sweep`, with the
        `mean` and `std` (n - 1) across seeds of each run's mean `metric`,
        and `num_seeds`; a strategy without seeds has 1 run and a NaN std
    """
    run_means = _get_run_means(sweep, metric)
    table = run_means.groupby(level=["cost_bps", "strategy"], sort=False).agg(
        ["mean", "std", "count"]
    )
    table = table.rename(columns={"count": "num_seeds"})
    return table


def cell6_1_plot_sharpe_vs_cost(
    sweep: pd.DataFrame, *, figsize: Optional[Tuple[float, float]] = None
) -> None:
    """
    Plot the mean out-of-sample Sharpe of each strategy against the cost.

    A strategy with seeds is drawn as its mean +- 1 std across seeds, with
    each seed's mean as a dot; a strategy without seeds as a dashed line.

    :param sweep: the table of `run_robustness_sweep()`
    """
    table = cell6_1_get_robustness_table(sweep)
    run_means = _get_run_means(sweep, "sharpe")
    strategies = list(table.index.get_level_values("strategy").unique())
    seeded = [
        strategy
        for strategy in strategies
        if (table.xs(strategy, level="strategy")["num_seeds"] > 1).any()
    ]
    # Shift the seeded strategies 0.8 bps apart, centered on each cost, so
    # their error bars don't overlap.
    offsets = {
        strategy: 0.8 * (i - (len(seeded) - 1) / 2)
        for i, strategy in enumerate(seeded)
    }
    fig, ax = plt.subplots(figsize=figsize or (11, 5))
    # Draw the seeded strategies first, and keep that order in the legend.
    unseeded = [strategy for strategy in strategies if strategy not in seeded]
    handles = []
    for strategy in seeded + unseeded:
        rows = table.xs(strategy, level="strategy")
        costs = rows.index.to_numpy(dtype=float)
        if strategy in seeded:
            x = costs + offsets[strategy]
            handle = ax.errorbar(
                x,
                rows["mean"],
                yerr=rows["std"],
                fmt="o-",
                capsize=4,
                label=f"{strategy}: mean ± std over "
                f"{int(rows['num_seeds'].max())} seeds",
            )
            seeds = run_means.xs(strategy, level="strategy")
            ax.scatter(
                seeds.index.get_level_values("cost_bps").to_numpy(dtype=float)
                + offsets[strategy],
                seeds,
                s=12,
                color=handle.lines[0].get_color(),
                alpha=0.5,
            )
        else:
            (handle,) = ax.plot(
                costs,
                rows["mean"],
                marker="s",
                linestyle="--",
                label=f"{strategy} (no seed)",
            )
        handles.append(handle)
    num_years = sweep["test_year"].nunique()
    ax.set_title(
        f"Mean out-of-sample Sharpe over the {num_years} test years, by cost\n"
        "(dots: one seed each)"
    )
    ax.set_xlabel("trading cost, basis points")
    ax.set_ylabel("mean Sharpe ratio")
    ax.set_xticks(sorted(set(table.index.get_level_values("cost_bps"))))
    ax.grid(alpha=0.3)
    # Outside the axes: inside, it would cover a line.
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    plt.show()


def cell6_1_get_paired_lead(
    sweep: pd.DataFrame, strategy: str, baseline: str, *, metric: str = "sharpe"
) -> pd.DataFrame:
    """
    Compare two strategies year by year, at each cost.

    Each year's value is averaged over the seeds first, so the standard error
    measures the noise of the test years, not of the optimizer. Pairing the
    years removes what both strategies share, e.g., a year bad for all.

    :param sweep: the table of `run_robustness_sweep()`
    :return: one row per cost, with the mean `lead` of `strategy` over
        `baseline`, its `std` (n - 1) over the test years, the standard error
        `se` of the mean, `years_ahead`, and `num_years`
    """
    hdbg.dassert_in(metric, OOS_METRICS)
    rows = []
    for cost_bps, part in sweep.groupby("cost_bps", sort=False):
        yearly = (
            part.groupby(["test_year", "strategy"])[metric]
            .mean()
            .unstack("strategy")
        )
        lead = yearly[strategy] - yearly[baseline]
        rows.append(
            {
                "cost_bps": cost_bps,
                "lead": lead.mean(),
                "std": lead.std(),
                "se": lead.std() / np.sqrt(len(lead)),
                "years_ahead": int((lead > 0).sum()),
                "num_years": len(lead),
            }
        )
    return pd.DataFrame(rows).set_index("cost_bps")


def cell6_1_get_hypervolume_wins(
    returns: pd.DataFrame,
    seeds: List[int],
    costs: List[float],
    *,
    names: Tuple[str, str] = ("NGOpt", "RandomSearch"),
    budget: int = MAIN_BUDGET,
    num_train_years: int = NUM_TRAIN_YEARS,
    cache_dir: str = FRONTS_DIR,
) -> pd.DataFrame:
    """
    Compare the training fronts of two optimizers for every seed and cost.

    :param names: the two optimizers; the gap is the first's hypervolume over
        the second's
    :return: one row per cost and seed, with the number of folds, the folds
        where the first front is larger, and the smallest gap, its test year,
        and the mean gap, in % of the second's hypervolume
    """
    hdbg.dassert_eq(len(names), 2, "Expected two optimizers")
    first, second = names
    rows = []
    for cost_bps in costs:
        for seed in seeds:
            hypervolumes = cell4_3_get_hypervolume_table(
                returns,
                [first, second],
                budget=budget,
                cost_bps=cost_bps,
                seed=seed,
                num_train_years=num_train_years,
                cache_dir=cache_dir,
            )
            gaps = hypervolumes[first] / hypervolumes[second] - 1
            rows.append(
                {
                    "cost_bps": cost_bps,
                    "seed": seed,
                    "num_folds": len(gaps),
                    "num_wins": int((gaps > 0).sum()),
                    "min_gap": gaps.min(),
                    "min_gap_year": gaps.idxmin(),
                    "mean_gap": gaps.mean(),
                }
            )
    return pd.DataFrame(rows)


# #############################################################################
# Cell 6.2: Weight Sensitivity of One Pick
# #############################################################################


def cell6_2_plot_weight_sensitivity(
    sensitivity: pd.DataFrame,
    gradients: pd.DataFrame,
    *,
    delta: float = 0.05,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot how nudging each weight moves the two losses and the training Sharpe.

    :param sensitivity: the table of `get_weight_sensitivity()`, computed
        with `delta`
    :param gradients: the table of `get_weight_gradients()` for the same pick
    :param delta: the nudge of `sensitivity`, for the labels
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize or (15, 5), sharey=True)
    labels = [
        f"{ticker} ({weight:.2%})"
        for ticker, weight in sensitivity["weight"].items()
    ]
    positions = np.arange(len(labels))
    height = 0.4
    over_cap = sensitivity["weight_up"] > MAX_WEIGHT
    handles = []
    for ax, column, title in [
        (axes[0], "vol", "Volatility change"),
        (axes[1], "return", "Net return change"),
    ]:
        # Changes in points of yearly volatility or return.
        up = ax.barh(
            positions - height / 2,
            100 * sensitivity[f"d_{column}_up"],
            height,
            color="tab:green",
            label=f"weight up by {delta:.0%}",
        )
        for bar, is_over in zip(up, over_cap):
            if is_over:
                bar.set_hatch("//")
        down = ax.barh(
            positions + height / 2,
            100 * sensitivity[f"d_{column}_down"],
            height,
            color="tab:red",
            label=f"weight down by {delta:.0%} (floored at 0)",
        )
        handles = [up, down]
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{title}, in points a year")
        ax.set_xlabel("points")
        ax.grid(alpha=0.3, axis="x")
    if over_cap.any():
        handles.append(
            mpatches.Patch(
                facecolor="tab:green",
                hatch="//",
                label="weight up, above the 40% cap",
            )
        )
    # One neutral color: green and red mean up and down in the other panels.
    axes[2].barh(positions, gradients["d_sharpe"], color="tab:blue")
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].set_title("Training Sharpe slope, per unit of weight")
    axes[2].set_xlabel("Sharpe per unit of weight (1.0 = 100 points)")
    axes[2].grid(alpha=0.3, axis="x")
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    fig.suptitle("Nudging one weight of the pick at a time, then rescaling")
    # Below the panels: inside, it would cover bars.
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    plt.show()


def cell6_2_plot_monte_carlo(
    samples: pd.DataFrame,
    seed_scores: pd.DataFrame,
    test_year: int,
    *,
    num_train_years: int = NUM_TRAIN_YEARS,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the training Sharpe against the test Sharpe of random variants.

    Left, both axes span the same range of Sharpe, so the shape of the cloud
    shows in which period the small weight changes matter. Right, the training
    axis is zoomed to the points, so they separate.

    :param samples: the table of `get_weight_monte_carlo()`
    :param seed_scores: one row per seed's pick, indexed by seed, with
        `train_sharpe` and `test_sharpe` from `score_train_test()`; the first
        row is the pick that the samples vary
    :param test_year: the fold of the pick, for the labels
    """
    fig, (ax_equal, ax_zoom) = plt.subplots(
        1, 2, figsize=figsize or (14, 6.5), sharey=True
    )
    within_cap = samples["max_weight"] <= MAX_WEIGHT
    pick = seed_scores.iloc[0]
    for ax in (ax_equal, ax_zoom):
        for mask, color, label in [
            (within_cap, "tab:blue", "within the 40% cap"),
            (~within_cap, "tab:gray", "over the 40% cap"),
        ]:
            ax.scatter(
                samples.loc[mask, "train_sharpe"],
                samples.loc[mask, "test_sharpe"],
                s=10,
                color=color,
                alpha=0.4,
                label=f"{mask.sum()} variants {label}",
            )
        # Draw the picks above the variants.
        ax.scatter(
            seed_scores["train_sharpe"].iloc[1:],
            seed_scores["test_sharpe"].iloc[1:],
            s=80,
            marker="D",
            color="tab:orange",
            edgecolor="black",
            zorder=3,
            label="picks of the other seeds",
        )
        ax.scatter(
            [pick["train_sharpe"]],
            [pick["test_sharpe"]],
            s=250,
            marker="*",
            color="tab:red",
            edgecolor="black",
            zorder=3,
            label=f"the pick varied (seed {seed_scores.index[0]})",
        )
        for seed, row in seed_scores.iterrows():
            ax.annotate(
                f"seed {seed}",
                (row["train_sharpe"], row["test_sharpe"]),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        ax.set_xlabel(
            f"training Sharpe, {test_year - num_train_years}-{test_year - 1}"
        )
        ax.grid(alpha=0.3)
    # Left: give both axes the same span of Sharpe, centered on the points.
    points = pd.concat([samples, seed_scores])
    centers = [
        (points[column].min() + points[column].max()) / 2
        for column in ("train_sharpe", "test_sharpe")
    ]
    half_span = 0.55 * max(
        points[column].max() - points[column].min()
        for column in ("train_sharpe", "test_sharpe")
    )
    ax_equal.set_xlim(centers[0] - half_span, centers[0] + half_span)
    ax_equal.set_ylim(centers[1] - half_span, centers[1] + half_span)
    # Right: zoom the training axis on the points, with a 5% margin.
    low, high = points["train_sharpe"].min(), points["train_sharpe"].max()
    margin = 0.05 * (high - low)
    ax_zoom.set_xlim(low - margin, high + margin)
    zoom = 2 * half_span / (high - low + 2 * margin)
    correlation = samples["train_sharpe"].corr(samples["test_sharpe"])
    ax_equal.set_title("Equal scales on both axes")
    ax_zoom.set_title(
        f"Training axis zoomed {zoom:.0f}x (correlation {correlation:+.2f})"
    )
    ax_equal.set_ylabel(f"test Sharpe, {test_year}")
    ax_equal.legend(loc="upper left")
    fig.suptitle(
        f"Random variants of the {test_year} pick: std across variants, "
        f"training {samples['train_sharpe'].std():.3f}, "
        f"test {samples['test_sharpe'].std():.3f}"
    )
    fig.tight_layout()
    plt.show()


# #############################################################################
# Cell 7.1: CVaR Instead of Volatility
# #############################################################################


def cell7_1_add_other_risk(
    front: pd.DataFrame, train_returns: pd.DataFrame, *, cost_bps: float = 10.0
) -> pd.DataFrame:
    """
    Score a front with the risk measure it was not searched with.

    A volatility front gains a `cvar` column, and a CVaR front a `volatility`
    column, as `portfolio_losses()` computes them for each point's weights and
    rebalancing frequency.

    :param front: a front of `run_optimizer()`, with one of the two columns
    :return: a copy of `front` with both columns
    """
    missing = "cvar" if "volatility" in front.columns else "volatility"
    tickers = list(train_returns.columns)
    front = front.copy()
    front[missing] = [
        portfolio_losses(
            row[tickers].to_numpy(dtype=float),
            row["rebal"],
            train_returns,
            cost_bps,
            objective=missing,
        )[0]
        for _, row in front.iterrows()
    ]
    return front


# The three picks of Cell 7.1: label -> (objective of the front, score of
# `select_max_sharpe()`).
CELL7_1_RULES = {
    "volatility front, Sharpe": ("volatility", sharpe_ratio),
    "CVaR front, Sharpe": ("cvar", sharpe_ratio),
    "CVaR front, CVaR ratio": ("cvar", cvar_ratio),
}


def cell7_1_get_selectors(
    *,
    rules: Optional[
        Dict[str, Tuple[str, Callable[[pd.Series, float], float]]]
    ] = None,
    name: str = "NGOpt",
    budget: int = MAIN_BUDGET,
    cost_bps: float = 10.0,
    seed: int = 0,
    cache_dir: str = FRONTS_DIR,
) -> Dict[str, Callable[[pd.DataFrame, float], pd.Series]]:
    """
    Build the `select` of each rule, from cached fronts.

    :param rules: label -> (objective of the front, score of
        `select_max_sharpe()`); `CELL7_1_RULES` by default
    :return: rule label -> `make_front_selector()` of its objective and ratio
    """
    rules = CELL7_1_RULES if rules is None else rules
    selectors = {
        label: make_front_selector(
            name,
            budget,
            cost_bps,
            seed,
            objective=objective,
            ratio=ratio,
            cache_dir=cache_dir,
        )
        for label, (objective, ratio) in rules.items()
    }
    return selectors


def cell7_1_get_fold_picks(
    train_returns: pd.DataFrame,
    rf_train: float,
    *,
    name: str = "NGOpt",
    budget: int = MAIN_BUDGET,
    cost_bps: float = 10.0,
    seed: int = 0,
    cache_dir: str = FRONTS_DIR,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.Series]]:
    """
    Load both fronts of one training window, and apply each rule to them.

    :return:
        - `fronts`: "volatility" or "cvar" -> the front of that objective, from
          `load_or_run_fronts()`, with both risk columns
        - `picks`: rule label of `CELL7_1_RULES` -> its pick, with both risk
          columns, as `make_front_selector()` would pick it
    """
    fronts = {}
    for objective in ["volatility", "cvar"]:
        _, front = load_or_run_fronts(
            name,
            train_returns,
            budget,
            cost_bps,
            seed,
            objective=objective,
            cache_dir=cache_dir,
        )
        fronts[objective] = cell7_1_add_other_risk(
            front, train_returns, cost_bps=cost_bps
        )
    picks = {
        label: select_max_sharpe(
            fronts[objective],
            train_returns,
            rf_train,
            cost_bps=cost_bps,
            ratio=ratio,
        )
        for label, (objective, ratio) in CELL7_1_RULES.items()
    }
    return fronts, picks


def cell7_1_compare_folds(
    returns: pd.DataFrame,
    rf_monthly: pd.Series,
    *,
    num_train_years: int = NUM_TRAIN_YEARS,
    **kwargs: Any,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare the volatility and CVaR fronts, and their picks, on every fold.

    :param kwargs: the run settings of `cell7_1_get_fold_picks()`
    :return:
        - `hypervolumes`: one row per test year, with the `hypervolume_2d()` of
          each front measured by each risk, from that risk's point in
          `OBJECTIVE_REFERENCES`, e.g., `cvar_front_by_volatility`
        - `picks`: one row per test year and rule of `CELL7_1_RULES`, with the
          frequency and the weights of the pick
    """
    tickers = list(returns.columns)
    hypervolume_rows = []
    pick_rows = []
    for test_year in get_test_years(
        returns.index, num_train_years=num_train_years
    ):
        train, _ = split_fold(
            returns, test_year, num_train_years=num_train_years
        )
        rf_train_monthly, _ = split_fold(
            rf_monthly, test_year, num_train_years=num_train_years
        )
        rf_train = annualized_risk_free_rate(rf_train_monthly)
        fronts, picks = cell7_1_get_fold_picks(train, rf_train, **kwargs)
        row = {"test_year": test_year}
        for objective, front in fronts.items():
            for risk in ["volatility", "cvar"]:
                row[f"{objective}_front_by_{risk}"] = hypervolume_2d(
                    front, OBJECTIVE_REFERENCES[risk], risk=risk
                )
        hypervolume_rows.append(row)
        for label, pick in picks.items():
            pick_rows.append(
                {
                    "test_year": test_year,
                    "rule": label,
                    "rebal": pick["rebal"],
                    **pick[tickers].astype(float).to_dict(),
                }
            )
    hypervolumes = pd.DataFrame(hypervolume_rows).set_index("test_year")
    picks = pd.DataFrame(pick_rows).set_index(["test_year", "rule"])
    return hypervolumes, picks


def cell7_1_get_test_cvar(daily: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compute the `cvar()` of each strategy's net daily returns per test year.

    :param daily: strategy name -> the `daily` of `get_walk_forward_returns()`,
        e.g., from `evaluate_out_of_sample()`
    :return: one row per test year and one column per strategy
    """
    test_cvar = pd.DataFrame(
        {
            name: table["net"].groupby(table.index.year).apply(cvar)
            for name, table in daily.items()
        }
    )
    test_cvar.index.name = "test_year"
    return test_cvar


def cell7_1_get_summary(
    metrics: pd.DataFrame, daily: Dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Summarize each strategy over the test years of `evaluate_out_of_sample()`.

    :param metrics: the `metrics` of `evaluate_out_of_sample()`
    :param daily: its `daily`
    :return: one row per strategy, with the means over the test years of
        `sharpe`, `cvar` (from `cell7_1_get_test_cvar()`), and `max_drawdown`,
        then `final_wealth`: what $1 grows to over all the test years
    """
    summary = pd.DataFrame(
        {
            "sharpe": metrics["sharpe"].mean(),
            "cvar": cell7_1_get_test_cvar(daily).mean(),
            "max_drawdown": metrics["max_drawdown"].mean(),
            "final_wealth": pd.Series(
                {
                    name: float((1 + table["net"]).prod())
                    for name, table in daily.items()
                }
            ),
        }
    )
    summary.index.name = "strategy"
    return summary


def cell7_1_get_crash_days(
    returns: pd.DataFrame, *, ticker: str = "SPY", alpha: float = 0.95
) -> pd.DataFrame:
    """
    Show what each asset does on the worst days of one asset.

    :return: one row per asset, with its mean return and the share of the days
        it fell, over the days when `ticker` is at or below its `1 - alpha`
        quantile, the days that make up its `cvar()`
    """
    cutoff = np.quantile(returns[ticker], 1 - alpha)
    crash = returns[returns[ticker] <= cutoff]
    table = pd.DataFrame(
        {
            "mean_return": crash.mean(),
            "share_down": (crash < 0).mean(),
        }
    )
    return table


def cell7_1_plot_fronts(
    fronts: Dict[str, pd.DataFrame],
    picks: Dict[str, pd.Series],
    tickers: List[str],
    test_year: int,
    *,
    num_train_years: int = NUM_TRAIN_YEARS,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot two fronts in both risk measures, and the weights of their picks.

    :param fronts: label -> a front with both risk columns, e.g., from
        `cell7_1_add_other_risk()`; the first in blue, the second in orange
    :param picks: label -> a pick with both risk columns, `net_return`, and
        the weights of `tickers`; their colors and markers match the bars
    :param test_year: the fold of the fronts, for the titles
    """
    hdbg.dassert_eq(len(fronts), 2, "Expected two fronts")
    hdbg.dassert_lte(len(picks), 3, "Expected at most three picks")
    fig, (ax_vol, ax_cvar, ax_weights) = plt.subplots(
        1,
        3,
        figsize=figsize or (18, 5.5),
        gridspec_kw={"width_ratios": [2, 2, 3]},
    )
    front_colors = ["lightsteelblue", "navajowhite"]
    pick_styles = [("tab:blue", "*"), ("darkorange", "X"), ("tab:red", "P")]
    first_year = test_year - num_train_years
    for ax, risk, label in [
        (ax_vol, "volatility", "volatility, per year"),
        (ax_cvar, "cvar", "95% CVaR, per day"),
    ]:
        for (name, front), color in zip(fronts.items(), front_colors):
            ax.scatter(
                front[risk],
                front["net_return"],
                s=18,
                color=color,
                edgecolor="gray",
                linewidth=0.3,
                label=f"{name} ({len(front)} points)",
            )
        for (name, pick), (color, marker) in zip(picks.items(), pick_styles):
            ax.scatter(
                pick[risk],
                pick["net_return"],
                s=200,
                color=color,
                marker=marker,
                edgecolor="black",
                zorder=3,
                label=name,
            )
        ax.set_xlabel(label)
        ax.set_ylabel("net return, per year")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.grid(alpha=0.3)
        ax.set_title(
            f"Both fronts by {label.split(',')[0]}\n"
            f"(training window {first_year}-{test_year - 1})"
        )
    ax_vol.legend(loc="lower right", fontsize="small")
    positions = np.arange(len(tickers))
    width = 0.8 / len(picks)
    for i, ((name, pick), (color, _)) in enumerate(
        zip(picks.items(), pick_styles)
    ):
        ax_weights.bar(
            positions + (i - (len(picks) - 1) / 2) * width,
            pick[tickers].to_numpy(dtype=float),
            width,
            color=color,
            label=f"{name} ({pick['rebal']})",
        )
    ax_weights.axhline(
        MAX_WEIGHT, color="black", linestyle="--", linewidth=1, label="40% cap"
    )
    ax_weights.set_xticks(positions)
    ax_weights.set_xticklabels(tickers)
    ax_weights.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_weights.set_ylabel("weight")
    ax_weights.set_title(f"Weights of the picks for {test_year}")
    ax_weights.grid(alpha=0.3, axis="y")
    # Room above the cap for the legend, which would cover bars below it.
    ax_weights.set_ylim(0, MAX_WEIGHT + 0.15)
    ax_weights.legend(loc="upper left", fontsize="small")
    fig.tight_layout()
    plt.show()


# #############################################################################
# Cell 7.2: Maximum Drawdown as a Third Objective
# #############################################################################

# The three picks of Cell 7.2: label -> (objective of the front, score of
# `select_max_sharpe()`).
CELL7_2_RULES = {
    "2 losses, Sharpe": ("volatility", sharpe_ratio),
    "3 losses, Sharpe": ("drawdown", sharpe_ratio),
    "3 losses, Calmar": ("drawdown", calmar_ratio),
}


def cell7_2_get_fold_picks(
    train_returns: pd.DataFrame,
    rf_train: float,
    *,
    name: str = "NGOpt",
    budget: int = MAIN_BUDGET,
    cost_bps: float = 10.0,
    seed: int = 0,
    cache_dir: str = FRONTS_DIR,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.Series]]:
    """
    Load the two- and three-loss fronts of one window, and apply each rule.

    :return:
        - `fronts`: "volatility" or "drawdown" -> the front of that objective,
          from `load_or_run_fronts()`; the two-loss front gains the
          `max_drawdown` column of its points, as `portfolio_losses()`
          computes it
        - `picks`: rule label of `CELL7_2_RULES` -> its pick, with the
          `max_drawdown` column, as `make_front_selector()` would pick it
    """
    tickers = list(train_returns.columns)
    fronts = {}
    for objective in ["volatility", "drawdown"]:
        _, fronts[objective] = load_or_run_fronts(
            name,
            train_returns,
            budget,
            cost_bps,
            seed,
            objective=objective,
            cache_dir=cache_dir,
        )
    front = fronts["volatility"].copy()
    front["max_drawdown"] = [
        -portfolio_losses(
            row[tickers].to_numpy(dtype=float),
            row["rebal"],
            train_returns,
            cost_bps,
            objective="drawdown",
        )[2]
        for _, row in front.iterrows()
    ]
    fronts["volatility"] = front
    picks = {
        label: select_max_sharpe(
            fronts[objective],
            train_returns,
            rf_train,
            cost_bps=cost_bps,
            ratio=ratio,
        )
        for label, (objective, ratio) in CELL7_2_RULES.items()
    }
    return fronts, picks


def cell7_2_compare_folds(
    returns: pd.DataFrame,
    rf_monthly: pd.Series,
    *,
    names: Optional[List[str]] = None,
    budget: int = MAIN_BUDGET,
    cost_bps: float = 10.0,
    seed: int = 0,
    num_train_years: int = NUM_TRAIN_YEARS,
    cache_dir: str = FRONTS_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare the two- and three-loss fronts, and the picks, on every fold.

    :param names: the optimizers to compare, `["NGOpt", "RandomSearch"]` by
        default; the picks come from the first
    :return:
        - `fronts`: one row per test year, with the size of each optimizer's
          front with two and with three losses, e.g., `NGOpt_size_3`, and the
          `hypervolume()` of its three-loss front, e.g., `NGOpt_volume_3`
        - `picks`: one row per test year and rule of `CELL7_2_RULES`, with
          the frequency, the training `max_drawdown`, and the weights
    """
    names = ["NGOpt", "RandomSearch"] if names is None else names
    tickers = list(returns.columns)
    front_rows = []
    pick_rows = []
    for test_year in get_test_years(
        returns.index, num_train_years=num_train_years
    ):
        train, _ = split_fold(
            returns, test_year, num_train_years=num_train_years
        )
        rf_train_monthly, _ = split_fold(
            rf_monthly, test_year, num_train_years=num_train_years
        )
        rf_train = annualized_risk_free_rate(rf_train_monthly)
        row = {"test_year": test_year}
        for name in names:
            fronts = {
                objective: load_or_run_fronts(
                    name,
                    train,
                    budget,
                    cost_bps,
                    seed,
                    objective=objective,
                    cache_dir=cache_dir,
                )[1]
                for objective in ["volatility", "drawdown"]
            }
            row[f"{name}_size_2"] = len(fronts["volatility"])
            row[f"{name}_size_3"] = len(fronts["drawdown"])
            row[f"{name}_volume_3"] = hypervolume(fronts["drawdown"], "drawdown")
        front_rows.append(row)
        # Only the first optimizer's picks: scoring every point is the slow
        # part.
        _, picks = cell7_2_get_fold_picks(
            train,
            rf_train,
            name=names[0],
            budget=budget,
            cost_bps=cost_bps,
            seed=seed,
            cache_dir=cache_dir,
        )
        for label, pick in picks.items():
            pick_rows.append(
                {
                    "test_year": test_year,
                    "rule": label,
                    "rebal": pick["rebal"],
                    "max_drawdown": float(pick["max_drawdown"]),
                    **pick[tickers].astype(float).to_dict(),
                }
            )
    fronts_table = pd.DataFrame(front_rows).set_index("test_year")
    picks_table = pd.DataFrame(pick_rows).set_index(["test_year", "rule"])
    return fronts_table, picks_table


def cell7_2_get_summary(
    metrics: pd.DataFrame, daily: Dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Summarize each strategy over the test years of `evaluate_out_of_sample()`.

    :param metrics: the `metrics` of `evaluate_out_of_sample()`
    :param daily: its `daily`
    :return: one row per strategy, with the means over the test years of
        `sharpe` and `max_drawdown`, then `worst_drawdown`, the
        `max_drawdown()` of the whole chained path, and `final_wealth`, what
        $1 grows to over all the test years
    """
    summary = pd.DataFrame(
        {
            "sharpe": metrics["sharpe"].mean(),
            "max_drawdown": metrics["max_drawdown"].mean(),
            "worst_drawdown": pd.Series(
                {
                    name: max_drawdown(table["net"])
                    for name, table in daily.items()
                }
            ),
            "final_wealth": pd.Series(
                {
                    name: float((1 + table["net"]).prod())
                    for name, table in daily.items()
                }
            ),
        }
    )
    summary.index.name = "strategy"
    return summary


def cell7_2_plot_projections(
    front: pd.DataFrame,
    picks: Dict[str, pd.Series],
    test_year: int,
    *,
    num_train_years: int = NUM_TRAIN_YEARS,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot a three-loss front as three projections, each colored by the third.

    The drawdown is drawn as its depth, `-max_drawdown`, so that on every axis
    lower is better, except the return.

    :param front: a three-loss front of `run_optimizer()`
    :param picks: label -> a pick with `volatility`, `net_return`, and
        `max_drawdown`, e.g., from `cell7_2_get_fold_picks()`
    :param test_year: the fold of the front, for the title
    """
    hdbg.dassert_lte(len(picks), 3, "Expected at most three picks")
    values = {
        "volatility": front["volatility"],
        "net_return": front["net_return"],
        "depth": -front["max_drawdown"],
    }
    labels = {
        "volatility": "volatility, per year",
        "net_return": "net return, per year",
        "depth": "max drawdown depth",
    }
    panels = [
        ("volatility", "net_return", "depth"),
        ("depth", "net_return", "volatility"),
        ("volatility", "depth", "net_return"),
    ]
    pick_styles = [("tab:blue", "*"), ("darkorange", "X"), ("tab:red", "P")]
    fig, axes = plt.subplots(1, 3, figsize=figsize or (18, 5.5))
    for ax, (x, y, color) in zip(axes, panels):
        points = ax.scatter(
            values[x], values[y], c=values[color], s=14, cmap="viridis"
        )
        colorbar = fig.colorbar(points, ax=ax)
        colorbar.set_label(labels[color])
        colorbar.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        for (label, pick), (pick_color, marker) in zip(
            picks.items(), pick_styles
        ):
            pick_values = {
                "volatility": pick["volatility"],
                "net_return": pick["net_return"],
                "depth": -pick["max_drawdown"],
            }
            ax.scatter(
                pick_values[x],
                pick_values[y],
                s=200,
                color=pick_color,
                marker=marker,
                edgecolor="black",
                zorder=3,
                label=label,
            )
        ax.set_xlabel(labels[x])
        ax.set_ylabel(labels[y])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize="small")
    first_year = test_year - num_train_years
    fig.suptitle(
        f"The three-loss front of {first_year}-{test_year - 1} ({len(front)} "
        "points), seen from three sides"
    )
    fig.tight_layout()
    plt.show()


# #############################################################################
# nevergrad.API.ipynb
# #############################################################################

NEVERGRAD_REPO_URL = "https://github.com/facebookresearch/nevergrad/blob"


def get_nevergrad_link(obj: Any) -> str:
    """
    Return the GitHub link to the source of a Nevergrad object.

    The link points to the installed version, e.g.,
    `https://github.com/facebookresearch/nevergrad/blob/1.0.12/nevergrad/
    parametrization/data.py#L429`.
    """
    if not (inspect.isclass(obj) or inspect.isroutine(obj)):
        obj = type(obj)
    path = inspect.getsourcefile(obj)
    # The path inside the package, e.g., `nevergrad/parametrization/data.py`.
    root = os.path.dirname(os.path.dirname(ng.__file__))
    rel_path = os.path.relpath(path, root).replace(os.sep, "/")
    line = inspect.getsourcelines(obj)[1]
    return f"{NEVERGRAD_REPO_URL}/{ng.__version__}/{rel_path}#L{line}"


def print_nevergrad_info(obj: Any) -> None:
    """
    Print the public interface of a Nevergrad object and a link to its source.

    `hintros.print_obj_info()` doesn't work here: it links only to files of
    this repo, and listing a `Parameter` reads properties that raise before
    the parameter has a loss.
    """
    if inspect.isroutine(obj):
        summary = (inspect.getdoc(obj) or "").split("\n")[0]
        print(f"{obj.__qualname__}{inspect.signature(obj)}")
        print(f"    {summary}")
    else:
        cls = obj if inspect.isclass(obj) else type(obj)
        summary = (inspect.getdoc(cls) or "").split("\n")[0]
        names = [name for name in dir(cls) if not name.startswith("_")]
        # Read each attribute without evaluating it, since some properties raise.
        attrs = {name: inspect.getattr_static(cls, name, None) for name in names}
        methods = [
            name
            for name, attr in attrs.items()
            if inspect.isfunction(attr)
            or isinstance(attr, (staticmethod, classmethod))
        ]
        others = [name for name in names if name not in methods]
        print(f"{cls.__name__}: {summary}")
        for label, items in (("methods", methods), ("attributes", others)):
            print(
                textwrap.fill(
                    f"{label}: {', '.join(items)}",
                    width=80,
                    subsequent_indent="    ",
                )
            )
    print(get_nevergrad_link(obj))


def api_cell3_8_plot_best_loss(
    best_losses: Dict[str, List[float]],
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the best loss found so far against the number of evaluations.

    :param best_losses: optimizer name -> best loss after each evaluation
    """
    _, ax = plt.subplots(figsize=figsize or (8, 4))
    for name, best in best_losses.items():
        evaluations = np.arange(1, len(best) + 1)
        # A loss of exactly 0 can't be drawn on a log scale.
        ax.plot(evaluations, np.maximum(best, 1e-12), label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("best loss so far")
    ax.set_title("Same budget, same toy loss")
    ax.legend()
    plt.show()


def api_cell5_6_plot_fronts(
    fronts: Dict[str, pd.DataFrame],
    point_a: np.ndarray,
    point_b: np.ndarray,
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot Pareto fronts of the two-point problem against its true front.

    Minimizing the squared distances to `point_a` and to `point_b` has the
    segment from A to B as its best inputs.

    :param fronts: optimizer name -> front, with columns `x0`, `x1`, `f1`, `f2`
    """
    _, (ax_x, ax_f) = plt.subplots(1, 2, figsize=figsize or (11, 4.5))
    # The point A + t (B - A) is t |AB| from A and (1 - t) |AB| from B.
    t = np.linspace(0, 1, 101)
    squared = float(np.sum((point_b - point_a) ** 2))
    segment = point_a + np.outer(t, point_b - point_a)
    ax_x.plot(segment[:, 0], segment[:, 1], "k--", label="best inputs (A to B)")
    ax_f.plot(t**2 * squared, (1 - t) ** 2 * squared, "k--", label="true front")
    for name, front in fronts.items():
        label = f"{name} ({len(front)} points)"
        ax_x.scatter(front["x0"], front["x1"], s=12, label=label)
        ax_f.scatter(front["f1"], front["f2"], s=12, label=label)
    ax_x.set_title("Inputs: x")
    ax_x.set_xlabel("x0")
    ax_x.set_ylabel("x1")
    ax_f.set_title("Losses: both minimized")
    ax_f.set_xlabel("f1: squared distance to A")
    ax_f.set_ylabel("f2: squared distance to B")
    for ax in (ax_x, ax_f):
        ax.legend()
    plt.show()
