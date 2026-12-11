"""
Unit tests of `duckdb_utils.py` on a small synthetic market, without network.

Import as:

import class_project.data605.Fall2026.projects.UmdTask1001_DATA605_Fall2026_DuckDB_Rolling_Risk_of_500_Stocks.test.test_duckdb_utils as cdfpdtdu
"""

import os
import sys

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import duckdb_utils as utils  # noqa: E402


@pytest.fixture(scope="module")
def market() -> dict:
    """
    Build 15 synthetic stocks plus SPY for 2023-2024, registered on a connection.

    :return: connection, the prices source name, the VIX source name, and the
        prices as a pandas frame
    """
    members = utils.load_constituents()
    prices, vix = utils.generate_synthetic_market(
        members, n_tickers=15, start="2023-01-01", end="2024-12-31", seed=1
    )
    con = duckdb.connect()
    con.register("prices_df", prices)
    con.execute(
        "CREATE TABLE prices AS SELECT date::DATE AS date, * EXCLUDE (date) FROM prices_df"
    )
    con.register("vix_df", vix)
    con.execute(
        "CREATE TABLE vix AS SELECT date::DATE AS date, vix_close FROM vix_df"
    )
    return {"con": con, "src": "prices", "vix": "vix", "prices": prices}


def test_returns_match_pandas(market: dict) -> None:
    """
    The `LAG` returns equal pandas `pct_change` within 1e-9.
    """
    diff = utils.max_abs_diff_returns_vs_pandas(market["con"], market["src"])
    assert diff < 1e-9


def test_rolling_risk_matches_pandas_and_polars(market: dict) -> None:
    """
    DuckDB, pandas, and Polars agree on the volatility and the drawdown.
    """
    con = market["con"]
    duck = con.sql(utils.rolling_risk_sql(market["src"])).df()
    prices = con.sql(f"SELECT * FROM {market['src']}").df()
    for other in (
        utils.rolling_risk_pandas(prices),
        utils.rolling_risk_polars(pl.from_pandas(prices)).to_pandas(),
    ):
        diffs = utils.max_abs_diff_risk(duck, other)
        assert diffs["vol_21d"] < 1e-9
        assert diffs["drawdown"] < 1e-12


def test_rolling_risk_properties(market: dict) -> None:
    """
    The drawdown is in [-1, 0], and the first 21 rows of a ticker have no volatility.
    """
    risk = market["con"].sql(utils.rolling_risk_sql(market["src"])).df()
    assert risk["drawdown"].between(-1, 0).all()
    first = risk.sort_values("date").groupby("ticker").head(utils.VOL_WINDOW)
    assert first["vol_21d"].isna().all()
    rest = risk.drop(first.index)
    assert rest["vol_21d"].notna().all()


def test_asof_join_has_no_lookahead(market: dict) -> None:
    """
    Every return gets a VIX date strictly before its own date.
    """
    joined = (
        market["con"].sql(utils.vix_asof_sql(market["src"], market["vix"])).df()
    )
    assert utils.count_lookahead_rows(joined) == 0
    # The non-strict join does look ahead, so the check is not vacuous.
    leaky_sql = utils.vix_asof_sql(market["src"], market["vix"]).replace(
        "r.date > v.date", "r.date >= v.date"
    )
    leaky = market["con"].sql(leaky_sql).df()
    assert utils.count_lookahead_rows(leaky) > 0


def test_vix_buckets_cover_all_rows(market: dict) -> None:
    """
    The buckets partition the joined rows of the members.
    """
    con = market["con"]
    buckets = con.sql(utils.vix_bucket_sql(market["src"], market["vix"])).df()
    n_joined = con.sql(
        f"SELECT count(*) FROM ({utils.vix_asof_sql(market['src'], market['vix'])}) "
        f"WHERE ticker <> '{utils.MARKET_TICKER}'"
    ).fetchall()[0][0]
    assert buckets["n_obs"].sum() == n_joined


def test_monthly_rank_orders_by_volatility(market: dict) -> None:
    """
    Rank 1 of each month is the stock with the highest volatility.
    """
    ranks = market["con"].sql(utils.monthly_vol_rank_sql(market["src"])).df()
    top = ranks[ranks["vol_rank"] == 1].set_index("month")["vol"]
    assert np.allclose(top, ranks.groupby("month")["vol"].max().loc[top.index])


def test_rolling_beta_matches_numpy(market: dict) -> None:
    """
    `REGR_SLOPE` over the last 63 days equals Cov(r, r_m) / Var(r_m).
    """
    con = market["con"]
    beta = con.sql(utils.rolling_beta_sql(market["src"])).df()
    ticker = beta["ticker"].iloc[0]
    last = beta[beta["ticker"] == ticker].sort_values("date").iloc[-1]
    rets = con.sql(utils.returns_sql(market["src"])).df()
    wide = rets.pivot(index="date", columns="ticker", values="ret").dropna(
        subset=[ticker, utils.MARKET_TICKER]
    )
    window = wide.loc[: last["date"]].tail(utils.BETA_WINDOW)
    cov = np.cov(window[ticker], window[utils.MARKET_TICKER])
    assert abs(last["beta"] - cov[0, 1] / cov[1, 1]) < 1e-9


def test_describe_ranking() -> None:
    """
    The ranking sentence lists the best first with ratios for the others.
    """
    df = pd.DataFrame({"engine": ["a", "b", "c"], "t": [2.0, 1.0, 4.0]})
    out = utils.describe_ranking(df, label_col="engine", value_col="t", unit="s")
    assert out == "b 1.00 s, then a (2.0x), c (4.0x)"
