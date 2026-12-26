#!/usr/bin/env python3
"""Turn overnight news + daily bars into one row per (symbol, session) event.

Features use only information available by 09:25 ET on the session (no same-day
open). The label is the market-relative open-to-close return, which is what a
market-on-open buy and market-on-close sell would earn.

`make_events` is shared by the research backtest and the live daily forecast
(daily_inplay.py), so both compute features identically.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(
    os.getenv("NEWS_ALPHA_DATA", Path.home() / "QuantLocal" / "news_alpha_data")
)  # outside iCloud-synced folders
MIN_PRICE, MIN_ADV = 5.0, 20e6
PRICE_FEATURES = [
    "ret1",
    "ret5",
    "ret20",
    "vol20",
    "log_adv",
    "vol_ratio1",
    "ret1_z",
    "n_items",
    "n_sources",
    "news_surprise",
    "spy_ret1",
]


def make_events(news, bars, require_label=True, headline_only=False):
    news = news.copy()
    news["syms"] = news.symbols.str.split(",")
    news = (
        news[news.syms.map(len).between(1, 2)]
        .explode("syms")
        .rename(columns={"syms": "symbol"})
    )
    news = news[news.symbol.str.isalpha() & (news.symbol.str.len() <= 5)]
    news["text"] = (
        news.headline.str.strip()
        if headline_only
        else (
            news.headline.str.strip()
            + ". "
            + news.summary.str.strip().str[:300]
        ).str.strip(". ")
    )
    news = news.sort_values("created_at").drop_duplicates(
        ["symbol", "session", "headline"]
    )
    ev = (
        news.groupby(["symbol", "session"])
        .agg(
            n_items=("id", "size"),
            n_sources=("source", "nunique"),
            last_at=("created_at", "max"),
            headline=("headline", "last"),
            text=(
                "text",
                lambda t: " | ".join(list(t)[-6:]),
            ),  # latest six items
        )
        .reset_index()
    )

    bars = bars.sort_values(["symbol", "date"]).copy()
    g = bars.groupby("symbol", group_keys=False)
    bars["prev_close"] = g.close.shift(1)
    bars["ret_cc"] = bars.close / bars.prev_close - 1
    g = bars.groupby("symbol", group_keys=False)
    bars["ret1"] = g.ret_cc.shift(
        1
    )  # yesterday's close-to-close, known at 09:25
    bars["ret5"] = g.close.shift(1) / g.close.shift(6) - 1
    bars["ret20"] = g.close.shift(1) / g.close.shift(21) - 1
    bars["vol20"] = g.ret_cc.transform(
        lambda r: r.shift(1).rolling(20, min_periods=15).std()
    )
    bars["dv"] = bars.close * bars.volume
    bars["adv20"] = g.dv.transform(
        lambda d: d.shift(1).rolling(20, min_periods=15).mean()
    )
    bars["vol_ratio1"] = g.dv.shift(1) / bars.adv20
    bars["oc"] = bars.close / bars.open - 1
    bars["gap"] = (
        bars.open / bars.prev_close - 1
    )  # NOT known at 09:25; diagnostics only
    spy = (
        bars[bars.symbol == "SPY"]
        .set_index("date")[["oc", "ret1"]]
        .rename(columns={"oc": "spy_oc", "ret1": "spy_ret1"})
    )
    bars = bars.join(spy, on="date")
    bars["y"] = bars.oc - bars.spy_oc

    df = ev.merge(
        bars,
        left_on=["symbol", "session"],
        right_on=["symbol", "date"],
        how="inner",
    )
    keep = (
        (df.prev_close >= MIN_PRICE)
        & (df.adv20 >= MIN_ADV)
        & df.vol20.notna()
        & (df.symbol != "SPY")
    )
    if require_label:
        keep &= df.y.notna()
    df = df[keep]
    # How busy is the symbol's news flow usually (abnormal attention).
    counts = ev.pivot_table(
        index="session", columns="symbol", values="n_items", aggfunc="sum"
    ).fillna(0)
    base = counts.shift(1).rolling(20, min_periods=5).mean()
    att = (counts / (base + 0.5)).stack().rename("news_surprise").reset_index()
    df = df.merge(att, on=["session", "symbol"], how="left")
    df["log_adv"] = np.log(df.adv20)
    df["ret1_z"] = df.ret1 / df.vol20
    return df.sort_values(["session", "symbol"]).reset_index(drop=True)


def main():
    df = make_events(
        pd.read_parquet(DATA / "news.parquet"),
        pd.read_parquet(DATA / "bars.parquet"),
    )
    df.to_parquet(DATA / "events.parquet", index=False)
    print(
        "events",
        len(df),
        "sessions",
        df.session.nunique(),
        "symbols",
        df.symbol.nunique(),
    )
    print(df.groupby("session").size().describe().round(1).to_dict())


if __name__ == "__main__":
    main()
