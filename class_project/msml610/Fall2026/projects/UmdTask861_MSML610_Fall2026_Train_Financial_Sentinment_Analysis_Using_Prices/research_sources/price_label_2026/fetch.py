#!/usr/bin/env python3
"""Fetch the inputs for the overnight-news event study.

news:  every Alpaca (Benzinga) news item published between the previous session's
       16:00 ET close and 09:25 ET on each trading day (known before the open).
bars:  daily OHLCV (split/dividend adjusted, SIP) for every symbol that appears,
       plus SPY, from 40 sessions before the first news day.

    python fetch.py news
    python fetch.py bars
"""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

OUT = Path(
    os.getenv("NEWS_ALPHA_DATA", Path.home() / "QuantLocal" / "news_alpha_data")
)  # outside iCloud-synced folders
NY = ZoneInfo("America/New_York")
FIRST, LAST = "2026-04-29", "2026-12-04"


class Client:
    def __init__(self, per_minute=180):
        key, secret = (
            os.environ["APCA_API_KEY_ID"],
            os.environ["APCA_API_SECRET_KEY"],
        )
        self.headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self.gap = 60.0 / per_minute
        self.lock = threading.Lock()
        self.next_at = 0.0

    def get(self, url, params):
        for attempt in range(8):
            with self.lock:
                wait = self.next_at - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self.next_at = time.monotonic() + self.gap
            try:
                r = requests.get(
                    url, headers=self.headers, params=params, timeout=(10, 30)
                )
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"failed {url} {params}")


def sessions(client):
    start = (pd.Timestamp(FIRST) - pd.Timedelta(days=70)).date().isoformat()
    cal = client.get(
        "https://paper-api.alpaca.markets/v2/calendar",
        {"start": start, "end": LAST},
    )
    return [pd.Timestamp(d["date"]).date() for d in cal]


def utc(day, t):
    return (
        datetime.combine(day, t, NY)
        .astimezone(ZoneInfo("UTC"))
        .strftime("%Y-%m-%dT%H:%M:%SZ")
    )


def fetch_window(client, prev_day, day):
    params = {
        "start": utc(prev_day, dtime(16, 0)),
        "end": utc(day, dtime(9, 25)),
        "limit": 50,
        "sort": "asc",
        "include_content": "false",
    }
    rows, token = [], None
    while True:
        if token:
            params["page_token"] = token
        data = client.get("https://data.alpaca.markets/v1beta1/news", params)
        for n in data.get("news", []):
            rows.append(
                {
                    "session": day.isoformat(),
                    "id": n["id"],
                    "created_at": n["created_at"],
                    "headline": n.get("headline") or "",
                    "summary": n.get("summary") or "",
                    "symbols": ",".join(n.get("symbols") or []),
                    "source": n.get("source") or "",
                }
            )
        token = data.get("next_page_token")
        if not token:
            return rows


def news():
    client = Client()
    days = sessions(client)
    pairs = [
        (days[i - 1], days[i])
        for i in range(1, len(days))
        if days[i].isoformat() >= FIRST
    ]
    part = OUT / "news_parts"
    part.mkdir(parents=True, exist_ok=True)
    todo = [
        p for p in pairs if not (part / f"{p[1].isoformat()}.parquet").exists()
    ]
    print(
        f"{len(pairs) - len(todo)} sessions cached, {len(todo)} to fetch",
        flush=True,
    )

    def one(p):
        rows = fetch_window(client, *p)
        pd.DataFrame(rows).to_parquet(
            part / f"{p[1].isoformat()}.parquet", index=False
        )
        return len(rows)

    with ThreadPoolExecutor(4) as pool:
        for i, n in enumerate(pool.map(one, todo), 1):
            if i % 10 == 0:
                print(f"{i}/{len(todo)} fetched", flush=True)
    df = pd.concat(
        [pd.read_parquet(f) for f in sorted(part.glob("*.parquet"))],
        ignore_index=True,
    )
    df = df.drop_duplicates(["session", "id"])
    df.to_parquet(OUT / "news.parquet", index=False)
    print("news items", len(df), "sessions", df.session.nunique())


def bars(
    news_file="news.parquet", out_file="bars.parquet", start=None, end=LAST
):
    client = Client()
    df = pd.read_parquet(OUT / news_file)
    syms = sorted(
        {
            s
            for x in df.symbols
            for s in x.split(",")
            if s and s.isalpha() and len(s) <= 5
        }
        | {"SPY"}
    )
    if start is None:
        start = sessions(client)[0].isoformat()
    frames = []
    for i in range(0, len(syms), 100):
        chunk = syms[i : i + 100]
        params = {
            "symbols": ",".join(chunk),
            "timeframe": "1Day",
            "start": start,
            "end": end,
            "adjustment": "all",
            "feed": "sip",
            "limit": 10000,
        }
        token = None
        while True:
            if token:
                params["page_token"] = token
            data = client.get(
                "https://data.alpaca.markets/v2/stocks/bars", params
            )
            for sym, bs in (data.get("bars") or {}).items():
                for b in bs:
                    frames.append(
                        (
                            sym,
                            b["t"][:10],
                            b["o"],
                            b["h"],
                            b["l"],
                            b["c"],
                            b["v"],
                        )
                    )
            token = data.get("next_page_token")
            if not token:
                break
        print(f"bars {min(i + 100, len(syms))}/{len(syms)}", flush=True)
    out = pd.DataFrame(
        frames,
        columns=["symbol", "date", "open", "high", "low", "close", "volume"],
    )
    out.to_parquet(OUT / out_file, index=False)
    print("bar rows", len(out), "symbols", out.symbol.nunique())


if __name__ == "__main__":
    if sys.argv[1] == "fbars":  # FNSPID era, 2015-11 (warm-up) to 2024-01
        bars(
            "fnspid_news.parquet",
            "fnspid_bars.parquet",
            "2015-11-01",
            "2024-01-31",
        )
    else:
        {"news": news, "bars": bars}[sys.argv[1]]()
