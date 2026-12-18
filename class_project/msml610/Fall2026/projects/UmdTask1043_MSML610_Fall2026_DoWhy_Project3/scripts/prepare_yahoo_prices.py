"""Extract monthly adjusted closes from saved Yahoo Finance history pages."""

from __future__ import annotations

import csv
import re
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path


PRICE_DIR = Path(__file__).resolve().parents[1] / "data/raw/market/yahoo"
TICKERS = ("DAL", "UAL", "LUV")
MONTHS = [f"{year:04}-{month:02}-01" for year in range(2007, 2026) for month in range(1, 13)][11:]
PRICE_PATTERN = re.compile(r"\d+(?:,\d{3})*\.\d{2}")


class HistoryTables(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self.table: list[list[str]] | None = None
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs) -> None:
        if tag == "table":
            self.table = []
        elif tag == "tr" and self.table is not None:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []

    def handle_data(self, data) -> None:
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag) -> None:
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            self.tables.append(self.table)
            self.table = None


def read_prices(path: Path) -> dict[str, str]:
    parser = HistoryTables()
    parser.feed(path.read_text(encoding="utf-8"))
    for table in parser.tables:
        if not table:
            continue
        header = table[0]
        adjusted = [index for index, name in enumerate(header) if name.startswith("Adj Close")]
        if not adjusted or not header[0].startswith("Date"):
            continue
        prices = {}
        for row in table[1:]:
            if len(row) != len(header):
                continue
            day = datetime.strptime(row[0], "%b %d, %Y")
            price = row[adjusted[0]]
            month = day.strftime("%Y-%m-%d")
            if day.day != 1 or month in prices or not PRICE_PATTERN.fullmatch(price) or float(price.replace(",", "")) <= 0:
                raise ValueError(f"{path.name}: invalid monthly adjusted close for {row[0]}")
            prices[month] = price.replace(",", "")
        if sorted(prices) != MONTHS:
            raise ValueError(f"{path.name}: expected all 217 months from Dec 2007 through Dec 2025")
        return prices
    raise ValueError(f"{path.name}: could not find the adjusted-close history table")


def main() -> None:
    prices = [read_prices(PRICE_DIR / f"{ticker}.html") for ticker in TICKERS]
    with (PRICE_DIR / "adjusted_monthly.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("month", *TICKERS))
        writer.writerows((month, *(series[month] for series in prices)) for month in MONTHS)


if __name__ == "__main__":
    main()
