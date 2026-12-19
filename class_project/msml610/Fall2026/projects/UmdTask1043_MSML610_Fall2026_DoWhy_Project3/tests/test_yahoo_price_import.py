import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.prepare_yahoo_prices import MONTHS, read_prices


class YahooPriceImportTests(unittest.TestCase):
    def write_history(self, directory: str, months: list[str]) -> Path:
        path = Path(directory) / "DAL.html"
        rows = []
        for month in reversed(months):
            label = date.fromisoformat(month).strftime("%b %d, %Y")
            rows.append(
                f"<tr><td>{label}</td><td>10.00</td><td>11.00</td>"
                "<td>9.00</td><td>10.50</td><td><span>10.25</span></td><td>100</td></tr>"
            )
        path.write_text(
            "<table><tr><th>Date</th><th>Open</th><th>High</th><th>Low</th>"
            "<th>Close</th><th>Adj Close</th><th>Volume</th></tr>"
            "<tr><td>Dec 15, 2025</td><td colspan='6'>Dividend</td></tr>"
            + "".join(rows)
            + "</table>",
            encoding="utf-8",
        )
        return path

    def test_uses_adjusted_close_and_skips_dividend_rows(self):
        with TemporaryDirectory() as directory:
            prices = read_prices(self.write_history(directory, MONTHS))
        self.assertEqual(sorted(prices), MONTHS)
        self.assertEqual(prices["2025-12-01"], "10.25")

    def test_rejects_a_missing_month(self):
        with TemporaryDirectory() as directory:
            path = self.write_history(directory, MONTHS[:-1])
            with self.assertRaisesRegex(ValueError, "expected all 217 months"):
                read_prices(path)
