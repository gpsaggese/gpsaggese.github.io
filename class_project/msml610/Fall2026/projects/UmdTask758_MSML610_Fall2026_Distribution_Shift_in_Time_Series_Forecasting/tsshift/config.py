"""
Paths and series of the datasets.

Import as:

import tsshift.config as tconfig
"""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"

BALANCING_AUTHORITIES = (
    "PJM", "MISO", "ERCO", "CISO", "NYIS", "ISNE",
    "SWPP", "BPAT", "DUK", "FPL", "SOCO", "TVA",
)  # fmt: skip
TICKERS = (
    "SPY", "QQQ", "IWM", "EFA", "EEM", "TLT",
    "GLD", "USO", "XLE", "XLF", "AAPL", "JPM",
)  # fmt: skip
STATIONS = {
    "DCA": "USW00013743", "NYC": "USW00094728", "ORD": "USW00094846",
    "LAX": "USW00023174", "MIA": "USW00012839", "DEN": "USW00003017",
    "SEA": "USW00024233", "PHX": "USW00023183", "ATL": "USW00013874",
    "BOS": "USW00014739", "MSP": "USW00014922", "IAH": "USW00012960",
}  # fmt: skip
