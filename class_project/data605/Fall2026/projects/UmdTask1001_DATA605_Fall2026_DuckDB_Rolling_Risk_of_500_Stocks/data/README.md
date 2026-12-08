# Data

## Sources
- `sp500_constituents.csv` (committed): ticker, name, GICS sector, and date
  added of the S&P 500 members, from
  [datasets/s-and-p-500-companies](https://github.com/datasets/s-and-p-500-companies),
  which is built from the
  [Wikipedia list](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)
  - It is a snapshot of today's members, which is the source of the
    survivorship bias discussed in `duckdb.example.ipynb`
- Daily bars for 2015-01-01 to 2024-12-31 of every member and of `SPY`, from
  [yfinance](https://github.com/ranaroussi/yfinance) with `auto_adjust=False`
  so that both `close` and `adj_close` are kept
- VIX close, series [`VIXCLS`](https://fred.stlouisfed.org/series/VIXCLS)
  from FRED, with Yahoo's `^VIX` as a fallback

## Layout (generated, git-ignored)
- `prices_csv/<ticker>.csv`: one file per ticker, columns `date`, `ticker`,
  `open`, `high`, `low`, `close`, `adj_close`, `volume`; share classes use
  Yahoo's dash in the file name (`BRK-B.csv`) and S&P's dot in the `ticker`
  column (`BRK.B`)
- `vix.csv`: `date`, `vix_close`, market holidays dropped
- `prices.parquet`: all tickers, sorted by ticker and date, zstd
- `risk.duckdb`: tables `prices` and `vix`
- `data_source.txt`: `yfinance` or `synthetic`
- `api_demo/`: the small synthetic market of `duckdb.API.ipynb`

## Caching
- `utils.prepare_data()` skips the tickers already on disk, so a second run
  is offline; delete `prices_csv/` to download again
- If Yahoo cannot be reached, it generates a synthetic market with the same
  schema instead, and a later `yfinance` run replaces it
