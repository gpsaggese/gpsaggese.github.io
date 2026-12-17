# Experiment 2 Historical Dataset: SPY, 2019 to 2024

- Status on 2026-12-17: **source chosen, file still not acquired**; the
  calendar is independently validated, the freeze pipeline is ready, and the
  synthetic instances and the historical windows are fixed (see "Overnight Work
  of 2026-12-17")
- Status on 2026-12-16: **source chosen, file not yet acquired**
  - The CSV endpoint of the source answers automated clients with a browser
    verification page, so the coordinator did not download it; it needs one manual
    download by the user (see "Acquisition")
- Decisions: `D76` (scope), `D80` (source and price convention)
- All data files stay private in `~/.local/share/fin_ts_agents/exp2_private/spy/`:
  the source terms forbid redistribution without consent

## Sources Checked

| Source                    | Zero cost | OHLCV | Adjusted | Dividend events       | Terms checked                                          | Outcome                                  |
| :------------------------ | :-------- | :---- | :------- | :-------------------- | :----------------------------------------------------- | :--------------------------------------- |
| Stooq (`spy.us`)          | yes       | yes   | yes      | yes, with divisors    | `stooq.com/terms.html` 5.3: no redistribution without consent | chosen; CSV behind a browser check      |
| Yahoo Finance             | partly    | yes   | yes      | yes                   | Yahoo terms: no automated collection outside its APIs  | not used: no sanctioned zero-cost route |
| State Street (SPY sponsor) | yes      | no    | no       | yes, official         | not read                                               | reference only                           |
| Tiingo, Alpha Vantage     | free key  | yes   | yes      | yes                   | not read                                               | not used: needs an account               |

## Source Facts Read on 2026-12-16

- The Stooq daily history of `spy.us` is backward adjusted for dividends by
  default
  - E.g., the close of 2019-12-31 shows as `292.624`
  - The "skip dividends" option did not change the US prices
- The Stooq operations page lists 86 SPY events since 2005, all dividends, each
  with an ex-date, an amount, and a divisor
  - No split
  - 24 dividends fall in 2019 to 2024
  - The 32 events from 2018-12-21 to 2026-09-18 are saved privately in
    `stooq_spy_operations_20261216.csv`, SHA-256 `906ba612...`

## Price Convention

- Every return, risk, and volatility task uses one price: the dividend-adjusted
  close of the source, as `close`, for synthetic-versus-historical matched tasks
  and for the new historical tasks alike
  - No other adjustment is applied, so no adjustment is applied twice
- The source method is multiplicative and backward:
  - `adj_t = raw_t / prod(divisor_e)` over every ex-date `e` after `t`
  - `divisor_e = 1 / (1 - D_e / P_{e-1})`
- Check of the method on the read values:
  - The product of the 27 divisors after 2019-12-31 is 1.099898
  - It maps `292.624` back to a raw close of `321.856`, the commonly reported
    close of that day
  - The 2019-12-20 divisor, `1.00491654`, equals `1 / (1 - 1.570 / 320.90)`
- A later dividend multiplies every earlier adjusted price by the same constant,
  so returns within 2019 to 2024 do not depend on the download date
  - Only the price level does, which is why the file is frozen with its SHA-256

## Acquisition

1. The user opens
   `https://stooq.com/q/d/?s=spy.us&i=d&f=20190101&t=20241231` in a browser and
   clicks "Download data in csv file..."
2. The coordinator copies the file into
   `exp2_private/spy/download_stooq_<date>/`, unchanged, and records its SHA-256
3. `fin_ts_agents_historical.py --validate_only` checks:
   - 1,510 NYSE sessions, as 252 / 253 / 252 / 251 / 250 / 252 per year
   - Missing and duplicate dates
   - Invalid prices, OHLC consistency, and volume
4. The frozen file `spy_2019_2024.csv` adds:
   - The raw close, rebuilt from the divisors
   - The ex-date dividend of each row
   - It gets its own SHA-256 before any task uses it

## Validation Still to Run

- The rebuilt raw closes against independent raw closes, if the user also
  approves the sponsor's official price history
- The ex-date check: no adjusted return shows a drop of the dividend size

## Overnight Work of 2026-12-17

- Decision: `D86`
- **yfinance rejected** before any install or request
  - The Yahoo Terms of Service, last updated 2026-12-11, forbid access to or
    collection of data "using any automated means" without Yahoo's express
    prior permission; the yfinance README refers its users to the Yahoo terms
    for their right to use the data
  - The open-source licence of yfinance grants no right to the data
- **No other legitimate zero-cost source** with programmatic access and no
  account: Tiingo, Alpha Vantage, and similar APIs need an account (not
  approved); the Stooq CSV endpoint still needs the browser check of `D80`; no
  SPY file is in `~/Downloads`
- **Independent validation source**: the State Street SPY NAV history,
  `navhist-us-en-spy.xlsx`, fetched once from the fund's public file link
  - Private copy: `exp2_private/spy/ssga_20261217/`, SHA-256 `79e58db5...`
  - It lists 1,510 NAV dates from 2019-01-02 to 2024-12-31: 252, 253, 252, 251,
    250, 252 per year, no duplicate, no weekend date
  - The dates are identical to the NYSE calendar of
    `fin_ts_agents_historical.get_expected_sessions()`, 1,510 of 1,510
- **Freeze pipeline**: `fin_ts_agents_freeze_stooq.py` turns the manual
  download into the frozen file
  - It rebuilds the raw OHLC from the source's divisors, keeps the source's
    adjusted close as `adj_close`, adds `dividend` and `split_factor`, and
    refuses any event that is not a dividend
  - It runs `validate()` of the adapter, checks each divisor against the raw
    close before its ex-date, computes the return statistics, and compares the
    raw close with the NAV: a missing or extra dividend shifts the median gap by
    about 0.3%, above its bound of 0.1%
  - Command, once the user saves the download into
    `exp2_private/spy/download_stooq_<date>/`:
    ```bash
    > python fin_ts_agents_freeze_stooq.py \
        --stooq_csv <PRIVATE>/spy/download_stooq_<date>/spy_us_d.csv \
        --operations_csv <PRIVATE>/spy/stooq_spy_operations_<date>.csv \
        --nav_csv <PRIVATE>/spy/ssga_20261217/nav_2003_2026.csv \
        --out_dir <PRIVATE>/spy/frozen
    ```
  - The event list must cover every dividend up to the download date: save the
    operations page again on the day of the download
- **Synthetic instances** of the 6 Experiment 1 cases and `FTS-09A`, from the
  private seed of `D76`, unchanged
  - Private dir `exp2_private/synthetic/data/`; `data_version` `200f15bb2d82`;
    `manifest.json` SHA-256 `887e1eb5...`
- **Historical windows** of `FTS-01A` and `FTS-03A`, fixed by a rule before any
  price is read
  - Consecutive, non-overlapping sessions of 2019 to 2024, visible first, with
    the row counts of the synthetic variants; no market event was used
  - The rule and the windows stay private, as they identify unpublished
    instances: `exp2_private/historical/`, windows file SHA-256 `83c886fa...`
  - `FTS-09A` and `FTS-07A` need conditions on the prices (`D77`, `D82`): their
    windows are chosen by a scan rule once the frozen file exists
- **Limitation**: SPY prices of 2019 to 2024 are public and may be in the
  training data of a model, so the historical instances test familiar data, not
  unseen data

