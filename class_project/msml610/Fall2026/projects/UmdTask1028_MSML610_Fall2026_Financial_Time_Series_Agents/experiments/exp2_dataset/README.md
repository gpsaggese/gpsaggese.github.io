# Experiment 2 Historical Dataset: SPY, 2019 to 2024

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
