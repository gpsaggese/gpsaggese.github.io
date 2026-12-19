# Data and module contract

The canonical panel is rebuilt from the frozen sources by
`scripts/run_data_pipeline.py`. Retrieval steps and the data checkpoint are in
`data/README.md`; source hashes and the reference scale are in
`data/manifest.json`. Observation-level data stays local and ignored by Git.

## Canonical monthly table

One row per calendar month. `month` is a unique ISO month-start date, sorted
ascending. Monthly return includes that month's trading days; document exactly
how prices, distributions and month boundaries are handled.

| Column | Unit / meaning |
| --- | --- |
| month | ISO date YYYY-MM-01; unique join key |
| supply_news_shock | Source monthly structural shock; original documented units |
| shock_sd | Shock standardized using a declared, frozen sample and scale |
| dal_return_pct, ual_return_pct, luv_return_pct | Adjusted monthly equity returns in percent |
| portfolio_return_pct | Equal-weight monthly return of the fixed primary universe |
| wti_price_usd | Monthly aggregation of daily WTI; descriptive input |
| lag_* | Explicitly named pre-treatment controls and lags, with timing documented |

## Verified shock-source input

The official `oilSupplyNewsShocks_2025M12.xlsx` vintage has four sheets. The
`Monthly` sheet contains 612 consecutive observations from 1975M01 through
2025M12 with columns `Date`, `Oil supply surprise series`, and `Oil supply news shock`; the inspected sheet has no missing cells or duplicate months. Use the
`Oil supply news shock` column for the working treatment. Keep its publisher
values unchanged. A positive shock represents adverse supply news that raises
the real oil price under the paper's convention. Section 3.2 and Appendix C.1
of the author's manuscript explain the normalization; the project reports
responses in its frozen full-panel SD units. See `data/README.md` for citations. The
separate `Monthly (pre-Covid)` sheet ends at 2019M12 and is for a pre-COVID
comparison, not the full-sample baseline. See `data/manifest.json` for the
retrieval details and checksum. The workbook itself stays outside Git.

`scripts/prepare_shock_data.py` writes the source-only table with
`month`, `oil_supply_surprise_series`, and `supply_news_shock`. It checks the
input checksum and source schema before writing. This artifact is local under
the ignored `data/processed/` folder and is not a completed analysis dataset.

`scripts/prepare_wti_context.py` adds the FRED/EIA daily WTI series as an
arithmetic monthly mean and writes a local context table for 2008-01 through
2025-12 (216 overlapping months). The source has 234 missing daily calendar
rows, which are not interpolated, plus a real negative value on 2020-04-20;
that observation is retained. WTI is descriptive context, with no log transform.
The joined table still lacks airline returns and cannot estimate the project
outcome.

`scripts/prepare_airline_prices.py` retrieves Tiingo EOD data for DAL, UAL and
LUV using a personal `TIINGO_TOKEN` environment variable. It uses `adjClose`,
which Tiingo documents as adjusted for dividends and splits. It selects the
last observed trading close in each calendar month and computes simple monthly
total returns as 100 times the adjusted-close ratio minus one. The script checks
consecutive price months and matching observed daily dates across tickers
before calculating returns. December 2007 provides the initial price for
January 2008. `--from-cache` checks the local snapshot hashes without a token.
The default target produces 216 return months, and a gap stops the build. The raw snapshots and
derived table remain local and ignored by Git; do not redistribute them under
Tiingo's free "Internal Use Only" plan. Each collaborator should follow the
provider's current terms and use their own token.

`scripts/prepare_airline_panel.py` joins the three airline return series with
the shock/WTI context. The current frozen sample has 216 consecutive, complete
months, 2008-01 through 2025-12. `shock_sd` uses the frozen full-panel mean
(0.00859175834521365 source units) and sample SD (0.6781445390347292 source
units, ddof=1). `portfolio_return_pct` is the arithmetic mean of the three
airline monthly total returns, equivalent to rebalancing to equal weights each
month. This normalization and portfolio definition must stay fixed for the
primary estimates and subsample comparisons. Zero on the standardized scale
represents the full-panel source-shock mean, not a recorded source zero.
The builder reads the frozen constants from the manifest and rejects a
shortened primary sample instead of silently changing its scale.

Keep original units in the raw snapshot and conversions in documented functions.
Store source-specific tables separately before joining. Declare return formula,
portfolio weighting, month convention and lagging policy in the manifest.

## Implemented validation

`validate_dataset(data, config=None)` requires the canonical columns, unique
sorted ISO month-start keys, consecutive months, finite values, valid simple
returns and correct equal-weight portfolio arithmetic. WTI may be zero or
negative. `shock_mean` and `shock_sd` in config verify the declared scale;
`sample_start`, `sample_end` and `n_months` verify the requested coverage.
An intentionally restricted sample can set `consecutive=False`, which records
calendar gaps without reinterpreting adjacent rows as adjacent months. Future
lag and outcome construction must still respect calendar time.

## Shared analysis interfaces

```python
load_sources(config) -> dict[str, pandas.DataFrame]
build_monthly_dataset(sources, config) -> pandas.DataFrame
validate_dataset(data, config) -> dict
build_causal_graph(config) -> str
estimate_effects(data, config) -> pandas.DataFrame
run_robustness(data, config) -> tuple[pandas.DataFrame, pandas.DataFrame]
write_results(estimates, robustness, output_dir) -> dict
```

Each function must work without a notebook-global variable or a personal path.
Pass configuration explicitly. Validate data before estimating effects. The same
interfaces support synthetic tests and real data; all synthetic artifacts must
be labeled synthetic and stored separately from empirical results.

## Output contracts

`estimates.csv`: outcome, horizon_months, treatment_contrast, method, estimate,
ci_lower, ci_upper, confidence_level, n_months, sample_start, sample_end,
covariate_spec, data_manifest_id, inference_method.

`robustness.csv`: check_name, baseline_spec, alternative_spec, estimate,
ci_lower, ci_upper, n_months, result_interpretation, data_manifest_id.
The specification fields state the outcome, horizon, and inference settings.
Intervals are blank for the random-common-cause check, which reports the mean
estimate across refutation draws.

`hidden_confounding.csv`: horizon_months, shock_partial_r2, return_partial_r2,
baseline_estimate, bias_magnitude_pp, effect_lower_pp, effect_upper_pp. These
are point-estimate bounds under hypothetical confounding. The accompanying
`hidden_confounding.png` shows the potential bias and the zero-effect threshold.

`manifest.json`: source URL/identifier, retrieval timestamp, source vintage or
commit, file checksum, columns, units, actual coverage, missing-value policy,
exclusions, transformations, license/attribution and environment/config version.

No random row splitting for the primary time-series analysis. Do not forward-fill
returns, use future data in controls, or interpret missing shock observations as
zero without a source-supported rule.
