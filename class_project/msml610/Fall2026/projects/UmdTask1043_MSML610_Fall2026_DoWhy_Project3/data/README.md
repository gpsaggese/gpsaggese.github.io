# Monthly data

The main panel has one row per month from January 2008 through December 2025.
It combines Känzig's monthly oil supply news shock, adjusted returns for DAL,
UAL and LUV, and monthly WTI prices. The source snapshot and expected hashes
are recorded in `manifest.json`. Keep downloaded data and derived returns in
the ignored `data/raw/` and `data/processed/` directories.

## Sources

| Input | Source | Definition |
| --- | --- | --- |
| Supply news shock | [Känzig's data repository](https://github.com/dkaenzig/oilsupplynews) | `oilSupplyNewsShocks_2025M12.xlsx`, `Monthly`, `Oil supply news shock`; preserve publisher values |
| Airline prices | [Tiingo EOD](https://www.tiingo.com/documentation/end-of-day) | Daily `adjClose`, adjusted for splits and dividends; last observed trading close each month |
| WTI | [FRED DCOILWTICO](https://fred.stlouisfed.org/series/DCOILWTICO) | Dollars per barrel; arithmetic monthly mean of available daily values |

The workbook's separate supply-surprise column is not the treatment. Its
monthly news-shock series is extracted from the published VAR. Cite Känzig
(2021), *The Macroeconomic Effects of Oil Supply News: Evidence from OPEC
Announcements*, American Economic Review, 111(4), 1092–1125,
[doi:10.1257/aer.20190964](https://doi.org/10.1257/aer.20190964).
The data repository licenses these shocks under CC BY 4.0.

A positive structural shock raises oil prices and represents adverse news
about future supply. The [author's manuscript](https://dkaenzig.github.io/diegokaenzig.com/Papers/kaenzig_oilsupplynews.pdf),
Section 3.2 and Appendix C.1, explains the sign and normalization. The paper
reports responses scaled to a 10 percent oil-price increase. We retain the
workbook values and use our fixed panel SD for reporting; this does not make
our treatment a dollar change in WTI. The repository README does not separately
document a new normalization for the 2025M12 workbook.

For WTI, retain the negative daily observation on April 20, 2020. Missing daily
values remain missing and do not enter the monthly mean. Do not interpolate
or take logs of WTI. Equity adjusted closes must be positive and finite.

## Retrieve inputs

Run from the repository root:

```bash
mkdir -p data/raw/market
curl --fail --location \
  https://raw.githubusercontent.com/dkaenzig/oilsupplynews/master/oilSupplyNewsShocks_2025M12.xlsx \
  --output data/raw/oilSupplyNewsShocks_2025M12.xlsx
curl --fail --location \
  'https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO&cosd=2008-01-01&coed=2025-12-31' \
  --output data/raw/market/DCOILWTICO_daily.csv
```

Both preparation scripts check their source hashes against the manifest.
If a provider revises a file, keep the existing snapshot and investigate the
change. A new vintage requires an explicit manifest update and another run.

Each teammate needs authorized Tiingo access and their own token. Review the
provider's current use terms; do not commit or redistribute raw prices or
observation-level derived returns. The documented alternative is eligible
UMD Smith School WRDS/CRSP access, with a separately documented return adapter.

The following hidden prompt is for zsh. It passes the token through the
environment without putting its value in a command or project file:

```bash
read -s 'TIINGO_TOKEN?Tiingo token: '; export TIINGO_TOKEN; echo
docker run --rm -e TIINGO_TOKEN -v "$PWD:/app" -w /app \
  group30-dowhy:data-validation \
  python scripts/prepare_airline_prices.py --start 2007-12-01 --end 2025-12-31
unset TIINGO_TOKEN
```

The downloader refuses to overwrite existing airline snapshots. Use
`--from-cache` to rebuild from the frozen files. To inspect a new download,
use another `--raw-dir` and `--output` and review the new hashes and coverage
before replacing the study snapshot. Provider revisions may prevent an
independent download from matching the frozen hashes exactly.

## Rebuild and validate

Build the image once. With the verified raw files in place, the pipeline
needs no token or network connection:

```bash
docker build -t group30-dowhy:data-validation .
docker run --rm --network none -e MPLCONFIGDIR=/tmp/matplotlib \
  -v "$PWD:/app" -w /app group30-dowhy:data-validation \
  python scripts/run_data_pipeline.py
docker run --rm --network none -v "$PWD:/app" -w /app \
  group30-dowhy:data-validation python -m unittest discover -s tests -v
```

The pipeline runs these steps in order:

1. `prepare_shock_data.py`: check workbook hash, sheet, columns and monthly coverage.
2. `prepare_wti_context.py`: check WTI hash and aggregate available daily values.
3. `prepare_airline_prices.py --from-cache`: check all three snapshot hashes,
   daily-date alignment, positive finite prices and consecutive price months.
4. `prepare_airline_panel.py`: join the sources, apply the frozen shock scale,
   construct the portfolio and validate the declared 216-month sample.
5. `describe_airline_panel.py`: write descriptive summaries, comparisons and a plot.

These scripts can also run individually in the same container. The panel
builder expects `shock_wti_context_monthly.csv`, not the shock-only table.
The pipeline stops if the rebuilt panel hash differs from the reference.

December 2007 supplies the price needed for January 2008's return. Each monthly
return is `100 * (adjClose[t] / adjClose[t-1] - 1)`. The portfolio is the mean
of DAL, UAL and LUV returns, rebalanced to equal weights each month. Gaps are
errors to investigate; they must not turn a multi-month price change into a
one-month return. Matching observed dates across tickers helps detect isolated
missing prices, but does not replace an independent exchange-calendar audit.

UAL traded as UAUA before October 1, 2010. The [issuer's prospectus](https://www.sec.gov/Archives/edgar/data/100517/000119312510221669/d424b5.htm)
confirms the transition. Tiingo's current UAL symbol returns the earlier issuer
history. Do not splice Continental's CAL stock into it. Keep the transition
visible in the descriptive comparison and later robustness work.

The fixed shock mean is `0.00859175834521365`; the sample SD is
`0.6781445390347292` (ddof=1), both from the complete 216-month panel.
`shock_sd = (supply_news_shock - mean) / SD`. Zero on this scale means the
full-panel sample mean. It differs from a recorded zero in the source column.
Keep both constants unchanged when excluding months or comparing airlines.

## Outputs and review

`data/processed/airline_shock_panel_monthly.csv` is the main input for the
estimator. It has the columns listed in [the data contract](../docs/DATA_CONTRACT.md).
The frozen SHA-256 is
`18b34d77a055016c27a65a8d5f182fb67b1cabcfed4909f928b3a14d4746d3d6`.

Local outputs under `results/generated/` include:

- `data_validation.json`: source, manifest, code and output hashes; runtime
  versions; sample and missingness checks; and exclusions. Before a commit,
  the code hashes identify the exact working files used in the run.
- `airline_descriptive_summary.csv` and `airline_panel_descriptive.png`:
  summary statistics and the monthly return/shock plot.
- `airline_descriptive_association.csv`: separate same-month associations with
  `shock_sd` and the monthly dollar change in WTI, using 95 percent HAC
  intervals with 12 lags. The WTI comparison loses its first month.
- `airline_period_sensitivity.csv`: descriptive comparisons before and after
  October 2010, and excluding March 2020–December 2021. This exclusion is
  only the descriptive script's window; the robustness specification still
  belongs to the robustness track.

These regressions do not identify causal effects. Manish reviews the data
checkpoint; Anuj and Manish can then use the schema, fixed scale and manifest
to connect their own analysis. Independent reproduction by another teammate
and the integrated empirical notebooks remain separate review steps.

## Data checkpoint: ready for review

Checked locally on December 17, 2026 UTC (December 16 Eastern), on
`group30/data-reproducibility`, based on `main` commit `1bfac41`.

- The Docker build completed, `pip check` found no broken dependencies, and
  the project imports passed. Python was 3.12.16 on Linux arm64. The tested
  image ID is `sha256:559e841cfa1d0a0fa8efe1efc8bd615bd1e4983f09675a1c0fa8a3a841e78d55`.
- All 22 data tests passed in a fresh container. The commands above also
  rebuilt the panel from the verified local inputs without network access.
  A second run into empty output directories reproduced the reference panel.
- Each airline snapshot has 4,549 matching observed dates, December 3, 2007
  through December 31, 2025. Both trading dates around the October 2010 UAL
  transition are present, and the unadjusted September 30 close agrees with
  the issuer prospectus.
- The primary panel has 216 unique, consecutive months and no missing cells.
  The join excludes no shock/WTI or return months from the target sample.
  December 2007 is used only as the initial price month.
- WTI aggregation uses 4,462 observed daily values and leaves 234 missing
  source rows unfilled. The negative April 2020 observation is retained.
- The descriptive split has 33 months before the UAL transition and 183
  from October 2010 onward. Excluding March 2020–December 2021 leaves 194
  months. The separate WTI-change regression uses 215 months.

Run records are local in `results/generated/data_validation.json` and
`results/generated/reproduction-check/data_validation.json`. Source, code,
manifest and generated-file hashes accompany the checks. These checks ran against the working files before the data checkpoint commit.
The recorded code hashes identify the exact files tested; independent
teammate reproduction is still pending.
Manish can review the panel and the reproduction instructions next. Another
teammate still needs to obtain authorized inputs and reproduce the build;
this local run does not establish access on their machine. Causal estimates
and the integrated empirical notebooks remain with the analysis tracks.
