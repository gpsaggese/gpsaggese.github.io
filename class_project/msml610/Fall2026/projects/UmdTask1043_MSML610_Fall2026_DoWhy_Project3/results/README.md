# Results

The data pipeline writes local validation evidence and descriptive outputs to
`results/generated/`. This directory is ignored by Git because it contains
market-data-derived artifacts. See `data/README.md` for the run commands and
coverage, and `docs/DATA_CONTRACT.md` for the shared output schema.

`data_validation.json` records source, code, manifest and output hashes,
package versions, sample bounds, missingness and exclusions. The descriptive
CSVs and plot describe the data; they do not identify a causal effect.

After the frozen panel is rebuilt, run `dowhy_oil.example.ipynb` to write
`estimates.csv`, `robustness.csv`, `hidden_confounding.csv`, and
`hidden_confounding.png` to `results/generated/`. The notebook verifies the
panel checksum before fitting and checks same-month DoWhy and OLS agreement.
Keep synthetic runs clearly labeled and separate from these empirical outputs.

The empirical notebook also writes `temporal_estimates.csv`,
`temporal_changes.csv`, `temporal_stability.png`, and `temporal_validation.json`
under `results/generated/temporal/`. These compare 2008–2019 with 2020–2025,
preserve the frozen shock units, and omit windows crossing the period boundary.
The run record hashes the code, notebook, and README. See
`docs/TEMPORAL_STABILITY.md` for the exploratory-analysis labels and findings.

## Yahoo Finance airline run

The stock inputs for this run are the **Adj Close** values shown in the monthly
Yahoo Finance history tables, saved at the two-decimal precision displayed by
the provider. The December 2007 close supplies the starting price for the
January 2008 return. The source URLs, retrieval date, and reference checksum
are in the [data manifest](../data/manifest.json).

1. Download the Känzig workbook and FRED WTI file using the
   [oil input commands](../data/README.md#retrieve-inputs).
2. Open the monthly histories for
   [DAL](https://finance.yahoo.com/quote/DAL/history/?period1=1196467200&period2=1767225600&frequency=1mo),
   [UAL](https://finance.yahoo.com/quote/UAL/history/?period1=1196467200&period2=1767225600&frequency=1mo),
   and [LUV](https://finance.yahoo.com/quote/LUV/history/?period1=1196467200&period2=1767225600&frequency=1mo).
   Once each history table loads, save the page as HTML (Chrome's **Webpage,
   HTML Only** format). Name the files `DAL.html`, `UAL.html`, and `LUV.html`
   in `data/raw/market/yahoo/`. Each table should cover December 2007 through
   December 2025.
3. Build the image and run from the repository root.

   ```bash
   docker build -t group30-dowhy:yahoo-validation .
   docker run --rm --network none -e MPLCONFIGDIR=/tmp/matplotlib \
     -v "$PWD:/app" -w /app group30-dowhy:yahoo-validation \
     sh -c 'python scripts/prepare_yahoo_prices.py && python scripts/run_public_airline_validation.py'
   ```

An existing normalized file can go directly to the analysis script. Its
columns are `month,DAL,UAL,LUV`, with ascending `YYYY-MM-01` dates and prices
written to two decimal places. Yahoo can revise historical adjusted closes.
If the checksum differs, inspect the changed series before using
`--allow-revised-prices`. The run record indicates whether the price checksum
matched. The oil input checks always use the project's reference checksums.

### Results from the reference run

Each estimate is the percentage-point change in cumulative portfolio return
per one-standard-deviation increase in the oil news shock.

| Return window | Estimate (pp) | 90% interval (pp) | Months |
| --- | ---: | ---: | ---: |
| Shock month | -1.61 | [-3.24, +0.02] | 216 |
| Shock month through the next month | -1.31 | [-3.43, +0.81] | 215 |
| Shock month through three months later | -0.97 | [-4.08, +2.14] | 213 |

The same-month estimate was negative over the full sample. All three intervals
include zero. Excluding March 2020 through December 2021 moves the same-month
estimate to -2.12 pp with a 90% interval of [-3.57, -0.68] pp.

The holdout uses January 2008 through December 2019 to fit the regression and
scale the shock. No return window crosses the split. Re-estimating the
same-month slope on January 2020 through December 2025 changes it from -2.84 pp
in training to +1.15 pp in the holdout. The frozen regression also has higher
holdout prediction error than the training-period mean at all three horizons.
The test uses observed shocks from the published retrospective series and
periods already examined in the full-sample analysis. It evaluates historical
prediction conditional on the shock, without establishing real-time
forecasting or trading performance. Taken together, the results suggest a
possible same-month decline, with substantial variation across periods.

### Output files

The run writes `estimates.csv`, `holdout.csv`, `robustness.csv`,
`hidden_confounding.csv`, `hidden_confounding.png`, and `run_details.json` to
`results/generated/yahoo_airline_validation/`. The run record contains source
URLs, checksums, coverage, package versions, and the DoWhy cross-check.
