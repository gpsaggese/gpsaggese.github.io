# Data

## Input data

- `companies.csv`: Company universe containing ticker symbols and SEC Central
  Index Key (CIK) identifiers. This file is tracked in Git.

## Retrieved data

The ingestion pipeline retrieves:

- SEC filing submissions and filing documents through the SEC EDGAR API.
- Historical daily stock prices through Yahoo Finance (`yfinance`).
- SPY historical prices as the market benchmark.

Retrieved data is cached under `data/raw/` and is not tracked in Git.

## Processed data

The pipeline constructs earnings-event observations, market reaction targets,
and engineered features under `data/processed/`.

Processed datasets and model outputs are reproducible and are not tracked in
Git.

## Reproducibility

Run the Luigi ingestion workflow before building the earnings-event dataset.
The pipeline uses the company mapping and configured historical date range
to retrieve the required source data.
