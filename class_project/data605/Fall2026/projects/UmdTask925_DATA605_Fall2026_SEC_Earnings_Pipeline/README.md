# SEC Earnings Pipeline: Forecasting Post-Earnings Stock Reactions

## Project Overview

This project builds an end-to-end data pipeline combining SEC earnings filings with historical stock market data to investigate whether the magnitude of a company's post-earnings stock reaction can be predicted.

The project uses Luigi to orchestrate data ingestion, constructs earnings announcement events, engineers historical market features, and evaluates regression models. It also examines pipeline reliability through Luigi's retry configuration and a controlled retry test.

## Research Question

Can historical stock behavior and earnings announcement timing help predict the magnitude of a company's abnormal stock return following an earnings announcement?

The prediction target is the absolute abnormal return:

`abs_abnormal_return = |stock_return - spy_return|`

SPY is used as the market benchmark.

## Data Sources

- **SEC EDGAR:** Company submissions and filing documents, including 8-K earnings announcement information.
- **Company mapping:** `data/companies.csv`, containing ticker symbols and SEC Central Index Key (CIK) identifiers for the selected companies.
- **Yahoo Finance:** Historical daily stock prices retrieved with `yfinance`.
- **SPY:** Historical S&P 500 ETF prices used as the market benchmark.

The project covers 30 companies and retrieves historical data beginning in 2020.## Project Structure

```text
.
├── data/
│   ├── companies.csv
│   ├── raw/                  # Downloaded SEC and price data
│   └── processed/            # Generated datasets and predictions
├── outputs/                  # Generated plots and analysis outputs
├── src/
│   ├── config.py
│   ├── tasks.py
│   ├── events.py
│   ├── build_earnings_dataset.py
│   ├── features.py
│   ├── model.py
│   ├── evaluate.py
│   ├── feature_comparison.py
│   ├── feature_importance.py
│   ├── error_analysis.py
│   └── retry_test.py
├── Dockerfile
├── docker-compose.yml
├── luigi.cfg
├── requirements.txt
├── .dockerignore
└── .gitignore
```

## Environment

The project uses Docker and Docker Compose to provide a reproducible Python environment.

Main dependencies include:

- Python 3.12
- Luigi
- pandas and NumPy
- requests
- yfinance
- scikit-learn
- matplotlib

Build the Docker image from the project directory:

```bash
docker compose build
```
## Running the Pipeline

Run all commands below from the project root directory.

### 1. Ingest SEC filings and stock prices

```bash
docker compose run --rm app luigi --module src.tasks IngestAll --local-scheduler
```

Luigi coordinates the retrieval of SEC filing data and historical stock prices. The workflow includes SHA-256 checksums for downloaded files.

If Luigi reports that tasks are already complete, it may be reusing existing outputs rather than downloading the data again.

### 2. Construct earnings announcement events

```bash
docker compose run --rm app python -m src.build_earnings_dataset
```

This step identifies earnings announcements, deduplicates filing records, and calculates stock and benchmark returns over the post-announcement reaction window.

Generated files include:

- `data/processed/earnings_events.csv`
- `data/processed/earnings_event_errors.csv`

### 3. Engineer features

```bash
docker compose run --rm app python -m src.features
```

This step constructs historical market features for each earnings event.

Features include:

- 20-day stock volatility
- 20-day market volatility
- 20-day stock momentum
- Previous absolute abnormal return
- Earnings announcement market period

The feature calculations use information available before the reaction window to reduce look-ahead leakage.
### 4. Train and evaluate models

```bash
docker compose run --rm app python -m src.model
```

The modeling workflow compares:

- Mean baseline regression
- Ridge regression
- Random Forest regression

Hyperparameters are selected using time-series cross-validation. The final train/test split is chronological rather than randomly shuffled.

Generated files include:

- `data/processed/model_metrics.csv`
- `data/processed/test_predictions.csv`
- `outputs/predicted_vs_actual.png`

### 5. Evaluate predictions by announcement period

```bash
docker compose run --rm app python -m src.evaluate
```

This script reports performance by announcement timing and examines the largest prediction errors.

### 6. Analyze model errors

```bash
docker compose run --rm app python -m src.error_analysis
```

This produces additional summaries, including error by reaction-size group, market period, and ticker.
## Supplementary Analyses

### Compare features with and without announcement timing

```bash id="c3j8zt"
docker compose run --rm app python -m src.feature_comparison
```

This compares model performance with and without the `market_period` feature, using a common chronological evaluation split.

### Calculate permutation feature importance

```bash id="3w8q0p"
docker compose run --rm app python -m src.feature_importance
```

This evaluates the contribution of individual features to predictive performance for Ridge and Random Forest models.

### Demonstrate Luigi retry behavior

```bash id="c6e0sv"
docker compose run --rm app python -m src.retry_test
```

This is an optional controlled test of task retry behavior. It is separate from the normal data ingestion workflow.

## Luigi Configuration

The project configures Luigi retries in `luigi.cfg`:

```ini id="b7pdv3"
[scheduler]
retry-delay = 60
retry-count = 3
disable-window = 3600
disable-persist = 86400
prune-on-get-work = true
```

The retry test demonstrates recovery from a simulated task failure.
## Results and Interpretation

In the current modeling run, the dataset contained 887 earnings events from 30 companies. The final chronological test set contained 163 observations for the primary modeling workflow.

Ridge regression achieved a test MAE of approximately 0.0297 and an R-squared of approximately 0.117. Random Forest achieved a test MAE of approximately 0.0309 and an R-squared of approximately 0.078. The mean baseline had an MAE of approximately 0.0318.

These results suggest that the historical features provide some predictive information beyond the mean baseline, but predictive performance remains limited.

The models tend to underestimate unusually large stock reactions and overestimate unusually small reactions. Announcement timing provides a modest improvement in supplementary feature comparisons, but it does not transform overall predictive performance.

## Limitations

- The dataset contains a limited number of companies and earnings events.
- Daily stock prices do not capture all intraday market movements.
- Earnings announcements may contain information beyond the historical features used in this project.
- The chronological test set is relatively small.
- The observed predictive performance is modest and should not be interpreted as evidence of a production-ready trading strategy.

The results are exploratory and demonstrate a reproducible data engineering and modeling workflow rather than a reliable investment forecasting system.

## Reproducibility and Data Handling

Downloaded SEC data, historical price data, processed datasets, and generated outputs are excluded from Git through `.gitignore`.

To reproduce the analysis, build the Docker environment and execute the pipeline steps in order.

The SEC API requires an identifying User-Agent containing a project description and valid contact information. Before running SEC requests or sharing this project, replace the placeholder identity in `src/config.py` with your own contact information.
