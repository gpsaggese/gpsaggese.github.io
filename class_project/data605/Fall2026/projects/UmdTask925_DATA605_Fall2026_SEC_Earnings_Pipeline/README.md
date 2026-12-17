# SEC Earnings Pipeline: Forecasting Post-Earnings Stock Reactions

## Project Overview

This project builds an end-to-end data pipeline combining SEC earnings filings with historical stock market data to investigate whether the magnitude of a company's post-earnings stock reaction can be predicted.

The project uses Luigi to perform data ingestion, constructs earnings announcement events, creates historical market features, and evaluates regression models. It also examines pipeline reliability through Luigi's retry configuration and a controlled retry test.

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

The project covers 30 companies and retrieves historical data beginning in 2020, with the configured price-data end date of November 28, 2026.

The completed dataset contains 890 earnings events across the 30 companies, covering filing dates from January 2020 through November 2026.

## Project Structure

```text
.
├── data/
│   ├── companies.csv
│   ├── raw/                  # Downloaded SEC and price data
│   └── processed/            # Generated datasets and analysis results
├── outputs/                  # Generated plots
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
- requests and BeautifulSoup
- yfinance
- scikit-learn
- matplotlib and seaborn

Dependency versions are pinned in `requirements.txt`.

Build the Docker image from the project directory:

```bash
docker compose build
```

## Running the Pipeline

Run the commands below from the project root directory.

### 1. Ingest SEC filings and stock prices

```bash
docker compose run --rm app luigi --module src.tasks IngestAll --local-scheduler
```

Luigi coordinates the retrieval of SEC filing data and historical stock prices. The workflow includes SHA-256 checksums for downloaded files.

The ingestion workflow retrieves filing data for the 30 selected companies, historical stock prices, and SPY benchmark prices.

If Luigi reports that tasks are already complete, it may be reusing existing outputs rather than downloading the data again.

### 2. Construct earnings announcement events

```bash
docker compose run --rm app python -m src.build_earnings_dataset
```

This step identifies earnings announcements, deduplicates filing records, and calculates stock and benchmark returns over the post-announcement reaction window.

Generated files include:

- `data/processed/earnings_events.csv`
- `data/processed/earnings_event_errors.csv`

The completed run generated 890 earnings events across 30 companies with no reported event-construction errors.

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

The feature calculations use historical information preceding the reaction window to reduce look-ahead leakage.

The completed feature dataset contains 890 observations and 18 columns. Some historical features have missing values because of insufficient prior trading history or unavailable previous earnings reactions. The modeling pipelines handle missing feature values through imputation.

Generated file:

- `data/processed/earnings_features.csv`

### 4. Train and evaluate models

```bash
docker compose run --rm app python -m src.model
```

The modeling workflow compares:

- Mean baseline regression
- Ridge regression
- Random Forest regression

Hyperparameters are selected using chronological time-series cross-validation. The final train/test split is chronological rather than randomly shuffled, with observations on the same filing date kept together.

The primary modeling run used 729 training observations and 161 testing observations.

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

Generated files include:

- `data/processed/error_summary.csv`
- `data/processed/error_by_reaction_size.csv`
- `data/processed/error_by_market_period.csv`
- `data/processed/error_by_ticker.csv`

## Supplementary Analyses

### Compare features with and without announcement timing

```bash
docker compose run --rm app python -m src.feature_comparison
```

This compares model performance with and without the `market_period` feature, using a shared chronological evaluation split.

The supplementary comparison uses 724 training observations and 160 testing observations. Its eligible dataset excludes six observations classified as `during_market`, allowing the comparison to use a consistent set of announcement-period categories.

Generated files:

- `data/processed/feature_comparison_metrics.csv`
- `data/processed/feature_comparison_predictions.csv`

### Calculate permutation feature importance

```bash
docker compose run --rm app python -m src.feature_importance
```

This evaluates the contribution of individual features to predictive performance for Ridge and Random Forest models.

Permutation importance measures how much model performance changes when a feature's values are randomly shuffled. Larger positive values indicate greater predictive contribution in the evaluation dataset.

Generated file:

- `data/processed/feature_importance.csv`

### Demonstrate Luigi retry behavior

```bash
docker compose run --rm app python -m src.retry_test
```

This is an optional controlled test of task retry behavior. It is separate from the normal data ingestion workflow.

## Luigi Configuration

The project configures Luigi retries in `luigi.cfg`:

```ini
[scheduler]
retry-delay = 60
retry-count = 3
disable-window = 3600
disable-persist = 86400
prune-on-get-work = true
```

The retry test demonstrates recovery from a simulated task failure.

## Results and Interpretation

### Primary model performance

The primary modeling run used 890 feature observations, with 729 observations for training and 161 for testing.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean baseline | 0.031691 | 0.045633 | -0.035055 |
| Ridge regression | **0.029712** | **0.042344** | **0.108764** |
| Random Forest | 0.030302 | 0.042541 | 0.100465 |

Ridge regression achieved the lowest test MAE and RMSE and the highest R² among the evaluated models. Both Ridge and Random Forest outperformed the mean baseline on the held-out test data.

The results suggest that historical market features contain some predictive information about the magnitude of post-earnings abnormal returns, although overall predictive performance remains modest.

### Announcement-period comparison

The supplementary feature comparison evaluated models with and without `market_period`.

| Model | With market period MAE | Without market period MAE |
|---|---:|---:|
| Ridge regression | **0.029823** | 0.029953 |
| Random Forest | **0.030330** | 0.030511 |

Including announcement timing produced a small improvement in MAE for both models. The corresponding R² values also improved:

- Ridge: 0.109011 with market period versus 0.092717 without it.
- Random Forest: 0.109323 with market period versus 0.087593 without it.

These results indicate that announcement timing contributes some predictive information, but its improvement is relatively small.

The supplementary comparison uses a different eligible sample and chronological split from the primary modeling run, so its metrics should be interpreted separately.

### Feature importance

Permutation importance identified the following features as the most useful:

1. **Previous absolute abnormal return:** The strongest feature for both Ridge and Random Forest.
2. **20-day stock volatility:** The second most important feature for both models.
3. **Announcement market period:** A smaller but positive contribution.
4. **20-day market volatility and stock momentum:** Relatively little predictive contribution in this evaluation.

The consistency of the leading features across both model types suggests that recent company-specific reaction history and stock volatility contain more useful predictive information than the other tested features.

### Error analysis

The error analysis identified an important weakness: both models struggle with unusually large post-earnings reactions.

When observations were grouped into quartiles by actual reaction magnitude, the largest-reaction group had substantially higher prediction errors:

| Reaction-size group | Ridge MAE | Random Forest MAE |
|---|---:|---:|
| Q1 — Smallest | 0.02964 | 0.03204 |
| Q2 | 0.01465 | 0.01529 |
| Q3 | 0.01515 | 0.01785 |
| Q4 — Largest | 0.05941 | 0.05599 |

The models also showed higher errors for after-hours announcements than for pre-market announcements in the primary evaluation.

These findings suggest that the models have difficulty anticipating unusually large market reactions using historical market features alone.

## Limitations

- The dataset contains a limited number of companies and earnings events.
- Daily stock prices do not capture all intraday market movements.
- Earnings announcements may contain important information beyond the historical market features used in this project.
- The chronological test set is relatively small.
- The models struggle with unusually large abnormal returns.
- Predictive performance is modest and does not establish that the models can reliably forecast future market reactions.

The results are exploratory and demonstrate a reproducible data engineering and modeling workflow rather than a reliable investment forecasting system.

## Reproducibility and Data Handling

Downloaded SEC data, historical price data, processed datasets, and generated outputs are excluded from Git through `.gitignore`.

To reproduce the analysis, build the Docker environment and execute the pipeline steps in order.

The SEC API requires an identifying User-Agent containing a project description and valid contact information. The project User-Agent is configured in `src/config.py`. Update it with valid contact information if adapting or redistributing the project.

The pinned dependencies in `requirements.txt`, Docker environment, Luigi configuration, and SHA-256 checksums support reproducibility and data integrity.

## Documentation

Documentation of this project is found in sec_earnings_analysis.ipynb Jupyter Notebook.

