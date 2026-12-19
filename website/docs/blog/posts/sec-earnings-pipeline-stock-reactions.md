---
title: "Can We Predict Stock Reactions After Earnings Announcements?"
authors:
  - masonlam154
date: 2026-12-17
description: "Building an automated SEC earnings pipeline and evaluating machine learning models for predicting post-earnings stock reaction magnitude."
draft: true
categories:
  - Data Science
  - Machine Learning
  - Python
---

TL;DR: Automated SEC earnings pipeline to investigate whether historical stock behavior and earnings announcement timing can help predict the magnitude of post-earnings market reactions.

<!-- more -->

# Introduction

Corporate earnings announcements are important events for financial markets. When a company reports its financial results, investors reassess expectations, analysts update forecasts, and stock prices can move significantly. However, the magnitude of the market's reaction is not always easy to anticipate.

This project dives into a practical question: **Can historical stock behaviour and earnings announcement timing help predict the magnitude of a stock's reaction after an earnings announcement?**

To investigate this question, an automated data pipeline that combines regulatory filings from the U.S. Securities and Exchange Commission (SEC) with historical stock market data was developed. I then used the resulting dataset to compare several machine learning models.


# Building the Data Pipeline

The first challenge was collecting and organising reliable data. Earnings announcements are reported through regulatory filings, while the corresponding market reactions must be measured using historical stock prices.

I used two primary data sources:

- **SEC EDGAR:** Company filings, including Form 8-K disclosures containing earnings-related announcements.
- **Yahoo Finance:** Historical stock prices for individual companies and the SPY benchmark.

The pipeline covers 30 companies and uses SPY as a market benchmark. It retrieves filings and historical prices, extracts relevant announcement information, and combines the data into a structured earnings-event dataset.

```mermaid
flowchart TD
    A[SEC EDGAR Filings] --> C[Luigi Ingestion]
    B[Yahoo Finance Prices] --> C
    C --> D[Data Validation and Checksums]
    D --> E[Earnings Event Dataset]
    E --> F[Feature Engineering]
    F --> G[Baseline, Ridge, and Random Forest]
    G --> H[Evaluation and Error Analysis]
```

_Figure 2: End-to-end workflow, from source data collection through model evaluation._

## Purpose of Luigi?

Rather than wrangling each data collection step manually, I used Luigi to orchestrate the workflow.

Luigi represents the pipeline as a collection of dependent tasks, which makes the workflow easier to organise, rerun, and monitor.

The ingestion workflow includes:

1. Retrieving SEC filing information for each company.
2. Downloading historical stock prices.
3. Extracting earnings announcement dates and filing times.
4. Combining the information into an event-level dataset.
5. Generating processed datasets for feature engineering and modeling.

Also incorporated SHA-256 checksums to support data integrity verification and configured Luigi retry behaviour to make ingestion more resilient to temporary failures.

# Constructing the Earnings Dataset

The pipeline produced **890 earnings-event observations across 30 companies**, covering January 2020 through November 2026. The event extraction process completed without recorded event errors.

Target variable defined as:

\[
\text{abs\_abnormal\_return}
=
|\text{stock return} - \text{SPY return}|
\]

This measures the magnitude of a company's return relative to the broader market over the evaluation period.

## Feature Engineering

I constructed 18 columns in the processed feature dataset, including historical market behaviour and announcement timing information.

These features include:

- Previous absolute abnormal return, which depicts the magnitude of the company's earlier market reactions.
- Historical volatility, including a 20-day volatility measure.
- Momentum and other historical price behaviour.
- Market-period information which identifies whether an announcement occurred before the market opened or after it closed.

Announcement timing is interesting because investors may react differently depending on when information becomes available. A pre-market announcement gives investors time to process information before regular trading begins, while an after-hours announcement occurs after the regular session.

These features allow the models to examine whether historical behaviour and announcement timing contain useful predictive information.

# Training and Comparing Models

Three approaches were compared:

1. **Mean baseline:** Predicts the average reaction magnitude from the training data.
2. **Ridge Regression:** A regularised linear model that helps control model complexity.
3. **Random Forest:** An ensemble model capable of learning nonlinear relationships and interactions.

I used a chronological train/test split rather than randomly assigning observations to better reflect the real-world forecasting problem.

The final modeling split contained:

- 729 training observations.
- 161 testing observations.
- Training period: January 2020 through August 2025.
- Testing period: August 2025 through November 2026.

I evaluated the models using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and the coefficient of determination (\(R^2\)).

# Results

The results showed that Ridge Regression performed best on the held-out test set.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean baseline | 0.031691 | 0.045633 | -0.035055 |
| Ridge Regression | **0.029712** | **0.042344** | **0.108764** |
| Random Forest | 0.030302 | 0.042541 | 0.100465 |

Ridge Regression achieved the lowest MAE and RMSE, while also producing the highest R².

The improvement over the mean baseline is meaningful, but it is important not to overstate the result. An R² of approximately 0.109 indicates that the model explains only a small portion of the variation in reaction strength.

![Predicted versus actual post-earnings abnormal returns.](sec-earnings-pipeline-stock-reactions.figs/fig1.predicted_vs_actual.png)

_Figure 1: Predicted versus actual post-earnings abnormal returns on the chronological test set. Points closer to the diagonal represent more accurate predictions._

Overall, historical market behaviour and announcement timing contain some predictive information, but much of the variation is still unexplained.

## Features Worth Noting

The feature analysis identified previous absolute abnormal return and historical volatility as important predictors. Market-period information also contributed to the model, although its importance was smaller.

This suggests that a company's recent market behaviour may provide useful context for anticipating its next earnings-related reaction.

Models trained with and without market-period information were also compared. Including announcement timing produced a small improvement in predictive performance, suggesting that when a company announces earnings may provide additional information beyond historical price behaviour alone.

## Where Did the Models Struggle?

The error analysis revealed that larger market reactions were more difficult to predict. Both models tended to underestimate the strength of the bigger reactions.

Prediction errors also differed by announcement period. After-hours announcements generally produced higher errors than pre-market announcements in the test set.

# Limitations and Lessons Learned


First, the dataset contains only 30 companies. Expanding the company universe could help determine whether the observed patterns generalise across industries and market conditions.

Second, historical price behaviour cannot capture every factor that influences an earnings reaction. Earnings surprises, analyst expectations, company guidance, macroeconomic announcements, and other news may all affect market behaviour.

Third, the target measures reaction magnitude rather than direction. A model that predicts a large reaction does not necessarily predict whether the stock will rise or fall.

Finally, the relatively modest test-set R² shows that the current features provide only limited explanatory power. More sophisticated features and additional data sources would be necessary to investigate whether predictive performance can be improved.

Despite these limitations, the project provided valuable experience building a reproducible data engineering and machine learning workflow.

# Conclusion

This project investigated whether historical stock behaviour and earnings announcement timing can help predict post-earnings reaction magnitude.

Luigi-based pipeline that combines SEC filing data with historical market prices, constructed an 890-observation earnings-event dataset, engineered predictive features, and evaluated multiple regression models.

Ridge Regression achieved the strongest test performance, outperforming both the mean baseline and Random Forest. The results suggest that historical volatility, previous market reactions, and announcement timing contain useful information, although their predictive power is limited.

The overall takeaway is that data collection, event identification, feature construction, chronological evaluation, and error analysis are equally important in comparison to selecting an algorithm.

**Project repository:** [SEC Earnings Pipeline](https://github.com/masonlam154/gpsaggese.github.io/tree/UmdTask925_Luigi/class_project/data605/Fall2026/projects/UmdTask925_DATA605_Fall2026_SEC_Earnings_Pipeline)
