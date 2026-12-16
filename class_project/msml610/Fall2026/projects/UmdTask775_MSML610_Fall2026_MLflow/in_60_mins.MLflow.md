---
title: "MLflow in 60 Minutes"
draft: true
authors:
    - aashishvinod
date: 2026-12-16
description: Learn how to track, compare, register, and rerun machine learning experiments with MLflow.
categories:
    - Machine Learning
    - AI Tools
---

TL;DR: Learn how to track, compare, register, and rerun machine learning
experiments with MLflow in 60 minutes, by comparing 5 models that forecast the
volatility of the S&P 500.

<!-- more -->

## Tutorial in 30 Seconds

**MLflow** is an open-source platform to manage the lifecycle of machine
learning models.

Key capabilities:

- **Tracking**: Record the parameters, metrics, and files of every run in one
  store, and browse them in a web UI.
- **Nested runs**: Group related runs, e.g., one child run per fold of a
  cross-validation under one parent run per model.
- **Models**: Save models with a standard `predict()` interface, using a
  flavor for common libraries (scikit-learn, PyTorch, ...) or a custom
  `pyfunc` model for anything else.
- **Model Registry**: Keep named, versioned models, and point an alias such as
  `champion` to the version in use.
- **Projects**: Declare the entry points and parameters of a pipeline in an
  `MLproject` file, so anyone can rerun it with one command.

Without a tool like MLflow, the results of experiments are scattered across
notebook outputs and file names, and are hard to compare or reproduce. MLflow
keeps every run, number, plot, and model in one searchable place.

This tutorial's goal is to show you in 60 minutes:

- The core MLflow APIs for tracking, models, the registry, and projects.
- How to compare volatility models with walk-forward validation, logging every
  fold as a nested run.
- How to register the best model and use it through its alias.

## Official References

- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [MLflow GitHub Repository](https://github.com/mlflow/mlflow)

## Tutorial Content

This tutorial includes the code, notebooks, and Docker configuration in
[UmdTask775_MSML610_Fall2026_MLflow](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask775_MSML610_Fall2026_MLflow).

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask775_MSML610_Fall2026_MLflow/README.md):
  Instructions to build and run the tutorial environment.
- A Docker system to build and run the environment using our standardized
  approach.
- [`mlflow.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask775_MSML610_Fall2026_MLflow/mlflow.API.ipynb):
  Tutorial notebook on the MLflow API, using a simulated market.
    - Log runs, parameters, metrics, and metric curves with `step`.
    - Log a walk-forward validation as nested runs.
    - Log figures, scikit-learn models, and a GARCH model as a custom
      `pyfunc` model.
    - Rank runs with `search_runs()`, register models, and set an alias.
    - Rerun a pipeline from an `MLproject` file.
- [`mlflow.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask775_MSML610_Fall2026_MLflow/mlflow.example.ipynb):
  End-to-end forecasting of the next-week volatility of the S&P 500.
    - Build realized volatility features and a 5-day-ahead target from 10
      years of S&P 500 and VIX data.
    - Compare persistence, HAR, gradient boosting, GARCH, and GJR-GARCH models
      with a 5-fold walk-forward validation.
    - Rank the models by RMSE and QLIKE, and register the best one as
      `champion`.
    - Compare the errors of the models in calm and crisis periods.
- [`mlflow_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask775_MSML610_Fall2026_MLflow/mlflow_utils.py):
  Shared utility functions for the data, the models, the walk-forward
  validation, and MLflow logging.

## Application Results

The application forecasts the realized volatility of the S&P 500 over the next
5 trading days, with data up to 2026-12-15.

| Model | RMSE | QLIKE |
|-------|------|-------|
| HAR | 9.34 | 0.467 |
| GARCH | 8.85 | 0.472 |
| GJR-GARCH | 8.72 | 0.497 |
| Gradient boosting | 11.12 | 0.741 |
| Persistence (baseline) | 9.63 | 0.960 |

HAR, GARCH, and GJR-GARCH beat the persistence baseline under both losses. The
2 losses disagree on the winner: RMSE favors GJR-GARCH, while QLIKE, the
standard loss to rank volatility forecasts, favors HAR, which became the
registered `champion`.

The errors on crisis days, when the VIX is 25 or above, are 2.4 to 3.6 times
larger than on calm days. Gradient boosting fails the most in crises, since
tree models can't forecast a volatility above the highest one seen in
training.

Rerunning the HAR pipeline from the `MLproject` file reproduces the metrics of
the notebook exactly.

## Data Sources

- [S&P 500 (FRED: SP500)](https://fred.stlouisfed.org/series/SP500)
- [CBOE Volatility Index (FRED: VIXCLS)](https://fred.stlouisfed.org/series/VIXCLS)
