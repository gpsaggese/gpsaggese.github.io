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

## How MLflow Fits a Forecasting Project

Comparing forecasting models is a good test for an experiment tracker, because
a fair comparison produces many related numbers. Each model is evaluated on
several time periods, with several losses, and the best model has to be saved
in a form that someone else can use. This is how each MLflow feature maps to
that work:

- **One parent run per model, one nested run per fold.** Walk-forward
  validation trains each fold on the past and tests it on the next period. In
  the MLflow UI, each model is a single row that expands into its 5 folds, so
  you can see whether a model is good on average or only in one period.
- **Metrics with `step`.** Logging the error of each fold with `step=fold`
  turns the fold errors into a curve, which shows at a glance which periods are
  hard for every model.
- **Custom `pyfunc` models.** GARCH models from the `arch` package have no
  MLflow flavor. Wrapping the fitted parameters in a `PythonModel` gives them
  the same `predict()` interface as the scikit-learn models, so the registry
  can hold either kind.
- **An alias instead of a version number.** The forecasting code loads
  `models:/sp500_vol_forecaster@champion`. Promoting a better model later only
  moves the alias, and the code that uses it does not change.
- **An `MLproject` file.** The pipeline declares its entry point and
  parameters, so the whole comparison can be rerun with one command.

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

## Lessons Learned

- **Choose the loss before looking at the results.** RMSE and QLIKE picked
  different winners. Deciding up front that QLIKE ranks the models, and why,
  avoids picking the loss that makes a favorite model look best.
- **A simple model is a strong baseline.** The HAR model is a linear
  regression on 4 features, yet it ranked first by QLIKE, ahead of gradient
  boosting.
- **Look at the errors by regime, not only on average.** The averages hide that
  every model is much worse when markets are stressed, which is exactly when a
  risk model matters most.
- **Track everything from the first run.** Logging the folds, plots, and models
  from the start made it easy to answer new questions later, such as how the
  models behave in calm and crisis periods, without rerunning anything.

## Data Sources

- [S&P 500 (FRED: SP500)](https://fred.stlouisfed.org/series/SP500)
- [CBOE Volatility Index (FRED: VIXCLS)](https://fred.stlouisfed.org/series/VIXCLS)
