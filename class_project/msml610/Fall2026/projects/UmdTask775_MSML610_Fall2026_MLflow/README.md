# MLflow Tutorial

- Learn MLflow in 60 minutes by forecasting the next-week volatility of the
  S&P 500 (MSML610 Fall 2026, Project 1: Volatility Forecasting with
  Walk-Forward Model Comparison)

## Quick Start

- Build the image and start Jupyter, which also forwards port 5000 for the
  MLflow UI:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask775_MSML610_Fall2026_MLflow
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```
- Open http://localhost:8888 and run the notebooks in order; they install their
  pinned packages and start the MLflow UI at http://localhost:5000
  1. [`mlflow.API.ipynb`](mlflow.API.ipynb): runs, metrics with `step`, nested
     runs, figures, sklearn and custom `pyfunc` models, `search_runs()`, the
     registry with the `champion` alias, and `MLproject`, on synthetic data
  2. [`mlflow.example.ipynb`](mlflow.example.ipynb): 5 volatility models
     (persistence, HAR, gradient boosting, GARCH, GJR-GARCH) on S&P 500 and VIX
     data from FRED, compared by walk-forward validation, with the best one
     registered and the errors split into calm and crisis periods
- [`mlflow_utils.py`](mlflow_utils.py) has the shared code;
  [`MLproject`](MLproject) reruns the pipeline with
  `mlflow run . -P model=har -P data=sp500 --env-manager local`
- Docker details:
  [project template README](/class_project/project_template/docker_scripts.README.md)

## Use of AI

- The code was drafted with an AI assistant (Claude) following the course rules
  in `.claude/skills/`; I reviewed, ran, and verified every cell, and
  interpreted the results
