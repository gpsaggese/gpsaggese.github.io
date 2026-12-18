---
title: "AutoKeras in 60 Minutes"
draft: false
authors:
    - danalouie
    - gpsaggese
date: 2026-12-17
description:
categories:
    - Machine Learning
    - Data Science
---

TL;DR: Learn Automated Machine Learning with AutoKeras in 60 minutes with hands-on examples using the `TimeseriesForecaster` API to predict next-day volatility of the S&P 500.

<!-- more -->

## What is AutoKeras?

AutoKeras is an Automated Machine Learning (AutoML) library for deep learning, built on Keras and TensorFlow, that automates the process of model selection and hyperparameter tuning. AutoKeras enables novice users to build complex neural network architectures with only a few lines of code. For sequential data, its `TimeseriesForecaster` API automatically searches across 1- to 3-layer GRU and LSTM recurrent networks (both unidirectional and bidirectional) to find the best-performing model.

## What does this tutorial cover?

In 60 minutes, you will learn AutoKeras' `TimeseriesForecaster` API on a dataset of S&P 500 stock prices (2005-2025), then follow a complete example with two distinct experiments. First, you will see how to split the data chronologically using three expanding walk-forward folds that test on 2020-2021, 2022-2023, and 2024-2025, validate on the last 20% of each pre-test window, and fit the scalers strictly on the training data. Next, you will compute standard volatility baseline models to see if the AutoKeras neural architecture search can outperform them. In the second experiment, you will explore the trade-offs between search time and `max_trials`, which sets the number of model architectures AutoKeras evaluates. Testing more architectures takes longer, but does a larger search budget actually improve performance? Work through our examples and see what you think.

## Official References

- [AutoKeras GitHub Repository](https://github.com/keras-team/autokeras)
- [AutoKeras version 1.1.0 GitHub Repository](https://github.com/keras-team/autokeras/tree/1.1.0)
- [AutoKeras Documentation](https://autokeras.com/)

## Where is the tutorial?

All code, notebooks, and Docker files are in
[`UmdTask599_DATA605_Fall2026_AutoKeras_Project_Description`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Fall2026/projects/UmdTask599_DATA605_Fall2026_AutoKeras_Project_Description).

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask599_DATA605_Fall2026_AutoKeras_Project_Description/README.md):
  Instructions and setup for the tutorial environment.
- A Docker setup to build and run the environment using our standardized approach.
- [`autokeras.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask599_DATA605_Fall2026_AutoKeras_Project_Description/autokeras.API.ipynb):
  AutoKeras `TimeseriesForecaster` API notebook, covering `lookback`, `max_trials`, cap on epochs, random seeds, and `export_model()`.
- [`autokeras.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask599_DATA605_Fall2026_AutoKeras_Project_Description/autokeras.example.ipynb):
  Full example covering the two experiments, **Experiment A** (walk-forward forecast accuracy against baselines) and **Experiment B** (search budget vs. accuracy trade-offs).
- [`autokeras_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask599_DATA605_Fall2026_AutoKeras_Project_Description/autokeras_utils.py):
  Utility functions required by the example notebooks. 
