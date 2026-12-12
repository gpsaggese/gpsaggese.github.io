---
title: "AutoGluon in 60 Minutes: Predicting NYC Airbnb Prices"
draft: true
authors:
    - gabebekele
date: 2026-12-12
description:
categories:
    - Machine Learning
    - Data Science
---

TL;DR: Learn how to use AutoGluon to train, evaluate, and compare machine
learning models for predicting NYC Airbnb listing prices.

<!-- more -->

## Tutorial in 30 Seconds

AutoGluon is an open-source automated machine learning (AutoML) library
that simplifies the process of training machine learning models. Its
tabular API automates feature preprocessing, model training, model
selection, and ensembling through a common interface.

Key capabilities include:

- **Automated preprocessing**: Handles numerical, categorical, and text
  features.
- **Model training**: Trains multiple machine learning models within a
  specified time limit.
- **Model comparison**: Provides a leaderboard for comparing the
  performance of individual models and ensembles.
- **Feature importance**: Measures how predictive performance changes when individual feature values are shuffled.
- **Model reuse**: Supports saving and loading trained predictors.

This tutorial introduces the AutoGluon API through a synthetic regression
example before applying it to real Airbnb listings in New York City.

The hands-on example compares AutoGluon with a traditional linear
regression model and investigates whether including listing titles
improves prediction performance.

## Official References

- [AutoGluon GitHub Repository](https://github.com/autogluon/autogluon)
- [AutoGluon Documentation](https://auto.gluon.ai/stable/)
- [AutoGluon Tabular Essentials](https://auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html)

## Tutorial Content

The tutorial includes two Jupyter notebooks and a Docker environment
containing the dependencies required to run them.

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1102_MSML610_Fall2026_AutoGluon_Project1/README.md):
  Project documentation, setup instructions, methodology, and results.
- [`autogluon.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1102_MSML610_Fall2026_AutoGluon_Project1/autogluon.API.ipynb):
  Introduction to the fundamental AutoGluon classes and methods using
  synthetic data.
- [`autogluon.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1102_MSML610_Fall2026_AutoGluon_Project1/autogluon.example.ipynb):
  Hands-on application using the
  [NYC Airbnb dataset](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).
    - Data exploration and preprocessing
    - Model training and evaluation
    - Comparison with a linear regression baseline
    - Permutation feature importance
    - Exploratory analysis of pricing patterns
    - Feature selection experiments

Both notebooks can be executed using the provided Docker environment
without a GPU or paid cloud services.