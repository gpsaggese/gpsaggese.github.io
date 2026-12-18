---
title: "AutoGluon in 60 Minutes: Predicting NYC Airbnb Prices"
draft: true
authors:
    - gabebekele
date: 2026-12-12
description: "Learn how to predict NYC Airbnb nightly prices using AutoGluon"
categories:
    - Machine Learning
    - Data Science
---

TL;DR: Learn how to use AutoGluon to train, evaluate, and compare machine
learning models for predicting NYC Airbnb listing prices.

<!-- more -->

## Tutorial in 30 Seconds

AutoGluon is an open-source automated machine learning (AutoML) library
that allows users to train and compare multiple machine learning models
without having to manually configure each one. In this tutorial, we
focus on its tabular API and its application to regression problems.

Key capabilities include:

- **Automated preprocessing**: Handles numerical, categorical, and text
  features without requiring extensive manual preprocessing.
- **Model training**: Trains multiple machine learning models based on
  a specified preset and time limit.
- **Model comparison**: Provides a leaderboard that allows users to
  compare the performance of individual models and ensembles.
- **Feature importance**: Measures how predictive performance changes
  when individual feature values are shuffled.
- **Model reuse**: Allows users to save and load trained predictors
  without having to retrain them.

This tutorial introduces the AutoGluon API using a synthetic regression
dataset before applying the same methods to real Airbnb listings in
New York City.

The goal of the hands-on example is to evaluate how well AutoGluon
performs compared to traditional linear regression and investigate
whether including listing titles improves prediction accuracy.

In the reported experiments, AutoGluon achieved a test MAE of $46.38
compared to $57.60 for linear regression using the same input features.
The AutoGluon experiment that included listing titles achieved a lower
test MAE of $42.19.

## Official References

- [AutoGluon GitHub Repository](https://github.com/autogluon/autogluon)
- [AutoGluon Documentation](https://auto.gluon.ai/stable/)
- [AutoGluon Tabular Essentials](https://auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html)

## Tutorial Content

The tutorial includes two Jupyter notebooks and a Docker environment
with the dependencies required to run them.

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1102_MSML610_Fall2026_AutoGluon_Project1/README.md):
  Project overview, environment setup instructions, modeling approach,
  and experimental results.
- [`autogluon.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1102_MSML610_Fall2026_AutoGluon_Project1/autogluon.API.ipynb):
  Introduction to the main AutoGluon classes and methods using a
  self-contained synthetic regression example.
    - Configuring and training a `TabularPredictor`
    - Generating predictions and evaluating model performance
    - Comparing trained models using a leaderboard
    - Interpreting feature importance
    - Saving and loading trained predictors
- [`autogluon.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1102_MSML610_Fall2026_AutoGluon_Project1/autogluon.example.ipynb):
  End-to-end regression example using the
  [2019 NYC Airbnb dataset](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).
    - Data exploration and preprocessing
    - Model training and evaluation using MAE, RMSE, and R²
    - Comparison with a linear regression baseline using the same
      input features
    - Interpretation of permutation feature importance
    - Analysis of pricing patterns across boroughs, room types,
      and amenities mentioned in listing titles
    - Evaluation of model performance with and without listing titles
