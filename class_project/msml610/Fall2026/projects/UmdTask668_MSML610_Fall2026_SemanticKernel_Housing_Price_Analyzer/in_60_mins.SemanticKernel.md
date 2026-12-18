---
title: "Semantic Kernel in 60 Minutes"
draft: true
authors:
  - tejarsha1
  - S-Muaz
date: 2026-12-14
description:
categories:
  - AI Tools
  - Machine Learning
---

TL;DR: Learn how Microsoft Semantic Kernel lets a language model call your own
Python functions, by building an agent that analyzes housing prices.

<!-- more -->

## Tutorial in 30 Seconds

Semantic Kernel is an open-source SDK from Microsoft for connecting language
models to your own code. You register Python methods as plugin functions, and
the model decides which of them to call. Semantic Kernel runs the calls and
sends the results back to the model.

Our tutorial uses it to build a housing price analyzer. You ask a question such
as "Compare Linear Regression and Random Forest", and the agent calls the right
analysis functions and answers with their results. The model does not compute
the numbers itself: Python and scikit-learn do the analysis.

This tutorial's goal is to show you in 60 minutes:

- The basic Semantic Kernel API: the kernel, plugins, automatic function
  calling, and execution traces
- A complete example that applies the agent to a real dataset and checks its
  answers against Python

## Official References

- [Semantic Kernel documentation](https://learn.microsoft.com/en-us/semantic-kernel/)
- [Semantic Kernel GitHub repository](https://github.com/microsoft/semantic-kernel)

## The Housing Price Analyzer

The
[UCI Real Estate Valuation dataset](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set)
has 414 house sales from Sindian District, New Taipei City, Taiwan, from 2012
and 2013. The six features are the transaction date, house age, distance to the
nearest MRT station, number of nearby convenience stores, latitude, and
longitude. The target is the price per unit area.

The agent sees six plugin functions: `dataset_summary`, `explore_data`,
`analyze_correlations`, `compare_models`, `evaluate_models`, and
`explain_models`. Each one wraps our Python analysis code. The instructions ask
the model to call only the functions a question needs, and all six for "Give me
a complete housing analysis". Every call is recorded in an execution trace, and
a check compares the dataset facts, test metrics, coefficients, and importances
in the answer with the function results.

## Results

We compare Linear Regression and Random Forest on the same 80/20 split, with 83
sales in the test set:

| Model             | Test MAE | Test RMSE | Test R² |
| ----------------- | -------: | --------: | ------: |
| Linear Regression |   5.3054 |    7.3148 |  0.6811 |
| Random Forest     |   3.9652 |    5.6705 |  0.8083 |

Random Forest is better on this split. Five-fold cross-validation on the
training data gives lower R² for both models (0.548 for Linear Regression and
0.657 for Random Forest), so this test split is a favorable one. Random Forest
still has the lower test RMSE in 9 of 10
different train/test splits. Distance to the nearest MRT station has the
strongest correlation with price (Pearson -0.67) and the highest Random Forest
importance. This is an association, not a cause.

## Tutorial Content

This tutorial includes all the code, notebooks, and Docker files in
[the project folder](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer)

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer/README.md):
  how to build the Docker image and start JupyterLab
- [`UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.API.ipynb):
  the Semantic Kernel API on synthetic data, with a scripted model so that it
  runs offline
- [`UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.example.ipynb):
  the full analysis of the UCI data and the agent's answers, using recorded
  Groq answers by default
- [`TECHNICAL_GUIDE.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer/TECHNICAL_GUIDE.md):
  setup, architecture, the six functions, and tests
- [`REPORT.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer/REPORT.md):
  methodology, results, and limitations

Live answers use Groq or a local Ollama model, configured in a `.env` file.
