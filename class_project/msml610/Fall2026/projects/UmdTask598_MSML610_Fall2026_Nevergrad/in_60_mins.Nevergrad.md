---
title: "Nevergrad in 60 Minutes"
draft: true
authors:
    - jkelle11-source
date: 2026-12-17
description:
categories:
    - Machine Learning
    - Python
---

TL;DR: Learn Nevergrad, a library of gradient-free optimizers, in 60 minutes by
building cost-aware stock and bond portfolios with its multi-objective
ask-and-tell loop.

<!-- more -->

## Tutorial in 30 Seconds

Nevergrad is a Python library from Facebook Research for optimizing a function
that you can only evaluate: no gradient and no formula to exploit, e.g., a
simulation, a backtest, or a model's validation score.

Key capabilities:

- **Composable search spaces**: `ng.p.Array`, `ng.p.Choice`, and `ng.p.Dict`
  mix real numbers and discrete choices in one parametrization
- **The ask-and-tell loop**: the optimizer proposes candidates and learns only
  from the losses you report, so the loss function stays in your code
- **Cheap constraints**: `register_cheap_constraint()` rejects an invalid
  candidate before it costs an evaluation
- **Several objectives**: `tell()` takes a list of losses, and `pareto_front()`
  returns the candidates that no other one beats on every loss
- **Many algorithms behind one interface**: `NGOpt` picks an algorithm for the
  problem, and `RandomSearch` gives the honest baseline at the same budget

This tutorial's goal is to show you in 60 minutes:

- The basic API of Nevergrad, on toy losses with known answers
- A complete application: choosing the weights of nine exchange-traded funds and
  how often to rebalance them, trading risk against return net of trading costs,
  with no fund above 40%, then testing the chosen portfolios on years the
  optimizer never saw

## Official References

- [Nevergrad GitHub Repository](https://github.com/facebookresearch/nevergrad)
- [Nevergrad Documentation](https://facebookresearch.github.io/nevergrad/)

## Tutorial Content

This tutorial includes all the code, notebooks, and Docker containers in
[class_project/msml610/Fall2026/projects/UmdTask598_MSML610_Fall2026_Nevergrad](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask598_MSML610_Fall2026_Nevergrad)

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask598_MSML610_Fall2026_Nevergrad/README.md):
  Setup, the Nevergrad features used, the design decisions, and the results
- A Docker system to build and run the environment using our standardized
  approach
- [`nevergrad.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask598_MSML610_Fall2026_Nevergrad/nevergrad.API.ipynb):
  Tutorial notebook on parameters, optimizers, the ask-and-tell loop,
  constraints, several losses, and the Pareto front
- [`nevergrad.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask598_MSML610_Fall2026_Nevergrad/nevergrad.example.ipynb):
  Complete application to a portfolio of nine funds
    - Data and walk-forward folds: train on 5 years, test on the next one
    - Baselines to beat: equal weights and minimum variance
    - Cost-aware losses and the 40% cap as a cheap constraint
    - Pareto fronts from `NGOpt` and `RandomSearch` at an equal budget
    - Out-of-sample tests against the baselines, and robustness across seeds
      and trading costs
    - Two bonus objectives, tail risk and drawdown, and a comparison with
      Optuna and Ax for hyperparameter search
- [`nevergrad.example.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask598_MSML610_Fall2026_Nevergrad/nevergrad.example.py):
  Stand-alone script version of the example, which runs headless
- [`nevergrad_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask598_MSML610_Fall2026_Nevergrad/nevergrad_utils.py):
  Utility functions used by both notebooks
