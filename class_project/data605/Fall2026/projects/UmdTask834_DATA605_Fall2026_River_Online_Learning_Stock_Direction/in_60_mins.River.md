---
title: "River in 60 Minutes"
draft: false
authors:
    - BrandonWilsonProjects
date: 2026-12-09
description:
categories:
    - Machine Learning
    - Data Science
---

TL;DR: Learn online machine learning with River in 60 minutes, then see why
adapting to new data does not always help.

<!-- more -->

## What is River?

River is a Python library for online machine learning (models that learn from
one example at a time as data arrives, instead of being trained once on a full
table). Every model learns with `learn_one` and predicts with `predict_one`.
Furthermore, its scalers keep running statistics, so they never use future
data, and its drift detectors (such as ADWIN) flag when a data stream changes.
Hence, River fits data that never stops coming: prices, sensor readings, or
user clicks.

## What does this tutorial cover?

In 60 minutes, you will learn River's core API on a small built-in dataset,
then follow a complete example: predicting whether a stock closes higher
tomorrow, replayed day by day from 2010 to 2026, exactly as a trader would
have seen it. Moreover, the example asks an honest question: does adapting
to new data actually help? For next-day stock direction, it does not. A model
frozen after 2014 beat the same model that kept learning, and the most
adaptive models did worst.

## Official References

- [River GitHub Repository](https://github.com/online-ml/river)
- [River Documentation](https://riverml.xyz/)

## Where is the tutorial?

All code, notebooks, and Docker files are in
[`UmdTask834_DATA605_Fall2026_River_Online_Learning_Stock_Direction`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Fall2026/projects/UmdTask834_DATA605_Fall2026_River_Online_Learning_Stock_Direction):

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask834_DATA605_Fall2026_River_Online_Learning_Stock_Direction/README.md):
  setup, findings, and design decisions
- [`river.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask834_DATA605_Fall2026_River_Online_Learning_Stock_Direction/river.API.ipynb):
  River's core API (online learning, pipelines, progressive validation, and
  drift detection)
- [`river.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask834_DATA605_Fall2026_River_Online_Learning_Stock_Direction/river.example.ipynb):
  the full stock example (11 River models, baselines, drift, and a trading
  backtest)
- [`river_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask834_DATA605_Fall2026_River_Online_Learning_Stock_Direction/river_utils.py):
  the functions behind the notebooks, with unit tests in `test/`
