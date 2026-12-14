---
title: "NetworkX in 60 Minutes"
draft: true
authors:
  - umdHSacks
  - gpsaggese
date: 2026-12-14
description:
categories:
  - Data Science
  - Python
---

TL;DR: Learn NetworkX by building a stock correlation network and testing
whether its structure predicts which stocks become linked a year later.

<!-- more -->

## Tutorial in 30 Seconds

NetworkX is a pure Python library to build graphs and run graph algorithms on
them (its [wheel on PyPI](https://pypi.org/project/networkx/#files) is tagged
`py3-none-any`).

Key capabilities:

- **Plain data model**:
  - Any hashable Python object except `None` can be a node
  - Nodes and edges carry attributes in dictionaries
- **Algorithms**: shortest paths, centrality, community detection, and link
  prediction as module functions
- **Drawing**: layouts and drawing functions on top of Matplotlib

This tutorial's goal is to show you in 60 minutes:

- The NetworkX API on a toy graph of five stocks, with a time and memory
  comparison against igraph and NetworKit
- A link prediction study on 100 S&P 500 stocks:
  - A graph from the 2024 return correlations
  - Link scores and communities on it
  - A check against the 2025 graph

## Official References

- [NetworkX GitHub repository](https://github.com/networkx/networkx)
- [NetworkX documentation](https://networkx.org/documentation/stable/)

## Tutorial Content

This tutorial includes all the code, notebooks, and Docker files in
[`class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network)

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network/README.md):
  setup and how to run the notebooks
- [`networkx.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network/networkx.API.ipynb):
  primitives, algorithms, drawing, API patterns, and the library comparison
- [`networkx.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network/networkx.example.ipynb):
  the link prediction study, from cached prices to the network plot
- [`networkx_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network/networkx_utils.py):
  the functions that the notebooks call
- [`docs/EXPLAINER.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network/docs/EXPLAINER.md):
  method, results, design decisions, and limitations
