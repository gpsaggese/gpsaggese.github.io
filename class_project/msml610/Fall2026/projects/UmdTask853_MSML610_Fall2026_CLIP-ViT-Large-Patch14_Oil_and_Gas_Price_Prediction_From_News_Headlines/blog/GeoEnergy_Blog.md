---
title: "GeoEnergy: Can Headlines Improve Oil and Gas Price Forecasts?"
draft: true
authors:
    - shashk09-coder
date: 2026-12-20
description: A research investigation of frozen CLIP embeddings and adaptive residual corrections to numerical energy forecasts.
categories:
    - Machine Learning
    - AI Research
---

TL;DR: GeoEnergy tests whether frozen CLIP news embeddings improve numerical oil and gas price forecasts. Selected longer horizons improve in the exploratory evaluation, while short-horizon gains are generally small.

<!-- more -->

**Shashank Ashoka · University of Maryland · MSML610, Fall 2026 · Research project**

A change in the physical supply of energy can affect markets before its consequences are visible in a historical price series. A headline about a production cut, a pipeline outage, or an unexpected shift in demand contains information that a price-only model may not represent explicitly. But news is noisy: a headline might describe a past price movement, repeat an old announcement, or report an event that was already anticipated. More news is not automatically more useful information.

GeoEnergy investigates a specific question: **can a frozen vision-language model's text representations improve forecasts of WTI crude oil, Brent crude oil, and Henry Hub natural gas beyond a strong numerical forecasting baseline?**

## Two complementary experts

The numerical expert uses historical spot-price observations and multi-scale features. Its V9 implementation combines numerical candidates through an expanding historical replay. Prices provide the primary prediction. The news expert uses the text tower of [OpenAI CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14), originally trained to align image and text representations. We keep its parameters frozen and use the 768-dimensional text representation rather than asking a language model to invent a future price.

News observations are routed to the applicable commodity group and aggregated across five past windows: 7, 30, 90, 180 and 365 calendar days. Principal component analysis compresses the embeddings using only training observations. Headline counts form a distinct control, allowing us to ask whether semantic content adds anything beyond the volume of coverage.

The news branch does not replace the numerical prediction. It estimates the residual, or difference between a matured historical numerical forecast and its actual outcome. A monthly, commodity- and horizon-specific gate controls the magnitude of the correction. When the available history cannot justify a correction, the system retains the numerical prediction.

```mermaid
flowchart LR
    P[Historical spot prices] --> N[Frozen V9 numerical forecast]
    H[Energy news headlines] --> C[Frozen CLIP text encoder]
    C --> W[Five temporal windows and train-only PCA]
    H --> V[Coverage and volume features]
    W --> R[Residual Ridge]
    V --> R
    E[Matured forecast errors] --> R
    E --> G[Monthly gate from matured replay errors]
    R --> X[Weighted residual correction]
    G --> X
    N --> F[Final return forecast]
    X --> F
    F --> Q[Target price estimate]
```

This is the V6.4 research extension. The original API tutorial demonstrates how CLIP tokenizes text, generates embeddings and measures similarity. The project example includes a small executable modeling exercise as well as the separate V6.4 historical replay.

## What did we observe?

We tested six horizons: 1, 5, 21, 63, 126 and 252 observed quote sessions. The latest V6.4 archive includes 21,996 forecasts from 2021 through 2025, with 2024–2025 used for the exploratory evaluation. Each comparison uses the same forecast origins and outcomes as the frozen V9 numerical baseline. The metric below is the percentage reduction in **log-return RMSE**; positive means less error, not a percentage gain in the commodity price.

| Commodity | Horizon | News variant | Numerical baseline RMSE reduction |
|---|---:|---|---:|
| Brent | 63 sessions | Gated CLIP only | 3.79% |
| Brent | 126 sessions | Gated CLIP only | 13.24% |
| WTI | 63 sessions | Gated CLIP only | 2.99% |
| WTI | 126 sessions | Gated CLIP only | 9.87% |
| Henry Hub | 252 sessions | Gated CLIP + counts | 11.88% |
| Henry Hub | 63 sessions | Gated CLIP + counts | -0.38% |

These are selected configurations, not an overall leaderboard. The full results contain all commodities, horizons and ablations. Short-horizon corrections were generally negligible. Even at medium horizons, the combined headline-count and CLIP variant does not always help: separating the semantics from counts produced stronger results in some oil configurations. No-change remains a meaningful reference.

A second question is whether adding CLIP helps when a model already has news-count features. The combined semantic-plus-count model reduced RMSE relative to the gated counts-only comparison by 0.70% for Brent at 21 sessions and 0.73% for WTI at 21 sessions. The paired comparisons are small and exploratory; their importance is that they distinguish semantic information from volume alone.

An independent calculation from the supplied saved forecasts reproduced 882 metric rows and 630 paired point estimates, including the numerical fallback and gate arithmetic. This is an archive-level verification, not a reproduction of all original model training.

## Why this is useful, and what it cannot tell us

Consider an illustrative production cut, announced before a forecast origin. Its economic importance depends on which fuel is affected, whether the announcement changes expected deliveries and whether the news is new. A price model summarizes prior market behavior; the semantic branch can provide an additional correction informed by historical patterns. It cannot guarantee that any specific announcement increases prices, and an article's recurrence does not prove independent confirmation. The current model learns an aggregate correction and does not establish the causal influence of an individual news article.

There are other limitations. The evaluated period was examined repeatedly during research, the longer-horizon targets overlap, and yearly targets offer too few independent blocks for a reliable confidence interval in the latest evaluation. Historical publication dates and news snapshots do not independently establish point-in-time availability. The study does not claim state-of-the-art forecasting, a trading strategy, or a production live prediction service.

The final study retains the V6.4 input protocol. Additional source-expansion experiments did not establish a consistent improvement; more coverage is not automatically more predictive. A future study should use point-in-time verified article content and a fresh evaluation period.

## From many experiments to one final model

We evaluated numerical forecasting candidates including DLinear, PatchTST, iTransformer, TimeXer and TimeMixer; compared frozen CLIP with CrudeBERT and financial FinBERT in separate evaluations; and tried E5, Qwen-derived features, event-aware selection and gated residual fusion. The protocols differ, so the research journey shows within-experiment RMSE comparisons rather than ranking unrelated scores. The complete V6.4 figure reports the selected model against the same frozen numerical expert, with confidence intervals where available.

![Paired RMSE comparisons](../paper/figures/v64_forest.png)

![Brent price replay](../paper/figures/v64_brent_forecast.png)

The upper price plot uses observed FRED/EIA spot quotes as the realized outcomes. Its lower panel shows cumulative reductions in squared return error. It is an archived replay, not a future market forecast or a causal event study.

## Explore the project

- [Project README and reproduction instructions](../README.md)
- [Research paper](../paper/GeoEnergy.pdf) — consult the version and evaluation period discussed in the paper.
- [CLIP API tutorial](../clip.API.ipynb)
- [Executable forecasting example](../clip.example.ipynb)
- [Research journey and live-generated plots](../demo/GeoEnergy_Research_Journey.ipynb)
- [Offline V6.4 demonstration](../demo/GeoEnergy_V64_Demo.ipynb)
- [Complete V6.4 scores](../results/v64/metrics.csv)
- [Matched news comparisons](../results/v64/paired_comparisons.csv)
- [V6.4 source and frozen input requirements](../experiments/final/v64/README.md)

The project demonstrates both the promise and the limits of applying a general-purpose multimodal encoder to an economic forecasting task. The empirical goal is not to force news to influence every forecast, but to measure its incremental predictive information against a credible numerical control.
