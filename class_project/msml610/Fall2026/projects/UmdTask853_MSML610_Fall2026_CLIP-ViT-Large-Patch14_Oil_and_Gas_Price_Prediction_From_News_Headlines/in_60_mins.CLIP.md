---
title: "CLIP in 60 Minutes: From Multimodal Embeddings to Energy Price Forecasting"
draft: true
authors:
    - shashk09-coder
date: 2026-12-19
description: Learn how to use frozen CLIP embeddings and evaluate their contribution to energy price forecasting.
categories:
    - Machine Learning
    - AI Tools
---

TL;DR: Learn to extract CLIP embeddings and test whether news semantics improve energy return forecasts beyond historical prices.

<!-- more -->

## Tutorial in 30 Seconds

**Contrastive Language-Image Pre-training (CLIP)** is a multimodal model
introduced by OpenAI that learns a shared representation of images and text
through contrastive learning. Unlike conventional supervised image classifiers,
CLIP can compare images with natural-language descriptions without training a
new classifier for every task.

Key capabilities:

- **Text encoding**: Represent natural-language descriptions as dense vectors.
- **Image encoding**: Project images into the same embedding space as text.
- **Semantic similarity**: Compare normalized representations using cosine
  similarity.
- **Zero-shot recognition**: Compare images with candidate textual descriptions
  without task-specific classifier training.
- **Transfer learning**: Reuse frozen representations as features for downstream
  machine learning models.

This tutorial uses the pretrained CLIP ViT-L/14 checkpoint, whose projected
embeddings have 768 dimensions. Rather than fine-tuning the model, we use its
frozen text encoder to investigate a financial forecasting problem: can the
semantic content of energy news improve predictions beyond historical prices?

Consider two headlines describing an oil production cut and an increase in
production. Both concern supply, but their economic implications may differ.
CLIP provides a representation of their content; a downstream forecasting model
must learn whether that representation contains useful predictive information.
Semantic similarity alone does not establish market direction or causality.

This tutorial's goal is to show you in 60 minutes:

- How to load CLIP, tokenize text, encode images and text, and compute similarity.
- How to construct daily news representations and economic prompt features.
- How to align news with market observations without using future headlines.
- How to compare price-only and news-conditioned models on chronological splits.
- How to interpret multi-horizon forecasts, ablations, and limitations.

## Official References

- [CLIP paper: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [OpenAI CLIP repository](https://github.com/openai/CLIP)
- [Hugging Face CLIP documentation](https://huggingface.co/docs/transformers/model_doc/clip)
- [CLIP ViT-L/14 checkpoint](https://huggingface.co/openai/clip-vit-large-patch14)

## Tutorial Content

The code, notebooks, and Docker configuration are available in the
[GeoEnergy project submission (PR #1193)](https://github.com/gpsaggese/gpsaggese.github.io/pull/1193).
The following files are located in the assigned MSML610 project directory:

- [`README.md`](README.md): Environment setup, data requirements, experimental
  design, results, and reproducibility instructions.
- Docker configuration and standardized scripts for building and running the
  tutorial environment.
- [`clip.API.ipynb`](clip.API.ipynb): Core CLIP APIs and representation learning.
    - Load the pretrained model and inspect its architecture.
    - Encode text and images and examine normalized embeddings.
    - Compute cosine similarities and compare economic prompts.
    - Aggregate headline embeddings into daily representations.
- [`clip.example.ipynb`](clip.example.ipynb): End-to-end energy forecasting.
    - Load historical spot prices and financial headlines.
    - Construct price lags, momentum, volatility, and news features.
    - Compare zero-return, training-mean, price-only Ridge, and CLIP-enhanced
      Ridge models using chronological evaluation.
    - Fit preprocessing and dimensionality reduction on training data only.
    - Examine saved multi-horizon research results and forecast-level ablations.
- [`clip_utils.py`](clip_utils.py): Reusable interfaces for CLIP encoding,
  feature construction, and forecast evaluation.
- [`demo/GeoEnergy_Demo.ipynb`](demo/GeoEnergy_Demo.ipynb): A separate historical
  case study of the June 2025 energy market and annual forecast behavior.

The API and example notebooks were executed successfully in Docker. The example
uses a bounded 2018–2019 real-data experiment with at most 256 selected headlines
by default to limit computation. The initial model download can extend the
runtime beyond the suggested tutorial duration.

## Application: GeoEnergy

GeoEnergy extends the tutorial to forecast West Texas Intermediate (WTI), Brent
crude oil, and Henry Hub natural gas log returns across six horizons: 1, 5, 21,
63, 126, and 252 trading observations.

The research architecture combines a numerical price backbone with a residual
model conditioned on historical news. Frozen CLIP embeddings are aggregated over
7-, 30-, 90-, 180-, and 365-calendar-day windows. An adaptive, constrained gate
controls the contribution of the residual correction to the price forecast.
Monthly expanding training uses completed historical outcomes, and date-only
news is restricted to dates before the forecast origin.

The design tests whether news contributes information beyond price history,
rather than assuming that a larger feature representation necessarily improves
forecast accuracy. Counts-only, CLIP-only, price-residual, and ungated controls
help distinguish the effects of semantic features and fusion.

## Application Results

The saved annual-horizon experiment compares models on 237 common forecast
origins per asset in 2024. RMSE is measured in log-return units; lower is better.

| Asset | Price-only RMSE | Gated news RMSE | Relative RMSE reduction |
|-------|----------------:|----------------:|------------------------:|
| WTI | 0.177090 | 0.157962 | 10.80% |
| Brent | 0.176864 | 0.159796 | 9.65% |
| Henry Hub | 0.543896 | 0.414852 | 23.73% |

The annual experiment shows improvements relative to the price-only Ridge
baseline. However, next-observation forecasts show negligible gains, and some
shorter-horizon results deteriorate. For Henry Hub, certain alternative annual
fusion controls outperform the gated news model.

These results are retrospective, with overlapping long-horizon targets and
repeated examination of the evaluation period. They do not establish prospective
performance, statistical significance, or state-of-the-art forecasting. CLIP
was trained on image-text pairs rather than financial news, and date-only
headlines do not establish precise real-time availability.

The bounded tutorial trains its own models; the extended research section
analyzes saved forecasts. Full historical retraining requires additional caches
and inputs described in the project documentation.

## Data Sources

- [FRED WTI crude oil spot prices](https://fred.stlouisfed.org/series/DCOILWTICO)
- [FRED Brent crude oil spot prices](https://fred.stlouisfed.org/series/DCOILBRENTEU)
- [FRED Henry Hub natural gas spot prices](https://fred.stlouisfed.org/series/DHHNGSP)
- [ABC News: A Million Headlines](https://www.kaggle.com/datasets/therohk/million-headlines)
- [FNSPID financial news dataset](https://github.com/Zdong104/FNSPID_Financial_News_Dataset)
- [GDELT Project](https://www.gdeltproject.org/)

## Use of AI Tools

OpenAI ChatGPT was used as an AI-assisted development tool for literature
exploration, implementation, debugging, test development, code review, and
technical documentation, including drafting this blog. The reported research
metrics are derived from saved experimental forecasts rather than generated by
the assistant. The author is responsible for reviewing the implementation,
validating results, and interpreting the findings.
