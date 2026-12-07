---
title: "CLIP in 60 Minutes"
draft: true
authors:
  - eunsoo-suk
  - hardikkamboj
  - nishanthadidela
date: 2026-12-07
description:
categories:
  - Deep Learning
  - Machine Learning
---

TL;DR: Learn how to use OpenAI's CLIP in 60 minutes, from comparing images and
texts to predicting the sentiment of tweets with an image.

<!-- more -->

## Tutorial in 30 Seconds

CLIP is a model from OpenAI that connects images and text. It has an image
encoder and a text encoder, trained together on 400 million image and caption
pairs, so that a picture and a sentence that describes it end up close to each
other in the same vector space.

Key capabilities:

- **Shared space for images and text**: Compare any image with any sentence
  using a cosine similarity
- **Zero-shot classification**: Describe each class in words and pick the
  closest one, with no labeled data
- **Search**: Find images from a text query, or similar images from an image
- **Features for small models**: Use the frozen embeddings as inputs to a
  lightweight classifier that trains on a CPU

This tutorial's goal is to show you in 60 minutes:

- The basic API of CLIP (`openai/clip-vit-large-patch14`) with Hugging Face
  `transformers`
- A concrete example of using CLIP to predict the sentiment of tweets that
  contain both an image and a text (MVSA-Multiple dataset)

## Official References

- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [CLIP GitHub Repository](https://github.com/openai/CLIP)
- [Hugging Face CLIP Documentation](https://huggingface.co/docs/transformers/model_doc/clip)

## Tutorial Content

This tutorial includes all the code, notebooks, and Docker containers in
[class_project/msml610/Fall2026/projects/UmdTask593_MSML610_Fall2026_CLIP_ViT_Large_Patch14](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask593_MSML610_Fall2026_CLIP_ViT_Large_Patch14)

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask593_MSML610_Fall2026_CLIP_ViT_Large_Patch14/README.md):
  Instructions to download the data and run the tutorial
- A Docker system to build and run the environment using our standardized
  approach
- [`clip.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask593_MSML610_Fall2026_CLIP_ViT_Large_Patch14/clip.API.ipynb):
  Tutorial notebook on the CLIP API
  - Preprocessing images and texts
  - Embeddings and cosine similarity
  - Zero-shot classification with text prompts
- [`clip.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask593_MSML610_Fall2026_CLIP_ViT_Large_Patch14/clip.example.ipynb):
  Complete sentiment analysis workflow on tweets with an image
  - Baselines: majority class, zero-shot CLIP, and logistic regression on the
    frozen embeddings
  - Custom fusion heads that combine the image and the text of each tweet
- [`clip_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask593_MSML610_Fall2026_CLIP_ViT_Large_Patch14/clip_utils.py):
  Utility functions required by the notebooks
- [`extract_tokens.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask593_MSML610_Fall2026_CLIP_ViT_Large_Patch14/extract_tokens.py):
  Script that extracts the token features used by one of the fusion heads
