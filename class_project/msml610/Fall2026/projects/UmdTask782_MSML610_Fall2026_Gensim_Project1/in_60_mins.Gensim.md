---
title: "Gensim in 60 Minutes"
draft: true
authors:
    - vaibhavdevarapalli
date: 2026-12-16
description: Learn Gensim in 60 minutes with a sentiment classifier for financial news.
categories:
    - Natural Language Processing
    - AI Tools
---

TL;DR: Learn how to turn raw text into vectors and topics with Gensim in 60
minutes, with hands-on examples covering TF-IDF, LDA, Word2Vec, FastText, and
a sentiment classifier for financial news.

<!-- more -->

## Tutorial in 30 Seconds

[Gensim](https://radimrehurek.com/gensim/) is an open-source Python library for
working with text. It is built for unsupervised learning, so it learns from raw
text without any labels. It is mainly used for topic modeling and word
embeddings.

Key capabilities:

- **Dictionary and bag of words**: Build a vocabulary and turn documents into
  count vectors.
- **TF-IDF**: Reweight the counts so that rare words matter more.
- **Similarity search**: Find the documents closest to a query.
- **Topic modeling**: Learn topics with LDA and score them with a coherence
  measure.
- **Word vectors**: Train Word2Vec and FastText, and load pretrained vectors
  such as GloVe.

This tutorial's goal is to show you in 60 minutes:

- The main classes of the Gensim API, with a small example of each.
- How to use Gensim word vectors for sentiment classification of financial
  news, and how they compare with a TF-IDF baseline.

## Official References

- [Gensim Documentation](https://radimrehurek.com/gensim/)
- [Gensim GitHub Repository](https://github.com/piskvorky/gensim)

## Tutorial Content

This tutorial includes all the code, notebooks, and Docker containers in
[`class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1).

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1/README.md):
  Instructions to build the Docker image and launch Jupyter.
- [`gensim.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1/gensim.API.ipynb):
  Tutorial notebook that goes through the Gensim classes one by one.
- [`gensim.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1/gensim.example.ipynb):
  The full sentiment classifier on the Financial PhraseBank, comparing
  Word2Vec, pretrained GloVe, and TF-IDF.
- [`gensim_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1/gensim_utils.py):
  Helper functions that the cells of both notebooks call.
- [`notebook_skills.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1/notebook_skills.md):
  Which notebook skills were applied.

We recommend completing the API notebook before moving to the example.
