---
title: "NLTK in 60 Minutes"
draft: true
authors:
    - DharshanSenthilkumar
date: 2026-12-17
description: Learn NLTK in 60 minutes by classifying the sentiment of financial news headlines.
categories:
    - Machine Learning
    - Python
---

TL;DR: Learn NLTK in 60 minutes by teaching a computer to tell good financial news
from bad.

<!-- more -->

## Tutorial in 30 Seconds

"Operating profit rose" and "Operating profit fell" differ by only one word, but to an
investor they mean opposite things. Can a computer tell them apart? This tutorial
answers that question with [NLTK](https://www.nltk.org/) (Natural Language Toolkit), a
Python library for working with text.

I use four parts of NLTK:

- **Text processing**: Split a sentence into words, drop the common ones, and reduce
  the rest to their dictionary form
- **Word statistics**: Count which words appear most often
- **VADER**: Score the sentiment of a sentence with a ready-made word list
- **Naive Bayes**: Train a classifier on headlines that people have already labeled

In 60 minutes, you will learn:

- How the basic NLTK functions work, using headlines short enough to check by hand
- How to apply them to a dataset of more than 4,800 real headlines
- How a ready-made word list compares with models that learn from labeled examples

The comparison was not close. On 968 test headlines, VADER reached a macro F1 (the
average score over the three sentiment classes) of 0.49. My best model, a tuned linear
SVM from scikit-learn, reached 0.74. VADER's word list was built for general text, so it
gives the same score to a profit that rose and a profit that fell.

You need basic Python and Docker, but no finance background.

## Official References

- [NLTK documentation](https://www.nltk.org/)
- [NLTK book](https://www.nltk.org/book/)
- [NLTK GitHub repository](https://github.com/nltk/nltk)
- [Financial PhraseBank dataset](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)

## Tutorial Content

The code, the notebooks, and the Docker setup are in the
[project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News):

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News/README.md):
  How to build the Docker image and start Jupyter
- [`NLTK.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News.API.ipynb):
  The NLTK functions, one at a time
- [`NLTK.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News.example.ipynb):
  The full project, from the raw headlines to the final model comparison
- [`NLTK_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News_utils.py):
  The functions shared by the two notebooks

Start with the API notebook, then move on to the example. I shortened the names of the
notebooks and the utils file here. In the repository, they start with the full project
name.
