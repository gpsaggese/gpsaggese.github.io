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

[NLTK](https://www.nltk.org/) (Natural Language Toolkit) is a Python library for
working with text. Most steps return a plain string, list, or dictionary, so
you can print the result and see what happened to your sentence.

The tutorial uses four parts of the library:

- **Text processing**: Split a sentence into words, drop the common ones, and reduce
  the rest to their dictionary form
- **Word statistics**: Count which words show up the most
- **VADER**: Score the sentiment of a sentence with a ready-made word list
- **Naive Bayes**: Train a classifier on examples that people have labeled

Financial headlines are a good test for these tools. "Operating profit rose" and
"Operating profit fell" differ by one word, but they mean opposite things to an
investor.

In 60 minutes you will learn:

- How the basic NLTK functions work, on headlines short enough to check by hand
- How to use them on a dataset of more than 4,800 real headlines
- How a word list compares with models that learn from labeled examples

On 968 test headlines, the best model was a tuned linear SVM from scikit-learn, with
a macro F1 of 0.74. VADER reached 0.49. Its word list is made for general text, so it
often misses what counts as good or bad news in finance.

You need basic Python and Docker. You don't need a finance background.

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
  The full project, from the raw headlines to the comparison of the models
- [`NLTK_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News_utils.py):
  The functions shared by the two notebooks

I shortened the names of the notebooks and the utils file here. In the repository they
start with the full project name. Run the API notebook first, then the example.
