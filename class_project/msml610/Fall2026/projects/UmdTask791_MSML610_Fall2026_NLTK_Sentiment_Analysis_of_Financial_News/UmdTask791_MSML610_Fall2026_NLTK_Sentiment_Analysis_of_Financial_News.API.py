# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # NLTK API: the building blocks of sentiment analysis
#
# - This notebook introduces the NLTK tools used to classify the sentiment of
#   financial news, on a few headlines that are small enough to check by hand
# - The pedagogical arc:
#   - Text processing: split, filter, and normalize the words
#   - Word statistics with `FreqDist`
#   - Lexicon-based sentiment with `SentimentIntensityAnalyzer` (VADER)
#   - Trained model with `NaiveBayesClassifier`
#   - Project wrappers: the same steps through the utils module
# - The full experiment on the Financial PhraseBank dataset is in the paired
#   `*.example.ipynb` notebook
# - References:
#   - [NLTK documentation](https://www.nltk.org/)
#   - [NLTK book](https://www.nltk.org/book/)

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer

# %%
import helpers.hnotebook as hnotebook

import UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News_utils as utils

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## Library Overview
#
# - **What problem it solves**: NLTK builds a text-processing pipeline step by
#   step, where each step can be inspected
# - **Key abstraction**: plain Python objects
#   - A text is a string
#   - A tokenized text is a list of strings
#   - A featurized text is a dictionary
# - **Mental model**:
#
# | Object | Description | Comments |
# |--------|-------------|----------|
# | `nltk.download(name)` | Fetches a corpus or a model | Needed once per machine |
# | `nltk.word_tokenize(text)` | Splits a text into tokens | Returns `List[str]` |
# | `stopwords.words("english")` | Common words with little meaning | Returns `List[str]` |
# | `WordNetLemmatizer().lemmatize(word)` | Dictionary form of a word | Assumes a noun by default |
# | `nltk.FreqDist(tokens)` | Counts the tokens | Works like a `dict` |
# | `SentimentIntensityAnalyzer()` | VADER, rules and a lexicon | No training needed |
# | `nltk.NaiveBayesClassifier` | Trained classifier | Input is `(features, label)` pairs |
#
# - **Key classes**:
#   - `FreqDist`: word counts
#   - `SentimentIntensityAnalyzer`: scores the sentiment from a lexicon
#   - `NaiveBayesClassifier`: learns the sentiment from labeled examples

# %% [markdown]
# # Part 1: Text Processing

# %% [markdown]
# ## Cell 1.1: Download the NLTK resources
#
# - NLTK ships the code and the data separately
# - The utils function downloads the tokenizer, the stopwords, WordNet, and the
#   VADER lexicon

# %%
# Download the corpora and the models used in this notebook.
utils.download_nltk_resources()
print("nltk.__version__=", nltk.__version__)

# %% [markdown]
# ## Cell 1.2: Tokenization
#
# - `word_tokenize()` splits a text into words, numbers, and punctuation

# %%
# Split a headline into tokens.
headline = "Apple shares rise 5% after strong quarterly earnings."
tokens = nltk.word_tokenize(headline)
print("tokens=", tokens)
# Outcome: `5` and `%` are separate tokens, and so is the final period.

# %% [markdown]
# ## Cell 1.3: Stopword removal
#
# - Stopwords such as "after" and "the" are frequent but carry little sentiment
# - `isalpha()` also drops the numbers and the punctuation

# %%
# Keep only the lowercase words that are not stopwords.
stop_words = set(stopwords.words("english"))
filtered_tokens = [
    token.lower()
    for token in tokens
    if token.isalpha() and token.lower() not in stop_words
]
print("filtered_tokens=", filtered_tokens)
# Outcome: "after", the number, and the punctuation are gone.

# %%
# Check which negations are in the stopword list.
negations = sorted({"no", "nor", "not"} & stop_words)
print("negations=", negations)
# Outcome: NLTK treats the negations as stopwords. The project keeps them, since
# "not profitable" and "profitable" have different sentiment.

# %% [markdown]
# ## Cell 1.4: Lemmatization
#
# - A lemma is the dictionary form of a word
# - Mapping "shares" and "share" to the same token gives the classifier more
#   examples of each word

# %%
# Convert the words to their dictionary form.
lemmatizer = WordNetLemmatizer()
lemmas = [lemmatizer.lemmatize(token) for token in filtered_tokens]
print("lemmas=", lemmas)
# Outcome: only "shares" changes, and it becomes "share".

# %%
# Compare the default lemma with the lemma of the same word used as a verb.
word = "reported"
print("noun lemma=", lemmatizer.lemmatize(word))
print("verb lemma=", lemmatizer.lemmatize(word, pos="v"))
# Outcome: `lemmatize()` assumes a noun, so it leaves verb forms unchanged.

# %% [markdown]
# # Part 2: Word Statistics

# %% [markdown]
# ## Cell 2.1: Word frequencies
#
# - `FreqDist` counts the tokens and returns the most common ones

# %%
# Count the words of a few headlines.
headlines = [
    "Apple shares rise after strong earnings",
    "Tesla shares fall after weak earnings",
    "Microsoft reports strong quarterly earnings",
    "Apple reports record quarterly profit",
    "Tesla shares rise after positive news",
]
words = [
    token
    for text in headlines
    for token in nltk.word_tokenize(text.lower())
    if token.isalpha() and token not in stop_words
]
word_freq = nltk.FreqDist(words)
display(pd.DataFrame(word_freq.most_common(5), columns=["word", "count"]))
# Outcome: "shares" and "earnings" are the most common words.

# %% [markdown]
# # Part 3: Lexicon-Based Sentiment

# %% [markdown]
# ## Cell 3.1: VADER scores
#
# - VADER looks up each word in a lexicon of scored words and applies rules, e.g.,
#   for negations and capital letters
# - The `compound` score summarizes a text with a number between -1 and 1

# %%
# Score one headline for each sentiment.
sample_headlines = [
    "Company reports excellent profits and strong growth",
    "Company suffers heavy losses and declining revenue",
    "Company announces its quarterly earnings report",
]
analyzer = SentimentIntensityAnalyzer()
scores_df = pd.DataFrame(
    [analyzer.polarity_scores(text) for text in sample_headlines],
    index=sample_headlines,
)
# Convert the compound score into a label.
scores_df["label"] = scores_df["compound"].map(utils.vader_score_to_label)
display(scores_df)
# Outcome: the three headlines are positive, negative, and neutral.

# %%
# Score two headlines where the sentiment depends on finance knowledge.
finance_headlines = [
    "Operating profit rose to EUR 13 mn from EUR 8 mn",
    "Operating profit fell to EUR 8 mn from EUR 13 mn",
]
for text in finance_headlines:
    print("text=", text)
    print("compound=", analyzer.polarity_scores(text)["compound"])
# Outcome: both headlines get the same score. "Profit" is in the lexicon, while
# "rose" and "fell" are not, so VADER can't tell a good result from a bad one.

# %% [markdown]
# # Part 4: Trained Sentiment

# %% [markdown]
# ## Cell 4.1: Bag-of-words features
#
# - NLTK classifiers take a dictionary of features for each text
# - Here a feature states that a word is present


# %%
# Convert a text into features.
def extract_word_features(text):
    """
    Map each word of a text to `True`.
    """
    tokens = nltk.word_tokenize(text.lower())
    return {token: True for token in tokens if token.isalpha()}


print("features=", extract_word_features("Company reports strong profits"))

# %% [markdown]
# ## Cell 4.2: Train the Naive Bayes classifier
#
# - `NaiveBayesClassifier.train()` takes a list of `(features, label)` pairs

# %%
# Train on a small labeled dataset.
training_data = [
    ("Company reports strong profits", "positive"),
    ("Stock prices rise after excellent earnings", "positive"),
    ("Revenue growth exceeds expectations", "positive"),
    ("Company announces record profits", "positive"),
    ("Company reports heavy losses", "negative"),
    ("Stock prices fall after weak earnings", "negative"),
    ("Revenue declines below expectations", "negative"),
    ("Company faces serious financial problems", "negative"),
    ("Company announces quarterly results", "neutral"),
    ("Board meeting scheduled for Monday", "neutral"),
    ("Company releases annual report", "neutral"),
    ("Shareholders attend annual meeting", "neutral"),
]
train_features = [
    (extract_word_features(text), label) for text, label in training_data
]
classifier = nltk.NaiveBayesClassifier.train(train_features)
print("classifier.labels()=", classifier.labels())

# %% [markdown]
# ## Cell 4.3: Classify a new headline

# %%
# Predict the label and the probability of each label.
test_headline = "Company reports strong revenue growth"
test_features = extract_word_features(test_headline)
print("prediction=", classifier.classify(test_features))
probabilities = classifier.prob_classify(test_features)
for label in utils.SENTIMENT_LABELS:
    print(label, "probability=", round(probabilities.prob(label), 3))
# Outcome: the headline is positive.

# %% [markdown]
# ## Cell 4.4: Inspect the classifier
#
# - The likelihood ratio tells how much more likely a feature is in one class than
#   in another

# %%
# Print the features with the highest likelihood ratio.
classifier.show_most_informative_features(5)
# Outcome: the value `None` means that the word is absent. With 12 headlines the
# absence of a word is as informative as its presence. With thousands of
# headlines the words themselves are at the top.

# %% [markdown]
# # Part 5: Project Wrappers

# %% [markdown]
# ## Cell 5.1: Preprocess and featurize
#
# - The utils module wraps the steps above, so that the example notebook and the
#   unit tests use the same code
#   - `preprocess_text()`: tokenize, drop the stopwords, and lemmatize
#   - `extract_features()`: bag-of-words features of the preprocessed text

# %%
# Preprocess a headline with a negation.
headline = "The company did not report profits in 2009."
print("tokens=", utils.preprocess_text(headline))
print("features=", utils.extract_features(headline))
# Outcome: "not" is kept, while the other stopwords and the year are dropped.

# %% [markdown]
# ## Cell 5.2: Train and evaluate
#
# - `train_naive_bayes()` and `predict_naive_bayes()` work on raw headlines
# - `evaluate_predictions()` returns the accuracy and the macro F1

# %%
# Train on the small dataset and classify three new headlines.
train_headlines, train_labels = zip(*training_data)
wrapped_classifier = utils.train_naive_bayes(train_headlines, train_labels)
new_headlines = [
    "Company reports record growth",
    "Company reports weak revenue and heavy losses",
    "Annual shareholders meeting scheduled",
]
new_labels = ["positive", "negative", "neutral"]
predictions = utils.predict_naive_bayes(wrapped_classifier, new_headlines)
print("predictions=", predictions)
print("metrics=", utils.evaluate_predictions(new_labels, predictions))
# Outcome: this only shows how to call the functions. Three headlines are too few
# to measure the quality of a classifier.

# %% [markdown]
# ## Summary: The Mental Model
#
# - NLTK represents each step of the pipeline with plain strings, lists, and
#   dictionaries, so every intermediate result can be printed
# - Preprocessing is a set of choices, e.g., keeping the negations matters for
#   sentiment
# - VADER needs no training, but it misses words that have a meaning only in finance
# - `NaiveBayesClassifier` learns these words from labeled headlines, and
#   `show_most_informative_features()` shows what it learned
