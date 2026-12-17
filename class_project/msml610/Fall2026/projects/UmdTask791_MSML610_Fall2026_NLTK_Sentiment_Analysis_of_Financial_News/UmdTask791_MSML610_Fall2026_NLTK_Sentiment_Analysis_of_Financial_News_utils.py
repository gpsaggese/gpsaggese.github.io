"""
Utility functions for the sentiment analysis of financial news headlines.

The functions follow the order of the workflow:
- Set up the loggers and the NLTK resources
- Load, clean, and split the Financial PhraseBank dataset
- Turn a headline into tokens and bag-of-words features
- Predict the sentiment with the baselines, VADER, and the classifiers
- Evaluate, audit, and plot the results

Import as:

import UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News_utils as utils
"""

import functools
import logging
import os
import re
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import kagglehub
import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
import sklearn.base
import sklearn.feature_extraction.text as skltext
import sklearn.metrics as sklmetr
import sklearn.metrics.pairwise as sklpairw
import sklearn.model_selection as sklmosel
import sklearn.pipeline as sklpipel
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer

import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebo

_LOG = logging.getLogger(__name__)

# #############################################################################
# Constants
# #############################################################################

# Keep the classes in the same order in every report and plot.
SENTIMENT_LABELS = ["negative", "neutral", "positive"]
# Use the same color for a class in every plot.
_SENTIMENT_COLORS = {
    "negative": "#d95f5f",
    "neutral": "#7a9cc6",
    "positive": "#63a87c",
}
# Fix the seed so that the split, the folds, and the models are reproducible.
RANDOM_SEED = 42


# #############################################################################
# Setup
# #############################################################################


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


def download_nltk_resources() -> None:
    """
    Download the NLTK corpora and models used in the project.

    NLTK skips the resources that are already up to date.
    """
    resources = [
        # Tokenizer models for `word_tokenize()`.
        "punkt",
        "punkt_tab",
        # Word list for the stopword removal.
        "stopwords",
        # Lexical database for `WordNetLemmatizer`.
        "wordnet",
        "omw-1.4",
        # Sentiment lexicon for `SentimentIntensityAnalyzer`.
        "vader_lexicon",
    ]
    for resource in resources:
        is_ok = nltk.download(resource, quiet=True)
        hdbg.dassert(is_ok, "Can't download the NLTK resource '%s'", resource)


# #############################################################################
# Dataset
# #############################################################################


def load_headlines() -> pd.DataFrame:
    """
    Download the Financial PhraseBank dataset from Kaggle and load it.

    :return: one row per headline with the columns `sentiment` and `headline`
    """
    dataset_dir = kagglehub.dataset_download(
        "ankurzing/sentiment-analysis-for-financial-news"
    )
    file_name = os.path.join(dataset_dir, "all-data.csv")
    hdbg.dassert_file_exists(file_name)
    # The file has no header and it is not encoded in UTF-8.
    headlines_df = pd.read_csv(
        file_name,
        encoding="latin-1",
        header=None,
        names=["sentiment", "headline"],
    )
    return headlines_df


def find_conflicting_headlines(headlines_df: pd.DataFrame) -> List[str]:
    """
    Find the headlines that appear with more than one sentiment label.

    :param headlines_df: data with the columns `sentiment` and `headline`
    :return: headlines with conflicting labels
    """
    label_counts = headlines_df.groupby("headline")["sentiment"].nunique()
    conflicting_headlines = label_counts[label_counts > 1].index.tolist()
    return conflicting_headlines


def clean_dataset(headlines_df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove the headlines with conflicting labels and the repeated headlines.

    :param headlines_df: data with the columns `sentiment` and `headline`
    :return: data with unique headlines and a new index
    """
    # Drop every copy of a conflicting headline, since the correct label is
    # unknown.
    conflicting_headlines = find_conflicting_headlines(headlines_df)
    is_conflicting = headlines_df["headline"].isin(conflicting_headlines)
    clean_df = headlines_df[~is_conflicting]
    # Keep one copy of each repeated headline, so that the same text can't be
    # in both the training and the test set.
    clean_df = clean_df.drop_duplicates(subset=["headline"])
    clean_df = clean_df.reset_index(drop=True)
    return clean_df


def split_dataset(
    clean_df: pd.DataFrame,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Split the headlines into 80% training and 20% test data.

    The split is stratified, so both sets keep the same class distribution.

    :param clean_df: data with the columns `sentiment` and `headline`
    :return: training headlines, test headlines, training labels, test labels
    """
    X_train, X_test, y_train, y_test = sklmosel.train_test_split(
        clean_df["headline"],
        clean_df["sentiment"],
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=clean_df["sentiment"],
    )
    return X_train, X_test, y_train, y_test


# #############################################################################
# Text processing
# #############################################################################


def clean_headline(text: str) -> str:
    """
    Remove the extra whitespace while preserving case and financial symbols.

    :param text: headline, e.g., `"  Profit   rose  10% "`
    :return: cleaned headline, e.g., `"Profit rose 10%"`
    """
    hdbg.dassert_isinstance(text, str, "A headline must be a string")
    return re.sub(r"\s+", " ", text).strip()


def normalize_headline(text: str) -> str:
    """
    Lowercase a headline and remove the extra whitespace.

    :param text: headline, e.g., `"  Profit   rose  10% "`
    :return: normalized headline, e.g., `"profit rose 10%"`
    """
    return clean_headline(text).lower()


@functools.lru_cache(maxsize=None)
def _get_stop_words() -> FrozenSet[str]:
    """
    Return the English stopwords without the negations.

    The negations are kept in the text because they can flip the sentiment.

    :return: words to remove from a headline
    """
    return frozenset(stopwords.words("english")) - {"no", "not", "nor"}


@functools.lru_cache(maxsize=None)
def _get_lemmatizer() -> WordNetLemmatizer:
    """
    Return a lemmatizer shared by all the calls.

    :return: WordNet lemmatizer
    """
    return WordNetLemmatizer()


def preprocess_text(text: str) -> List[str]:
    """
    Convert a headline into normalized tokens.

    The steps are: lowercase, tokenize, drop the tokens that are not words,
    drop the stopwords, and lemmatize.

    :param text: headline, e.g., `"The company did not report profits."`
    :return: tokens, e.g., `["company", "not", "report", "profit"]`
    """
    stop_words = _get_stop_words()
    lemmatizer = _get_lemmatizer()
    tokens = nltk.word_tokenize(text.lower())
    cleaned_tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token.isalpha() and token not in stop_words
    ]
    return cleaned_tokens


def extract_features(text: str) -> Dict[str, bool]:
    """
    Convert a headline into the bag-of-words features used by NLTK.

    The features record which words are present, not how many times.

    :param text: headline, e.g., `"Profits rose"`
    :return: features, e.g., `{"profit": True, "rose": True}`
    """
    return {token: True for token in preprocess_text(text)}


# #############################################################################
# Models
# #############################################################################


def predict_majority_class(y_train: pd.Series, num_samples: int) -> List[str]:
    """
    Predict the most frequent training label for every sample.

    :param y_train: training labels
    :param num_samples: number of predictions to return
    :return: the same label repeated `num_samples` times
    """
    majority_class = y_train.mode()[0]
    return [majority_class] * num_samples


def vader_score_to_label(compound_score: float) -> str:
    """
    Convert a VADER compound score into a sentiment label.

    The thresholds +/-0.05 are the ones recommended by the VADER authors.

    :param compound_score: score between -1 and 1
    :return: one of `SENTIMENT_LABELS`
    """
    if compound_score >= 0.05:
        label = "positive"
    elif compound_score <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return label


def predict_vader(headlines: Sequence[str]) -> List[str]:
    """
    Predict the sentiment of the headlines with the VADER lexicon.

    :param headlines: raw headlines, since VADER uses case and punctuation
    :return: one label per headline
    """
    analyzer = SentimentIntensityAnalyzer()
    predictions = [
        vader_score_to_label(analyzer.polarity_scores(headline)["compound"])
        for headline in headlines
    ]
    return predictions


def train_naive_bayes(
    headlines: Sequence[str], labels: Sequence[str]
) -> nltk.NaiveBayesClassifier:
    """
    Train the NLTK Naive Bayes classifier on bag-of-words features.

    :param headlines: training headlines
    :param labels: training labels
    :return: trained classifier
    """
    hdbg.dassert_eq(len(headlines), len(labels), "Each headline needs a label")
    train_features = [
        (extract_features(headline), label)
        for headline, label in zip(headlines, labels)
    ]
    return nltk.NaiveBayesClassifier.train(train_features)


def predict_naive_bayes(
    classifier: nltk.NaiveBayesClassifier, headlines: Sequence[str]
) -> List[str]:
    """
    Predict the sentiment of the headlines with a trained Naive Bayes model.

    :param classifier: trained classifier
    :param headlines: headlines to classify
    :return: one label per headline
    """
    return [
        classifier.classify(extract_features(headline)) for headline in headlines
    ]


def build_tfidf_pipeline(
    classifier: sklearn.base.ClassifierMixin,
) -> sklpipel.Pipeline:
    """
    Build a pipeline with TF-IDF features followed by a classifier.

    Keeping the vectorizer inside the pipeline makes sure that the vocabulary
    is learned only from the training folds during the cross-validation.

    :param classifier: scikit-learn classifier to train on the features
    :return: untrained pipeline with the steps `tfidf` and `classifier`
    """
    vectorizer = skltext.TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=2
    )
    return sklpipel.Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def get_cv() -> sklmosel.StratifiedKFold:
    """
    Return the five folds used by every cross-validation.

    :return: shuffled and stratified folds with a fixed seed
    """
    return sklmosel.StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_SEED
    )


def cross_validate_macro_f1(
    pipeline: sklpipel.Pipeline, X_train: pd.Series, y_train: pd.Series
) -> pd.Series:
    """
    Estimate the macro F1 of a pipeline using only the training data.

    :param pipeline: untrained pipeline
    :param X_train: training headlines
    :param y_train: training labels
    :return: macro F1 of each fold, followed by `mean` and `std`
    """
    scores = sklmosel.cross_val_score(
        pipeline, X_train, y_train, cv=get_cv(), scoring="f1_macro"
    )
    scores_srs = pd.Series(
        scores, index=[f"fold_{i + 1}" for i in range(len(scores))]
    )
    # Compute both statistics before adding them to the folds.
    mean, std = scores.mean(), scores.std()
    scores_srs["mean"] = mean
    scores_srs["std"] = std
    return scores_srs.rename("macro_f1")


# #############################################################################
# Evaluation
# #############################################################################


def evaluate_predictions(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> Dict[str, float]:
    """
    Calculate the accuracy and the macro F1 of the predictions.

    :param y_true: actual labels
    :param y_pred: predicted labels
    :return: metrics, e.g., `{"accuracy": 0.8, "macro_f1": 0.7}`
    """
    hdbg.dassert_eq(
        len(y_true), len(y_pred), "Each actual label needs a prediction"
    )
    hdbg.dassert_lt(0, len(y_true), "There must be at least one prediction")
    metrics = {
        "accuracy": sklmetr.accuracy_score(y_true, y_pred),
        "macro_f1": sklmetr.f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }
    return metrics


def build_classification_report(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> pd.DataFrame:
    """
    Build a table with precision, recall, and F1 of each sentiment class.

    :param y_true: actual labels
    :param y_pred: predicted labels
    :return: one row per class with `precision`, `recall`, `f1`, and `support`
    """
    values = sklmetr.precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=SENTIMENT_LABELS,
        # Return one value per class instead of an average.
        average=None,
        zero_division=0,
    )
    report_df = pd.DataFrame(
        dict(zip(["precision", "recall", "f1", "support"], values)),
        index=pd.Index(SENTIMENT_LABELS, name="sentiment"),
    )
    return report_df


def build_model_comparison(
    model_results: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """
    Build a model comparison table sorted by macro F1.

    :param model_results: model name to output of `evaluate_predictions()`
    :return: table with the columns `Model`, `Accuracy`, and `Macro F1`
    """
    rows = [
        {
            "Model": model_name,
            "Accuracy": metrics["accuracy"],
            "Macro F1": metrics["macro_f1"],
        }
        for model_name, metrics in model_results.items()
    ]
    comparison_df = pd.DataFrame(rows, columns=["Model", "Accuracy", "Macro F1"])
    comparison_df = comparison_df.sort_values("Macro F1", ascending=False)
    return comparison_df.reset_index(drop=True)


def get_misclassified(
    headlines: Sequence[str], y_true: Sequence[str], y_pred: Sequence[str]
) -> pd.DataFrame:
    """
    Collect the headlines with a wrong prediction.

    :param headlines: classified headlines
    :param y_true: actual labels
    :param y_pred: predicted labels
    :return: table with the columns `headline`, `actual`, and `predicted`
    """
    results_df = pd.DataFrame(
        {
            "headline": list(headlines),
            "actual": list(y_true),
            "predicted": list(y_pred),
        }
    )
    is_wrong = results_df["actual"] != results_df["predicted"]
    return results_df[is_wrong]


def find_near_duplicates(
    X_train: Sequence[str], X_test: Sequence[str], *, threshold: float = 0.90
) -> pd.DataFrame:
    """
    Find the test headlines that are almost the same as a training headline.

    The similarity is the cosine similarity of the TF-IDF vectors.

    :param X_train: training headlines
    :param X_test: test headlines
    :param threshold: minimum similarity to report a headline
    :return: one row per near-duplicate, where `test_position` is the position
        of the headline in `X_test`
    """
    train_texts = [normalize_headline(text) for text in X_train]
    test_texts = [normalize_headline(text) for text in X_test]
    # Use all the words, since a rare word helps to tell two headlines apart.
    vectorizer = skltext.TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    vectors = vectorizer.fit_transform(train_texts + test_texts)
    # The TF-IDF vectors have unit norm, so the dot product is the cosine.
    similarities = sklpairw.linear_kernel(
        vectors[len(train_texts) :], vectors[: len(train_texts)]
    )
    # Match each test headline with its closest training headline.
    closest_train = similarities.argmax(axis=1)
    matches_df = pd.DataFrame(
        {
            "test_position": range(len(test_texts)),
            "similarity": similarities.max(axis=1),
            "test_headline": test_texts,
            "train_headline": [train_texts[i] for i in closest_train],
        }
    )
    matches_df = matches_df[matches_df["similarity"] >= threshold]
    return matches_df.reset_index(drop=True)


# #############################################################################
# Word statistics
# #############################################################################


def get_word_freqs(
    headlines: Sequence[str], labels: Sequence[str]
) -> Dict[str, nltk.FreqDist]:
    """
    Count the preprocessed words of the headlines of each sentiment.

    :param headlines: headlines to count
    :param labels: sentiment of each headline
    :return: sentiment label to `FreqDist` of its words
    """
    hdbg.dassert_eq(len(headlines), len(labels), "Each headline needs a label")
    word_freqs = {label: nltk.FreqDist() for label in SENTIMENT_LABELS}
    for headline, label in zip(headlines, labels):
        word_freqs[label].update(preprocess_text(headline))
    return word_freqs


def get_informative_features(
    classifier: nltk.NaiveBayesClassifier, num_features: int
) -> pd.DataFrame:
    """
    Return the most informative words of a Naive Bayes classifier.

    This is the table version of `show_most_informative_features()`, which can
    only print. The likelihood ratio compares the class where the word is the
    most likely with the class where it is the least likely.

    :param classifier: trained classifier
    :param num_features: maximum number of words to return
    :return: table with the columns `word`, `sentiment`, `versus`, and `ratio`
    """
    # NLTK exposes the likelihoods only through this private attribute.
    prob_dists = classifier._feature_probdist
    rows = []
    # Scan all the features, sorted from the most to the least informative.
    for word, value in classifier.most_informative_features(len(prob_dists)):
        if len(rows) == num_features:
            break
        if value is not True:
            # The value `None` describes the absence of a word.
            continue
        # Like NLTK, use only the classes where the word was observed.
        probs = {
            label: prob_dists[label, word].prob(value)
            for label in classifier.labels()
            if value in prob_dists[label, word].samples()
        }
        if len(probs) < 2:
            # There is no second class to compare with.
            continue
        # Break the ties by label to get the same order in each run.
        labels = sorted(probs, key=lambda label: (probs[label], label))
        rows.append(
            {
                "word": word,
                "sentiment": labels[-1],
                "versus": labels[0],
                "ratio": probs[labels[-1]] / probs[labels[0]],
            }
        )
    return pd.DataFrame(rows, columns=["word", "sentiment", "versus", "ratio"])


# #############################################################################
# Plots
# #############################################################################


def plot_sentiment_distribution(
    labels: pd.Series, *, figsize: Optional[Tuple[float, float]] = None
) -> None:
    """
    Plot the number of headlines of each sentiment.

    :param labels: sentiment labels
    :param figsize: figure size, or `None` for the notebook default
    """
    counts = labels.value_counts().reindex(SENTIMENT_LABELS)
    _, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=_SENTIMENT_COLORS,
        ax=ax,
    )
    # Show the count and the percentage above each bar.
    for position, count in enumerate(counts):
        ax.text(
            position,
            count,
            f"{count} ({count / counts.sum():.1%})",
            ha="center",
            va="bottom",
        )
    # Leave room for the text above the highest bar.
    ax.set_ylim(0, counts.max() * 1.1)
    ax.set_title("Sentiment distribution in financial news")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of headlines")
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    model_name: str,
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the confusion matrix of a model, with its metrics in the title.

    :param y_true: actual labels
    :param y_pred: predicted labels
    :param model_name: name to show in the title
    :param figsize: figure size, or `None` for the notebook default
    """
    matrix = sklmetr.confusion_matrix(y_true, y_pred, labels=SENTIMENT_LABELS)
    metrics = evaluate_predictions(y_true, y_pred)
    _, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SENTIMENT_LABELS,
        yticklabels=SENTIMENT_LABELS,
        ax=ax,
    )
    ax.set_title(
        f"{model_name}: confusion matrix\n"
        f"accuracy={metrics['accuracy']:.4f}, "
        f"macro F1={metrics['macro_f1']:.4f}"
    )
    ax.set_xlabel("Predicted sentiment")
    ax.set_ylabel("Actual sentiment")
    plt.tight_layout()
    plt.show()


def plot_top_words(
    word_freqs: Dict[str, nltk.FreqDist],
    num_words: int,
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the most frequent words of each sentiment, one panel per sentiment.

    :param word_freqs: output of `get_word_freqs()`
    :param num_words: number of words to show for each sentiment
    :param figsize: figure size, or `None` for the notebook default
    """
    _, axes = plt.subplots(1, len(word_freqs), figsize=figsize, squeeze=False)
    for ax, (label, word_freq) in zip(axes[0], word_freqs.items()):
        words_df = pd.DataFrame(
            word_freq.most_common(num_words), columns=["word", "count"]
        )
        sns.barplot(
            data=words_df,
            x="count",
            y="word",
            color=_SENTIMENT_COLORS[label],
            ax=ax,
        )
        ax.set_title(f"Top words: {label}")
        ax.set_xlabel("Occurrences")
        ax.set_ylabel("")
    plt.tight_layout()
    plt.show()


def plot_informative_features(
    features_df: pd.DataFrame,
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the likelihood ratio of the most informative features.

    :param features_df: output of `get_informative_features()`
    :param figsize: figure size, or `None` for the notebook default
    """
    _, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=features_df,
        x="ratio",
        y="word",
        hue="sentiment",
        hue_order=SENTIMENT_LABELS,
        palette=_SENTIMENT_COLORS,
        dodge=False,
        ax=ax,
    )
    # Show which class the ratio is computed against.
    for position, (ratio, versus) in enumerate(
        zip(features_df["ratio"], features_df["versus"])
    ):
        ax.text(ratio, position, f" {ratio:.1f} vs {versus}", va="center")
    # Leave room for the text at the right of the longest bar.
    ax.set_xlim(0, features_df["ratio"].max() * 1.25)
    ax.set_title("Most informative words of the Naive Bayes classifier")
    ax.set_xlabel("Likelihood ratio")
    ax.set_ylabel("")
    ax.legend(title="Favored sentiment", loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    *,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Plot the accuracy and the macro F1 of each model.

    :param comparison_df: output of `build_model_comparison()`
    :param figsize: figure size, or `None` for the notebook default
    """
    # Use one row per model and metric, as needed by `hue`.
    metrics_df = comparison_df.melt(
        id_vars="Model", var_name="Metric", value_name="Score"
    )
    _, ax = plt.subplots(figsize=figsize)
    sns.barplot(data=metrics_df, x="Score", y="Model", hue="Metric", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_title("Model comparison on the test set")
    ax.set_xlabel("Score")
    ax.set_ylabel("")
    ax.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    plt.show()
