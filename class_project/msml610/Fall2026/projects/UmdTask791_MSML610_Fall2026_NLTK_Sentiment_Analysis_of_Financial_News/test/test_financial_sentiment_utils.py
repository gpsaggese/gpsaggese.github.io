"""
Unit tests for the financial sentiment analysis utilities.

Import as:

import test_financial_sentiment_utils as tfiseuti
"""

import logging
import os
import sys
from typing import List

import pandas as pd
import pytest

import helpers.hunit_test as hunitest

# The tests need the packages of the project container.
pytest.importorskip("kagglehub")
pytest.importorskip("nltk")
pytest.importorskip("sklearn")

# The project dir is not a package, so add it to the path to import the module.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News_utils as utils

_LOG = logging.getLogger(__name__)


@pytest.fixture(scope="module", autouse=True)
def _nltk_resources() -> None:
    """
    Download the NLTK data once for all the tests.
    """
    utils.download_nltk_resources()


# #############################################################################
# Test_clean_dataset
# #############################################################################


class Test_clean_dataset(hunitest.TestCase):
    """
    Test `clean_dataset()`.
    """

    def test1(self) -> None:
        """
        Test that conflicting headlines are dropped and repeats are merged.
        """
        # Prepare inputs.
        headlines_df = pd.DataFrame(
            [
                # Same headline with two labels: drop both.
                ("neutral", "Deal signed"),
                ("positive", "Deal signed"),
                # Same headline with the same label: keep one.
                ("negative", "Profit fell"),
                ("negative", "Profit fell"),
                ("positive", "Profit rose"),
            ],
            columns=["sentiment", "headline"],
        )
        # Prepare outputs.
        expected = [["negative", "Profit fell"], ["positive", "Profit rose"]]
        # Run test.
        clean_df = utils.clean_dataset(headlines_df)
        # Check outputs.
        self.assert_equal(str(clean_df.values.tolist()), str(expected))
        self.assertEqual(clean_df.index.tolist(), [0, 1])


# #############################################################################
# Test_split_dataset
# #############################################################################


class Test_split_dataset(hunitest.TestCase):
    """
    Test `split_dataset()`.
    """

    def test1(self) -> None:
        """
        Test that the split is 80/20, stratified, and without overlap.
        """
        # Prepare inputs.
        labels = ["negative"] * 10 + ["neutral"] * 30 + ["positive"] * 10
        clean_df = pd.DataFrame(
            {
                "sentiment": labels,
                "headline": [f"headline {i}" for i in range(len(labels))],
            }
        )
        # Run test.
        X_train, X_test, y_train, y_test = utils.split_dataset(clean_df)
        # Check outputs.
        self.assertEqual((len(X_train), len(X_test)), (40, 10))
        self.assertEqual(set(X_train) & set(X_test), set())
        expected = {"negative": 8, "neutral": 24, "positive": 8}
        self.assertEqual(y_train.value_counts().to_dict(), expected)
        expected = {"negative": 2, "neutral": 6, "positive": 2}
        self.assertEqual(y_test.value_counts().to_dict(), expected)


# #############################################################################
# Test_clean_headline
# #############################################################################


class Test_clean_headline(hunitest.TestCase):
    """
    Test `clean_headline()`.
    """

    def test1(self) -> None:
        """
        Test that whitespace is removed, and case and symbols are kept.
        """
        # Prepare inputs.
        text = "  Profit   increased   by  10%  "
        # Prepare outputs.
        expected = "Profit increased by 10%"
        # Run test.
        actual = utils.clean_headline(text)
        # Check outputs.
        self.assert_equal(actual, expected)


# #############################################################################
# Test_normalize_headline
# #############################################################################


class Test_normalize_headline(hunitest.TestCase):
    """
    Test `normalize_headline()`.
    """

    def test1(self) -> None:
        """
        Test that the headline is lowercase and has no extra whitespace.
        """
        # Prepare inputs.
        text = "  Company   Reports   Higher   Revenue  "
        # Prepare outputs.
        expected = "company reports higher revenue"
        # Run test.
        actual = utils.normalize_headline(text)
        # Check outputs.
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that a missing headline raises an error.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            utils.normalize_headline(None)


# #############################################################################
# Test_preprocess_text
# #############################################################################


class Test_preprocess_text(hunitest.TestCase):
    """
    Test `preprocess_text()`.
    """

    def helper(self, text: str, expected: List[str]) -> None:
        """
        Check the tokens of a headline.

        :param text: headline to preprocess
        :param expected: expected tokens
        """
        actual = utils.preprocess_text(text)
        self.assert_equal(str(actual), str(expected))

    def test1(self) -> None:
        """
        Test that stopwords are removed and nouns are lemmatized.
        """
        text = "The company reported strong profits and rising shares."
        expected = ["company", "reported", "strong", "profit", "rising", "share"]
        self.helper(text, expected)

    def test2(self) -> None:
        """
        Test that negations are kept, while numbers are removed.
        """
        text = "The company did not report profits in 2009."
        expected = ["company", "not", "report", "profit"]
        self.helper(text, expected)

    def test3(self) -> None:
        """
        Test an empty headline.
        """
        text = ""
        expected: List[str] = []
        self.helper(text, expected)


# #############################################################################
# Test_extract_features
# #############################################################################


class Test_extract_features(hunitest.TestCase):
    """
    Test `extract_features()`.
    """

    def test1(self) -> None:
        """
        Test that a repeated word gives one feature.
        """
        # Prepare inputs.
        text = "Profits rose and profits rose"
        # Prepare outputs.
        expected = {"profit": True, "rose": True}
        # Run test.
        actual = utils.extract_features(text)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))


# #############################################################################
# Test_predict_majority_class
# #############################################################################


class Test_predict_majority_class(hunitest.TestCase):
    """
    Test `predict_majority_class()`.
    """

    def test1(self) -> None:
        """
        Test that the most frequent label is repeated.
        """
        # Prepare inputs.
        y_train = pd.Series(["neutral", "positive", "neutral"])
        num_samples = 2
        # Prepare outputs.
        expected = ["neutral", "neutral"]
        # Run test.
        actual = utils.predict_majority_class(y_train, num_samples)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))


# #############################################################################
# Test_vader_score_to_label
# #############################################################################


class Test_vader_score_to_label(hunitest.TestCase):
    """
    Test `vader_score_to_label()`.
    """

    def test1(self) -> None:
        """
        Test the scores at and near the two thresholds.
        """
        # Prepare inputs.
        scores = [-0.9, -0.05, -0.04, 0.0, 0.04, 0.05, 0.9]
        # Prepare outputs.
        expected = ["negative"] * 2 + ["neutral"] * 3 + ["positive"] * 2
        # Run test.
        actual = [utils.vader_score_to_label(score) for score in scores]
        # Check outputs.
        self.assert_equal(str(actual), str(expected))


# #############################################################################
# Test_predict_vader
# #############################################################################


class Test_predict_vader(hunitest.TestCase):
    """
    Test `predict_vader()`.
    """

    def test1(self) -> None:
        """
        Test one headline for each sentiment.
        """
        # Prepare inputs.
        headlines = [
            "Company suffers heavy losses and declining revenue",
            "Company announces its quarterly earnings report",
            "Company reports excellent profits and strong growth",
        ]
        # Prepare outputs.
        expected = ["negative", "neutral", "positive"]
        # Run test.
        actual = utils.predict_vader(headlines)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))


# #############################################################################
# Test_predict_naive_bayes
# #############################################################################


class Test_predict_naive_bayes(hunitest.TestCase):
    """
    Test `predict_naive_bayes()`.
    """

    def test1(self) -> None:
        """
        Test that a trained classifier uses the words that separate the classes.
        """
        # Prepare inputs.
        train_headlines = [
            "Profit rose",
            "Sales rose",
            "Profit fell",
            "Sales fell",
        ]
        train_labels = ["positive", "positive", "negative", "negative"]
        classifier = utils.train_naive_bayes(train_headlines, train_labels)
        headlines = ["Revenue rose", "Revenue fell"]
        # Prepare outputs.
        expected = ["positive", "negative"]
        # Run test.
        actual = utils.predict_naive_bayes(classifier, headlines)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))


# #############################################################################
# Test_get_informative_features
# #############################################################################


class Test_get_informative_features(hunitest.TestCase):
    """
    Test `get_informative_features()`.
    """

    def test1(self) -> None:
        """
        Test the likelihood ratio of a word that appears in two classes.
        """
        # Prepare inputs.
        headlines = ["Rose", "Rose", "Rose", "Rose", "Fell", "Fell"]
        labels = ["positive"] * 3 + ["negative"] * 3
        classifier = utils.train_naive_bayes(headlines, labels)
        num_features = 10
        # Prepare outputs.
        # NLTK adds 0.5 to the count of each of the 2 values of a feature, so the
        # likelihoods of "rose" are 3.5 / 4 and 1.5 / 4. The word "fell" is only
        # in one class, so it has no ratio.
        expected = ["rose", "positive", "negative"]
        # Run test.
        features_df = utils.get_informative_features(classifier, num_features)
        # Check outputs.
        self.assertEqual(len(features_df), 1)
        actual = features_df.iloc[0]
        self.assert_equal(
            str(actual[["word", "sentiment", "versus"]].tolist()), str(expected)
        )
        self.assertAlmostEqual(actual["ratio"], 3.5 / 1.5)


# #############################################################################
# Test_evaluate_predictions
# #############################################################################


class Test_evaluate_predictions(hunitest.TestCase):
    """
    Test `evaluate_predictions()`.
    """

    def test1(self) -> None:
        """
        Test perfect predictions.
        """
        # Prepare inputs.
        y_true = ["positive", "negative", "neutral"]
        y_pred = y_true
        # Run test.
        metrics = utils.evaluate_predictions(y_true, y_pred)
        # Check outputs.
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)

    def test2(self) -> None:
        """
        Test that the macro F1 penalizes the classes that are never predicted.
        """
        # Prepare inputs.
        y_true = ["neutral", "neutral", "positive", "negative"]
        y_pred = ["neutral"] * 4
        # Run test.
        metrics = utils.evaluate_predictions(y_true, y_pred)
        # Check outputs: the F1 is 2/3 for neutral, and 0 for the other classes.
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 9)

    def test3(self) -> None:
        """
        Test that different lengths raise an error.
        """
        # Prepare inputs.
        y_true = ["positive", "negative"]
        y_pred = ["positive"]
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            utils.evaluate_predictions(y_true, y_pred)

    def test4(self) -> None:
        """
        Test that empty predictions raise an error.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            utils.evaluate_predictions([], [])


# #############################################################################
# Test_build_model_comparison
# #############################################################################


class Test_build_model_comparison(hunitest.TestCase):
    """
    Test `build_model_comparison()`.
    """

    def test1(self) -> None:
        """
        Test that the models are sorted by macro F1 and not by accuracy.
        """
        # Prepare inputs.
        model_results = {
            "Model A": {"accuracy": 0.9, "macro_f1": 0.6},
            "Model B": {"accuracy": 0.8, "macro_f1": 0.75},
        }
        # Prepare outputs.
        expected = ["Model B", "Model A"]
        # Run test.
        comparison_df = utils.build_model_comparison(model_results)
        # Check outputs.
        self.assert_equal(str(comparison_df["Model"].tolist()), str(expected))


# #############################################################################
# Test_get_misclassified
# #############################################################################


class Test_get_misclassified(hunitest.TestCase):
    """
    Test `get_misclassified()`.
    """

    def test1(self) -> None:
        """
        Test that only the wrong predictions are returned.
        """
        # Prepare inputs.
        headlines = ["Profit rose", "Profit fell"]
        y_true = ["positive", "negative"]
        y_pred = ["positive", "neutral"]
        # Prepare outputs.
        expected = [["Profit fell", "negative", "neutral"]]
        # Run test.
        errors_df = utils.get_misclassified(headlines, y_true, y_pred)
        # Check outputs.
        self.assert_equal(str(errors_df.values.tolist()), str(expected))


# #############################################################################
# Test_find_near_duplicates
# #############################################################################


class Test_find_near_duplicates(hunitest.TestCase):
    """
    Test `find_near_duplicates()`.
    """

    def test1(self) -> None:
        """
        Test that a copy with different case and whitespace is found.
        """
        # Prepare inputs.
        X_train = ["Net sales rose in Finland", "The board met on Monday"]
        X_test = ["Profit fell sharply", "NET  sales rose in  Finland"]
        # Run test.
        matches_df = utils.find_near_duplicates(X_train, X_test)
        # Check outputs.
        self.assertEqual(matches_df["test_position"].tolist(), [1])
        self.assertAlmostEqual(matches_df["similarity"].iloc[0], 1.0)


# #############################################################################
# Test_get_word_freqs
# #############################################################################


class Test_get_word_freqs(hunitest.TestCase):
    """
    Test `get_word_freqs()`.
    """

    def test1(self) -> None:
        """
        Test that the words are counted separately for each sentiment.
        """
        # Prepare inputs.
        headlines = ["Profits rose", "Profit rose again", "Profit fell"]
        labels = ["positive", "positive", "negative"]
        # Run test.
        word_freqs = utils.get_word_freqs(headlines, labels)
        # Check outputs.
        self.assertEqual(word_freqs["positive"]["profit"], 2)
        self.assertEqual(word_freqs["negative"]["profit"], 1)
        self.assertEqual(len(word_freqs["neutral"]), 0)
