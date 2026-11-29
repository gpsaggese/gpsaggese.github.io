"""
Unit tests for `gensim_utils.py`, on tiny hand-made inputs, with no network.

Import as:

import class_project.msml610.Fall2026.projects.UmdTask782_MSML610_Fall2026_Gensim_Project1.test.test_gensim_utils as cmfpugptgu
"""

import logging
from typing import Dict, List

import gensim.corpora
import gensim.models
import numpy as np
import pandas as pd

import class_project.msml610.Fall2026.projects.UmdTask782_MSML610_Fall2026_Gensim_Project1.gensim_utils as cpmfpumfgpgu
import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


# #############################################################################
# Test_cell1_2_find_duplicates
# #############################################################################


class Test_cell1_2_find_duplicates(hunitest.TestCase):
    """
    Test `gensim_utils.cell1_2_find_duplicates()`.
    """

    def helper(self, df: pd.DataFrame, expected: str) -> None:
        """
        Run `cell1_2_find_duplicates()` and compare the table as a string.

        :param df: dataframe with the columns `sentence` and `label`
        :param expected: expected table, printed with `to_string()`
        """
        # Run test.
        actual = cpmfpumfgpgu.cell1_2_find_duplicates(df).to_string()
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)

    def test1(self) -> None:
        """
        Test that a repeated sentence with 2 labels is flagged as a conflict.
        """
        # Prepare inputs.
        df = pd.DataFrame(
            {
                "sentence": [
                    "Profit rose .",
                    "Profit rose .",
                    "Sales fell .",
                    "Sales fell .",
                    "Costs are flat .",
                ],
                "label": [
                    "positive",
                    "positive",
                    "negative",
                    "neutral",
                    "neutral",
                ],
            }
        )
        # Prepare outputs.
        expected = """
                sentence  n_copies             labels  conflict
        0  Profit rose .         2           positive     False
        1   Sales fell .         2  negative, neutral      True
        """
        # Run test and check outputs.
        self.helper(df, expected)

    def test2(self) -> None:
        """
        Test that a dataframe with unique sentences has no duplicate row.
        """
        # Prepare inputs.
        df = pd.DataFrame(
            {
                "sentence": ["Profit rose .", "Sales fell ."],
                "label": ["positive", "negative"],
            }
        )
        # Prepare outputs.
        expected = """
        Empty DataFrame
        Columns: [sentence, n_copies, labels, conflict]
        Index: []
        """
        # Run test and check outputs.
        self.helper(df, expected)


# #############################################################################
# Test_cell1_3_drop_duplicates
# #############################################################################


class Test_cell1_3_drop_duplicates(hunitest.TestCase):
    """
    Test `gensim_utils.cell1_3_drop_duplicates()`.
    """

    def helper(self, df: pd.DataFrame, expected: str) -> None:
        """
        Run `cell1_3_drop_duplicates()` and compare the result as a string.

        :param df: dataframe with the columns `sentence` and `label`
        :param expected: expected dataframe, printed with `to_string()`
        """
        # Run test.
        actual = cpmfpumfgpgu.cell1_3_drop_duplicates(df).to_string()
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)

    def test1(self) -> None:
        """
        Test that an exact duplicate keeps one copy and a sentence repeated
        with different labels is dropped entirely.
        """
        # Prepare inputs.
        df = pd.DataFrame(
            {
                "sentence": [
                    "Profit rose .",
                    "Profit rose .",
                    "Sales fell .",
                    "Sales fell .",
                    "Costs are flat .",
                ],
                "label": [
                    "positive",
                    "positive",
                    "negative",
                    "neutral",
                    "neutral",
                ],
            }
        )
        # Prepare outputs.
        expected = """
                   sentence     label
        0     Profit rose .  positive
        1  Costs are flat .   neutral
        """
        # Run test and check outputs.
        self.helper(df, expected)

    def test2(self) -> None:
        """
        Test that a dataframe with unique sentences is left unchanged.
        """
        # Prepare inputs.
        df = pd.DataFrame(
            {
                "sentence": ["Profit rose .", "Sales fell ."],
                "label": ["positive", "negative"],
            }
        )
        # Prepare outputs.
        expected = df.to_string()
        # Run test and check outputs.
        self.helper(df, expected)


# #############################################################################
# Test_tokenize
# #############################################################################


class Test_tokenize(hunitest.TestCase):
    """
    Test `gensim_utils.tokenize()`.
    """

    def helper(self, sentence: str, expected: List[str]) -> None:
        """
        Run `tokenize()` and compare the tokens.

        :param sentence: raw sentence
        :param expected: expected tokens
        """
        # Run test.
        actual = cpmfpumfgpgu.tokenize(sentence)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test1(self) -> None:
        """
        Test that the text is lowercased and the numbers and stop words are
        dropped.
        """
        # Prepare inputs.
        sentence = "Operating profit rose to EUR 13.1 mn ."
        # Prepare outputs.
        expected = ["operating", "profit", "rose", "eur", "mn"]
        # Run test and check outputs.
        self.helper(sentence, expected)

    def test2(self) -> None:
        """
        Test that a sentence made only of stop words has no token.
        """
        # Prepare inputs.
        sentence = "It was not up to us ."
        # Prepare outputs.
        expected: List[str] = []
        # Run test and check outputs.
        self.helper(sentence, expected)

    def test3(self) -> None:
        """
        Test that an empty sentence has no token.
        """
        # Prepare inputs.
        sentence = ""
        # Prepare outputs.
        expected: List[str] = []
        # Run test and check outputs.
        self.helper(sentence, expected)


# #############################################################################
# Test_cell1_6_split_train_test
# #############################################################################


class Test_cell1_6_split_train_test(hunitest.TestCase):
    """
    Test `gensim_utils.cell1_6_split_train_test()`.
    """

    def helper(self, df: pd.DataFrame, expected: str) -> None:
        """
        Split `df` and compare the class counts of the 2 sets.

        :param df: dataframe with the columns `sentence` and `label`
        :param expected: expected class counts of the train and test sets
        """
        # Run test.
        train_df, test_df = cpmfpumfgpgu.cell1_6_split_train_test(df)
        # Check outputs.
        actual = {
            "train": train_df["label"].value_counts().sort_index().to_dict(),
            "test": test_df["label"].value_counts().sort_index().to_dict(),
        }
        self.assert_equal(str(actual), expected)

    def test1(self) -> None:
        """
        Test that the split keeps the class proportions in both sets.
        """
        # Prepare inputs.
        n_per_class = 5
        labels = ["negative"] * n_per_class + ["positive"] * n_per_class
        sentences = [f"sentence {i}" for i in range(len(labels))]
        df = pd.DataFrame({"sentence": sentences, "label": labels})
        # Prepare outputs.
        expected = (
            "{'train': {'negative': 4, 'positive': 4}, "
            "'test': {'negative': 1, 'positive': 1}}"
        )
        # Run test and check outputs.
        self.helper(df, expected)


# #############################################################################
# Test_cell2_5_build_tfidf_matrix
# #############################################################################


class Test_cell2_5_build_tfidf_matrix(hunitest.TestCase):
    """
    Test `gensim_utils.cell2_5_build_tfidf_matrix()`.
    """

    def helper(self, texts: List[List[str]], expected: str) -> None:
        """
        Fit a dictionary and a TF-IDF model on 3 tiny train sentences, build
        the matrix of `texts`, and compare its shape and the non-zero entries
        of each row.

        :param texts: tokenized sentences to turn into a matrix
        :param expected: expected shape and non-zero entries per row
        """
        # Prepare inputs.
        train_texts = [["profit", "rose"], ["sales", "fell"], ["profit", "fell"]]
        dictionary = gensim.corpora.Dictionary(train_texts)
        bow_corpus = [dictionary.doc2bow(tokens) for tokens in train_texts]
        tfidf = gensim.models.TfidfModel(bow_corpus)
        # Run test.
        matrix = cpmfpumfgpgu.cell2_5_build_tfidf_matrix(
            dictionary, tfidf, texts
        )
        # Check outputs.
        actual = f"shape={matrix.shape} nnz={matrix.getnnz(axis=1).tolist()}"
        self.assert_equal(actual, expected)

    def test1(self) -> None:
        """
        Test that the matrix has one row per sentence and one column per token
        of the dictionary.
        """
        # Prepare inputs.
        texts = [["profit", "rose"], ["sales", "fell"]]
        # Prepare outputs.
        expected = "shape=(2, 4) nnz=[2, 2]"
        # Run test and check outputs.
        self.helper(texts, expected)

    def test2(self) -> None:
        """
        Test that a sentence with only unseen tokens gets an empty row.
        """
        # Prepare inputs.
        texts = [["profit", "rose"], ["unseen", "words"]]
        # Prepare outputs.
        expected = "shape=(2, 4) nnz=[2, 0]"
        # Run test and check outputs.
        self.helper(texts, expected)


# #############################################################################
# Test_cell5_2_build_results_table
# #############################################################################


class Test_cell5_2_build_results_table(hunitest.TestCase):
    """
    Test `gensim_utils.cell5_2_build_results_table()`.
    """

    def helper(
        self, y_true: pd.Series, preds: Dict[str, np.ndarray], expected: str
    ) -> None:
        """
        Run `cell5_2_build_results_table()` and compare the table as a string.

        :param y_true: true labels
        :param preds: predicted labels of each model
        :param expected: expected table, printed with `to_string()`
        """
        # Run test.
        actual = cpmfpumfgpgu.cell5_2_build_results_table(y_true, preds)
        actual = actual.to_string()
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)

    def test1(self) -> None:
        """
        Test the accuracy and macro-F1 of a perfect model and of a model that
        always predicts the majority class.
        """
        # Prepare inputs.
        y_true = pd.Series(["negative", "neutral", "positive", "neutral"])
        preds = {
            "perfect": np.array(y_true),
            "majority": np.array(["neutral"] * len(y_true)),
        }
        # Prepare outputs.
        # The majority model is right on 2 of 4 sentences, and its macro-F1 is
        # the F1 of neutral (2/3) divided by 3 classes.
        expected = """
                  accuracy  macro_f1
        model
        perfect        1.0     1.000
        majority       0.5     0.222
        """
        # Run test and check outputs.
        self.helper(y_true, preds, expected)


# #############################################################################
# Test_cell5_4_find_seen_token_lists
# #############################################################################


class Test_cell5_4_find_seen_token_lists(hunitest.TestCase):
    """
    Test `gensim_utils.cell5_4_find_seen_token_lists()`.
    """

    def helper(
        self,
        train_tokens: List[List[str]],
        test_tokens: List[List[str]],
        expected: List[bool],
    ) -> None:
        """
        Run `cell5_4_find_seen_token_lists()` and compare the flags.

        :param train_tokens: token lists of the train sentences
        :param test_tokens: token lists of the test sentences
        :param expected: expected flag of each test sentence
        """
        # Prepare inputs.
        train_df = pd.DataFrame({"tokens": train_tokens})
        test_df = pd.DataFrame({"tokens": test_tokens})
        # Run test.
        actual = cpmfpumfgpgu.cell5_4_find_seen_token_lists(train_df, test_df)
        # Check outputs.
        self.assert_equal(str(actual.tolist()), str(expected))

    def test1(self) -> None:
        """
        Test that only the same tokens in the same order count as seen.
        """
        # Prepare inputs.
        train_tokens = [["profit", "rose"], ["sales", "fell"]]
        test_tokens = [["profit", "rose"], ["rose", "profit"], ["costs", "flat"]]
        # Prepare outputs.
        expected = [True, False, False]
        # Run test and check outputs.
        self.helper(train_tokens, test_tokens, expected)


# #############################################################################
# Test_cell7_1_tokenize_keeping_words
# #############################################################################


class Test_cell7_1_tokenize_keeping_words(hunitest.TestCase):
    """
    Test `gensim_utils.cell7_1_tokenize_keeping_words()`.
    """

    def helper(
        self, sentence: str, keep_words: List[str], expected: List[str]
    ) -> None:
        """
        Run `cell7_1_tokenize_keeping_words()` on one sentence and compare the
        kept tokens.

        :param sentence: raw sentence
        :param keep_words: stop words to keep
        :param expected: expected tokens of the column `tokens_kept`
        """
        # Prepare inputs.
        df = pd.DataFrame({"sentence": [sentence]})
        # Run test.
        df_out = cpmfpumfgpgu.cell7_1_tokenize_keeping_words(df, keep_words)
        # Check outputs.
        actual = df_out["tokens_kept"].iloc[0]
        self.assert_equal(str(actual), str(expected))

    def test1(self) -> None:
        """
        Test that a kept stop word stays and the other stop words are removed.
        """
        # Prepare inputs.
        sentence = "Operating profit fell , down from EUR 4.4 mn ."
        keep_words = ["down"]
        # Prepare outputs.
        expected = ["operating", "profit", "fell", "down", "eur", "mn"]
        # Run test and check outputs.
        self.helper(sentence, keep_words, expected)

    def test2(self) -> None:
        """
        Test that with no word to keep the result matches `tokenize()`.
        """
        # Prepare inputs.
        sentence = "Operating profit fell , down from EUR 4.4 mn ."
        keep_words: List[str] = []
        # Prepare outputs.
        expected = cpmfpumfgpgu.tokenize(sentence)
        # Run test and check outputs.
        self.helper(sentence, keep_words, expected)


def _build_fake_kv(
    words: List[str], vectors: List[List[float]]
) -> gensim.models.KeyedVectors:
    """
    Build tiny word vectors by hand, in place of the downloaded GloVe vectors.

    :param words: words of the vocabulary
    :param vectors: vector of each word, all of the same size
    :return: word vectors
    """
    kv = gensim.models.KeyedVectors(vector_size=len(vectors[0]))
    kv.add_vectors(words, np.array(vectors, dtype=np.float32))
    return kv


# #############################################################################
# Test_cell8_2_vocab_coverage
# #############################################################################


class Test_cell8_2_vocab_coverage(hunitest.TestCase):
    """
    Test `gensim_utils.cell8_2_vocab_coverage()`.
    """

    def test1(self) -> None:
        """
        Test the coverage over the distinct tokens and over the occurrences.
        """
        # Prepare inputs.
        kv = _build_fake_kv(["profit", "loss"], [[1.0, 0.0], [0.0, 1.0]])
        # 3 distinct tokens, 5 occurrences: "rose" is the only one missing.
        texts = [["profit", "rose"], ["profit", "loss", "loss"]]
        # Prepare outputs.
        expected = r"""
               n_words  distinct_tokens  covered  covered_pct  occurrences_covered_pct
        model
        fake         2                3        2         66.7                     80.0
        """
        # Run test.
        actual = cpmfpumfgpgu.cell8_2_vocab_coverage({"fake": kv}, texts)
        actual = actual.to_string()
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)


# #############################################################################
# Test_cell8_3_compare_neighbors
# #############################################################################


class Test_cell8_3_compare_neighbors(hunitest.TestCase):
    """
    Test `gensim_utils.cell8_3_compare_neighbors()`.
    """

    def get_kvs(self) -> Dict[str, gensim.models.KeyedVectors]:
        """
        Build 2 fake models that order the neighbors differently.

        The vectors have unit length, so the cosine similarities are the dot
        products, e.g., 0.8 between "profit" and "loss" in `model_a`.

        :return: word vectors of each model, keyed by the model name
        """
        words = ["profit", "loss", "debt"]
        kvs = {
            "model_a": _build_fake_kv(
                words, [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]]
            ),
            "model_b": _build_fake_kv(
                words, [[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]]
            ),
        }
        return kvs

    def test1(self) -> None:
        """
        Test that each model gets one column of neighbors, closest first.
        """
        # Prepare inputs.
        kvs = self.get_kvs()
        terms = ["profit", "debt"]
        # Prepare outputs.
        expected = r"""
                   model_a       model_b
        term
        profit  loss, debt    debt, loss
        debt    loss, profit  profit, loss
        """
        # Run test.
        actual = cpmfpumfgpgu.cell8_3_compare_neighbors(kvs, terms, topn=2)
        actual = actual.to_string()
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)

    def test2(self) -> None:
        """
        Test that a term missing from one model is rejected.
        """
        # Prepare inputs.
        kvs = self.get_kvs()
        terms = ["profit", "sales"]
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            cpmfpumfgpgu.cell8_3_compare_neighbors(kvs, terms, topn=2)


# #############################################################################
# Test_cell9_2_train_word2vec
# #############################################################################


class Test_cell9_2_train_word2vec(hunitest.TestCase):
    """
    Test `gensim_utils.cell9_2_train_word2vec()`.
    """

    def test1(self) -> None:
        """
        Test that the 2 settings are used and the rare words are dropped.
        """
        # Prepare inputs.
        texts = [["profit", "rose"], ["profit", "fell"], ["sales", "rose"]]
        # Prepare outputs.
        # `min_count=2` keeps only "profit" and "rose", seen twice each.
        expected = "vector_size=8 window=3 vocab=['profit', 'rose']"
        # Run test.
        w2v = cpmfpumfgpgu.cell9_2_train_word2vec(texts, 8, 3)
        # Check outputs.
        vocab = sorted(w2v.wv.index_to_key)
        actual = (
            f"vector_size={w2v.wv.vector_size} window={w2v.window} vocab={vocab}"
        )
        self.assert_equal(actual, expected)


# #############################################################################
# Test_cell9_2_sweep_word2vec
# #############################################################################


class Test_cell9_2_sweep_word2vec(hunitest.TestCase):
    """
    Test `gensim_utils.cell9_2_sweep_word2vec()`.
    """

    def test1(self) -> None:
        """
        Test that every setting of the grid gets one row of scores.
        """
        # Prepare inputs.
        fit_texts = [["profit", "rose"], ["sales", "fell"]] * 4
        y_fit = pd.Series(["positive", "negative"] * 4)
        val_texts = [["profit", "rose"], ["sales", "fell"]]
        y_val = pd.Series(["positive", "negative"])
        # Prepare outputs.
        expected = (
            "index=[(4, 2), (4, 3), (8, 2), (8, 3)] "
            "columns=['val_accuracy', 'val_macro_f1'] scores_in_0_1=True"
        )
        # Run test.
        sweep_df = cpmfpumfgpgu.cell9_2_sweep_word2vec(
            fit_texts, y_fit, val_texts, y_val, [4, 8], [2, 3]
        )
        # Check outputs.
        # The scores depend on the training, so only their range is checked.
        in_range = bool(((sweep_df >= 0) & (sweep_df <= 1)).all().all())
        actual = (
            f"index={sweep_df.index.tolist()} "
            f"columns={sweep_df.columns.tolist()} scores_in_0_1={in_range}"
        )
        self.assert_equal(actual, expected)


# #############################################################################
# Test_cell4_2_top_matches
# #############################################################################


class Test_cell4_2_top_matches(hunitest.TestCase):
    """
    Test `gensim_utils.cell4_2_top_matches()`.
    """

    def helper(self, sims: np.ndarray, topn: int, expected: str) -> None:
        """
        Run `cell4_2_top_matches()` on 3 sentences and compare the table.

        :param sims: one similarity score per sentence
        :param topn: number of sentences to return
        :param expected: expected table, printed with `to_string()`
        """
        # Prepare inputs.
        df = pd.DataFrame(
            {
                "sentence": [
                    "Sales fell .",
                    "Costs are flat .",
                    "Profit rose .",
                ],
                "label": ["negative", "neutral", "positive"],
            }
        )
        # Run test.
        actual = cpmfpumfgpgu.cell4_2_top_matches(sims, df, topn=topn)
        actual = actual.to_string()
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)

    def test1(self) -> None:
        """
        Test that the best `topn` sentences are returned, best first.
        """
        # Prepare inputs.
        sims = np.array([0.1, 0.9, 0.5])
        topn = 2
        # Prepare outputs.
        expected = """
           score     label          sentence
        0    0.9   neutral  Costs are flat .
        1    0.5  positive     Profit rose .
        """
        # Run test and check outputs.
        self.helper(sims, topn, expected)


# #############################################################################
# Test_cell9_2_build_mean_vectors
# #############################################################################


class Test_cell9_2_build_mean_vectors(hunitest.TestCase):
    """
    Test `gensim_utils.cell9_2_build_mean_vectors()`.
    """

    def helper(
        self, texts: List[List[str]], expected: List[List[float]]
    ) -> None:
        """
        Build the mean vectors of `texts` from 2 orthogonal unit word vectors.

        Unit vectors keep the mean exact, since `get_mean_vector()` normalizes
        each word vector before averaging.

        :param texts: tokenized sentences
        :param expected: expected vector of each sentence
        """
        # Prepare inputs.
        kv = gensim.models.KeyedVectors(vector_size=2)
        words = ["up", "down"]
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        kv.add_vectors(words, vectors)
        # Run test.
        actual = cpmfpumfgpgu.cell9_2_build_mean_vectors(kv, texts)
        # Check outputs.
        self.assert_equal(str(actual.tolist()), str(expected))

    def test1(self) -> None:
        """
        Test that a sentence gets the mean of its word vectors.
        """
        # Prepare inputs.
        texts = [["up", "down"]]
        # Prepare outputs.
        expected = [[0.5, 0.5]]
        # Run test and check outputs.
        self.helper(texts, expected)

    def test2(self) -> None:
        """
        Test that the words outside the vocabulary are skipped.
        """
        # Prepare inputs.
        texts = [["up", "unknown"]]
        # Prepare outputs.
        expected = [[1.0, 0.0]]
        # Run test and check outputs.
        self.helper(texts, expected)

    def test3(self) -> None:
        """
        Test that a sentence with no known word gets the zero vector.
        """
        # Prepare inputs.
        texts = [["unknown"], []]
        # Prepare outputs.
        expected = [[0.0, 0.0], [0.0, 0.0]]
        # Run test and check outputs.
        self.helper(texts, expected)
