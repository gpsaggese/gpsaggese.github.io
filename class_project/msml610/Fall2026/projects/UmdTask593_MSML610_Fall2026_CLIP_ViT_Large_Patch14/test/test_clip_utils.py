"""
Import as:

import test.test_clip_utils as ttcliut
"""

import logging
import pprint
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import helpers.hdbg as hdbg
import helpers.hunit_test as hunitest

import clip_utils as cliputil

_LOG = logging.getLogger(__name__)


# #############################################################################
# Helpers
# #############################################################################


# Use tiny sizes so the tests run fast.
_DIM = 16
_N_POSTS = 10
_N_TRAIN = 8
_N_CLASSES = 3
# Number of digits used when comparing floats.
_N_DIGITS = 4


def _set_seed() -> None:
    """
    Set seeds so every run gives the same numbers.
    """
    torch.manual_seed(0)
    np.random.seed(0)


# #############################################################################
# Test_majority_vote
# #############################################################################


class Test_majority_vote(hunitest.TestCase):
    """
    Test `clip_utils._majority_vote()`.
    """

    def helper(self, votes: List[str], expected: Optional[str]) -> None:
        """
        Run `_majority_vote()` and compare with the expected label.

        :param votes: labels from the 3 annotators
        :param expected: expected majority label, or `None`
        """
        # Run test.
        actual = cliputil._majority_vote(votes)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test1(self) -> None:
        """
        2 of 3 annotators agree, so their label wins.
        """
        # Prepare inputs.
        votes = ["positive", "neutral", "positive"]
        # Prepare outputs.
        expected = "positive"
        # Run test.
        self.helper(votes, expected)

    def test2(self) -> None:
        """
        All 3 annotators disagree, so there is no label.
        """
        # Prepare inputs.
        votes = ["positive", "neutral", "negative"]
        # Prepare outputs.
        expected = None
        # Run test.
        self.helper(votes, expected)

    def test3(self) -> None:
        """
        All 3 annotators agree, so their label is returned.
        """
        # Prepare inputs.
        votes = ["negative", "negative", "negative"]
        # Prepare outputs.
        expected = "negative"
        # Run test.
        self.helper(votes, expected)


# #############################################################################
# Test_combine_text_image
# #############################################################################


class Test_combine_text_image(hunitest.TestCase):
    """
    Test `clip_utils._combine_text_image()`.
    """

    def helper(
        self,
        text_label: Optional[str],
        image_label: Optional[str],
        expected: Optional[str],
    ) -> None:
        """
        Run `_combine_text_image()` and compare with the expected label.

        :param text_label: majority label of the text
        :param image_label: majority label of the image
        :param expected: expected post label, or `None` if dropped
        """
        # Run test.
        actual = cliputil._combine_text_image(text_label, image_label)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test1(self) -> None:
        """
        Same label on text and image is kept.
        """
        # Prepare inputs.
        text_label = "negative"
        image_label = "negative"
        # Prepare outputs.
        expected = "negative"
        # Run test.
        self.helper(text_label, image_label, expected)

    def test2(self) -> None:
        """
        Neutral text takes the image label.
        """
        # Prepare inputs.
        text_label = "neutral"
        image_label = "positive"
        # Prepare outputs.
        expected = "positive"
        # Run test.
        self.helper(text_label, image_label, expected)

    def test3(self) -> None:
        """
        Neutral image takes the text label.
        """
        # Prepare inputs.
        text_label = "negative"
        image_label = "neutral"
        # Prepare outputs.
        expected = "negative"
        # Run test.
        self.helper(text_label, image_label, expected)

    def test4(self) -> None:
        """
        Positive vs negative is a conflict, so the post is dropped.
        """
        # Prepare inputs.
        text_label = "positive"
        image_label = "negative"
        # Prepare outputs.
        expected = None
        # Run test.
        self.helper(text_label, image_label, expected)

    def test5(self) -> None:
        """
        If the text has no label, the post is dropped.
        """
        # Prepare inputs.
        text_label = None
        image_label = "positive"
        # Prepare outputs.
        expected = None
        # Run test.
        self.helper(text_label, image_label, expected)

    def test6(self) -> None:
        """
        If the image has no label, the post is dropped.
        """
        # Prepare inputs.
        text_label = "positive"
        image_label = None
        # Prepare outputs.
        expected = None
        # Run test.
        self.helper(text_label, image_label, expected)


# #############################################################################
# Test_make_linear_head
# #############################################################################


class Test_make_linear_head(hunitest.TestCase):
    """
    Test `clip_utils.make_linear_head()`.
    """

    def helper(self, batch: int, expected: Tuple[int, int]) -> None:
        """
        Build the head on fake features and check the output shape.

        :param batch: number of posts to score
        :param expected: expected output shape
        """
        # Prepare inputs.
        _set_seed()
        X = np.random.randn(_N_POSTS, _DIM).astype(np.float32)
        train_idx = np.arange(_N_TRAIN)
        x = torch.randn(batch, _DIM)
        # Run test.
        head = cliputil.make_linear_head(X, train_idx).eval()
        logits = head(x)
        # Check outputs.
        self.assert_equal(str(tuple(logits.shape)), str(expected))

    def test1(self) -> None:
        """
        A batch of 4 posts gives 3 scores per post.
        """
        # Prepare inputs.
        batch = 4
        # Prepare outputs.
        expected = (batch, _N_CLASSES)
        # Run test.
        self.helper(batch, expected)

    def test2(self) -> None:
        """
        A single post still gives 3 scores.
        """
        # Prepare inputs.
        batch = 1
        # Prepare outputs.
        expected = (batch, _N_CLASSES)
        # Run test.
        self.helper(batch, expected)


# #############################################################################
# Test_make_stack_head
# #############################################################################


class Test_make_stack_head(hunitest.TestCase):
    """
    Test `clip_utils.make_stack_head()`.
    """

    def helper(self, batch: int, expected: Tuple[int, int]) -> None:
        """
        Build the H1 head on fake embeddings and check the output shape.

        :param batch: number of posts to score
        :param expected: expected output shape
        """
        # Prepare inputs.
        _set_seed()
        emb = {
            "image": np.random.randn(_N_POSTS, _DIM).astype(np.float32),
            "text": np.random.randn(_N_POSTS, _DIM).astype(np.float32),
        }
        train_idx = np.arange(_N_TRAIN)
        txt = torch.randn(batch, _DIM)
        img = torch.randn(batch, _DIM)
        # Run test.
        head = cliputil.make_stack_head(emb, train_idx).eval()
        logits = head(txt, img)
        # Check outputs.
        self.assert_equal(str(tuple(logits.shape)), str(expected))

    def test1(self) -> None:
        """
        A batch of 4 posts gives 3 scores per post.
        """
        # Prepare inputs.
        batch = 4
        # Prepare outputs.
        expected = (batch, _N_CLASSES)
        # Run test.
        self.helper(batch, expected)

    def test2(self) -> None:
        """
        A single post still gives 3 scores.
        """
        # Prepare inputs.
        batch = 1
        # Prepare outputs.
        expected = (batch, _N_CLASSES)
        # Run test.
        self.helper(batch, expected)


# #############################################################################
# TestGatedFusionHead
# #############################################################################


class TestGatedFusionHead(hunitest.TestCase):
    """
    Test `clip_utils.GatedFusionHead`.
    """

    def helper(
        self, batch: int, anchor: str, gate_std: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the H2 head on fake normalized embeddings.

        :param batch: number of posts to score
        :param anchor: main modality of the head, "text" or "image"
        :param gate_std: std of the gate weights; 0.0 keeps the zero init
        :return: the logits and the gate values
        """
        # Prepare inputs.
        _set_seed()
        hidden = 8
        ffn_dim = 16
        cls_dim = 8
        norm_dim = -1
        head = cliputil.GatedFusionHead(
            anchor=anchor,
            in_dim=_DIM,
            hidden=hidden,
            ffn_dim=ffn_dim,
            cls_dim=cls_dim,
        ).eval()
        # The gate starts at 0.5, so use big random weights to push it to
        # the limits. A std of 0.0 gives back the zero init.
        torch.nn.init.normal_(head.gate.weight, std=gate_std)
        torch.nn.init.normal_(head.gate.bias, std=gate_std)
        # CLIP embeddings are normalized, so normalize the fake ones too.
        txt = torch.nn.functional.normalize(
            torch.randn(batch, _DIM), dim=norm_dim
        )
        img = torch.nn.functional.normalize(
            torch.randn(batch, _DIM), dim=norm_dim
        )
        # Run test.
        logits = head(txt, img)
        # The head stores the gate after each forward pass.
        gate = head.last_gate
        hdbg.dassert_is_not(gate, None)
        return logits, gate

    def test1(self) -> None:
        """
        A batch of 4 posts gives 3 scores per post.
        """
        # Prepare inputs.
        batch = 4
        anchor = "text"
        gate_std = 0.0
        # Prepare outputs.
        expected = (batch, _N_CLASSES)
        # Run test.
        logits, _ = self.helper(batch, anchor, gate_std)
        # Check outputs.
        self.assert_equal(str(tuple(logits.shape)), str(expected))

    def test2(self) -> None:
        """
        The zero-initialized gate starts at (0.05 + 0.95) / 2 = 0.5.
        """
        # Prepare inputs.
        batch = 4
        anchor = "text"
        gate_std = 0.0
        # Prepare outputs.
        expected = [0.5] * batch
        # Run test.
        _, gate = self.helper(batch, anchor, gate_std)
        # Check outputs.
        actual = [round(g, _N_DIGITS) for g in gate.squeeze(1).tolist()]
        self.assert_equal(str(actual), str(expected))

    def test3(self) -> None:
        """
        With big random gate weights, the gate still stays in [0.05, 0.95].
        """
        # Prepare inputs.
        batch = 4
        anchor = "text"
        gate_std = 10.0
        # Small tolerance for float rounding.
        tol = 1e-6
        gate_min = 0.05 - tol
        gate_max = 0.95 + tol
        # Prepare outputs.
        expected = True
        # Run test.
        _, gate = self.helper(batch, anchor, gate_std)
        # Check outputs.
        actual = bool(((gate >= gate_min) & (gate <= gate_max)).all())
        self.assert_equal(str(actual), str(expected))

    def test4(self) -> None:
        """
        With the image as the anchor, the head still gives 3 scores per post.
        """
        # Prepare inputs.
        batch = 4
        anchor = "image"
        gate_std = 0.0
        # Prepare outputs.
        expected = (batch, _N_CLASSES)
        # Run test.
        logits, _ = self.helper(batch, anchor, gate_std)
        # Check outputs.
        self.assert_equal(str(tuple(logits.shape)), str(expected))


# #############################################################################
# TestTokenCrossAttentionHead
# #############################################################################


class TestTokenCrossAttentionHead(hunitest.TestCase):
    """
    Test `clip_utils.TokenCrossAttentionHead`.
    """

    def helper(self, lengths: List[int]) -> torch.Tensor:
        """
        Run the H3 head on fake tokens, padding the text to the longest tweet.

        :param lengths: number of real text tokens for each post
        :return: the logits
        """
        # Prepare inputs.
        _set_seed()
        img_dim, txt_dim = 32, 24
        n_img_tok = 5
        n_txt_tok = max(lengths)
        batch = len(lengths)
        d = 16
        heads = 2
        ffn_dim = 32
        head = cliputil.TokenCrossAttentionHead(
            img_dim=img_dim, txt_dim=txt_dim, d=d, heads=heads, ffn_dim=ffn_dim
        ).eval()
        # Random image patches and text tokens for each post.
        img_tok = torch.randn(batch, n_img_tok, img_dim)
        txt_tok = torch.randn(batch, n_txt_tok, txt_dim)
        # Tweets have different lengths: pad the text to the longest tweet and
        # mark the real tokens with 1 and the padding with 0.
        lengths_t = torch.tensor(lengths)
        positions = torch.arange(n_txt_tok)
        txt_mask = (positions[None, :] < lengths_t[:, None]).long()
        # Run test.
        logits = head(img_tok, txt_tok, txt_mask)
        return logits

    def test1(self) -> None:
        """
        Tweets of different lengths give 3 scores per post.
        """
        # Prepare inputs.
        lengths = [7, 5, 3, 1]
        # Prepare outputs.
        expected = (len(lengths), _N_CLASSES)
        # Run test.
        logits = self.helper(lengths)
        # Check outputs.
        self.assert_equal(str(tuple(logits.shape)), str(expected))

    def test2(self) -> None:
        """
        A tweet with only 1 real token does not produce NaN or inf scores.
        """
        # Prepare inputs.
        lengths = [7, 1]
        # Prepare outputs.
        expected = True
        # Run test.
        logits = self.helper(lengths)
        # Check outputs.
        actual = bool(torch.isfinite(logits).all())
        self.assert_equal(str(actual), str(expected))

    def test3(self) -> None:
        """
        A single post gives 3 scores.
        """
        # Prepare inputs.
        lengths = [4]
        # Prepare outputs.
        expected = (len(lengths), _N_CLASSES)
        # Run test.
        logits = self.helper(lengths)
        # Check outputs.
        self.assert_equal(str(tuple(logits.shape)), str(expected))


# #############################################################################
# Test_evaluate
# #############################################################################


class Test_evaluate(hunitest.TestCase):
    """
    Test `clip_utils.evaluate()`.
    """

    def helper(
        self, y_true: np.ndarray, y_pred: np.ndarray, expected: str
    ) -> None:
        """
        Run `evaluate()` and compare all the metrics at once.

        :param y_true: true class ids
        :param y_pred: predicted class ids
        :param expected: expected metrics, formatted with `pprint`
        """
        # Run test.
        metrics = cliputil.evaluate(y_true, y_pred)
        # Round so the comparison does not depend on float noise.
        rounded: Dict[str, float] = {
            k: round(float(v), _N_DIGITS) for k, v in metrics.items()
        }
        actual = pprint.pformat(rounded)
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True)

    def test1(self) -> None:
        """
        Perfect predictions give 1.0 for every metric.
        """
        # Prepare inputs.
        y_true = np.array([0, 1, 2, 2, 1, 0])
        y_pred = y_true.copy()
        # Prepare outputs.
        expected = """
        {'accuracy': 1.0,
         'macro_f1': 1.0,
         'precision_negative': 1.0,
         'precision_neutral': 1.0,
         'precision_positive': 1.0,
         'recall_negative': 1.0,
         'recall_neutral': 1.0,
         'recall_positive': 1.0}
        """
        # Run test.
        self.helper(y_true, y_pred, expected)

    def test2(self) -> None:
        """
        Always predicting the majority class gives high accuracy but low macro
        F1.
        """
        # Prepare inputs.
        # 4 of 6 posts are positive (class 2), and we always predict positive.
        positive_class = 2
        y_true = np.array([0, 1, 2, 2, 2, 2])
        y_pred = np.full_like(y_true, positive_class)
        # Prepare outputs.
        # Positive F1 is 0.8, the other classes get 0, so macro F1 = 0.8 / 3.
        expected = """
        {'accuracy': 0.6667,
         'macro_f1': 0.2667,
         'precision_negative': 0.0,
         'precision_neutral': 0.0,
         'precision_positive': 0.6667,
         'recall_negative': 0.0,
         'recall_neutral': 0.0,
         'recall_positive': 1.0}
        """
        # Run test.
        self.helper(y_true, y_pred, expected)


# #############################################################################
# Test_modality_ablation_table
# #############################################################################


class Test_modality_ablation_table(hunitest.TestCase):
    """
    Test `clip_utils.modality_ablation_table()`.
    """

    def helper(
        self, results: Dict[str, Dict[str, float]], expected: str
    ) -> None:
        """
        Build the ablation table and compare it with the expected one.

        :param results: `{model_name: metrics}`
        :param expected: expected table, as printed by `to_string()`
        """
        # Run test.
        table = cliputil.modality_ablation_table(results)
        # Check outputs.
        self.assert_equal(table.to_string(), expected, dedent=True)

    def test1(self) -> None:
        """
        All the models are present, and models that are not in the ablation
        (e.g., the majority class) are left out.
        """
        # Prepare inputs.
        results = {
            "Majority class": {"macro_f1": 0.266},
            "LogReg (image)": {"macro_f1": 0.489},
            "LogReg (text)": {"macro_f1": 0.502},
            "LogReg (concat)": {"macro_f1": 0.504},
            "H1 Stack": {"macro_f1": 0.517},
            "H2 Gated": {"macro_f1": 0.541},
            "H3 Cross-attn": {"macro_f1": 0.560},
        }
        # Prepare outputs.
        expected = """
                input            model  macro_f1  gain_vs_text
        0       image   LogReg (image)     0.489          -1.3
        1        text    LogReg (text)     0.502           0.0
        2  image+text  LogReg (concat)     0.504           0.2
        3  image+text         H1 Stack     0.517           1.5
        4  image+text         H2 Gated     0.541           3.9
        5  image+text    H3 Cross-attn     0.560           5.8
        """
        # Run test.
        self.helper(results, expected)

    def test2(self) -> None:
        """
        Models that were not trained are skipped.
        """
        # Prepare inputs.
        results = {
            "LogReg (image)": {"macro_f1": 0.489},
            "LogReg (text)": {"macro_f1": 0.502},
        }
        # Prepare outputs.
        expected = """
           input           model  macro_f1  gain_vs_text
        0  image  LogReg (image)     0.489          -1.3
        1   text   LogReg (text)     0.502           0.0
        """
        # Run test.
        self.helper(results, expected)


# #############################################################################
# Test_label_disagreement_table
# #############################################################################


class Test_label_disagreement_table(hunitest.TestCase):
    """
    Test `clip_utils.label_disagreement_table()`.
    """

    def helper(
        self,
        df_test: pd.DataFrame,
        preds: Dict[str, Tuple[np.ndarray, np.ndarray]],
        expected: str,
    ) -> None:
        """
        Build the disagreement table and compare it with the expected one.

        :param df_test: test posts with `text_label` and `image_label`
        :param preds: `{model_name: (y_true, y_pred)}`
        :param expected: expected table, as printed by
            `to_string(index=False)`, ignoring the spaces
        """
        # Run test.
        table = cliputil.label_disagreement_table(df_test, preds)
        # Check outputs.
        # Ignore the column alignment, to keep the expected tables short.
        self.assert_equal(
            table.to_string(index=False),
            expected,
            dedent=True,
            fuzzy_match=True,
        )

    def test1(self) -> None:
        """
        Two models that follow the text or the image on different posts, with
        a neutral text on some posts and a neutral image on others.
        """
        # Prepare inputs.
        # Posts 0, 2, and 3 disagree; posts 1 and 4 agree and are ignored.
        df_test = pd.DataFrame(
            {
                "text_label": [
                    "neutral",
                    "positive",
                    "negative",
                    "neutral",
                    "positive",
                ],
                "image_label": [
                    "positive",
                    "positive",
                    "neutral",
                    "negative",
                    "positive",
                ],
            }
        )
        y_true = np.array([2, 2, 0, 0, 2])
        preds = {
            "m1": (y_true, np.array([2, 2, 1, 1, 2])),
            "m2": (y_true, np.array([1, 2, 0, 2, 2])),
        }
        # Prepare outputs.
        # Posts 0 and 3 have a neutral text, and post 2 has a neutral image.
        expected = """
        model neutral_side n_posts follows_text follows_image follows_neither
        m1 text 2 0.5 0.5 0.0
        m1 image 1 0.0 1.0 0.0
        m2 text 2 0.5 0.0 0.5
        m2 image 1 1.0 0.0 0.0
        """
        # Run test.
        self.helper(df_test, preds, expected)

    def test2(self) -> None:
        """
        A model that always predicts the text label, on one post per side.
        """
        # Prepare inputs.
        df_test = pd.DataFrame(
            {
                "text_label": ["neutral", "negative", "positive"],
                "image_label": ["positive", "neutral", "positive"],
            }
        )
        y_true = np.array([2, 0, 2])
        preds = {"text_model": (y_true, np.array([1, 0, 2]))}
        # Prepare outputs.
        expected = """
        model neutral_side n_posts follows_text follows_image follows_neither
        text_model text 1 1.0 0.0 0.0
        text_model image 1 1.0 0.0 0.0
        """
        # Run test.
        self.helper(df_test, preds, expected)

    def test3(self) -> None:
        """
        Only the image is neutral on the disagreeing posts: the side without
        posts is skipped.
        """
        # Prepare inputs.
        # Post 0 disagrees (neutral image); post 1 agrees and is ignored.
        df_test = pd.DataFrame(
            {
                "text_label": ["negative", "positive"],
                "image_label": ["neutral", "positive"],
            }
        )
        y_true = np.array([0, 2])
        preds = {"m": (y_true, np.array([0, 2]))}
        # Prepare outputs.
        expected = """
        model neutral_side n_posts follows_text follows_image follows_neither
        m image 1 1.0 0.0 0.0
        """
        # Run test.
        self.helper(df_test, preds, expected)

    def test4(self) -> None:
        """
        Shares that add up to 1 give `0.0` for `follows_neither`, not `-0.0`.
        """
        # Prepare inputs.
        # 4 of 5 posts follow the text and 1 follows the image: in floats,
        # `1.0 - 0.8 - 0.2` is a tiny negative number.
        df_test = pd.DataFrame(
            {"text_label": ["neutral"] * 5, "image_label": ["positive"] * 5}
        )
        y_true = np.array([2, 2, 2, 2, 2])
        y_pred = np.array([1, 1, 1, 1, 2])
        preds = {"m": (y_true, y_pred)}
        # Prepare outputs.
        expected = """
        model neutral_side n_posts follows_text follows_image follows_neither
        m text 5 0.8 0.2 0.0
        """
        # Run test.
        self.helper(df_test, preds, expected)


# #############################################################################
# Test_image_text_similarity
# #############################################################################


class Test_image_text_similarity(hunitest.TestCase):
    """
    Test `clip_utils.image_text_similarity()`.
    """

    def helper(
        self, image_emb: np.ndarray, text_emb: np.ndarray, expected: List[float]
    ) -> None:
        """
        Compute the similarities and compare them with the expected ones.

        :param image_emb: image embeddings
        :param text_emb: text embeddings
        :param expected: expected similarity of each post
        """
        # Run test.
        sim = cliputil.image_text_similarity(image_emb, text_emb)
        # Check outputs.
        actual = [round(float(s), _N_DIGITS) for s in sim]
        self.assert_equal(str(actual), str(expected))

    def test1(self) -> None:
        """
        The same direction gives a similarity of 1.
        """
        # Prepare inputs.
        image_emb = np.array([[1.0, 0.0]])
        text_emb = np.array([[2.0, 0.0]])
        # Prepare outputs.
        expected = [1.0]
        # Run test.
        self.helper(image_emb, text_emb, expected)

    def test2(self) -> None:
        """
        Orthogonal embeddings give a similarity of 0.
        """
        # Prepare inputs.
        image_emb = np.array([[1.0, 0.0]])
        text_emb = np.array([[0.0, 1.0]])
        # Prepare outputs.
        expected = [0.0]
        # Run test.
        self.helper(image_emb, text_emb, expected)

    def test3(self) -> None:
        """
        Embeddings that are not normalized are normalized first.
        """
        # Prepare inputs.
        # (3, 4) . (4, 3) = 24 and both norms are 5, so the similarity is
        # 24 / 25.
        image_emb = np.array([[3.0, 4.0]])
        text_emb = np.array([[4.0, 3.0]])
        # Prepare outputs.
        expected = [0.96]
        # Run test.
        self.helper(image_emb, text_emb, expected)


# #############################################################################
# Test_similarity_bins
# #############################################################################


class Test_similarity_bins(hunitest.TestCase):
    """
    Test `clip_utils.similarity_bins()`.
    """

    def helper(self, sim: np.ndarray, n_bins: int, expected: List[str]) -> None:
        """
        Bin the similarities and compare the bin names with the expected ones.

        :param sim: similarity of each post
        :param n_bins: number of bins
        :param expected: expected bin name of each post
        """
        # Run test.
        bins = cliputil.similarity_bins(sim, n_bins=n_bins)
        # Check outputs.
        self.assert_equal(str(bins.tolist()), str(expected))

    def test1(self) -> None:
        """
        8 posts in 2 bins of 4 posts each.
        """
        # Prepare inputs.
        sim = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        n_bins = 2
        # Prepare outputs.
        low = "Q1 [0.10, 0.40]"
        high = "Q2 [0.50, 0.80]"
        expected = [low] * 4 + [high] * 4
        # Run test.
        self.helper(sim, n_bins, expected)

    def test2(self) -> None:
        """
        8 posts in 4 bins of 2 posts each.
        """
        # Prepare inputs.
        sim = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        n_bins = 4
        # Prepare outputs.
        expected = [
            "Q1 [0.10, 0.20]",
            "Q1 [0.10, 0.20]",
            "Q2 [0.30, 0.40]",
            "Q2 [0.30, 0.40]",
            "Q3 [0.50, 0.60]",
            "Q3 [0.50, 0.60]",
            "Q4 [0.70, 0.80]",
            "Q4 [0.70, 0.80]",
        ]
        # Run test.
        self.helper(sim, n_bins, expected)

    def test3(self) -> None:
        """
        Tied similarities give fewer bins than requested.
        """
        # Prepare inputs.
        # Only 2 distinct values, so the 4 quantile bins collapse into 2.
        sim = np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.5])
        n_bins = 4
        # Prepare outputs.
        low = "Q1 [0.10, 0.10]"
        high = "Q2 [0.50, 0.50]"
        expected = [low] * 4 + [high] * 4
        # Run test.
        self.helper(sim, n_bins, expected)


# #############################################################################
# Test_metrics_by_group
# #############################################################################


class Test_metrics_by_group(hunitest.TestCase):
    """
    Test `clip_utils.metrics_by_group()`.
    """

    def helper(self, metric: str, expected: str) -> None:
        """
        Compute one metric per group on fixed predictions.

        :param metric: a key of the dict returned by `evaluate()`
        :param expected: expected table, as printed by `to_string()`
        """
        # Prepare inputs.
        # Group "a" is classified perfectly, group "b" has one mistake.
        groups = np.array(["a", "a", "b", "b"])
        y_true = np.array([0, 1, 2, 2])
        y_pred = np.array([0, 1, 2, 0])
        preds = {"m": (y_true, y_pred)}
        # Run test.
        table = cliputil.metrics_by_group(groups, preds, metric=metric)
        # Check outputs.
        self.assert_equal(table.to_string(), expected, dedent=True)

    def test1(self) -> None:
        """
        Macro F1 per group, over the 3 classes as in `evaluate()`.
        """
        # Prepare inputs.
        metric = "macro_f1"
        # Prepare outputs.
        # Group "a" has no positive post, so that class scores 0 and macro F1
        # is 2 / 3.
        expected = """
           n_posts      m
        a        2  0.667
        b        2  0.222
        """
        # Run test.
        self.helper(metric, expected)

    def test2(self) -> None:
        """
        Accuracy per group.
        """
        # Prepare inputs.
        metric = "accuracy"
        # Prepare outputs.
        expected = """
           n_posts    m
        a        2  1.0
        b        2  0.5
        """
        # Run test.
        self.helper(metric, expected)


# #############################################################################
# Test_gate_by_group
# #############################################################################


class Test_gate_by_group(hunitest.TestCase):
    """
    Test `clip_utils.gate_by_group()`.
    """

    def helper(
        self, groups: np.ndarray, gates: np.ndarray, expected: str
    ) -> None:
        """
        Compute the mean gate per group and compare it with the expected one.

        :param groups: group name of each post
        :param gates: gate value of each post
        :param expected: expected means, as printed by `to_string()`
        """
        # Run test.
        mean_gate = cliputil.gate_by_group(groups, gates)
        # Check outputs.
        self.assert_equal(mean_gate.to_string(), expected, dedent=True)

    def test1(self) -> None:
        """
        Gates with shape (N, 1), as stored by the H2 head.
        """
        # Prepare inputs.
        groups = np.array(["a", "a", "b", "b"])
        gates = np.array([[0.2], [0.4], [0.6], [0.9]])
        # Prepare outputs.
        expected = """
        a    0.30
        b    0.75
        """
        # Run test.
        self.helper(groups, gates, expected)

    def test2(self) -> None:
        """
        Gates with shape (N,) and groups not in sorted order.
        """
        # Prepare inputs.
        groups = np.array(["low", "high", "low"])
        gates = np.array([0.1, 0.8, 0.3])
        # Prepare outputs.
        expected = """
        high    0.8
        low     0.2
        """
        # Run test.
        self.helper(groups, gates, expected)


# #############################################################################
# Test_select_misclassified
# #############################################################################


class Test_select_misclassified(hunitest.TestCase):
    """
    Test `clip_utils.select_misclassified()`.
    """

    def helper(self, y_pred: np.ndarray, n: int, expected: str) -> None:
        """
        Select wrong posts from fixed test posts and compare them.

        :param y_pred: predicted class ids of the 4 test posts
        :param n: maximum number of posts to return
        :param expected: expected posts, as printed by `to_string()`
        """
        # Prepare inputs.
        df_test = pd.DataFrame({"id": [10, 11, 12, 13], "text": list("abcd")})
        y_true = np.array([0, 1, 2, 2])
        seed = 42
        # Run test.
        posts = cliputil.select_misclassified(
            df_test, y_true, y_pred, n=n, seed=seed
        )
        # Check outputs.
        self.assert_equal(posts.to_string(), expected, dedent=True)

    def test1(self) -> None:
        """
        Fewer wrong posts than `n`: all the wrong posts are returned.
        """
        # Prepare inputs.
        y_pred = np.array([0, 2, 2, 1])
        n = 9
        # Prepare outputs.
        expected = """
           id text      true predicted
        1  11    b   neutral  positive
        3  13    d  positive   neutral
        """
        # Run test.
        self.helper(y_pred, n, expected)

    def test2(self) -> None:
        """
        More wrong posts than `n`: only `n` are returned, in their original
        order.
        """
        # Prepare inputs.
        y_pred = np.array([1, 2, 0, 1])
        n = 2
        # Prepare outputs.
        expected = """
           id text      true predicted
        0  10    a  negative   neutral
        3  13    d  positive   neutral
        """
        # Run test.
        self.helper(y_pred, n, expected)

    def test3(self) -> None:
        """
        No wrong post: an empty table with the same columns is returned.
        """
        # Prepare inputs.
        y_pred = np.array([0, 1, 2, 2])
        n = 9
        # Prepare outputs.
        expected = """
        Empty DataFrame
        Columns: [id, text, true, predicted]
        Index: []
        """
        # Run test.
        self.helper(y_pred, n, expected)


# #############################################################################
# Test_run_seeds
# #############################################################################


class Test_run_seeds(hunitest.TestCase):
    """
    Test `clip_utils.run_seeds()`.
    """

    def helper(self, seeds: List[int]) -> pd.DataFrame:
        """
        Train a tiny linear head on random data once per seed.

        :param seeds: one run per seed
        :return: the table from `run_seeds()`
        """
        # Prepare inputs.
        _set_seed()
        X = np.random.randn(_N_POSTS, _DIM).astype(np.float32)
        y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
        train_idx = np.arange(6)
        val_idx = np.arange(6, 8)
        test_idx = np.arange(8, 10)
        # Run test.
        table = cliputil.run_seeds(
            lambda: cliputil.make_linear_head(X, train_idx),
            cliputil.feature_batch(X),
            y,
            train_idx,
            val_idx,
            test_idx,
            seeds,
            epochs=2,
            batch_size=4,
        )
        return table

    def test1(self) -> None:
        """
        One row per seed, with the seed and the test metrics.
        """
        # Prepare inputs.
        seeds = [0, 1, 2]
        # Run test.
        table = self.helper(seeds)
        # Check outputs.
        self.assert_equal(str(table["seed"].tolist()), str(seeds))
        self.assert_equal(
            str("macro_f1" in table.columns and "best_epoch" in table.columns),
            "True",
        )

    def test2(self) -> None:
        """
        The same seed twice gives the same result: the run is repeatable.
        """
        # Prepare inputs.
        seeds = [7, 7]
        # Run test.
        table = self.helper(seeds)
        # Check outputs.
        f1 = table["macro_f1"].round(_N_DIGITS).tolist()
        self.assert_equal(str(f1[0]), str(f1[1]))


# #############################################################################
# Test_seed_summary
# #############################################################################


class Test_seed_summary(hunitest.TestCase):
    """
    Test `clip_utils.seed_summary()`.
    """

    def test1(self) -> None:
        """
        Mean, std, min, and max over seeds; models sorted by mean macro F1.
        """
        # Prepare inputs.
        per_seed = {
            "A": pd.DataFrame({"macro_f1": [0.5, 0.7], "accuracy": [0.6, 0.6]}),
            "B": pd.DataFrame({"macro_f1": [0.8, 0.8], "accuracy": [0.9, 0.7]}),
        }
        # Run test.
        table = cliputil.seed_summary(per_seed)
        # Check outputs.
        self.assert_equal(str(table.index.tolist()), "['B', 'A']")
        self.assert_equal(str(table.loc["A", "macro_f1_mean"]), "0.6")
        self.assert_equal(str(table.loc["A", "macro_f1_std"]), "0.141")
        self.assert_equal(str(table.loc["B", "macro_f1_std"]), "0.0")
        self.assert_equal(str(table.loc["B", "accuracy_min"]), "0.7")

    def test2(self) -> None:
        """
        A single seed has std 0 instead of NaN.
        """
        # Prepare inputs.
        per_seed = {"A": pd.DataFrame({"macro_f1": [0.5], "accuracy": [0.6]})}
        # Run test.
        table = cliputil.seed_summary(per_seed)
        # Check outputs.
        self.assert_equal(str(table.loc["A", "macro_f1_std"]), "0.0")


# #############################################################################
# Test_normalize_for_dedup
# #############################################################################


class Test_normalize_for_dedup(hunitest.TestCase):
    """
    Test `clip_utils.normalize_for_dedup()`.
    """

    def test1(self) -> None:
        """
        A retweet and its original reduce to the same words.
        """
        # Prepare inputs.
        original = "Hello, World! #Fun http://t.co/abc"
        retweet = "RT @someone: hello world!! #fun"
        # Run test.
        actual_original = cliputil.normalize_for_dedup(original)
        actual_retweet = cliputil.normalize_for_dedup(retweet)
        # Check outputs.
        self.assert_equal(actual_original, "hello world fun")
        self.assert_equal(actual_retweet, "hello world fun")

    def test2(self) -> None:
        """
        A tweet with only a mention and a URL becomes empty.
        """
        # Prepare inputs.
        text = "@someone http://t.co/abc"
        # Run test.
        actual = cliputil.normalize_for_dedup(text)
        # Check outputs.
        self.assert_equal(actual, "")


# #############################################################################
# Test_find_split_overlap
# #############################################################################


class Test_find_split_overlap(hunitest.TestCase):
    """
    Test `clip_utils.find_split_overlap()` and `clip_utils.overlap_summary()`.
    """

    def helper(self) -> pd.DataFrame:
        """
        Build 5 posts: 2 train, 2 test (one copy, one new), and 1 val copy.

        - test post 3 reposts the image of train post 1 and retweets its text
        - test post 4 is new
        - val post 5 has the same text embedding as train post 2

        :return: the table from `find_split_overlap()`
        """
        # Prepare inputs.
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "text": [
                    "Great day at the beach",
                    "Traffic is terrible",
                    "RT @friend: great day at the beach!",
                    "New phone arrived",
                    "Something else entirely",
                ],
                "label": [
                    "positive",
                    "negative",
                    "positive",
                    "neutral",
                    "negative",
                ],
                "split": ["train", "train", "test", "test", "val"],
            }
        )
        eye = np.eye(5, dtype=np.float32)
        emb = {
            # Post 3 has the same image as post 1.
            "image": eye[[0, 1, 0, 2, 3]],
            # Post 5 has the same text embedding as post 2.
            "text": eye[[0, 1, 2, 3, 1]],
        }
        # Run test.
        overlap = cliputil.find_split_overlap(df, emb)
        return overlap

    def test1(self) -> None:
        """
        Only the val/test posts are returned, with the right flags.
        """
        # Run test.
        overlap = self.helper()
        # Check outputs.
        self.assert_equal(str(overlap["id"].tolist()), "[3, 4, 5]")
        self.assert_equal(
            str(overlap["same_text"].tolist()), "[True, False, False]"
        )
        self.assert_equal(
            str(overlap["near_image"].tolist()), "[True, False, False]"
        )
        self.assert_equal(
            str(overlap["near_text"].tolist()), "[False, False, True]"
        )
        self.assert_equal(
            str(overlap["overlap"].tolist()), "[True, False, True]"
        )
        self.assert_equal(
            str(overlap["same_id"].tolist()), "[False, False, False]"
        )

    def test2(self) -> None:
        """
        The summary counts the overlaps by split.
        """
        # Prepare inputs.
        overlap = self.helper()
        # Run test.
        summary = cliputil.overlap_summary(overlap)
        # Check outputs.
        self.assert_equal(str(summary.loc["test", "n_posts"]), "2")
        self.assert_equal(str(summary.loc["test", "overlap"]), "1")
        self.assert_equal(str(summary.loc["test", "overlap_share"]), "0.5")
        self.assert_equal(
            str(summary.loc["test", "near_image_same_label"]), "1.0"
        )
        self.assert_equal(str(summary.loc["val", "overlap"]), "1")
