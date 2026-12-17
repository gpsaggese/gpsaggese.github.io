"""
Test the real-data loaders: files, preprocessing, references, constraints.

Import as:

import test.test_tukey_real_data as ttetured
"""

import logging
from typing import Set, Tuple

import numpy as np

import helpers.hunit_test as hunitest
import tukey_real_data as treal
import tukey_scoring as tscore

_LOG = logging.getLogger(__name__)


def _edge_names(B: np.ndarray) -> Set[Tuple[str, str]]:
    """
    List a Sachs adjacency's edges by variable name.

    :param B: adjacency over `treal.SACHS_VARIABLES`
    :return: `(parent, child)` names
    """
    names = treal.SACHS_VARIABLES
    edges = {(names[i], names[j]) for i, j in np.argwhere(B == 1)}
    return edges


class Test_load_sachs(hunitest.TestCase):
    """
    Check the Sachs files and their fixed preprocessing.
    """

    def test1(self) -> None:
        """
        The evaluation and calibration files have 853 and 902 cells.
        """
        # Run test and check outputs.
        self.assertEqual(treal.load_sachs("cd3cd28").shape, (853, 11))
        self.assertEqual(treal.load_sachs("cd3cd28_icam2").shape, (902, 11))

    def test2(self) -> None:
        """
        The data are censored at the detector limit, which the log maps to 0.
        """
        # Prepare inputs.
        values = treal.load_sachs("cd3cd28").to_numpy()
        # Run test.
        x, at_limit = treal.preprocess_sachs(values)
        # Check outputs.
        self.assertEqual(x.min(), 0.0)
        # 39 of the 853 x 11 entries sit exactly at the limit.
        self.assertAlmostEqual(at_limit, 39 / 9383, places=12)

    def test3(self) -> None:
        """
        A split standardizes with the training rows only.
        """
        # Prepare inputs.
        x, _ = treal.preprocess_sachs(treal.load_sachs("cd3cd28").to_numpy())
        # Run test.
        x_train, x_test = treal.split_rows(x, 0)
        # Check outputs.
        self.assertEqual((x_train.shape[0], x_test.shape[0]), (571, 282))
        np.testing.assert_allclose(x_train.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(x_train.std(axis=0), 1.0, atol=1e-12)
        # The held-out rows are shifted and scaled with the training rows'
        # statistics, so their own means are not 0.
        rows = np.random.default_rng(0).permutation(x.shape[0])
        train, test = x[rows[:571]], x[rows[571:]]
        np.testing.assert_allclose(
            x_test, (test - train.mean(axis=0)) / train.std(axis=0), atol=1e-12
        )
        self.assertGreater(np.abs(x_test.mean(axis=0)).max(), 0.01)


class Test_load_sachs_reference(hunitest.TestCase):
    """
    Check the two Sachs references and the guard on loading them.
    """

    def test1(self) -> None:
        """
        A reference loads only in the final evaluation.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            treal.load_sachs_reference("bnlearn")

    def test2(self) -> None:
        """
        Bnlearn has 17 acyclic arcs; the record has 20 edges with a 2-cycle.
        """
        # Run test.
        bnlearn = treal.load_sachs_reference("bnlearn", allow=True)
        zenodo = treal.load_sachs_reference("zenodo", allow=True)
        # Check outputs.
        self.assertEqual(int(bnlearn.sum()), 17)
        self.assertTrue(tscore.is_dag(bnlearn))
        self.assertEqual(int(zenodo.sum()), 20)
        self.assertFalse(tscore.is_dag(zenodo))
        only_zenodo = _edge_names(zenodo) - _edge_names(bnlearn)
        only_bnlearn = _edge_names(bnlearn) - _edge_names(zenodo)
        self.assertEqual(
            only_zenodo,
            {
                ("PIP2", "PKC"),
                ("Plcg", "PKC"),
                ("PIP3", "Akt"),
                ("PIP3", "Plcg"),
                ("PIP3", "PKA"),
                ("PKA", "PIP3"),
            },
        )
        self.assertEqual(
            only_bnlearn, {("PKC", "PKA"), ("Erk", "Akt"), ("Plcg", "PIP3")}
        )


class Test_diabetes(hunitest.TestCase):
    """
    Check the diabetes data and its domain constraints.
    """

    def test1(self) -> None:
        """
        442 patients, 10 baseline variables and the target.
        """
        # Run test.
        df = treal.load_diabetes_data()
        # Check outputs.
        self.assertEqual(df.shape, (442, 11))
        self.assertEqual(tuple(df.columns), treal.DIABETES_VARIABLES)

    def test2(self) -> None:
        """
        Each rule counts its own violations; allowed edges count nothing.
        """
        # Prepare inputs.
        names = list(treal.DIABETES_VARIABLES)
        B = np.zeros((11, 11), dtype=int)
        B[names.index("bmi"), names.index("age")] = 1
        B[names.index("y"), names.index("bp")] = 1
        B[names.index("s4"), names.index("s3")] = 1
        # s4 is computed from s1 and s3, so s1 -> s4 is allowed.
        B[names.index("s1"), names.index("s4")] = 1
        # Run test and check outputs.
        self.assertEqual(
            treal.diabetes_violations(B),
            {
                "into_age_or_sex": 1,
                "out_of_y": 1,
                "s4_into_s1_or_s3": 1,
                "total": 3,
                "possible_into_age_or_sex": 0,
                "possible_out_of_y": 0,
                "possible_s4_into_s1_or_s3": 0,
                "possible_total": 0,
            },
        )

    def test3(self) -> None:
        """
        Undirected pairs are possible violations, once per rule they could break.

        An age - sex pair breaks the first rule in either direction, so it is
        definite.
        """
        # Prepare inputs.
        names = list(treal.DIABETES_VARIABLES)
        A = np.zeros((11, 11), dtype=int)
        # Undirected: sex - s3, bmi - y, age - sex, s4 - s1.
        for a, b in (("sex", "s3"), ("bmi", "y"), ("age", "sex"), ("s4", "s1")):
            A[names.index(a), names.index(b)] = 1
            A[names.index(b), names.index(a)] = 1
        # Directed: bmi -> bp is allowed; y -> s5 is a definite violation.
        A[names.index("bmi"), names.index("bp")] = 1
        A[names.index("y"), names.index("s5")] = 1
        # Run test and check outputs.
        self.assertEqual(
            treal.diabetes_violations(A),
            {
                "into_age_or_sex": 1,
                "out_of_y": 1,
                "s4_into_s1_or_s3": 0,
                "total": 2,
                "possible_into_age_or_sex": 1,
                "possible_out_of_y": 1,
                "possible_s4_into_s1_or_s3": 1,
                "possible_total": 3,
            },
        )

    def test4(self) -> None:
        """
        Two broken edges of one rule count twice, directed or undirected.
        """
        # Prepare inputs.
        names = list(treal.DIABETES_VARIABLES)
        s4, s1, s3 = (names.index(n) for n in ("s4", "s1", "s3"))
        directed = np.zeros((11, 11), dtype=int)
        directed[s4, s1] = directed[s4, s3] = 1
        undirected = directed + directed.T
        # Run test.
        actual = [
            treal.diabetes_violations(directed)["s4_into_s1_or_s3"],
            treal.diabetes_violations(undirected)["possible_s4_into_s1_or_s3"],
        ]
        # Check outputs.
        self.assertEqual(actual, [2, 2])
