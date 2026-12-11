"""
Import as:

import class_project.data605.Fall2026.projects.UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network.test.test_networkx_utils as ttneut
"""

import logging
from typing import Tuple

import networkx as nx
import pandas as pd

import class_project.data605.Fall2026.projects.UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network.networkx_utils as nxutils
import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


def _get_corr_and_sectors() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build a 5-ticker correlation matrix and the sector of each ticker.

    The 10 pairs, highest correlation first:
    - `A-B` 0.9 and `C-D` 0.8
    - `A-C` and `B-D` tie at 0.5; the tie is broken by ticker name, so `A-C`
      ranks first
    - Every other pair is below 0.5, and `E` is weakly correlated with all

    :return: correlation matrix and sectors, both indexed by ticker
    """
    tickers = ["A", "B", "C", "D", "E"]
    corr = pd.DataFrame(0.1, index=tickers, columns=tickers)
    for ticker_1, ticker_2, value in [
        ("A", "B", 0.9),
        ("C", "D", 0.8),
        ("A", "C", 0.5),
        ("B", "D", 0.5),
        ("A", "D", 0.3),
        ("B", "C", 0.2),
    ]:
        corr.loc[ticker_1, ticker_2] = value
        corr.loc[ticker_2, ticker_1] = value
    for ticker in tickers:
        corr.loc[ticker, ticker] = 1.0
    sectors = pd.Series(
        {
            "A": "Energy",
            "B": "Energy",
            "C": "Utilities",
            "D": "Utilities",
            "E": "Financials",
        }
    )
    return corr, sectors


# #############################################################################
# Test_build_correlation_graph
# #############################################################################


class Test_build_correlation_graph(hunitest.TestCase):
    """
    Test `networkx_utils.build_correlation_graph()`.
    """

    def test1(self) -> None:
        """
        Test that the top 30% of 10 pairs give 3 edges, with ties broken by
        ticker name.
        """
        # Prepare inputs.
        corr, sectors = _get_corr_and_sectors()
        top_fraction = 0.3
        # Prepare outputs.
        expected = "[('A', 'B', 0.9), ('A', 'C', 0.5), ('C', 'D', 0.8)]"
        # Run test.
        graph = nxutils.build_correlation_graph(corr, sectors, top_fraction)
        # Check outputs.
        # Write each edge with its tickers in alphabetical order.
        actual = sorted(
            (*sorted((u, v)), weight)
            for u, v, weight in graph.edges(data="weight")
        )
        self.assert_equal(str(actual), expected)
        self.assertEqual(graph.graph["threshold"], 0.5)

    def test2(self) -> None:
        """
        Test that every node carries its GICS sector as the `sector` attribute.
        """
        # Prepare inputs.
        corr, sectors = _get_corr_and_sectors()
        top_fraction = 0.3
        # Prepare outputs.
        expected = (
            "{'A': 'Energy', 'B': 'Energy', 'C': 'Utilities', "
            "'D': 'Utilities', 'E': 'Financials'}"
        )
        # Run test.
        graph = nxutils.build_correlation_graph(corr, sectors, top_fraction)
        # Check outputs.
        actual = dict(sorted(graph.nodes(data="sector")))
        self.assert_equal(str(actual), expected)

    def test3(self) -> None:
        """
        Test that a ticker with no edge stays in the graph as an isolated node.
        """
        # Prepare inputs.
        corr, sectors = _get_corr_and_sectors()
        top_fraction = 0.3
        # Prepare outputs.
        expected = "nodes=5 isolates=['E']"
        # Run test.
        graph = nxutils.build_correlation_graph(corr, sectors, top_fraction)
        # Check outputs.
        actual = (
            f"nodes={graph.number_of_nodes()} "
            f"isolates={sorted(nx.isolates(graph))}"
        )
        self.assert_equal(actual, expected)


def _get_two_triangles() -> nx.Graph:
    """
    Build two triangles joined by one edge, plus an isolated node.

    - Triangle `A-B-C` and triangle `D-E-F`, joined by the bridge `C-D`
    - `G` has no edge

    :return: the graph, with no edge weights
    """
    graph = nx.Graph()
    graph.add_nodes_from(["A", "B", "C", "D", "E", "F", "G"])
    graph.add_edges_from(
        [("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")]
        + [("D", "E"), ("D", "F"), ("E", "F")]
    )
    return graph


# #############################################################################
# Test_get_candidate_pairs
# #############################################################################


class Test_get_candidate_pairs(hunitest.TestCase):
    """
    Test `networkx_utils.get_candidate_pairs()`.
    """

    def test1(self) -> None:
        """
        Test that a path `A-B-C` has the single candidate pair `A-C`.
        """
        # Prepare inputs.
        graph = nx.Graph([("B", "A"), ("C", "B")])
        # Prepare outputs.
        expected = "[('A', 'C')]"
        # Run test.
        actual = nxutils.get_candidate_pairs(graph)
        # Check outputs.
        self.assert_equal(str(actual), expected)


# #############################################################################
# Test_compute_link_scores
# #############################################################################


class Test_compute_link_scores(hunitest.TestCase):
    """
    Test `networkx_utils.compute_link_scores()`.
    """

    def test1(self) -> None:
        """
        Test the three scores of `A-D`, which share only the neighbor `C`.

        - `jaccard`: 1 shared neighbor out of {B, C, E, F} = 0.25
        - `adamic_adar`: 1 / log(3), since `C` has degree 3
        - `preferential_attachment`: degree 2 times degree 3 = 6
        """
        # Prepare inputs.
        graph = _get_two_triangles()
        pairs = [("A", "D"), ("A", "G")]
        # Prepare outputs.
        expected = """
        ticker_1 ticker_2  jaccard  adamic_adar  preferential_attachment
        0        A        D     0.25       0.9102                        6
        1        A        G     0.00       0.0000                        0
        """
        # Run test.
        actual = nxutils.compute_link_scores(graph, pairs)
        # Check outputs.
        self.assert_equal(
            actual.round(4).to_string(), expected, dedent=True, fuzzy_match=True
        )


# #############################################################################
# Test_detect_communities
# #############################################################################


class Test_detect_communities(hunitest.TestCase):
    """
    Test `networkx_utils.detect_communities()`.
    """

    def test1(self) -> None:
        """
        Test that the two triangles are two communities and `G` is alone.
        """
        # Prepare inputs.
        graph = _get_two_triangles()
        seed = 42
        # Prepare outputs.
        expected = "[['A', 'B', 'C'], ['D', 'E', 'F'], ['G']]"
        # Run test.
        communities = nxutils.detect_communities(graph, seed)
        # Check outputs.
        actual = [sorted(community) for community in communities]
        self.assert_equal(str(actual), expected)


# #############################################################################
# Test_compute_nmi
# #############################################################################


class Test_compute_nmi(hunitest.TestCase):
    """
    Test `networkx_utils.compute_nmi()`.
    """

    def test1(self) -> None:
        """
        Test that communities matching the sectors up to renaming give 1.
        """
        # Prepare inputs.
        communities = [{"A", "B"}, {"C", "D"}]
        sectors = pd.Series(
            {"A": "Energy", "B": "Energy", "C": "Utilities", "D": "Utilities"}
        )
        # Run test.
        actual = nxutils.compute_nmi(communities, sectors)
        # Check outputs.
        self.assertEqual(round(actual, 6), 1.0)

    def test2(self) -> None:
        """
        Test that communities that split every sector evenly give 0.
        """
        # Prepare inputs.
        communities = [{"A", "C"}, {"B", "D"}]
        sectors = pd.Series(
            {"A": "Energy", "B": "Energy", "C": "Utilities", "D": "Utilities"}
        )
        # Run test.
        actual = nxutils.compute_nmi(communities, sectors)
        # Check outputs.
        self.assertEqual(round(actual, 6), 0.0)


# #############################################################################
# Test_add_same_community_flag
# #############################################################################


class Test_add_same_community_flag(hunitest.TestCase):
    """
    Test `networkx_utils.add_same_community_flag()`.
    """

    def test1(self) -> None:
        """
        Test that `A-B` share a community and `A-D` do not.
        """
        # Prepare inputs.
        scores = pd.DataFrame({"ticker_1": ["A", "A"], "ticker_2": ["B", "D"]})
        communities = [{"A", "B", "C"}, {"D", "E", "F"}]
        # Prepare outputs.
        expected = "[1, 0]"
        # Run test.
        actual = nxutils.add_same_community_flag(scores, communities)
        # Check outputs.
        self.assert_equal(str(actual["same_community"].tolist()), expected)


# #############################################################################
# Test_add_new_link_labels
# #############################################################################


class Test_add_new_link_labels(hunitest.TestCase):
    """
    Test `networkx_utils.add_new_link_labels()`.
    """

    def test1(self) -> None:
        """
        Test that only the pair linked in the next year's graph is labeled 1.

        The edge is written `B-A`, so the order of the tickers must not matter.
        """
        # Prepare inputs.
        scores = pd.DataFrame({"ticker_1": ["A", "A"], "ticker_2": ["B", "C"]})
        next_graph = nx.Graph([("B", "A")])
        next_graph.add_node("C")
        # Prepare outputs.
        expected = "[1, 0]"
        # Run test.
        actual = nxutils.add_new_link_labels(scores, next_graph)
        # Check outputs.
        self.assert_equal(str(actual["new_link"].tolist()), expected)


# #############################################################################
# Test_add_baseline_scores
# #############################################################################


class Test_add_baseline_scores(hunitest.TestCase):
    """
    Test `networkx_utils.add_baseline_scores()`.
    """

    def test1(self) -> None:
        """
        Test the sector flag and the correlation of two pairs.
        """
        # Prepare inputs.
        corr, sectors = _get_corr_and_sectors()
        scores = pd.DataFrame({"ticker_1": ["A", "A"], "ticker_2": ["B", "D"]})
        seed = 42
        # Prepare outputs.
        expected_same_sector = "[1, 0]"
        expected_correlation = "[0.9, 0.3]"
        # Run test.
        actual = nxutils.add_baseline_scores(scores, sectors, corr, seed)
        # Check outputs.
        self.assert_equal(
            str(actual["same_sector"].tolist()), expected_same_sector
        )
        self.assert_equal(
            str(actual["correlation"].tolist()), expected_correlation
        )

    def test2(self) -> None:
        """
        Test that the same seed gives the same random score.
        """
        # Prepare inputs.
        corr, sectors = _get_corr_and_sectors()
        scores = pd.DataFrame({"ticker_1": ["A", "A"], "ticker_2": ["B", "D"]})
        seed = 42
        # Run test.
        first = nxutils.add_baseline_scores(scores, sectors, corr, seed)
        second = nxutils.add_baseline_scores(scores, sectors, corr, seed)
        # Check outputs.
        self.assertEqual(first["random"].tolist(), second["random"].tolist())


# #############################################################################
# Test_evaluate_scores
# #############################################################################


class Test_evaluate_scores(hunitest.TestCase):
    """
    Test `networkx_utils.evaluate_scores()`.
    """

    def test1(self) -> None:
        """
        Test a score that ranks both new links first and one that ranks them
        last.

        With the new links at ranks 3 and 4, the average precision is
        (1/3 + 2/4) / 2 = 0.4167.
        """
        # Prepare inputs.
        scores = pd.DataFrame(
            {
                "new_link": [1, 1, 0, 0],
                "reversed": [1, 2, 3, 4],
                "perfect": [4, 3, 2, 1],
            }
        )
        score_names = ["reversed", "perfect"]
        # Prepare outputs.
        expected = """
        roc_auc  average_precision
        perfect       1.0             1.0000
        reversed      0.0             0.4167
        """
        # Run test.
        actual = nxutils.evaluate_scores(scores, score_names)
        # Check outputs.
        self.assert_equal(
            actual.round(4).to_string(), expected, dedent=True, fuzzy_match=True
        )


# #############################################################################
# Test_get_top_predictions
# #############################################################################


class Test_get_top_predictions(hunitest.TestCase):
    """
    Test `networkx_utils.get_top_predictions()`.
    """

    def test1(self) -> None:
        """
        Test that a tie at the cutoff is broken by ticker name.
        """
        # Prepare inputs.
        scores = pd.DataFrame(
            {
                "ticker_1": ["C", "A", "A"],
                "ticker_2": ["D", "C", "B"],
                "score": [0.5, 0.5, 0.9],
            }
        )
        top_k = 2
        # Prepare outputs.
        expected = "[('A', 'B'), ('A', 'C')]"
        # Run test.
        top = nxutils.get_top_predictions(scores, "score", top_k)
        # Check outputs.
        actual = list(zip(top["ticker_1"], top["ticker_2"]))
        self.assert_equal(str(actual), expected)
