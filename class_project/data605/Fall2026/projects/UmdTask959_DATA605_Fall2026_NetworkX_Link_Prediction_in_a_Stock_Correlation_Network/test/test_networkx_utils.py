"""
Import as:

import class_project.data605.Fall2026.projects.UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network.test.test_networkx_utils as ttneut
"""

import logging
import os
from typing import Tuple

import networkx as nx
import numpy as np
import pandas as pd

import helpers.hunit_test as hunitest

import class_project.data605.Fall2026.projects.UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network.networkx_utils as nxutils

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
# Test_get_pair_correlations
# #############################################################################


class Test_get_pair_correlations(hunitest.TestCase):
    """
    Test `networkx_utils.get_pair_correlations()`.
    """

    def test1(self) -> None:
        """
        Test that each of the 10 pairs of 5 tickers appears once, without the
        diagonal.
        """
        # Prepare inputs.
        corr, _ = _get_corr_and_sectors()
        # Prepare outputs.
        expected = "[0.9, 0.5, 0.3, 0.1, 0.2, 0.5, 0.1, 0.8, 0.1, 0.1]"
        # Run test.
        actual = nxutils.get_pair_correlations(corr)
        # Check outputs.
        self.assert_equal(str(actual.tolist()), expected)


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


# #############################################################################
# Test_compute_graph_stats
# #############################################################################


class Test_compute_graph_stats(hunitest.TestCase):
    """
    Test `networkx_utils.compute_graph_stats()`.
    """

    def test1(self) -> None:
        """
        Test a graph with 3 components: a triangle `A`, `B`, `C` with `D` linked
        to `A`, the edge `E-F`, and the isolated node `G`.

        The degrees are 3, 2, 2, 1, 1, 1, and 0, so the median is 1 and the mean
        is 10 / 7. The 5 edges are 10 / 42 of the possible ones.
        """
        # Prepare inputs.
        graph = nx.Graph(
            [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("E", "F")]
        )
        graph.add_node("G")
        graph.graph["threshold"] = 0.123456
        # Prepare outputs.
        expected = (
            "{'nodes': 7, 'edges': 5, 'density': 0.2381, "
            "'correlation threshold': 0.1235, 'min degree': 0, "
            "'median degree': 1.0, 'mean degree': 1.43, 'max degree': 3, "
            "'isolated nodes': 1, 'connected components': 3, "
            "'largest component': 4}"
        )
        # Run test.
        actual = nxutils.compute_graph_stats(graph)
        # Check outputs.
        self.assert_equal(str(actual["value"].to_dict()), expected)


# #############################################################################
# Test_compute_linked_share_by_sector
# #############################################################################


class Test_compute_linked_share_by_sector(hunitest.TestCase):
    """
    Test `networkx_utils.compute_linked_share_by_sector()`.
    """

    def test1(self) -> None:
        """
        Test the shares of a 5-ticker graph with the edges `A-B`, `C-D`, `A-C`.

        Both same-sector pairs are linked, and 1 of the 8 other pairs.
        """
        # Prepare inputs.
        corr, sectors = _get_corr_and_sectors()
        graph = nxutils.build_correlation_graph(corr, sectors, 0.3)
        # Prepare outputs.
        expected = """
        pairs  linked  linked_share
        same_sector
        False            8       1         0.125
        True             2       2         1.000
        """
        # Run test.
        actual = nxutils.compute_linked_share_by_sector(graph)
        # Check outputs.
        self.assert_equal(
            actual.to_string(), expected, dedent=True, fuzzy_match=True
        )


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


# #############################################################################
# Test_measure_betweenness
# #############################################################################


class Test_measure_betweenness(hunitest.TestCase):
    """
    Test `networkx_utils.measure_betweenness()`, which needs `igraph` and
    `networkit`.
    """

    def helper(self, library: str) -> None:
        """
        Check the scores of one library on a graph with a known result.

        The graph is the path `A-B-C-D` and the isolated node `E`. Only `B` and
        `C` are between other nodes: `B` for the pairs `A-C` and `A-D`, `C` for
        the pairs `A-D` and `B-D`.

        :param library: library to check
        """
        # Prepare inputs.
        graph = nx.path_graph(["A", "B", "C", "D"])
        graph.add_node("E")
        num_threads = 1
        num_runs = 2
        # Prepare outputs.
        expected = "[0.0, 2.0, 2.0, 0.0, 0.0]"
        # Run test.
        result = nxutils.measure_betweenness(
            graph, library, num_threads, num_runs
        )
        # Check outputs.
        self.assert_equal(str(result["scores"]), expected)
        self.assertEqual(len(result["times_s"]), num_runs)
        self.assertLessEqual(result["baseline_mb"], result["peak_mb"])

    def test1(self) -> None:
        """
        Test the scores of NetworkX.
        """
        self.helper("networkx")

    def test2(self) -> None:
        """
        Test the scores of igraph.
        """
        self.helper("igraph")

    def test3(self) -> None:
        """
        Test the scores of NetworKit, whose raw values are twice the others.
        """
        self.helper("networkit")

    def test4(self) -> None:
        """
        Test that the memory of the calling process is not counted.
        """
        # Prepare inputs.
        graph = nx.path_graph(4)
        num_mb = 500
        # `b"1"` forces the memory to be used and not only reserved.
        ballast = b"1" * (num_mb * 1024 * 1024)
        # Run test.
        result = nxutils.measure_betweenness(graph, "networkx", 1, 1)
        # Check outputs.
        self.assertEqual(len(ballast), num_mb * 1024 * 1024)
        self.assertLess(result["peak_mb"], num_mb / 2)


# #############################################################################
# Test_compare_libraries
# #############################################################################


class Test_compare_libraries(hunitest.TestCase):
    """
    Test `networkx_utils.compare_libraries()`, which needs `igraph` and
    `networkit`.
    """

    def test1(self) -> None:
        """
        Test that every library is measured on the same graph, and NetworKit with
        one thread and with all the cores.
        """
        # Prepare inputs.
        graph = nx.barabasi_albert_graph(50, 5, seed=42)
        num_cores = os.cpu_count()
        # Prepare outputs.
        expected = [
            ("NetworkX", 1),
            ("igraph", 1),
            ("NetworKit (1 thread)", 1),
            (f"NetworKit ({num_cores} threads)", num_cores),
        ]
        # Run test.
        results = nxutils.compare_libraries(graph, "test", num_runs=1)
        # Check outputs.
        actual = list(zip(results["library"], results["num_threads"]))
        self.assert_equal(str(actual), str(expected))
        self.assert_equal(str(results["nodes"].unique().tolist()), "[50]")
        self.assert_equal(str(results["edges"].unique().tolist()), "[225]")


def _score_and_label(prices: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """
    Run the steps of the example notebook from the prices to the labeled scores.

    :param prices: prices of 2024 and 2025, one column per ticker
    :param sectors: GICS sector of each ticker, indexed by ticker
    :return: one row per candidate pair with the four link scores, the
        `new_link` label, and the three baselines
    """
    returns_2024 = nxutils.compute_log_returns(prices, 2024)
    corr_2024 = nxutils.compute_correlation(returns_2024)
    graph_2024 = nxutils.build_correlation_graph(corr_2024, sectors, 0.1)
    candidates = nxutils.get_candidate_pairs(graph_2024)
    scores = nxutils.compute_link_scores(graph_2024, candidates)
    communities = nxutils.detect_communities(graph_2024, 42)
    scores = nxutils.add_same_community_flag(scores, communities)
    returns_2025 = nxutils.compute_log_returns(prices, 2025)
    corr_2025 = nxutils.compute_correlation(returns_2025)
    graph_2025 = nxutils.build_correlation_graph(corr_2025, sectors, 0.1)
    scores = nxutils.add_new_link_labels(scores, graph_2025)
    scores = nxutils.add_baseline_scores(scores, sectors, corr_2024, 42)
    return scores


# #############################################################################
# Test_no_look_ahead
# #############################################################################


class Test_no_look_ahead(hunitest.TestCase):
    """
    Test that no score or baseline depends on the 2025 prices.
    """

    def test1(self) -> None:
        """
        Test that replacing every 2025 price of the cached data with a random
        number changes the labels and nothing else.
        """
        # Prepare inputs.
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        prices = nxutils.load_prices(data_dir)
        constituents = nxutils.load_constituents(data_dir)
        sectors = constituents.set_index("Symbol")["GICS Sector"]
        is_2025 = prices.index.year == 2025
        altered_prices = prices.copy()
        altered_prices.loc[is_2025] = np.random.default_rng(0).uniform(
            10, 500, (is_2025.sum(), prices.shape[1])
        )
        # Run test.
        actual = _score_and_label(prices, sectors)
        altered = _score_and_label(altered_prices, sectors)
        # Check outputs.
        pd.testing.assert_frame_equal(
            actual.drop(columns="new_link"), altered.drop(columns="new_link")
        )
        self.assertNotEqual(
            actual["new_link"].tolist(), altered["new_link"].tolist()
        )
