"""
Utility functions for the NetworkX notebooks: loading the cached stock data,
building the correlation network, describing it, scoring candidate links,
detecting communities, evaluating the scores, and comparing NetworkX with igraph
and NetworKit.

Import as:

import class_project.data605.Fall2026.projects.UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network.networkx_utils as utils
"""

import itertools
import logging
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn.metrics
import tqdm

import helpers.hdbg as hdbg
import helpers.hgit as hgit
import helpers.hio as hio
import helpers.hnotebook as hnotebo
import helpers.hsystem as hsystem

_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Data.
# #############################################################################


def load_constituents(data_dir: str) -> pd.DataFrame:
    """
    Load the cached S&P 500 constituents with their GICS sectors.

    :param data_dir: directory written by `download_data.py`
    :return: one row per constituent, with `Symbol`, `Security`, `GICS Sector`,
        and the eligibility columns
    """
    file_name = os.path.join(data_dir, "constituents.csv")
    hdbg.dassert_file_exists(file_name)
    # Keep empty `reason` cells as empty strings instead of NaN.
    constituents = pd.read_csv(file_name, keep_default_na=False)
    hdbg.dassert_is_subset(
        ["Symbol", "Security", "GICS Sector", "eligible"], constituents.columns
    )
    hdbg.dassert_no_duplicates(constituents["Symbol"].tolist())
    return constituents


def load_prices(data_dir: str) -> pd.DataFrame:
    """
    Load the cached adjusted close prices of the sampled tickers.

    :param data_dir: directory written by `download_data.py`
    :return: prices indexed by trading day, one column per ticker
    """
    file_name = os.path.join(data_dir, "prices.csv")
    hdbg.dassert_file_exists(file_name)
    prices = pd.read_csv(file_name, index_col="Date", parse_dates=True)
    # A gap or a price of zero or less would break the log returns.
    hdbg.dassert(prices.notna().all().all(), "Cached prices have gaps")
    hdbg.dassert_lt(0, prices.min().min(), "Prices must be positive")
    return prices


# #############################################################################
# Returns and correlation.
# #############################################################################


def compute_log_returns(prices: pd.DataFrame, year: int) -> pd.DataFrame:
    """
    Compute the daily log returns of one calendar year.

    Returns are computed within the year only: the first trading day of the
    year has no return, so no information crosses from one year into the next.

    :param prices: prices indexed by trading day, one column per ticker
    :param year: calendar year to use
    :return: log returns $\\log(P_t / P_{t-1})$, one row per trading day after
        the first one of the year
    """
    # Select the year before differencing, so that no return spans two years.
    year_prices = prices.loc[prices.index.year == year]
    hdbg.dassert_lt(1, len(year_prices), "No prices for year '%s'", year)
    returns = np.log(year_prices).diff().iloc[1:]
    hdbg.dassert(returns.notna().all().all(), "Returns have gaps")
    return returns


def compute_correlation(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Pearson correlation matrix of the returns.

    :param returns: log returns, one column per ticker
    :return: square correlation matrix indexed and labeled by ticker
    """
    corr = returns.corr(method="pearson")
    hdbg.dassert_eq(corr.shape, (returns.shape[1], returns.shape[1]))
    return corr


def get_pair_correlations(corr: pd.DataFrame) -> pd.Series:
    """
    List the correlation of every distinct pair of tickers once.

    :param corr: square correlation matrix indexed and labeled by ticker
    :return: one value per unordered pair, without the diagonal
        - E.g., for the tickers `A`, `B`, `C`: the pairs (`A`, `B`),
          (`A`, `C`), (`B`, `C`), in this order
    """
    rows, cols = np.triu_indices(len(corr), k=1)
    values = pd.Series(corr.to_numpy()[rows, cols], name="correlation")
    return values


# #############################################################################
# Graph.
# #############################################################################


def build_correlation_graph(
    corr: pd.DataFrame, sectors: pd.Series, top_fraction: float
) -> nx.Graph:
    """
    Link the most correlated pairs of tickers in an undirected graph.

    Every ticker is a node with its GICS sector as the `sector` attribute,
    including tickers that end up with no edge. All unordered pairs are ranked
    by correlation, highest first; ties are broken by the first ticker name,
    then the second, both in alphabetical order, so the ranking is
    deterministic. The top `top_fraction` of the pairs become edges, which
    fixes the number of edges exactly. Each edge stores its correlation as
    `weight`, and the correlation of the last linked pair is stored as
    `graph.graph["threshold"]`.

    :param corr: square correlation matrix indexed and labeled by ticker
    :param sectors: GICS sector of each ticker, indexed by ticker
    :param top_fraction: share of all pairs that become edges, in (0, 1]
    :return: the correlation graph
    """
    hdbg.dassert_lt(0, top_fraction)
    hdbg.dassert_lte(top_fraction, 1)
    tickers = sorted(corr.columns)
    hdbg.dassert_is_subset(tickers, sectors.index)
    # List each unordered pair once, with the tickers in alphabetical order.
    rows, cols = np.triu_indices(len(tickers), k=1)
    pairs = pd.DataFrame(
        {
            "ticker_1": [tickers[i] for i in rows],
            "ticker_2": [tickers[j] for j in cols],
        }
    )
    values = corr.loc[tickers, tickers].to_numpy()
    pairs["correlation"] = values[rows, cols]
    # Rank by correlation, then by ticker names to break ties.
    pairs = pairs.sort_values(
        ["correlation", "ticker_1", "ticker_2"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    # Cutting by rank, not by a fixed correlation, sets the number of edges.
    num_edges = round(top_fraction * len(pairs))
    edges = pairs.iloc[:num_edges]
    # Build the graph.
    graph = nx.Graph()
    for ticker in tickers:
        graph.add_node(ticker, sector=sectors[ticker])
    for ticker_1, ticker_2, correlation in edges.itertuples(index=False):
        graph.add_edge(ticker_1, ticker_2, weight=correlation)
    graph.graph["threshold"] = float(edges["correlation"].iloc[-1])
    _LOG.debug(
        "num_pairs=%s num_edges=%s threshold=%s",
        len(pairs),
        num_edges,
        graph.graph["threshold"],
    )
    return graph


def compute_graph_stats(graph: nx.Graph) -> pd.DataFrame:
    """
    Summarize the size, density, and degree distribution of a graph.

    :param graph: correlation graph from `build_correlation_graph()`
    :return: one row per statistic, with a single `value` column
    """
    degrees = pd.Series(dict(graph.degree()))
    components = list(nx.connected_components(graph))
    # The keys become the rows of the table, in this order.
    stats = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "density": round(nx.density(graph), 4),
        "correlation threshold": round(graph.graph["threshold"], 4),
        "min degree": int(degrees.min()),
        "median degree": float(degrees.median()),
        "mean degree": round(float(degrees.mean()), 2),
        "max degree": int(degrees.max()),
        "isolated nodes": nx.number_of_isolates(graph),
        "connected components": len(components),
        "largest component": max(len(component) for component in components),
    }
    stats_df = pd.DataFrame({"value": pd.Series(stats, dtype=object)})
    return stats_df


def compute_linked_share_by_sector(graph: nx.Graph) -> pd.DataFrame:
    """
    Compare how often pairs within one sector and across sectors are linked.

    :param graph: graph whose nodes carry a `sector` attribute
    :return: one row for pairs of different sectors (`same_sector` False) and
        one for pairs of the same sector (True), with the number of `pairs`,
        the number `linked`, and the `linked_share`
    """
    sectors = nx.get_node_attributes(graph, "sector")
    # All pairs are listed, not only the edges, to get the share that is linked.
    pairs = pd.DataFrame(
        [
            (sectors[u] == sectors[v], graph.has_edge(u, v))
            for u, v in itertools.combinations(graph.nodes, 2)
        ],
        columns=["same_sector", "linked"],
    )
    # The mean of a boolean column is the share of linked pairs.
    shares = pairs.groupby("same_sector")["linked"].agg(["size", "sum", "mean"])
    shares.columns = ["pairs", "linked", "linked_share"]
    return shares


# #############################################################################
# Link prediction.
# #############################################################################


def get_candidate_pairs(graph: nx.Graph) -> List[Tuple[str, str]]:
    """
    List every pair of nodes that is not linked, once, in a fixed order.

    :param graph: graph whose missing links are the candidates
    :return: unlinked pairs, each written with its nodes in sorted order, and
        the list sorted
    """
    pairs = sorted(tuple(sorted(pair)) for pair in nx.non_edges(graph))
    return pairs


def compute_link_scores(
    graph: nx.Graph, pairs: List[Tuple[str, str]]
) -> pd.DataFrame:
    """
    Score candidate pairs with three neighborhood-based link predictors.

    The scores use only the structure of `graph`, not its edge weights:
    - `jaccard`: shared neighbors divided by the union of the neighbors
    - `adamic_adar`: shared neighbors, each weighted by $1 / \\log(degree)$, so
      a shared neighbor with few links counts more
    - `preferential_attachment`: product of the two degrees

    :param graph: graph the scores are computed on
    :param pairs: pairs to score, e.g., from `get_candidate_pairs()`
    :return: one row per pair with `ticker_1`, `ticker_2`, and one column per
        score, in the order of `pairs`
    """
    scores = pd.DataFrame(pairs, columns=["ticker_1", "ticker_2"])
    for name, func in [
        ("jaccard", nx.jaccard_coefficient),
        ("adamic_adar", nx.adamic_adar_index),
        ("preferential_attachment", nx.preferential_attachment),
    ]:
        # Each predictor returns a lazy iterator of `(u, v, score)` triples in
        # the order of `pairs`.
        scores[name] = [score for _, _, score in func(graph, pairs)]
    return scores


# #############################################################################
# Communities.
# #############################################################################


def detect_communities(graph: nx.Graph, seed: int) -> List[Set[str]]:
    """
    Partition the nodes with the Louvain method, ignoring edge weights.

    Louvain is randomized, so a fixed `seed` makes the partition reproducible.
    Edge weights are ignored so that the communities, like the link scores,
    depend only on which pairs are linked. Isolated nodes form communities of
    their own.

    :param graph: graph to partition
    :param seed: seed of the Louvain method
    :return: communities ordered by size, largest first, then by their
        alphabetically first node
    """
    communities = nx.community.louvain_communities(
        graph, weight=None, seed=seed
    )
    communities = sorted(communities, key=lambda c: (-len(c), min(c)))
    return communities


def _get_community_labels(communities: List[Set[str]]) -> Dict[str, int]:
    """
    Map each node to the index of its community.

    :param communities: partition of the nodes
    :return: community index of each node
        - E.g., `[{"A", "B"}, {"C"}]` gives `{"A": 0, "B": 0, "C": 1}`
    """
    labels = {
        node: idx
        for idx, community in enumerate(communities)
        for node in community
    }
    return labels


def compute_nmi(communities: List[Set[str]], sectors: pd.Series) -> float:
    """
    Compare a partition with the GICS sectors by normalized mutual information.

    NMI is 1 when the communities match the sectors exactly, up to renaming,
    and close to 0 when knowing one says nothing about the other.

    :param communities: partition of the nodes, e.g., from
        `detect_communities()`
    :param sectors: GICS sector of each node, indexed by node
    :return: normalized mutual information between the two labelings
    """
    labels = _get_community_labels(communities)
    # NMI compares two label lists position by position, so both use one order.
    nodes = sorted(labels)
    hdbg.dassert_is_subset(nodes, sectors.index)
    nmi = sklearn.metrics.normalized_mutual_info_score(
        [sectors[node] for node in nodes], [labels[node] for node in nodes]
    )
    return float(nmi)


def add_same_community_flag(
    scores: pd.DataFrame, communities: List[Set[str]]
) -> pd.DataFrame:
    """
    Add a `same_community` score: 1 if both tickers share a community, else 0.

    :param scores: one row per pair with `ticker_1` and `ticker_2`
    :param communities: partition of the nodes, e.g., from
        `detect_communities()`
    :return: a copy of `scores` with the extra `same_community` column
    """
    labels = _get_community_labels(communities)
    hdbg.dassert_is_subset(
        set(scores["ticker_1"]) | set(scores["ticker_2"]), labels
    )
    scores = scores.copy()
    scores["same_community"] = (
        scores["ticker_1"].map(labels) == scores["ticker_2"].map(labels)
    ).astype(int)
    return scores


# #############################################################################
# Labels and evaluation.
# #############################################################################


def add_new_link_labels(
    scores: pd.DataFrame, next_graph: nx.Graph
) -> pd.DataFrame:
    """
    Label each candidate pair by whether the next year's graph links it.

    The candidates have no edge in the current year, so a label of 1 means that
    the pair gained a link.

    :param scores: one row per candidate pair with `ticker_1` and `ticker_2`
    :param next_graph: graph of the following year, on the same tickers
    :return: a copy of `scores` with the extra `new_link` column, 1 or 0
    """
    hdbg.dassert_is_subset(
        set(scores["ticker_1"]) | set(scores["ticker_2"]), set(next_graph.nodes)
    )
    scores = scores.copy()
    scores["new_link"] = [
        int(next_graph.has_edge(ticker_1, ticker_2))
        for ticker_1, ticker_2 in zip(scores["ticker_1"], scores["ticker_2"])
    ]
    return scores


def add_baseline_scores(
    scores: pd.DataFrame, sectors: pd.Series, corr: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """
    Add the three baselines that the link scores are compared with.

    - `random`: uniform random number, a score with no information
    - `same_sector`: 1 if both tickers are in the same GICS sector, else 0
    - `correlation`: correlation of the pair in the current year

    :param scores: one row per candidate pair with `ticker_1` and `ticker_2`
    :param sectors: GICS sector of each ticker, indexed by ticker
    :param corr: correlation matrix of the current year
    :param seed: seed of the random score
    :return: a copy of `scores` with the three extra columns
    """
    hdbg.dassert_is_subset(
        set(scores["ticker_1"]) | set(scores["ticker_2"]), set(sectors.index)
    )
    scores = scores.copy()
    scores["random"] = np.random.default_rng(seed).random(len(scores))
    scores["same_sector"] = (
        scores["ticker_1"].map(sectors) == scores["ticker_2"].map(sectors)
    ).astype(int)
    scores["correlation"] = [
        corr.at[ticker_1, ticker_2]
        for ticker_1, ticker_2 in zip(scores["ticker_1"], scores["ticker_2"])
    ]
    return scores


def evaluate_scores(
    scores: pd.DataFrame, score_names: List[str]
) -> pd.DataFrame:
    """
    Measure how well each score ranks the new links above the other pairs.

    - `roc_auc`: probability that a random new link scores higher than a random
      pair that stays unlinked; 0.5 is chance
    - `average_precision`: precision at the rank of each new link, averaged over
      the new links; chance is the share of new links among the candidates

    :param scores: one row per candidate pair, with the `new_link` label and the
        score columns
    :param score_names: columns of `scores` to evaluate
    :return: one row per score with both metrics, best average precision first
    """
    hdbg.dassert_is_subset(["new_link"] + score_names, scores.columns)
    labels = scores["new_link"]
    hdbg.dassert_eq(labels.nunique(), 2, "Both labels are needed to evaluate")
    # Both metrics use only the order of the scores, so scales do not matter.
    metrics = {
        name: {
            "roc_auc": sklearn.metrics.roc_auc_score(labels, scores[name]),
            "average_precision": sklearn.metrics.average_precision_score(
                labels, scores[name]
            ),
        }
        for name in score_names
    }
    results = pd.DataFrame.from_dict(metrics, orient="index")
    results = results.sort_values("average_precision", ascending=False)
    return results


def get_top_predictions(
    scores: pd.DataFrame, score_name: str, top_k: int
) -> pd.DataFrame:
    """
    Take the candidate pairs that a score ranks highest.

    Ties are broken by ticker name, so the selection is the same on every run.

    :param scores: one row per candidate pair with `ticker_1` and `ticker_2`
    :param score_name: column to rank by, highest first
    :param top_k: number of pairs to take
    :return: the `top_k` rows of `scores`, best first
    """
    hdbg.dassert_in(score_name, scores.columns)
    ranked = scores.sort_values(
        [score_name, "ticker_1", "ticker_2"], ascending=[False, True, True]
    )
    return ranked.head(top_k)


# #############################################################################
# Library comparison.
# #############################################################################


def measure_betweenness(
    graph: nx.Graph, library: str, num_threads: int, num_runs: int
) -> Dict[str, Any]:
    """
    Measure betweenness centrality in one library, in a process of its own.

    The scores are exact, unweighted, and not normalized: the score of a node is
    the sum, over the unordered pairs of other nodes, of the share of their
    shortest paths that pass through the node.

    :param graph: graph to measure; edge attributes are ignored
    :param library: `networkx`, `igraph`, or `networkit`
    :param num_threads: threads NetworKit may use; the others use one
    :param num_runs: number of times the algorithm runs
    :return: output of `benchmark_worker.py`
        - `version`: version of the library
        - `times_s`: seconds of each run of the algorithm, without the import
          of the library and the construction of the graph
        - `baseline_mb`: memory of the process after the library is imported
          and the graph is built, just before the first run
        - `peak_mb`: highest memory of the process during the runs, which
          includes the baseline
        - `scores`: score of each node, in the order of `graph.nodes`
    """
    script = hgit.find_file_in_git_tree("benchmark_worker.py")
    # igraph and NetworKit number the nodes from 0.
    graph = nx.convert_node_labels_to_integers(graph)
    # The node count comes first, since the edges alone miss isolated nodes.
    lines = [str(graph.number_of_nodes())]
    lines += [f"{node_1} {node_2}" for node_1, node_2 in graph.edges]
    # The graph goes to the worker, and the result comes back, through files.
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_file = os.path.join(tmp_dir, "tmp.benchmark_worker.graph.txt")
        out_file = os.path.join(tmp_dir, "tmp.benchmark_worker.result.json")
        hio.to_file(in_file, "\n".join(lines))
        cmd = [
            sys.executable,
            script,
            f"--library {library}",
            f"--num_threads {num_threads}",
            f"--num_runs {num_runs}",
            f"--in_file {in_file}",
            f"--out_file {out_file}",
        ]
        hsystem.system(" ".join(cmd))
        result = hio.from_json(out_file)
    return result


def compare_libraries(
    graph: nx.Graph, graph_name: str, *, num_runs: int = 3
) -> pd.DataFrame:
    """
    Measure betweenness centrality on one graph in the three libraries.

    NetworKit is measured twice, with one thread and with one thread per logical
    core of the machine.
    The function fails if the libraries do not return the same scores.

    :param graph: graph to measure
    :param graph_name: name of the graph in the table
    :param num_runs: number of times the algorithm runs in each process
    :return: one row per library and number of threads
        - `graph`, `nodes`, `edges`: the graph that was measured
        - `library`, `version`, `num_threads`: what measured it
        - `num_cores`: logical cores of the machine
        - `time_s`: median seconds of the runs
        - `baseline_mb` and `peak_mb`: see `measure_betweenness()`
    """
    num_cores = os.cpu_count()
    # NetworKit runs twice: one thread is the like-for-like comparison, and all
    # cores is what it is built for.
    settings = [
        ("networkx", 1, "NetworkX"),
        ("igraph", 1, "igraph"),
        ("networkit", 1, "NetworKit (1 thread)"),
        ("networkit", num_cores, f"NetworKit ({num_cores} threads)"),
    ]
    rows = []
    expected_scores: List[float] = []
    for library, num_threads, label in settings:
        result = measure_betweenness(graph, library, num_threads, num_runs)
        # The first library sets the scores that the others have to match.
        expected_scores = expected_scores or result["scores"]
        hdbg.dassert(
            np.allclose(result["scores"], expected_scores, rtol=1e-9),
            "The scores of '%s' differ from the scores of NetworkX",
            label,
        )
        rows.append(
            {
                "graph": graph_name,
                "nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
                "library": label,
                "version": result["version"],
                "num_threads": num_threads,
                "num_cores": num_cores,
                "time_s": round(float(np.median(result["times_s"])), 5),
                "baseline_mb": round(result["baseline_mb"], 1),
                "peak_mb": round(result["peak_mb"], 1),
            }
        )
    return pd.DataFrame(rows)


def run_benchmark(data_dir: str) -> None:
    """
    Compare the libraries on the 2024 stock graph and three larger graphs.

    The larger graphs are Barabasi-Albert graphs in which every new node links
    to 5 others, so their mean degree is about 10, as in the stock graph. The
    results are written to 'benchmarks/centrality.csv' in `data_dir`.

    :param data_dir: directory written by `download_data.py`
    """
    sectors = load_constituents(data_dir).set_index("Symbol")["GICS Sector"]
    corr = compute_correlation(compute_log_returns(load_prices(data_dir), 2024))
    graphs = {"Stock graph, 2024": build_correlation_graph(corr, sectors, 0.1)}
    # Larger graphs show how the run time grows with the size.
    for num_nodes in [1000, 2000, 5000]:
        graphs[f"Synthetic, {num_nodes:,} nodes"] = nx.barabasi_albert_graph(
            num_nodes, 5, seed=42
        )
    results = pd.concat(
        [
            compare_libraries(graph, name)
            for name, graph in tqdm.tqdm(graphs.items())
        ]
    )
    out_dir = os.path.join(data_dir, "benchmarks")
    hio.create_dir(out_dir, incremental=True)
    results.to_csv(os.path.join(out_dir, "centrality.csv"), index=False)


def load_benchmark(data_dir: str) -> pd.DataFrame:
    """
    Load the cached results of `run_benchmark()`.

    :param data_dir: directory passed to `run_benchmark()`
    :return: one row per graph, library, and number of threads
    """
    file_name = os.path.join(data_dir, "benchmarks", "centrality.csv")
    hdbg.dassert_file_exists(file_name)
    return pd.read_csv(file_name)


# #############################################################################
# Plots.
# #############################################################################


def plot_degree_histogram(
    graph: nx.Graph,
    *,
    figsize: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Plot the number of nodes for each degree value.

    The mean and median degree are drawn as vertical lines and the highest
    degree nodes are named in the title.

    :param graph: correlation graph from `build_correlation_graph()`
    :param figsize: figure size, by default the notebook's
    """
    if figsize is None:
        figsize = plt.rcParams["figure.figsize"]
    degrees = pd.Series(dict(graph.degree()), name="degree")
    _, ax = plt.subplots(figsize=figsize)
    sns.histplot(x=degrees, discrete=True, ax=ax)
    # A gap between the mean and the median shows that hubs skew the degrees.
    ax.axvline(
        degrees.mean(),
        color="black",
        linestyle="--",
        label=f"mean {degrees.mean():.1f}",
    )
    ax.axvline(
        degrees.median(),
        color="gray",
        linestyle=":",
        label=f"median {degrees.median():.0f}",
    )
    # Name the hubs, ordered by degree and then by ticker.
    hubs = degrees.sort_index().sort_values(ascending=False, kind="mergesort")
    hub_text = ", ".join(f"{t} ({d})" for t, d in hubs.iloc[:3].items())
    ax.set_title(
        f"Degree distribution: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges\nHighest degree: {hub_text}"
    )
    ax.set_xlabel("Degree")
    ax.set_ylabel("Number of nodes")
    ax.legend()
    plt.show()


def plot_graph(
    graph: nx.Graph,
    *,
    figsize: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Draw a graph with nodes colored by sector and sized by degree.

    Edge width grows with the `weight` attribute when edges have one. The
    layout uses a fixed seed, so the drawing is the same on every run.

    :param graph: graph whose nodes carry a `sector` attribute
    :param figsize: figure size, by default the notebook's
    """
    if figsize is None:
        figsize = plt.rcParams["figure.figsize"]
    _, ax = plt.subplots(figsize=figsize)
    pos = nx.spring_layout(graph, seed=0)
    # One color per sector, assigned in alphabetical order of the sectors.
    sectors = nx.get_node_attributes(graph, "sector")
    sector_names = sorted(set(sectors.values()))
    colors = sns.color_palette(n_colors=len(sector_names))
    palette = dict(zip(sector_names, colors))
    node_colors = [palette[sectors[node]] for node in graph.nodes]
    # Size nodes by degree, with a minimum so that isolated nodes stay visible.
    node_sizes = [300 + 300 * degree for _, degree in graph.degree()]
    # Stronger correlations are drawn as thicker edges.
    edge_widths = [
        1 + 4 * weight
        for _, _, weight in graph.edges(data="weight", default=0)
    ]
    nx.draw_networkx(
        graph,
        pos=pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        width=edge_widths,
        edge_color="gray",
    )
    # Add a legend entry per sector.
    for name in sector_names:
        ax.scatter([], [], color=palette[name], label=name)
    ax.legend(loc="best")
    ax.set_title(
        f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges; "
        "color: sector, size: degree, width: weight"
    )
    ax.set_axis_off()
    plt.show()


def plot_predicted_links(
    graph: nx.Graph,
    links: List[Tuple[str, str]],
    *,
    figsize: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Draw a graph by sector and degree, with extra pairs highlighted.

    The edges of the graph are thin and gray. The pairs in `links`, e.g., the
    correctly predicted new links, are drawn in black and their tickers are
    named. The layout uses a fixed seed and the edges of `graph` only.

    :param graph: graph whose nodes carry a `sector` attribute
    :param links: pairs of nodes to highlight
    :param figsize: figure size, by default the notebook's
    """
    if figsize is None:
        figsize = plt.rcParams["figure.figsize"]
    _, ax = plt.subplots(figsize=figsize)
    # A larger `k` than the default spreads the dense center of the graph.
    pos = nx.spring_layout(graph, k=0.5, seed=0)
    sectors = nx.get_node_attributes(graph, "sector")
    sector_names = sorted(set(sectors.values()))
    # There are 11 GICS sectors and the default palette has only 10 colors.
    colors = sns.color_palette("tab20", n_colors=len(sector_names))
    palette = dict(zip(sector_names, colors))
    # Draw the edges first, so that the nodes cover their ends.
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="lightgray")
    nx.draw_networkx_edges(
        graph, pos, ax=ax, edgelist=links, edge_color="black", width=1.5
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_color=[palette[sectors[node]] for node in graph.nodes],
        node_size=[40 + 15 * degree for _, degree in graph.degree()],
    )
    # Name only the tickers of the highlighted pairs, to keep the plot legible.
    named = {node: node for link in links for node in link}
    nx.draw_networkx_labels(graph, pos, labels=named, ax=ax, font_size=9)
    # Add a legend entry per sector and one for the highlighted pairs.
    for name in sector_names:
        ax.scatter([], [], color=palette[name], label=name)
    ax.plot([], [], color="black", label="Correctly predicted new link")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title(
        f"{graph.number_of_nodes()} tickers, {graph.number_of_edges()} edges "
        f"(gray), {len(links)} correctly predicted new links (black)"
    )
    ax.set_axis_off()
    plt.show()


def plot_benchmark(
    results: pd.DataFrame,
    *,
    figsize: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Plot the run time and the memory of each library against the graph size.

    Each library has one color. NetworKit has two lines, dashed for one thread.
    In the memory plot, the line is the peak and the band below it goes down to
    the baseline, so the height of the band is what the algorithm adds.

    :param results: output of `load_benchmark()` or `compare_libraries()`
    :param figsize: figure size, by default the notebook's
    """
    if figsize is None:
        figsize = plt.rcParams["figure.figsize"]
    _, (ax_time, ax_memory) = plt.subplots(1, 2, figsize=figsize)
    names = ["NetworkX", "igraph", "NetworKit"]
    palette = dict(zip(names, sns.color_palette("colorblind")))
    for label, rows in results.groupby("library", sort=False):
        name = label.split(" (")[0]
        # Both NetworKit lines share a color; the dashed one is one thread.
        style = {
            "color": palette[name],
            "linestyle": "--" if label == "NetworKit (1 thread)" else "-",
            "linewidth": 2,
            "marker": "o",
            "markersize": 8,
            "label": label,
        }
        ax_time.plot(rows["nodes"], rows["time_s"], **style)
        ax_memory.plot(rows["nodes"], rows["peak_mb"], **style)
        ax_memory.fill_between(
            rows["nodes"],
            rows["baseline_mb"],
            rows["peak_mb"],
            color=palette[name],
            alpha=0.3,
            linewidth=0,
        )
    ax_time.set_yscale("log")
    ax_time.yaxis.set_major_formatter("{x:g}")
    ax_time.set_ylabel("Median run time (s, log scale)")
    ax_time.set_title("Run time of betweenness centrality")
    ax_memory.set_ylim(bottom=0)
    ax_memory.set_ylabel("Memory of the process (MB)")
    ax_memory.set_title("Peak memory; band: added to the baseline by the run")
    # Label each measured graph size instead of the powers of 10.
    for ax in (ax_time, ax_memory):
        ax.set_xscale("log")
        ax.set_xticks(sorted(results["nodes"].unique()))
        ax.xaxis.set_major_formatter("{x:,.0f}")
        ax.minorticks_off()
        ax.set_xlabel("Nodes (log scale)")
    ax_time.legend()
    plt.tight_layout()
    plt.show()
