#!/usr/bin/env python

"""
Measure the run time and memory of betweenness centrality in one library.

`networkx_utils.measure_betweenness()` runs this script once per library and
graph, so every measurement has a process of its own. The script imports only the
standard library and the graph library it measures. Importing `helpers` or
`networkx_utils` here would also load pandas, Matplotlib, and scikit-learn, and
their memory would be counted in every reading.

The memory readings come from `/proc`, so the script runs only on Linux.

# Usage Example

- Measure igraph on a graph stored as an edge list:
> benchmark_worker.py --library igraph --num_threads 1 --num_runs 3 \
    --in_file graph.txt --out_file result.json

Import as:

import class_project.data605.Fall2026.projects.UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network.benchmark_worker as benwork
"""

import argparse
import json
import time
from typing import Callable, Iterator, List, Tuple

# What each `_prepare_*()` function returns: a function that computes the raw
# betweenness of every node, the value of one shortest path in those raw scores,
# and the version of the library.
_Prepared = Tuple[Callable[[], List[float]], float, str]


# #############################################################################
# Input and memory.
# #############################################################################


def _read_num_nodes(in_file: str) -> int:
    """
    Read the number of nodes from the first line of an edge list.

    The edges alone would miss the isolated nodes.

    :param in_file: edge list written by `networkx_utils.measure_betweenness()`
    :return: number of nodes
    """
    with open(in_file, encoding="utf-8") as file:
        return int(file.readline())


def _read_edges(in_file: str) -> Iterator[Tuple[int, int]]:
    """
    Read the edges one at a time.

    The edges are not collected in a list, since the list would stay in the
    memory of the process and be counted in the baseline.

    :param in_file: edge list, one `node_1 node_2` pair per line after the first
    :return: pairs of node numbers
    """
    with open(in_file, encoding="utf-8") as file:
        file.readline()
        for line in file:
            node_1, node_2 = line.split()
            yield int(node_1), int(node_2)


def _get_memory_mb(field: str) -> float:
    """
    Read a memory counter of this process.

    `resource.getrusage()` is not used for the peak, since its `ru_maxrss` cannot
    be reset before the algorithm starts, and on Linux it can also start from the
    peak of the process that launched this one.

    :param field: `VmRSS` for the memory in use now, `VmHWM` for its highest
        value since the last reset
    :return: value in MB, where 1 MB is 1024 kB
    """
    with open("/proc/self/status", encoding="utf-8") as file:
        for line in file:
            if line.startswith(f"{field}:"):
                return int(line.split()[1]) / 1024
    raise ValueError(f"Field '{field}' not found in '/proc/self/status'")


def _reset_peak_memory() -> None:
    """
    Reset `VmHWM` to the memory in use now.
    """
    # 5 is the code that resets the peak; see `man proc_pid_clear_refs`.
    with open("/proc/self/clear_refs", "w", encoding="utf-8") as file:
        file.write("5")


# #############################################################################
# Libraries.
# #############################################################################


def _prepare_networkx(in_file: str) -> _Prepared:
    """
    Build the graph in NetworkX.

    :param in_file: edge list
    :return: see `_Prepared`
    """
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(_read_num_nodes(in_file)))
    graph.add_edges_from(_read_edges(in_file))

    def _run() -> List[float]:
        # The nodes were added in order, so the values are in node order.
        return list(nx.betweenness_centrality(graph, normalized=False).values())

    return _run, 1.0, nx.__version__


def _prepare_igraph(in_file: str) -> _Prepared:
    """
    Build the graph in igraph.

    :param in_file: edge list
    :return: see `_Prepared`
    """
    import igraph as ig

    graph = ig.Graph(n=_read_num_nodes(in_file), edges=_read_edges(in_file))
    return graph.betweenness, 1.0, ig.__version__


def _prepare_networkit(in_file: str, num_threads: int) -> _Prepared:
    """
    Build the graph in NetworKit.

    :param in_file: edge list
    :param num_threads: number of threads NetworKit may use
    :return: see `_Prepared`
    """
    import networkit as nk

    nk.setNumberOfThreads(num_threads)
    graph = nk.Graph(_read_num_nodes(in_file))
    for node_1, node_2 in _read_edges(in_file):
        graph.addEdge(node_1, node_2)

    def _run() -> List[float]:
        return nk.centrality.Betweenness(graph, normalized=False).run().scores()

    # NetworKit counts every path of an undirected graph in both directions.
    return _run, 2.0, nk.__version__


# #############################################################################
# Script.
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    """
    Build the parser of the command line.

    :return: parser
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--library",
        required=True,
        choices=["networkx", "igraph", "networkit"],
        help="Library to measure",
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=1,
        help="Threads NetworKit may use; the other libraries use one",
    )
    parser.add_argument(
        "--num_runs",
        type=int,
        default=3,
        help="Number of times the algorithm runs",
    )
    parser.add_argument(
        "--in_file", required=True, help="Edge list, number of nodes first"
    )
    parser.add_argument(
        "--out_file", required=True, help="JSON file with the measurements"
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    """
    Measure one library on one graph and write the result.

    :param parser: parser of the command line
    """
    args = parser.parse_args()
    if args.library == "networkx":
        run, scale, version = _prepare_networkx(args.in_file)
    elif args.library == "igraph":
        run, scale, version = _prepare_igraph(args.in_file)
    else:
        run, scale, version = _prepare_networkit(args.in_file, args.num_threads)
    # The library is imported and the graph is built: this is the baseline.
    baseline_mb = _get_memory_mb("VmRSS")
    _reset_peak_memory()
    times_s = []
    for _ in range(args.num_runs):
        # Release the previous scores, so that they do not add to the peak.
        scores: List[float] = []
        start = time.perf_counter()
        scores = run()
        times_s.append(time.perf_counter() - start)
    peak_mb = _get_memory_mb("VmHWM")
    result = {
        "version": version,
        "times_s": times_s,
        "baseline_mb": baseline_mb,
        "peak_mb": peak_mb,
        # On this scale the three libraries return the same scores.
        "scores": [score / scale for score in scores],
    }
    with open(args.out_file, "w", encoding="utf-8") as file:
        json.dump(result, file)


if __name__ == "__main__":
    _main(_parse())
