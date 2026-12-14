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
# # NetworkX API Overview
#
# - This notebook explores the NetworkX library on a toy graph of five stocks in
#   three sectors, linked by the correlation of their returns
# - The pedagogical arc:
#   - Primitives: `Graph`, attributes, views, and `DiGraph`
#   - Algorithms: shortest paths, centrality, communities, and link prediction
#   - Drawing a graph with Matplotlib
#   - The patterns shared by the whole API
#   - Time and memory of one algorithm in NetworkX, igraph, and NetworKit

# %%
# !pip install -q networkx==3.7 scipy==1.18.1 scikit-learn==1.9.1 igraph==1.0.0 networkit==11.3

import igraph as ig
import networkit as nk
import networkx as nx
import scipy
import sklearn

print("networkx version: ", nx.__version__)
print("scipy version: ", scipy.__version__)
print("scikit-learn version: ", sklearn.__version__)
print("igraph version: ", ig.__version__)
print("networkit version: ", nk.__version__)

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import pandas as pd

# %%
import helpers.hintrospection as hintros
import helpers.hnotebook as hnotebook

import networkx_utils as utils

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
# # Part 1: Library Overview

# %% [markdown]
# ## Library Overview
#
# - **What problem it solves**:
#   - Storing a network of objects and their relationships in plain Python
#   - Running graph algorithms on it without writing them by hand
# - **Key abstraction**: a graph is a dictionary of dictionaries
#   - Each node maps to its neighbors
#   - Each neighbor maps to the attributes of the edge between them
# - **Mental model**:
#
# | Object | Description | Comments |
# |--------|-------------|----------|
# | `nx.Graph()` | Undirected graph | Nodes are any hashable object except `None` |
# | `G.add_edge(u, v, weight=w)` | Add an edge and its attributes | Adds missing nodes |
# | `G.nodes[n]`, `G.edges[u, v]` | Attribute dictionaries | Plain `dict`, read and write |
# | `G.adj`, `G.degree` | Views of the graph | Live: they follow later changes |
# | `nx.DiGraph()` | Directed graph | `u -> v` differs from `v -> u` |
# | `nx.<algorithm>(G, ...)` | Algorithms as module functions | Return a `dict`, list, or iterator |
# | `nx.draw_networkx(G, pos)` | Drawing with Matplotlib | Positions come from a layout |
#
# - **Key classes**:
#   - `Graph`: undirected graph, at most one edge per pair
#   - `DiGraph`: directed graph

# %% [markdown]
# ## How the Pieces Fit Together
#
# - Build a `Graph` with `add_node()` and `add_edge()`
#   - Attach attributes, e.g., `sector` on nodes and `weight` on edges
# - Read it through views, e.g., `G.nodes`, `G.edges`, `G.degree`
# - Pass it to an algorithm, e.g., `nx.shortest_path(G, u, v)`
#   - Get back a `dict`, a list, or a lazy iterator
# - Draw it with a layout and `nx.draw_networkx()`

# %% [markdown]
# # Part 2: Primitives

# %% [markdown]
# ## Cell 2.1: `Graph`
#
# - A `Graph` starts empty
# - `add_edge()` creates any node it does not know yet
# - The toy graph has five stocks `A` to `E`

# %%
# Build the smallest graph: two linked nodes.
G = nx.Graph()
G.add_edge("A", "B")

print("type(G)=", type(G))
print("G=", G)
# Outcome: a `Graph` with 2 nodes and 1 edge; `add_edge()` added both nodes.

# %%
# Add the remaining stocks and links; an isolated node needs `add_node()`.
G.add_edges_from([("B", "C"), ("A", "C"), ("C", "D"), ("D", "E")])
G.add_node("F")

print("G.nodes=", list(G.nodes))
print("G.edges=", list(G.edges))
# Outcome: 6 nodes and 5 edges; `F` has no edge.

# %%
# Remove a node, which also removes its edges.
G.remove_node("F")

print("G=", G)
# Outcome: back to 5 nodes and 5 edges.

# %%
# Look up the signature and summary of each graph method used in this notebook.
used_methods = [
    "add_node",
    "add_edge",
    "add_edges_from",
    "remove_node",
    "remove_edge",
    "remove_edges_from",
    "has_edge",
    "to_undirected",
]
listing = hintros.get_public_methods_as_str(nx.Graph, use_markdown=True)
# The listing has one line per method, starting with its name.
prefixes = tuple(f"- `{name}(" for name in used_methods)
for line in listing.splitlines():
    if line.startswith(prefixes):
        print(line)
# Outcome: one line for each of the 8 methods; `nx.Graph` has many more.

# %% [markdown]
# ## Cell 2.2: Node and Edge Attributes
#
# - Attributes are plain dictionaries attached to nodes, edges, and the graph
# - Here:
#   - The GICS `sector` of each stock
#   - The return `weight` of each link, i.e., the correlation of the two stocks

# %%
# Attach a sector to each node.
sectors = {
    "A": "Technology",
    "B": "Technology",
    "C": "Energy",
    "D": "Energy",
    "E": "Utilities",
}
nx.set_node_attributes(G, sectors, "sector")

print("G.nodes['A']=", G.nodes["A"])
# Outcome: `{'sector': 'Technology'}`, an ordinary `dict`.

# %%
# Attach the correlation of each pair as the edge `weight`.
correlations = {
    ("A", "B"): 0.9,
    ("B", "C"): 0.7,
    ("A", "C"): 0.2,
    ("C", "D"): 0.6,
    ("D", "E"): 0.4,
}
nx.set_edge_attributes(G, correlations, "weight")

print("G.edges['A', 'B']=", G.edges["A", "B"])
print("G.edges['B', 'A']=", G.edges["B", "A"])
# Outcome: the same `dict` both ways, since the graph is undirected.

# %%
# Read one attribute for every node at once.
print(
    "nx.get_node_attributes(G, 'sector')=",
    nx.get_node_attributes(G, "sector"),
)
# Outcome: a `dict` from node to sector.

# %% [markdown]
# ## Cell 2.3: Views
#
# - `G.nodes`, `G.edges`, `G.adj`, and `G.degree` are views, not copies
# - A view reflects the graph at the moment it is read

# %%
# Read the neighbors of `C` with their edge attributes.
print("G.adj['C']=", G.adj["C"])
# Outcome: the neighbors of `C`, each mapped to its edge attributes.

# %%
# Keep a degree view, change the graph, and read the view again.
degree_view = G.degree
print("before:", dict(degree_view))
G.add_edge("B", "E", weight=0.1)
print("after: ", dict(degree_view))
G.remove_edge("B", "E")
# Outcome: the same view shows the new degrees of `B` and `E`: views are live.

# %% [markdown]
# ## Cell 2.4: `DiGraph`
#
# - A `DiGraph` stores directed edges
#   - `u -> v` and `v -> u` are two edges
# - Degree splits into `in_degree` and `out_degree`

# %%
# Build a directed graph from the same edge list.
D = nx.DiGraph(G)

print("D=", D)
print("D.has_edge('A', 'B')=", D.has_edge("A", "B"))
print("D.has_edge('B', 'A')=", D.has_edge("B", "A"))
# Outcome: 10 edges, one in each direction for every undirected edge.

# %%
# Keep one direction of each edge and read the two degrees.
D.remove_edges_from([("B", "A"), ("C", "B"), ("C", "A"), ("D", "C"), ("E", "D")])

print("in_degree=", dict(D.in_degree))
print("out_degree=", dict(D.out_degree))
# Outcome: `A` only sends and `E` only receives.

# %%
# Convert back to an undirected graph.
print("D.to_undirected()=", D.to_undirected())
# Outcome: 5 nodes and 5 edges, the same as `G`.

# %% [markdown]
# # Part 3: Algorithms

# %% [markdown]
# ## Cell 3.1: Shortest Paths
#
# - Without weights, the shortest path has the fewest edges
# - With weights, it has the smallest sum of the `weight` attribute, read as a
#   distance
# - A correlation is a similarity, so it is first turned into the distance
#   $d = \sqrt{2 (1 - \rho)}$
#   - $\rho = 1$ gives 0
#   - $\rho = 0$ gives $\sqrt{2}$

# %%
# Find the path with the fewest edges from `A` to `C`.
print("nx.shortest_path(G, 'A', 'C')=", nx.shortest_path(G, "A", "C"))
# Outcome: the direct edge `A-C`.

# %%
# Convert each correlation to a distance and store it as a second attribute.
for u, v, rho in G.edges(data="weight"):
    G.edges[u, v]["distance"] = (2 * (1 - rho)) ** 0.5

print("G.edges['A', 'C']=", G.edges["A", "C"])
# Outcome: each edge now has a `distance` next to its `weight`; the weaker the
# correlation, the longer the distance.

# %%
# Find the closest path from `A` to `C` by that distance.
print(
    "nx.shortest_path(G, 'A', 'C', weight='distance')=",
    nx.shortest_path(G, "A", "C", weight="distance"),
)
print(
    "nx.shortest_path_length(G, 'A', 'C', weight='distance')=",
    round(nx.shortest_path_length(G, "A", "C", weight="distance"), 3),
)
# Outcome: `A-B-C`: two highly correlated hops are closer than the weak
# direct link.

# %% [markdown]
# ## Cell 3.2: Centrality
#
# - Degree: share of the other nodes a node is linked to
# - Betweenness: share of the shortest paths that pass through a node
# - Closeness: inverse of the average distance to the other nodes
# - PageRank: probability of landing on a node in a random walk
#   - It needs `scipy`

# %%
# Compute four centralities; each returns a `dict` from node to value.
centrality = pd.DataFrame(
    {
        "degree": nx.degree_centrality(G),
        "betweenness": nx.betweenness_centrality(G),
        "closeness": nx.closeness_centrality(G),
        "pagerank": nx.pagerank(G),
    }
)

display(centrality.round(3))
# Outcome: `C` ranks first on degree, betweenness, and closeness, since it
# connects the two ends; on PageRank `B` edges ahead. `nx.pagerank()` uses the
# `weight` attribute by default, and `B` has the two strongest links.

# %% [markdown]
# ## Cell 3.3: Communities
#
# - `nx.community.louvain_communities()` groups nodes that are more linked to
#   each other than to the rest
# - The method is randomized
#   - `seed` makes it reproducible
# - Modularity measures how much the split beats a random graph of the same
#   degrees

# %%
# Split the graph into communities, ignoring the weights.
communities = nx.community.louvain_communities(G, weight=None, seed=42)

# A set prints in a different order on every run, so each one is sorted.
print("communities=", sorted(sorted(c) for c in communities))
# Outcome: two communities, `A`, `B`, `C` and `D`, `E`.

# %%
# Measure how good the split is with its modularity.
print(
    "modularity=",
    round(nx.community.modularity(G, communities, weight=None), 3),
)
# Outcome: above 0, so more edges fall inside the communities than a random
# graph of the same degrees would give.

# %% [markdown]
# ## Cell 3.4: Link Prediction
#
# - A link predictor scores a pair of nodes that is not linked yet
#   - `jaccard_coefficient`: shared neighbors over all neighbors of the two
#   - `adamic_adar_index`: shared neighbors, each weighted by
#     $1 / \log(\text{degree})$
#   - `preferential_attachment`: product of the two degrees
# - Each of them:
#   - Takes an `ebunch`, the pairs to score
#   - Returns a lazy iterator

# %%
# List the pairs that are not linked.
non_edges = sorted(tuple(sorted(pair)) for pair in nx.non_edges(G))

print("non_edges=", non_edges)
# Outcome: 5 of the 10 possible pairs are not linked.

# %%
# Score the pairs; the iterator yields `(u, v, score)` triples.
jaccard = nx.jaccard_coefficient(G, non_edges)

print("type(jaccard)=", type(jaccard))
print("next(jaccard)=", next(jaccard))
# Outcome: a generator; nothing is computed until it is consumed.

# %%
# Collect the three scores of every pair in one table.
link_scores = pd.DataFrame(
    {
        "jaccard": [s for _, _, s in nx.jaccard_coefficient(G, non_edges)],
        "adamic_adar": [s for _, _, s in nx.adamic_adar_index(G, non_edges)],
        "preferential_attachment": [
            s for _, _, s in nx.preferential_attachment(G, non_edges)
        ],
    },
    index=pd.MultiIndex.from_tuples(non_edges),
)

display(link_scores.round(3))
# Outcome: pairs with a shared neighbor score above zero on the first two.

# %% [markdown]
# ## Cell 3.5: Drawing the Graph
#
# **Goal**
# - Draw a graph so that its structure and attributes can be read at a glance

# %% [markdown]
# **Description**
# - Inputs
#   - `G`: the toy graph, with `sector` on nodes and `weight` on edges
#
# - Panels
#   - `Graph`:
#     - Nodes colored by sector and sized by degree
#     - Edges drawn wider as the correlation grows

# %%
# Draw the toy graph.
utils.plot_graph(G)

# %% [markdown]
# **Guided usage**
# - Find the largest node
#   - Observe that it is `C`, the only node with three links
# - Compare the edges `A-B` and `A-C`
#   - Observe that `A-B` is drawn wider: it has the higher correlation

# %% [markdown]
# **Implementation** `plot_graph(graph, figsize=None)`
# - Places the nodes with `nx.spring_layout(graph, seed=0)`
# - Colors each node by its `sector`
# - Sizes each node by its degree
# - Widens each edge by its `weight`
# - Draws everything with `nx.draw_networkx()`
# - Adds a legend per sector

# %%
hintros.print_obj_info(utils.plot_graph)

# %% [markdown]
# # Part 4: API Patterns

# %% [markdown]
# ## Cell 4.1: Algorithms Are Functions, Not Methods
#
# - Algorithms:
#   - Live in the `nx` module
#   - Take the graph as first argument
# - The same call can work on more than one graph class, e.g., `nx.has_path()` on
#   `Graph` and `DiGraph`

# %%
# Run the same function on the undirected and the directed graph.
print("nx.has_path(G, 'E', 'A')=", nx.has_path(G, "E", "A"))
print("nx.has_path(D, 'E', 'A')=", nx.has_path(D, "E", "A"))
# Outcome: `True` and `False`: in `D` every edge points away from `A`.

# %% [markdown]
# ## Cell 4.2: Results Are Dictionaries or Iterators
#
# - Node-level results are a `dict` keyed by node
# - Link prediction scores are lazy iterators over the requested pairs

# %%
# Show the result types of a node-level and a pair-level function.
print("type(nx.degree_centrality(G))=", type(nx.degree_centrality(G)))
print(
    "type(nx.adamic_adar_index(G, non_edges))=",
    type(nx.adamic_adar_index(G, non_edges)),
)
# Outcome: a `dict` and a generator.

# %%
# Read the signature of a link predictor.
print(hintros.get_function_info_as_str(nx.jaccard_coefficient))

# %% [markdown]
# # Part 5: Interactive Exploration

# %% [markdown]
# ## Cell 5.1: What Does the Seed Change?
#
# - Change `seed` and run the cell again
#   - Does the partition change on this small graph?

# %%
# Run Louvain with another seed.
seed = 7
communities = nx.community.louvain_communities(G, weight=None, seed=seed)
print("communities=", sorted(sorted(c) for c in communities))

# %% [markdown]
# ## Cell 5.2: What Does the Weight Change?
#
# - Replace `"distance"` with `"weight"` or `None` and run the cell again
#   - Which path wins when the correlation itself is read as a distance?

# %%
# Find the shortest path with another edge attribute as the distance.
weight = "distance"
print("path=", nx.shortest_path(G, "A", "E", weight=weight))

# %% [markdown]
# # Part 6: Comparison With igraph and NetworKit

# %% [markdown]
# ## Cell 6.1: The Same Algorithm in Three Libraries
#
# - igraph and NetworKit:
#   - Run compiled code
#     - [igraph](https://python.igraph.org/en/stable/) in C
#     - [NetworKit](https://networkit.github.io/) in C++
#   - Number the nodes from 0, so a NetworkX graph is converted first
# - The scores are compared without normalization
#   - NetworkX: `normalized=False`, since it normalizes by default
#   - igraph: [the method](https://python.igraph.org/en/stable/api/igraph.GraphBase.html#betweenness)
#     has no normalization option
#   - NetworKit: `normalized=False`
#     - The scores are divided by 2, since it counts every path of an undirected
#       graph in both directions
# - SNAP is left out, since:
#   - `snap-stanford` 6.0.0 supports Python only up to 3.9 ([files on
#     PyPI](https://pypi.org/project/snap-stanford/6.0.0/#files))
#   - This image uses Python 3.12

# %%
# Convert the toy graph to the graph type of igraph and of NetworKit.
G_ig = ig.Graph.from_networkx(G)
G_nk = nk.nxadapter.nx2nk(G)

print("igraph nodes and edges=", (G_ig.vcount(), G_ig.ecount()))
print(
    "networkit nodes and edges=",
    (G_nk.numberOfNodes(), G_nk.numberOfEdges()),
)
# Outcome: both have the 5 nodes and 5 edges of the toy graph.

# %%
# Compute the raw betweenness of the toy graph in each library.
raw_scores = pd.DataFrame(
    {"networkx": nx.betweenness_centrality(G, normalized=False)}
)
raw_scores["igraph"] = G_ig.betweenness()
raw_scores["networkit"] = (
    nk.centrality.Betweenness(G_nk, normalized=False).run().scores()
)

display(raw_scores)
# Outcome: NetworkX and igraph agree; every NetworKit score is twice as large.

# %%
# Put the three columns on the same scale.
scores = raw_scores.assign(networkit=raw_scores["networkit"] / 2)

print("same scores=", (scores.nunique(axis=1) == 1).all())
# Outcome: after the division the three libraries return the same scores.

# %% [markdown]
# ## Cell 6.2: Measure Time and Memory
#
# - `utils.compare_libraries()` starts a new process for each library
#   - The process imports only that library, so the memory of one is not counted
#     in another
# - `time_s`: median of three runs of the algorithm, in seconds
#   - The import of the library and the construction of the graph are not timed
# - `baseline_mb`: memory of the process after the library is imported and the
#   graph is built, just before the first run
# - `peak_mb`: highest memory of the process while the algorithm runs
#   - It includes the baseline
#     - So the algorithm adds `peak_mb - baseline_mb`
# - NetworKit is measured:
#   - With one thread
#   - With one thread per logical core
# - The other two are called without a thread setting
# - The function stops if the scores of the libraries differ, on the scale of
#   Cell 6.1

# %%
# Measure the libraries on a small synthetic graph.
small_graph = nx.barabasi_albert_graph(300, 5, seed=42)

display(utils.compare_libraries(small_graph, "Synthetic, 300 nodes"))
# Outcome: the times change a little on every run, but NetworkX is the slowest
# and uses the least memory.

# %% [markdown]
# ## Cell 6.3: Compare the Libraries on Larger Graphs
#
# - The full comparison takes about 3 minutes
#   - So its results are cached in `data/benchmarks/centrality.csv`
#   - Set `RERUN_BENCHMARK = True` to measure again and replace the file
# - The graphs, all with a mean degree of about 10:
#   - The 2024 stock graph of `networkx.example.ipynb`
#   - Three synthetic Barabasi-Albert graphs:
#     - They have hubs but no sectors and no isolated nodes
#     - They show how the time grows, not a larger stock market
# - The cached run used an Intel Core i5-13600K with 20 logical cores
#   - So NetworKit ran with 1 and with 20 threads

# %%
# Load the cached results.
RERUN_BENCHMARK = False
if RERUN_BENCHMARK:
    utils.run_benchmark("data")
benchmark = utils.load_benchmark("data")

print("logical cores=", benchmark["num_cores"].unique().tolist())
display(benchmark.drop(columns=["version", "num_cores"]))
# Outcome: on the stock graph every library needs less than 0.01 s. At 5,000
# nodes NetworkX needs 43 s, igraph 1.4 s, and NetworKit 5.1 s with 1 thread and
# 0.4 s with 20.

# %%
# Divide the time of NetworkX by the time of each library.
times = benchmark.pivot(index="nodes", columns="library", values="time_s")
speedup = times.rdiv(times["NetworkX"], axis=0)

display(speedup.round(1))
# Outcome: at 5,000 nodes igraph is 32 times faster than NetworkX. NetworKit is
# 9 times faster with 1 thread and 97 times faster with 20, so it is slower than
# igraph with 1 thread and faster with 20.

# %% [markdown]
# ## Cell 6.4: Plot Time and Memory Against the Graph Size
#
# - Left: run time, on log scales
#   - So parallel lines mean a constant ratio
# - Right: peak memory, with a band from the baseline to the peak
# - The points at 100 nodes are the stock graph
# - The others are synthetic

# %%
# Plot the cached results.
utils.plot_benchmark(benchmark)
# Outcome: the ratios between the libraries change little from 1,000 to 5,000
# nodes. The memory is mostly the baseline: at 5,000 nodes the algorithm adds 1 to
# 16 MB. For NetworKit with 1 thread the baseline is 214.6 MB on the 100-node
# stock graph and 214.5 MB at 5,000 nodes, so it comes from the library and not
# from the graph.

# %% [markdown]
# **Practical takeaway**
# - On the 100-node stock graph all three libraries finish in under 10 ms
#   - So the speed of NetworkX does not matter for this project
# - The differences matter at thousands of nodes
#   - At 5,000 nodes NetworkX needs 43 s, while igraph and NetworKit with 20
#     threads need less than 1.5 s
#   - At that size it is worth switching to igraph or multi-threaded NetworKit

# %% [markdown]
# ## Summary: The Mental Model
#
# - A NetworkX graph is a dictionary of dictionaries
#   - Nodes map to neighbors
#   - Neighbors map to edge attributes
# - Attributes are plain dictionaries on nodes, edges, and the graph
# - Views such as `G.degree` always show the current state
# - Algorithms are module functions that take the graph
#   - Node-level results are a `dict`
#   - Link prediction scores are a lazy iterator
# - `weight` is read as a distance by path algorithms
#   - So a similarity such as a correlation has to be converted first
# - On betweenness centrality, NetworkX needs less than 0.01 s for the 100-node
#   stock graph and 43 s for 5,000 nodes
#   - At 5,000 nodes igraph returns the same scores 32 times faster, and NetworKit
#     with 20 threads 97 times faster
