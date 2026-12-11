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
# # NetworkX API
#
# - This notebook explores the NetworkX library on a toy graph of five stocks in
#   three sectors, linked by the correlation of their returns
# - The pedagogical arc:
#   - Primitives: `Graph`, attributes, views, and `DiGraph`
#   - Algorithms: shortest paths, centrality, communities, and link prediction
#   - Drawing a graph with Matplotlib
#   - The patterns shared by the whole API

# %%
# !pip install -q networkx==3.7 scipy==1.18.1 scikit-learn==1.9.1

import networkx as nx
import scipy
import sklearn

print("networkx version: ", nx.__version__)
print("scipy version: ", scipy.__version__)
print("scikit-learn version: ", sklearn.__version__)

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
# - **What problem it solves**: storing a network of objects and their
#   relationships in plain Python, and running graph algorithms on it without
#   writing them by hand
# - **Key abstraction**: a graph is a dictionary of dictionaries
#   - Each node maps to its neighbors, and each neighbor to the attributes of
#     the edge between them
# - **Mental model**:
#
# | Object | Description | Comments |
# |--------|-------------|----------|
# | `nx.Graph()` | Undirected graph | Nodes are any hashable object |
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
# - A `Graph` starts empty; `add_edge()` creates any node it does not know yet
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
# - Here: the GICS `sector` of each stock and the return `weight` of each link,
#   i.e., the correlation of the two stocks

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
# - A `DiGraph` stores directed edges: `u -> v` and `v -> u` are two edges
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
# - A correlation is a similarity, so it is turned into the distance
#   $d = \sqrt{2 (1 - \rho)}$ first: $\rho = 1$ gives 0, $\rho = 0$ gives
#   $\sqrt{2}$

# %%
# Find the path with the fewest edges from `A` to `C`.
print("nx.shortest_path(G, 'A', 'C')=", nx.shortest_path(G, "A", "C"))
# Outcome: the direct edge `A-C`.

# %%
# Convert each correlation to a distance and store it as a second attribute.
for u, v, rho in G.edges(data="weight"):
    G.edges[u, v]["distance"] = (2 * (1 - rho)) ** 0.5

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
# - PageRank: probability of landing on a node in a random walk; it needs
#   `scipy`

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
# connects the two ends; on PageRank `B` edges ahead, because `nx.pagerank()`
# uses the `weight` attribute by default and `B` has the two strongest links.

# %% [markdown]
# ## Cell 3.3: Communities
#
# - `nx.community.louvain_communities()` groups nodes that are more linked to
#   each other than to the rest
# - The method is randomized; `seed` makes it reproducible
# - Modularity measures how much the split beats a random graph of the same
#   degrees

# %%
# Split the graph into communities, ignoring the weights.
communities = nx.community.louvain_communities(G, weight=None, seed=42)

print("communities=", communities)
print(
    "modularity=",
    round(nx.community.modularity(G, communities, weight=None), 3),
)
# Outcome: a list of sets of nodes and its modularity.

# %% [markdown]
# ## Cell 3.4: Link Prediction
#
# - A link predictor scores a pair of nodes that is not linked yet
#   - `jaccard_coefficient`: shared neighbors over all neighbors of the two
#   - `adamic_adar_index`: shared neighbors, each weighted by
#     $1 / \log(\text{degree})$
#   - `preferential_attachment`: product of the two degrees
# - Each takes an `ebunch`, the pairs to score, and returns a lazy iterator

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
#   - `Graph`: nodes colored by sector and sized by degree, edges drawn wider
#     as the correlation grows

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
# - Colors each node by its `sector`, sizes it by its degree, and widens each
#   edge by its `weight`
# - Draws everything with `nx.draw_networkx()` and adds a legend per sector

# %%
hintros.print_obj_info(utils.plot_graph)

# %% [markdown]
# # Part 4: API Patterns

# %% [markdown]
# ## Cell 4.1: Algorithms Are Functions, Not Methods
#
# - Algorithms live in the `nx` module and take the graph as first argument
# - The same call works on any graph class

# %%
# Run the same function on the undirected and the directed graph.
print("nx.has_path(G, 'E', 'A')=", nx.has_path(G, "E", "A"))
print("nx.has_path(D, 'E', 'A')=", nx.has_path(D, "E", "A"))
# Outcome: `True` and `False`: in `D` every edge points away from `A`.

# %% [markdown]
# ## Cell 4.2: Results Are Dictionaries or Iterators
#
# - Node-level results are a `dict` keyed by node
# - Pair-level results are lazy iterators over the requested pairs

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
print(
    "communities=",
    nx.community.louvain_communities(G, weight=None, seed=seed),
)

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
# ## Summary: The Mental Model
#
# - A NetworkX graph is a dictionary of dictionaries: nodes map to neighbors,
#   and neighbors map to edge attributes
# - Attributes are plain dictionaries on nodes, edges, and the graph, and views
#   such as `G.degree` always show the current state
# - Algorithms are module functions that take the graph and return a `dict` per
#   node or a lazy iterator per pair
# - `weight` is read as a distance by path algorithms, so a similarity such as a
#   correlation has to be converted first
