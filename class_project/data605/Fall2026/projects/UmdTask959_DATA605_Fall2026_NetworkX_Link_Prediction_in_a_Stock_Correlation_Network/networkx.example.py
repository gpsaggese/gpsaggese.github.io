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
# # Link Prediction in a Stock Correlation Network
#
# - This notebook builds a network of 100 S&P 500 stocks from the correlation of
#   their daily log returns, and asks whether the structure of the 2024 network
#   predicts which pairs become linked in 2025
# - The pedagogical arc:
#   - Build the 2024 graph and describe it
#   - Score every unlinked pair and detect communities on the 2024 graph

# %%
# !pip install -q networkx==3.7 scikit-learn==1.9.1

import networkx as nx
import sklearn

print("networkx version: ", nx.__version__)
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
# # Part 1: Build the Year One Graph

# %% [markdown]
# ## Cell 1.1: Load the Cached Data
#
# - `data/` holds the S&P 500 constituents and the adjusted close prices of 100
#   of them, written once by `download_data.py`
# - See `data/README.md` for the sources, the seed, and the sampling rule

# %%
# Load the constituents and the prices of the 100 sampled tickers.
constituents = utils.load_constituents("data")
prices = utils.load_prices("data")

print("constituents.shape=", constituents.shape)
print("prices.shape=", prices.shape)
# Outcome: 503 constituents, and 502 trading days (2024 and 2025) of prices for
# 100 tickers.

# %% [markdown]
# ## Cell 1.2: Compute the 2024 Daily Log Returns
#
# - The log return of day $t$ is $r_t = \log(P_t / P_{t-1})$
# - Returns are computed within 2024 only, so the first trading day of the year
#   has no return

# %%
# Compute the daily log returns of the first year.
returns_2024 = utils.compute_log_returns(prices, 2024)

print("returns_2024.shape=", returns_2024.shape)
# Outcome: 251 daily returns, one fewer than the 252 trading days of 2024.

# %% [markdown]
# ## Cell 1.3: Compute the Correlation Matrix

# %%
# Compute the Pearson correlation of every pair of tickers.
corr_2024 = utils.compute_correlation(returns_2024)

display(corr_2024.iloc[:5, :5].round(2))
# Outcome: a 100 x 100 symmetric matrix with ones on the diagonal; most pairs
# are weakly positive.

# %% [markdown]
# ## Cell 1.4: Link the Top 10% of Pairs
#
# - 100 tickers give $100 \cdot 99 / 2 = 4950$ pairs
# - The 495 pairs with the highest correlation become edges
#   - Ties are broken by ticker name, so the graph is the same on every run
# - Every ticker is a node with its GICS sector as the `sector` attribute, even if
#   it has no edge

# %%
# Map each ticker to its GICS sector.
sectors = constituents.set_index("Symbol")["GICS Sector"]
# Link the 10% of the pairs with the highest correlation.
graph_2024 = utils.build_correlation_graph(corr_2024, sectors, 0.1)

print("graph_2024=", graph_2024)
print("threshold=", round(graph_2024.graph["threshold"], 4))
# Outcome: 100 nodes and 495 edges; every linked pair has a correlation of at
# least the printed threshold.

# %% [markdown]
# ## Cell 1.5: Report the Graph Statistics

# %%
# Summarize the size, density, and degree distribution of the graph.
stats_2024 = utils.compute_graph_stats(graph_2024)

display(stats_2024)
# Outcome: density 0.1, a median degree below the mean, 11 isolated tickers,
# and one large component.

# %% [markdown]
# - The density is 0.10 by construction, not a finding
#   - Linking the top 10% of pairs fixes 495 edges out of 4950 possible pairs
#   - The edge count and the mean degree are fixed the same way
# - The degree distribution is the informative statistic
#   - The median degree is below the mean, so a few tickers hold many of the
#     edges while many tickers have one or none
#   - Isolated tickers have no pair in the top 10%, so link prediction scores
#     based on shared neighbors are zero for every pair that involves them

# %% [markdown]
# ## Cell 1.6: Plot the Degree Distribution
#
# **Goal**
# - See how the 495 edges are spread across the 100 tickers

# %% [markdown]
# **Description**
# - Inputs
#   - `graph_2024`: the 2024 correlation graph from Cell 1.4
#
# - Panels
#   - `Degree distribution`: number of tickers for each degree, with the mean and
#     median degree as vertical lines and the three highest-degree tickers in
#     the title

# %%
# Plot the number of tickers for each degree.
utils.plot_degree_histogram(graph_2024)

# %% [markdown]
# **Guided usage**
# - Compare the bars at degree 0 and 1 with the long tail to the right
#   - Observe about a quarter of the tickers with at most one edge, while about
#     a fifth have 20 or more
# - Compare the `median` line with the `mean` line
#   - Observe the median sit well left of the mean, the sign of a right-skewed
#     distribution
# - Read the tickers named in the title
#   - Observe that the three highest-degree tickers are two industrial companies
#     and one materials company

# %% [markdown]
# **Implementation** `plot_degree_histogram(graph, figsize=None)`
# - Reads the degree of every node with `graph.degree()`
# - Draws one bar per degree value with `seaborn.histplot(discrete=True)`
# - Adds the mean and median degree as vertical lines, and names the three
#   highest-degree tickers in the title

# %%
hintros.print_obj_info(utils.plot_degree_histogram)

# %% [markdown]
# # Part 2: Link Scores and Communities on the 2024 Graph

# %% [markdown]
# ## Cell 2.1: List the Candidate Pairs
#
# - A candidate is a pair of tickers not linked in 2024
# - All scores below use the 2024 graph only; 2025 will only supply the labels

# %%
# List every unlinked pair of the 2024 graph.
candidates = utils.get_candidate_pairs(graph_2024)

print("len(candidates)=", len(candidates))
# Outcome: 4455 candidates, the 4950 pairs minus the 495 edges.

# %% [markdown]
# ## Cell 2.2: Score the Candidate Pairs
#
# - `jaccard` and `adamic_adar` count shared neighbors
# - `preferential_attachment` multiplies the two degrees

# %%
# Compute the three link scores of every candidate pair.
scores_2024 = utils.compute_link_scores(graph_2024, candidates)

display(scores_2024.describe().round(3))
# Outcome: at least half of the candidates share no neighbor, so their
# `jaccard` and `adamic_adar` are 0.

# %%
# Show the candidates with the most shared neighbors.
display(
    scores_2024.sort_values("adamic_adar", ascending=False).head(5).round(3)
)
# Outcome: the top pairs share many neighbors and involve high-degree tickers.

# %% [markdown]
# ## Cell 2.3: Detect Communities
#
# - Louvain on the 2024 graph, with a fixed seed because the method is randomized
# - Edge weights are ignored (`weight=None`), although every edge stores its
#   correlation
#   - The communities then depend only on which pairs are linked, as the three
#     link scores do
#   - So the same-community flag is comparable with those scores
#   - How well the correlation itself predicts is a separate question, answered by
#     using it as a baseline

# %%
# Partition the 2024 graph and count the tickers per community.
communities_2024 = utils.detect_communities(graph_2024, 42)
community_sizes = pd.Series(
    [len(community) for community in communities_2024], name="tickers"
)

display(community_sizes.to_frame().T)
# Outcome: a few large communities, plus one community per isolated ticker.

# %% [markdown]
# ## Cell 2.4: Compare the Communities With the Sectors

# %%
# Measure how much the communities and the GICS sectors agree.
nmi_2024 = utils.compute_nmi(communities_2024, sectors)

print("nmi_2024=", round(nmi_2024, 3))
# Outcome: well above 0 and well below 1: the communities follow the sectors
# only in part.

# %% [markdown]
# ## Cell 2.5: Add the Same-Community Flag

# %%
# Flag the candidate pairs whose tickers share a community.
scores_2024 = utils.add_same_community_flag(scores_2024, communities_2024)

same_community_share = scores_2024["same_community"].mean()

print("same_community_share=", round(same_community_share, 3))
# Outcome: a small share of the candidates fall in the same community.
