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
# # NetworkX: Link Prediction in a Stock Correlation Network
#
# - This notebook:
#   - Builds a network of 100 S&P 500 stocks from the correlation of their daily
#     log returns
#   - Asks whether the structure of the 2024 network predicts which pairs become
#     linked in 2025
# - The pedagogical arc:
#   - Build the 2024 graph and describe it
#   - Score every unlinked pair and detect communities on the 2024 graph
#   - Label each of those pairs with the 2025 graph
#   - Evaluate every score against three baselines
#   - Draw the network with the correctly predicted new links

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
# - `data/` holds files written once by `download_data.py`:
#   - The S&P 500 constituents
#   - The adjusted close prices of 100 of them
# - The 100 were drawn from the companies in the index in late 2026
#   - Companies that had left the index are missing (survivorship bias)
# - See `data/README.md` for the sources, the seed, and the sampling rule

# %%
# Load the constituents and the prices of the 100 sampled tickers.
constituents = utils.load_constituents("data")
prices = utils.load_prices("data")

print("constituents.shape=", constituents.shape)
print("prices.shape=", prices.shape)
# Outcome: 503 constituents, and 502 trading days (2024 and 2025) of prices for
# 100 tickers.

# %%
# Count the trading days of each year in the cached prices.
days_per_year = prices.index.year.value_counts().sort_index()

print("days_per_year=", days_per_year.to_dict())
# Outcome: 252 trading days in 2024 and 250 in 2025.

# %%
# Show the tickers left out of the sampling pool.
excluded = constituents[~constituents["eligible"]]

print("eligible=", constituents["eligible"].sum())
print("excluded=", len(excluded))
display(excluded[["Symbol", "days_2024", "days_2025", "reason"]])
# Outcome: 8 tickers lack a complete history (3 have no prices at all, 5 an
# incomplete 2024), so the 100 were drawn from the other 495.

# %%
# Check whether the share classes, written with a dot, were sampled.
share_classes = constituents[
    constituents["Symbol"].str.contains(".", regex=False)
]

display(
    share_classes[["Symbol", "eligible"]].assign(
        sampled=share_classes["Symbol"].isin(prices.columns)
    )
)
# Outcome: `BRK.B` and `BF.B` are both eligible and neither was drawn.

# %% [markdown]
# ## Cell 1.2: Compute the 2024 Daily Log Returns
#
# - The log return of day $t$ is $r_t = \log(P_t / P_{t-1})$
# - Returns are computed within 2024 only
#   - So the first trading day of the year has no return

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

# %%
# Summarize the correlation over the distinct pairs of tickers.
pair_corr_2024 = utils.get_pair_correlations(corr_2024)

display(pair_corr_2024.describe().to_frame().T.round(2))
# Outcome: 4950 pairs with an average correlation of 0.19, ranging from -0.28 to
# 0.96.

# %% [markdown]
# ## Cell 1.4: Link the Top 10% of Pairs
#
# - 100 tickers give $100 \cdot 99 / 2 = 4950$ pairs
# - The 495 pairs with the highest correlation become edges
#   - Ties are broken by ticker name
#     - So the graph is the same on every run
# - A share of the pairs is linked, not every pair above a fixed correlation
#   - Both years then get the same number of edges, even if all correlations rise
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

# %%
# Count the tickers at both ends of the degree distribution.
degrees_2024 = pd.Series(dict(graph_2024.degree()))

print("at_most_1_edge=", (degrees_2024 <= 1).sum())
print("at_least_20_edges=", (degrees_2024 >= 20).sum())
# Outcome: 25 tickers have at most one edge and 22 have 20 or more.

# %%
# List the small components with more than one ticker.
components = sorted(nx.connected_components(graph_2024), key=len, reverse=True)

print("small_components=", [sorted(c) for c in components[1:] if len(c) > 1])
# Outcome: apart from the large component, the only linked tickers are `COR` and
# `MCK`.

# %% [markdown]
# - The density is 0.10 by construction, not a finding
#   - Linking the top 10% of pairs fixes 495 edges out of 4950 possible pairs
#   - The edge count and the mean degree are fixed the same way
# - The degree distribution is the informative statistic
#   - The median degree is below the mean
#   - 22 tickers have 20 or more edges, and 25 have at most one
#   - Isolated tickers have no pair in the top 10%
#     - So link prediction scores based on shared neighbors are zero for every
#       pair that involves them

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
#   - `Degree distribution`: number of tickers for each degree
#     - The mean and median degree as vertical lines
#     - The three highest-degree tickers in the title

# %%
# Plot the number of tickers for each degree.
utils.plot_degree_histogram(graph_2024)

# %% [markdown]
# **Guided usage**
# - Compare the bars at degree 0 and 1 with the long tail to the right
#   - Observe about a quarter of the tickers with at most one edge
#   - Observe about a fifth of them with 20 or more
# - Compare the `median` line with the `mean` line
#   - Observe the median sit well left of the mean, the sign of a right-skewed
#     distribution
# - Read the tickers named in the title
#   - Observe that the three highest-degree tickers are two industrial companies
#     and one materials company (`GICS Sector` in `data/constituents.csv`)

# %% [markdown]
# **Implementation** `plot_degree_histogram(graph, figsize=None)`
# - Reads the degree of every node with `graph.degree()`
# - Draws one bar per degree value with `seaborn.histplot(discrete=True)`
# - Adds the mean and median degree as vertical lines
# - Names the three highest-degree tickers in the title

# %%
hintros.print_obj_info(utils.plot_degree_histogram)

# %% [markdown]
# # Part 2: Link Scores and Communities on the 2024 Graph

# %% [markdown]
# ## Cell 2.1: List the Candidate Pairs
#
# - A candidate is a pair of tickers not linked in 2024
# - All scores below use the 2024 graph only
# - 2025 will only supply the labels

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

# %% [markdown]
# # Part 3: Define the Prediction Problem

# %% [markdown]
# ## Cell 3.1: Build the 2025 Graph
#
# - Same construction as in Part 1, from the 2025 returns only
# - Linking the top 10% again gives the same number of edges, whatever the overall
#   level of correlation in 2025

# %%
# Build the graph of the second year.
returns_2025 = utils.compute_log_returns(prices, 2025)
corr_2025 = utils.compute_correlation(returns_2025)
graph_2025 = utils.build_correlation_graph(corr_2025, sectors, 0.1)

print("graph_2025=", graph_2025)
print("threshold=", round(graph_2025.graph["threshold"], 4))
print(
    "mean_correlation=",
    round(utils.get_pair_correlations(corr_2025).mean(), 2),
)
# Outcome: 495 edges again, but the average correlation rises from 0.19 to 0.29
# and the cutoff from 0.37 to 0.51: stocks moved together more in 2025.

# %% [markdown]
# ## Cell 3.2: Label the Candidate Pairs
#
# - A candidate, i.e., a pair with no edge in 2024, is positive if it has an edge
#   in 2025
# - The 2025 graph is used only for these labels
#   - Every score is computed from 2024 data
#   - A unit test, `Test_no_look_ahead`, replaces all 2025 prices with random
#     numbers
#     - Every score and baseline stays the same
#     - Only the labels change

# %%
# Label each candidate with whether it gained a link in 2025.
scores_2024 = utils.add_new_link_labels(scores_2024, graph_2025)

print("new_links=", scores_2024["new_link"].sum())
print("positive_share=", round(scores_2024["new_link"].mean(), 3))
# Outcome: 259 of the 4455 candidates, about 6%, become links, so the positives
# are rare.

# %% [markdown]
# ## Cell 3.3: Count the Links That Persist
#
# - Both graphs have 495 edges
#   - So each new link replaces a 2024 link that is gone

# %%
# Count the 2024 edges that are still edges in 2025.
kept_links = [edge for edge in graph_2024.edges if graph_2025.has_edge(*edge)]

print("len(kept_links)=", len(kept_links))
print("kept_share=", round(len(kept_links) / graph_2024.number_of_edges(), 3))
# Outcome: 236 of the 495 links, 48%, survive the year.

# %% [markdown]
# # Part 4: Evaluate the Scores

# %% [markdown]
# ## Cell 4.1: Add the Baselines
#
# - A link score is useful only if it beats what is available without it
#   - `random`: no information at all
#   - `same_sector`: known without looking at any price
#   - `correlation`: the 2024 correlation of the pair, i.e., how close it already
#     was to being linked

# %%
# Add the three baselines to the candidate pairs.
scores_2024 = utils.add_baseline_scores(scores_2024, sectors, corr_2024, 42)

display(scores_2024.head().round(3))
# Outcome: one row per candidate with the four link scores, the label, and the
# three baselines.

# %% [markdown]
# ## Cell 4.2: Compare the Scores
#
# - ROC-AUC: probability that a new link scores higher than a pair that stays
#   unlinked
#   - 0.5 is chance
# - Average precision: precision averaged over the ranks of the new links
#   - Chance is the share of positives, about 0.06 here
# - Both are reported because the positives are rare
#   - ROC-AUC can be high while most of the top-ranked pairs are still wrong

# %%
# Compute both metrics for the four link scores and the three baselines.
link_scores = [
    "jaccard",
    "adamic_adar",
    "preferential_attachment",
    "same_community",
]
baselines = ["random", "same_sector", "correlation"]
results = utils.evaluate_scores(scores_2024, link_scores + baselines)

display(results.round(3))
# Outcome: `adamic_adar` has the highest average precision, while `correlation`
# has the highest ROC-AUC.

# %% [markdown]
# - The two metrics disagree on the winner
#   - `adamic_adar` is best at the top of the ranking: average precision 0.24,
#     against 0.20 for `correlation`
#   - `correlation` is best over the whole ranking: ROC-AUC 0.81, against 0.77 for
#     `adamic_adar`
# - So shared neighbors:
#   - Help to pick the most likely new links
#   - Do not order all the pairs better than the past correlation does
# - `same_sector` is barely better than `random`
#   - A likely explanation, not tested:
#     - Same-sector pairs were already linked in 2024 far more often (26%
#       against 8%, Cell 4.4)
#     - So those left as candidates are the exceptions
# - All of this rests on one sample of 100 stocks, one seed, and one pair of
#   years
#   - So small differences between scores may not hold

# %% [markdown]
# ## Cell 4.3: Count the Correct Predictions in the Top 50
#
# - For each score, count the new links among the 50 candidates it ranks highest
# - Picking at random would get about 3 right: 50 times the share of positives
# - The two yes/no flags tie hundreds of pairs
#   - So ticker names decide their top 50
#   - The count says little about the flag

# %%
# Count the new links among the 50 highest-ranked pairs of every score.
top_50_correct = pd.Series(
    {
        name: utils.get_top_predictions(scores_2024, name, 50)["new_link"].sum()
        for name in link_scores + baselines
    },
    name="correct_in_top_50",
)

display(top_50_correct.sort_values(ascending=False).to_frame())
print("expected_by_chance=", round(50 * scores_2024["new_link"].mean(), 1))
# Outcome: `adamic_adar` gets 24 right, `jaccard` 18, `preferential_attachment`
# 17, `correlation` 15, and `random` 4.

# %%
# Count the pairs that each of the two 0/1 flags marks.
print(
    "pairs_flagged=",
    scores_2024[["same_community", "same_sector"]].sum().to_dict(),
)
# Outcome: the two flags mark 618 and 422 pairs.

# %%
# Count the new links whose tickers had no shared neighbor in 2024.
new_pairs = scores_2024[scores_2024["new_link"] == 1]

print("no_shared_neighbor=", (new_pairs["adamic_adar"] == 0).sum())
# Outcome: 64 of the 259 new links. `adamic_adar` and `jaccard` give them 0, so
# these two scores cannot tell them apart from the other pairs without a shared
# neighbor.

# %% [markdown]
# ## Cell 4.4: Check How Often Same-Sector Pairs Were Already Linked
#
# - Only the pairs without a 2024 edge are candidates
# - The more often same-sector pairs are already linked, the fewer are left to
#   predict

# %%
# Compare the linked share of same-sector and cross-sector pairs in 2024.
linked_by_sector = utils.compute_linked_share_by_sector(graph_2024)
same_sector_edge_share = (
    linked_by_sector.loc[True, "linked"] / graph_2024.number_of_edges()
)

display(linked_by_sector.round(3))
print("same_sector_share_of_edges=", round(same_sector_edge_share, 3))
# Outcome: 26% of the same-sector pairs are already linked, against 8% of the
# others. 30% of the 2024 edges join two tickers of one sector.

# %% [markdown]
# # Part 5: Visualize the Predicted Links

# %% [markdown]
# ## Cell 5.1: Select the Predictions
#
# - The predictions are the 50 candidates ranked highest by the link score with the
#   best average precision
# - A prediction is correct if the pair is linked in 2025

# %%
# Take the top 50 candidates of the best link score and keep the correct ones.
best_score = results.loc[link_scores, "average_precision"].idxmax()
predictions = utils.get_top_predictions(scores_2024, best_score, 50)
correct = predictions[predictions["new_link"] == 1]

print("best_score=", best_score)
print("len(correct)=", len(correct))
# Outcome: 24 of the 50 `adamic_adar` predictions are right, about 8 times the 6%
# share of positives.

# %%
# Take the same number of predictions from the correlation baseline.
correlation_predictions = utils.get_top_predictions(
    scores_2024, "correlation", 50
)

print("correct=", correlation_predictions["new_link"].sum())
# Outcome: 15 of 50, fewer than with `adamic_adar`.

# %%
# Count the same-sector pairs among the predictions and the correct ones.
print("same_sector predictions=", predictions["same_sector"].sum())
print("same_sector correct=", correct["same_sector"].sum())
# Outcome: 5 of the 50 predictions join two tickers of the same sector, and none
# of those 5 is correct.

# %% [markdown]
# ## Cell 5.2: Draw the Network
#
# **Goal**
# - See where in the 2024 network the correctly predicted links appear

# %% [markdown]
# **Description**
# - Inputs
#   - `graph_2024`: the 2024 correlation graph from Cell 1.4
#   - `correct_pairs`: the correct predictions from Cell 5.1
#
# - Panels
#   - `Network`:
#     - Tickers colored by sector and sized by 2024 degree
#     - 2024 edges in gray
#     - Correctly predicted new links in black

# %%
# Draw the 2024 graph with the correct predictions highlighted.
correct_pairs = list(zip(correct["ticker_1"], correct["ticker_2"]))

utils.plot_predicted_links(graph_2024, correct_pairs, figsize=(16, 11))

# %% [markdown]
# **Guided usage**
# - Follow the black lines
#   - Observe that they all lie in one dense region, where two tickers have many
#     neighbors in common
# - Compare the colors at the two ends of each black line
#   - Observe that they always differ
# - Find the tickers with no gray edge
#   - Observe that no black line reaches them: with no neighbors, their
#     `adamic_adar` is 0

# %% [markdown]
# **Implementation** `plot_predicted_links(graph, links, figsize=None)`
# - Places the nodes with `nx.spring_layout()` and a fixed seed
# - Draws the edges of the graph in gray with `nx.draw_networkx_edges()`
# - Draws the pairs in `links` in black
# - Colors each node by sector
# - Sizes each node by its degree
# - Names only the tickers of the highlighted pairs

# %%
hintros.print_obj_info(utils.plot_predicted_links)
