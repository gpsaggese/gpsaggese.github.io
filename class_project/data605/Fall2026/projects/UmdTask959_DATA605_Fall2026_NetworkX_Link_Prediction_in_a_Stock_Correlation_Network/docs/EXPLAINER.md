# Explainer

This document explains the project in full: what each component does, why it is
built the way it is, and what the results mean. The README covers how to build
and run it. The code carries only the comments a reader cannot do without; the
reasoning is here.

## 1. Overview

This project asks whether the structure of a stock correlation network predicts
which pairs of stocks become linked a year later. The answer is split. The two
best network scores, Adamic-Adar and Jaccard, do better than the past
correlation of a pair at the top of the ranked list, and worse over the list as
a whole.

The network has one node for each of 100 S&P 500 stocks, drawn at random from
those with complete prices, and an edge between two stocks whose daily returns in
2024 were among the most correlated 10% of all pairs: 495 edges out of 4,950
pairs. I score each of the 4,455 pairs without an edge using 2024 data only. A
pair counts as a new link if it has an edge in the 2025 network, built the same
way, and 259 pairs do, or 5.8%. The network scores read only who is linked to
whom: Adamic-Adar and Jaccard count shared neighbors, and preferential attachment
multiplies the numbers of neighbors. The baseline they have to beat is the 2024
correlation of the pair itself.

At the top of the list, 24 of the 50 pairs that Adamic-Adar ranks highest became
links, 18 for Jaccard and 17 for preferential attachment, against 15 for the past
correlation and about 3 for a random pick. Average precision, which is dominated
by the top of a ranking, is 0.242 for Adamic-Adar and 0.225 for Jaccard against
0.197 for the correlation; preferential attachment is lower, at 0.173. Over all
pairs the order reverses: ROC-AUC is 0.814 for the correlation and 0.775 for the
best network score. The shape of the network therefore helps to pick a short list
of likely new links, but does not order all pairs better than one number does.
These results come from one sample of stocks and one pair of years; section 13
lists what they do not show.

The project is also a tutorial on NetworkX, and it compares the library with
igraph and NetworKit on betweenness centrality. For this project the speed of
NetworkX does not matter: on the 100-stock graph all three finish in under
10 ms. On a synthetic graph of 5,000 nodes NetworkX takes 43.5 s, igraph 1.36 s,
and NetworKit 0.45 s on 20 threads (5.11 s on one), so at that size switching is
worth it. The price is a larger process: at 5,000 nodes, before the algorithm
starts, it holds 40.7 MB with NetworkX, 73.7 MB with igraph, and 214.5 MB with
NetworKit.

## 2. Architecture

The data flows one way: a script downloads it once, `networkx_utils.py` turns it
into graphs, scores, and plots, and the notebooks show the results.

| File | Role |
| :--- | :--- |
| `download_data.py` | Downloads the company list and the prices once and writes `data/` |
| `data/` | `constituents.csv`, `prices.csv`, the cached library comparison in `benchmarks/centrality.csv`, and a README on the sources |
| `networkx_utils.py` | The computations and plots that the notebooks and the tests call |
| `benchmark_worker.py` | Measures one graph library on one graph, in a process of its own |
| `networkx.API.ipynb` | Teaches NetworkX on a toy graph of five stocks and compares it with igraph and NetworKit |
| `networkx.example.ipynb` | Runs the link prediction study on the cached data |
| `test/test_networkx_utils.py` | Unit tests of the utils |
| `test/test_docker_all.py` | Checks the Docker setup and runs both notebooks in the container |

Each notebook is paired with a percent-format `.py` file through Jupytext, so a
change to a notebook can be reviewed as a change to code. The Docker files follow
the class template, apart from the image name and one line added to the
`Dockerfile` (section 12). Each notebook installs its pinned packages in its first
code cell. `test/test_docker_all.py` runs on the host, because it builds the image
and starts the containers itself. The host needs `pytest`, and `helpers_root` on
its `PYTHONPATH`.

`download_data.py` is the only code that downloads market data. No other code
imports it, and the notebooks read `data/`, so every run uses the same prices.
The example notebook calls the utils in the order of the study: load the prices,
compute returns and correlations, build and describe the 2024 graph, score the
unlinked pairs and detect communities, build the 2025 graph and label the pairs,
evaluate the scores, and draw the predicted links. The API notebook calls
NetworkX, igraph, and NetworKit directly, because those calls are what it
teaches, and uses the utils for the drawing and the library comparison. Its
comparison table is read from `data/benchmarks/centrality.csv`; setting
`RERUN_BENCHMARK = True` measures again.

The logic lives in `networkx_utils.py` and the notebooks call it, for three
reasons:

- Both years are built by the same function. `build_correlation_graph()` makes
  the 2024 and the 2025 graph, so they differ only in their data. The labels
  compare the two graphs, so this matters.
- The tests can call the functions. A function can be checked on a small graph
  with a known answer, and `Test_no_look_ahead` can run the pipeline again with
  the 2025 prices replaced.
- The notebooks stay readable. A cell is one step, and its markdown is about the
  choice and the result rather than the code.

The benchmark worker is a separate script because of what it measures. The memory
of a process includes every library it has imported, and `networkx_utils.py`
imports NetworkX, Matplotlib, scikit-learn, and more, so a measurement taken in a
process that imports the utils would count all of them for every library.
`measure_betweenness()` therefore writes the graph to a temporary file and starts
`benchmark_worker.py` once per library and graph. The script imports the standard
library and the one graph library it measures, and writes back the run times, the
memory, and the scores; `compare_libraries()` then checks that the libraries
return the same scores. The price is that the script reads `/proc`, so it runs
only on Linux, which the class container is.

## 3. API reference

The functions of `networkx_utils.py`, grouped by section of the file, one line each
on what they take and return. The functions from `get_pair_correlations()` to
`compare_libraries()` have unit tests in `test/test_networkx_utils.py`.
`Test_no_look_ahead` runs the loaders, `compute_log_returns()`, and
`compute_correlation()` on the cached data. `init_loggers()`, `load_benchmark()`,
and the plots are checked only by running the notebooks, and `run_benchmark()` only
by the run that wrote the cached results.

| Section | Function | Takes | Returns |
| --- | --- | --- | --- |
| Data | `init_loggers()` | the notebook logger | nothing; routes the utils log messages to the notebook |
| Data | `load_constituents()` | the `data/` directory | the 503 constituents with sector and eligibility |
| Data | `load_prices()` | the `data/` directory | adjusted close prices of the 100 sampled tickers |
| Returns and correlation | `compute_log_returns()` | prices, a year | daily log returns of that year |
| Returns and correlation | `compute_correlation()` | returns | Pearson correlation matrix |
| Returns and correlation | `get_pair_correlations()` | correlation matrix | the correlation of each distinct pair, once |
| Graph | `build_correlation_graph()` | correlation matrix, sectors, top fraction | undirected graph linking the top fraction of pairs by correlation rank |
| Graph | `compute_graph_stats()` | graph | size, density, and degree statistics, one row each |
| Graph | `compute_linked_share_by_sector()` | graph | pairs, linked pairs, and linked share for same-sector and cross-sector pairs |
| Link prediction | `get_candidate_pairs()` | graph | every unlinked pair, once, in a fixed order |
| Link prediction | `compute_link_scores()` | graph, candidate pairs | Jaccard, Adamic-Adar, and preferential attachment per pair |
| Communities | `detect_communities()` | graph, seed | Louvain partition, edge weights ignored |
| Communities | `compute_nmi()` | partition, sectors | normalized mutual information with the sectors |
| Communities | `add_same_community_flag()` | scores, partition | scores with a 0/1 `same_community` column |
| Labels and evaluation | `add_new_link_labels()` | scores, next year's graph | scores with a `new_link` label |
| Labels and evaluation | `add_baseline_scores()` | scores, sectors, correlation matrix, seed | scores with `random`, `same_sector`, and `correlation` |
| Labels and evaluation | `evaluate_scores()` | scores, score names | ROC-AUC and average precision per score |
| Labels and evaluation | `get_top_predictions()` | scores, score name, `top_k` | the `top_k` highest-ranked pairs, ties broken by ticker name |
| Library comparison | `measure_betweenness()` | graph, library, number of threads and runs | run times, memory, and scores of one library, measured in a new process |
| Library comparison | `compare_libraries()` | graph, its name | time and memory of the three libraries on that graph, after checking that the scores agree |
| Library comparison | `run_benchmark()` | the `data/` directory | nothing; compares the libraries on four graphs and writes `benchmarks/centrality.csv` |
| Library comparison | `load_benchmark()` | the `data/` directory | the cached results of `run_benchmark()` |
| Plots | `plot_degree_histogram()` | graph | nothing; draws the degree histogram |
| Plots | `plot_graph()` | graph | nothing; draws nodes by sector and degree |
| Plots | `plot_predicted_links()` | graph, pairs | nothing; draws the graph with the pairs highlighted |
| Plots | `plot_benchmark()` | benchmark results | nothing; draws run time and memory against graph size |

## 4. Data

The tickers and their GICS sectors come from the S&P 500 constituents list
published by `datasets/s-and-p-500-companies`. Daily prices for 2024 and 2025 come
from Yahoo Finance through `yfinance` 1.8.0. The prices are the `Close` column
with `auto_adjust=True`, so they are adjusted for splits and dividends, and a log
return computed from them includes the dividend and has no jump on a split date.

`download_data.py` downloads everything once, on 2026-11-18, and the results are
committed in `data/`. The notebooks read only these files. There are three reasons
for caching instead of downloading at run time: the project has to run locally in
the class container, `yfinance` is an unofficial interface that is rate limited
and whose data can be revised, and the notebooks have to run within the time of
the video. `data/README.md` records the details needed to regenerate the files.

The sample of 100 tickers is drawn only from tickers with complete history. The
script downloads prices for all 503 constituents, builds a trading calendar from
the days on which at least 95% of them have a price (252 days in 2024 and 250 in
2025), and keeps a ticker only if it has a price on every one of those days.
Eight tickers fail: three have no prices in either year (FDXF, HONA, VYLR), and
five have an incomplete 2024 (GEV, Q, RDDT, SNDK, SOLV). The 100 are then drawn
without replacement from the remaining 495, with the seed fixed at 42. Excluding
before drawing means the sample can never come up short, and sorting the pool
before the draw makes the sample depend only on the set of eligible tickers and
the seed.

The constituents list writes share classes with a dot (`BRK.B`) and Yahoo Finance
with a dash (`BRK-B`). The script converts the symbol only for the download and
renames the price columns back afterward, so every price column matches a row of
the constituents file and its sector. The list has two share classes, `BRK.B` and
`BF.B`; both have complete history, and neither was drawn.

The constituents list is the index as of the download date, not as of 2024. A
company that left the S&P 500 during 2024 or 2025 cannot be drawn, so the sample
has survivorship bias: it contains only companies that were still in the index in
late 2026. The study compares the correlation structure of the same companies in
two consecutive years, so the results describe these companies, not the index as
it was in 2024. A point-in-time constituents list would reduce the bias but not
remove it, since the sample also needs complete prices in both years. It is
outside the scope of this project.

## 5. Graph construction

The graph for a year starts from the daily log returns
$r_t = \log(P_t / P_{t-1})$ of the 100 tickers. Returns are computed within the
year only: the first trading day has no return, so 2024 gives 251 returns and no
information from one year enters the graph of the other. Log returns are used
because they add up over time.

The Pearson correlation of every pair of tickers gives a 100 by 100 matrix and
4,950 distinct pairs. In 2024 the average pairwise correlation is 0.19 and the
largest is 0.96. The 10% of the pairs with the highest correlation become edges,
which is exactly 495 edges. Pairs are ranked by signed correlation, as the project
description asks: a strong negative correlation does not create an edge. Negative
correlations are weak in this sample, the most negative being -0.28, so no pair
that a ranking by absolute value would add is lost. Ties in the ranking are broken
by ticker name, so the graph is identical on every run.

Ranking pairs and keeping a fixed share, instead of cutting at a fixed
correlation value, gives both years a graph with the same number of edges even if
the overall level of correlation changes between them. That matters for the
prediction task: the 2025 graph has a cutoff of 0.51, so at the 2024 cutoff of
0.37 it would have more than 495 edges, and its new links would partly reflect
the rise in correlation across the whole sample rather than a change in which
pairs move together. The cost is that the cutoff itself moves from one year to
the next. The share of 10% follows the project description, and how the results
depend on it is a stretch item.

Every ticker is a node, including those with no edge, and each node carries its
GICS sector as the `sector` attribute. Keeping isolated tickers matters later:
they are part of the candidate pairs, and the density and degree statistics would
be misleading without them.

The statistics of the 2024 graph:

| Statistic | Value |
| :-------- | :---- |
| Nodes | 100 |
| Edges | 495 |
| Density | 0.10 |
| Correlation threshold | 0.3701 |
| Degree: min, median, mean, max | 0, 6, 9.9, 35 |
| Isolated nodes | 11 |
| Connected components | 13 |
| Largest component | 87 nodes |

The density is 0.10 by construction: 495 of 4,950 possible pairs are linked
because the method links exactly that share. It says nothing about the data, and
neither do the edge count or the mean degree of 9.9, which follow from the same
choice. The degree distribution is the informative statistic. It is strongly
right skewed: the median degree of 6 is well below the mean, 25 tickers have at
most one edge and 11 have none, while 22 tickers have 20 or more. The three
highest are two industrials, IEX (35) and CAT (33), and one materials company,
MLM (33). Apart from the 11 isolated tickers and one separate pair (COR and MCK,
two health care distributors), every ticker belongs to a single component of 87.
Sector explains part of the structure but not most of it: 30% of the edges join
two tickers of the same sector.

This shape has a direct consequence for the scores in the next sections. The
Jaccard coefficient and the Adamic-Adar index count shared neighbors, so they are
zero for every pair that involves an isolated ticker, while preferential
attachment, the product of the two degrees, favors pairs of hubs.

## 6. The prediction problem

The question is whether the 2024 network says anything about which pairs of stocks
will become strongly correlated in 2025. The 2025 graph is built exactly like the
2024 one, from 2025 returns only: the top 10% of the 4,950 pairs, so 495 edges
again.

The candidates are the 4,455 pairs with no edge in 2024. A candidate is positive
if it has an edge in 2025 and negative otherwise. Pairs already linked in 2024 are
left out, because the task is to predict new links and not whether old ones last.

259 candidates are positive, 5.8%. Both graphs have 495 edges, so 259 new links
also means that only 236 of the 2024 edges, 48%, are still there a year later. The
network changes a great deal from one year to the next.

The overall level of correlation rose as well: the average pairwise correlation
went from 0.19 to 0.29, and the cutoff for an edge from 0.37 to 0.51. Keeping a
fixed share of pairs absorbs this. A pair is linked in 2025 because it is among
the most correlated pairs of that year, not because all stocks moved together more.

Every score is computed from 2024 data. The 2025 graph supplies the labels and
nothing else; any 2025 information in a score would leak the answer into the
prediction.

## 7. Link prediction scores and communities

The candidates are the pairs of tickers not linked in 2024: 4,950 pairs minus 495
edges, so 4,455. Each is scored on the 2024 graph only, with three link
predictors from NetworkX. They use the structure of the graph and ignore the edge
weights, so they test whether who is linked to whom predicts new links, separately
from how strongly the linked pairs move together.

- The Jaccard coefficient is the number of shared neighbors divided by the
  number of distinct neighbors of the two tickers. It assumes that two stocks
  correlated with the same other stocks will become correlated with each other,
  and it scales that overlap by how many links the two have in total.
- The Adamic-Adar index also counts shared neighbors, but weights each one by
  $1 / \log(\text{degree})$. It treats a shared neighbor with few links as
  stronger evidence than a hub that is linked to everything.
- Preferential attachment is the product of the two degrees. It assumes that
  well-connected stocks gain new links, whether or not they share neighbors.

On the 2024 graph the first two scores are zero for at least half of the
candidates, because those pairs share no neighbor; this includes every pair with
one of the 11 isolated tickers. The top-scoring candidates share many neighbors
and involve high-degree tickers, e.g., KEY and NWSA, or IEX and TXN. Preferential
attachment is zero only for pairs with an isolated ticker, so it ranks far more
pairs than the two neighbor-based scores.

Communities come from `louvain_communities` on the 2024 graph, with the seed fixed
at 42 because the method is randomized. It finds 19 communities: eight with two or
more tickers (31, 27, 14, 6, 4, 3, 2, and 2) and one for each of the 11 isolated
tickers. The normalized mutual information between the communities and the GICS
sectors is 0.38: clearly above 0, so the communities carry sector information,
and far from 1, so co-movement in 2024 does not follow sector lines closely. This
matches the 30% of edges that join two stocks of the same sector (section 5).

Louvain is called with `weight=None`, so it ignores the correlation stored on each
edge. The reason is that the communities feed a fourth link score, and the other
three use only which pairs are linked. With weights, one of the four scores would
have information the others lack, and a better result could come from the weights
rather than from the community structure. How well the correlation itself predicts
is a separate question, answered by using it as a baseline. The cost of this choice
is that, when communities are formed, a pair just above the 0.37 cutoff counts as
much as the most correlated pair, at 0.96.

The same-community flag is a fourth score: 1 if the two tickers of a candidate
pair are in the same community, 0 otherwise. It is 1 for 13.9% of the candidates.
Unlike the shared-neighbor scores, it can link two tickers that have no common
neighbor but sit in the same densely connected region of the graph.

## 8. Evaluation

| Score | Kind | ROC-AUC | Average precision | Correct in top 50 |
| :---- | :--- | ------: | ----------------: | ----------------: |
| Adamic-Adar | link score | 0.773 | 0.242 | 24 |
| Jaccard | link score | 0.775 | 0.225 | 18 |
| 2024 correlation | baseline | 0.814 | 0.197 | 15 |
| Preferential attachment | link score | 0.751 | 0.173 | 17 |
| Same community | link score | 0.599 | 0.083 | n/a |
| Same sector | baseline | 0.519 | 0.061 | n/a |
| Random | baseline | 0.510 | 0.061 | 4 |

Chance is 0.500 for ROC-AUC, 0.058 for average precision, and about 3 correct out
of 50. The two yes/no flags have no meaningful top 50, because hundreds of pairs
tie.

The finding is that the network scores are better at the top of the list, and the
past correlation is better at ranking all pairs:

- At the top of the list, Adamic-Adar and Jaccard have a higher average precision
  than the 2024 correlation, 0.242 and 0.225 against 0.197. In the top 50,
  Adamic-Adar, Jaccard, and preferential attachment all beat it, with 24, 18, and
  17 correct against 15.
- Over all pairs, the 2024 correlation has the highest ROC-AUC, 0.814, against
  0.775 for the best network score.

The first point does not hold for every network score: preferential attachment has
a lower average precision than the correlation, and the same-community flag is
below it on both metrics.

Each score orders the 4,455 candidates, and the evaluation asks how close to the
top the 259 new links land. The four link scores are compared with three
baselines:

- A random score, which shows what no information looks like.
- The same-sector flag. Companies in one sector tend to move together: 26% of the
  same-sector pairs are linked in 2024, against 8% of the others (Cell 4.4 of the
  example notebook). The flag needs no price data, so a network score that cannot
  beat it adds nothing to what the sector label already says.
- The 2024 correlation of the pair. This is the strongest simple competitor: a
  pair just under the cutoff needs only a small change to cross it. The network
  scores are worth computing only if the shape of the network says something that
  this one number does not.

Two metrics are reported. ROC-AUC is the probability that a randomly chosen new
link scores higher than a randomly chosen pair that stays unlinked, so it judges
the whole ranking, and 0.5 is chance. Average precision averages the precision at
the rank of each new link, so it is dominated by the top of the ranking, and
chance is the share of positives, 0.058. With positives this rare, a score can
have a high ROC-AUC while most of its top-ranked pairs are wrong.

I have two likely explanations, neither tested, for why the correlation ranks the
whole list better and Adamic-Adar and Jaccard do better at the top. First, these
two scores give 0 to every pair without a shared neighbor. 64 of the 259 new
links are such pairs, which they cannot tell apart from the other pairs without a
shared neighbor. Second, one pair's correlation over one year is a noisy
measurement, while shared neighbors summarize many correlations at once.
Preferential attachment ranks pairs of hubs first whether or not they have
anything in common, and the same-community flag only splits the candidates into
two groups, so it cannot order the pairs within a group.

As a test for look-ahead, I replaced every 2025 price with a random number and ran
the pipeline again. The candidate pairs, the four link scores, and the three
baselines came out identical, and only the labels changed, so no score or baseline
depends on 2025 prices. The test is `Test_no_look_ahead` in
`test/test_networkx_utils.py`. It does not cover three other points:

- The figure uses Adamic-Adar because it had the best average precision against
  the 2025 labels, so that choice was made after seeing the outcome. Jaccard and
  preferential attachment also beat the correlation in the top 50, by smaller
  margins.
- The sector labels come from the company list downloaded in November 2026, not
  from 2024.
- The 100 stocks were drawn only from companies that had complete prices in both
  years and were still in the index in late 2026 (section 4).

These results also come from one pair of years and one sample of 100 stocks, and
the candidate pairs are not independent, since each stock appears in many of them.
No confidence intervals are computed, so small differences, such as 17 against 15
correct, should not be read as established.

## 9. Visualization

The last figure of the example notebook draws the 2024 graph with each stock
colored by its GICS sector and sized by its degree. The 2024 edges are gray. In
black are the correct predictions: the pairs among the 50 highest Adamic-Adar
scores that are linked in 2025, 24 of them. The number 50 is a presentation
choice, large enough to show a pattern and small enough to read. The positions
come from a spring layout of the 2024 edges only, so the predicted links have no
influence on where the stocks are drawn. Only the stocks of the highlighted pairs
are named, since 100 labels would be unreadable.

The figure shows something that the metrics do not: where the predictions fall.
All the correct ones lie in the dense center of the network, mostly among
financial, industrial, and materials companies with many links, which is where
two stocks can share enough neighbors to score high. None of the correct
predictions involves a stock on the outside of the network or an isolated one.

Of the top 50 predictions, 5 paired two stocks of the same sector, and none of
those 5 came true, so no black line joins two stocks of one sector. Two
measurements give context. Same-sector pairs were already linked in 2024 far more
often than other pairs, 26% against 8%, which removes many of them from the
candidates. And among the candidates, the same-sector flag is close to random
(ROC-AUC 0.519, average precision 0.061). A likely explanation, which I have not
tested, is that the same-sector pairs still unlinked in 2024 are the exceptions:
stocks that share a sector but have some reason not to move together.

## 10. Library comparison

Part 6 of `networkx.API.ipynb` runs one centrality algorithm in NetworkX, igraph,
and NetworKit on the same graphs and compares time and memory. SNAP is not
included, because `snap-stanford` 6.0.0 supports Python only up to 3.9 ([files on
PyPI](https://pypi.org/project/snap-stanford/6.0.0/#files)) and the class image
uses 3.12.

The algorithm is exact, unweighted betweenness centrality. It has one correct
answer, so the results can be checked against each other, which would be harder
with an iterative method such as PageRank, whose result depends on when it stops.
It is also slow enough to separate the libraries: in Brandes' algorithm, which
[NetworkX
uses](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.centrality.betweenness_centrality.html),
the work grows with the number of nodes times the number of edges. The edge
weights are ignored because betweenness reads a weight as a distance, and a
correlation is the opposite of one.

The scores are compared without normalization. NetworkX normalizes by default, so
it is called with `normalized=False`. The [igraph
method](https://python.igraph.org/en/stable/api/igraph.GraphBase.html#betweenness)
has no normalization option. NetworKit is called with `normalized=False` too, and
its scores are then divided by 2, because it counts every path of an undirected
graph in both directions. On this scale, the score of a node is the sum, over the
unordered pairs of other nodes, of the share of their shortest paths that pass
through the node. `compare_libraries()` checks that the three libraries return
the same score for every node and stops if they do not, so a time is recorded
only for a correct result.

There are four graphs: the 2024 stock graph, and three synthetic Barabasi-Albert
graphs with 1,000, 2,000, and 5,000 nodes. In the synthetic graphs every new node
links to 5 others, which gives a mean degree of about 10, close to the 9.9 of the
stock graph. They have hubs, but no sectors and no isolated nodes, so they show how
the time grows with size and not how a larger stock market would behave.

Each library and graph is measured in a process of its own, `benchmark_worker.py`,
which imports only the library it measures. The time is the median of three runs of
the algorithm; importing the library and building the graph are not timed. Memory
has two columns:

- `baseline_mb`: the memory of the process after the library is imported and the
  graph is built, just before the first run
- `peak_mb`: the highest memory of the process while the algorithm runs. It
  includes the baseline, so the algorithm itself adds `peak_mb - baseline_mb`

Both come from the counters Linux keeps for each process, `VmRSS` and `VmHWM` in
`/proc/self/status`, and the peak is reset just before the first run.
`tracemalloc` is not used because it sees only memory allocated through Python,
and igraph and NetworKit do their work in compiled code:
[igraph](https://python.igraph.org/en/stable/) is a C library, and the algorithms
of [NetworKit](https://networkit.github.io/) are written in C++. `ru_maxrss`, the
usual alternative, cannot be reset, so it would also count any peak reached
during the import.

The results below are cached in `data/benchmarks/centrality.csv`. The run took
about 3 minutes on an Intel Core i5-13600K with 20 logical cores, inside the
class container. NetworKit is measured twice, with 1 thread and with 20, because
its number of threads can be set. NetworkX and igraph are called without such a
setting.

| Library | Stock graph, 100 nodes | 1,000 nodes | 2,000 nodes | 5,000 nodes | Baseline at 5,000 nodes | Peak at 5,000 nodes |
| --- | --- | --- | --- | --- | --- | --- |
| NetworkX | 0.0092 s | 1.39 s | 5.96 s | 43.5 s | 40.7 MB | 43.6 MB |
| igraph | 0.0004 s | 0.049 s | 0.21 s | 1.36 s | 73.7 MB | 74.9 MB |
| NetworKit, 1 thread | 0.0012 s | 0.18 s | 0.78 s | 5.11 s | 214.5 MB | 215.6 MB |
| NetworKit, 20 threads | 0.0002 s | 0.016 s | 0.071 s | 0.45 s | 214.6 MB | 230.3 MB |

On time, NetworkX is the slowest at every size. At 5,000 nodes igraph is 32 times
faster. NetworKit is 9 times faster with 1 thread and 97 times faster with 20, so
it is slower than igraph with 1 thread and faster with 20. Nothing in between was
measured. From 1,000 to 5,000 nodes, the nodes and the edges both grow 5 times,
so the work grows about 25 times. The measured times grow 28 to 31 times, and the
ratios between the libraries change little.

On memory NetworkX is the lightest, and the differences come from the libraries
and not the algorithm. At 5,000 nodes the algorithm adds 1 to 3 MB, or 16 MB in
NetworKit with 20 threads. The rest is the baseline. For NetworKit with 1 thread
the baseline is 214.6 MB on the 100-node stock graph and 214.5 MB at 5,000 nodes,
so it comes from loading the library and not from the graph. On graphs large
enough for the graph itself to dominate, the order could change; larger graphs
were not measured.

In practice, the speed of NetworkX does not matter for this project: on the
100-node stock graph all three libraries finish in under 10 ms, and NetworkX has
all the link prediction scores the project uses. The differences matter at
thousands of nodes. At 5,000 nodes NetworkX needs 43 s, while igraph and NetworKit
with 20 threads need less than 1.5 s, so at that size it is worth switching to
igraph or multi-threaded NetworKit.

## 11. Use of the course skills

Required by the project description. One entry per use, logged when it happens:
the skill (`notebook.*`, `coding.*`, `docker.*`, `readme_dir.*`, or an
instruction-file run), what it produced, and what I reviewed, changed, or
rejected by hand.

| Date | Skill | Applied to | What it produced | What I changed |
| --- | --- | --- | --- | --- |
| 2026-11-18 | `docker.use_standard_style` | Docker files of the project directory | A comparison with `class_project/project_template`: all 19 template files present with the same content and modes, except `IMAGE_NAME=umd_project_networkx` in `docker_name.sh` and the build log `docker_build.version.log`, which is regenerated by each build and ignored. No change needed. | Nothing. |
| 2026-11-18 | `notebook.create_api_intro` | `networkx.API.ipynb`, from the NetworkX documentation | The starting structure of the notebook: title cell, setup cells, and the parts of its API notebook template (library overview, primitives, composition, API patterns, exploration, summary), with a toy graph of five stocks in three sectors. In the same session the template headers were renumbered into the `Part N` / `Cell N.M` headers of `notebook.rules.md`, NetworkX objects were shown with `hintros.get_public_methods_as_str()` and `hintros.get_function_info_as_str()` because the GitHub link of `hintros.print_obj_info()` fails for code outside the repository, and the outcome comments were checked against the executed output, which corrected the one on PageRank. | I approved the outline with three decisions: toy graphs only, with the link scores and communities applied to the stock graph in the example notebook; no library comparison yet; and no "Generated by" line. After the first draft I asked for Cell 2.1 to show only the methods the notebook uses. |
| 2026-11-18 | `notebook.fix_packages` | `networkx.API.ipynb`, `networkx.example.ipynb`, `networkx_utils.py` | A list of the third-party packages imported by each notebook and the utils file, compared with the template `requirements.txt` and the pip cells. It found one gap, `scikit-learn` missing from the pip cell of `networkx.example.ipynb`, and `scikit-learn==1.9.1` was added there. | I told it to skip the step that adds packages to `requirements.txt`. |
| 2026-12-14 | `coding.fix_from_imports` | `networkx_utils.py` | A check for `from X import Y` statements. The only one imports from `typing`, which the skill allows, so no code changed. | Nothing. |
| 2026-12-14 | `coding.fix_empty_lines` | `networkx_utils.py` | A check for empty lines inside functions. There are none, so no code changed. | Nothing. |
| 2026-12-14 | `coding.fix_comments` | `networkx_utils.py` | Comments on blocks of three or more lines that had none, two input and output examples in docstrings, the missing columns in the `:return:` of `compare_libraries()`, and single quotes around one file path. The code is identical apart from comments and docstrings. | Reviewed and kept. |
| 2026-12-14 | `coding.fix_type_hints` | `networkx_utils.py` | A check of the type hints against `coding.rules.md` and a `pyright` run. The hints already use the `typing` style, so no hint changed. `pyright` reports the same 8 errors before and after the cleanup, all from the types of pandas operations. | Nothing. |
| 2026-12-14 | `notebook.fix_logging` | `networkx.API.ipynb`, `networkx.example.ipynb`, `networkx_utils.py` | A comparison of the setup cells of both notebooks and of `init_loggers()` with the class notebook template. They already match, so nothing changed. | Nothing. |
| 2026-12-14 | `notebook.split_cells` | `networkx.API.ipynb`, `networkx.example.ipynb` | Six cells that did two tasks were split into two each: shortest path distance, communities and modularity, and the conversion to igraph and NetworKit in the API notebook; trading days and excluded tickers, degree counts and small components, and top-50 counts and flag sizes in the example notebook. Two of the new cells print values that were not printed before. | Reviewed and kept. |
| 2026-12-14 | `notebook.split_header_cells` | `networkx.API.ipynb`, `networkx.example.ipynb` | A check that each markdown cell has at most one header and no empty lines at its edges. All 65 pass, so nothing changed. | Nothing. |
| 2026-12-14 | `notebook.format_md_cells` | `networkx.API.ipynb`, `networkx.example.ipynb` | Bullets that joined several clauses or items with commas, `;`, or "and" became a parent bullet with nested bullets: 30 in the API notebook and 19 in the example notebook. Words changed only where the nesting needed it, a causal "so" was kept, and no code cell changed. | Reviewed and kept. |
| 2026-12-14 | `notebook.lint_numbered_cells` | `networkx.API.ipynb`, `networkx.example.ipynb`, `networkx_utils.py` | A check of the `Part N` / `Cell N.M` headers, which were already consecutive, so nothing was renumbered. The rules also ask for cell-numbered function names such as `cell1_6_...()`. The descriptive names stay: many functions serve several cells, both years, or the unit tests, so a cell number in a name would be wrong for every caller but one and would change whenever cells are renumbered. `networkx_utils.py` also stays grouped by topic rather than strictly by cell order. | I kept the plain function names, as decided on 2026-11-18. |
| 2026-12-14 | `readme_dir.create` | `README.md` | A README with the skill's `Generated by` line. The content follows the README rules of `tutorial_in_60_mins.rules.md`: title, Quick Start, link to the template Docker README, under 35 lines. The skill's summary bullets, file tables, and review roadmap were left out, since they do not fit that limit. | Kept, with the "Generated by" line removed; after trying the Quick Start I had lines added on where to start and how to type the commands. |
| 2026-12-14 | `blog.check_format` | `draft.in_60_mins.NetworkX.md` | A check of the draft against `blog.rules.md`. The front matter fields and the TL;DR follow the format. It reports that `umdHSacks` is not in `website/docs/.authors.yml`, that the post is far shorter than the 800 to 1,200 words the rules suggest, and that two bullets join several ideas. | Kept. |

I did not use `tutorial_in_60_mins.create`; I started from the class project
template.

Beyond the skill runs listed above, I used Claude Code to draft code and text
throughout the project. I reviewed and tested all of it, and I can explain every
line.

## 12. Design decisions and trade-offs

- **Top 10% by rank, not a fixed cutoff**: both years get 495 edges. The average
  correlation rose from 0.19 to 0.29, and at the 2024 cutoff of 0.37 the 2025
  graph would have more than 495 edges, and its new links would partly reflect
  the rise in correlation across the whole sample rather than a change in which
  pairs move together. The cost is that the correlation an edge requires changes
  between years, from 0.37 to 0.51.
- **Density is set by the method**: it is 0.10 because 10% of the pairs are linked,
  and the edge count and mean degree are fixed the same way. The degree
  distribution is the statistic that describes the data.
- **Look-ahead is tested**: every score and baseline is computed from 2024 prices.
  Replacing all 2025 prices with random numbers left all of them identical and
  changed only the labels (section 8).
- **Average precision beside ROC-AUC**: only 5.8% of the candidates are positive,
  so a score can have a high ROC-AUC and still be mostly wrong at the top. The 2024
  correlation has a ROC-AUC of 0.814, yet 35 of its 50 highest-ranked pairs do not
  become links.
- **Louvain without weights**: the same-community flag is compared with three
  scores that use only which pairs are linked, so it is built from the same
  information. The correlation is evaluated separately, as a baseline.
- **NetworKit instead of SNAP**: the project description names igraph and SNAP.
  `snap-stanford` 6.0.0 supports Python only up to 3.9 and the class image uses
  3.12, so the instructor asked for NetworKit as the third library.
- **A separate script for the library measurements**: `benchmark_worker.py` is not
  part of `networkx_utils.py`, because importing the utils also loads NetworkX,
  Matplotlib, and scikit-learn, and their memory would be counted for every
  library. For the same reason the script does not use `helpers`.
- **One line added to the `Dockerfile`**:
  `git config --global --add safe.directory /git_root`. The container runs as root
  over a repository owned by the host user, so git refuses to run there, and
  `hintros.print_obj_info()` needs git to link to the code.
- **`requirements.txt` without versions**: the class rules ask for the template's
  file, which pins nothing, so only the packages that the notebooks add are
  pinned. The other tested versions, as installed in the class image rebuilt on
  Dec 14, are Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2, and
  seaborn 0.13.2. A later build can install newer ones.

## 13. Limitations

- **The network does not win overall**: Adamic-Adar and Jaccard beat the 2024
  correlation at the top of the list (average precision 0.242 and 0.225 against
  0.197), but the correlation ranks all pairs better (ROC-AUC 0.814 against 0.775
  at best). Whether the two combined beat either one is not tested; a model fitted
  on both would show it.
- **Sector adds little among the candidates**: the same-sector flag is close to
  random (ROC-AUC 0.519, average precision 0.061). A likely explanation, not
  tested, is that same-sector pairs were already linked in 2024 far more often (26%
  against 8%), so those left as candidates are the exceptions.
- **One sample, one seed, one pair of years**: the results come from one draw of
  100 stocks and one Louvain run, both with seed 42, over 2024 and 2025. Repeating
  them over other samples, seeds, and years would show how much the numbers move.
- **The library comparison covers one algorithm on one machine**: other algorithms,
  larger graphs, or fewer cores could change the ratios, and the result for
  NetworKit depends directly on the number of cores.
- **Survivorship bias**: the stocks were drawn from the S&P 500 as listed in late
  2026, so companies that had left the index are missing. A constituents list as
  of 2024 would reduce the bias but not remove it, since the sample also needs
  complete prices in both years.