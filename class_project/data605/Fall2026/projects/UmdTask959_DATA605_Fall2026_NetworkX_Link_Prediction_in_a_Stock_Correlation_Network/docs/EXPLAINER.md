# Explainer

This document explains the project in full: what each component does, why it is
built the way it is, and what the results mean. The README covers how to build
and run it. The code carries only the comments a reader cannot do without; the
reasoning is here.

Each section is written in the same session as the code it describes.

## 1. Overview

What the project does and what it finds, in a few paragraphs, for a reader who has
not seen the code or the notebooks.

## 2. Architecture

How the files fit together: `download_data.py` writes the cache in `data/`;
`networkx_utils.py` holds every function; `networkx.API.ipynb` teaches the library
on small synthetic graphs; `networkx.example.ipynb` runs Project 1 on the cached
data; `test/` checks the utils and the Docker build. Why logic lives in the utils
and the notebooks only orchestrate.

## 3. API reference

The public functions of `networkx_utils.py`, grouped by section, one line each on
what they take and return.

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
2025), and keeps a ticker only if it has a price on every one of those days. Eight
tickers fail: three have no prices at all because they were listed after 2025
(FDXF, HONA, VYLR), and five were listed during 2024 or 2025 (GEV, Q, RDDT, SNDK,
SOLV). The 100 are then drawn without replacement from the remaining 495, with the
seed fixed at 42. Excluding before drawing means the sample can never come up
short, and sorting the pool before the draw makes the sample depend only on the
set of eligible tickers and the seed. Drawing twice from the cached file gives the
same 100 tickers.

The constituents list writes share classes with a dot (`BRK.B`) and Yahoo Finance
with a dash (`BRK-B`). The script converts the symbol only for the download and
renames the price columns back afterward, so every price column matches a row of
the constituents file and its sector. The list has two share classes, `BRK.B` and
`BF.B`; both have complete history, and neither was drawn.

The constituents list is the index as of the download date, not as of 2024. A
company that left the S&P 500 during 2024 or 2025 cannot be drawn, so the sample
has survivorship bias: it contains only companies that were still in the index in
late 2026. The study compares the correlation structure of the same companies in
two consecutive years, so the bias narrows the population the results describe
rather than invalidating the comparison. A point-in-time constituents list would
remove it and is outside the scope of this project.

## 5. Graph construction

The graph for a year starts from the daily log returns
$r_t = \log(P_t / P_{t-1})$ of the 100 tickers. Returns are computed within the
year only: the first trading day has no return, so 2024 gives 251 returns and no
information from one year enters the graph of the other. Log returns are used
because they add up over time and are closer to symmetric than simple returns,
which suits a correlation measure.

The Pearson correlation of every pair of tickers gives a 100 by 100 matrix and
4,950 distinct pairs. In 2024 the average pairwise correlation is 0.19 and the
largest is 0.97. The 10% of the pairs with the highest correlation become edges,
which is exactly 495 edges. Pairs are ranked by signed correlation, as the project
description asks: a strong negative correlation does not create an edge. Negative
correlations are weak in this sample, the most negative being -0.29, so no pair
that a ranking by absolute value would add is lost. Ties in the ranking are broken
by ticker name, so the graph is identical on every run.

Ranking pairs and keeping a fixed share, instead of cutting at a fixed correlation
value, gives both years a graph with the same number of edges even if the overall
level of correlation changes between them. That matters for the prediction task:
with a fixed cutoff, a year with higher market-wide correlation would gain edges
everywhere, and the labels would reflect the market level rather than the
structure. The cost is that the correlation cutoff itself moves; in 2024 it is
0.37. The share of 10% follows the project description, and how the results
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
choice. The degree distribution is the informative statistic. It is strongly right
skewed: the median degree of 6 is well below the mean, 25 tickers have at most one
edge and 11 have none, while 22 tickers have 20 or more and the highest, IEX, has
35. A few highly connected tickers, mostly industrials, materials, and financials,
account for a large share of the edges. Apart from the 11 isolated tickers and one
separate pair (COR and MCK, two drug distributors), every ticker belongs to a
single component of 87. Sector explains part of the structure but not most of it:
30% of the edges join two tickers of the same sector.

This shape has a direct consequence for the scores in the next sections. The
Jaccard coefficient and the Adamic-Adar index count shared neighbors, so they are
zero for every pair that involves an isolated or nearly isolated ticker, while
preferential attachment, the product of the two degrees, favors pairs of hubs.

## 6. The prediction problem

How the year two graph defines labels, which pairs are candidates, the class
balance that results, and why scores are computed on year one only.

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
  $1 / \log(\text{degree})$. A shared neighbor with few links is stronger
  evidence than a hub that is linked to everything.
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
much as the most correlated pair, at 0.97.

The same-community flag is a fourth score: 1 if the two tickers of a candidate
pair are in the same community, 0 otherwise. It is 1 for 13.9% of the candidates.
Unlike the shared-neighbor scores, it can link two tickers that have no common
neighbor but sit in the same densely connected region of the graph.

## 8. Evaluation

The three baselines and why each is there. Why both ROC-AUC and average precision
are reported. What the numbers say, including the case where the correlation
baseline wins.

## 9. Visualization

What the figure shows, the encoding choices for color and size, and what it shows
that the numbers do not.

## 10. Library comparison

The igraph and SNAP comparison: the algorithm chosen, graph sizes, how time and
memory were measured, the results, and any installation problem and the
substitute used.

## 11. Use of the course skills

Required by the project description. One entry per use, logged when it happens:
the skill (`notebook.*`, `coding.*`, `docker.*`, `readme_dir.*`, or an
instruction-file run), what it produced, and what I reviewed, changed, or
rejected by hand.

| Date | Skill | Applied to | What it produced | What I changed |
| --- | --- | --- | --- | --- |
| 2026-11-18 | `docker.use_standard_style` | Docker files of the project directory | A comparison with `class_project/project_template`: all 19 template files present with the same content and modes, except `IMAGE_NAME=umd_project_networkx` in `docker_name.sh` and the build log `docker_build.version.log`, which is regenerated by each build and ignored. No change needed. | Nothing; I confirmed both differences are intended. |
| 2026-11-18 | `notebook.create_api_intro` | `networkx.API.ipynb`, from the NetworkX documentation | The starting structure of the notebook: title cell, setup cells, and the parts of its API notebook template (library overview, primitives, composition, API patterns, exploration, summary). | I reviewed and changed the outline before any cell was written. I chose the toy graph (five stocks, three sectors, correlation weights). I renumbered the template's primitive and example headers into the `Part N` / `Cell N.M` headers of `notebook.rules.md`. I removed the "Generated by" line the skill adds to the title cell. I left out the library comparison part, which follows separately. For NetworkX objects I used `hintros.get_public_methods_as_str()` and `hintros.get_function_info_as_str()` instead of `hintros.print_obj_info()`, whose GitHub link fails for code outside the repository. I checked every outcome comment against the executed output and corrected the one on PageRank. |
| 2026-11-18 | `notebook.fix_packages` | `networkx.API.ipynb`, `networkx.example.ipynb`, `networkx_utils.py` | A list of the third-party packages imported by each notebook and the utils file, compared with the template `requirements.txt` and the pip cells. It found one gap: `networkx.example.ipynb` did not install `scikit-learn`, which `networkx_utils.py` imports. | I added `scikit-learn==1.9.1` to that notebook's pip cell. I skipped the step that adds packages to `requirements.txt`, because the template image stays shared and extra packages go in pinned notebook pip cells. The project `Dockerfile` differs from the template by one line, `safe.directory`, which is needed for `hintros.print_obj_info()`. |

## 12. Design decisions and trade-offs

The choices I would be asked to defend in review, each with the alternatives I
considered and why I rejected them.

## 13. Limitations

What this project does not establish, and what would be needed to establish it.
