---
title: "MLlib in 60 Minutes: 13F Stock Recommendations"
authors:
  - Sawyer Byrd
---

Summary: On SEC Form 13F holdings from 2025-09-30 through 2026-06-30, a most-held list beat implicit ALS on precision@10 and NDCG@10 in every quarter.

<!-- more -->

I put together a short Spark MLlib tutorial that recommends new stock positions from SEC Form 13F filings, and the files below are the walkthrough.

- [`mllib.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask656_MSML610_Fall2026_MLlib_Stock_Recommendations_for_Institutional_Investors/mllib.API.ipynb) calls `recommendForAllUsers`, and it also covers `StringIndexer`, implicit `ALS`, `ParamGridBuilder`, `RankingEvaluator`, and `KMeans` on a made-up set of growth managers and bank managers
- [`mllib.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask656_MSML610_Fall2026_MLlib_Stock_Recommendations_for_Institutional_Investors/mllib.example.ipynb) ranks by the factor dot product and then drops names the manager already holds, since the metric is a new position
- [`mllib_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask656_MSML610_Fall2026_MLlib_Stock_Recommendations_for_Institutional_Investors/mllib_utils.py) has the shared functions

Holdings are capped at the 2,000 managers with the most positions and the 5,000 most widely held CUSIPs. A test item is a CUSIP the manager holds next quarter and did not hold this quarter. The rating is log(1 + value), and value is in dollars. A CUSIP nobody held in the training quarter has no item factor, so those opens are left out of the metric, and the joined table has 6,283,352 rows across the quarters ending 2025-09-30, 2025-12-31, 2026-03-31, and 2026-06-30.

I tuned `rank`, `regParam`, and `alpha` on the earliest pair of quarters and left the later two pairs untouched. The best cell on that first pair was rank 8, `regParam` 0.1, and `alpha` 1, and setting `alpha` to 40 dropped precision@10 to about 0.05 on the same pair.

| Test quarter | Role | ALS precision@10 | ALS NDCG@10 | Most-held precision@10 | Most-held NDCG@10 |
| --- | --- | --- | --- | --- | --- |
| 2025-12-31 | tuned | 0.2010 | 0.2083 | 0.2253 | 0.2395 |
| 2026-03-31 | held out | 0.2121 | 0.2198 | 0.2359 | 0.2496 |
| 2026-06-30 | held out | 0.2223 | 0.2323 | 0.2472 | 0.2653 |

The most-held list leads on both metrics in every row of that table, including the two held-out quarters. Cosine neighbors on the latest quarter's item factors sit at 0.999 to 1.000, and ALPHABET INC is listed twice beside AAPL because two CUSIPs share that issuer name. In the same notebook, `KMeans` with 8 clusters puts MICROSOFT CORP, NVIDIA CORPORATION, and AMAZON COM INC in one cluster.

From the project directory, build the image and open Jupyter with the two scripts below. Docker Desktop needs about 8 GB of memory so the 4 GB Spark driver fits beside it. If the quarterly zips are missing, the example notebook downloads them into `data/`, and the setup notes are in the [project README](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask656_MSML610_Fall2026_MLlib_Stock_Recommendations_for_Institutional_Investors/README.md).

```bash
> ./docker_build.sh
> ./docker_jupyter.sh
```

I used AI to review the code for bugs, critical issues, efficiency, and missed components, and to run jobs in the background. The same pass gathered research, looked through the repo for structure, and edited paragraphs for grammar and word flow. I checked every suggestion I kept against the code and these results, against public implementations, or against my own knowledge of the methods. No reported number or code change was accepted from an AI response without that check, and the same note is in the project README.
