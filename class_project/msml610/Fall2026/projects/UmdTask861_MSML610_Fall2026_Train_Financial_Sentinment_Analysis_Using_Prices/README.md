# Train Financial Sentiment Analysis Using Prices

Author: @ypeng12. MSML610 Fall 2026, individual research project.
[Issue #861](https://github.com/gpsaggese/gpsaggese.github.io/issues/861),
[assigned topic](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Train_Financial_Sentinment_Analysis_Using_Prices.md).

**Research question.** If a stock's price response replaces human labels, does a
sentiment model learn the future, or only the reaction that already happened?

## Results

Test period: July 1 to December 4, 2026, with 42,988 events, 110 sessions,
and 2,458 companies. The score is the mean daily rank correlation.

| Model | Reaction: close to open | After it: open to close |
| --- | ---: | ---: |
| Ridge on price labels | 0.0715 (t 8.61) | -0.0014 (t -0.21) |
| Same, companies never seen in training | 0.0674 (t 9.31) | 0.0027 (t 0.44) |
| FinBERT, human labels | 0.0560 (t 9.02) | -0.0005 (t -0.09) |
| Loughran-McDonald dictionary | 0.0455 (t 8.44) | -0.0019 (t -0.42) |

- **Price labels teach real content.** The result holds for companies that the
  model never saw in training.
- **They match human labels.** The lead over FinBERT is not statistically
  significant (t 1.73), and the lead over the dictionary is (t 2.93).
- **The content is already in the opening price.** No text model orders the
  returns for the rest of the day.
- **Most large moves stay unexplained.** Earlier news explains 17.9% of 6,041
  large moves, with 2.3% false attributions on calm days.
- **Accumulated excitement reverses.** A strategy that sells heavily covered stocks
  short after a fast rise turns $100,000 into $306,032 in a simulation from June 1
  to December 17, 2026 (+206%, maximum drawdown 8.3%), while SPY loses 4.6%. A
  stricter walk-forward search gains 21.7% from September to December.
- **The choice of stocks matters.** Random stocks with the same price jump gain 127.5%
  in the median of 1,000 simulations, and 6 of them reach 206%. The gain per trade is
  smaller when the market rises (3.5% against 8.3%).
- **People are fooled too.** In a blind review, the author accepted 16 of 30 true
  news and move pairs, and also 4 of 10 decoys. The difference is not significant.

![Return by accumulated sentiment, and simulated capital](figures/reversal.png)

The trading results are simulations. The main result has no borrow fees, and the paper
shows the effect of fees and higher costs. The rule was designed on data from July to
November, so the replay is favorable to it. The news archive starts in April 2026, so
the full rule is untested in a strong bull market. The results do not show that news
causes the moves. The [live demo](https://ypeng12-quant-ai.hf.space)
shows the strategy and the sentiment model.

![Trade Replay in the live demo: one trade, its news and the rule checks](figures/trade_replay.png)

## Deliverables

| Item | Where |
| --- | --- |
| Paper | [paper/paper.pdf](paper/paper.pdf), LaTeX source in `paper/` |
| Blog post | [blog.md](blog.md) |
| API notebook | `financial_sentiment.API.ipynb` |
| Example notebook, all results | `financial_sentiment.example.ipynb` |
| Video outline | [PRESENTATION.md](PRESENTATION.md) |

## Run

Docker is the only requirement. The notebooks need no keys and no network.

```bash
./docker_build.sh
./docker_bash.sh -lc 'python -m unittest discover -s test'
./docker_jupyter.sh
```

The last command prints a URL with a token. Open it with port 8890 in place of
8888. To execute a notebook without the browser:

```bash
./docker_bash.sh -lc 'jupyter nbconvert --to notebook --execute financial_sentiment.example.ipynb --output-dir executed'
```

## Files

| Path | Content |
| --- | --- |
| `price_label_study.py` | Rank correlation, t-statistics, attribution rates, figures |
| `financial_sentiment_utils.py` | 2023 BERT study, strategy audit, label arithmetic |
| `data/price_label_test_ranks.csv.gz` | Within-session ranks of labels and model scores |
| `data/attribution_daily_counts.csv` | Daily counts of large and calm moves |
| `data/price_label_study.json`, `data/attribution_study.json` | Reported numbers |
| `data/reversal_daily.csv`, `data/reversal_trades.csv` | Simulated equity and trade returns |
| `data/reversal_candidates.csv` | Stocks that pass the price conditions, for the random-stock test |
| `data/reversal_study.json` | Reported numbers of the strategy and its robustness tests |
| `data/human_review.json` | Counts from the blind review of 40 items |
| `data/historical_features.json` | Numeric features for the live refit of four models |
| `data/move_attribution_summary.json` | Earlier single-company detection run, superseded |
| `public_results/` | Saved 2023 BERT and 2026 strategy results with checksums |
| `research_sources/price_label_2026/` | Scripts that built the main study |
| `research_sources/` | Code of the 2023 study, with its tests |
| `research_reports/` | Dated reports of the earlier experiments |

## What can be reproduced

- **From this directory:** every rank correlation, t-statistic, attribution rate,
  and figure of the main study, the return and drawdown of the reversal strategy from
  its daily equity, the random-stock test per signal, plus a refit of four small models.
- **Only with your own data access:** the steps from raw articles and prices to
  those ranks. Run `research_sources/price_label_2026/` in the order given in its
  README. The articles and prices come from Alpaca under a license that does not
  allow redistribution.
- **Not reproduced here:** the 2023 BERT fine-tuning. Its saved results are loaded
  and checked.
