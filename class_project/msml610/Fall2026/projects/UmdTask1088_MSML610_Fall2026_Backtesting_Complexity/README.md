# Backtesting Complexity and Overfitting

Chenhongshu Yu (@Ghostbrush) · MSML610 Fall 2026 · Group 25 · [Project issue #1088](https://github.com/gpsaggese/gpsaggese.github.io/issues/1088) · [Research blog](backtesting.blog.md)

How high can the best backtest score by chance, and how much of the
gain from a wider search carries forward?

With 10,000 independent strategies and zero expected excess returns,
the best training Sharpe averaged **2.232**. On fresh data the same
strategies averaged **−0.018**. In the A-share study, the advantage of
searching 360 fields instead of picking one at random faded in the CSI 500
and persisted in the CSI 1000 in 2025.

## Run the notebooks

Start with the [API example](backtesting.API.ipynb) to follow one winner
among ten strategies. Run the [simulation](backtesting.example.ipynb)
to repeat the search at 13 sizes. Both run without market data.

The [A-share notebook](backtesting.empirical.ipynb) starts from daily
portfolio returns. With an authorized account, open the
[restricted project folder](https://drive.google.com/drive/folders/1a_tVm86mDw4hmH_L--R8gkSIXrTlOArf)
and save these three files in `data/` inside this project. Keep the CSVs
compressed. The folder's `DATA_README.md` describes the earlier training
checkpoint. This notebook also evaluates both later periods.

- [CSI500_2020_2025.csv.gz](https://drive.google.com/file/d/11dCJmdpxlpcmiOGvzyYqr-hao8GWD38-/view)
- [CSI1000_2020_2025.csv.gz](https://drive.google.com/file/d/1luQW7CY1YgA3nV4zBRhx6FLdmiPxc1zp/view)
- [SHA256SUMS](https://drive.google.com/file/d/1G1rSV0CuCBhMaIefKV4HStHXJ1ofVSw4/view)

Check the files with `(cd data && shasum -a 256 -c SHA256SUMS)`. Each
CSV has 1,454 return dates (`trddt`, YYYYMMDD) and 361 columns of daily
net returns in decimal units. Costs are already included. The shared
files support replication from these returns onward. They exclude the
stock-level inputs and original portfolio engine.

For a fresh checkout, initialize the course submodule from the repository
root. The command uses HTTPS for this invocation and keeps the revision
recorded by the checkout.

```bash
git -c submodule.helpers_root.url=https://github.com/gpsaggese/helpers.git submodule update --init helpers_root
```

Start Docker and run the course scripts from the project directory
(`class_project/msml610/Fall2026/projects/UmdTask1088_MSML610_Fall2026_Backtesting_Complexity`).

```bash
DOCKER_ENGINE=docker ./docker_build.sh
DOCKER_ENGINE=docker ./docker_jupyter.sh -p 127.0.0.1:8888
```

Open [JupyterLab](http://127.0.0.1:8888/lab). In the project folder,
select the Python 3 kernel and choose **Run → Run All Cells** for each
notebook. The notebooks share [backtesting_utils.py](backtesting_utils.py).
Git ignores `data/` and `results/`.

## Experiment 1 · Search under zero expected returns

Each of 2,000 trials (seed 1234) selects the highest training Sharpe
over 756 days and evaluates the same strategy over 252 independent days.
Under independent zero-mean Gaussian returns, a single training score
has the distribution of a Student t variable with 755 degrees of freedom
divided by √3. If its CDF is F, the maximum of N scores has CDF F(x)ᴺ.

At N = 10,000 the simulation gave 2.2319 for the mean training maximum.
Numerical integration gave 2.2357 and the large-N normal approximation
gave 2.2290. The chance of exceeding 2 rose from 0.0281% for one strategy
to 93.98% for 10,000.

The mean gap reached 2.250. Across the 13 overlapping search sizes,
R² was 0.973 for log(N) and 0.982 for sqrt(log(N)). These fits describe
the gap and cannot establish a VC dimension.

## Experiment 2 · Follow the A-share winners

For each universe, I ranked the 360 eligible candidates by 2020–2022
Sharpe. For each search size N, I considered all equally likely subsets
of N fields drawn without replacement. A factor wins a subset if it has
the highest training rank in it. I used the exact winning probabilities
to average the **individual winners' Sharpe ratios** in each period.

### How much of the training gain carried forward?

The gain compares the winner among all 360 fields with a uniformly
chosen field. Its baseline is the mean of the 360 individual Sharpe
ratios in that period. Both use signs fitted during training.
The incremental gap is the training gain minus the later gain.

| Universe | Training gain | 2023–24 gain | 2025 gain | 2023–24 incremental gap | 2025 incremental gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| CSI 500 | 1.1093 | 0.1040 | −0.0177 | 1.0053 | 1.1270 |
| CSI 1000 | 1.9422 | 0.6634 | 1.9718 | 1.2788 | −0.0296 |

In the CSI 1000, the winner's Sharpe fell by 0.4834 in 2025, but the
random-field baseline fell by 0.5130. This explains the small negative
incremental gap. The simulation isolates the effect of search under
zero expected returns. The A-share results also reflect market changes
and possible differences in expected returns across factors.

### How much did the adjustment help?

I drew 2,000 sets of 20-day circular blocks from training. Each draw
uses the same dates for all factors in both universes. I repeated the
search in each draw and compared the winner's score with its own original
training score. I subtracted the mean difference from the original
winner's score.

| Training winner | Training | Adjusted | 2023–24 | 2025 | 2025 absolute error, original → adjusted |
| --- | ---: | ---: | ---: | ---: | ---: |
| CSI 500 · `q_score` | 1.1756 | −0.0154 | 0.0022 | −0.5562 | 1.7319 → 0.5408 |
| CSI 1000 · `profit_trend` | 2.0604 | 1.2207 | 0.5438 | 1.5770 | 0.4834 → 0.3563 |

The adjustment came closer in both cases. It estimates average optimism
from the last selection step. Resampling noisy training scores can miss
part of the bias or subtract too much. Two related universes and one
later year give limited evidence about future accuracy.

### How unusual were the scores?

I subtracted each factor's training mean once and reused the same blocks.
The best of 360 reached the observed training maximum in 1,620 of 2,000
draws (81.00%) for the CSI 500 and 117 (5.85%) for the CSI 1000.
These frequencies describe a zero-mean search. They cannot tell us
the probability that a particular winner has no edge.

Separately, I tested for positive mean net returns in 2023–2024. A
single-step adjustment compares each winner's standardized mean with
the maximum across all 720 centered series in each validation draw.
Neither winner cleared the one-sided 5% threshold even individually.

| Winner | Individual p | Adjusted p |
| --- | ---: | ---: |
| `q_score` | 0.5167 | 1.0000 |
| `profit_trend` | 0.1289 | 0.9935 |

### Sensitivity checks

- **Duplicates.** Keeping one name per distinct training path changed
  average winning Sharpe by at most 0.0061 and 0.0172 in training,
  0.0285 and 0.0221 in validation, and 0.0718 and 0.0242 in 2025
  (CSI 500 and CSI 1000, respectively). The nine common sizes end at 300.
- **September 2024.** Seven returns dated September 24 through October 9
  account for 45.3% and 71.0% of the winners' full-period sums of squared
  deviations. Omitting them raises validation Sharpe to 0.4771 and 1.2313.
  I chose this window after seeing the results. It cannot isolate the
  effect of the [announcement](https://www.csrc.gov.cn/csrc/c106311/c7508374/content.shtml).
  All main results keep the full 484 days.

## Backtest disclosure

| Research choice | Scope and limitations |
| --- | --- |
| Library | 361 fields per universe across 12 categories informed by prior research. Each strategy ranks stocks on one input field, which may itself be a composite score. |
| Eligibility | The audit flagged `pledge_ratio` because its source uses reporting dates without checking public release dates. It topped the initial CSI 500 ranking. I then excluded it from both universes and reran training before the project's later-period evaluation. |
| Search | N counts fields drawn uniformly from this library. Categories with more fields have more chances to enter. Earlier research trials are outside this count. |
| Portfolio rule | Monthly signals, rebalance at the second trading day's open. Go long the top 20% of eligible stocks and simulate shorting the bottom 20%. Positions carry across year-end. Trading costs are modeled. Borrow availability and full execution are unverified. |
| Direction | Each sign comes from the mean rank correlation between the field and subsequent 20-day stock returns in training. The two universes receive equal weight and share the sign. |
| Selection | Annualized Sharpe uses √252 times the daily net mean divided by the sample standard deviation. Break ties alphabetically. Keep training choices fixed in both later windows. |
| Dependence | 346 and 347 distinct training paths remain. Even then, 270 and 387 pairs have correlation ≥ 0.90. The independent trial count is unknown. |
| Data limits | Both winners are vendor model scores. I could not verify their historical model versions, training cutoffs or release dates. This limits claims about real-time trading. |
| Timing | Training uses 727 days, including 16 initial cash days. I had explored 2023–2024 during my internship. Other research used some 2025 data. The 243 days of 2025 serve as a separate time check. |
| Later checks | I added the centered bootstrap and September window after exploring validation. I kept the original winners and estimates for 2025. |

## Where to find the results

The notebooks write tables and figures to `results/`. Start with
`synthetic_search.png`, `training_null_maxima.png` and `search_over_time.png`.
For the numbers behind them, see `synthetic_theory.csv`,
`training_null_summary.csv`, `validation_search.csv`, `holdout_search.csv`
and `holdout_winners.csv`. The notebook sections show the remaining files.

## References

- The course [Backtesting Complexity and Overfitting specification](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Backtesting_Complexity.md#implementation-plan)
  defines the first experiment. Select the strategy with the highest in-sample
  Sharpe ratio and evaluate that same strategy on fresh data.
- Bailey, Borwein, López de Prado, and Zhu (2014),
  [*Pseudo-Mathematics and Financial Charlatanism*](https://www.davidhbailey.com/dhbpapers/backtest-pseudo.pdf#page=9).
  Proposition 2.1 and Eq. (3.1) give the normal maximum approximation
  and its adjustment for backtest length.
- Fabozzi and López de Prado (2018), [*Being Honest in Backtest Reporting*](https://doi.org/10.3905/jpm.2018.45.1.141).
  The disclosure table follows their recommendation to report the search.
- López de Prado (2019), [*A Data Science Solution to the Multiple-Testing
  Crisis in Financial Research*](https://www.aqr.com/Insights/Research/Journal-Article/A-Data-Science-Solution-to-the-Multiple-Testing-Crisis-in-Financial-Research).
  Related trials motivate the correlation and duplicate-path checks.
- Fabozzi and López de Prado (2026), [*Rethinking Portfolio Risk: A Taxonomy
  for Asset Management*](https://doi.org/10.1057/s41260-026-00471-1),
  pp. 8–9. Estimation error and changing market conditions can both
  contribute to poor subsequent performance.
- López de Prado and Fabozzi (2026), [*The False Discovery Rate in Finance:
  Identification Failure and Search-Adjusted Estimation*](https://doi.org/10.2139/ssrn.6450418),
  working paper. A reported winner alone cannot identify the false discovery
  rate when the search history is unknown.
- White (2000), [*A Reality Check for Data Snooping*](https://doi.org/10.1111/1468-0262.00152).
  We use the idea of a centered bootstrap reference, with maximum Sharpe
  as the statistic and a separate search in each universe.
- Simon and Simon (2013), [*On Estimating Many Means, Selection Bias, and
  the Bootstrap*](https://arxiv.org/pdf/1311.3709#page=7).
  Section 2.3 explains why first-order bootstrap corrections can miss bias.
- Tan, Simon and Witten, [*Selection Bias Correction and Effect Size
  Estimation under Dependence*](https://arxiv.org/pdf/1405.4251#page=4).
  We adapt Algorithm 1 to the highest Sharpe rank and resample blocks of
  trading days to retain short-term dependence.
- Romano and Wolf (2005), [*Stepwise Multiple Testing as Formalized Data
  Snooping*](https://doi.org/10.1111/j.1468-0262.2005.00615.x).
  We use a single maximum over the joint bootstrap draws without a stepdown procedure.
