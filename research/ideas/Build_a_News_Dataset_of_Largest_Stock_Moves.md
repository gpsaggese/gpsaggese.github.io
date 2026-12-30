# Build a News Dataset of the Largest Stock Moves

## Specs

- **Complete Specs:**: 40%

## Core Idea

- Build a dataset of the largest stock moves, each mapped to the news that explains
  it
  - A move is split into market, factor, and idiosyncratic components
  - "Unexplained" is a valid value of the mapping
- **Problem**: a large raw return does not say what kind of news to look for
  - A stock can move because the market moved, because its sector or style moved,
    or because of something about the company
- **Hypothesis**: splitting the move first makes the mapping to news more accurate
  - Each component is matched to its own news: macro news for the market,
    sector or style news for the factors, company news for the rest
- **Value**: the dataset is a result by itself, reusable to train and test models
  that relate text to prices

## Formalization

- Decompose the return of stock $i$ on day $t$:
  $$
  r_{i,t} = \alpha_i + \beta_i m_t + \gamma_i' f_t + \epsilon_{i,t}
  $$
  where $m_t$ is the market return, $f_t$ are the factor returns, and
  $\epsilon_{i,t}$ is the idiosyncratic return
  - The coefficients are fit only on data before $t$
- A component $c_{i,t}$ is large if $|c_{i,t}| \geq k \, \sigma_{c,i,t}$, where
  $\sigma_{c,i,t}$ is its trailing standard deviation
- Each event is one record:
  ```text
  (date, ticker, component, size, z_score, news_ids, label, confidence)
  label = explained | unexplained
  ```
- The false-attribution rate is the share of calm days that get an explanation

## Key Examples

- **Company event**: a stock gaps on an earnings release while the market is flat,
  so the move is idiosyncratic and should map to company news
- **Macro event**: many stocks fall together after a central bank announcement, so
  the move is mostly market and should map to one macro news item, not to the
  headlines of each company
- **Sector event**: a regulation moves all the stocks of one industry, so the move
  is mostly factor
- **Failure mode**: a large move with no news (e.g., forced selling) gets a
  plausible but false explanation from a model that must always answer

## Questions

1. What share of large moves is mostly market, factor, or idiosyncratic?
2. Does the split raise the share of explained moves, without raising the
   false-attribution rate?
3. How is the mapping validated, when people also accept false pairs of news and
   moves?
4. Which news and price sources allow the dataset to be redistributed?

## Research Topics

- **Factor models**: which factors (market, sector, style) and which estimation
  window give stable components
- **Event detection**: thresholds adjusted by volatility, for each component
- **Attribution**: ranking the candidate news, with an explicit "unexplained" class
- **Timing**: news before the open vs during the session
- **Licensing**: publish the data, or only the identifiers and the code to rebuild
  it

## Next steps

- [ ] Choose news and price sources, and check their licences
- [ ] Choose the factor model and the threshold $k$
- [ ] Detect the large moves and label the component of each one
- [ ] Map the news to each event and measure the false-attribution rate
- [ ] Publish the dataset with its documentation

## Implementation plan

- Milestone 1: events
  - Fit the factor model on past data and compute the components
  - This is the result: a table of large moves split by component

- Milestone 2: news
  - Collect timestamped news for the same stocks and dates
  - This is the result: a news table that joins to the events with no look-ahead

- Milestone 3: mapping
  - Rank the candidate news of each event and allow "unexplained"
  - Run the same method on calm days
  - This is the result: the explained share and the false-attribution rate for each
    component

- Milestone 4: validation
  - Label a sample by hand, mixed with decoy pairs, and compare
  - This is the result: a versioned dataset with a measured label quality

## Existing code

- [`UmdTask861 project`](/class_project/msml610/Fall2026/projects/UmdTask861_MSML610_Fall2026_Train_Financial_Sentinment_Analysis_Using_Prices/):
  matches news to large price moves and checks how many it explains
- [`L07_01_factor_investing_utils.py`](/book_Modern_AI_for_Finance/tutorials/L07_forecasting/L07_01_factor_investing_utils.py):
  factor model simulation and Fama-MacBeth regressions
- [`UmdTask925 project`](/class_project/data605/Fall2026/projects/UmdTask925_DATA605_Fall2026_SEC_Earnings_Pipeline/):
  abnormal returns around earnings announcements

## References

- Cutler, Poterba, and Summers, _What Moves Stock Prices?_. (1989)
- Roll, _R2_. (1988)
- Fama and French, _Common Risk Factors in the Returns on Stocks and Bonds_.
  (1993)
- Related idea:
  [`Train_Financial_Sentinment_Analysis_Using_Prices.md`](/research/ideas/Train_Financial_Sentinment_Analysis_Using_Prices.md)
- Prior work in this repo:
  [`UmdTask861`](/class_project/msml610/Fall2026/projects/UmdTask861_MSML610_Fall2026_Train_Financial_Sentinment_Analysis_Using_Prices)
  explains 17.9% of 6,041 large moves (in excess of SPY), with 2.3% false
  attributions on calm days
  - Its Alpaca news and prices cannot be redistributed
