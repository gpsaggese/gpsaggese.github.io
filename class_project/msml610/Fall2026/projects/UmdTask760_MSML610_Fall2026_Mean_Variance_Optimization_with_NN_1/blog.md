---
title: "Can Neural Networks Beat Equal Weighting? A Nine-ETF Test"
draft: false
authors:
  - bcai1-stack
date: 2026-12-16
description: "The comparison of six ways to invest in nine U.S. sector funds."
categories:
  - Machine Learning
---

TL;DR: Equal weighting outperformed all five alternatives in both compound annual growth and net utility after fees.

<!-- more -->

## A Million Dollars Split Nine Ways

- Imagine splitting $1 million evenly across nine U.S. sector exchange-traded funds (ETFs).
  Every 21 trading days, you bring each fund back to one ninth of the portfolio's current value
- That works out to about $111,111 per fund before fees on day one.
  You never have to predict which sector will do best
- I tested that rule against five alternatives over 113 holding periods.
  After fees, the equal-weight portfolio grew at 12.89% a year.
  The two strategies using neural forecasts averaged 6.55% and 6.42% a year
- Both neural strategies had lower volatility. Was that reduction in risk
  enough to make up for slower growth?

## What Counts as a Better Portfolio?

- A mean-variance optimizer rewards higher expected return and penalizes risk.
  When a forecast looks attractive enough, the optimizer can accept a great deal of concentration to pursue it.
- I compared six ways to invest the same $1 million. Each strategy could
  buy funds with the cash available, with no borrowing or short selling
  - **Equal weight** put one ninth of the money in each fund at every rebalance
  - **Minimum variance** chose the mix with the lowest estimated risk
  - **Classical Optimization** used historical average returns to estimate future returns.
  - **Mean Shrinkage** reduced historical return estimates to 25% of their original values.
  - **Predict-then-Optimize (PTO)** trained a neural network to minimize return prediction errors.
  - **Decision-Focused Learning (DFL)** trained a neural network to maximize portfolio utility by considering both returns and risk.
- I reset the allocations every 21 trading days and let the holdings drift
  between trades. At a fee of 0.1% per trade, moving 1,000 dollars from one
  fund to another cost one dollar to sell and another to buy
- The common test ran from July 2016 through December 2025. The table shows
  compound annual growth after fees, annual volatility and the total value
  traded per year for each dollar of capital. For the learned strategies, I
  averaged each measure across three training runs

| Strategy                  | Growth | Volatility | Traded per dollar |
| :------------------------ | :----- | :--------- | :---------------- |
| Equal weight              | 12.89% | 17.26%     | 0.43              |
| Minimum variance          | 7.73%  | 14.50%     | 2.84              |
| Classical optimization    | 4.71%  | 19.72%     | 11.02             |
| Mean shrinkage            | 5.29%  | 15.97%     | 6.83              |
| Predict then optimize     | 6.55%  | 16.07%     | 11.79             |
| Decision-focused learning | 6.42%  | 16.36%     | 11.87             |

- With **equal weighting**, the portfolio would have grown to about
  **$3.13 million** after fees by December 2025
- On March 23, 2020, the account was nearly 37% below its previous high.
  Minimum variance was down about 30% from its own high that day
- The upper panel shows the value of each dollar invested. For our
  million-dollar example, a chart value of 2 means the portfolio is worth
  $2 million
- The lower panel shows how far each portfolio fell from its previous high.
  Both panels use the training run with random seed 7

![Net value of one dollar and drawdown for the six portfolios in the seed 7 backtest](./docs/backtest_seed7.png)

## Where the Improvement Came From

- To compare growth and risk in a single score, I used **net utility**. Take
  the annualized arithmetic average of daily returns after fees and subtract
  five times their annualized variance. A higher score is better. The risk
  penalty can make the score negative even when the portfolio grows
- Cutting the forecasts changed how often the portfolio made a large bet
  - **Full estimates** put at least 99% in a single fund on 19 of the 113
    rebalancing dates
  - **Quarter-sized estimates** never crossed that threshold. Their largest
    allocation to any fund was 77.61%
- The arithmetic average return actually slipped from 6.55% to 6.43% a year.
  The risk penalty fell much more. Together those changes raised utility
  by 0.0658. The table's growth column measures how money compounded, which
  explains why that column can rise while average daily returns fall

## How Two Wins Added Up to a Loss

- I compared Predict-then-Optimize (PTO) and Decision-Focused Learning
  (DFL) using three random seeds.

| Random seed | DFL utility minus PTO utility |
| :---------- | :---------------------------- |
| 7           | +0.00866                      |
| 11          | -0.03166                      |
| 19          | +0.00599                      |
| Average     | -0.00567                      |

- DFL outperformed PTO in two of the three runs. However, its larger
  loss in the second run resulted in lower average utility.
- A simpler approach, mean shrinkage, achieved approximately **93%**
  of DFL's utility improvement over classical optimization without
  training a neural network.

## Can Neural Networks Speed Up Optimization?

- I trained a neural network to approximate the traditional portfolio
  optimizer and tested it on 128 problems.
- The conventional solver was faster, taking **0.530 milliseconds**
  per allocation compared with **0.738 milliseconds** for the neural
  network.
- Adding a turnover constraint improved the network's accuracy, but
  the solver remained faster.

## What I Would Test Next

- All three runs used the same nine surviving funds and the same market
  history. Some sectors may move together, and the training score also
  omitted trading fees. I would test how much forecasting accuracy matters
  by varying how often a signal gets each fund's direction right
- On a new stretch of market history, I would keep two benchmarks. Can a
  network beat equal weighting after fees? How much does it gain over simply
  dividing every historical return estimate by four?
- The [`mvo_utils.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask760_MSML610_Fall2026_Mean_Variance_Optimization_with_NN_1/mvo_utils.ipynb)
  notebook shows how I tested all six strategies.
