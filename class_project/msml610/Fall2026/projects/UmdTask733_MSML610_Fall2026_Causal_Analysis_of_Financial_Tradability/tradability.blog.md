---
title: "Being Right 52% of the Time Is Not Enough: Which Crypto Horizon Can You Trade?"
authors:
  - oladri-renuka
  - sankeerth-billa
  - srimlika
date: 2026-12-09
description:
draft: true
categories:
  - Machine Learning
---

TL;DR: A model that predicts Bitcoin's direction 52% of the time still loses
money after costs, and the only edge we found is at 1 day in volatile markets.

<!-- more -->

## The Question

Most machine learning projects on price prediction report accuracy. A trader
does not get paid for accuracy. Every trade costs something, in fees and in
the gap between the buying and selling price, and a model that is right a bit
more than half the time can still lose money.

We asked a question that includes the cost: if you predict whether Bitcoin
(BTC) or Ethereum (ETH) goes up or down, at which horizon, from 5 minutes to
1 day, can you make money once you pay for each trade?

The horizon pulls two ways:

- **Short horizons** give many trades, so a small edge is easy to tell apart
  from luck. But the price moves little in 5 minutes, so the cost is as big as
  the move
- **Long horizons** have bigger moves, so the cost matters less. But there are
  few trades, so it is hard to know if a result is real

We used six and three quarter years of 5-minute prices from Binance
(2020 to 2026), 17 features computed only from past data, and models trained
on earlier years and tested on 2022 to 2026. The full paper is in
[`paper/paper.pdf`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask733_MSML610_Fall2026_Causal_Analysis_of_Financial_Tradability/paper/paper.pdf).

## Finding 1: The Textbook Bar Is Too Low

Before building any model, we asked how often a predictor has to be right
before we can trust that it is not luck. The textbook answer is a formula that
depends only on the number of trades. For 1-hour BTC trades over six years, it
says 50.34%.

We tested that by simulating predictors with a fixed hit rate on the real
returns. At 50.34%, they made money only about 80% of the time, not the 95%
the formula promises.

![Chance of a profit against the hit rate](./tradability.blog.figs/p_star_vs_simulation.png)

The reason is that crypto moves are very uneven. A few large moves decide most
of the profit, so the data behaves as if there were fewer trades. We replaced
the number of trades with an "effective" number that accounts for this, and
the corrected bar (50.56% at 1 hour, 52.49% at 1 day) lands where the
simulation crosses 95%. The same correction works on SPY, the S&P 500 fund.

## Finding 2: Right More Often, but on the Small Moves

Next we trained a logistic regression on the 17 features. From 5 minutes to 4
hours it is right about 52% of the time, above the corrected bar. By the usual
test it has skill.

It still makes almost nothing: 0 to 2 basis points per trade before costs (a
basis point is 0.01%). The moves it gets wrong are 5% to 10% bigger than the
moves it gets right. On BTC at 1 hour, the right calls average 32 basis points
and the wrong ones 35. Being right more often does not help if you are wrong
on the moves that matter.

The number to look at is the weighted hit rate: the share of the total
movement traded in the right direction. For this model it is about 50%.

## Finding 3: Costs Pick the Horizon

With a cost of 10 basis points per trade, no model makes money at any
horizon. Even 2 basis points wipes out everything from 5 minutes to 1 hour.
With a 10 basis point cost, a 5-minute strategy would need to be right more
than 100% of the time, which is impossible. At 1 day it would need 55%.

So the answer to "which horizon is best" depends mostly on the cost. With
free trading the short horizons look as good as the long ones. With any
realistic cost, only the longest is left.

## Finding 4: The Average Hides Two Markets

The overall result was "nothing works". Then we split the same trades by
market condition, using only past data to label each moment as calm, normal,
or volatile.

![Weighted hit rate by market condition](./tradability.blog.figs/weighted_hit_rate_by_regime.png)

In calm and normal markets the model has no edge. In volatile markets, about
30% of the time, it does, and the edge grows with the horizon: about 8 to 11
basis points per trade at 4 hours, around 3 standard errors from zero, and 28
to 35 at 1 day. It shows up on both coins, in 9 of 10 coin-years at 4 hours,
and with four different ways of training the model.

## The Backtest

Finally, we traded only in volatile markets from 2022 to 2026, paying 10
basis points per trade. At 1 day, this made 25 basis points per trade on BTC
and 18 on ETH.

![Cumulative profit at 10 basis points](./tradability.blog.figs/cumulative_pnl_10bp.png)

There is a catch we had to face. We chose "trade only in volatile markets"
after looking at the test years, which is hindsight. So we also ran a version
that, each year, trades a market condition only if it made money in the
earlier years. That version still made 27 basis points per trade on BTC, but
only 7 on ETH.

## What We Can and Cannot Claim

With only about 100 daily trades a year, the best result is 1.7 standard
errors from zero, below the usual bar of 2. The strategy lost money on both
coins in 2026, and it had drawdowns of 40% to 50%. We also tested many
groups, so a few would look good by chance.

The volatile-market edge is a lead, not a trading strategy. The next steps
are to run the same pipeline on more coins and earlier years, and then to ask
why the edge appears only in volatile markets, which is the causal part of
the project.

## Lessons

- **Accuracy is not profit**: check whether a model is right on the big moves
- **Fat tails break textbook statistics**: count effective trades, not trades
- **Costs decide the horizon**: measure them before choosing one
- **Averages hide signals**: split the results by market condition
- **Hindsight is easy to miss**: test every rule as if you did not know the
  future

The code, notebooks, and unit tests are in the
[project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask733_MSML610_Fall2026_Causal_Analysis_of_Financial_Tradability).
