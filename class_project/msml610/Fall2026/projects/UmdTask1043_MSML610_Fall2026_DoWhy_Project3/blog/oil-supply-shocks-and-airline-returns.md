---
title: "What Oil Supply Surprises Do to Airline Stocks"
draft: true
authors:
  - hkilaru09
  - AnujKittur
  - manish-mp7
date: 2026-12-17
description: "How three U.S. airline stocks responded to unexpected oil supply news from 2008 through 2025."
categories:
  - Data Science
---

TL;DR: Airline returns tended to fall in the month of an adverse oil supply surprise, but the estimate was uncertain and varied across periods.

<!-- more -->

When investors learn that future oil supply may be tighter than expected, they may anticipate higher jet fuel costs and lower airline profits. That gives them a reason to mark down airline stocks. We tested whether that pattern shows up in the returns of Delta, United, and Southwest. The answer depends in part on which years you look at.

## Separating Supply News From Oil Prices

Oil prices and airline stocks both respond to the economy. During a strong expansion, for example, demand for air travel and crude oil can increase together. Oil and airline shares might rise in the same month even if higher fuel costs put pressure on airline profits.

We used economist Diego Känzig’s monthly measure of oil supply news. It draws on oil futures price movements around OPEC announcements to isolate surprises about future supply. In our analysis, a positive shock represents news of tighter expected supply. The outcome was the return on a portfolio rebalanced monthly to give equal weight to Delta, United, and Southwest. The sample spans January 2008 through December 2025.

We used DoWhy to spell out what a causal interpretation requires. The central assumption is that an omitted factor does not drive both the measured shock and airline returns. We estimated the overall response, which can include changes in fuel costs and travel demand after the news. The analysis cannot tell us how much of the response came through either channel.

## What the Full Sample Shows

In the frozen **Tiingo** dataset, a one-standard-deviation adverse shock corresponded to an estimated **1.61 percentage-point lower return in the shock month**. The estimates over longer windows were also negative.

| Return window                         | Estimate (pp) | 90% confidence interval (pp) |
| :------------------------------------ | ------------: | :--------------------------: |
| Shock month                           |         -1.61 |         [-3.24, +0.02]       |
| Shock month through the next month    |         -1.31 |         [-3.43, +0.81]       |
| Shock month through three months later |        -0.97 |         [-4.08, +2.14]       |

Each longer window includes the shock month and compounds the returns through the stated endpoint. All three intervals include zero. The point estimates are consistent with the fuel-cost explanation, but the intervals leave room for both a decline and a small gain.

Nearby return windows share months. For example, January through February and February through March both include February’s return. We used Newey–West confidence intervals to account for dependence over time and checked the results by resampling consecutive blocks of months. Those checks also left zero within the intervals.

We rebuilt the same portfolio using **Yahoo Finance** adjusted closing prices and the same oil news series. The Yahoo same-month estimate also rounded to **−1.61 percentage points**, with a 90% interval of **[−3.24, +0.02]**. Agreement across price providers helps show that the headline estimate is not driven by a single vendor’s price data. Both runs still use the same historical months and oil shocks.

## Why the Period Matters

The frozen Tiingo data give a same-month estimate of **−2.76 percentage points** in 2008–2019 and **+1.12 percentage points** in 2020–2025. The later estimate’s interval includes zero. A direct comparison puts the difference at **+3.88 percentage points**, with an unadjusted 90% interval of **[+0.70, +7.06]**.

We had already examined the full sample before splitting it, and the interval does not account for the multiple comparisons we ran. The result suggests that the relationship varied across these periods. It leaves open whether the difference came from how airlines responded to supply news or from other forces affecting the estimates. Excluding the acute pandemic period changed some conclusions about whether intervals crossed zero. Two placebo checks also produced intervals that excluded zero after we deliberately shifted the timing of the shocks. That limits the reassurance those checks provide.

The Yahoo run asked a separate question. Did a model fitted through 2019 improve predictions for 2020–2025 when supplied with the later period’s observed shocks? The model had higher prediction error than simply using the earlier period’s average return, at all three horizons. This was a retrospective check using shocks measured after the fact.

## The Takeaway

The headline estimate suggests that bad oil supply news can weigh on airline stocks in the same month. The uncertainty and the later-period results make the size and direction of that response difficult to generalize. For an investor, the findings give a reason to consider fuel exposure when interpreting an oil announcement, alongside the other forces affecting airline stock prices.

The paper explains the causal assumptions and compares the estimates across periods. The project documentation records where the data came from and how to reproduce the analysis. [Research paper source](https://github.com/hkilaru09/msml610-group30-dowhy-project3/tree/group30/paper-format-review/paper) · [Results and reproduction guide](https://github.com/hkilaru09/msml610-group30-dowhy-project3/blob/main/results/README.md)
