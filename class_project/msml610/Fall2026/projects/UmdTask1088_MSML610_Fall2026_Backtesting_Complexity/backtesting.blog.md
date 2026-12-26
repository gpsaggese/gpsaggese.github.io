---
title: "How High Can a Sharpe Ratio Get by Chance?"
draft: true
authors:
    - Ghostbrush
date: 2026-12-18
description:
categories:
    - Machine Learning
    - Data Science
---

TL;DR: Across 2,000 simulations, the best of 10,000 strategies with zero expected
return averaged a Sharpe ratio of 2.23 in the backtest and −0.02 the next year.

<!-- more -->

## The Formulas I Threw Away

During my summer internship, I tested formulas for ranking Chinese A-share stocks.
When a formula looked promising, I wanted to try a few variations. If a change
made the backtest worse, I could always go back to the earlier version.

What I couldn't work out was how much credit to give the formula I kept.
Should the ones I threw away count against it?

Suppose I showed you a three-year backtest with a Sharpe ratio of 2. In my
study, that means the annualized average return was twice the annualized
volatility, a measure of how much daily returns fluctuate.

Could you tell from the chart whether I'd chosen the formula in advance or
picked the best of 10,000?

## Giving Luck 10,000 Chances

For my MSML610 project, I started with a case where every strategy had zero
expected return. I assumed normally distributed daily returns, independent
across days and strategies.

In each simulation, I picked the rule with the highest Sharpe over three years,
then checked that same rule in a fresh fourth year. I repeated this 2,000 times
and compared searches ranging from one rule to 10,000.

I could also calculate the odds. One rule has a **0.028%** chance of
beating 2 in three years. For 10,000 rules, how often would _all_ of them
stay at or below 2? About 6% of the time.

That leaves a **94%** chance that at least one beats 2. It tells me how
often the search succeeds, but it can't tell me whether a particular
strategy got lucky.

![Mean Sharpe of the training winner in the backtest and the next year][chart]

Each labeled step to the right means ten times as many rules.
The blue line shows how much that helped in the backtest. The orange line
follows the same winners into the next year and barely moves.

## Back to My A-Share Data

I had backtests for 361 ranking rules, or factors, in each of two Chinese
stock indexes, the CSI 500 and CSI 1000. Each month the simulator bought the
top fifth of eligible stocks and took a short position in the bottom fifth.
The returns included trading costs but no fee for borrowing shares.

I used 2020–2022 to decide whether to favor high or low values of each
factor and to rank the strategies by their training Sharpe.

I then had to drop my first CSI 500 winner. Its source used the end of the
reporting period, and I couldn't verify when investors could actually see
the figures. I dropped that factor from both indexes and reran the ranking
with 360. I kept the rankings fixed for 2023–2024 and looked at 2025 separately.

Those 360 names produced only 346 distinct training histories in the CSI 500.
Even some of the distinct ones moved almost in lockstep.

I set each factor's mean to zero by subtracting its training average from
each daily return. To preserve shared moves, I drew 20-day stretches at
random and used the same dates for all factors in both indexes.

Keeping the directions fixed, I repeated the search over 360 factors 2,000
times per index. The best Sharpe reached 2 in 8.1% of CSI 500 draws and
7.5% of CSI 1000 draws.

## Why the CSI 500 Results Reversed in 2025

Back on the original returns, what if I'd stopped at 100 factors? Which 100?
I calculated how often each factor would win on training Sharpe across all
equally likely sets of 100. I used those odds to average the same winners'
scores in each period.

| **CSI 500** | **2020–2022** | **2023–2024** | **2025** |
| :---------- | :------------ | :------------ | :------- |
| Search 100  | 1.109         | −0.433        | 0.428    |
| Search 360  | 1.176         | 0.002         | −0.556   |

Searching the full list added just 0.067 to the average training Sharpe.
It also improved the average score in 2023–2024. In 2025, the same change
cost nearly a full Sharpe point.

The key was a factor called `q_score`. It had the highest training Sharpe,
so it won every set that included it.

- **With the leader.** In the 27.8% of sets that included `q_score`
  (100 divided by 360), I got its 2025 Sharpe of −0.556.
- **Without the leader.** In the other 72.2%, the winners averaged +0.806.

Weight those scores by how often each case occurred and you get +0.428.
Once I tried all 360, I was certain to pick `q_score`.

It would be tempting to stop at 100 next time. Picking that number after
seeing the 2025 results would give me one more way to fit the past.

## What Happened in the CSI 1000?

In the CSI 1000, expanding the search from 100 to 360 raised the average
2025 Sharpe from 1.31 to 1.58. The full search picked `profit_trend`, which
scored 2.06 in training and just 0.54 in 2023–2024.

How did it get back to 1.58? Its average daily return rose in 2025, and
annualized volatility fell from 13.65% to 6.92%. At the earlier volatility,
the 2025 return would have earned a Sharpe of only 0.80.

I checked both winners in both indexes. Each did better in the CSI 1000
in 2025. The returns alone can't tell me which holdings explain the difference.

Neither winner passed a 5% test for positive average net returns in 2023–2024.
I'd explored those years during my internship, and I'd seen some 2025 data
in other work. Both winners were vendor scores whose historical versions I
couldn't verify. That limits what I can say about trading them in real time.

## What I Would Report Alongside a Backtest

I'd keep a record of the formulas I threw away. Under the winner's chart,
I'd put the number of trials, how similar the rules were and the date I
stopped tuning. Then I'd show how the winner did from that date on.

I now have the same question when I see a model at the top of a machine learning
leaderboard. How many versions did the team try before it chose the one I'm
looking at?

## Further Reading

- **My study.** See the [paper source][paper] and [project directory][repo].
  [`backtesting.example.ipynb`][sim] runs without private data.
  [`backtesting.empirical.ipynb`][emp] uses returns shared with course reviewers.
- **Search and luck.** [Bailey and colleagues][bailey] explain how the
  expected best backtest changes with the number of trials.
- **Correcting the winner's score.** In the paper I adapted a method
  from [Tan, Simon and Witten][tan] to estimate selection bias.

I used OpenAI Codex to check calculations and help draft and edit this post.

[chart]: ./backtesting.blog.figs/fig1.winner_sharpe.svg
[paper]: https://github.com/Ghostbrush/gpsaggese.github.io/tree/70a660285fd707cba3e951bde2e78c4d684bab3c/class_project/msml610/Fall2026/projects/UmdTask1088_MSML610_Fall2026_Backtesting_Complexity/paper
[repo]: https://github.com/Ghostbrush/gpsaggese.github.io/tree/70a660285fd707cba3e951bde2e78c4d684bab3c/class_project/msml610/Fall2026/projects/UmdTask1088_MSML610_Fall2026_Backtesting_Complexity
[sim]: https://github.com/Ghostbrush/gpsaggese.github.io/blob/70a660285fd707cba3e951bde2e78c4d684bab3c/class_project/msml610/Fall2026/projects/UmdTask1088_MSML610_Fall2026_Backtesting_Complexity/backtesting.example.ipynb
[emp]: https://github.com/Ghostbrush/gpsaggese.github.io/blob/70a660285fd707cba3e951bde2e78c4d684bab3c/class_project/msml610/Fall2026/projects/UmdTask1088_MSML610_Fall2026_Backtesting_Complexity/backtesting.empirical.ipynb
[bailey]: https://www.davidhbailey.com/dhbpapers/backtest-pseudo.pdf#page=9
[tan]: https://arxiv.org/abs/1405.4251
