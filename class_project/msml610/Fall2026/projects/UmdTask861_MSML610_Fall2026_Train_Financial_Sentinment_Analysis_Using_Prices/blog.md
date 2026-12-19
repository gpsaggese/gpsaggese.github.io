---
title: "Can Stock Prices Teach a Model to Read the News?"
authors:
  - ypeng12
date: 2026-12-17
description: "Training a sentiment model on price reactions instead of human labels, and what it can and cannot do"
categories:
  - Machine Learning
  - Finance
---

TL;DR: I trained a news sentiment model on stock price reactions instead of human
labels. It performed about as well as FinBERT at matching news to the opening
price. After the market opened, a single morning of news had no measurable predictive power.
Two weeks of accumulated excitement did: betting against it, after a fast price jump,
turned $100,000 into $306,032 in a simulation.

<!-- more -->

## The problem with sentiment labels

A sentiment model needs examples. Somebody has to read thousands of sentences and
mark each one as positive, negative, or neutral. This is slow and expensive, and it
raises a harder question: positive for whom?

Consider the headline "Company reports record profit". A human reader marks it as
positive. If investors expected an even larger profit, the stock falls. The tone
is good and the news is bad.

Financial markets offer another source of labels. When news comes out, the price
moves. That movement is a verdict from everyone who trades the stock, and it costs
nothing to collect. My project asks what a model learns from it.

## Two very different questions

A price response has two parts. News is published overnight, and the stock opens
at a new price. That jump is the **reaction**. Then the market trades for the rest
of the day. That is what comes **after the reaction**.

The difference matters. If a model predicts the reaction, it understands the
news. If it predicts what comes after, it knows something that the market has not
yet used. Only the second could help someone who buys at the open. A test that
starts at the previous close mixes both, and can make a good reader look like a
good forecaster.

I measured them separately.

## The experiment

I collected about 220,000 news articles on US stocks from April to December 2026.
I kept company news published between 4:00 pm and 9:25 am, before the market opens.

The model is simple on purpose. A pretrained sentence encoder turns each text into
384 numbers. A ridge regression, which is a linear model with a penalty against
extreme weights, learns to map those numbers to the overnight return minus the
market's return. Each month it was retrained using only the past, then tested on
the new month.

I compared it with two well-known tools that rely on human judgment: FinBERT, a
language model trained on labeled financial sentences, and the Loughran-McDonald
dictionary, a list of positive and negative financial words.

The score is a rank correlation. Each day, it compares the model's ordering of
stocks with the real ordering. A score of 1 is perfect and 0 is no skill. In
finance, real effects are small, so consistency over many days matters more than
size.

## Finding 1: prices are good teachers

| Model | Overnight reaction | Open to close |
| --- | ---: | ---: |
| Trained on prices | 0.072 | -0.001 |
| FinBERT | 0.056 | -0.001 |
| Dictionary | 0.046 | -0.002 |

Over 110 test days and 42,988 news events, the model trained on prices had the
highest average score for the reaction. Its lead over the dictionary is
statistically significant. Its lead over FinBERT is not, so the fair reading is
that the two are about equal. That is still useful: one of them needed no human
labels.

I also checked for a shortcut. Perhaps the model only learned that certain company
names tend to go up. I retrained it so that it was always tested on companies whose
news it had never seen. The score barely changed, from 0.072 to 0.067. It was
reading the content.

## Finding 2: the market got there first

Now look at the last column. From the open to the close, every score is
indistinguishable from zero. By the time anyone can trade at the opening price, the
information is already in it.

So the model learned to describe the market's reaction, not to get ahead of it. If
I had reported only the first column, it would have looked like a trading signal.
Simulated trading agreed with the second column: none of the six long/short
portfolios that I tested had a profit statistically different from zero.

## Finding 3: most big moves have no clear headline

I then turned the question around. When a stock makes an unusually large move, can
we find the news that explains it?

It is easy to fool yourself here. There is almost always some headline around, and
a tool that must give an answer will always give one. I added two rules. The model
may answer "unexplained", and it must also be tested on calm days, when nothing
happened and any explanation is false.

Of 6,041 large moves, the model explained 17.9% using news from before the open. On
calm days it gave a false explanation 2.3% of the time. The other 82.1% of large
moves stayed unexplained. Some were probably caused by news during the trading day,
which my data did not cover.

I also tested myself. I read 40 cases without the answer key. Ten of them were
decoys: a real large move paired with unrelated news of the same company. I said that
the news explained the move in 16 of 30 real cases, and also in 4 of the 10 decoys.
The sample is too small to separate the two rates. Once you know that a stock jumped,
almost any headline starts to look like the reason.

## Finding 4: excitement that lasts too long reverses

One morning of good news is priced in at once. What about two weeks of it?

I added up the model's scores over time, so that a high total means the news has been
talking a stock up for days. Over the next five sessions, the most praised stocks
trailed the market by 0.66%, and the least praised beat it by 0.53%.

I turned this into a simple strategy: when a large stock with strong accumulated
sentiment has just jumped at least 10% more than the market in three days, but is
still well below its recent high, bet against it for five sessions.

![Return by accumulated sentiment, and simulated capital](figures/reversal.png)

In a day-by-day simulation from June 1 to December 17, $100,000 became $306,032, while
the S&P 500 fund SPY lost 4.6%. Of 78 trades, 86% made money, and the worst drop from a
peak was 8.3%.

Two things keep this number in perspective. I designed the rule on part of the same
period, which flatters it. When I repeated the whole search each month using only
earlier data, the gain was 21.7% in four months. And the fast price jump does most of
the work. Sentiment is the filter that picks the better cases.

I then tried to break the result:

- **Could random stocks do as well?** I replaced my choices with random stocks that had
  jumped just as much on the same mornings, 1,000 times. The typical run gained 128%,
  and only 6 runs reached 206%.
- **What if trading costs more?** With a cost of 1% per trade, ten times my assumption,
  the simulation still gains 168%.
- **Why only bet against stocks?** I tested the opposite rule, which buys stocks after a
  fall when sentiment is low. It gained 8%, and fewer than half of its trades made
  money. In this sample, excitement fades more reliably than pessimism.
- **Does it need a falling market?** Partly. Trades earned 8.3% on average when the
  market fell and 3.5% when it rose. My news archive starts in April 2026, so I cannot
  test the full rule on an earlier bull market. I can test its price conditions back to
  2017, and on their own they lost money in strong years such as 2019 and 2023. Whether
  the news filter is enough to protect the strategy in a bull market is still open.

## What I would tell someone starting a similar project

- **Choose the start of your label carefully.** Moving it from the previous close to
  the open changed the conclusion completely.
- **Test on companies that the model has never seen.** It is a direct check for
  memorization.
- **Test where nothing happened.** Without calm days, I could not say whether an
  explanation rate of 17.9% was good or bad.
- **Check your baselines as hard as your own model.** An early version of my code
  passed only the first word of each headline to FinBERT, which made it look
  useless. A baseline that does surprisingly badly deserves a second look.

## Limits

The test covers 110 days in one market period. Some headlines already mention that
a stock is rising before the open, which makes the reaction easier to read. A
matched headline also does not prove that the news caused the move.

The paper has the full method and results, and the notebooks recompute the main
numbers from published data without any keys or downloads.
