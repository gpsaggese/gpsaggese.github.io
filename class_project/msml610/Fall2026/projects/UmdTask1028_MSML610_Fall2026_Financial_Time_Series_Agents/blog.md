---
title: "Benchmarking AI Agents on Financial Time Series Data"
draft: true
authors:
    - RushilJoshi07
date: 2026-12-18
description: "I tested three AI agents on eight financial tasks to see how often they could deliver an analysis I could use again."
categories:
    - Data Science
    - AI Research
---

TLDR: I tested three AI agents on eight financial tasks and found that even correct calculations could leave me without a usable result.

<!-- more -->

In an early experiment, I gave an AI coding agent called Goose a file of
closing prices. I asked it to calculate the percentage change in price from
one trading day to the next. I checked the 259 daily returns I could compare
with my own calculations. Goose got every one right.

So why did it fail the task?

Goose kept an extra column of closing prices. All 260 dates lined up and the
first return was blank as required. Yet the extra column caused six of nine
checks to fail, even when the grader ran the script on new prices.

I could delete that column in seconds. Would a program expecting a specific
file layout be able to use the result without my help?

## What should happen when a day goes missing?

Consider a stock that closes at $100 on Monday and $105 on Wednesday. Tuesday
was a trading day, but its closing price is missing from the file.

The price rose 5% between Monday and Wednesday. How much did it rise on
Wednesday alone?

We have no way to tell. If the stock closed at $105 on Tuesday, Wednesday's
return was zero. If it closed at $100, Wednesday's return was 5%. Both stories
fit the prices we have.

For this task, the agent had to flag Tuesday as missing and leave Wednesday's
daily return blank. A spreadsheet filled with numbers might look more
complete, yet the blank cell is what tells an analyst that a price is missing.

I used synthetic data so I could remove a price on a known trading day and
check exactly how the agent handled the gap. I could also change a future
price to see whether the agent had accidentally used it in an earlier
calculation.

## How I tested the agents

I compared Goose, OpenCode and OpenHands. Each gives a language model tools to
read files, write Python code and run it. I used the same model, Qwen3 8B, on
my computer for all three.

I built eight tasks. They covered daily returns, cumulative returns, missing
trading days, volatility, data cleaning and the size of a decline from a
previous peak. The remaining two asked the agents to prepare inputs for a
prediction and evaluate a model using only information available at the time.

Each agent tried each task twice, with ten minutes per attempt. That gave me
48 attempts in the main experiment. The earlier example with 259 daily returns
was separate.

## What happened during an attempt?

Each agent started with instructions and a folder of data. For the missing day
task, it could open the trading calendar, compare it with the dates in the
price file and write a Python script to find the gaps. If it ran the script
and saw an error, it could edit the code and try again while it still had
time.

When the agent stopped or the ten minutes ran out, I collected the script and
whatever files it had saved. A separate grader checked those files and tested
the script on fresh data. Before the experiment, I checked the grader on all
eight tasks using a correct solution and a solution with a known mistake for
each one.

An earlier Goose attempt showed why I needed both the code and the files.
Goose correctly listed the missing trading days. When the grader ran the final
script again, it stopped because the code used an undefined name. I could read
the list, but I couldn't use that script to make a new one.

## What the agents delivered

Each row shows the results of 16 attempts. The columns can overlap because an
agent could save its work before running out of time.

| Agent     | Submitted a script | Delivered all output files | Ran out of time | Passed every check |
| --------- | -----------------: | -------------------------: | --------------: | -----------------: |
| Goose     |                  9 |                          4 |               8 |                  0 |
| OpenCode  |                  7 |                          2 |               9 |                  1 |
| OpenHands |                  8 |                          5 |               1 |                  1 |

Half the attempts ended without a script. In 11 attempts, the agent delivered
all the requested output files. Only four of those sets of files had the right
format.

OpenCode passed 11 of 20 checks on its first attempt at cumulative returns.
Its second attempt passed the task. It reached the time limit, but it had
already saved its script and output. Under the scoring rule I set before the
experiment, the grader checked what was there at the deadline. The submission
passed all 20 checks.

OpenHands passed on its first attempt at measuring how much returns varied
over a moving window of trading days. It passed all nine checks. On its second
attempt it passed three, and the main problem was the output format. Neither
agent passed the same task twice. With just two successful attempts, I
wouldn't use these results to recommend one agent over another.

I grouped the 46 unsuccessful attempts by their main recorded problem. In 16,
the agent made no submission. In 14, the files broke the output rules. In
another 14, time ran out with the work incomplete. Only two had a numerical
error as the main problem. That doesn't mean the other 44 got the math right.
Often there was too little work to check.

## How accurate were the numbers I could check?

I compared submitted values with the reference by date and field, even when an
extra column had caused a failure. This left the grades unchanged.

Of the 6,730 values I could compare, 5,414 matched within the allowed margin
of error. That's **80.45% accuracy on the values I could check**.

Those numbers came from just **10 of 48 attempts**. Together, they covered
only **21.1% of the values I expected** in the files for the data I gave the
agents.

OpenCode is a good example of why that matters. All 997 values I could check
were correct. They came from two attempts and covered just 9.4% of the values
I expected across its 16 attempts.

## What I'd check before using an agent's work

I'd ask for the script, remove one price from a copy of the input and run it
again. Did it flag the missing day? Did it leave the right return blank? Could
my reporting program still read the file?

My study covered one language model and synthetic data. How these agents would
handle historical market data remains an open question. I've shared the
[experiment records][results] and [instructions for checking the saved
work][release]. Grading the same submissions again reproduced all 48 scores.

The next time I see an accuracy score for an AI agent, I'll have one question.

**How much of the work could anyone actually check?**

[results]: https://github.com/RushilJoshi07/gpsaggese.github.io/tree/f18dfc61c2b1d292fbc0286f76792ff2d82a78ec/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/experiments/
[release]: https://github.com/RushilJoshi07/gpsaggese.github.io/tree/d837430/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/experiments/exp2_release

