---
title: "When Two Verifiers Fall for the Same Wrong Answer"
draft: true
authors:
    - sahilm97
date: 2026-12-15
description:
categories:
    - AI Research
---

TL;DR: Two verifiers often rank the same wrong answer above the correct ones,
and how many of these mistakes a step-scoring verifier shares with a partner
depends on how its step scores are summarized.

<!-- more -->

# When Two Verifiers Fall for the Same Wrong Answer

A simple way to get better answers from a language model is to ask it several
times and keep the best answer. A second model, called a verifier, scores every
candidate, and the candidate with the highest score is returned. This is
best-of-N selection.

This selection misses many correct answers. In the verifier scores released with
[Weaver](https://arxiv.org/abs/2506.18203) for MATH-500 and Llama 3.1 8B, a draw
of 25 answers has a correct one 95.1% of the time. The best single verifier
returns a correct one 74.5% of the time. In the gap of about 20 points, the
right answer was there, and a wrong one got the top score.

## Why a Second Verifier May Not Help

The usual fix is to combine several verifiers and hope that their errors cancel.
Under selection, a wrong answer wins only when it outranks every correct answer,
so a pair of verifiers fails when both put the same wrong answer at the top. I
call this co-fooling.

Here is a made-up example with five answers to one problem. Rank 1 is the answer
that a verifier likes best, and a pair returns the answer with the lowest sum of
ranks.

| Answer | Correct | Rank by A | Rank by B | Rank by C |
| :----- | :------ | :-------- | :-------- | :-------- |
| 1      | Yes     | 2         | 3         | 2         |
| 2      | Yes     | 3         | 2         | 3         |
| 3      | No      | 1         | 1         | 5         |
| 4      | No      | 4         | 5         | 1         |
| 5      | No      | 5         | 4         | 4         |

Each verifier alone returns a wrong answer. A and B return the same one, answer
3, so adding their ranks still returns answer 3. A and C are fooled by different
answers, and adding their ranks returns answer 1, which is correct.

## What I Measured

The measurements use two sources of data:

- **Released scores**: the verifier scores published with Weaver, for 4
  benchmarks and 2 generators, with 100 answers per problem and 13 or 21
  verifiers per file
- **Two new runs**: 192,000 answers from Llama 3.1 8B to two disjoint sets of
  500 MATH problems, scored by two outcome verifiers and one process verifier

An outcome verifier reads the whole answer and returns one score. A process
verifier scores each step of the reasoning, so its step scores have to be
summarized. I compare two summaries: the mean of the step scores and the score
of the last step.

## Outcome Verifiers Share Their Mistakes

On the released scores, take the draws of 25 answers in which one outcome
verifier picks a wrong answer although a correct one is present. A second
outcome verifier ranks that pick above every correct answer in 49.6% of these
draws. In an exploratory check, used alone on the same draws, it picks a correct
answer in 28.2% of them, against 34.1% when its scores are shuffled among the
answers of the problem with the same label.

The next figure has six groups of pairs of verifiers. It counts how often two
verifiers both place the same wrong answer in their top 10%, as a multiple of
what independent verifiers would do.

![Mean lift over independence of six groups of verifier pairs on the Weaver scores](./tailcofool.blog.md.figs/fig1.lift_by_group.png)

Three things stand out:

- **Outcome pairs share the most**: pairs of outcome verifiers share top wrong
  answers 3 to 5 times as often as independent verifiers, and pairs with a
  process verifier about 1.5 times as often
- **Another base model is not enough**: verifiers trained with the same recipe
  on base models of different families (5.10) share as much as verifiers
  fine-tuned from the same reward model (4.97)
- **The pattern is an association**: one group of outcome verifiers with the
  same base model shares fewer top wrong answers than chance (0.69), and the
  three process verifiers have one base model, so these scores cannot separate
  the way of scoring from that base model

## A Test Fixed in Advance

The pattern above was found by looking at the data. The first run has 256
answers to each problem of MATH-500, and I wrote the expected results in the
code before the process verifier had scored any of them. An outcome verifier
with the process verifier, read by the mean of its step scores, shares top wrong
answers 1.68 times as often as independent verifiers, against 5.68 times for the
two outcome verifiers.

All 8 planned comparisons held, and 6 of the 7 planned upper bounds: a shuffle
that breaks up the shared mistakes still gained 2.3 points, above the limit
of 2. Alone, the process verifier selects better than the weaker outcome
verifier (62.9% against 53.6% at 25 samples), a condition added before any
score was read.

## One Verifier, Two Ways to Read It

On the same run I compared the two summaries of the step scores, as an
exploration. Read by its last step, the process verifier selected better alone
(+1.6 points at 25 samples), shared more top wrong answers with the outcome
verifiers, and gained less from each of them.

Before the 500 problems of the second run were drawn, I recorded the prediction
that each of the three patterns would repeat. The next figure has the shared
mistakes on these new problems.

![Shared top wrong answers of the two outcome verifiers, and of an outcome verifier with the process verifier read two ways, on the new problems](./tailcofool.blog.md.figs/fig2.shared_mistakes_by_reading.png)

The prediction on the shared mistakes held. Read by its last step, the process
verifier shares top wrong answers with the outcome verifiers 2.85 times as often
as independent verifiers, and read by the mean 1.76 times.

The last figure has the change in accuracy on the new problems, at 25 samples,
when an outcome verifier joins the process verifier.

![Change in accuracy when an outcome verifier joins the process verifier, for the mean and for the last step, on the new problems](./tailcofool.blog.md.figs/fig3.partner_gain.png)

- **A partner helps the mean more**: as predicted, the gain from adding an
  outcome verifier is larger for the mean than for the last step, by 1.73 points
  with the small verifier and by 2.28 points with the large one
- **A gain can be negative**: the large verifier lowers the accuracy of the last
  step by 1.63 points, and its gain for the mean (+0.65 points) has an interval
  that includes 0
- **One prediction failed**: alone, the last step is not clearly better than the
  mean, with 63.1% against 62.5% and an interval of the difference from -0.52 to
  1.67 points

## What the Results Do Not Show

- **A consistent excess over correlation**: on the released scores, a benchmark
  fitted to the correlation of the scores gives 32.1% of overlap for the outcome
  pairs, against 34.8% observed, with gaps in both directions, and on the first
  run the two outcome verifiers share less than this benchmark, where I had
  expected more
- **A general rule**: the comparison of the two summaries rests on one process
  verifier, one generator, and two related partners, and all the results are
  associations
- **A gain that transfers**: on the released MATH-500 file of the same
  generator, adding the large outcome verifier to the mean of the same process
  verifier lowers the accuracy by 3.4 points

## What to Take From This

- **Test a score with its partner**: judge a candidate verifier alone, with its
  intended partner, and under more than one summary of its scores
- **Measure the gain on labeled problems**: on the released scores, a direct
  measurement forecasts the gain of a pair with a mean absolute error of 0.88
  points, against 1.31 points for the best of the tested regressions

The paper, the code, and the result tables are in the project directory
[`UmdTask949_MSML610_Fall2026_Test_Time_Search_Overfitting`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask949_MSML610_Fall2026_Test_Time_Search_Overfitting).
