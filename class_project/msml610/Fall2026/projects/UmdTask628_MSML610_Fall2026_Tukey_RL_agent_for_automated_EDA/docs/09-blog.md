---
title: "Tukey: What an Agent Learned About Causal Graphs and What It Did Not"
draft: true
authors:
    - Kytamnh
    - Anirudh-Ka
    - Rayhanpatel
date: 2026-12-10
description:
categories:
    - Causal AI
---

TL;DR: We trained an agent to find causal graphs by running statistical tests:
it beat the hand-written rule it learned from, two classical methods still beat
it, and we could not show that it learned to pick better tests.

<!-- more -->

## The Question Behind Tukey

Picture a spreadsheet with eight columns and one question: which columns cause
which? A correlation table cannot tell you. If two columns move together, the
first might drive the second, the second might drive the first, or a third might
push both.

An analyst asks the data pointed questions, one at a time, and then commits to a
causal graph: a set of arrows from causes to effects. Tukey is our attempt to
train an agent to work the same way. This post summarizes our paper, limits
included.

## Why We Train on Graphs We Make Up

On real data nobody knows the true graph, so nobody can grade an answer. We get
around that by making our own data: every table is sampled from a random graph
with random weights and noise, from one of 13 families of generators.

Since we built the graph, every answer can be scored exactly. The score has two
halves: how far the proposed graph is from the one the data can identify, and
how well it predicts rows the agent never saw. The true graph scores 0 and an
empty graph scores -1.

## What the Agent Sees and Does

The agent sees only the training rows and the answers to its own questions,
never the hidden graph or the held-out rows. A question is a call to a
statistical tool, such as an independence test ("are A and B still related once
we know C?"), a regression or a direction test.

Questions are not free: the agent may ask about as many as a hand-written
baseline rule usually needs on graphs of the same size. We call the agent the
policy, and it has two parts:

- **Tool chooser**: picks the next call or stops
- **Graph decoder**: turns the evidence into a graph without loops

The policy first copies the baseline rule (behaviour cloning), then improves by
trial and error with the score as its reward (REINFORCE).

## Ahead of the Rule, Behind the Classical Methods

For the main test we set aside 600 sealed graphs: generated once, kept out of
development and evaluated once, after the code was frozen. Five independently
trained copies of the policy (five seeds) score -0.275 on average, against
-0.413 for the scripted rule they were cloned from. That puts the policy 0.138
ahead, with a 95% interval of [0.125, 0.151], and all five seeds beat the rule.
One qualification: the policy worked under a call budget and the rule did not.

Beating the rule is not the same as beating established causal-discovery
methods. On the same graphs GES and DirectLiNGAM score higher than the policy,
and PC is close behind it:

| Method                 | Score  |
| :--------------------- | :----- |
| DirectLiNGAM           | -0.184 |
| GES                    | -0.211 |
| Tukey policy (5 seeds) | -0.275 |
| PC                     | -0.296 |
| Scripted rule          | -0.413 |

## Where the Gain Comes From

The idea behind the project is that reinforcement learning can teach an agent to
choose better tests. We tested that with a control: the tool chooser stays
exactly as it was copied from the rule, and only the decoder is trained. On 600
validation graphs the control improves on the rule by +0.137 and the full recipe
by +0.141.

So the decoder accounts for almost all of the gain. The results indicate that
the policy learned to build a better graph from the evidence it collects. A gain
from learned test selection is not shown.

## Beyond the Main Task

We then ran the policies on 22 more sealed suites of 200 graphs each, with
larger graphs, other generators, other graph shapes and hidden common causes. Of
the 19 suites that have a score, the policies are above the scripted rule on 17
or 18 and below GES on 15 or 16.

Transfer was uneven:

- **Size**: graphs with 10, 12 or 15 variables change the score by at most 0.03
- **Nonlinear data**: the largest drop, 0.10 to 0.14
- **Chains**: the scripted rule gains 0.20 there and beats every policy

People learn the easy cases first, so we also tried a curriculum of four stages,
from small graphs with one noise type to graphs of up to 10 variables. Compared
with the same number of updates spent on the last stage alone, it is ahead on 9
of the 19 suites, not distinguishable on 8 and behind on 2. The gains are small:
+0.024 on the main suite and +0.065 on chains, the largest.

Simulated data can hide shortcuts. Variance tends to grow along the causal
order, so sorting the columns by variance gets many arrows right without any
causal reasoning ([Reisach et al., 2021](https://arxiv.org/abs/2102.13647)). We
standardize every column to remove that signal, and we found no use of the
shortcuts we tested.

One warning: on the main suite, in 24% to 26% of the graphs a policy predicts
held-out rows almost as well as the true graph while its own graph is wrong in 3
or more places. Good prediction alone would not reveal those errors.

## Real Data: Every Method Scores Low on Sachs

For real data we used protein-signalling measurements from
[Sachs et al. (2005)](https://doi.org/10.1126/science.1105809): 11 proteins and
phospholipids measured in 853 cells. Two published reference graphs exist, with
17 and 20 edges, and they disagree, so we report agreement with each reference
and do not call it accuracy.

Every method agrees poorly with both. Skeleton F1 compares the connections a
method finds with those of a reference, without their direction, and 1 is a
perfect match. It is 0.45 to 0.58 against the 17-edge reference and 0.33 to 0.46
against the other. On 200 simulated graphs of the same size the same methods
reach 0.71 to 0.87.

The methods that do best in simulation lose the most: GES falls from 0.86 to
0.52 and DirectLiNGAM from 0.87 to 0.52. Sachs cannot tell the methods apart:
every method is 15 to 17 edge errors away from the 17-edge reference, and an
empty graph is 17 away.

## What Is Still Open

- **Test selection**: whether it helps on any other task
- **Classical methods**: why GES and DirectLiNGAM stay ahead
- **Messy data**: missing values, drift and mixed data types are not part of our
  results
- **Human-level analysis**: we made no comparison with a human analyst

## Where to Find the Details

The code, the results and the documents are in the project folder:

- [`paper/paper.tex`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask628_MSML610_Fall2026_Tukey_RL_agent_for_automated_EDA/paper/paper.tex):
  the paper that this post summarizes
- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask628_MSML610_Fall2026_Tukey_RL_agent_for_automated_EDA/README.md):
  the Quick Start, from Docker to the notebooks
- [`tukey.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask628_MSML610_Fall2026_Tukey_RL_agent_for_automated_EDA/tukey.example.ipynb):
  the stored results, cell by cell
- [`docs/01-overview.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask628_MSML610_Fall2026_Tukey_RL_agent_for_automated_EDA/docs/01-overview.md):
  a plain-language overview with a glossary
