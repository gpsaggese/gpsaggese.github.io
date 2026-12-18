---
title: "Do Agent Leaderboards Agree? Lessons from 17,735 Published Results"
draft: true
authors:
    - rahulcs6104
    - Yashu16
    - AksshajErigisetty
    - gpsaggese
date: 2026-12-17
description:
categories:
    - AI Research
    - Data Science
---

TL;DR: Of four agent leaderboards, only SWE-bench and GAIA share enough models for a
usable comparison, and they rank those models only moderately alike.

<!-- more -->

## Four Leaderboards, Four Scoring Systems

Agent benchmarks now cover several kinds of work, and each one publishes its own
leaderboard:

- **SWE-bench**: the agent edits a Python repository to resolve a real GitHub
  issue, and the score is the fraction of issues resolved
- **GAIA**: questions that need web browsing, reasoning and tools, scored by
  accuracy
- **MLE-bench**: Kaggle competitions, scored by the fraction of competitions in
  which the agent earns at least a medal
- **DSBench**: data analysis tasks scored by accuracy, and data modeling tasks
  scored by the Relative Performance Gap

The leaderboards also name the same model in different ways. Claude 3.7 Sonnet
appears as `claude-3-7-sonnet`, `claude-37-sonnet` and `claude-3.7-sonnet`. To
pick a model for data science work, you have to read several leaderboards that
were never meant to be compared.

We asked three questions:

- Do the benchmarks rank the same models the same way?
- Within one benchmark, are rankings stable from easy to hard tasks?
- Can a published result be reproduced with free resources only?

The details are in
[`paper/paper.pdf`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/paper.pdf).

## One Table, a Source for Every Row

We collected the published results of the four benchmarks into one table of
17,735 rows. Every row keeps the URL, revision and date of its source, and the
snapshots are committed, so the table rebuilds offline even after a leaderboard
changes.

A map of 45 aliases turns model names into one canonical name per model. Some
aliases apply to one benchmark only: on DSBench, a bare "Claude" means a specific
version, while on GAIA it does not. Two releases of the same model under one name,
such as the June and October 2024 Claude 3.5 Sonnet, stay separate.

The first finding came before any statistics. Only 27 models have a score on at
least two of the four benchmarks, 7 on at least three, and a single model, GPT-4o,
on all four. Most GAIA results name no model at all.

## A Coding Rank Is a Weak Guide to a Tool-Use Rank

We compared the benchmarks with Spearman's rank correlation, which is 1 when two
benchmarks put the shared models in the same order and 0 when the orders are
unrelated. For each pair, we kept the best published score of each model and
computed a 95% bootstrap interval.

![Pairwise rank correlations between the four benchmarks](./benchmarking_agents.blog.figs/fig1.correlation.png)

Each cell shows the correlation and the number of shared models:

- **SWE-bench and GAIA** share 21 models and agree moderately, with a correlation
  of 0.46 and an interval from 0.03 to 0.74
- **The pairs with MLE-bench** have higher estimates (0.75 and 0.70), but with 7
  and 5 shared models their intervals include zero, and the GAIA and MLE-bench
  estimate turns negative when the median score replaces the best one
- **The pairs with DSBench** share 2 or 3 models, too few to estimate

The scatter plot shows where SWE-bench and GAIA disagree.

![Best score per model on SWE-bench Verified and GAIA test](./benchmarking_agents.blog.figs/fig2.swe_gaia_scatter.png)

The best published score of `gpt-4.1` is 0.40 on SWE-bench Verified but 0.83 on
GAIA test. `deepseek-v3.2` (0.70 against 0.37) and `claude-4.5-haiku` (0.67 against
0.24) show the opposite gap. A model that ranks high on coding tasks can rank low on
tool-using question answering.

## Easy and Hard Tasks Rank Models Alike

GAIA has three difficulty levels, and MLE-bench reports low, medium and high
complexity. Within each benchmark, we ranked the models at every level and
compared the rankings:

- **GAIA validation**: 52 models, correlations from 0.91 to 0.96
- **GAIA test**: 371 model names (some are free-text labels), correlations from
  0.89 to 0.95
- **MLE-bench**: 12 models, correlations from 0.95 to 0.98

Inside one benchmark, the order of the models changes little from easy to hard
tasks.

## Rerunning a Published GAIA Result for Free

The target was a 2024 GAIA submission, "HuggingFace Agents + Llama3-70B", which
answered 16 of 53 level-1 validation questions (30.2%).

The same model was not available for free. Groq shut down Llama 3.3 70B for free
accounts in August 2026, and free Hugging Face accounts receive no inference
credits. We therefore ran `gpt-oss-120b` on the free tier of Groq, in a
`smolagents` code agent with web search, page reading and Python. The agent has no
tool to read attachments, so we dropped the 11 questions with one and drew 20 of
the remaining 42 with a fixed seed. The official GAIA scorer graded the answers.

![Published GAIA result and our adapted audit, with 95% intervals](./benchmarking_agents.blog.figs/fig3.audit.png)

The agent answered 2 of 20 questions: 10%, with a 95% interval from 2.8% to 30.1%.
The published result has an interval from 19.5% to 43.5%, so the two intervals
overlap. Two kinds of failure occurred, and both stayed in the score:

- **Rejected generations**: the provider rejected 48 generations over 13 of the 20
  questions, almost all for invalid structured output
- **Context limit**: one question exceeded the request context limit

This is an adapted audit, not a replication:

- **Setup**: the model, framework, prompts and tools all differ
- **Questions**: we excluded questions with attachments, while the published score
  covers all 53
- **Independence**: some of the 20 questions were used while we debugged the
  setup

The gap measures our free-tier setup end to end. It does not show that the
published result is wrong.

## What to Do in Practice

- **Check the overlap first**: before trusting a cross-benchmark claim, count the
  models that the two leaderboards share
- **Do not read one benchmark as another**: a strong SWE-bench rank says little
  about GAIA, and the reverse
- **Compare ranks, not scores**: resolved rate, accuracy and medal rate measure
  different outcomes
- **Report the setup of a rerun**: a free-tier rerun can differ from the original
  in model, tools and questions, and each change can move the score

## Limits of the Results

- **Small overlap**: only SWE-bench and GAIA share enough models, so for MLE-bench
  and DSBench the published leaderboards are too small for a conclusion
- **Best agent per model**: keeping the best submission compares the strongest
  published scaffold of each model, not the model alone
- **Correlation**: a correlation describes how two rankings relate, not a common
  underlying skill

More shared models, from leaderboards that record the model of every submission,
would most improve the answer to the first question.

## Further Reading

- Our work:
    - The paper, with the methods, all the results and the limitations:
      [`paper/paper.pdf`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/paper.pdf)
    - The code, data snapshots, notebooks and tests:
      [project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents)
- References:
    - Jimenez et al.,
      [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770)
      (2024)
    - Mialon et al.,
      [GAIA: a Benchmark for General AI Assistants](https://arxiv.org/abs/2311.12983)
      (2023)
    - Chan et al.,
      [MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering](https://arxiv.org/abs/2410.07095)
      (2024)
    - Jing et al.,
      [DSBench: How Far Are Data Science Agents from Becoming Data Science Experts?](https://arxiv.org/abs/2409.07703)
      (2024)
