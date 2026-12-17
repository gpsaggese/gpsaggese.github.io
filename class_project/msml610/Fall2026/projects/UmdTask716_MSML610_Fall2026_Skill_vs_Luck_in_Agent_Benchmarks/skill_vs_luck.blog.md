---
title: "Is the Top Coding Agent Really the Best? Skill and Luck on a Leaderboard"
draft: true
authors:
  - prathambharati
  - Shraddhac-14
date: 2026-12-16
description:
categories:
  - Machine Learning
  - LLM
---

TL;DR: On a leaderboard of 173 coding agents, 18 cannot be told apart from the
leader, and only 2 of 30 records clearly beat the record before them.

<!-- more -->

## One Task Separates Two Neighbors

SWE-bench Verified is a public benchmark for coding agents. Each agent tries to
fix the same 500 real issues from open-source Python projects, and its score is
the share that it fixes.

The typical gap between two neighbors on the leaderboard is 0.2 points, which is
1 task out of 500. An agent that fixes one more task can be better, or it can be
luckier. Three kinds of luck can enter a score:

- **Task luck**: another set of 500 issues would give another score
- **Run luck**: an agent that samples its answers can solve a task in one run and
  fail it in the next
- **Selection luck**: when a team tries many versions and reports the best one,
  part of the best score is chance

We measured all three. This post covers the main results, and the details are in
[`paper/paper.pdf`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask716_MSML610_Fall2026_Skill_vs_Luck_in_Agent_Benchmarks/paper/paper.pdf).

## What We Used

- **A public leaderboard**: the results of 173 agents on each of the 500 tasks of
  SWE-bench Verified
- **Repeated runs**: 6 open coding models that we ran several times on two sets of
  short Python problems, HumanEval+ and MBPP+
- **Prompt variants**: 20 versions of the prompt for one small model

We also committed 35 predictions to our repository before the analyses that test
them. Of these, 22 held and 13 did not.

## The Top Is a Crowd

The leader fixes 79.2% of the tasks. With another set of similar tasks, it could
plausibly score anywhere from 75.6% to 82.6%. A typical score on the leaderboard
is known to about 4 points either way.

![Scores of the top 25 agents with their 95% intervals](./skill_vs_luck.blog.figs/fig1.leaderboard.png)

Each dot is the score of an agent, and each line is its range. The shaded band is
the range of the leader, and the ranges of the other 24 agents all overlap with it.

All the agents face the same tasks, so we also compared them task by task, which
is a more sensitive test than looking at the overlap. After accounting for the
number of tests:

- None of the 172 pairs of neighbors can be told apart
- 18 agents cannot be told apart from the leader
- 500 tasks can settle only gaps of about 5.4 points or more, and a gap of 1 point
  would need about 14,700 tasks

A recent study by [Liu et al.](https://arxiv.org/abs/2609.17394) also separates
none of the neighbors in the top 30.

## One Record Says Little, Thirty Say a Lot

Between October 2023 and December 2025, 30 records took the top score from 4.4% to
79.2%. We tested each one against the record that it broke.

![The records of SWE-bench Verified over time](./skill_vs_luck.blog.figs/fig2.records.png)

Only 2 of the 30, in green, can be told apart from the record before. Each of the
last 27 is within the noise of the previous one. Together, those 27 still add 46.6
points, and the last record is far above the first.

The progress is real, but a single new record on 500 tasks is weak evidence of it.

## Run It Again, Get Another Answer

Language models usually sample their answers, so the same model can solve a
problem once and fail it the next time. SWE-bench Verified publishes one result per
agent and task, so we measured this effect on our own runs.

![Task part and run part of the variance](./skill_vs_luck.blog.figs/fig3.run_luck.png)

Each bar is the variance of one result on HumanEval+, split into the part that
comes from the task (blue) and the part that comes from the run (orange). The
figure shows three of the models, with a single attempt (`one_shot`) and with a
second attempt after an error (`repair`). Over all 6 models and both benchmarks,
the run accounts for 28% to 53% of the variance. These runs use a temperature of
0.8, which makes the answers fairly random. At 0.2, the part of the run falls to 15%
to 21% on HumanEval+.

This is enough to swap two close models. In 5 runs on HumanEval+ with a single
attempt, CodeQwen 7B was anywhere from 2.4 points behind OpenCoder 8B to 6.1 points
ahead of it. A leaderboard with one run per model puts our 6 models in the same
order as all the runs together 89% of the time on HumanEval+, and only 44% of the
time on MBPP+.

## The Ranking Carries Over, the Score Does Not

We compared 18 models on HumanEval+ and MBPP+. Both benchmarks put them in almost
the same order, with a rank correlation of 0.98.

The scores are on different scales, though. Of the 7 chat models, 6 score 14 to 21
points more on HumanEval+ than a typical model with the same MBPP+ score. One
benchmark is a good guide to the order on the other, and a poor guide to the score
of a given model.

## The Best of 20 Looks Better Than It Is

[Singh et al.](https://arxiv.org/abs/2504.20879) show that some providers test many
private versions of a model on a chat leaderboard and can publish only the best
score. We measured what such a selection does on a small scale: we picked the best
of 20 prompts on half of the tasks, and scored it on the other half. On average, the
winner lost 5.1 points on HumanEval+ and 2.5 points on MBPP+.

When the candidates are similar, a simple correction works. It estimates the noise
from the differences between the candidates, and subtracts what the best of them is
expected to gain by chance. The corrected score was, on average, within 1 point of
the score on new tasks for every number of prompts that we tried.

The same correction subtracts too much on a leaderboard, where the agents differ a
lot. None of the six corrections that we tested was within 1 point there.

## What to Do in Practice

- **Reading a leaderboard**: on 500 tasks, treat agents within about 5 points as
  tied, unless a task-by-task test separates them
- **Comparing two agents**: use the same tasks for both, and run each one more than
  once
- **Picking the best of many versions**: score the winner on tasks that were not
  used to pick it
- **Publishing a score**: add its range, the number of runs, and the number of
  versions that were tried

Our code has one function that builds such a report from a table of results,
`report_agent_scores()` in
[`skill_vs_luck_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask716_MSML610_Fall2026_Skill_vs_Luck_in_Agent_Benchmarks/skill_vs_luck_utils.py).
For each agent, it gives the score and the rank with their ranges, the chance of
being first, a test against the next agent, and the number of tasks that would
settle the gap.

## Limits of the Results

- We could not measure run luck on SWE-bench Verified, since it has one result per
  agent and task
- Our repeated runs use small models (1.3 to 8 billion parameters) that write short
  functions, so larger agents can behave differently
- The selection test uses prompts for one small model, not complete agents

The agents at the top may well differ in skill. With 500 tasks and one result for
each, the leaderboard cannot show it yet.

## Further Reading

- Our work:
  - The paper, with the methods, all the results, and the limitations:
    [`paper/paper.pdf`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask716_MSML610_Fall2026_Skill_vs_Luck_in_Agent_Benchmarks/paper/paper.pdf)
  - The code, the notebooks, and the tests:
    [project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask716_MSML610_Fall2026_Skill_vs_Luck_in_Agent_Benchmarks)
- References:
  - Jimenez et al.,
    [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770)
    (2024)
  - Miller,
    [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024)
  - Liu et al.,
    [Coding Agents Have Converged](https://arxiv.org/abs/2609.17394) (2026)
  - Singh et al.,
    [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) (2025)
