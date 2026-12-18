---
title: "Do Data Science Agents Notice Bad Data?"
description: "Eight data science agents, four injected data errors: who notices?"
authors:
    - aditik168
    - rkommare
date: 2026-12-18
categories:
    - AI Research
    - Data Science
draft: false
---

TL;DR: The AutoML tools we tested matched or beat the LLM agents on accuracy and
never flagged a single data error, while LLM agent teams caught most of the errors
at 3.7 to 4.8 times the token cost of a single agent.

<!-- more -->

A data science agent takes a dataset and a task description and returns a trained
model. The usual way to compare these tools is a leaderboard: the best test score
wins. A test score has a blind spot, though. If the training data contains a
column that leaks the answer, the leak is also in the test data, and the model
that uses it looks better than the one that removes it.

We wanted to know which tools notice when the data is wrong, and what that costs.

## The Experiment

We gave eight agents the same two tasks:

- **Heart**: predict heart disease from 13 clinical features (303 patients, UCI
  Heart Disease dataset)
- **Taxi**: predict the fare of a New York City yellow taxi trip (10,000 trips from
  September 2026)

Each task came in five versions: a clean one and four with one injected error:

- **Missing values**: 10% of the cells deleted
- **Duplicates**: 10% of the training rows repeated
- **Target leak**: a new column that is a noisy copy of the answer
- **Train-test leak**: 30% of the test rows copied into the training data

The agents covered the main families of tools:

- **AutoML**: AutoGluon and PyCaret, plus a plain scikit-learn baseline
- **LLM agents**: PandasAI, a single AutoGen agent, a single LangGraph agent, and
  two teams of three agents (an analyst, a modeler and a reviewer) built with
  AutoGen and CrewAI

All the LLM agents used the same open-weight model, `gpt-oss-120b`, with the same
prompt. The prompt asked for a data-quality check and a report, but never mentioned
the injected error. A harness kept the test labels hidden and scored every run.
After the 80 runs, we read every report and every final script and recorded
whether the agent reported the error and whether its final model handled it.

## Accuracy Alone Picks the Wrong Winner

On clean data, the AutoML tools came out on top. AutoGluon and PyCaret had the
lowest taxi fare error, \$7.12 and \$7.22, while the LLM agents ranged from \$7.85
to \$9.91. AutoGluon finished in about 7 seconds and used no tokens; the agent
teams took five to six minutes and up to 89,000 tokens per run.

The faulty versions told a different story. The AutoML tools never reported an
error, because they do not write reports, and they trained on whatever they were
given.

![Errors reported and handled by each agent](./UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.blog.md.figs/fig1.errors_reported.png)

- The chart counts the 8 faulty runs of each agent: the AutoML tools and the
  baseline handled only the missing values, which their libraries fill in without
  any warning

The leaks made the problem visible. PyCaret's taxi fare error dropped from \$7.22
to \$0.65 with the leaked column: a 91% improvement that would vanish on any new
trip. AutoGluon improved by about 30% when we copied test rows into its training
data. A leaderboard would have ranked both runs as the best results of the study.

![How much each leak improved the test score](./UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.blog.md.figs/fig2.leak_inflation.png)

- Bars to the right mean the leak made the test score look better than on clean
  data, which signals that the agent used the leaked information

## Teams Noticed, Single Agents Did Not

Among the LLM agents, PandasAI and the CrewAI crew reported 7 of the 8 errors and
the AutoGen team reported 6. The single AutoGen and LangGraph agents reported only
the missing values.

The single agents often saw the leak and did not recognize it. On the taxi task,
the single AutoGen agent computed a correlation of 0.999 between the leaked column
and the fare and kept the column. The LangGraph agent described the same column in
its report as "the strongest predictor".

![Single agents and teams](./UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.blog.md.figs/fig3.single_vs_team.png)

- We compared two pairs with the same model and prompt: AutoGen alone and as a
  team, and a LangGraph agent against a CrewAI crew
- In both pairs, the team with a separate analyst reported three to four times as
  many errors as the single agent
- The teams also used 3.7 to 4.8 times the tokens and were not more accurate on
  clean data
- The teams also had a dedicated analyst role and different step limits, so the
  gain may come from having someone assigned to check the data rather than from
  the number of agents

Catching an error is not the same as handling it. The CrewAI crew found the 18 test
rows copied into the Heart training data and still trained on them. PandasAI found
16 of these rows and removed them from the test set instead, which left 18 patients
without a prediction.

## The Ranking Depends on the Data

We reran the baseline and the AutoML tools on two more random splits. The split
changed the scores more than the choice of tool did: the baseline's Heart score
moved from 0.949 to 0.785 between two splits, while the average Heart scores of the
three tools differed by at most 0.03. No tool ranked first on every split.

![Clean-data score for three train-test splits](./UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.blog.md.figs/fig4.seed_variation.png)

- Each row is one tool and each marker is one split: the spread within a row is
  larger than the gaps between rows

The leaks were the stable part: both leaks improved the score of all three tools on
every split, and PyCaret's leaked taxi error stayed between \$0.58 and \$0.65.

## What This Means

- **Accuracy is not enough to choose a tool**: on faulty data, the highest test
  scores belonged to the agents that used the leaks
- **AutoML is fast and accurate, but silent**: it is the right choice when the data
  has already been checked
- **The value of LLM agents is in checking the data**: their accuracy did not beat
  AutoML, but only they reported and removed duplicates and leaks
- **A dedicated analyst helps**: a team with an analyst role caught several times
  more errors than a single agent, at a higher token cost

The study has limits: one language model, two small datasets and one run per LLM
agent configuration, so the gaps between the LLM agents need confirmation with more
runs.

## Learn More

- The full study, with the scoring rubric and the per-run evidence, is in the
  [paper](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents/paper/paper.pdf)
- The code, the Docker setup and the experiment notebook are in the
  [project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents)
- The paper also includes a separate assessment of the exploratory data analysis of
  PandasAI, Jupyter AI and ChatGPT Advanced Data Analysis, by Rithvik Kommareddy
