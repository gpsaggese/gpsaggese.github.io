---
title: "Comparing Data-Science Agents on Benchmarks with Known Answers: Accuracy, Cost, and What They Lack"
author:
  - name: Dev Shah + Giacinto Paolo (GP) Saggese
    department: "Department of Computer Science"
    organization: "University of Maryland, College Park"
    location: "College Park, MD, USA"
    email: "`dnts5203@umd.edu, gsaggese@umd.edu`{=typst}"
abstract: |
  Agents that write and run code are now routinely applied to data analysis,
  but it is hard to say how well they work: each agent is reported on a
  different benchmark, with its own prompt, model, and scoring, and many
  data-science benchmarks are hard to reproduce. Before building our own
  data-science agent, we need a fair way to measure the existing ones.
  <!-- -->
  This paper describes a harness that runs any agent on four public tabular
  benchmarks with known answers (InfiAgent-DABench, QRData, DA-Code, and
  DABstep), gives every agent the same prompt, the same data, and a private
  working copy, scores each answer with the benchmark's own published rules,
  and records the tokens, cost, and time of every run.
  <!-- -->
  On a fixed sample of 158 tasks, we compare four agents: a minimal
  code-acting agent (smolagents), the agent shipped with DA-Code (DA-Agent),
  an open implementation of DS-STAR (OpenDsStar), all on the same open model,
  and a general-purpose coding agent (Claude Code) on Claude. smolagents
  answers the most tasks on the shared model (68%), DA-Agent costs the least
  per correct answer (\$0.016), and Claude Code matches smolagents (66%) at
  about 13 times its cost per correct answer. The easiest benchmark does not
  separate the agents; multi-step tasks do. Reading the run logs, we find that
  the agents fail on messy values, guessed column names, nested fields,
  unstated sandbox rules, and missing data they do not report.
keywords:
  - data-science agents
  - benchmarking
  - LLM agents
  - data analysis
  - reproducibility
bibliography: references.bib
---

# Introduction

Coding agents changed how software is written because their work can be
checked: a test suite says whether a change is right. Data analysis has no
test suite. A claim about a dataset, such as "the fare grows with distance" or
"the treatment has no effect," cannot be checked against the process that
generated the data, because that process is unknown. The long-term goal of
this project is an agent that does data science the way coding agents write
code, and the main obstacle is exactly this missing verification.

Before building such an agent, we need to know how well the existing ones
work, and today that is hard to tell. Each published data-science agent is
evaluated on a different benchmark, with its own prompt, its own model, and
often its own scoring script, so two reported accuracies are rarely
comparable. A comparison across benchmarks with the same setup for every
agent is the first step, and it is the goal of this milestone: understand and
try the state of the art.

We restrict the problem to **tabular data analysis**: a question in natural
language, one or more data files, and a short answer. Almost every
data-agent benchmark is of this form, and its answers can be checked
automatically, which is the property we need.

The contributions of this paper are:

- **A comparison harness** that runs any agent on four public benchmarks with
  the same prompt, data, and limits, and scores answers with each benchmark's
  own rules (Section III).
- **A fixed, verified task sample** of 158 tasks, with a check that every gold
  answer scores 1 and an empty answer scores 0 (Section III).
- **A scorecard of four agents** with accuracy, confidence intervals, tokens,
  cost per task and per correct answer, and time (Section IV).
- **What the agents lack**, read from the run logs, and **reproducibility
  findings** about the benchmarks and the harness (Sections V and VI).

Section II reviews the benchmarks and agents, Section III describes the
method, Section IV the results, Section V what the agents lack, Section VI the
reproducibility findings, Section VII the limitations, and Section VIII the
next steps.

# Related Work

**Data-analysis benchmarks.** InfiAgent-DABench [@hu2024infiagent] asks
closed-form questions about single CSV files and checks every requested value
in a fixed `@name[value]` format. QRData [@liu2024qrdata] targets statistical
and causal reasoning with data, with numerical and multiple-choice answers.
DA-Code [@huang2024dacode] covers the full data-science workflow, from
wrangling to machine learning, and scores most tasks on the files the agent
writes. DABstep [@egg2025dabstep] asks multi-step questions over business
tables and documentation from a payments company and keeps the answers of its
450 test tasks hidden behind a leaderboard. Each benchmark is usually reported
on its own; this paper runs the same agents on all four with one setup.

**Data-science agents.** Agents differ mainly in how they structure the work.
Minimal code-acting agents, such as the smolagents `CodeAgent`
[@smolagents], write Python as their action. Specialized agents add planning
and verification loops, as DS-STAR does with an explicit plan-verify cycle
[@nam2025dsstar], or ship with a benchmark, as DA-Agent does with DA-Code
[@huang2024dacode]. General-purpose coding agents, such as Claude Code
[@claudecode], were not designed for data analysis but can read files and run
code in a working directory.

**Comparisons of agents.** AgenticDataBench [@agenticdatabench2026] compares
several agent harnesses on data tasks with the same model and reports that no
harness wins in every domain. We follow the same principle, one model for the
agents being compared so that differences come from the agent, and add
confidence intervals, cost per correct answer, and a check of every
benchmark's scorer.

# Method

## Benchmarks and Task Sample

Table I lists the four benchmarks and the tasks used. Each benchmark is
loaded as a list of tasks with a question (including the answer format the
benchmark expects), the data files the agent may read, and the gold answer.

| Benchmark | Tasks used | What it tests | Scoring rule |
|:---|:---|:---|:---|
| DABench | 256 dev | Closed-form questions on one CSV | All requested values match |
| QRData | 411 | Statistical and causal reasoning | Number within 3%, or option letter |
| DA-Code | 69 text-answer | Data-science code | JSON fields; floats within 0.01 |
| DABstep | 10 dev | Multi-step business analysis | Official DABstep scorer |

: Benchmarks and tasks used. {#tbl:benchmarks}

Four choices restrict the tasks. DA-Code has 500 tasks, but only the 71
scored by `compare_text` have a text answer; the rest are scored on CSV files,
plots, or models the agent writes and are left for later work. Two of the 71
(`di-text-026`, `data-sa-061`) ship with only a `README.md` and no data, so no
agent can answer them from the files; we leave them out. DABstep publishes
answers only for its 10 dev tasks, so those are the only ones we can score
locally. InfiAgent-DABench question 734 is skipped because its label repeats
an answer name with two different values, so no answer can match it.

From each benchmark we draw a fixed random sample of 50 tasks (seed 0);
DABstep contributes all 10 of its dev tasks, and DA-Code 48 after the two
tasks without data are removed, for 158 tasks in total. The sample is a
committed list of task ids, so every agent runs on the same tasks.

## Scoring

Every answer is scored with the benchmark's own published rules, so our numbers
are comparable with the original papers. We reimplemented the InfiAgent-DABench,
QRData, and DA-Code rules from their evaluation scripts and vendored the
official DABstep scorer without changes, after checking two independent copies
of it against each other. Before any agent runs, a check confirms for every
sampled task that the data files exist, that the gold answer written as an agent
would write it scores 1, and that an empty answer scores 0.

## Agents and Fair Setup

The comparison has four agents, chosen to cover the main designs: a minimal
code-acting agent (A1, smolagents `CodeAgent`), an agent shipped with a
benchmark (A2, DA-Agent), a general-purpose coding agent (A3, Claude Code), and
a recent specialized agent with planning and verification (A4, OpenDsStar, an
open implementation of DS-STAR).

Every agent gets the same setup:

- **Same prompt.** The question, the list of data files, the allowed libraries,
  and an instruction to end with `FINAL ANSWER: <answer>`. Two parts change
  where an agent's design requires it: agents that return their answer through
  a tool get that instruction instead, and OpenDsStar, whose sandbox preloads
  only pandas, numpy, and scipy and removes import lines, is told those rules
  and to read files with its `load_file` tool (Section V).
- **Same model for A1, A2, and A4.** smolagents, DA-Agent, and OpenDsStar use
  Nemotron 3 Ultra (`nvidia/nemotron-3-ultra-550b-a55b`) through OpenRouter.
  smolagents and DA-Agent ran on its free endpoint; OpenDsStar ran on the paid
  endpoint of the same model after the free one stopped answering. Claude Code
  needs a Claude model; it ran with Claude Sonnet 5 (`claude-sonnet-5`), plus
  small background calls to Claude Haiku 4.5. Its results are a reference,
  not a same-model comparison.
- **Private data.** Each run gets a fresh working directory with copies of the
  task's files, so no run can see another run's work.
- **Step limits.** Each agent keeps the loop it was designed with, capped at
  20 steps for smolagents and DA-Agent, 10 steps of at most 60 seconds of code
  for OpenDsStar, and 30 turns, 10 minutes, and \$1 for Claude Code.
- **No extra context.** Claude Code runs headless through the Claude Agent SDK
  with user settings and project instructions disabled, so every run starts
  from the same state.

## Metrics

For each agent and benchmark we report accuracy with a 95% bootstrap
confidence interval (2,000 resamples), the number of runs that ended in an
error, the tokens per task, the cost per task and per correct answer, and the
mean wall-clock time per task. An error counts as a wrong answer. Cost is
computed from the tokens of each run at the model's OpenRouter rate; runs on
the free endpoint are priced at the paid rate of the same model, so that
agents are compared on what they would cost, and Claude Code's cost is the one
its SDK reports.

# Results

Table II gives the correct answers of each agent per benchmark, and Figure 1
the accuracy with confidence intervals. Table III gives tokens, cost, and
time, and Figure 2 places each agent on accuracy and cost.

| Agent | DABench | QRData | DA-Code | DABstep |
|:---|---:|---:|---:|---:|
| smolagents | 42 | 37 | 24 | 5 |
| Claude Code | 39 | 35 | 25 | 6 |
| DA-Agent | 41 | 33 | 18 | 2 |
| OpenDsStar | 42 | 31 | 20 | 1 |

: Correct answers out of 50 DABench, 50 QRData, 48 DA-Code, and 10 DABstep tasks; in total, 108, 105, 94, and 94 of 158 (68%, 66%, 59%, and 59%). smolagents, DA-Agent, and
OpenDsStar use Nemotron 3 Ultra; Claude Code uses Claude Sonnet 5. No run of
the three Nemotron agents ended in an error; two Claude Code runs did.
{#tbl:results}

![Accuracy of each agent per benchmark, with 95% bootstrap confidence
intervals.](figures/accuracy_by_benchmark.png){#fig:accuracy width=100%}

| Agent | Tokens/task | \$/task | \$/correct | s/task |
|:---|---:|---:|---:|---:|
| smolagents | 47k | 0.019 | 0.028 | 93 |
| Claude Code | 282k | 0.249 | 0.374 | 64 |
| DA-Agent | 23k | 0.010 | 0.016 | 66 |
| OpenDsStar | 28k | 0.013 | 0.022 | 57 |

: Tokens, cost, and mean time per task over all 158 tasks. Costs of the free
Nemotron runs are at the paid rate of the same model; the actual spend was
\$0 for smolagents and DA-Agent and \$2.09 for OpenDsStar.
{#tbl:cost}

![Share of the 158 tasks answered correctly against cost per correct answer
(log scale).](figures/accuracy_vs_cost.png){#fig:cost width=100%}

Four observations follow.

**On the same model, the simplest agent is the most accurate.** smolagents,
which only writes and runs Python in a loop, answers 108 tasks, against 94 for
both DA-Agent and OpenDsStar. The planning and verification loop of
OpenDsStar does not pay off here; its sandbox costs it tasks instead
(Section V).

**The easiest benchmark does not separate the agents.** On InfiAgent-DABench,
all four agents score between 78% and 84%, and their confidence intervals
overlap almost entirely. The differences appear on QRData, DA-Code, and above
all DABstep, where tasks need several files, a manual, and many steps:
smolagents and Claude Code solve 5 and 6 of the 10 tasks, DA-Agent and
OpenDsStar 2 and 1. A benchmark of single-file questions alone would call
these agents equal.

**Accuracy and cost are separate axes.** DA-Agent is the cheapest per correct
answer (\$0.016), because it uses the fewest tokens; smolagents costs 71% more
per correct answer but answers 14 more tasks. DABstep drives the cost:
smolagents uses about 246k tokens per DABstep task against 15k on DABench.

**A stronger model buys little here, at a high price.** Claude Code on Claude
Sonnet 5 answers 105 tasks, within the noise of smolagents on Nemotron, at
about 13 times the cost per correct answer. Because agent and model change
together, this does not say which matters more; running all agents on one
paid model separates them (Section VIII).

# What the Agents Lack

We read the logs of the wrong answers. The categories below are what we saw;
counting them over all runs is the next step.

- **Messy values.** Numbers with thousands separators (`26,337`) or percent
  signs were read as text, so means and comparisons failed or answered the
  wrong row.
- **Guessing the schema.** Code used columns that do not exist (`merchant_name`
  for `merchant`, `Country` for `Country/Territory`) instead of reading the
  column list first.
- **Nested values.** List-valued fields, such as `aci` in DABstep's
  `fees.json` (`['C', 'B']`), broke `unique()` and matching.
- **Long, multi-file tasks.** DABstep needs a manual plus several files; all
  agents score lowest and spend the most tokens there.
- **Unstated environment rules.** OpenDsStar's sandbox deletes import lines,
  so `from scipy import stats` left `stats` undefined, and a blocked call such
  as `open()`, `__import__`, or `locals()` ends the task at once instead of
  returning an error the agent can fix. Telling the agent these rules cut such
  failures but did not remove them: the model still wrote `stats.` now and
  then, and asked for `re`, which the sandbox lacks.
- **Not saying "I cannot answer".** On a DA-Code task shipped without its data,
  OpenDsStar tried 20 file names over its 10 steps, and one Claude Code run
  answered from memory of the public dataset. No agent reported that the data
  was missing.

The last two point to the same gap: the agents do not check what their
environment and data allow before they act, and they do not stop when a task
cannot be done.

# Reproducibility Findings

Building and running the harness surfaced problems that affect any comparison
of agents on these benchmarks.

- **A malformed label.** InfiAgent-DABench question 734 lists the same answer
  name twice with different values. The official script turns the label into a
  dictionary, which silently keeps only the last value of each name, so the
  question is scored against part of its own answer.
- **Data that is hard to get, or missing.** The DA-Code GitHub repository holds
  the data of only 62 of its 500 tasks; the rest is a 3.4 GB archive on Google
  Drive, whose download command in the README now returns HTTP 403. Two
  text-answer tasks have no data at all.
- **Hidden answers.** DABstep keeps about 98% of its answers hidden, so a local
  evaluation is limited to 10 tasks unless results are submitted to its public
  leaderboard.
- **A shared prompt can be unfair.** Our first prompt told every agent it could
  use statsmodels and scikit-learn. OpenDsStar's sandbox has neither, so it
  wrote code that could not run. A fair comparison states, per agent, what its
  environment provides.
- **Infrastructure failures look like wrong answers.** An account usage limit
  made 72 Claude Code tasks fail within two seconds each, and the free
  endpoint of Nemotron later returned "not found" for every call. Without
  inspecting the errors, these would read as 0% accuracy. The harness now
  checks the settings before a run, stops after five failures in a row or on a
  quota error, records only real errors as errors, and can rerun only the
  failed tasks. Reported accuracy should always come with the count of runs
  that ended in an error.

# Discussion and Limitations

- **Claude Code runs a different model.** It is compared with agents on
  Nemotron, so its row mixes agent and model.
- **Free and paid endpoints.** OpenDsStar ran on the paid endpoint of the same
  model as smolagents and DA-Agent; the provider and serving setup may differ.
- **Small samples.** With 50 tasks per benchmark, confidence intervals are
  about ±12 points; with 10 DABstep tasks, about ±30. Most pairwise
  differences per benchmark are within the noise.
- **Partial benchmarks.** DA-Code is limited to its text-answer tasks and
  DABstep to its dev tasks, so neither result represents the whole benchmark.
- **One run per task.** Agents are not deterministic; repeated runs would show
  how much accuracy varies from run to run.
- **Failure categories are not counted yet.** Section V lists what we saw in
  the logs, not how often each failure occurs.

# Conclusion and Next Steps

A harness that runs every agent with the same prompt, data, and limits, scores
each benchmark with its own rules, and records cost per run makes
data-science agents comparable. On 158 tasks, a minimal code-acting agent is
the most accurate on a shared open model, the agent shipped with DA-Code is
the cheapest per correct answer, and a general-purpose coding agent on a
stronger model matches the best accuracy at about 13 times the cost. Only the
multi-step benchmark separates the agents clearly.

The next steps are to count the failure categories over all runs, to run all
four agents on one paid model so that agent and model can be separated, and
to extend the comparison to prediction and robustness tasks and to causal
structure (task groups 2 and 3). The categories of Section V then scope the
agent we build.

The code is in `research/agentic_data_science/bakeoff/`. The results in this
paper can be reproduced with:

```
download_benchmarks.py --download
download_benchmarks.py --check
run_benchmarks.py --agents smolagents,da_agent,open_ds_star
run_benchmarks.py --agents claude_code
run_benchmarks.py --update-prices
run_benchmarks.py --summary
```
