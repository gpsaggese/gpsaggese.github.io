---
title: "We Broke Our Data on Purpose. Here's Who Noticed."
description:
    "What a reviewer agent catches in data science pipelines: it did not make
    ours more accurate, but it caught broken data and leaked features that other
    systems missed."
authors:
    - Under-the-stars
    - LinuTeresa
    - gpsaggese
date: 2026-11-15
categories:
    - AI Research
draft: true
---

**TL;DR:** A reviewer agent did not make our data science pipeline more
accurate, but it caught every impossible value we planted and flagged the strong
leaked columns that made other systems, AutoGluon included, report a fake
near-perfect score, though it missed a weaker one.

<!-- more -->

Our multi-agent pipeline beat AutoGluon at predicting heart disease, 88% F1
against 73%. We were ready to write it up as a win.

Then we looked at the test set. It had 61 rows. The two systems had used
different splits, and we had picked the winning model by F1 on that same test
set. The win was not real, and we had to rerun the whole project to find out
what was.

## Why this matters

Agent frameworks promise reliability, and many write-ups prove it with one
impressive score. But a score only tells you how a system did on one dataset on
one day. A reliable system notices when something is wrong with its inputs and
says so before it reports a number you might act on. That is what we set out to
measure, and it turned out to be harder to pin down than accuracy.

## What we tested

The question: does an AI pipeline with a built-in quality checker give more
reliable results than a plain one-pass pipeline, especially when the data is
messy?

We built the pipeline as a [LangGraph](https://www.langchain.com/langgraph)
graph with five steps: plan, explore the data, train models, review, write a
report. The review step is the interesting one. It checks the work and can send
the graph back to an earlier step instead of moving on.

We compared it with a single-pass version, with the same graph with the reviewer
switched off, with [AutoGluon](https://auto.gluon.ai), and with a model that
predicts "yes" for everyone. AutoGluon ran with a 60 second limit and the medium
quality preset, set to optimize MCC like the other systems. In an earlier run,
every fit finished in under 31 seconds, and a 300 second limit gave identical
scores. Every system got the same train/test split, the same corrupted training
data and the same clean test set, on three datasets:

- **Heart disease:** the
  [Cleveland data](https://archive.ics.uci.edu/dataset/45/heart+disease), 303
  patients. Tiny and easy to overfit.
- **NYC taxi tips:** a sample of
  [yellow cab trips](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
  Whether a ride was tipped.
- **Amazon Beauty reviews:** a sample of
  [Amazon reviews](https://amazon-reviews-2023.github.io/). Whether a review is
  positive.

Then we damaged the training data on purpose: random wrong labels (5%, 15% and
30%), impossible values (2% to 5% of the values) like an age of -9999, and one
fake column that leaks the answer. The test data always stayed clean.

## How the pipeline works

Each of the five steps has one job.

- **Planner:** looks at the data and writes down the risks, such as unbalanced
  classes or missing values. A language model can add a one-line plan, but
  nothing depends on it.
- **EDA analyst:** fills in missing values using the training rows only, then
  applies any fixes the reviewer asks for, such as dropping a row or a column.
- **ML architect:** tries three standard models (random forest, logistic
  regression and gradient boosting), picks the best one by cross-validated MCC
  on the training data, and scores it on the held-out test set.
- **Quality reviewer:** the checker. It decides whether the result can be
  trusted and, if not, where to send the graph back to.
- **Report writer:** records the plan, what was fixed, the metrics and the full
  log.

![Architecture of the multi-agent pipeline](./benchmarking_in_Agentic_Reasoning_for_Data_Science.md.figs/architecture.png)

In one line: Planner -> EDA Analyst -> ML Architect -> Quality Reviewer ->
Report Writer, where the reviewer can send the graph back to the EDA Analyst or
the ML Architect.

The two arrows that go back are the point. A plain pipeline runs once and
reports whatever comes out. This one can stop, fix the data and try again, up to
three times.

### What the reviewer checks

1. **Impossible values.** An age of -9999 or a negative fare. The reviewer has
   hand-written limits for each dataset, and it sends the graph back to drop
   those rows.
2. **A leaked feature.** One column that almost gives away the answer on its
   own. If dropping a single column makes a suspiciously high score collapse,
   that column is the leak.
3. **Wrong labels.** Rows where a model trained on the rest of the data strongly
   disagrees with the given label.
4. **A model that just says yes.** If almost every prediction is positive, or
   recall and specificity are badly lopsided, the reviewer retries with class
   weights, a tuned threshold or a different model.

If a retry changes nothing, the graph stops and says so instead of looping.

## Why our first result was wrong

Three things went wrong at once:

- **Different splits and models.** Each system got its own train/test split and
  its own models, so a score gap could come from anywhere.
- **A 61-row test set.** One extra correct prediction moves accuracy by about
  1.6 points.
- **F1 as the judge.** F1 rewards a model that says "positive" for everyone, and
  we were also choosing models by F1 on the test set.

The F1 problem is the easiest to see. About 80% of NYC taxi rides are tipped, so
a model that always answers "tipped" looks great:

| System (NYC taxi)       | F1    | MCC   |
| ----------------------- | ----- | ----- |
| Always answers "tipped" | 0.889 | 0.000 |
| Real model              | 0.895 | 0.221 |

By F1 they are nearly tied. By
[MCC](https://en.wikipedia.org/wiki/Phi_coefficient), a score where 0 means
guessing and 1 means perfect, the do-nothing model gets exactly 0. So we rebuilt
the benchmark with one split for every system, models chosen only on training
data, seeded corruption, many random seeds, and MCC as the main score.

## What the fair test shows

On accuracy, nobody clearly wins. Here are all three systems side by side,
scored with MCC on the clean test set and averaged over 10 random splits per
dataset. AutoGluon is set to optimize MCC, the same score the other systems use
to pick a model. "LangGraph + reviewer" is our rebuilt multi-agent pipeline:

| Dataset        | Wrong labels (and impossible values) | AutoGluon | Single pass | LangGraph + reviewer |
| -------------- | ------------------------------------ | --------- | ----------- | -------------------- |
| Heart disease  | 0%                                   | 0.635     | 0.646       | 0.650                |
| Heart disease  | 5% (and 2%)                          | 0.629     | 0.654       | 0.654                |
| Heart disease  | 15% (and 5%)                         | 0.600     | 0.651       | 0.628                |
| Heart disease  | 30% (and 5%)                         | 0.482     | 0.504       | 0.466                |
| Amazon reviews | 0%                                   | 0.591     | 0.597       | 0.597                |
| Amazon reviews | 5% (and 2%)                          | 0.597     | 0.587       | 0.587                |
| Amazon reviews | 15% (and 5%)                         | 0.568     | 0.549       | 0.553                |
| Amazon reviews | 30% (and 5%)                         | 0.524     | 0.527       | 0.527                |
| NYC taxi tips  | 0%                                   | 0.206     | 0.221       | 0.124                |
| NYC taxi tips  | 5% (and 2%)                          | 0.179     | 0.222       | 0.207                |
| NYC taxi tips  | 15% (and 5%)                         | 0.206     | 0.222       | 0.208                |
| NYC taxi tips  | 30% (and 5%)                         | 0.160     | 0.222       | 0.141                |

The damaged rows also had impossible values in the training data: 2% of values
at 5% wrong labels, and 5% at 15% and 30%. The 0% rows are clean.

Our first AutoGluon run was set to optimize balanced accuracy, not MCC. It
scored lower on taxi (0.159, 0.117, 0.112 and 0.087), so we reran it with MCC to
judge every system by the same score. The table uses the rerun.

**How to read the table.**

- **Heart disease: a tie.** The three systems are within a few hundredths of
  each other at every noise level. The score moves by about 0.1 from one random
  split to the next, so gaps this small are noise. AutoGluon and the reviewer
  are within about 0.05 of the single pass at every level, and every one of
  those gaps is inside the noise. All three fall as more labels go wrong, and
  the fall is steepest at 30%.
- **Amazon reviews: also a tie.** All three are within 0.02 of each other at
  every noise level, and no gap is outside the noise.
- **NYC taxi tips: the single pass leads.** AutoGluon is 0.015 to 0.062 below
  it. That is outside the noise at 0%, 5% and 30% wrong labels and inside it at
  15%. Taxi is a hard task (every MCC is 0.23 or below), so the numbers are
  small.
- **The reviewer costs a little on taxi.** Compared with the single pass it is
  lower on clean data (by 0.097) and at 30% wrong labels (by 0.081), and within
  the noise at 5% and 15%. Its retry step pushes the model toward a more
  balanced one. On clean data the single pass says "tipped" for almost every
  ride (recall 1.00, specificity 0.062), which is why its F1 matches the
  do-nothing model. AutoGluon does almost the same (recall 0.997, specificity
  0.066). The reviewer's model catches more of the untipped rides (specificity
  0.356, recall 0.767). That raised balanced accuracy (0.562 against 0.531) but
  lowered MCC and F1.
- **Nothing here says the multi-agent system is more accurate.** If you only
  wanted the best score, the single pass is as good as anything here. No other
  system is ahead of it by more than the noise anywhere in the table.

Here is the same comparison for heart disease, split by reviewer version:

| Wrong labels (and impossible values) | Single pass | Reviewer (first version) | Reviewer (rebuilt) |
| ------------------------------------ | ----------- | ------------------------ | ------------------ |
| 0%                                   | 0.646       | 0.638                    | 0.650              |
| 15% (and 5%)                         | 0.651       | 0.562                    | 0.628              |
| 30% (and 5%)                         | 0.504       | 0.443                    | 0.466              |

![Left: heart disease MCC by amount of label noise for the single pass, the first reviewer and the rebuilt reviewer. Right: reported MCC when a leaked column is added.](./benchmarking_in_Agentic_Reasoning_for_Data_Science.md.figs/reviewer_accuracy_vs_leak.png)

**How to read the chart.** On the left, the three systems score about the same
when the data is clean or lightly damaged, and all of them drop when 30% of the
labels are wrong. The first reviewer (orange) is lowest at 15% and 30% noise,
because it deleted good rows. The rebuilt reviewer (blue) recovers most of that
loss at 15% wrong labels and about a third of it at 30%, but does not beat the
single pass (grey). On the right, a column that leaks the answer pushes the
single pass to a perfect 1.00. AutoGluon also scored 1.00 in all 10 splits (not
drawn). The reviewers flag the column and report 0.65, the score without the
leak. The reviewer's value shows up in the right panel.

Our first reviewer made things worse. It deleted rows it thought were
mislabeled, and with only about 240 training rows it threw away good data. We
rebuilt it so it removes rows only if a leak-free cross-validation test shows
that helps. That fixed much of the damage at 15% wrong labels and less of it at
30%, and it still does not beat the single pass. On Amazon reviews all systems
tie. On taxi tips the rebuilt reviewer scores lower on MCC, because it forces a
more balanced model.

### Where the reviewer earns its place

- **Impossible values:** it found all of them, on all three datasets.
- **Planted leaks:** with a fake leaked column added, the single pass, the plain
  graph and AutoGluon scored a perfect MCC of 1.0. The reviewer flagged the
  column in 10 of 10 runs and reported the true 0.65.
- **No false alarms:** on clean data with no leak, the reviewer dropped no
  feature in any of 30 runs (10 splits on each dataset).
- **A natural leak it caught:** in the taxi data, the payment type almost gives
  away the tip, since cash tips are not recorded. We kept that column in and ran
  10 splits. The single pass, the plain graph, the first reviewer and AutoGluon
  all scored an MCC of about 0.91. The rebuilt reviewer dropped the column in 10
  of 10 splits and reported 0.106, which is the honest score for this task and
  close to the 0.124 it scores on clean data without that column. The first
  reviewer never dropped it.
- **A natural leak it missed:** we also kept the total fare amount, which
  includes the tip. Every system scored about 0.75 (AutoGluon 0.757), and the
  reviewer dropped the column in 0 of 10 splits. Our leak checks only fire when
  one column alone gets close to a perfect score, and this one does not. That
  makes one strong leak caught and one weaker leak missed, both in the same
  dataset.

By default routing is rule-based: the language model only writes the plan and
the summary. We also let a small local model
([llama3.2](https://ollama.com/library/llama3.2)) pick the retry strategy
instead of the fixed order. We recorded every raw answer, over 10 taxi splits at
two noise levels. The model was asked to pick a strategy 29 times. Every answer
named a valid strategy (one was the misspelling "balance_class_weights", which
we counted as class_weight), and in all 29 cases it picked the first strategy on
the list, the same one the rules would pick. In the other runs the retries ended
before the model was asked. So the language model never made a different choice
from the rules. Its MCC was identical to the rules-based run on all 20 runs
(mean 0.166 for both).

### A closer look at the label checks

The reviewer could often spot suspicious labels. On the Amazon reviews, the rows
it flagged were mislabeled about 60% of the time, and it found about 54% of the
wrong labels we had planted. But removing the flagged rows never improved the
final score. About 40% of what it flagged was fine, and the models cope with the
rest well enough anyway. The reviewer was better at spotting bad labels than at
fixing them.

Rebuilding the check also exposed a mistake in our own testing. Our first
version of the "does removing rows help?" test looked great, even on clean data,
but it had been fooled. The detector that picked the rows to drop had already
seen the validation rows, so cleaning looked helpful when it was not. The fix
was to repeat the whole detection step inside every cross-validation fold, so
nothing from the validation rows leaks in. After that, on clean data the
reviewer scored exactly the same as having no reviewer, which is the right
answer.

### Did we tune the reviewer to look good on heart disease?

We rebuilt the reviewer using heart disease, so we checked how much its settings
matter. We ran six versions on 10 splits: a stricter and a looser label-removal
test, shifted cutoffs for the label check, and stricter and looser leak checks.
Compared with the single pass, none of them was more accurate. With clean data
every version was within 0.003 MCC of the single pass. At 15% wrong labels the
gap was 0.011 to 0.032 below, and at 30% it was 0.029 to 0.038 below. The looser
label test removed the most rows (7.1 per run on average) and the shifted
cutoffs removed a few (0.3 per run). The looser label test narrowed the gap a
little without closing it. The leak check did not depend on the settings either.
Every version caught the planted leak in 10 of 10 runs, and none raised a false
alarm on clean data. So there was no setting that made the reviewer look better
on heart disease, and the results on the other two datasets did not need any
tuning.

## What to take from this

If you test an AI pipeline, a few habits would have saved us a rerun:

1. **Add a do-nothing baseline.** If "always yes" scores nearly as well, your
   metric is hiding something.
2. **Give every system the same split.** Choose models on training data only,
   and never on the test set.
3. **Plant faults and see who notices.** A pipeline that reports a perfect score
   on leaked data is the one to worry about.
4. **Report the null result.** "No accuracy gain, but it catches broken data" is
   less exciting than a win, and much more useful.

Our study has limits:

- **Sample sizes.** Each dataset used 10 random splits, and Amazon and taxi were
  5,000-row samples.
- **AutoGluon settings.** The main table uses AutoGluon's medium preset, set to
  optimize MCC. The planted leak, the natural leaks and the best-quality check
  used the earlier setting, which optimized balanced accuracy. That does not
  change the leak results, since every system reported the same fake score on
  the leaks.
- **A small best-quality check.** We also tried AutoGluon's best-quality preset
  with a 180 second limit, on 5 heart disease splits and 2 splits each of taxi
  and Amazon, at 0% and 30% wrong labels. Another job was running on the same
  laptop, and the limit was not strictly kept: most runs took about 180 seconds,
  one took 209 and three took 763 to 1,083 seconds. It did not change the
  picture. Because these are fewer splits, the numbers differ from the main
  table. On the same splits the single pass scored 0.558 on heart disease at 30%
  wrong labels and 0.190 on taxi. On Amazon all three systems stayed within
  0.02. On heart disease at 30% wrong labels the best-quality preset matched the
  single pass (0.558 each, against 0.457 for the medium preset with that
  setting), and on clean data it was a little lower (0.652 against 0.685). On
  taxi it was a little higher than the medium preset with that setting (0.114
  and 0.054 against 0.084 and 0.048) but still well below the single pass
  (0.190). We only use it to check that the preset is not what drives the
  result.
- **One small language model.** The language model was one small local model
  (llama3.2).
- **Leaks.** The planted leak is easy to spot, both natural leaks come from one
  dataset, and the reviewer missed the weaker one.

The code, the results and a step-by-step write-up are in the
[project folder](https://github.com/gpsaggese/gpsaggese.github.io/tree/UmdTask919_Blog_Benchmarking_in_agentic_Reasoning_for_Data_science/multi-agent-ds-benchmark).
If you have run a similar comparison, or can see a flaw in ours, we would like
to hear about it in the comments.
