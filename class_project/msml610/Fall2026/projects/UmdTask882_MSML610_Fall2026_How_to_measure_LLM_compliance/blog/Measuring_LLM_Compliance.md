---
title: "More Rules, Better Compliance? Measuring How an LLM Follows Rule Lists"
authors:
    - evankennedy5237
date: 2026-12-17
description:
draft: true
categories:
    - LLM
    - AI Research
---

TL;DR: Claude Haiku 5.5 followed each rule more reliably as the rule list grew, but
the share of answers that followed every rule did not improve.

<!-- more -->

## The Question

Many users who use a language model for real work attach rules to requests:

- "Keep it under 300 words"
- "Don't use bullet points"
- "Begin with a one-line summary"

In a product, these rules can pile up. A customer-facing assistant may carry a style
guide, a list of banned words and formatting constraints for the screen that shows
the answer, all in one prompt.

The intuitive expectation would be that a model gets overwhelmed as the list grows
and starts dropping rules. Several instruction-following benchmarks report exactly
that. This project measured that rule-following ability directly for one model,
Claude Haiku 5.5, and built the measurement so it can be repeated on any other model.

## How It Was Measured

The setup, at a high level:

- **Rules**: 40 rules that a short program can check automatically, half forbidding
  something ("don't use contractions") and half requiring something ("include the
  word 'because'")
- **Tasks**: 10 everyday requests, such as an explanation, an action plan or a
  comparison
- **Prompts**: lists of 1 to 32 rules attached to each task, with the rules placed
  before the task, after the task or in the system prompt
- **Scale**: 12,000 prompts in total, balanced so that every rule appears equally
  often at every list length

To keep the model honest, it was important to realize that some rules can be 'free'
to obey: that is to say, if a model would have followed a rule regardless, then
directing it to follow that rule only serves to inflate the measure of its
compliance. As a counter-measure, the model was first prompted to answer every task
without any rules attached, and then each rule was weighted by how often those
default behavior responses violated it.

The fully detailed method, including the regression models used to attribute
non-compliance, is in the
[paper](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask882_MSML610_Fall2026_How_to_measure_LLM_compliance/paper)
and the
[notebook](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask882_MSML610_Fall2026_How_to_measure_LLM_compliance/Measuring_LLM_Compliance.ipynb).

## Result 1: More Rules, Better Compliance

Per-rule compliance went up as rules were added, not down. With a single rule, the
model followed 65% to 78% of the applicable rule weight, depending on where the rule
sat. With 32 rules, it followed 98% to 99%. Most of that change happened between
counts of 1 and 12 rules, after which the curve leveled off gradually.

![Weighted compliance by number of rules, per layout](./Measuring_LLM_Compliance.figs/fig1.compliance_curve.png)

Each line is one arrangement of the rules. All three rise and plateau near the top,
with the system prompt placement starting out with the poorest compliance.

## Result 2: Following All Rules Perfectly Did Not Get Easier

The share of responses that followed every rule in the list did not improve with rule
counts in the same manner. This dipped around 4 rules and then stayed between roughly
58% and 77%.

Considering these two results together implies:

- Each rule is followed more reliably as the list grows
- A longer list also gives more chances to miss one

Most obviously demonstrable from 99% per-rule compliance with 32 rules, which still
resulted in about a third of answers having failed to comply with at least one rule.

## Why Compliance Rises

The explanations are partial (based on modelling and observations), but several point
the same way:

- **Shorter answers**: responses shrank by about 22% each time the number of rules
  doubled, from around 400 words with one rule to around 140 with 32. Length accounts
  for roughly 37% of the effect of adding rules
- **Plainer answers**: single-rule answers looked like the model's defaults, with
  headers, bold text and bullet points. With 8 or more rules, those complex pieces of
  formatting nearly disappeared
- **Helpful companions**: rules about line structure, such as "put each sentence on
  its own line", made the other rules in the list easier to follow

Together, these suggest that a longer list moves the model away from its default
answer and toward short, plain text: a shape that satisfies many rules at once, with
fewer opportunities for violations.

## What Causes the Remaining Misses

What the model still misses is concentrated in particular rules. After the number of
rules, which rule it is mattered most:

- **Easiest rules**: those met by dropping one habit everywhere (no bullet points, no
  dashes) or by adding one fixed line (start with "Tldr:")
- **Hardest rules**: those that require watching a common word or pattern across the
  whole answer, such as writing the symbol instead of "and" or using the Oxford comma
  in every list

Two other findings:

- **System prompts did worse**: rules in the system prompt were followed about 3.4
  percentage points less often than rules in the user message, with the gap largest
  for short lists
- **Position barely mattered**: whether a rule came first, in the middle or last in
  the list made no clear difference

## What This Means for Prompt Writers

For Claude Haiku 5.5, the results suggest two practical points:

- **Rule count is not a major concern**: per-rule compliance rose, not fell, up to
  the 32 rules tested
- **Put rules in the user message**: rules before or after the task did better than
  rules in the system prompt, if by a small margin

These come from one model, one set of rules and one set of tasks. They should not be
assumed to hold for other models, and most of the variation in which rules get broken
remains unexplained.

## Try It on Another Model

Only one model was studied, to keep the project within a relatively low budget. The
notebook is built so that the same statistics can be produced for another model: for
Claude models, just change the model name in the two data collection scripts and
re-run everything. Non-Claude models require more complicated substitution of API
calls. The associated
[README](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask882_MSML610_Fall2026_How_to_measure_LLM_compliance/README.md)
covers both reproducing these results and running a new model, in more detail.
