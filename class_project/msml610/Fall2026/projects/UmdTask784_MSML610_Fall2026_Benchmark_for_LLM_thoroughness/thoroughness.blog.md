---
title: "Do LLMs Find Every Place? Measuring Thoroughness in Long Code"
authors:
  - saihariG
  - MohanVamsi183
  - yashraz23
date: 2026-12-18
description:
categories:
  - AI Research
  - LLM
---

TL;DR: LLMs miss many of the places they are asked to fix in long files, the
misses pile up at the end, and splitting the file into pieces fixes it for a
fifth of the price.

<!-- more -->

## The problem: doing most of a task is not doing the task

A common request to a coding agent sounds simple: "replace every bare
`except:` in this file", or "make sure every function documents all its
parameters". The task has many places, and every one of them counts. If the
model fixes 90 of 100, the job is not done, and nothing in its answer says so.

Most long-context tests ask a different question. A needle-in-a-haystack test
hides one fact in a long text and asks the model to retrieve it. We wanted to
know what happens when there are many needles, and the model has to find all of
them. We call this thoroughness.

## How we measured it

We built a benchmark with an exact answer key. We take real Python code, the
Python 3.15.1 standard library, and build documents of a chosen length, from
5,000 to 40,000 lines. Into each document we inject a known number of violations
of one rule, then ask the model to list every line that breaks the rule.

We used two rules:

- **No bare `except:`.** An `except` clause must name an exception type. We
  inject violations by turning real typed handlers bare, or by adding small
  `try`/`except` blocks, with look-alike decoys that are fine.
- **Docstrings must name every parameter.** We add a new parameter to a
  documented function, so its docstring no longer covers it.

The key idea is that we placed every violation ourselves. A checker confirms
that the injected lines are the only violations in the document, so the score
needs no human labels and no AI judge. We count how many of the injected lines
the model found (recall) and how many lines it listed wrongly.

The main model was Claude Haiku 5.5, with 5 documents per setting. Everything
is in
[`thoroughness.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask784_MSML610_Fall2026_Benchmark_for_LLM_thoroughness/thoroughness.example.ipynb),
which reproduces every number from saved results without an API key.

## Finding 1: long files break it, and the misses are at the end

Up to 20,000 lines the model found at least 93.6% of the bare `except:`
violations. At 40,000 lines, with 100 violations per document, it found 76.2%.

The misses were not random. Recall was 95.6% in the first half of the document
and 60.1% in the second half, and 109 of the 119 misses were in the second half.
The model reads carefully at first and then starts to skim.

![Missed violations per tenth of the 40,000-line documents](./thoroughness.blog.figs/fig1.miss_positions.png)

## Finding 2: it is the position, not the violations

There was a simpler explanation to rule out: maybe the violations near the end
just happened to be harder. So we ran a control. We took the last 40% of each
document and moved it to the front. Every violation kept its exact code, only
its position changed.

The violations moved to the front went from 58.4% found to 94.7%. The ones
pushed to the back fell from 90.9% to 73.7%. All five documents moved the same
way. The same violation is found when it comes early and missed when it comes
late.

![Recall of the same violations before and after moving the end of the document to the front](./thoroughness.blog.figs/fig2.rotation.png)

## Finding 3: thinking harder helps, but does not fix it

Claude Haiku 5.5 has an effort setting. On the same 40,000-line documents,
recall was 53.2% at low effort, 76.2% at the default medium effort, and 88.6% at
high effort. More thinking helps, and recall rises with the number of thinking
tokens. But even at high effort, 48 of the 57 misses were still in the second
half.

## Finding 4: splitting the file fixes it, and it is cheaper

If one long read is the problem, shorter reads should help. We split each
40,000-line document into pieces of at most 4,000 lines, asked about each piece,
and merged the answers.

Recall went from 76.2% to 99.8%. And it cost about 7 cents per document instead
of 40. The reason is pricing: each piece stays under the length where the API
charges a higher rate, so the same amount of text costs less.

![Recall with one call and with pieces of 4,000 lines, with the price per document](./thoroughness.blog.figs/fig3.chunking.png)

## Is it just one model?

We tested other models on the same kind of documents. At 40,000 lines, Claude
Sonnet 5.5 stayed at 93% to 100%, while GPT-6 Luna dropped to between 70% and
87%. Open models served on our own GPUs broke much earlier: Qwen3-30B-A3B fell
from about 70% at 1,000 lines to 18% or less at 5,000. Every model we tried
missed places at some length. Stronger models push the break later, they do not
remove it.

## Does the model know what it missed?

We asked the model to report on its own answer: how many lines it listed,
whether it checked every line, and how confident it was. On long documents it
was underconfident, not overconfident, and it never claimed to have checked
every line on the hardest setting. One surprise: just asking for the report
lowered recall on 40,000-line documents with 100 violations, from 76.2% to 46.4%.

## An honest limitation

A benchmark built by injection is only fair if the injected violations look
real. Two of us labeled 40 code pieces per rule as "added" or "real" without
seeing the answers. For bare `except:` we were at chance. But Claude Haiku 5.5,
given the same pieces, told them apart 82.5% of the time, and 92.1% for the
docstring rule. Its reasons show why: it often remembered what the original standard library
code looks like, which a person reading a snippet cannot do. And in the one
setting we could check, the violations it recognized were not found more often.
Still, strong models may partly know the clean version of every document, so
making injections blend in better, and using code that is less likely to be in
training data, are the first things to fix in the next version.

## What it means

If you ask a model to apply a rule across a long file, do not trust "done".
Its misses are not spread evenly, they sit near the end, and the answer looks
just as complete either way. The practical fix is simple: give the model shorter
pieces. It is more thorough and it costs less.

Next we want to test more rules and models, compare fixes such as repeated
passes at equal cost, and make the benchmark's violations indistinguishable from
real ones. The code, the saved results and the paper are in the
[project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask784_MSML610_Fall2026_Benchmark_for_LLM_thoroughness).
