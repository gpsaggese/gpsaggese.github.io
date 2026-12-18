---
title: "Beyond Code Search: Helping Developers Understand Why Software Was Designed This Way"
authors:
    - c-surendra-kumar
    # Add the other two authors' registered website usernames before publication.
date: 2026-12-18
description: "Decision-aware repository question answering, a 30-ADR case study, and lessons from human evaluation."
draft: true
categories:
    - Research
---

TL;DR: Connecting architectural decisions to code helps prevent specific
answer errors, but the overall advantage over document search remains uncertain.

<!-- more -->

# Beyond Code Search

_By Gowtham S, Surendra Kumar Chandrasekaran, and Saurabh Gujar
(University of Maryland, MSML610 research project, Fall 2026)._

## The Problem: Code Tells Us What, Not Always Why

Imagine joining a software team and finding that an important dependency
has disappeared. The current code tells you that the dependency is gone.
It may not tell you why the team removed it, which alternatives they
considered, or whether a document explaining the old design still applies.

Teams can preserve this knowledge in
[Architecture Decision Records (ADRs)](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions.html).
These short documents explain a design choice and its reasoning. Over time,
however, decisions accumulate, earlier decisions are revised, and the code
changes independently of the documents.

Our research question is: **Can an AI assistant answer questions about
software design more reliably if it understands the relationships between
decision records, code, and repository history?**

## From Documents to Connected Evidence

Ordinary retrieval-augmented generation (RAG) searches existing material
before asking a language model to generate an answer. We built ADRQA, a
decision-aware question-answering prototype that adds explicit connections
between the sources instead of treating them as unrelated text.

We studied [Eclipse EDC Connector](https://github.com/eclipse-edc/Connector),
an open-source Java project with 113 decision records at the repository
revision we selected. Our final prototype indexes 30 of those records
alongside the source code, and its decision graph includes all 30 ADR
nodes, 1,040 file nodes, and 1,163 relationships. ADRQA works in two stages:

1. **Prepare the knowledge**: Extract decisions and rationales from Markdown,
   identify the files mentioned by each decision, and connect records that
   reference or replace one another. Store these connections in a graph,
   alongside a search index of the original text and code.
2. **Answer a question**: Find evidence of the appropriate type, follow
   related decisions and files, and generate an answer with citations.
   An optional checker tests whether the cited passages support each claim.
   If evidence is insufficient, the assistant can decline to answer.

The interface exposes those steps. Readers can inspect how a record was
parsed, which files were linked, what the assistant retrieved, and which
sources support the final answer. Other views highlight potentially outdated
decisions and modules with limited detected documentation coverage. These
warnings are suggestions for review, not proof that documentation is wrong.

## Why the Relationships Matter

One held-out question asked which policy scope applies to contract
agreements. Ordinary search found a related Java class and returned
`approval.contract.negotiation`. The relevant decision record actually
specifies `contract.agreement`.

ADRQA routed this question to the decision record and returned the correct
scope. Both graders in the archived experiment identified the difference.
The wrong answer used a real source; the problem was choosing a source
that answered a different question.

Another example concerns an earlier Participant Context decision stating
that certain interfaces would remain unchanged. A newer decision replaced
that particular statement. ADRQA can preserve the useful parts of the
older record and alert the developer to the change. A similarity search
alone has no explicit representation of that replacement relationship.

## What Did the Experiments Show?

We began with 10 selected ADRs and 16 questions. Answers received a score
of 0 (incorrect), 1 (partially correct), or 2 (correct). The table shows
the progression as we added capabilities.

| **System Configuration**   | **Mean Grade (Out of 2)** |
| :------------------------- | :------------------------ |
| Code and README only       | 0.56                      |
| Plain document search      | 1.44                      |
| Add decision-to-code links | 1.88                      |
| Add decision awareness     | 2.00                      |
| Add citation screening     | 1.69                      |

The original records shared a similar format, and extraction matched all
seven evaluated field categories. Linking recovered 96% of reference file
associations, but only 56% of detected associations matched the draft
reference labels. These links are useful starting points, not a definitive
map of which decisions govern the code.

The initial answer results were encouraging, but the reference labels
were model-drafted and we adjusted the implementation after reviewing
development answers. We limited architecture tuning to ten records to
reduce repository-specific tailoring and preserve unseen decisions.
This does not prove the architecture works across different repositories.

To test this, we randomly selected 20 additional ADRs and prepared
questions from their titles before generating answers. Each question went
through ordinary document search and decision-aware search, producing
40 answers for blind grading:

| **System Configuration** | **Development Mean** | **Held-Out Mean** |
| :----------------------- | :------------------- | :---------------- |
| Plain document search    | 1.44                 | 1.75              |
| Decision-aware search    | 2.00                 | 1.90              |

Across the 20 held-out questions, the decision-aware system scored higher
on five, lower on two, and tied on 13. The difference was 0.15 points on
the two-point scale. A paired statistical test gave a p-value of 0.45, so
we cannot confidently attribute the improvement to decision awareness
rather than variation in this small sample.

## Can Two Graders Agree?

Two human annotators independently evaluated the 40 answer outputs with
the same three-point scale and agreed on 34, or 85%.

That percentage needs context. Most answers received the highest grade.
Even graders who assign grades independently with the observed grade
frequencies would be expected to match about 74% of the time. Cohen's
kappa, a measure that adjusts for chance agreement, is approximately
0.43, indicating moderate agreement.

Both human grade files and the 40-row consolidated sheet are archived
with the [annotation protocol](eval/heldout/ANNOTATION.md). In future
studies, clearer criteria for partial credit and acceptable sources
will make grading more consistent and easier to verify.

## When Being More Cautious Makes Answers Worse

The optional citation checker did not improve our development scores.
It removed 13 of 48 sentences at the original support threshold, all
judged accurate in our initial audit. The mean answer grade dropped
from 2.00 to 1.69, largely because answers became incomplete.

All five configurations also correctly declined the three unanswerable
development questions, including the ones without citation screening.
We therefore cannot conclude that the checker caused correct abstention.
The current prototype uses a lower support threshold, but that change
has not been evaluated on a fresh, complete benchmark.

## What We Learned

The main lesson is that adding structure can solve specific problems
that document similarity misses, especially identifying the appropriate
source and tracking decisions that change. Ordinary document search,
however, remains a strong baseline. Our limited experiment on one
repository does not establish a general performance advantage, and we
have not measured developer productivity.

Next, we would evaluate more repositories, clarify annotation criteria,
improve links that confuse incidental mentions with real dependencies,
and test citation screening against deliberately difficult unsupported claims.

## Explore ADRQA

- **Research paper**: [`paper/paper.pdf`](paper/paper.pdf) explains the
  methodology, metrics, experiments, and limitations in detail.
  [LaTeX source](paper/paper.tex) is also available.
- **Source code**: Visit the [ADRQA project repository](https://github.com/c-surendra-kumar/ADRInsight).
- **Saved results**: [`eval/results.md`](eval/results.md) and
  [`eval/heldout/RESULTS.md`](eval/heldout/RESULTS.md) contain the
  development and held-out experiments.
- **Run the demonstration**: Follow [`docker/README.md`](docker/README.md)
  to download the seed archive, build the Docker image, and start the
  interface at <http://localhost:8610>.

The Docker demonstration replays recorded questions without an API key
at runtime. Building requires internet access; asking new questions may
require a personal API key.
