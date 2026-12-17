---
title: "Deal or No Deal: What Shapes the Decision to Stop?"
draft: true
authors:
    - Riya Puri
    - Stuti Patel
    - Giacinto Paolo Saggese
date: 2026-12-17
description:
categories:
    - Data Science
    - Causal AI
---

TL;DR: Across 291 Australian Deal or No Deal shows, risk-sensitive rules better
recognized acceptance decisions than an expected-value benchmark, while earlier
setbacks offered little reliable improvement in predicting when contestants
stop.

<!-- more -->

By Riya Puri, Stuti Patel, and Giacinto Paolo Saggese.

Imagine two prizes remain: 1,000 and 99,000. Each is equally likely, so their
expected value (EV) is 50,000. The banker offers 40,000 to stop. Taking it gives
up 10,000 in expected money and removes the chance of leaving with only 1,000.
How much is certainty worth, and would seeing a large prize eliminated in an
earlier round change the decision to stop?

Our paper, [Beyond Expected Value: Understanding Contestant Behavior in Deal or
No Deal][paper], studies this trade using Australian broadcasts from February
2004 to November 2005. We compare the current offer with the remaining prizes'
expected value, test explicit assumptions about risk preferences, and examine
the history of changes in the remaining prizes. These comparisons help describe
contestant choices, while leaving their individual motives uncertain.

## What does the current offer justify?

We reconstructed the remaining prize board at each offer using replication data
from de Roos and Sarafidis. After selecting series, excluding special formats,
and checking board reconstruction and decision eligibility, the analysis retains
2,136 offers across 291 shows from 4,664 raw records across 424 shows. These
restrictions define the population our findings describe.

The benchmark recommends Deal when the offer is at least the mean remaining
prize; ties count as Deal. Its assumptions are explicit: remaining prizes are
equally likely, and rejecting all future offers leads to the final prize. It
compares a guaranteed offer with that lottery. Future banker offers could make
continuing more attractive, so this rule does not solve the full sequential
stopping problem.

## How much expected money did accepting contestants forgo?

Contestants agreed with the benchmark on 86.70% of observed offers. The four
decision categories show where the disagreements occurred:

| Observed choice versus benchmark  | Offers | Share  |
| :-------------------------------- | :----- | :----- |
| Both recommend Deal               | 72     | 3.37%  |
| Both recommend No Deal            | 1,780  | 83.33% |
| Contestant accepts below EV       | 169    | 7.91%  |
| Contestant rejects at or above EV | 115    | 5.38%  |

This table counts decisions, so a show can contribute several rejected offers
but only one acceptance. Acceptance is uncommon across offers: always predicting
No Deal would match 88.72% of observed choices, exceeding the EV rule's
agreement. Agreement alone therefore says little about either monetary
performance or how well a rule recognizes acceptance.

For the monetary comparison, we use one accepted offer per show. Of 291 shows,
241 accepted an offer and 50 never accepted. Among the accepting shows, 169
(70.12%) accepted below EV. The mean signed gap, calculated as board EV minus
accepted offer, was 4,975 source currency units; the median was 2,922. Offers
above EV contribute negative gaps, so this average includes favorable deals.

A 95% bootstrap interval for the mean runs from 4,155 to 5,834. We resampled
whole shows in 2,000 replicates to preserve dependence between their rounds.
Removing one flagged show with an offer above its largest reconstructed prize
changed the mean to 4,997.

These gaps measure expected money forgone among accepting contestants. Realized
winnings could have been higher or lower after rejection. We also lack observed
continuation paths after Deal, preventing a direct comparison of complete
alternative playing strategies.

## How does a preference for certainty change the decision?

A risk-averse contestant can reasonably prefer a guaranteed amount below the
lottery's mean. We tested expected-utility rules using a certainty equivalent:
the guaranteed amount assigned the same utility as the remaining-prize lottery.
The model uses constant relative risk aversion with a fixed offset of 1,000
currency units, an assumption rather than measured contestant wealth.

We selected risk parameters on 204 shows and evaluated them on 87 separate
shows, containing 657 decisions and 66 acceptances. The fixed risk-sensitive
rule raised balanced accuracy from 63.87% to 76.80%. Balanced accuracy averages
the fraction of actual Deals correctly identified and the fraction of actual No
Deals correctly identified, giving both choices equal weight. Overall agreement
fell from 85.84% to 77.63% as the rule recognized more acceptances but also
recommended more Deals that contestants rejected.

Allowing risk sensitivity to vary by round did not improve balanced accuracy or
Deal F1, which combines acceptance precision and recall. This held across
offsets of 100, 1,000, and 10,000 on the same split. The selected fixed
parameter reached the tested grid's upper edge at every offset. We therefore
cannot interpret it as a precise estimate of contestants' preferences; 257 of
291 shows also had multiple equally good parameter values under agreement.

## Do earlier setbacks help explain when contestants stop?

We defined a setback as a decline in board EV between observed offers. A
regression adjusting for measured game conditions associated a setback with
lower odds of acceptance. Adding outcome history to a model using current
conditions, however, improved held-out balanced accuracy by only 0.43 percentage
points. Its bootstrap interval, -2.86 to +3.10 points, includes zero.

We also matched decisions from different shows in the same round with similar
offers relative to EV, board averages, and prize variability. Across 414 pairs,
acceptance was 13.29% after a setback and 12.56% otherwise. The difference was
0.72 percentage points, with an exploratory 95% interval from -5.23 to +6.80.
The comparison leaves substantial uncertainty about the direction of any effect.

Earlier outcomes change the board and potentially the offer. Adjusting for those
current conditions can remove part of the pathway through which earlier outcomes
affect choices. Unmeasured preferences and selection into later rounds further
complicate interpretation. The matched interval also conditions on the existing
pairs without repeating the matching procedure. This evidence cannot establish
that contestants continue playing to recover from earlier losses.

The [paper][paper] gives the methods and limitations; the [project code][code]
and saved [evidence tables][evidence] provide the implementation and numerical
results.

[paper]:
    https://github.com/riyaapuri/gpsaggese.github.io/blob/UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal/class_project/msml610/Fall2026/projects/UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal/paper/paper.pdf
[code]:
    https://github.com/riyaapuri/gpsaggese.github.io/tree/UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal/class_project/msml610/Fall2026/projects/UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal/src
[evidence]:
    https://github.com/riyaapuri/gpsaggese.github.io/tree/UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal/class_project/msml610/Fall2026/projects/UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal/paper/evidence
