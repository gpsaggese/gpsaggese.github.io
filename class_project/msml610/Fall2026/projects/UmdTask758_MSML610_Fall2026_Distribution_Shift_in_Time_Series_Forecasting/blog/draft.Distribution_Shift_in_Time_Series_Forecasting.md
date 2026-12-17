---
title: "What Happens to a Forecast When the World Changes"
draft: true
authors:
    - farcypeer46
    - aditirk0810-collab
    - atharvaa45
date: 2026-12-15
description:
categories:
    - Machine Learning
    - Data Science
---

TL;DR: After a strong change of scale, how a forecasting model handles the scale
of its input matters more than whether the model was pretrained.

<!-- more -->

## Forecasts Fail Silently

A forecasting model in production keeps producing numbers after the data
changes, and no error is raised. When electricity demand or market volatility
moves to a new regime, the forecast can be wrong for weeks before anyone
notices.

We studied this problem through four questions:

-   **Predictability**: is the damage of a shift similar from one domain to
    another?
-   **Model families**: are foundation models, which are pretrained on many
    series, more robust than classical models?
-   **Early warning**: can alarms on the forecast errors come before the error
    visibly rises?
-   **Decisions**: should a team choose and retrain its models differently?

We wrote a hypothesis and a pass threshold for each question in our project log
before the final runs. The log was placed under version control only after the
results, so this order cannot be verified independently.

## How We Tested It

We used daily data from three domains, with 12 series each: electricity demand
from the U.S. Energy Information Administration (EIA), asset volatility from
Yahoo Finance, and maximum temperature from NOAA weather stations. We added 20
synthetic series, for which the best possible error is known.

Into each series we injected a shift with a known start and strength:

-   **Covariate shift**: the series is multiplied by a factor; for example,
    demand doubles
-   **Concept drift**: the dependence of each value on the previous one weakens
    or reverses
-   **Temporal shift**: the seasonal pattern shrinks or reverses
-   **Label shift**: high values become more frequent

![Three shifts on the electricity demand of PJM](./draft.Distribution_Shift_in_Time_Series_Forecasting.md.figs/fig1.shifts.png)

Each shifted series (blue) has an unshifted **twin** (gray) on the same dates,
so the comparison separates the effect of the shift from the season. Some shifts
also make the problem harder for every model: doubling a series doubles the
error of a perfect forecast. We divide out that part where it is known, so 0%
means no harm beyond the harder problem.

We compared seven models: Seasonal Naive, AutoARIMA, Prophet, an echo state
network (ESN), and three foundation models used without fine-tuning
(Chronos-Bolt, TimesFM 2.5, and Moirai 1.1). The shift date is after the release
of the foundation models, so they cannot have seen the shifted period.

## What We Found

![Adjusted degradation of the models](./draft.Distribution_Shift_in_Time_Series_Forecasting.md.figs/fig2.degradation.png)

Each cell is the extra error, 7 steps ahead, at the strongest shift (severity
1). **Transition** covers the first 28 steps after the shift, and **settled**
the steps where the model sees only new data. Most of the darkest cells belong
to Prophet and the ESN, which keep the scale of their training data.

We chose this main setting after the design, and some answers change at
severities 0.25 and 0.5, so we report those too.

### The Damage Is Mostly Not Predictable

We ranked the models by robustness in each domain, and measured the agreement of
the rankings with Kendall's W, where 1 means perfect agreement. To pass, W had
to be at least 0.7, with a 95% interval above 0.5. At most 1 of 7 cases passed
at any severity, and none at the mildest one. Outside that one case, a
robustness ranking from another domain is not a reliable guide.

### Foundation Models Are More Robust, but Not Only Because of Pretraining

![Difference between the two families of models](./draft.Distribution_Shift_in_Time_Series_Forecasting.md.figs/fig3.families.png)

As a group, the foundation models degraded less than the classical models under
covariate shift at every severity. In the transition at severity 1 they degraded
206 points less, with a 95% interval of 157 to 274. Two results qualify this
finding: the difference against AutoARIMA alone was not significant, and on the
finance data the foundation models degraded more in the transition (11 points,
interval 6 to 17).

We then normalized each input window of the ESN and changed nothing else. On
energy, its settled damage fell from 498% to 0%, while its error without a shift
rose from 0.86 to 0.93 (relative to a seasonal naive forecast). Any model that
rescales its input recovers in this way, so the recovery is not evidence for
pretraining. We added this test after the first results, so it is exploratory.

Under concept drift, we expected the two families to stay within 10 points of
each other. That held at severities 0.25 and 0.5. At severity 1 the foundation
models degraded 14 points less (12 to 18) in the settled phase, but the
difference came from the energy data: without it, the families were within 10
points again.

### Alarms Were Not Early

We compared four drift detectors (Kolmogorov-Smirnov, Wasserstein, ADWIN, and
DDM) with a simple baseline, a 7-step rolling error, all calibrated to the same
5% rate of false alarms. No detector had a positive median lead time. The
detectors missed 60% to 81% of the shifts, and the rolling error missed 61%, so
monitoring the errors catches only part of the shifts.

With its published threshold, DDM appeared early, but it raised an alarm on 42%
of the streams with no shift.

### Decisions Depend on the Strength of the Shift

-   **Model choice**: choosing a model by its robustness on other domains,
    instead of its accuracy, lowered the error after the strongest shift by 18%.
    This gain is an upper bound, since the type and the strength of the shift
    were assumed known. At the mildest shift the same rule raised the error by
    11-14%, and without covariate shift the gain was not significant
-   **Retraining**: retraining on alarms instead of every 30 steps needed 85%
    fewer retrains, but the error was 7.7% larger, above our limit of 5%. With a
    threshold calibrated on streams like these, the error was 12.6% larger. The
    policy worked for AutoARIMA, but not for Prophet

## A Leak We Found and Fixed

Our first version of concept drift removed a **centered** 29-day average from
each series. A centered average uses the next 14 days, so part of the future of
the original series entered the past of the shifted one.

A placebo test exposed it: predicting unpredictable future noise from the past
of the shifted series should give an R² of 0, and it gave 0.11. With an average
of only past values, it was 0.

We recomputed every forecast for this shift on the real data, and two verdicts
at severity 1 changed. The lesson is to test the experiment, not only the model.

## What to Do in Practice

-   **Check how the model handles scale first**: normalizing the input window is
    inexpensive, and it removed the largest lasting damage
-   **Monitor a rolling error**: it performed as well as the drift detectors
-   **Compare detectors at the same false-alarm rate**: a detector that alarms
    constantly is always early
-   **Validate robustness rankings in your own domain**: a ranking from another
    domain did not transfer

## Scope of the Results

These findings come from three real domains, which is too few to generalize:
with the domain as the unit, no difference between the families is significant.
The injected shifts are idealized, and we used the small versions of
Chronos-Bolt and Moirai. The report lists the remaining limitations.

## Further Reading

-   Our work:
    -   Code, notebooks, and Docker setup:
        [project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask758_MSML610_Fall2026_Distribution_Shift_in_Time_Series_Forecasting)
    -   Method, all the results, and limitations:
        [`report/report.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask758_MSML610_Fall2026_Distribution_Shift_in_Time_Series_Forecasting/report/report.md)
    -   The paper, with the method, the results, and their scope:
        [`paper/`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask758_MSML610_Fall2026_Distribution_Shift_in_Time_Series_Forecasting/paper)
-   References:
    -   Ansari et al.,
        [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815)
        (2024)
    -   Gama et al.,
        [A Survey on Concept Drift Adaptation](https://doi.org/10.1145/2523813)
        (2014)
    -   Bifet and Gavalda,
        [Learning from Time-Changing Data with Adaptive Windowing](https://doi.org/10.1137/1.9781611972771.42)
        (2007)
