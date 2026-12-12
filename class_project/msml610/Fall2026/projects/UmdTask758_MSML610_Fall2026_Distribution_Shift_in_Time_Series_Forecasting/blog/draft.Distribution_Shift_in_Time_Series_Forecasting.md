---
title: "What Happens to a Forecast When the World Changes"
draft: true
authors:
  - farcypeer46
  - aditirk0810-collab
  - atharvaa45
date: 2026-12-12
description:
categories:
  - Machine Learning
  - Data Science
---

TL;DR: After a strong change of scale, how a forecasting model handles the scale
of its input matters more than whether the model was pretrained.

<!-- more -->

## Forecasts Fail Silently

A forecasting model keeps producing numbers after the data changes. Nothing
crashes. When electricity demand or market volatility moves to a new regime, the
forecast can be wrong for weeks before anyone notices.

We asked four questions:

- Is the damage **predictable** from one domain to another?
- Are **foundation models** (large models pretrained on many series) more robust
  than classical ones?
- Can **alarms** on the errors come before the error visibly rises?
- What should a team **do differently**?

We wrote a hypothesis and a pass threshold for each question in our project log
before the final runs. The log was put under version control only after the
results, so the order of events is our word, not proof.

## How We Tested It

We used daily data from three domains, with 12 series each: electricity demand
(EIA), asset volatility (Yahoo Finance), and maximum temperature (NOAA). We
added 20 synthetic series, for which the best possible error is known.

In each series we injected a shift with a known start and strength:

- **Covariate shift**: the series is multiplied by a factor, e.g., demand
  doubles
- **Concept drift**: the dependence of today on yesterday weakens or reverses
- **Temporal shift**: the seasonal pattern shrinks or reverses
- **Label shift**: high values become more frequent

![Three shifts on the electricity demand of PJM](./draft.Distribution_Shift_in_Time_Series_Forecasting.md.figs/fig1.shifts.png)

Each shifted series (blue) has an unshifted **twin** (gray) on the same dates.
Comparing the two separates the effect of the shift from the season. Doubling a
series also doubles the error of a perfect model. We divide that part out where
it is known, so 0% means no harm beyond the harder problem.

We compared seven models: Seasonal Naive, AutoARIMA, Prophet, an echo state
network (ESN), and three foundation models used without fine-tuning
(Chronos-Bolt, TimesFM 2.5, and Moirai 1.1). The shift date is after the release
of the foundation models, so they have not seen the data after the shift.

## What We Found

![Adjusted degradation of the models](./draft.Distribution_Shift_in_Time_Series_Forecasting.md.figs/fig2.degradation.png)

Each cell is the extra error, 7 steps ahead, at the strongest shift (severity
1). **Transition** is the first 28 steps after the shift. **Settled** means that
the model sees only new data. Most of the darkest cells belong to Prophet and
the ESN, which keep the old scale.

We picked severity 1 as our main setting after the design, not before. Some
answers change at severities 0.25 and 0.5, so we report those too.

### The Damage Is Mostly Not Predictable

We ranked the models by robustness in each domain, and measured the agreement
with Kendall's W (1 is perfect agreement). To pass, W had to be at least 0.7,
with a 95% interval above 0.5. At most 1 of 7 cases passed at any severity, and
none at the mildest one. In the other cases, a ranking from another domain is
not reliable.

### Foundation Models Are More Robust, but Not Only Because of Pretraining

![Difference between the two families of models](./draft.Distribution_Shift_in_Time_Series_Forecasting.md.figs/fig3.families.png)

As a group, foundation models degraded less than classical ones under covariate
shift at every severity. In the transition at severity 1 they degraded 206
points less, with a 95% interval of 157 to 274. Two results limit this claim:
the difference against ARIMA alone was not significant, and on the finance data
the foundation models were worse in the transition (11 points, interval 6 to
17).

We then normalized each input window of the ESN and changed nothing else. On
energy, its settled damage went from 498% to 0%, while its error without a shift
rose from 0.86 to 0.93 (relative to a naive forecast). Any model that rescales
its input recovers this way, so this recovery is not evidence for pretraining.
We added this test after the first results, so it is exploratory.

Under concept drift we expected no difference beyond 10 points. That held at
severities 0.25 and 0.5. At severity 1 the foundation models degraded 14 points
less (12 to 18) in the settled phase, but this came from the energy data:
without it, the families were within 10 points again.

### Alarms Were Not Early

We compared four drift detectors (KS, Wasserstein, ADWIN, and DDM) with a simple
baseline, a 7-step rolling error, aiming for the same 5% rate of false alarms.
No detector had a positive median lead time. The detectors missed 60% to 81% of
the shifts, and the rolling error missed 61%, so monitoring the errors catches
only some of the shifts.

With its published threshold, DDM looked early, but it raised an alarm on 42% of
the streams with no shift.

### Decisions: Useful, but Fragile

- **Choosing a model** by its robustness on other domains, instead of its
  accuracy, lowered the error after the strongest shift by 18%. At the mildest
  shift it raised the error by 11-14%, and without covariate shift the gain was
  not significant
- **Retraining on alarms** instead of every 30 steps needed 85% fewer retrains,
  but the error was 7.7% larger, above our limit of 5%. With a threshold
  calibrated on streams like these, the error was 12.6% larger. The policy
  worked for ARIMA, and not for Prophet

## The Bug That Changed Our Conclusions

Our first version of concept drift removed a **centered** 29-day average. A
centered average uses the next 14 days, so part of the future of the original
series entered the past of the shifted one.

A placebo test found the problem. We built series whose future noise is
unpredictable, and tried to predict it from the past of the shifted series. The
score (R2) must be 0, and it was 0.11. With an average of only past values, it
was 0.

We recomputed every forecast for this shift on real data, and two answers at
severity 1 changed. The lesson: test the experiment, not only the model.

## What to Do in Practice

- **Check how the model handles scale first**: normalizing the input window is
  cheap, and it removed the largest lasting damage
- **Monitor a rolling error**: it did as well as the drift detectors
- **Compare detectors at the same false-alarm rate**: a detector that always
  alarms is always early
- **Do not trust a robustness ranking from another domain**

## Limits

- Three domains are too few to generalize. With the domain as the unit, no
  difference between the families is significant
- The injected shifts are idealized, and doubling a temperature has no natural
  meaning. Without the weather data, the conclusions about the families are the
  same
- We used small versions of Chronos-Bolt and Moirai
- We assumed that the type and the strength of the shift are known when choosing
  a model, so the 18% gain is an upper bound
- The alarm policy waits 14 steps after an alarm before it retrains, while the
  schedule does not wait. We did not tune this delay

## Further Reading

- Our work:
    - Code, notebooks, and Docker setup:
      [project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask758_MSML610_Fall2026_Distribution_Shift_in_Time_Series_Forecasting)
    - Method, all the results, and limitations:
      [`report/report.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask758_MSML610_Fall2026_Distribution_Shift_in_Time_Series_Forecasting/report/report.md)
- References:
    - Ansari et al.,
      [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815)
      (2024)
    - Gama et al.,
      [A Survey on Concept Drift Adaptation](https://doi.org/10.1145/2523813) (2014)
    - Bifet and Gavalda,
      [Learning from Time-Changing Data with Adaptive Windowing](https://doi.org/10.1137/1.9781611972771.42)
      (2007)
