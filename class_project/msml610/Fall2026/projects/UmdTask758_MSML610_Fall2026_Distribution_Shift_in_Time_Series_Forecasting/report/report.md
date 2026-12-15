# Robustness of Forecasting Models to Distribution Shift: Damage, Recovery, and Detectability

## Abstract

Forecasting models fail silently when the data changes. We inject four types of
shift, with known start and severity, in 36 real series (energy, finance, weather)
and 20 synthetic ones, and measure seven forecasters: Seasonal Naive, three
classical models, and three zero-shot foundation models. The test period is after
the release of the foundation models. The main setting (severity 1, 7 steps ahead)
was chosen after the design, and some verdicts change with the severity. (1)
Rankings of robustness do not agree across domains: one case of seven passes at
severities 0.5 and 1, and none at 0.25. (2) Under covariate shift, foundation models
degrade less than classical models as a group at every severity, but not
significantly less than ARIMA, and not on finance; normalizing each window of an
echo state network removes its settled damage without any pretraining. Under
concept drift the families are equivalent at severities 0.25 and 0.5; at severity 1
the foundation models degrade less, and this comes from the energy data. The joint
rule written before the runs supports question 2 at severities 0.25 and 0.5 and is
inconclusive at 1. (3) At the same false-alarm rate, KS, Wasserstein, ADWIN, and DDM
do not alarm before a rolling error rises. (4) At severity 1, choosing models by
robustness lowers the error after a shift by 18%, mostly because it avoids models
that keep the old scale; at severity 0.25 it raises it by 11-14%. Retraining on
alarms needs 85% fewer retrains, but has a 7.7% larger error than a monthly
schedule (12.6% with an alarm calibrated on streams like the retraining one).

## 1. Introduction

The project asks whether degradation is predictable, whether foundation models
are more robust, whether errors give an early warning, and what this changes in
practice. Our contribution is to measure damage, recovery, and detectability
together, under controlled shifts, with an adjustment for problems that become
harder for any model. The hypotheses and thresholds were written in the project
log (`progress.md`) on Dec 2, before the final runs; the log was put under version
control only after the results, so this order can't be checked in the history.

## 2. Related work

- Chronos (Ansari et al., 2024), TimesFM (Das et al., 2024), and Moirai (Woo et
  al., 2024) are zero-shot forecasters. The original Chronos scales each context by
  the mean of its absolute values; Chronos-Bolt, which we use, subtracts the mean of
  each context and divides by its std dev (instance normalization). Our
  `arima_scaled` uses the first scaling, and `esn_scaled` the second
- LiveHouse-TS (Wen et al., 2026) ranks foundation models on live data and finds
  that stability over time reorders the static rankings
- Simeone (2026) tests foundation models on energy under real shifts: errors fell
  in the COVID lockdowns, and rose by 128-172% in Winter Storm Uri
- Gama et al. (2014) define concept drift as a change of the joint distribution,
  and recommend to count false alarms only where there is no drift
- Bifet and Gavalda (2007) introduce ADWIN, for values in [0, 1]
- Grundy et al. (2025) monitor forecast errors, and note that a model that fully
  adapts leaves no lasting change to detect
- Poenaru-Olaru et al. (2025) find that retraining on drift is about as accurate
  as periodic retraining, except when data changes rapidly

We searched the literature only briefly, so we do not claim to be first.

## 3. Data

| Dataset | Series | Source | Use |
| :--- | :--- | :--- | :--- |
| Energy | 12 balancing authorities, daily demand | EIA-930, 2019-2026 | Strong seasonality |
| Finance | 12 assets, daily Parkinson volatility | Yahoo Finance, 2015-2026 | Noise and jumps |
| Weather | 12 stations, daily maximum temperature | NOAA GHCN, 2015-2026 | Yearly cycle |
| Synthetic | 20 + 40 (only false alarms) | AR(1) with weekly season | Known oracle error |

Energy has reporting errors in single hours (`energy_raw_extremes.csv`): up to 9971
GW for TVA, whose median is 18 GW, and 2147480000 MW for PJM, whose median is 90 GW.
A causal rule masks the days that they distort: 8 days in energy and 1 in weather.
Gaps, including the masked days, are filled with the last value: 65 days in energy
(31 of them for FPL, at most 13 in a row), 2 in weather, and none in finance. In
SWPP, 24 days after the shift date repeat the value of the day before (5 in the
clean period), against at most 3 in the other energy series (`repeated_values.csv`);
our cleaning filled only 2 SWPP days, so the repeats come from the source. Without
SWPP the families give the same answers (-1.99, -1.93, -0.11, and -0.14 for
covariate and concept, transition and settled, `q2_without_swpp.csv`). EIA revises
its data: a new download on Dec 4 changes 2 of 34704 daily energy values (SOCO by
3.1% and DUK by less than 0.01%, `energy_revisions.csv`), both after the last date
that the study uses (2026-06-29). Volatility from the high and the low of one day
avoids overlapping windows.

## 4. Method

### Shifts

- **Covariate**: the series is multiplied by `1 + s` after `t0`. This changes the
  scale of both the history and the target, so it is a change of scale, not a
  change of P(x) with P(y | x) fixed. The project description uses the same
  example
- **Concept**: the lag-1 dependence of the deseasonalized, detrended residual goes
  from `c` to `c (1 - 2s)`, and the innovations are rescaled as for an AR(1). On
  synthetic data this keeps the variance. Real residuals are not AR(1), so their
  variance and their new lag-1 coefficient differ from the targets (table below)
- **Temporal**: the seasonality (weekly; yearly for weather) is multiplied by
  `1 - 2s`
- **Label**: clean windows are weighted by `exp(s z)`, where `z` is the normal
  score of the rank of the mean target. Its degradation is not adjusted (ratio 1),
  so it includes the change of difficulty of the targets (see "Discussion")

![Shifts on PJM](../results/figures/shifts_energy.png)

*Figure 1. The three series shifts at severity 1 on the energy demand of PJM
(blue), with the series without shift (gray).*

What the concept shift does to the real residuals, over the 258 steps after `t0`
that the targets cover (median [min, max] over the 12 series,
`concept_shift_properties.csv`; finance is in logarithms):

| Dataset | Lag-1 before | Target at severity 1 | Lag-1 after | Variance ratio, severity 1 | Variance ratio, 0.25 and 0.5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Energy | 0.85 | -0.85 | -0.67 [-0.85, -0.54] | 0.56 [0.24, 0.94] | 1.10 [0.90, 1.46] |
| Finance | 0.36 | -0.36 | -0.45 [-0.66, -0.05] | 1.17 [0.90, 1.58] | 1.04 [0.94, 1.25] |
| Weather | 0.68 | -0.68 | -0.62 [-0.76, -0.50] | 0.80 [0.62, 1.24] | 0.98 [0.74, 1.22] |

At severity 1 the concept shift also lowers the variance of energy and weather and
raises the one of finance. As a sensitivity analysis, a variant rescales the drifted
residual to the variance of the original one (`run_concept_variance.py`); the main
results keep the original shift.

Severities are 0.25, 0.5, and 1. History and target come from one series, so
windows that straddle `t0` mix two regimes: we report the first 28 steps
(transition) and the steps with all of the history after `t0` (settled).

### Models

Seasonal Naive; AutoARIMA, Prophet, and an echo state network (ESN); Chronos-Bolt
small, TimesFM 2.5, and Moirai 1.1 small, zero-shot and with pinned weights. All
of them see 128 values. The classical models are fit once, on data that ends 400
steps before `t0`.

### Measures

- `Delta = MAE_shifted / MAE_twin - 1`, as in the project description
- `Delta adjusted` divides the ratio by `1 + s` (covariate), or by the ratio of the
  oracle errors (synthetic concept). For real concept drift it is not known
- MAE, RMSE, and MAPE (if no value is close to 0) are in the tables. MAE is scaled
  (MASE). We use 7 steps ahead, and 1, 14, and 30 are in the tables
- Intervals are 95% bootstrap over series

### Hypotheses

The hypotheses and thresholds were written in the project log on Dec 2, before the
final runs; the log was put under version control only after the results. The
threshold values in `tsshift/config.py` are the ones in the log. Three settings were
added to `config.py` on Dec 3: the spring control date (`T0_DATE_SPRING`), the
classical models that normalize each window (`SCALED`), and the number of bootstrap
draws for the flips of question 1 (`N_BOOT_FLIPS`).

The log states question 2 as one hypothesis, with a joint rule: supported if the
difference excludes 0 under covariate shift and is within +-10 points under
concept drift, and inconclusive otherwise. Its verdict is reported first. The
split into H2a and H2b, and the null hypotheses of the table, were written on
Dec 3, after the results: they are post-hoc. A test that fails is not evidence
that the opposite is true, and we write "not supported", not "rejected", unless
the interval is on the other side of the threshold.

| | Hypothesis | Null | Test and support |
| :--- | :--- | :--- | :--- |
| H1 | Robustness rankings agree across domains | Rankings are independent | Kendall's W >= 0.7, interval above 0.5 |
| Q2 | Foundation models degrade less under covariate shift, and not less under concept drift (pre-set) | - | Covariate interval excludes 0 and concept interval within +-10 points |
| H2a | Foundation models degrade less under covariate shift (post-hoc split) | Difference >= 0 | Interval of the difference below 0 |
| H2b | Families are equivalent under concept drift (post-hoc split) | Difference is 10 points or more | Interval within +-10 points |
| H3 | Alarms come before the visible rise | Median lead <= 0 | Median lead > 0, misses <= 20%, false alarms <= 5% |
| H4a | Choosing by robustness beats choosing by accuracy | Error change >= 0 | Interval below 0 |
| H4b | Retraining on alarm is nearly as good as a schedule | Error loss >= 5% | Interval below +5%, >= 30% fewer retrains |
| H5 | Normalization, not pretraining, explains the recovery from a scale change | - | Exploratory, post-hoc |

Differences are in adjusted degradation, foundation minus classical, with each
domain weighted equally. The main setting is severity 1, 7 steps ahead, and MAE.
This setting was chosen after the design: `progress.md` does not fix it. Every
verdict below states its scope, and the other severities, horizons, and RMSE are
in "Severity, horizon, and metric".

### Detectors

Scores are computed on one-step errors, standardized by 90 errors before `t0`,
for 60 steps. Thresholds are the conservative quantile of the maxima of clean
streams of other series, at 5%. The visible rise is the 7-step rolling error, with
the same calibration.

Our DDM and ADWIN are simplified versions, written as scores on a fixed reference:
DDM uses a binary error (above the 95th percentile of the reference), and ADWIN
checks all the splits without cutting its window. On 60 simulated streams with
their published thresholds (`detector_agreement_river.csv`), our DDM agrees with
the one of the `river` library on alarm or no alarm in 56 streams, at the same step
in 29; our ADWIN agrees in 51 streams, never at the same step (median gap 6
steps), and alarms more often (33 against 24 streams).

## 5. Results

### Verdicts

| | Verdict | Main number | What we did to break it |
| :--- | :--- | :--- | :--- |
| H1 | **Not supported** at any severity; one case of seven passes at severity 0.5 (settled temporal) and at 1 (settled concept), none at 0.25 | W of 0.29 to 0.76 at severity 1 | Three severities, three dates, split-half reliability, t-test of the flips |
| Q2 | Pre-set rule: **supported at severities 0.25 and 0.5**, **inconclusive at severity 1**, in both phases | Concept -0.14 [-0.18, -0.12] settled at severity 1, outside +-10 | `q2_preset_rule.csv` |
| H2a | **Supported on these datasets** as a group, at every severity and horizon; not on finance alone; against ARIMA inconclusive | -2.06 [-2.74, -1.57] in the transition, severity 1 | Without Prophet, only ARIMA, scaled models, units, three dates, domain level, RMSE |
| H2b | **Supported at severities 0.25 and 0.5** in both phases; at severity 1, **rejected** in the settled phase and **inconclusive** in the transition, except at 30 steps; at severity 1 it is supported without energy | -0.14 [-0.18, -0.12] settled, -0.11 [-0.19, -0.05] transition, severity 1 | Same as H2a, after fixing a leak in the shift |
| H3 | **Not supported** | Median lead 0, misses 60-81% | Four false-alarm targets, window lengths, harmful shifts |
| H4a | **Supported only at severity 1**: `robustness` is worse at 0.25 and not significant at 0.5 | -18% for both phases at severity 1; +11% and +14% at 0.25 | Severities, no covariate shift, no frozen models |
| H4b | **Not supported** under both calibrations of the alarm; holds for ARIMA | +7.7% [5.8, 9.7] original, +12.6% [10.3, 14.9] matched; 85% and 90% fewer retrains | By model, by dataset, matched calibration |
| H5 | Exploratory: consistent | ESN settled damage 498% to 0% on energy | Scaled ARIMA and ESN |

### Severity, horizon, and metric

The verdicts depend on the setting, so this section comes first. Tables:
`q2_grid.csv`, `q1_by_severity.csv`, `q4a_by_severity.csv`,
`concept_by_horizon.csv`.

Families on real data, foundation minus classical, 7 steps ahead:

| Shift, phase | Severity 0.25 | Severity 0.5 | Severity 1 |
| :--- | :--- | :--- | :--- |
| Covariate, transition | -0.41 [-0.62, -0.27] | -1.03 [-1.42, -0.72] | -2.06 [-2.74, -1.57] |
| Covariate, settled | -0.41 [-0.57, -0.28] | -1.02 [-1.32, -0.76] | -1.97 [-2.45, -1.57] |
| Concept, transition | -0.02 [-0.05, 0.02] | -0.03 [-0.08, 0.01] | -0.11 [-0.19, -0.05] |
| Concept, settled | -0.03 [-0.04, -0.02] | -0.06 [-0.08, -0.04] | -0.14 [-0.18, -0.12] |

![Degradation by severity](../results/figures/curves_settled.png)

*Figure 2. Adjusted degradation of each model by severity, in the settled phase, 7
steps ahead. Blue: classical models; orange: foundation models.*

- Under covariate shift the foundation models degrade less at every severity and
  horizon, and the difference grows with the severity
- Under concept drift the families are within +-10 points at severities 0.25 and
  0.5, in both phases. They differ only at severity 1

Concept drift at severity 1, by horizon:

| Phase | h = 1 | h = 7 | h = 14 | h = 30 |
| :--- | :--- | :--- | :--- | :--- |
| Transition | -0.34 [-0.56, -0.19] | -0.11 [-0.19, -0.05] | -0.04 [-0.10, 0.01] | -0.00 [-0.04, 0.04] |
| Settled | -0.54 [-0.64, -0.46] | -0.14 [-0.18, -0.12] | -0.11 [-0.13, -0.08] | -0.07 [-0.09, -0.05] |

- The damage of concept drift falls with the horizon, since a change of the lag-1
  dependence matters most one step ahead: for ARIMA, averaged over the real
  datasets, it goes from 1.79 at 1 step to 0.05 at 30 steps in the transition
- At 30 steps the families are equivalent in both phases
- RMSE gives the same verdicts at 7 steps for every severity (at severity 1:
  -1.44 and -1.60 for covariate, -0.12 and -0.15 for concept). It differs only at
  1 step for severity 0.5 and at 14 steps for severity 1, where one of the two
  metrics has an interval that touches a threshold

Choice of the model (question 4), change of the error versus the choice by
accuracy:

| Rule, phase | Severity 0.25 | Severity 0.5 | Severity 1 |
| :--- | :--- | :--- | :--- |
| `robustness`, transition | +11.0% [7.1, 14.8] | -3.0% [-6.9, 1.1] | -18.0% [-20.5, -15.5] |
| `robustness`, settled | +13.8% [10.1, 17.5] | +2.0% [-2.3, 6.5] | -17.8% [-21.2, -14.2] |
| `combined`, transition | -2.8% [-4.8, -0.9] | -8.0% [-10.5, -5.4] | -21.7% [-24.0, -19.3] |
| `combined`, settled | -1.4% [-3.9, 0.7] | -10.9% [-14.3, -7.7] | -23.6% [-26.9, -20.1] |

- At severity 0.25, choosing by robustness is worse than choosing by accuracy
- Agreement of the rankings (question 1): no case passes at severity 0.25 (4 flips
  with the bootstrap, none with the t-test); settled temporal passes at 0.5 (W 0.75
  [0.58, 0.90]); settled concept passes at 1

### Accuracy without shift

MASE at 7 steps: the best is ESN on energy (0.86), TimesFM on finance (0.74), ARIMA
on synthetic data (0.71), and ESN on weather (0.75). The best foundation
model and the best of the other models differ by at most 0.05 in each dataset.

### Question 1: predictability

| Shift | Phase | Kendall's W | 95% interval |
| :--- | :--- | :--- | :--- |
| Covariate | Transition | 0.29 | [0.22, 0.44] |
| Covariate | Settled | 0.34 | [0.09, 0.66] |
| Concept | Transition | 0.76 | [0.28, 0.87] |
| Concept | Settled | 0.75 | [0.63, 0.86] |
| Temporal | Transition | 0.52 | [0.34, 0.67] |
| Temporal | Settled | 0.52 | [0.15, 0.63] |
| Label | - | 0.30 | [0.18, 0.52] |

- With three domains, W of independent rankings is 1/3 on average, so 0.29 and 0.30
  are at chance level
- Only settled concept drift passes, where ARIMA is the worst and TimesFM is the best.
  It also passes with the spring date (0.83), but not with the 2023 date (0.71
  [0.44, 0.87])
- 9 pairs of models have an opposite order in two domains with the Bonferroni
  bootstrap, but **only 4 with paired t-tests**, which are safer for 12 series
- Is it only noise? In the same domain, the rankings of two random halves of the
  series agree well for covariate transition (Spearman 0.70 to 0.95), so the
  disagreement across domains is real there. They agree poorly for concept
  transition (0.00 to 0.85) and some temporal cases, where no conclusion is possible
- Rankings agree more across dates of the same domain than across domains: the
  mean W is 0.76 against 0.49 for covariate transition

### Question 2: families

The pre-set rule (`q2_preset_rule.csv`, 7 steps ahead): the covariate interval
excludes 0 at every severity, and the concept interval is within +-10 points at
severities 0.25 and 0.5 but not at 1. So question 2 is **supported at 0.25 and
0.5, and inconclusive at 1**, in both phases. The rest of this section uses the
post-hoc split, at severity 1.

| Shift, phase | All classical | Only ARIMA | Scaled ARIMA and ESN |
| :--- | :--- | :--- | :--- |
| Covariate, transition | -2.06 [-2.74, -1.57] | -0.07 [-0.22, 0.09] | -0.27 [-0.49, -0.09] |
| Covariate, settled | -1.97 [-2.45, -1.57] | -0.07 [-0.21, 0.00] | -0.00 [-0.00, 0.00] |
| Concept, transition | -0.11 [-0.19, -0.05] | -0.20 [-0.36, -0.11] | -0.10 [-0.21, -0.04] |
| Concept, settled | -0.14 [-0.18, -0.12] | -0.21 [-0.27, -0.17] | -0.18 [-0.21, -0.16] |

![Families](../results/figures/families.png)

*Figure 3. Foundation minus classical adjusted degradation, in percentage points,
on the real data at severity 1, 7 steps ahead, with 95% intervals. The gray band
is the equivalence range of +-10 points.*

- **H2a** passes in both phases as a group, but not on finance (table below). The
  size comes from Prophet and ESN, which keep the old scale. Against ARIMA alone
  the interval includes 0
- **H2b** fails at severity 1: the settled interval is below -10 points, and the
  transition interval crosses it. The benefit of foundation models is also visible
  against ARIMA alone and the scaled models. It comes from energy (table below)
- **Scale is not pretraining (H5, exploratory)**: normalizing each window takes the
  settled damage of ESN from 498% to 0% on energy and from 232% to 0% on weather.
  The clean error goes from 0.86 to 0.93 on energy, and from 0.75 to 0.79 on
  weather. The settled 0% is a mathematical property of any model that scales with
  its input, so it can't be evidence about pretraining. In the transition,
  foundation models keep an advantage against the scaled models
- **Units**: multiplying a temperature depends on its zero. In Celsius instead of
  Fahrenheit the damage of ARIMA goes from 61% to 17%, and of Prophet from 474%
  to 207%. Without weather, H2a and H2b have the same answer (-1.85 for covariate
  transition, -0.14 for concept transition), so our answer does not depend on
  this, but the size does
- **Domains**: the difference is negative in 8 of 9 (domain, date) cells for both
  shifts in the settled phase, but only in 6 (covariate) and 7 (concept) in the
  transition. With the domain as the unit there are only 3, and the interval
  includes 0 for every shift (concept settled [-0.51, 0.24]). We can't claim that
  the result holds for other domains

Each dataset alone, and without each dataset, at severity 1
(`q2_by_dataset.csv`):

| Data | Covariate, transition | Covariate, settled | Concept, transition | Concept, settled |
| :--- | :--- | :--- | :--- | :--- |
| Energy only | -3.81 [-5.50, -2.78] | -3.76 [-4.78, -2.94] | -0.27 [-0.50, -0.09] | -0.34 [-0.44, -0.27] |
| Finance only | 0.11 [0.06, 0.17] | 0.02 [-0.04, 0.06] | -0.02 [-0.05, 0.01] | 0.02 [0.00, 0.04] |
| Weather only | -2.48 [-3.62, -1.54] | -2.17 [-3.31, -1.35] | -0.05 [-0.10, 0.01] | -0.10 [-0.13, -0.07] |
| Without energy | -1.18 [-1.79, -0.72] | -1.08 [-1.63, -0.69] | -0.03 [-0.06, -0.00] | -0.04 [-0.06, -0.02] |
| Without finance | -3.15 [-4.16, -2.40] | -2.97 [-3.72, -2.39] | -0.16 [-0.28, -0.06] | -0.22 [-0.27, -0.19] |
| Without weather | -1.85 [-2.69, -1.33] | -1.87 [-2.39, -1.46] | -0.14 [-0.26, -0.06] | -0.16 [-0.21, -0.12] |

- **H2b depends on energy**: without energy the concept intervals are within
  +-10 points in both phases, so H2b would be supported. Energy is also the
  dataset where the concept shift halves the variance of the residual (see
  "Shifts"), but this does not explain it: with the variance kept, energy alone
  gives -0.31 [-0.54, -0.14] and -0.39 [-0.49, -0.31]

Concept drift with the variance of the residual kept (`q2_concept_var.csv`), 7 steps
ahead, next to the original shift:

| Severity, phase | Original shift | Variance kept |
| :--- | :--- | :--- |
| 0.25, transition | -0.02 [-0.05, 0.02] | -0.02 [-0.06, 0.02] |
| 0.25, settled | -0.03 [-0.04, -0.02] | -0.03 [-0.04, -0.02] |
| 0.5, transition | -0.03 [-0.08, 0.01] | -0.04 [-0.08, 0.00] |
| 0.5, settled | -0.06 [-0.08, -0.04] | -0.06 [-0.08, -0.05] |
| 1, transition | -0.11 [-0.19, -0.05] | -0.13 [-0.21, -0.07] |
| 1, settled | -0.14 [-0.18, -0.12] | -0.16 [-0.20, -0.14] |

- The verdicts of H2b do not change at 7 steps: equivalent at 0.25 and 0.5, not at
  1. With the variance kept the foundation models gain slightly more. At 30 steps
  and severity 1 the settled phase is no longer within +-10 points (-0.08 [-0.10,
  -0.07])
- **H2a does not hold on finance**: there the foundation models degrade more in
  the transition (+0.11 [0.06, 0.17]), and the settled interval includes 0. H2a
  holds on energy and weather, and as a group

Context length: Chronos-Bolt takes 28, 56, 105, and 161 steps to recover on
synthetic data with 32, 64, 128, and 256 values, and it is more accurate without
shift with longer contexts. On energy the order is not monotonic (35, 63, 42, 224).

### Question 3: early warning

| Detector | Misses | Median lead | Mean lead | False alarms |
| :--- | :--- | :--- | :--- | :--- |
| Rolling error | 61% | reference | reference | 6% |
| Wasserstein | 63% | 0 | -2.9 | 5% |
| ADWIN | 60% | 0 | -2.5 | 5% |
| DDM | 70% | 0 | -8.3 | 5% |
| KS | 81% | 0 | -12.6 | 5% |

![Alarms](../results/figures/alarms.png)

*Figure 4. Mean lead of each detector over the rolling error, against its measured
false-alarm rate, for targets of 2%, 5%, 10%, and 20%. Above 0 means earlier.*

- All severities. At the strongest one the misses are 48-74%
- The lead is measured with steps capped at 60, so that misses count. On real data
  a median lead of 0 is often two misses, not a tie
- Only harmful shifts (the error rises by more than 50%): misses of 32-66%, and
  the median lead is -14 to -1, so later than the rolling error
- At any of four false-alarm targets (2% to 20%), no detector has a positive
  median lead on any dataset, and none has misses <= 20%
- False alarms are not equal across datasets (`q3_false_alarms_by_dataset.csv`):
  0% to 2% on energy and finance, and 7% to 18% on weather, whose errors change
  with the season. On weather they are above 5% for the rolling error (18%), ADWIN
  (13%), and Wasserstein (11%), with binomial p-values below 0.05. The streams of
  one dataset share series and dates, so these p-values are too small. The limit
  of 5% of H3 holds overall, not on weather
- Finance is the exception, with a positive mean lead of 2-3 steps, but about 90%
  of the streams have no alarm
- DDM with its published threshold has a positive lead, and 42% false alarms

### Question 4: decisions

- **Choice of the model (H4a)**: at severity 1, versus the choice by clean
  accuracy, `robustness` changes the error after the shift by -18% (transition)
  and -18% (settled), and `combined` by -22% and -24%. At severity 0.25
  `robustness` is worse (+11% and +14%), and at 0.5 the change is not significant
  (see "Severity, horizon, and metric")
  - Without covariate shift, `robustness` is +2% [-1, 6] in the transition and -1%
    [-3, 0] in the settled phase (not supported); `combined` is -1% [-3, 1] and -8%
    [-9, -7]
  - Without the models that keep the old scale, `robustness` is -6% and +2%
  - The type and the severity of the shift are assumed known, and the choice is
    made for each of them, so the gain is an upper bound
- **Retraining (H4b)**: ARIMA, Prophet, and ESN retrain on the last 180 values,
  either every 30 steps (`schedule`) or 14 steps after a Wasserstein alarm on the
  one-step errors (`alarm`). The window of 180 and the delay of 14 were not tuned.
  Each dataset has the same weight (`q4b_test.csv`)

The alarm threshold was first calibrated on the streams of question 3 (90 reference
values, 60 steps). The retraining stream is longer (228 steps), and after a
retrain its reference has only 30 values, so it has more chances of a false
alarm. The matched calibration uses clean streams with the same shape. Both are
reported:

| Alarm versus schedule | Original calibration | Matched calibration |
| :--- | :--- | :--- |
| All (datasets equal) | +7.7% [5.8, 9.7] | +12.6% [10.3, 14.9] |
| Energy | -1.3% [-5.9, 3.9] | +4.8% [-0.2, 10.5] |
| Finance | +20.0% [16.8, 23.2] | +24.0% [18.9, 29.3] |
| Synthetic | +8.7% [6.1, 11.7] | +11.5% [8.4, 15.2] |
| Weather | +4.5% [1.1, 9.2] | +10.9% [6.9, 15.4] |
| ARIMA | +0.7% [-0.5, 1.8] | +0.1% [-0.7, 1.0] |
| ESN | +1.5% [-1.6, 5.0] | +2.7% [-0.4, 5.9] |
| Prophet | +22.1% [17.3, 27.3] | +38.8% [32.5, 45.6] |
| Fewer retrains | 85% | 90% |

Share of the streams with at least one alarm retrain (`q4b_alarm_rates.csv`):

| Streams | Original calibration | Matched calibration |
| :--- | :--- | :--- |
| Without shift, with a retrain (all) | 33% | 19% |
| Without shift, with a retrain (energy) | 14% | 0% |
| Without shift, with a retrain (finance) | 47% | 6% |
| Without shift, with a retrain (synthetic) | 12% | 8% |
| Without shift, with a retrain (weather) | 61% | 61% |
| Covariate shift, never retrained | 3% | 15% |
| Concept shift, never retrained | 31% | 47% |
| Temporal shift, never retrained | 54% | 69% |

- H4b is **not supported under both calibrations**: the error is more than 5%
  above the schedule. It holds for ARIMA under both, and for ESN only under the
  original calibration (upper bound 4.97%; 5.9% matched)
- The original calibration retrains a third of the streams without shift, against
  a target of 5%. The matched one lowers this to 19%, but not on weather (61%),
  whose errors change with the season
- The schedule is a weak baseline: without shift it is worse than never retraining
  for ARIMA (0.859 against 0.826) and ESN (0.942 against 0.842)

### Real events and controls

Error in the 28 steps after the event versus the 60 steps before it, for the seven
models (`events.csv`):

- COVID crash (finance, Feb 2020): the error rises by 461-818% for all the models
- Tariff shock (finance, Apr 2025): it rises by 118-209% for all the models
- COVID lockdowns (energy, Mar 2020): it falls for 5 of 7 models
- Winter Storm Uri (energy, 2 authorities, Feb 2021): it rises by 45-123%
- Pacific Northwest heat dome (weather, Seattle, Jun 2021): it changes by -11% to
  +4%, and falls for 4 of 7 models
- Four events are before the release of all three foundation models, which may
  have seen them. The tariff shock is after the release of Moirai 1.1 (June 2024)
  and Chronos-Bolt (November 2024), so they can't have seen it, and before the
  release of TimesFM 2.5 (September 2025). These numbers are descriptive
- Two other shift dates, October 2023 (before the release of the models) and March
  2025 (before the release of TimesFM), give the same signs: below 0 for covariate
  shift in both phases, and for concept drift in the settled phase

## 6. Discussion and limitations

- **Three real domains** give little power to test agreement and no significance at
  the domain level. The 12 series of a domain share dates, so series-level intervals
  are too narrow
- **Injected shifts are idealized**. A covariate shift of +100% is large, and it has
  no natural meaning for a temperature
- **Real concept drift has no oracle**: we can't separate a harder problem from a worse
  model, only compare models on the same data
- **The classical models are fit once** and do not scale the window, by design. Prophet
  can't be scaled this way, since it ignores the recent values
- **Contamination**: the test period is after the release of the weights, but the
  clean period (400 steps) and four of the five real events are before it. It matters
  for the
  clean accuracy, the label shift, and the choice by accuracy. Only README files
  changed after the weights were released
- **Detectors see 60 steps** of one stream, and the reference has 90 values
- **Moirai is sampled**: its forecasts reproduce exactly with the same batches, and
  another seed changes the MAE by less than 1%. It moves single values more
- **Datasets of each question**: questions 1 and 2 use the three real datasets.
  Questions 4a and 4b also use the synthetic data, as a fourth dataset with the same
  weight as each real one. On the real data alone, `robustness` changes the error by
  -17% (transition) and -23% (settled) at severity 1 (`q4a_test_real.csv`), and
  the rows by dataset of question 4b show each real dataset
- **The choice of question 4 is not resampled**, so the intervals ignore that the choice
  could change with other data
- **Label shift measures mostly the difficulty of the targets**: in the clean
  windows, the error grows with the level of the target on energy and finance
  (median rank correlation 0.51 and 0.57 over series and models), and falls with it
  on weather (-0.42) (`label_target_error.csv`). The label degradation has the same
  sign for all the models: positive on energy and finance (up to 70-97% on finance
  at severity 1), negative on weather. It says little about the robustness of a
  model
- **Error found and fixed**: the first version of the real concept shift used a
  centered mean, which leaks the future. We recomputed all real concept forecasts
  (see `progress.md`). The answer to H2b changed
- **Post-hoc choices**: label weights changed after partial results (the first
  version put 2% of effective weight on finance); `esn_scaled`, `arima_scaled`, units,
  other dates, domain cells, harmful alarms, t-tests of the flips, and more bootstrap
  draws were added after the first results
- **One seed for the ESN**: its random weights use seed 0. With seeds 0-5 its
  settled damage under covariate shift at severity 1 is 422-670% on energy and
  232-289% on weather, and 0% for `esn_scaled` with every seed (`esn_seeds.csv`),
  so H5 does not depend on the seed
- **`esn_scaled` is normalized differently in training and prediction**: its
  output layer is trained with one mean and std dev of the training data, and it
  forecasts with those of each window. A version trained on normalized windows
  could be more accurate without shift
- **Moirai settings**: its patch size (16) was chosen among 8, 16, and 32 on 6
  series of each dataset (`moirai_patch.csv`; MASE 0.760, 0.729, and 0.731), with
  targets up to August 2024 (January 2024 for finance). These data are after the
  shift date of the 2023 control and overlap the clean period of the spring
  control, so the controls are not out of sample for this choice. The selection
  uses a period of 7 also for finance (5 trading days), which changes only the MASE
  scale, the same for every patch size. On a noise-free weekly sine of amplitude
  10, Moirai has an MAE of 2.2, against at most 0.19 for the other models
  (`sine_check.csv`)
- **Small versions** of Chronos-Bolt and Moirai, and no fine-tuning
- **Topics of the project description that we did not do**: robust training of the
  models against shift, early warning with an autoencoder, and a causal analysis of
  the shifts. The foundation models are used zero-shot only, without fine-tuning.
  The UCR archive was dropped since it is for classification, and M4 since it is in
  the pretraining data of the foundation models
- **Many comparisons**: only the flips of question 1 have a correction, within each
  shift and phase

## 7. Conclusion

At the strongest shift, the way a model handles the scale of its input explains
the largest differences in robustness on these datasets. Foundation models degrade
less under concept drift only at severity 1, and mostly on energy; at milder
shifts the families are equivalent. Rankings do not transfer reliably across
domains at any severity, monitoring the rolling error is as good as the detectors,
and choosing a model by its robustness helps only for strong shifts. The
differences between the families are not significant with the domain as the unit,
so these results may not hold for other domains.

## References

- Ansari et al. Chronos: Learning the Language of Time Series. TMLR, 2024
- Bifet and Gavalda. Learning from Time-Changing Data with Adaptive Windowing. SDM, 2007
- Das et al. A Decoder-Only Foundation Model for Time-Series Forecasting. 2024
- Dau et al. The UCR Time Series Archive. 2019
- Gama et al. A Survey on Concept Drift Adaptation. ACM Computing Surveys, 2014
- Grundy, Killick, Svetunkov. Online Detection of Forecast Model Inadequacies Using
  Forecast Errors. arXiv:2502.14173, 2025
- Poenaru-Olaru et al. Prepared for the Unknown: Adapting AIOps Capacity Forecasting
  Models to Data Changes. arXiv:2510.10320, 2025
- Simeone. Time Series Foundation Models for Energy Load Forecasting on Consumer
  Hardware. arXiv:2602.10848, 2026
- Wen et al. LiveHouse-TS: An Open-world Living Benchmark for Time Series Foundation
  Models. arXiv:2608.17299, 2026
- Woo et al. Unified Training of Universal Time Series Forecasting Transformers. 2024
