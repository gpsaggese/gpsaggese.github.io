# Progress log

## 2026-12-02: Design fixed before the main runs

### Hypotheses and what decides them

- The numbers are in `tsshift/config.py`
- Q1: robustness rankings agree across datasets
  - Supported if Kendall's W >= 0.7 and its 95% interval is above 0.5
- Q2: foundation models degrade less than classical ones under covariate shift,
  and not less under concept drift
  - Supported if the paired difference excludes 0 for covariate shift and is
    within +-10 points for concept drift
- Q3: alarms come before the visible rise of the error
  - Supported if the median lead time is > 0 with <= 20% misses, at <= 5% false
    alarms per 60-step stream on held-out streams
- Q4a: choosing by robustness gives a lower post-shift error than by accuracy
- Q4b: retraining on alarm has an error within 5% of the fixed schedule, with at
  least 30% fewer retrains
- Anything else is inconclusive

### Decisions

- Foundation models are zero-shot, with pinned weights
- All the models see the same 128 values; classical ones are fit once, on data
  that ends 400 steps before the shift, so that the 400 steps are clean
  out-of-sample data for all of them
- Shift date of real data: 2025-10-15, after the release of the three models
  - Control: 2023-10-15
- Delta raw is the definition of the spec; delta adjusted removes the known
  scale change (covariate) or the change of the oracle error (synthetic concept)
- Label shift: importance weights on the target of clean windows
- EIA instead of the Kaggle energy file: same topic, and it reaches 2026
- UCR dropped (classification); M4 dropped (in the pretraining of the models)

### Problems found

- Energy: hours with 900 GW in TVA; masked with a causal rule (8 days in total)
- Prophet 1.5.0 fails with cmdstanpy 1.3; pinned 1.2.5
- Moirai patch size 16 chosen on data before the clean period

## 2026-12-03: Change of the design after a look at partial results

- Before the runs of Moirai ended, the analysis was run on six models to find bugs
- Label shift: the weights `exp(z)` were concentrated on few windows for series
  with heavy tails, with degradations around 150%
  - Now they tilt the normal scores of the ranks
  - This is a change after seeing (partial) results, and it is the only one so far
- The thresholds of the hypotheses did not change

## 2026-12-03: Post-hoc analyses, after the final results

- These were added after the results, so they are exploratory:
  - Echo state network with each window normalized (`esn_scaled`)
  - Q4a without covariate shift, and without the models frozen at the old scale
- Reason: against ARIMA alone the advantage of foundation models under covariate
  shift is not significant, so it may come from normalization

## 2026-12-03: Audit

- Error found: the concept shift of real series used a centered mean, which puts
  the future of the original series in the past of the shifted one
  - Placebo: the past of the shifted series predicted future noise (R2 of 0.11 for
    7 steps; it must be 0). With a mean of only past values it is 0
  - All the forecasts for concept shifts of real data were computed again, and
    the test is now in `test/test_shifts.py`
- Checked without finding errors: no forecast of the 5 models tested changes when
  the future changes; stored forecasts match new ones for the 4 models tested; 63
  degradations computed again without shared code match
- Weights: only README files changed after the shift date in the repositories of the
  models; the weights are from 2024-11-13, 2025-10-01, and 2024-06-14
- Added: reliability of the rankings, alarms on harmful shifts, recovery by context

## 2026-12-03: Results after the fix, and second audit

- All concept forecasts of real data were computed again. The main changes:
  - H2b went from unclear to rejected in the settled phase: -0.14 [-0.18, -0.12]
    (before -0.10 [-0.12, -0.08])
  - H1: settled concept drift now passes (W 0.75), the other 6 cases still do not
  - H4b: +7.8% (before +6.7%), and H4a `robustness` is -18% in both phases
- Checked for all nine models (seven and two scaled): no forecast changes when the
  future changes, and stored forecasts match new ones on 9 (dataset, date) cells, with
  one series for each.
  Moirai matches only with the same batches, since it is sampled; another seed
  changes the MAE by less than 1%
- 84 degradations for concept drift, computed again with separate code, match
- Changes of the analysis after a review, all on stored forecasts:
  - Flips: 50000 bootstrap draws (2000 can't resolve a 0.04% quantile), and paired
    t-tests: 9 flips, 4 confirmed
  - Recovery curves use the same scale as MASE
  - Domain-level intervals over 3 domains: they include 0 for all the shifts
  - Families without weather, since a change of scale depends on the unit
- `test/test_report.py` checks the main numbers of the report (not all of them) against
  the tables. It was tested with wrong numbers on purpose: the first version missed
  1 of 4, so it was made stricter

## 2026-12-04: Fixes after the audit (`AUDIT_REPORT.md`)

- The entries above are unchanged. Corrections to them are listed here
- The project folder is under git from 2026-12-04 (local repository). Nothing
  before that date is version-controlled, so the dates in this log are not proof
- The setting of the main tables (severity 1, 7 steps ahead, MAE) was not fixed in
  this log: it was chosen after the design. All severities and horizons are now
  reported (`experiments/run_sensitivity.py`)
- Question 2: the rule above is joint. The report now gives its verdict first:
  supported at severities 0.25 and 0.5, inconclusive at 1. The split into H2a and
  H2b and the null hypotheses were written on Dec 3, after the results
- `config.py` on Dec 3: added `T0_DATE_SPRING`, `SCALED`, and `N_BOOT_FLIPS`. The
  thresholds did not change
- Correction of the entry of 2026-12-02: the largest raw hourly value of TVA is
  9971 GW (2024-12-18), not 900 GW (`energy_raw_extremes.csv`)
- Correction of the entry of 2026-12-03 ("H2b went from unclear to rejected in the
  settled phase"): at severity 1, the settled phase went from unclear (-0.10
  [-0.12, -0.08]) to rejected (-0.14 [-0.18, -0.12]), and the transition went from
  equivalent (-0.06 [-0.09, -0.04]) to inconclusive (-0.11 [-0.19, -0.05])
