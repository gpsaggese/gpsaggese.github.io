# Chronological stability supplement

The primary analysis estimates historical causal responses under the stated
identification assumptions. Its synthetic recovery, data checks, HAC and block
bootstrap intervals, exclusions, placebos, and confounding sensitivity address
that research question. A predictive train/test score would not by itself
validate a causal effect. [DoWhy's validation guidance](https://www.pywhy.org/dowhy/v0.14/user_guide/intro.html#testing-validity-of-a-causal-analysis)
explains why evaluating causal estimates requires challenging their assumptions.

This supplement asks whether the fitted shock-response coefficients differ
between earlier and later historical periods. The full sample remains the
primary result. No forecasting model or trading strategy is evaluated here.

## Protocol

The cutoff is fixed at January 2020 for this supplementary run, motivated by the
pandemic and subsequent economic regime. We have already inspected the full
panel, its estimates, and pandemic exclusions. Both periods therefore contain
previously examined data. This is exploratory retrospective analysis, with no
claim of an untouched holdout or preregistration before seeing the full data.

| Period | Calendar coverage | Raw months | Complete windows at h=0, 1, 3 |
| --- | --- | ---: | --- |
| Full | January 2008–December 2025 | 216 | 216, 215, 213 |
| Earlier | January 2008–December 2019 | 144 | 144, 143, 141 |
| Later | January 2020–December 2025 | 72 | 72, 71, 69 |

Each period constructs its own cumulative outcomes. An earlier-period outcome
never incorporates a return from the later period. This drops 0, 1, and 3
windows at the boundary relative to the full-sample fit. Months remain in order;
there is no random shuffle or interpolation across omitted windows.

The treatment is standardized using the original manifest's full-panel mean and
SD in every period. This preserves the units of the causal comparison. It is a
retrospective scale, and is not presented as a training-only transform for a
prospective forecast. The published shock also uses its existing data vintage;
the supplement does not reconstruct shocks as they would have been available
in real time.

The outcomes are the portfolio and the three individual airlines, at horizons
0, 1, and 3. Controls, confidence level, cumulative-return formula, and automatic
HAC rule are inherited from the main specification. Each result reports its
actual sample and bandwidth. There is no tuning against the later period.

For each outcome and horizon, a joint regression includes the shock, a later-
period indicator, and their interaction. Any specified controls also receive
period interactions. The interaction coefficient is the later-minus-earlier
slope difference. Its 90% interval uses the shared calendar-aware HAC estimator,
preserving the gap from boundary-window removal and the original overlap
bandwidth. This tests the difference directly; comparing which separate
intervals happen to cross zero is not a test of a change.

These comparisons have a smaller effective sample and involve multiple outcomes
and horizons. A wide change interval cannot establish that the effect is stable.
A change could reflect different economic responses or different confounding;
it does not identify which explanation is correct.

## Verified historical results

Effects below are percentage points of cumulative portfolio return per +1
frozen shock SD. Brackets contain 90% HAC intervals.

| Horizon | Full sample | Earlier period | Later period |
| --- | --- | --- | --- |
| 0 | -1.611 [-3.239, 0.018] | -2.764 [-4.352, -1.177] | 1.117 [-1.704, 3.937] |
| 1 | -1.309 [-3.425, 0.807] | -1.744 [-3.947, 0.458] | -0.141 [-4.964, 4.682] |
| 3 | -0.973 [-4.084, 2.138] | 0.543 [-3.109, 4.196] | -3.641 [-9.314, 2.032] |

The earlier period's same-month estimate is negative, while the later period's
point estimate is positive and its interval includes zero. The direct h=0
change is **+3.881 pp**, with interval **[0.704, 7.058]**. This provides exploratory
evidence of a difference in the same-month fitted response across the chosen
periods. It does not establish a positive causal effect in the later period.

The h=1 change is +1.603 pp, interval [-3.708, 6.915], and the h=3 change is
-4.184 pp, interval [-10.808, 2.439]. Both include zero and are wide. Lack of a
clear difference at those horizons does not establish temporal stability.

There are 12 direct comparisons across the portfolio and individual airlines.
Four unadjusted 90% change intervals exclude zero: portfolio h=0, DAL h=0,
UAL h=0, and LUV h=3. The intervals have no multiplicity adjustment, and the
portfolio shares its underlying returns with the carrier comparisons. These
results should be reported together, without selecting only favorable rows.

The full-sample results reproduce the original estimates. This supplement adds
evidence that the short-horizon historical relationship depends on the period.
It strengthens the case for a cautious, conditional conclusion and supplies no
evidence of forecasting accuracy or trading profitability.

## Run

From a checkout containing this supplement, build the project image and rebuild
the frozen panel following `data/README.md`. Then run:

```bash
docker build -t group30-dowhy:temporal .
docker run --rm --network none -e MPLCONFIGDIR=/tmp/matplotlib \
  -v "$PWD:/app" -w /app group30-dowhy:temporal \
  python -m unittest discover -s tests -v
docker run --rm --network none -e MPLCONFIGDIR=/tmp/matplotlib \
  -v "$PWD:/app" -w /app group30-dowhy:temporal \
  python scripts/run_temporal_stability.py
```

The script rejects a panel checksum mismatch and writes ignored local outputs:

- `results/generated/temporal/temporal_estimates.csv`: full, earlier, and later
  estimates with sample dates, window counts, units, intervals, and data ID.
- `results/generated/temporal/temporal_changes.csv`: direct slope changes and
  their intervals, period counts, and omitted boundary windows.
- `results/generated/temporal/temporal_validation.json`: data and source hashes,
  settings, versions, and explicit retrospective-analysis labels.
- `results/generated/temporal/temporal_stability.png`: portfolio coefficients
  and intervals by period and horizon.

The empirical notebook calls the same runner and displays the portfolio tables
and figure. Its interpretation and the README incorporate these findings while
retaining the full-sample estimates as primary. The later-period effect remains
uncertain, and the period comparison limits any claim of a stable negative
response across the entire sample. The conditional causal assumptions remain
necessary.
