# Research approach

## Questions

1. How often do observed decisions differ from a simple EV benchmark?
2. How much expected money do accepting contestants forgo under stated assumptions?
3. How do explicit risk preferences change the comparison?
4. Do previous outcomes help explain or predict acceptance?

## Sample and benchmarks

Use the Australian replication data of de Roos and Sarafidis, selected series
2.0, 3.0, and 3.1, excluding special-show flags 1, 2, and 3. Reconstruct each
remaining-prize board and retain eligible offers through the first Deal.
Record exclusions and validate show/round uniqueness, numerical values,
board means, and chronology.
Missing or unknown special-show flags remain clean under the current sample
policy; this is not independent verification of their game format.

The EV rule accepts when the observed offer is at least the mean remaining
prize, using the configured tolerance; ties are Deal. This compares the offer
with a uniform remaining-prize lottery under a commitment to reject all future
offers. It does not solve the full sequential stopping problem.

Compare actual decisions with the rule at every eligible offer. Report both
offer-weighted disagreement and the mean disagreement within shows. For money,
use at most one accepted offer per show and define the signed gap as
`board_ev - bank_offer`. Preserve negative gaps from above-EV acceptances.
Do not sum gaps over rounds or assign zero gaps to shows that never accept.
Report signed means and medians, the below-EV share, and positive/relative gaps
with explicit denominators. Relative gaps are undefined at zero EV; positive
gaps alone cannot establish aggregate underperformance. Accepted-show results
do not describe all contestants. Rejecting above EV can preserve valuable
future offers and is not automatically an error.

## Risk and previous outcomes

The implemented risk benchmark uses CRRA certainty equivalents with an explicit
positive offset, not observed contestant wealth. Gamma zero recovers EV;
positive gamma represents risk aversion. Compare fixed and round-dependent
rules on held-out shows, selecting parameters on training shows. Report
balanced accuracy, acceptance precision/recall and F1 alongside overall
agreement. Grid-edge selections and tied fits limit preference identification.

The initial design also considered CARA:
`CE(a) = -log(mean(exp(-a * prize))) / a`, with `CE(0) = EV`.
This remains an alternative utility assumption, not an implemented experiment;
the reported results use CRRA. Its coefficient has inverse-currency units and
requires numerical stability and a justified risk-tolerance grid.

Previous outcomes are changes in board EV, not realized financial losses.
Regression models examine conditional associations and incremental prediction.
Matching compares different shows in the same round with similar current offers,
board EV, and prize variability. Current-state adjustment, unmeasured
preferences, and selection into later rounds limit causal interpretation.
The matched interval conditions on constructed pairs rather than rematching.

## Uncertainty and evidence

Resample whole shows to retain within-show dependence. Record seeds, repetitions,
undefined draws, subgroup denominators, and the assumptions behind each interval.
Sampling intervals do not resolve reconstruction error or unmeasured confounding.
Missing paths after Deal prevent direct observation of alternative full policies.
Bootstrap draws retain repeated-show multiplicities; paired comparisons use
the same draws. Report sparse groups and undefined intervals explicitly.
Previously inspected test samples are not new confirmation data, and settings
chosen after observing results remain exploratory. Do not choose settings to
manufacture significance or force sample counts to match earlier reports.

Banker models and approximate lookahead are supporting sensitivity comparisons.
Further complexity needs evidence that it changes decisions or conclusions.
Compare models on identical held-out shows and account for Monte Carlo error.
Use full eligible cohorts or explicit sampling weights; round-balanced samples
are not automatically population representative. Keep overlapping near-EV
diagnostics separate. Finite lookahead uses an optimistic terminal value, and
simulation intervals do not include banker-model error or predictor shift.

The [paper](paper/paper.tex) specifies the full methods and findings.
[Saved tables](paper/evidence/), [progress.md](progress.md), and the
[research Google Doc][research-google-doc] hold the evidence and experiment record.

[research-google-doc]: https://docs.google.com/document/d/11ZPG65jeYcgCpXfRy1uXLUIVwdLe3EtJ-0dUF4YuGWE/edit?tab=t.0#heading=h.qxvr8ydiexxd
