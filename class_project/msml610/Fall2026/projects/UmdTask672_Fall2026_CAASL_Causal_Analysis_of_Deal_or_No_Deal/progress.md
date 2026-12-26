Google Doc: [CAASL research findings and visual evidence][research-google-doc]

[research-google-doc]: https://docs.google.com/document/d/11ZPG65jeYcgCpXfRy1uXLUIVwdLe3EtJ-0dUF4YuGWE/edit?tab=t.0#heading=h.qxvr8ydiexxd

## 2026-12-04 — F1–F2 imports and audited preparation
Date: 2026-12-04
Screenshots:
- screenshot: to add
  - Where: `outputs/runs/20261204T065327236716Z-3eb10085/stage_counts.csv`.
  - What it does: reconciles source rows/shows, exclusions and retained decision keys.
Learned:
- Starting commit `b76a104b601bd6e2484d6bcce6f6471f30a2934f`; F1 branch `feat/src-absolute-imports`, F2 `feat/baseline-prepare`; earlier changes were preserved.
- F1 switched imports to `src.*`, removed test path insertion and used module invocation; calculations were unchanged. Installed already-declared joblib/scikit-learn after 97 passed/1 failed.
- F1 tests 98→99; F2 99→130 (31 added). `--confcutdir=.` excludes unrelated parent conftest/helpers requirements.
- Flow, rows/shows: raw 4664/424 → series 3905/355 → special-show 3421/311 → reconstruction 3410/310 → offers 2136/291.
- Whole-show exclusions: 69+44+1+19=133; 424−133=291. Retained row-key membership and exact row/show reconciliation are checked at each stage.
- Features may remove rows within retained shows; `sample_ids.csv` preserves `(show_id, round)` membership. Reconstruction excludes an entire mismatched show.
- Preparation needs only raw input/config; seed is recorded but preparation is deterministic. Invalid config fails before run creation; processing failure leaves a failed manifest.
- Microsecond UTC run IDs and `exist_ok=False` prevent overwrite; config/raw SHA-256, Git state and six artifacts were verified; this run was complete and dirty.
- Original F2 permitted arbitrary series subsets; the Dec 6 `baseline_v1` decision below supersedes that configurability without changing this sample.
Next:
- Evaluate human choices and monetary gaps before expanding optional models; preserve reproducible evidence and the fixed sample policy.

## 2026-12-06 — Review, input/tolerance fixes and sample policy
Date: 2026-12-06
Screenshots:
- screenshot: to add
  - Where: `notebooks/strategy_evaluation.ipynb`; `notebooks/human_decision_evaluation.ipynb` / Baseline preparation audit.
  - What it does: selects an explicit audited run and displays resolved policy, tolerance and counts.
Learned:
- Review began with 130 passing tests. Show 336 fails reconstruction at round 11 despite Deal at round 8; its first eight rounds reconstruct, offer 30000 versus EV 30083.333333. Keep whole-show exclusion pending approval.
- Synthetic string offers "90"/EV "100" compared lexically; negative/infinite money also passed. This was an API bug, not corruption found in the baseline.
- Source SHA-256: `d51d0343c3f32e3fc2244b62e9903f62a0cfea8a5a0222ca8e702855c7e9715d`; README defines −999 as missing, not negative money.
- Of 4664 rows, 1512 offers are −999: 1161 post-Deal, 350 in never-Deal shows without decisions, one show 375/round 1 No Deal; show 375 is already special-show excluded. No other negative/infinite/zero offers or string cells.
- Cleaned missing offers: 1109; reconstructed: 1106 plus 291 missing EVs on empty terminal boards. Final 2136 offers/291 shows have finite positive float64 money, no strings/missing values; recomputed EV difference is zero.
- EV input validation rejects nonnumeric/bool/complex, missing, nonfinite and negative money with column/count errors; no coercion, filling or dropping. Standalone zero money remains valid. Tests 130→158 (+26 synthetic/+2 integration).
- Supersession: adopted absolute `tol=0.000001`, `rtol=0`; near ties below EV now recommend Deal, replacing exact-only comparison. Feature EV/ratio checks use configured tolerance and canonical board means after validation.
- Board [1,3], stored EV 2.00001, offer 2.000005 reproduced the tolerance mismatch; all 2136 baseline recommendations were unchanged after correction. Tests 158→192 (+34).
- Supersession: notebook now selects an audited run explicitly instead of legacy processed CSV; verifies complete preparation, config hash, IDs and counts. Missing/inconsistent runs raise; no newest-run fallback or guessed tolerance for old runs.
- Tolerance run `outputs/runs/20261207T043323202515Z-0efb7300/`: same keys, EVs and recommendations; notebook reproduced 86.70% agreement, 169 below-EV acceptances and 115 EV-recommended rejections.
- Supersession: `baseline_v1` locks series [2.0,3.0,3.1] and excluded flags [1,2,3], replacing arbitrary pipeline subsets; unknown/conflicting settings raise. Missing special flags remain clean unless another excluded flag occurs in that show.
- Resolved policy, lists, raw path and actual explicit input path are saved before hashing. Core seed/output/stages/tol remain required; reconstruction/first-Deal rules are fixed algorithms, not config switches.
- Policy run `outputs/runs/20261207T045516965031Z-301703f4/` matches the preceding run byte-for-byte; feature SHA `e2d51cb4b8f2eaccb4161ecc777d66cbee1bb75b3a8f9b51cdc51d0fc8b3ba0d`, IDs SHA `90e39760e1115dbff5f2fb3f679965b30b94a0b19273f8231b45da5eb9b97eef`.
- Added thin preparation notebook/configs/smoke.json and superslow marker; fast 184→204, integration 9, total 213; real notebook 1.34s. Branch progressed through `feat/feat/baseline-prepare`; no sample change.
- Deferred banker issues: two-prize/constant skew NaN in features versus zero in simulation (91 two-prize baseline offers, no constant boards); fallback skew bias differs ([1,2,10]: 1.6523167403 versus 0.6745554845).
- Deferred: repeated board parsers; fallback removes nonfinite prizes whereas core parser rejects; duplicated grouped splits currently agree but can diverge after independent filtering.
- Deferred: round-balanced state sampling plus unweighted averages is not population representative (`--max-decisions 0` avoids this); exploratory notebook is tracked but zero-byte/invalid.
Next:
- Retain banker/lookahead as optional supporting checks; preserve baseline membership. Paper, Google Doc and source/game-rule verification remain deferred.

## 2026-12-07 — F3–F8 human evaluation and uncertainty
Date: 2026-12-07
Screenshots:
- screenshot: to add
  - Where: `notebooks/human_decision_evaluation.ipynb` / Data anomalies, Decision-row validation, Offer/EV by round, E1 decisions, E2 accepted-offer shortfalls, Series × acceptance-round counts.
  - What it does: shows source evidence, validated comparisons, monetary summaries and composition without repairing unusual records.
Learned:
- Continued on `feature/prepare-and-validate-baseline`, preserving earlier work; applicable optional testing/notebook rules were absent. F3 used existing loaders/reconstruction; source bytes and sample membership stayed unchanged.
- F3 correction: shows 219/8, 50/6 and 2/6 are above EV but below board maximum; keep them. Only show 4/9 is accepted above maximum: source line 42, offer 400, board [2,25], EV 13.5, ratio 29.6296296.
- Show 4's later openings support its final pair; raw offer already equals 400. No documented mandatory cap, alternative board or special payment was found. Flag/retain pending independent verification; do not guess 4 or exclude it.
- Other inspected records: 219/8 (source line 2450), offer 200, board [2,25,250], EV 92.3333333; 50/6 (545), offer 4000, board [5,75,100,150,7500], EV 1566; 2/6 (17), offer 1250, board [1,2,100,250,2000], EV 470.6.
- All inspected shows have special_show=0 and the standard series board; series-3.1 Supercase documentation does not establish another ordinary board. Their source prize inventories support reconstruction; this is not independent footage verification.
- Eight exact ties: 33/6=6700, 122/8=7500, 279/9=80, 284/9=30000, 314/8=400, 342/9=200, 360/9=6, 406/9=1000; all source-consistent, keep all; three accepted/five rejected. Exact-equality anomaly diagnosis differs from tolerance-based policy.
- Notebook runs now use TemporaryDirectory; loaded frames survive cleanup. Two smoke cases cover offers/no offers, absent case IDs, ties, unchanged input bytes and no persistent output. F3 notebook 2.92s; fast 204→206.
- F4 validates required fields, real dtypes, finite/nonnegative prizes/money, identifiers, positive integral rounds/cardinality, board mean/length, unique keys, within-show chronology and no post-Deal rows; errors identify column/affected count.
- Interleaved shows, duplicate indices, nullable numeric types, boolean choices and nonempty zero-prize lotteries are supported; bool/complex money is rejected. Boards must be in-memory lists/tuples/1-D arrays; no parsing, repair, sorting or dropping.
- Validator preserves input/index, adds strict offer>board-max bool flag, and runs before pipeline writes. O(n+p) flattened reductions/factorized IDs plus one chronology groupby; scaled mean handles finite-prize overflow. F4 +100 fast tests; notebook 3.35s; only show 4/9 flagged.
- F5 uses one pooled/series-round table with count/mean/median/sample std/q25/q75; linear quartiles, singleton std NaN, overlapping scopes never summed. Invalid ratios raise; empty input preserves schema. O(n log n)/O(n).
- Authorized matplotlib>=3.7; src plot helpers retain zero ratios, overbids and outliers, with labeled empty plots. Ratio medians rise 0.128155→1.001085 (rounds 1→9); round-9 mean 1.347500/std 3.005110 reflect show 4.
- Series 2.0/3.0/3.1 medians: round 1 [0.099895,0.169747,0.229320], round 9 [1.037487,1.028571,0.999999]. Later rounds are selected survivors, not causal round effects; notebook holds nine pooled/27 series rows.
- E1 compares actual choices with the existing EV rule and summarizes overall/round/series/series-round; offer weighting and mean-within-show weighting are distinct. No eligible offers means no invented zero-rate shows; cell rates sum to one.
- Six-row unequal-show example gives disagreement 3/6 versus show-weighted 7/18. Empty schemas, absent-cell zero counts, invalid keys/cells and row-order invariance are tested; comparisons retain all flagged rows and original columns.
- Supersession: `reject_above_ev` renamed `reject_at_or_above_ev`; old labels now raise. `is_tie` uses absolute gap<=tol; relative stake=absolute gap/EV, NaN at zero EV; valid/undefined counts and pooled quantiles use original rows, never summed round stakes.
- Added same-offer always-No-Deal comparator, ties in all cells and round-first notebook display. Comparator agreement 88.7172% exceeds EV's 86.7041% overall, but round 9 reverses the ordering; agreement does not establish expected payoff superiority.
- Ties are three agree_deal/five reject_at_or_above_ev; the latter have zero stake. Below-EV acceptance stake median/q25/q75 [0.235193,0.140252,0.361120]; rejected-offer stakes [0.120000,0.045436,0.271792]; no undefined baseline stakes.
- E2 keeps one row per eligible show, including never-acceptors with NaN acceptance/gaps, not zero losses. Signed gap=EV−offer; positive=max(gap,0); relative=gap/EV (NaN at zero); below EV means gap>tol. Small positive tolerance ties remain positive.
- Summary scopes are overall/series/acceptance-round; accepted n and never-acceptor count are separate, never-count undefined by acceptance round. Positive-only means differ from all-accepted positive means; singleton sample spread stays NaN; no clipping/correction.
- Main sample retains show 4; authorized acceptance sensitivity removes its signed gap −386.5, keeping 50 never-acceptors. Neither sample includes shows already excluded for no usable offers; favorable offers remain negative signed gaps.
- E2 review fixed conflicting-series attribution, missing source-column checks, signed/positive/relative arithmetic, incorrect relative NaNs and impossible below_ev flags; 16 regression cases. No baseline discrepancy was found.
- Supersession: series consistency moved before first-Deal checking, missing series always rejects, and summarize_shortfalls now accepts configured tol (absolute only), replacing its earlier implicit/shared-tolerance-only interface.
- Supersession: omit empty series/round shortfall groups instead of retaining n=0 rows; retain overall n=0 rows and never counts. Validate before flag filtering; accepted+never counts reconcile. Split validated aggregation from public validation for reuse.
- Composition: 18/21 series×acceptance-round cells are below 20 (two zeros); only 2.0/rounds 7,8 (31 each) and 3.0/round 6 (20) meet count threshold. Marginal series counts 112/88/41; rounds 5–9 24/40/60/59/41; sensitivity subtracts one from 2.0/round 9.
- Authorized narrow notebook-only crosstab exception; zeros count absent shows, not filled monetary gaps. Adopted selected-group wording about rounds 3–6; signed mean is headline estimand and positive-part means are not net losses.
- F8 added local default_rng shared show draws, ratio/median engines, immutable estimate/lower/upper/dropped result and validated E2 wrapper; original statistics are estimates, never mean bootstrap draws. All 291 eligible positions include computational zero weights for never-acceptors.
- Percentiles use linear 2.5/97.5; zero-denominator/no-acceptor draws are omitted and counted; all-dropped bounds NaN even for defined estimates. Masks preserve undefined source gaps and multiplicity; filtered F8 sensitivity originally needed matching indices.
- Median sorts once and locates multiplicity-weighted middle positions; ratio O(Bn), median O(n log n+Bn), bounded O(Cn+B) work plus O(Bn) supplied indices. Chunk size affects memory, not results; no paired-difference estimand added.
- bootstrap_reps became validated/saved: baseline/default 2000, smoke 100; seed nonnegative integer. Zero eligible population raises in make_indices; notebook skips it; all-never population retains undefined E2 results. Preparation-only outputs initially stayed unchanged.
- Seed 42 generated (2000,291) draws with 218–261 acceptors; pooled E2 point estimates matched F7. Intervals remain conditional on exchangeable eligible shows and uniform prizes; no selection/reconstruction/causal uncertainty is resolved.
- F8 tests cover identity/multiplicity, degenerate/all-dropped draws, variable denominators, chunk/readonly/paired indices, validation/overflow and 200 exact brute-force median comparisons; wrapper tests verify one validation and original estimates in both samples.
- F8 committed as `fcecfd0b`; follow-up consolidated 200 median cases into one seed-reporting loop, removed RNG-stream snapshots/duplicate notebook assertions, retained every independent behavior/regression and added 14 missing boundary cases.
- Test progression (fast): 206→306→338→386→415→458→474→491→758→573; integration 9→10. Full F8 768 collected, review 583 passed; uncertainty 260→75, other reviewed collection counts unchanged.
- Review timing 36.46→37.64s does not demonstrate speedup; notebook 17.73→19.03s dominated, CLI 1.73→1.74s, optimized validation 1.48→1.49s. Loop consolidation retains all 200 computations; injected failure reported seed=0.
- Real notebook runs/temporary renders verified F5 20.88s, E1 20.91s, E1 patch 20.82s and E2 10.92s, including cold font setup; temporary figures/runs were removed. Complete historical commands and observations remain in the pre-condensation Git record.
Next:
- Keep source verification of show 4 and explicit risk preferences pending; disagreement/gaps do not prove irrationality, realized loss, sequential optimality or causality. Paper and Google Doc remain deferred.

## 2026-12-08 — F9, reviewed results and post-F9 corrections
Date: 2026-12-08
Screenshots:
- screenshot: to add
  - Where: `notebooks/human_decision_evaluation.ipynb` / Preliminary E1/E2 intervals (F9); `outputs/runs/20261208T082947583578Z-243dc5f3/summary.csv`.
  - What it does: reports shared-show intervals, sample-size bases and suppression reasons under the corrected 100-row contract.
Learned:
- F9 completes implemented E1/E2 uncertainty, not paper/Google Doc work. Optional prepare/evaluate writes comparison, shortfalls, offer/EV and summary CSVs; prepare-only writes none; failed evaluation preserves auditable complete preparation.
- Resolved signature: baseline_v1, series [2.0,3.0,3.1], flags [1,2,3], seed 42, reps 2000, min_group_n 20, tol 0.000001, stages prepare/evaluate, raw `data/raw/zbw/deal-data.txt`; smoke reps 100. Config SHA `243dc5f39eab4fae6d913b996de4e53ae7da5a070ddca3bf7bd4089298fe2e61`.
- Supersession: F9 retains all eligible positions with zero group weights and one shared (2000,291) index matrix for both sensitivity samples, replacing F8's independently resampled sensitivity intervals; point estimates agree.
- excluding_flagged now removes every observation of any show with an over-max offer, even if rejected. Baseline 291→290 eligible and 241→240 accepted; all 50 never-acceptors remain.
- E1 n_shows counts contributing shows, E2 n_accepted counts acceptors; n remains compatible. E1 events counts disagreeing offers; E1 round is offer round, E2 round is acceptance round. Inapplicable counts stay NaN.
- Supersession: the second F9 run `outputs/runs/20261208T052547857448Z-243dc5f3/` replaces `outputs/runs/20261208T051409003730Z-243dc5f3/` schema and zero/all-event E1 intervals with no-variation suppression; pooled/E2 estimates and intervals did not change.
- Reason priority: n<min_group_n, then E1 no variation, then computed no_valid_draws. Inclusive size boundary is n>=20; other low-event groups stay visible. Subgroup results are descriptive, without multiple-comparison adjustment.
- Historical 130-row output had 98 reported/24 undersized/8 no-variation rows; 12 point estimates undefined. Round-3 E2 had 101/2000 undefined draws before suppression computation was removed; rounds 3/4 have only 3/14 acceptors.
- Matplotlib profile: cold pyplot 17.915s (initial persistent build 17.147s), warm 0.424s; first draw/layout 0.046s versus warm 0.044s. Agg/persistent gitignored cache reduced first plotting cell to 0.366s with offers/0.020s without; no plot skipping, shared runs or tier change.
- F9 tests fast 573→598→604; full 583→608→614. Initial notebook 4.815s matched its saved 130-row CSV. Final reviewed-result additions yielded 616 total (604 fast/11 ordinary slow/1 superslow).
- Supersession: reviewed tests replaced the earlier decision not to freeze numerical research results. Only the explicitly asserted counts/points, early-positive-currency share and permitted interval checks below are frozen in tests; other displayed results are descriptive.
- Integration checks assert counts/cells/ties, agreement/disagreement rates, main mean/median/below-EV share and sensitivity mean/below-EV share at rel=1e-9, abs=0; early-positive-currency share 0.5956743611371756 is money in rounds 3–6, not a show fraction.
- Superslow asserts seed 42/reps 2000 and mean endpoints [4154.94,5833.90] at 3% relative tolerance; median bounds need only be finite and bracket the estimate. Sensitivity median and numerical median/subgroup endpoints are not frozen in tests.
- Independent saved-feature audit recomputed 130 point/count rows at atol=1e-9, matching all values/NaNs; four-row hand calculation checked unequal-show weights, EV/zero-EV ties and accepted gaps. It does not recheck preparation, edition rules or shared definition validity.
- Independent round-7/series-3.1 bootstrap used sorted 291-show positions, seed 42/reps 2000/chunk 100, pandas linear [0.025,0.975]; 12 intervals/24 endpoints matched exactly. Both samples coincide because excluded show 4 is series 2.0/round 9.
- Audit found 18 duplicate round E1 rows and 12 empty round E2 rows; F7 empty-round omission had not reached F9. No evidence of a decision declining either fix was found.
- Supersession: post-F9 now keeps only offer-weighted E1 round rows (one offer/show/round) and omits E2 zero-acceptor round groups. Overall empty summaries and existing zero-acceptor series behavior remain defined.
- Supersession: undersized/no-variation groups now skip bootstrap, keep point/reason and leave bounds/dropped blank, replacing compute-then-suppress/count preservation. Computed all-dropped intervals still retain actual dropped counts and no_valid_draws.
- New run above has 100 rows/50 per sample: 84 computed intervals, 16 suppressed. Exact comparison of all 100 retained rows with the previous run found zero differences except the 16 permitted dropped→NaN changes; old runs are preserved.
- Reran `/tmp/recompute_deal_summary.py`: 2136 features, 100 summary rows, zero point/count differences (atol=1e-9); `/tmp/spotcheck_deal_bootstrap.py`: 12 intervals/24 endpoints, maximum relative difference 0. Scratch edits changed only row selection/accounting and run-path handling.
- Post-F9 tests require absent duplicate/empty round rows, blank suppressed dropped and no bootstrap calls; the reviewed integration check now also asserts 100/50-per-sample counts. Full working-tree suite 647 passed; targeted integration/pipeline 121 passed; Ruff F/diff checks passed.
- Audit follow-ups preserved the legacy EV values [40000,20000,35000] against EV 35000 with decisions [1,0,1], shared test builders/IDs and every existing regression assertion/input. Added 30 boundary/string-ID cases and merged two basic EV cases: 616→644 total, 604→632 fast.
- Test lines EV 138→117, human decisions 1088→961, evaluation 786→755 before post-F9 additions; AST checked 88/45 existing test functions. Coverage 1099→1108/1435 lines and 353→360/464 branches (76.46→77.30%), with no covered line/branch lost; C tracer ensures test contexts.
- Known coverage gaps (retained code): analysis, secondary Kaggle loader, inspection CLIs, banker/lookahead and features.py:132,149,151; subprocess coverage deferred. Separate pending test/cache edits are not evidence that every working-tree change was committed.

Final reviewed results (currency units for monetary gaps; rates are proportions):
- Fixed sample: 2136 offers / 291 shows = 241 accepting + 50 never; excluding flagged show 4 leaves 290/240/50. E1 agreement 1852/2136=0.8670411985; always-No-Deal 1895/2136=0.8871722846441947.
| E1 cell | Count | Rate | Ties |
|---|---:|---:|---:|
| agree_deal | 72 | 0.033708 | 3 |
| agree_no_deal | 1780 | 0.833333 | 0 |
| accept_below_ev | 169 | 0.079120 | 0 |
| reject_at_or_above_ev | 115 | 0.053839 | 5 |

| E2 pooled sample | n | Signed mean | Median | Std | Below-EV share | Positive-only mean | Positive/all mean | Relative median | Undefined relative | Never |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 241 | 4975.105680246448 | 2922 | 6695.661117 | 0.7012448132780082 | 7463.839067 | 5233.978433 | 0.150617 | 0 | 50 |
| excluding_flagged | 240 | 4997.445703914142 | 2946 | 6700.647592 | 0.7041666666666667 | 7463.839067 | 5255.786676 | 0.151524 | 0 | 50 |

| Acceptance round | All n | Signed mean | Sensitivity n |
|---|---:|---:|---:|
| 3 | 3 | 10906.74 | 3 |
| 4 | 14 | 13832.22 | 14 |
| 5 | 24 | 11038.57 | 24 |
| 6 | 40 | 6397.19 | 40 |
| 7 | 60 | 4468.34 | 60 |
| 8 | 59 | 2887.66 | 59 |
| 9 | 41 | 325.45 | 40 |
- Round-9 signed median −147.50; source-consistent favorable offers remain visible. Rounds contain different selected shows, not within-show counterfactual paths.

| Sample | Statistic | Estimate | Lower 2.5% | Upper 97.5% |
|---|---|---:|---:|---:|
| all | offer-weighted disagreement | 0.13295880149812733 | 0.122534 | 0.143748 |
| all | show-weighted disagreement | 0.1397029945999018 | 0.129663 | 0.149984 |
| all | signed mean | 4975.105680246448 | 4154.939767 | 5833.898351 |
| all | signed median | 2922 | 1433 | 3775.25 |
| all | below-EV share | 0.7012448132780082 | 0.640816 | 0.757946 |
| excluding_flagged | offer-weighted disagreement | 0.132581 | 0.122043 | 0.143523 |
| excluding_flagged | show-weighted disagreement | 0.139418 | 0.129347 | 0.149672 |
| excluding_flagged | signed mean | 4997.445703914142 | 4177.276114 | 5863.780817 |
| excluding_flagged | signed median | 2946 | 1484 | 3793.875 |
| excluding_flagged | below-EV share | 0.7041666666666667 | 0.643139 | 0.760520 |

| Group | E1 shows/events | E1 interval | E2 acceptors | E2 interval |
|---|---|---|---:|---|
| pooled all | 291/284 | reported | 241 | reported |
| series 2.0 | 127/121 | reported | 112 | reported |
| series 3.0 | 106/111 | reported | 88 | reported |
| series 3.1 | 58/52 | reported | 41 | reported |
| round 1 | 291/0 | no variation | 0 | no E2 rows |
| round 2 | 291/0 | no variation | 0 | no E2 rows |
| round 3 | 291/4 | reported | 3 | n<min_group_n |
| round 4 | 288/17 | reported | 14 | n<min_group_n |
| round 5 | 274/29 | reported | 24 | reported |
| round 6 | 250/51 | reported | 40 | reported |
| round 7 | 210/74 | reported | 60 | reported |
| round 8 | 150/69 | reported | 59 | reported |
| round 9 | 91/40 | reported | 41 | reported |
- Same availability applies to sensitivity; removing show 4 changes pooled to 290/284 E1, 240 E2; series 2.0 to 126/121 E1, 111 E2; round 9 to 90/40 E1, 40 E2. Other counts unchanged.
- Low-event E1 round 3 remains visible: estimate 0.0137457045, interval [0.0034364261,0.0274914089]. Blank dropped means no bootstrap was run; computed intervals still report actual undefined draws.
- Independent interval examples: round 7 mean [3038.89795460,5938.52182292], median [417.5,5098.75], below share [0.634615384615,0.857142857143]; series 3.1 mean [3979.16877694,8914.95559107], median [350,6083.33333333], share [0.615340909091,0.878067257945].

Reproduction from project root (one block; outputs are gitignored, so reviewed results remain inline):
```bash
.venv/bin/python -m src.pipelines.evaluate_humans --config configs/baseline.json
.venv/bin/python -m pytest tests -q --confcutdir=. -p no:cacheprovider
COVERAGE_CORE=ctrace COVERAGE_FILE=/tmp/dond-repro.coverage .venv/bin/python -m pytest tests -m 'not slow and not integration' --cov=src --cov-branch --cov-context=test
```
- Coverage reproduction additionally needs pytest-cov and COVERAGE_CORE=ctrace; keep generated coverage files outside the repository. Temporary audit scripts/results are not durable prerequisites.
- Interpretation: signed mean estimates expected money forgone at acceptance under uniform remaining prizes and rejecting every future offer; it is not realized winnings, exact sequential regret or causal loss. Risk preferences may explain below-EV acceptance; missing post-Deal paths are not imputed.
- Show-bootstrap intervals assume exchangeable eligible shows and preserve within-show dependence; they do not cover selection, reconstruction/game-rule uncertainty or causal effects. Full pre-condensation evidence is retained in the archival Git commit recorded below.
- Complete pre-condensation record: Git commit `5e1b256b`; F9 implementation: `94f2316a`, independently validated from the staged tree with 619 passing tests.
Next:
- Preserve reviewed regression references; document any future reference change and its reason. Keep paper, Google Doc, risk preferences and independent source verification deferred.


## 2026-12-16 — Reproduction and logic review of risk/history extensions
Date: 2026-12-16
Screenshots:
- screenshot: to add
  - Where: /var/folders/qk/144sdvsn0_x6g116r1gkqq4m0000gn/T/caasl-review-20261215-xklc6ycc; notebooks/human_decision_evaluation.ipynb; notebooks/strategy_evaluation.ipynb; paper/05_results.tex.
  - What it does: independently runs the baseline, all five new pipelines, both notebooks and the paper preview; compares saved evidence and probes boundary behavior.
Learned:
- Reviewed commit 3a610672 (latest UmdTask672), compared with ad459fd2; 39 project files changed, +1563/-47 text lines. Original dirty feature checkout was preserved; no production code changed.
- Full suite: 632 passed in 40.06s, including all slow/integration tests; this is the clean branch's 619 prior cases plus 13 risk/pattern/smooth-rule cases. Cold notebook plotting cost 21.36s.
- Rebuilt baseline: 4664 rows/424 shows -> 2136 offers/291 shows; 241 acceptors, 50 never; 100 summary rows. Risk gamma=0 recommendations exactly match the EV rule (zero discrepancies).
- Ran evaluate_risk, analyze_risk_patterns, evaluate_smooth_round_gamma, analyze_previous_outcomes and analyze_matched_outcomes. Both full notebooks passed; human notebook 4.41s, strategy notebook 0.45s. Agg emitted expected show/display warnings.
- Eleven paper evidence CSV tables (146 rows) matched at rtol=atol=1e-9; maximum numeric difference 2.28e-13. Baseline, both held-out comparison tables, matching and bootstrap-difference tables matched exactly at parsed CSV precision.
- Risk held-out split: 204/87 shows, 657 test decisions/66 Deals. Balanced accuracy EV/fixed gamma=.30/smooth (.25+.05*r) = 63.87/76.80/76.21%; Deal F1 = 34.04/40.49/40.16%. Fixed curvature improves acceptance recognition, not overall agreement; smooth adds no improvement here.
- In-sample best agreement gamma=-.30 still trails always-No-Deal (88.16% versus 88.72%); 257/291 shows have tied best gammas. This does not identify stable individual risk preferences.
- History split: 203/88 shows, 652 test decisions/69 Deals. A/B/C balanced accuracy 57.71/56.68/58.13%, AUC .85366/.86236/.86270; C-A balanced-accuracy interval [-2.86,+3.10] percentage points includes zero.
- Complete-case associations use 1845 decisions/291 shows: previous-EV-change OR per +10pp = 1.09057 (B), 1.09499 (C); binary prior-loss OR .60051. These are conditional observational associations, not identified loss chasing.
- Matching reproduced 414 pairs: Deal 13.285% after loss versus 12.560% otherwise; difference +0.7246pp, interval [-5.2256,+6.7991]pp. Current-state conditioning/rematching limitations remain as documented in the paper.
- Paper preview rebuilt successfully with make preview: nine pages. Existing source says official shared-template integration remains pending; literature assertions were not independently reverified in this code audit.
- Confirmed holdout preprocessing dependence: evaluate_smooth_round_gamma.py:34-35 normalizes before the show split. Changing only held-out rounds changed training scale 1 -> .375 and selected parameters (-.3,.6) -> (0,.6) in a synthetic probe. Current baseline train/test both span rounds 1-9, so this probe does not establish a changed published result.
- Confirmed numerical bug: risk_strategy.py:24-33 returns CE=81920 for board [1,3], gamma=0, offset=1e20 (expected 2); finite board [1e308,1e308]/offset=1e308 returns 0 after overflow/NaN. Baseline offset=1000 reproduced; no baseline discrepancy was found.
- Confirmed input gaps: analyze_previous_outcomes.py:55 silently drops missing-decision/ratio rows without exclusions; a three-row probe returned two. analyze_matched_outcomes.py:38-42 retains ratio=-.2 but log-transforms its clipped value to zero, rather than rejecting it.
- Controlled score probe: evaluate_smooth_round_gamma.py:79 uses default relative isclose tolerance despite atol=1e-12; it can prefer score .500000 to true maximum .500004. The current baseline selected score equals the actual grid maximum.
- CLI defaults disagree: evaluate_risk writes outputs/risk_baseline, analyze_risk_patterns reads outputs/risk_gamma_grid by default; explicit paths were used in this audit. The patterns CLI also reports four files although it writes three.
- Logical limits: observed-show thirds use final observed show length, mechanically placing every acceptance late (paper appropriately excludes causal/stage interpretation); the gamma optimum reaches the tested boundary; history and matching lack direct unit tests; extension settings/split IDs/environment are not fully saved with each original run.
- Reproduction settings: seed=42; baseline reps=2000/min_group_n=20/tol=1e-6; risk gammas -0.30:.05:.30/offset=1000; smooth test=.3/slope step=.05; history test=.3/reps=500; matching caliper=.75/reps=1000.
- Scripts, settings, package versions, logic_probe_results.json, evidence_comparison.json, notebook logs and fresh output tables are saved under /var/folders/qk/144sdvsn0_x6g116r1gkqq4m0000gn/T/caasl-review-20261215-xklc6ycc. Scratch artifacts are temporary; substantive findings are recorded here. No commits or pushes.
- Bug-fix follow-up: fixed #1 by fitting round normalization on training shows; #2 by offset-relative log1p/expm1 arithmetic, a scaled gamma-zero mean and explicit invalid-result errors; #4 by rtol=0 in both model/show tie comparisons. No history, matching, CLI or paper changes.
- Added four regression-test functions (12 cases): all 12 failed before fixes; all 25 focused risk/pattern/smooth tests now pass with -W error. Full suite: 644 passed in 9.34s; git diff --check passed.
- Reran the unchanged baseline risk/smooth/pattern configurations: 27768 risk-grid rows, zero changed decisions; seven summary/grid/selection CSVs match exactly. Maximum CE rounding difference is 2.77e-10; paper evidence files remain untouched. Comparisons saved under the audit directory's fixes_1_2_4/comparison.json.
- Follow-up verification: temporarily reverted normalization, CE and each rtol fix independently, restoring each file afterward. Their regression cases failed individually: 1 normalization, 9 CE (including offsets 1e20/prizes 1e308), 1 smooth tie and 1 show tie; both tie probes compare .5 with .500004. Mutation logs: /tmp/caasl-followup-20261216/mutation_results.json and adjacent logs. These supersede the earlier aggregate-only failure check.
- CE edge tests cover gamma=.999999/1.000001 against 70-digit Decimal reference values, negative gamma, all-zero and identical boards, prize bounds within tolerance, and NaN/infinite offers raising ValueError. Held-out rounds explicitly extrapolate training scale below zero/above one; only target gamma is clipped to the grid. No additional CE production change was needed.
- Before changing history/matching, five characterization tests passed, pinning current streak/share timing, nonnegative resets, skipped NaN history, missing-row removal, negative-ratio clipping and matching invariants. Original test snapshots remain in /tmp/caasl-followup-20261216/characterization_previous.py and characterization_matched.py; silent-removal/clipping assertions were then replaced by rejection/exclusion tests.
- Fixed #3 at the two reviewed input boundaries: history now raises column/count ValueError for invalid or missing decision/offer-ratio data instead of silently removing rows; missing normalized_luck stays undefined and does not count toward history. Matching rejects invalid decision/ratio/EV data without clipping, returns excluded rows with explicit reasons, and writes exclusions.csv. Missing first-round history, later missing history and undefined board variability have separate reasons; multiple reasons are preserved.
- Matching now excludes same-show candidates before greedy sorting. Tests check different shows, no decision reuse, same round, inclusive caliper, out-of-caliper rejection and an alternative cross-show candidate. History tests preserve the existing current-change-inclusive streak/share semantics and show resets; the potentially misleading prior_ names/timing remain deferred rather than silently changing the estimand.
- Fixed #5: analyze_risk_patterns now reads the evaluate_risk default outputs/risk_baseline/risk_decisions.csv and reports three CSV files. A tiny-data CLI test runs both defaults together and checks the written count. This supersedes the pending CLI/input/candidate-filter items in the earlier follow-up.
- Reproduction: baseline features from the audit run above; matching seed=42/caliper=.75/reps=1000 and history seed=42/test=.3/reps=500. Matching remains 1845 eligible decisions/414 pairs, with 291 explicit missing_first_round_history exclusions. All 414 pair rows, the summary row and three balance rows match the previous run exactly; paper/evidence/matched_summary.csv and matching_balance.csv also match exactly, so no paper evidence or numbers were changed. The old rejection guard released both slots, and the baseline has one decision per show/round; moving this filter does not change this baseline count.
- All seven rerun history CSVs (686 rows total) match the previous run exactly. Comparison evidence: /tmp/caasl-followup-20261216/comparison.json. Focused suite: 110 passed with -W error; full suite: 729 passed in 9.71s, versus 644 before this follow-up (85 added cases). git diff --check passed. Reviewed HEAD remains 3a610672; changes are unstaged, with no commit or push.
- Pre-commit pair-identity check: compared loss_show_id, nonloss_show_id, round and distance for all 414 pairs against the saved pre-fix baseline run, in original row order; zero differences, including after a fresh rerun. The exact interval remains [-5.225636523266022,+6.799052252198805] percentage points (rounded [-5.23,+6.80]); the three-row balance table and summary match committed paper evidence exactly. Pair-level evidence is in the prior scratch run, not a committed paper/evidence/matched_pairs.csv. Check report: /tmp/caasl-followup-20261216/precommit_pair_check.json.
- Baseline negative-ratio audit: zero negative offer_ev_ratio values among 2136 input rows and zero ratio-related exclusions. The exclusion report still has 291 rows, all missing_first_round_history; do not describe total exclusions as zero. Validation/clipping fixes therefore did not alter this baseline sample or the paper's numbers.
- Replaced the mocked-loader CLI check with an end-to-end test: two real Python subprocesses, synthetic audited input on disk and no optional path overrides. evaluate_risk still requires its explicit --run-dir input; analyze_risk_patterns runs with no arguments. The test parses the printed file count and compares it with the three CSVs written; child processes also treat warnings as errors.
- Fresh-state reproduction: created a new sparse Git checkout at 3a610672, verified an initially empty git status, then applied the pending source/test changes without committing. Ran the baseline and all five extensions from fresh raw data with the previously recorded settings; all 11 saved paper tables (146 rows) match at rtol=atol=1e-9, maximum numeric difference 2.2737367544323206e-13. make preview rebuilt nine pages successfully in the scratch checkout. Artifacts and logs: /tmp/caasl-followup-20261216/fresh; checkout provenance: /tmp/caasl-followup-20261216/fresh_state.json.
- Full warnings-as-errors verification: all 729 tests passed in the working checkout (9.84s before replacing the CLI test) and again with the final subprocess test in the fresh checkout (9.08s); no marker exclusions. git status, including ignored outputs/coverage/paper paths, found no generated outputs, coverage files or LaTeX artifacts in the working checkout. Only intended source/tests/progress changes remain; index empty, no commit or push. Full extension settings/split IDs/software manifests and risk-offset sensitivity at 100/10000 remain open for a separate scope, as do paper edits.
- Targeted metadata follow-up (item 3): used the clean UmdTask672 worktree at e9d7a433; the original feature checkout and its local edits remain untouched. Reused evaluate_humans audit helpers for the five extension pipelines only: evaluate_risk, analyze_risk_patterns, evaluate_smooth_round_gamma, analyze_previous_outcomes and analyze_matched_outcomes. Added optional strict JSON config loading with CLI overrides, replayable resolved config.json, sample_ids.csv (train/test, full sample or eligibility labels), and manifest.json with input/config SHA256, seed/settings, Git state and Python/package versions. No prediction, scoring, matching or bootstrap calculation changed; the smooth split was extracted unchanged so metadata records the same shows.
- Metadata validation: 16 targeted parameterized cases cover all five pipelines' config replay and identical numeric CSV outputs, disjoint split IDs, artifact/hash/software records, unknown keys, invalid types/choices, empty gamma grids and nonfinite config values. Updated the existing patterns file-count assertion for the added sample_ids.csv. Full before/after runs at seed=42, offset=1000, gamma=-.30:.05:.30, smooth test=.3/slope step=.05, history test=.3/reps=500 and matching caliper=.75/reps=1000 produced 19 exactly identical parsed CSV tables. Baseline input: /private/tmp/caasl-followup-20261216/fresh/runs/20261216T220849875238Z-a80bd9f7; features SHA256 4ecc4039ac741c26351c6921b0289d69119290609e5841a2c0226a7fa15c6ff3. Scripts, configs, complete run metadata, logs and numeric_comparison.json: /tmp/caasl-offset-metadata-20261216. Reproduce with each pipeline's --config <saved config.json> --output-dir <new directory>.
- Validation command: original project .venv/bin/python -m pytest tests -q --confcutdir=. -W error from the UmdTask672 project worktree: 745 passed in 40.14s (729 before, 16 added), no marker exclusions. The --confcutdir option avoids unrelated parent-repository conftest requirements. git diff --check passed. screenshot: to add.

- Offset sensitivity follow-up (item 2): ran offsets 100/1000/10000 across the unchanged 13-value gamma grid (-.30:.05:.30), with seed=42, train/test=.7/.3 and slopes=-.60:.05:.60. All offsets use exactly the same 204 training/87 held-out shows (657 test decisions/66 Deals). New paper/evidence/risk_offset_sensitivity.csv contains nine model/offset rows with selected intercept/slope, held-out balanced accuracy, Deal F1 and confusion counts; paper/evidence/manifest.json records common settings, input hashes, environment and output locations. Each underlying risk/smooth output directory also has config/manifest/sample IDs. Existing paper evidence tables remain unchanged.
- Fixed gamma selected by training balanced accuracy is .30 at every offset (upper edge). Held-out balanced accuracy / Deal F1 percentages: EV 63.87/34.04 throughout; fixed 78.47/39.71, 76.80/40.49, 71.01/40.91; round-dependent 77.55/39.55, 76.21/40.16, 71.01/40.91 at offsets 100/1000/10000 respectively. Round rules select (a,b)=(.05,.45),(.25,.05),(.30,0). Thus the two investigated claims hold for the stated balanced-accuracy selection; neither held-out metric improves through round dependence. This does not identify individual preferences or prove round dependence is never useful. The edge statement is metric-specific: full-sample agreement selects -.30 at all offsets, but full-sample Deal F1 selects .25 at offset 100.
- Added the offset paragraph/table in the paper's existing risk-section formatting; corrected its methodology phrase to specify training-derived round normalization. make -C paper preview completed three LaTeX passes, producing ten pages with no final undefined references or overfull boxes. Preview and generated files were moved to /tmp/caasl-offset-metadata-20261216/paper-preview; the tracked PDF was restored byte-for-byte so only the scoped source/evidence changes remain. screenshot: to add. No research outcomes were frozen in tests.
- Both completed features remain as uncommitted working-tree changes on UmdTask672 in /private/tmp/caasl-umdtask-latest; the original feature checkout remains unchanged.

- Workspace-location correction: switched the original /Users/riyapuri/Documents/MSML610/gpsaggese.github.io workspace to UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal and transferred all 13 modified files from the temporary worktree, verifying every SHA256. The temporary worktree was detached to release the branch. The original six pre-existing test edits are preserved byte-for-byte in stash e885902952a0fce4d89f6873037cfb81bb52226b, independently checked against the backup at /tmp/caasl-chat-transfer-20261216. Untracked project documents/notebook work and the helpers_root worktree were retained. This supersedes the earlier statement that the original checkout remains on the feature branch; current code/test/paper edits are now visible in the original project directory. No commit or push.
- Original-workspace validation after transfer: .venv/bin/python -m pytest tests -q --confcutdir=. -W error completed with 745 passed in 49.47s; git diff --check passed.

Next:
- Review the separate code/test/progress changes before any commit; keep paper changes separate. Changes remain uncommitted. Squash-rebase remains deferred.
- Preserve the reproduced results and the paper's causal limitations; history naming/timing and other modeling changes outside this scope remain deferred.

## 2026-12-17 — Blog and research documentation
Date: 2026-12-17
Screenshots:
- screenshot: to add
  - Where: `draft.blog_deal_or_no_deal.md`.
  - What it does: summarizes the paper's findings with an EV example and an
    explained decision table.
Learned:
- Wrote "Deal or No Deal: What Shapes the Decision to Stop?" using the course
  template. Numerical claims trace to the paper and `paper/evidence/`; the text
  preserves monetary, risk-preference and causal limitations.
- Credited Riya Puri, Stuti Patel and Giacinto Paolo Saggese directly in metadata
  and a visible byline. The shared website author registry is unchanged.
  Website publication would require mapping names to registered identifiers.
- Formatted the Markdown with Prettier: prose-wrap always, print-width 80,
  tab-width 4. Replaced the code-styled evidence label with plain text.
  Verified unchanged rendered content and YAML across source formatting.
- Created `/tmp/caasl-blog-preview-20261217/blog.html` for browser review and
  video presentation; this temporary preview uses standalone styling.
- Linked the research Google Doc at the top of this log and in the current
  project documentation. Linking it does not imply that visual evidence has
  been uploaded.
- Condensed README.md, AGENTS.md, ARCHITECTURE.md, RESEARCH_APPROACH.md and
  RESEARCH_PLAN.md to remove obsolete status narratives and duplicate details.
  Retained setup, reproduction commands, methods, interpretation safeguards,
  working standards and evidence links. Pre-trim copies are available at
  `/tmp/caasl-doc-trim-20261217`.
- Compared the condensed documents against those copies, the paper, and earlier
  log entries. Restored the CARA design alternative, accepted-show and
  positive/relative-gap cautions, bootstrap multiplicities and paired draws,
  exploratory-sample safeguards, cohort weighting/overlap, and supporting-model
  reproduction instructions. The implemented risk analysis remains CRRA.
- Historical supporting results below retain the earlier README's evidence;
  these comparisons were not independently rerun during this documentation
  review. Settings: seed 42, banker split 174/58/59 train/validation/test shows,
  423 held-out offers, validation-MAE model selection. Random Forest test MAE
  1,547.04, RMSE 2,574.20 and R-squared 0.9299.

| Earlier lookahead result | Random Forest offers | Round EV-ratio offers |
| :--- | :--- | :--- |
| Representative states / shows | 423 / 59 | 423 / 59 |
| Deal recommendation rate | 8.0% | 8.7% |
| Agreement with observed choices | 86.8% | 87.0% |
| Agreement with EV rule | 98.3% | 99.1% |
| Uncertain decisions | 4.5% | 6.9% |
| Mean Monte Carlo standard error | 1,191.10 | 1,195.13 |
| Mean continuation value | 17,741.65 | 17,717.40 |
| Near-EV states / shows | 106 / 47 | 106 / 47 |
| Near-EV Deal recommendation rate | 27.4% | 30.2% |
| Near-EV agreement with EV rule | 94.3% | 95.3% |
| Near-EV uncertain decisions | 17.9% | 20.8% |

- The two offer models disagreed on 3 of 423 representative states. Lookahead
  settings: depth 3, branches 3, simulations 12, all held-out states
  (`--max-decisions 0`); near-EV diagnostics are separate and can overlap.
  These are approximate-policy comparisons, not demonstrated realized gains.
- Earlier dated entries retain experiment settings, exclusions, intermediate
  validation, fixes and evidence paths. Editorial changes remove conversational
  attribution without changing the recorded calculations or conclusions.
- Documentation checks: local links and whitespace pass. The most recent full
  suite completed with 745 passed in 44.42s; no calculation or test code changed.
- Pre-push audit: 745 tests passed in 43.96s; saved evidence-table hashes match.
  The paper manifest still records an earlier PDF hash and renamed manuscript
  paths. README configuration/help guidance overgeneralizes the extension CLI
  interfaces; paper build instructions need an explicit repository-root working
  directory. These findings need correction before final submission.
- Linked research documents and the blog remain untracked. Commit scope must
  include referenced documents or adjust their links; unrelated coursework,
  generated outputs, caches and submodule logs remain outside project delivery.
Next:
- Review the rendered blog, then commit the reviewed project files.
- Include the paper, Markdown blog and research Google Doc links in the final
  PR description; credit Stuti Patel, Riya Puri and Giacinto Paolo Saggese.
- Verify GitHub links after pushing. Show the paper and blog in the final video.
- Keep the blog in the project directory with `draft: true` while unpublished;
  the HTML preview is not the submission artifact.
