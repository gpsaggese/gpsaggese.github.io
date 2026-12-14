# Milestone 4: Generalization, Curriculum and Real Data

- This report covers how the trained policies hold up on 22 suites of graphs
  unlike their training graphs, the shortcut and confounder checks, the
  curriculum, and two real datasets. It reports stored results: nothing was
  retrained or re-evaluated for it
- Sources: `results/m4/confirmatory_report.json` (22 sealed suites `T_m4_*`
  of 200 graphs, each evaluated once), `results/m4/real_final.json` (the
  final real-data evaluation) and the files named below; the example
  notebook's Part 4 shows them
- The plan `configs/m4_plan.json` fixed the suites, arms, methods and seven
  criteria. It was committed on Oct 13, 7 hours before the first Milestone 4
  result files (the development results on the validation suites and the
  real-data calibration), and its criteria have not changed since. It was
  frozen with the code (`results/m4/FREEZE.json`) after those development
  results and before the sealed evaluation
- Its note says "Pre-registered": here that means committed and frozen in the
  team's working repository before the sealed results, not registered outside
  it. The freeze record names a commit of that working repository; the
  history of this repository does not contain it
- Arms: the Milestone 3 policy (5 seeds); a curriculum and a no-curriculum
  policy (3 seeds each, the same number of updates, with the Milestone 4 tool
  set, which adds `mutual_info`; the no-curriculum arm trains only on the
  curriculum's last stage); a policy trained on raw equal-variance data (3
  seeds). Methods: the prototype's rule, `scripted_plus`, PC, GES,
  DirectLiNGAM, sort-by-relatives, and FCI on the confounder suites
- A score is 0 for the identifiable target and -1 for the empty graph
  ([`D1`](03-decisions.md#d1-score-against-the-graph-the-data-can-identify));
  intervals are 95% bootstrap intervals over graphs with the trained seeds held
  fixed, not adjusted for the number of suites

## The Seven Criteria of the Frozen Plan

- The outcome of each criterion fixed in `configs/m4_plan.json`, in either
  direction: what generalizes and the failure modes first, then the
  confounders and the curriculum

### What Generalizes (Criterion 2: Transfer)

- Measure: each suite's mean score minus the main suite's, per arm and method
  (`transfer` in the report)
- Size: 10, 12 and 15 variables cost the policies at most 0.03 (Milestone 3
  policy -0.019, +0.001, -0.026); GES gains slightly (+0.025 to +0.048)
- Generators: iSCM, per-node noise and scale-free graphs move the policies by
  at most 0.02, pgmpy costs 0.035-0.051, and the nonlinear family costs the
  most (-0.10 to -0.14); the toolbox is mostly linear
- Shapes: stars and `make_regression` graphs are easier for the policies
  (+0.24 to +0.28); chains cost them little (-0.01 to -0.05), but the
  prototype's rule gains +0.20 there and is above every policy (-0.193
  against -0.27 to -0.34)
- Against the others: the policies score above the rule on 17 of the 19
  scored suites (the no-curriculum arm on 18) and below GES on 15-16; the
  Milestone 3 policy is above GES only on nonlinear, chain and star graphs

### Failure Modes (Criteria 3, 4, 5 and 7)

- **Variance shortcut (3): not found.** The policy trained on raw
  equal-variance data, where the variance order is a valid signal, called
  `variance` in none of its raw-scale episodes; its DAG-SHD does not change
  from raw to rescaled data, and masking the tool changes nothing
- **Sort-by-relatives shortcut (4): not found.** On Gaussian edges the data
  cannot orient, the policies agree with sort-by-relatives 0.53 [0.49, 0.57],
  0.52 [0.48, 0.57] and 0.54 [0.49, 0.58] (Milestone 3, curriculum, no
  curriculum); every interval includes 0.5
  - On those edges (the ones both the policy and sort-by-relatives emit) each
    arm matches the true direction 0.61 [0.57, 0.65] of the time
    (`relatives` in the report). That is above chance, which is consistent
    with a regularity of the simulator but does not prove one; the criterion
    tests one shortcut, and what the policies use here is not identified. It
    is not the column order, which the generator permutes
- **Fixed tool order (5): not found.** A predictor that knows only the step
  index guesses 77-78% of the calls (the line is 90%), and 86-91% of the call
  sequences are distinct
  - The check pools each arm's seeds and looks at the kind of tool, not at
    the variables tested. A predictor that always names the most frequent
    tool scores that tool's share of the calls, and independence tests are
    80-82% of the policies' calls on the validation suites, so 77-78% is
    about what the tool mix alone gives. Values per seed cannot be recomputed
    from the stored report
- **Right answer from the wrong graph (7):** 24-26% of the policies'
  main-suite graphs predict held-out data almost as well as the true graph
  (`pred_frac` >= 0.95) with a DAG-SHD of 3 or more, against 9.5% for the rule
  and 64% for GES (whose undirected edges count as DAG mismatches); held-out
  prediction alone would not reveal these structural errors

### Confounders (Criterion 6)

- Observed confounder U: every policy and scripted rule tests T1 and T2 given
  U in every graph, and the policies rarely keep a T1-T2 edge (Milestone 3
  0.09, curriculum 0.01, no curriculum 0.00 of graphs)
- Hidden U (three variants), scored against the PAG with FCI as the
  reference; a DAG agent is never credited with a PAG it cannot express:
  - Every DAG agent keeps the confounded pair adjacent (0.95-1.00 of graphs)
    and, being a DAG, has to direct it, which the data do not support
  - FCI keeps the pair and never directs it, with adjacency precision
    0.79-0.94
  - PC and GES leave it undirected in most graphs of variants a and c
    (directed in 1-17%) and direct it in every graph of variant b

### Curriculum (Criterion 1)

- The four stages, from `curriculum_config()` in `tukey_sets.py`; every
  training phase goes through them in order and spends the last column's
  share of its updates on each (`_CURRICULUM_ENDS` in `tukey_train.py`)

| Stage | Variables | Edges per variable | Noise | Share of updates |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 4 or 5 | 1 | Exponential | 10% |
| 2 | 5 to 7 | 1 to 1.5 | Exponential or uniform | 15% |
| 3 (main task) | 6 to 8 | 1 to 1.5 | One type drawn per graph | 25% |
| 4 | 6 to 10 | 1 to 2 | Drawn per graph; 30% nonlinear | 50% |

- From stage to stage the graphs get larger and denser, and the noise gets
  more varied: one fixed type, then two, then a type drawn per graph
  (exponential, uniform or Gaussian), then nonlinear graphs too. The early
  stages also give more tool budget: the smallest budget a training graph can
  draw is the full one in stage 1, half of it in stage 2 and zero from stage
  3 on (`_CURRICULUM_MIN_BUDGET`)
- The no-curriculum policy gets the same number of updates, all on stage 4
  (presets `m4_bc_s4` and `m4_no_curriculum`). The noise level is not varied:
  the noise-level study ran locally and is not delivered
  ([`D10`](03-decisions.md#d10-what-milestone-4-delivers-and-what-it-leaves-out))
- Test: per suite, the per-graph difference of seed-averaged scores
  (curriculum minus no curriculum) at equal training updates; a suite counts
  for an arm only when its interval excludes 0
- Ahead on 9 of the 19 scored suites: main +0.024 [0.015, 0.032]; 10 and 12
  variables, iSCM, per-node noise, `make_regression`, scale-free and layered
  graphs +0.010 to +0.018; chains +0.065 [0.054, 0.077]
- Not distinguishable from 0 on 8: the curriculum's last stage, 15
  variables, pgmpy, stars, the three equal-variance suites and Gaussian
  standardized data
- Behind on 2: nonlinear -0.011 [-0.021, -0.001], and the observed
  confounder -0.163 [-0.191, -0.135], where the no-curriculum policy scores
  -0.002 and the curriculum policy -0.165
- The curriculum's third stage is the main task itself, so part of its
  main-suite gain may come from training on that distribution

## Real Data and the Two Reference Graphs

- Sachs against two published reconstructions, the gap to simulated graphs
  of the same size, and diabetes, which has no reference graph

### Sachs

- Data: Sachs et al. (2005), the anti-CD3/CD28 condition (853 cells, 11
  proteins and phospholipids), log after a floor at 1 (0.4% of the values
  are at the floor); each agent's graph on split 0 is compared with two
  published reconstructions
- The two references disagree: bnlearn's 17 arcs and the Zenodo record's 20
  directed edges (19 pairs, one of them a 2-cycle) share 15 adjacencies; 2 are
  only in bnlearn, 4 only in Zenodo, and one shared pair has opposite
  directions. Neither is a verified ground truth
- **Sachs cannot decide between the agents.** Every agent scores SHD 15 to 17
  against bnlearn's 17 arcs, and the empty graph scores 17. An undirected edge
  between a bnlearn pair is counted as one error, just like a reversed edge. PC
  leaves 3 edges undirected, while GES leaves 6 (`checks/real_data_trace.md`,
  note 1)
- Most agents find 6 edges, all in bnlearn's skeleton (precision 1.0) but
  only 6 of its 17 (recall 0.35, F1 0.52). Among these 12 agents, 10 orient 1
  of the 6 edges consistently with bnlearn, DirectLiNGAM orients none, and GES
  leaves all 6 undirected (note 2 of the trace). Over all agents and seeds the
  skeleton F1 is 0.45 to 0.58, and the held-out gains are 1.23-1.25 nats per
  sample

### The Sim-to-Real Gap

- An addendum to the plan, written before any result on these graphs: 200
  sealed simulated graphs of the Sachs data's size (11 variables, 17 edges,
  853 rows) went through the same pipeline (the same methods, the rule's
  number of calls as the policies' budget). Descriptive: no criterion
- On these graphs the same agents reach skeleton F1 0.71 to 0.87, against
  0.45 to 0.58 on Sachs; for every agent at most 2% of the simulated graphs
  score at or below its Sachs value
- The most accurate in simulation lose the most (GES 0.86 and DirectLiNGAM
  0.87 fall to 0.52), so on Sachs the agents end at similar sparse graphs;
  orientation accuracy falls from 0.62-0.81 to 0.00-0.29 (across the 16 agents
  excluding GES, which produces no directed edges on Sachs; note 3 of the
  trace)
- The Sachs ranges reported here cover all agents and seeds. By contrast, Cell
  4.7 of the example notebook averages each policy arm across its seeds,
  yielding skeleton F1 scores of 0.48 to 0.58 and orientation accuracy of 0.00
  to 0.25 (`checks/check_sachs.py`)

### Diabetes

- Diabetes (Efron et al. 2004, 442 patients, 11 variables) has no reference
  graph, so only label-free measures are reported: the held-out
  log-likelihood gain over 20 splits, and on split 0 the edges that domain
  knowledge rules out (`results/post_audit/diabetes_violations.json`)
- GES, DirectLiNGAM and sort-by-relatives fit held-out data better (3.9 nats
  per sample) than the policies (arm means 2.6-2.7) and the rule (2.8), with
  denser graphs on average across the 20 splits, with 23-32 edges compared with
  17-22 for the policy seeds and 20 for the rule; PC fits better too (3.0),
  with fewer edges (15); edge counts are recorded in `stability.mean_edges` in
  `results/m4/real_final.json` (note 4 of the trace)
- Rule violations: the policies break a rule 2-6 times, the prototype's rule
  4 times; DirectLiNGAM 11 times with 10 of its 31 edges (`y -> age` breaks
  two rules); PC's 3 are undirected edges (possible, not definite
  violations); GES has 4 definite and 1 possible

## What These Results Do Not Show

- **No decoder-only curriculum arm.** No arm trains only the decoder under the
  curriculum, so the curriculum's gain cannot be credited to better test
  choice; in Milestone 3 a decoder-only control recovered almost all of the
  policy's gain (finding 7 of [`07-progress.md`](07-progress.md))
- **Development-only observations** (validation suites): the trained policies
  (Milestone 3, curriculum, no curriculum) make 80-82% independence tests and
  18-20% regressions, and under 0.02% each of direction and mutual-information
  calls (`results/m4/tool_shares_dev.json`); on Gaussian edges the data cannot
  orient, their orientations match the true graph 0.58 of the time against
  the rule's 0.52, a difference not tested (the edge sets differ;
  `results/m4/reversible_orientation_dev.json`); the sealed figure, on the
  edges sort-by-relatives also emits, is under criterion 4
- **Budget deviation.** The frozen plan says every arm and method is
  evaluated at the matched budget; only the learned policies were. The rule
  and `scripted_plus` ran uncapped, and the classical methods have no tool
  budget. Main-suite mean calls: Milestone 3 policy 66.7, rule 72.5,
  `scripted_plus` 145.9, PC 150.0 tests (147.0 corrected). The curriculum
  test, the variance check and the tool-order check compare or describe
  capped policies only. The other criteria set the policies next to the rule
  or to methods without a tool budget, so those comparisons are not at equal
  budgets (`results/post_audit/m4_budget_deviation.json`)
- **Withdrawn after the audit.** PC's and GES's diagnostics on the sealed
  suites were computed from one arbitrary DAG extension of their PDAG.
  Orientation accuracy is withdrawn for both on every sealed suite, and PC's
  skeleton F1 on the 15 suites where some output had no extension; GES's
  skeleton F1 stands. Scores and structural distances are unaffected
  (`results/post_audit/m4_conf_pdag_withdrawn.json`), and no notebook cell
  shows a withdrawn value. The diabetes counts above are the corrected ones,
  and PC's test counts are 3 lower than stored
  (`results/post_audit/pc_ci_counts.json`)
- **Scope.** The intervals leave out retraining variation and are not adjusted
  for the 19 suites; Sachs is one condition of one dataset; missing values,
  drift and mixed types (spec Question 2) are not tested
- **Not delivered.** The noise-level study and the messy-data extra `PR_X2`
  (see [`04-plan.md`](04-plan.md))

## How to Re-check

- Tests: `test_tukey_m4.py` (35), `test_tukey_eval_m4.py` (8) and
  `test_tukey_real_data.py` (9) run with the others (`./run_tests.sh`)
- Notebooks: the example notebook's Part 4 reads the stored files; the API
  notebook's Part 5 runs live (Cell 5.3 plays the Milestone 3 checkpoint)
- Commands: the README lists which `tukey_eval_m4.py` commands run from a
  clean clone and which need the training runs, and how to start a short
  curriculum training
- Not re-checkable from this repository:
  - The intervals: the report stores the finished intervals, not the
    per-graph records behind them
  - The sealed runs: of the 44 inputs the freeze record names, the plan, the
    matched budgets and the four Sachs files are here; the 23 manifests, the
    14 policies and `results/m4/real_calibration.json` (the source of the
    calibrated choice in `real_final.json`) are not
  - Three files the post-audit records name: `tukey_post_audit.py`,
    `results/post_audit/m4_dev_pdag.json` and `results/m4/dev_report.json`
  - `real_final.json` predates two keys that `reference_agreement()` now
    returns (`n_shared`, `orientation_coverage`); the function is otherwise
    unchanged
