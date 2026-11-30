# Milestone 4 Handoff: Cheap Surrogate and Feedback Loop

Prepared 2026-11-29, updated 2026-11-30, for whoever builds Milestone 4 (a person or an agent).
Read this file first, then `docs/milestone3.md`. Everything here is in the
repository; nothing needs a private machine.

## 1. What Milestone 4 Must Deliver

From issue [#677](https://github.com/gpsaggese/gpsaggese.github.io/issues/677)
and [`04-plan.md`](04-plan.md#milestone-4-cheap-surrogate-and-feedback-loop):

1. **Surrogate**: a cheap predictor of the repair gain `G` (the proposal's
   `Delta_k`, with the sign flipped) from trace features available before
   each decision, validated against the expensive estimate on held-out tasks
2. **Feedback loop**: change the agent scaffold to prevent the top failure
   modes found in Milestone 3, and measure the success-rate change on unseen
   tasks
3. Result: a low-cost attribution tool and a measured improvement from acting
   on it

Scope, as agreed on the issue: show feasibility, not a large-scale
experiment. Project target date: 2026-12-01 (end of semester 2026-12-21).

## 2. Where Things Stand

| Milestone | Status | Where |
| :-------- | :----- | :---- |
| M1 Checkpoint and Resume | Done, PR #917 merged 2026-11-14 | `docs/milestone1.md`, `caaf_*.py` |
| M2 Blame Profiles | Done, PR #977 merged 2026-11-22 | `docs/milestone2.md`, `milestone2/` |
| M3 Taxonomy and Transfer | Done; the M3-only PR is not opened yet | `docs/milestone3.md`, `milestone3/` |
| M4 | Not started | this file |

- Branch: `UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_M3_chess`
  on the fork `linuteresa/gpsaggese.github.io`. Commit message style: a summary
  line ending in `(gpsaggese/umd_classes#677)`, then a body; no AI signature
- Research doc ("Project status - CAAF"):
  https://docs.google.com/document/d/1U7ZVjkG01Ba_PxDo_10wlvjIRB2eZwoguw2bH2Qn4as/edit,
  one document tab per milestone
- Start M4 in a new folder, `milestone4/`, the way M3 lives in `milestone3/`,
  reading M2 and M3 outputs without changing them

## 3. Key Results M4 Builds On

- Task: King and Rook vs. King, Haiku 5.5 (adaptive thinking, default effort)
  as White, Syzygy tablebase as referee and as Black's defender (`D1`-`D4`)
- Repair gain `G = P(win | re-decide) - P(win | keep original reply)`,
  30 continuations per arm per decision
- 48 decisions from 7 failed runs, 4 starting positions. Three replies are
  harmful after Holm correction, all in `krk-m4-1`: trial 0 step 3 (+67 pp),
  trial 0 step 5 (+37) and trial 1 step 1 (+37). They replicate on fresh
  continuations in M3 (+63, +53, +33). The other 45 are unresolved; most late
  decisions are 0/30 in both arms
- Failure modes (M3 taxonomy, two reviews), the targets for scaffold fixes:

  | Label | Decisions / 48 | Runs / 7 |
  | :---- | -------------: | -------: |
  | False claim about attacks or Black's legal replies | 8-10 | 7 |
  | Clock-aware win lost without losing the rook (fifty-move rule) | 5 | 5 |
  | Board revisited while spending clock | 4 | 3 |
  | Actual rook loss | 2 | 2 |

  The largest measured effect (Ke2, +67 pp) is a false claim that Black has
  only one reply
- Transfer: Haiku 4.5 is at the floor (1 win in 478), so not measurable.
  Haiku 5.5 at effort high (479 continuations): the ranking of decisions
  transfers (Spearman 0.77 with medium effort), the sizes do not. Ke2 drops to
  +27 pp because high effort usually recovers from it; the other two blamed
  decisions rise to +83 pp. So `G` depends on the policy that continues the
  game: a surrogate trained on medium-effort labels predicts medium-effort
  blame, and a scaffold change that makes the agent stronger can change which
  decisions matter

## 4. Data Ready for the Surrogate

All in `milestone2/experiments/m2_direct_v2/` (frozen; read only):

| File | Content |
| :--- | :------ |
| `m4_predecision_features.csv` | 48 rows, 28 numeric features computed only from the saved pre-decision board and conversation |
| `m4_primary_labels.csv` | 48 rows: keep and re-decide wins, `repair_gain`, Newcombe interval, Holm p |
| `m4_dataset_schema.json` | Feature allowlist, metadata columns, join key `decision_id`, timing and split rules |
| `decision_diagnostics_NOT_FEATURES.csv`, `m4_input_timing_audit_NOT_FEATURES.json` | Oracle values and audits; never use as inputs |
| `stability_profiles.csv` | Independent repeat labels for `krk-m3-1` and `krk-m6-1` trial 0 |

Extra labels from M3 (fresh, independent of M2), useful as a second label set
or for checking label noise:

- `milestone3/experiments/m3_confirm_v1/report.json`: Haiku 5.5, 13 decisions
  (all of `krk-m4-1` plus the 8 transfer decisions), 30 per arm
- `milestone3/experiments/m3_effort_confirm_v1/report.json`: Haiku 5.5 at
  effort high, 8 decisions, 30 per arm (a different policy's labels: use them
  to test whether a surrogate's ranking holds across settings, not as extra
  rows of the same target)
- Taxonomy labels per decision: `milestone3/experiments/m3_offline_v1/taxonomy.json`
  and `milestone3/review/REVIEW_AGREEMENT.md`

Rules for this data (from the schema; do not relax them):

- Split by whole starting position (`task_id`), never by row: all trials and
  decisions of a position stay on one side. With 4 positions, use
  leave-one-position-out
- No future information as a feature: no tablebase value, no outcome, nothing
  from the `NOT_FEATURES` files
- Known limit: the two first decisions of `krk-m4-1` have identical
  pre-decision features but gains of -0.33 and +0.37, because the label belongs
  to the recorded reply. A state-only model can only learn an average. To
  predict a specific reply's effect, add features computed after the reply is
  generated and before it is executed (for example the move type, whether the
  reply makes a claim about Black's replies, whether that claim is true), and
  declare that feature point in the manifest
- 48 rows from 4 positions is very small. Report the surrogate as a
  feasibility check (rank correlation with `G`, and whether it ranks the 3
  resolved decisions near the top), with leave-one-position-out uncertainty;
  do not claim generalization

## 5. Recommended Plan

### Step 1: Surrogate, no API calls ($0)

1. Create `milestone4/` with its own `tests/` and a `pytest.ini` like
   `milestone3/pytest.ini`; reuse `milestone3/.venv` or make one the same way
2. Load features and labels by `decision_id`; fit simple models (a regularized
   linear model and a shallow tree), plus baselines: predict 0, predict the
   mean, and "earliest decisions matter most" (`step_before`)
3. Evaluate leave-one-position-out: Spearman between predicted and measured
   `G`, mean absolute error, and the rank of the three resolved decisions.
   Use the M3 fresh labels as a check that the target itself is stable
4. Add the reply-time features above (post-generation, pre-execution) as a
   second, declared model and compare
5. Write the result as "a cheap screen that says where to spend continuations",
   not as a replacement for the estimate

### Step 2: Scaffold change and A/B test (paid, needs approval)

1. Pick one or two fixes aimed at the top modes, for example:
   - A board command that lists Black's legal replies to a candidate move
     (`play replies <move>`), so claims about Black's replies can be checked
     before moving (targets the most common mode and the +67 pp error)
   - A clearer clock line in `play show` (moves left before the fifty-move
     rule, and that only mate resets it), targeting clock-aware losses
2. Freeze a manifest before any outcome (copy the structure of
   `milestone3/experiments/m3_effort_confirm_v1/experiment_manifest.json`):
   unseen start positions from `caaf_chess.start_positions` with a new seed,
   the same positions in both arms (baseline scaffold vs changed scaffold), the
   number of games, the metric (win rate), Fisher test with a Newcombe interval
   for the difference, stopping rules and a dollar cap
3. Size: whole games cost about $0.005-0.02 with Haiku 5.5. For example, 60
   positions x 2 arms x 2 games is 240 games, roughly $2-5. Re-estimate from a
   10-game pilot first
4. Run a zero-call preflight, ask Linu for a yes to the dollar cap, record it in
   the manifest, then run
5. Optional: re-measure `G` at the resolved decisions under the new scaffold to
   show the blamed step stopped mattering

### Step 3: Write-up and PR

- `docs/milestone4.md` in the same shape as `docs/milestone3.md`; a history
  row in `docs/07-progress.md`; a decision in `docs/03-decisions.md` for any
  design choice; a Milestone 4 section in the research doc
- One PR for M4 only

## 6. How to Run Things

```bash
cd milestone3
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r ../milestone2/requirements-analysis.lock
.venv/bin/python -m pytest tests/              # 59 tests, no API calls
```

- The API key is in `milestone2/.env`. Never print or read its value; load it
  into the environment only for a paid run:
  `set -a; source ../milestone2/.env; set +a`
- Paid runs go through `milestone3/scripts/run_m3_pilot.py --live --stage
  <stage>`, which refuses to run unless the manifest's
  `authorization.authorized_usd` is set, reserves each request's maximum cost
  in a SQLite ledger, verifies the response model, stops on the first transport
  failure and never retries. Resume skips recorded jobs. A Milestone 4 runner
  should reuse this (`m3_runtime/budget.py`, `transport.py`, `policies.py`)
  rather than call the API directly
- Commit gates, before every commit, from the repository root:
  `PYTHONPATH=helpers_root python3 helpers_root/dev_scripts_helpers/git/git_hooks/pre-commit.py`
  (gitleaks is not installed locally, so that one check fails; the others must
  pass). Files over 512 KB must not be committed; M3 gzips them
  (`gzip -n -9`) and gitignores the raw copy

## 7. Rules That Must Not Change

- No paid call without Linu's yes to a specific dollar cap for that stage,
  recorded in the stage manifest. An earlier stage's unused allowance never
  carries over
- Freeze the design (selection, arms, sample sizes, metric, multiplicity,
  stopping rules, cap) in a manifest before any outcome. Any change after a
  run starts goes under `mid_run_amendments`, saying whether outcomes had been
  looked at
- On a transport failure: stop, record, do not retry that job; jobs that never
  dispatched stay pending
- A floor (0 wins in both arms) or ceiling is "uninformative", not "no effect".
  Significance in one condition and not the other is not evidence of a
  difference; only an interval for the difference that excludes 0 is
- Stores and ledgers stay out of git (`D7`); frozen M2 and M3 outputs are never
  edited
- No commits without Linu's permission; no AI signature in commit messages

## 8. Pitfalls Already Hit (save yourself the time)

- `milestone3/inputs` is a symlink to `milestone2/inputs`; writing there
  changes Milestone 2's frozen inputs
- `tests/test_m3_offline.py` rewrites
  `milestone3/experiments/m3_offline_v1/model_policies.json`; restore it with
  `git checkout --` after running the tests
- The runner keys policies by `target_policy` (for example
  `anthropic/claude-haiku-5-5@effort=high`), separately from the API model.
  Adding a policy changes the registry recorded in each ledger, so an older
  stage's ledger then refuses to resume (finished stages are unaffected)
- litellm runs with `drop_params=False`, so an unsupported parameter fails
  client-side instead of being dropped silently; Haiku 4.5 rejects
  `inference_geo`; Haiku 5.5 takes effort as `output_config={"effort": ...}`
- Long outputs: at effort high, replies reached 32,000 tokens; 64,000-token
  policies need the 900 s request timeout (180 s timed out)
- Provider outages came as several simultaneous `InternalServerError`s, twice;
  each retained the failed requests' maximum cost in the ledger
- The Docker image is not needed; a Python 3.12 virtualenv is enough

## 9. Open Items Left From Milestone 3

- The M3-only PR from the branch above
- Sokoban (`D8`, `milestone3/sokoban/`): built and tested, not wired into the
  agent and not run. If M4 should cover a second family, this is the start:
  make the agent and `fork_transfer` take an environment class instead of
  creating `ChessEnv`, write a Sokoban prompt and config, run a $1-2 pilot
