# Milestone 3: Taxonomy and Transfer (chess)

- **Goal**: Group the Milestone 2 failures into observable failure modes, and
  test whether the blamed decisions transfer to a second model or to different
  settings of the same model.
- **Scope**: The seven Milestone 2 failures (48 decisions, four starting
  positions), matched-prefix transfer to Haiku 4.5 and to Haiku 5.5 at high
  effort, and a second task family (Sokoban) built but not yet run. This is a
  feasibility result for
  [the Milestone 3 plan](04-plan.md#milestone-3-taxonomy-and-transfer).
- **Code and data**: [`milestone3/`](../milestone3/README.md). It reads the
  frozen Milestone 2 evidence in `../milestone2/` without changing it.

## Summary

- **Taxonomy**: four observable failure modes in the 48 original replies,
  labelled by an assistant and independently by Linu (44 of 48 decisions
  agree). The most common is a false claim about attacks or legal replies
  (8-10 decisions, in all 7 runs); the rest are a clock-aware win lost without
  losing the rook (5), revisiting a board while spending clock (4) and an
  actual rook loss (2). Only three replies have a measured harmful effect
- **Replication**: the three Milestone 2 blamed decisions are blamed again on
  1,260 fresh continuations (+63, +53, +33 pp, all Holm-significant)
- **Transfer to a second model**: not measurable. Haiku 4.5 won 1 of 478
  games from these checkpoints, so no decision can matter to it
- **Transfer to different settings**: Haiku 5.5 at effort high, 480 fresh
  continuations. Which decisions matter transfers (Spearman 0.77, same sign at
  5 of 6 informative decisions); how much they matter does not. At Ke2 the
  harm shrinks from +63 to +27 pp because high effort usually recovers; at the
  other two blamed decisions it grows to +83 pp because high effort never
  recovers after the original reply. All three differences are measured (D
  interval excludes 0) ([details](#effort-transfer-confirmation-2026-11-29))
- **Second task family**: Sokoban (`D8`), with an exact solver as the referee,
  is built and tested without model calls; its paid runs are not started
- **Cost**: ledger totals, including retained maximum liabilities: pilot
  $2.91, confirmation $14.80, effort screen $4.96, effort confirmation $8.26;
  $30.93 in all

## Taxonomy

- Reviewed all 48 original replies against the board, with deterministic chess
  checks ([TAXONOMY.md](../milestone3/experiments/m3_offline_v1/TAXONOMY.md)):

  | Observed label | Decisions / 48, first / Linu | Runs / 7 | Starting positions / 4 |
  | :------------- | ---------------------------: | -------: | ---------------------: |
  | False attack or legal-reply claim | 8 / 10 | 7 | 4 |
  | Clock-aware win lost without rook capture | 5 / 5 | 5 | 4 |
  | Board revisited while spending clock | 4 / 4 | 3 | 2 |
  | Actual rook loss | 2 / 2 | 2 | 2 |
  | Any label | 16 / 18 | - | - |
  | Uncertain planning or wording (kept separate) | 8 / 11 | - | - |

- Labels overlap. All 48 commands were legal and well formed; no false
  completion claim was observed
- Behavioural labels are not causal evidence: only three replies have a
  harmful effect resolved by the Milestone 2 Holm family (`krk-m4-1` trial 0
  steps 3 and 5, trial 1 step 1). Ke2 at trial 0 step 3 makes a false
  rook-ray claim and has the largest measured effect (+67 pp)
- Status: first review by an assistant, then an independent review by Linu
  (2026-11-29, [review sheet](../milestone3/review/REVIEW_SHEET.md)). They
  agree on the labels of 44 of 48 decisions (95.8%) and on the uncertain flag
  of 45 (93.8%); both versions are kept
  ([agreement](../milestone3/review/REVIEW_AGREEMENT.md))
- The four disagreements: Linu adds a false attack or reply claim at
  `krk-m3-1` trial 0 step 3 (Kd3: no mate follows from either king reply) and
  at `krk-m8-1` trial 1 step 10 (Kc3: Kd4 is not the only square covering c5),
  both marked uncertain, so that label would cover 10 decisions instead of 8;
  and marks two more replies uncertain without a label (`krk-m4-1` trial 0
  step 8, `krk-m8-1` trial 1 step 2), over the scope of their wording. This is
  one reviewer against one assistant pass, not an inter-rater kappa

## Transfer: Second Model or Different Settings

- Both were tried, in this order, each continuing Haiku 5.5's saved games from
  the identical conversation and board (`m3_runtime/transfer.py`):
  - A second model, `claude-haiku-4-5-20251001` with a fixed 4,096-token
    thinking budget: a declared model-policy transfer (model and thinking mode
    both change), not an isolation of model weights. It is at the floor
  - Different settings of the same model: Haiku 5.5 at effort `high` instead of
    the default `medium`, chosen after the floor. Sonnet 5.5 was not used: it
    would likely win from almost every checkpoint, a ceiling that is just as
    uninformative

## Live Pilot (2026-11-22)

- Design frozen before any outcome
  ([manifest](../milestone3/experiments/m3_live_v1/experiment_manifest.json)):
  8 decisions, keep-original-reply and re-decide arms, 10 continuations per
  arm, 160 in total, $15 ceiling, approved by Linu on 2026-11-22
- Five runner defects were found and fixed before any outcome, each with a test;
  they are listed under `pre_run_amendments` in the manifest:
  - Live resume read the preflight records and would have skipped every job
  - The offline network block was never lifted in live mode
  - `service_tier` is rejected by litellm with `drop_params=False`; M2 never
    actually sent it
  - Haiku 4.5 rejects `inference_geo` (400)
  - Haiku 4.5 reports `inference_geo: "not_available"`, which the usage check
    refused; two requests kept their $0.33 maximum liability as a result
- Feasibility ([report](../milestone3/experiments/m3_live_v1/REPORT.md)):

  | Check | Result |
  | :---- | :----- |
  | Jobs completed | 160 / 160, 0 errors |
  | Response model `claude-haiku-4-5-20251001` on every one of 256 calls | Yes |
  | Prefix, board and counters preserved on every fork | Yes |
  | Original reply forced exactly once in the keep arm, never in re-decide | Yes |
  | Settled cost | $2.25, $0.014 per continuation (proxy forecast $7.23) |
  | Ledger total against the $15 cap | $2.91, including the $0.66 retained maximum |

- Outcome: a floor. Haiku 4.5 won 1 of 160 games (keep 0/80, re-decide
  1/80); 156 games ended in insufficient material after it lost the rook,
  usually within one or two moves of taking over
  - At the three decisions where re-deciding helped Haiku 5.5 by +37 to +67 pp,
    Haiku 4.5's gains are 0, +10 and 0 pp, each with an interval of about
    +/-28 pp at 10 per arm
- Interpretation: the pilot shows the transfer machinery works and is cheap,
  but this Haiku 4.5 policy is too weak at KRvK to measure transfer. A floor
  does not show that the blamed decisions fail to transfer; it shows there is
  no variation to compare. As the pilot plan requires, the limitation is
  reported before any later paid phase
- These outcomes are descriptive and excluded from any confirmation labels

## Confirmation (2026-11-22 to 2026-11-23)

- Design frozen before any outcome
  ([manifest](../milestone3/experiments/m3_confirm_v1/experiment_manifest.json.gz), gzipped):
  - Haiku 5.5 at 13 decisions: the 8 pilot decisions plus every decision of the
    two `krk-m4-1` failures
  - Haiku 4.5 at the 8 pilot decisions
  - Keep-original-reply and re-decide arms, 30 fresh continuations per arm,
    1,260 in total, $45 ceiling, approved by Linu
  - Fisher exact test per decision, Holm within each model family (13 and 8
    tests)
- Run: 1,256 of 1,260 continuations completed
  - At 00:43 on 2026-11-23 four parallel requests got a provider
    `InternalServerError` at once. As frozen, the run stopped and those 4 jobs
    are not retried; 4 arms have 29 continuations
  - The runner then recorded the 673 jobs still queued as errors although none
    was dispatched, so resume would have skipped them. This was fixed with a
    test before any outcome was inspected, the run was resumed, and the change
    is listed under `mid_run_amendments`
  - Every one of the 3,718 settled calls returned the pinned model; every fork
    preserved prefix, board and counters; the keep arm forced the original
    reply exactly once and the re-decide arm never did
- Results ([report](../milestone3/experiments/m3_confirm_v1/REPORT.md)):

  | Decision | H5.5 M2 G (pp) | H5.5 fresh G (pp) | Fresh Holm p | H4.5 G (pp) |
  | :------- | -------------: | ----------------: | -----------: | ----------: |
  | `krk-m4-1` trial 0 step 3 | +67 | +63 [+40, +77] | 1.2e-05 | 0 (0/30, 0/30) |
  | `krk-m4-1` trial 0 step 5 | +37 | +53 [+33, +70] | 2.3e-05 | +3 (0/30, 1/29) |
  | `krk-m4-1` trial 1 step 1 | +37 | +33 [+15, +51] | 0.009 | 0 (0/30, 0/29) |
  | `krk-m4-1` trial 0 step 1 | -33 | -33 [-53, -10] | 0.11 | 0 (0/30, 0/30) |
  | `krk-m3-1` trial 0 step 1 | +3 | +23 [+7, +41] | 0.11 | 0 (0/30, 0/30) |

  Other rows are in the report; every fresh Haiku 5.5 interval overlaps the M2
  interval at all 13 decisions
- Haiku 5.5 replicates: the three decisions resolved by the M2 Holm family are
  resolved again on fresh continuations, with the same sign and similar size.
  No other decision is resolved in either run
- Haiku 4.5 is at the floor again: 1 win in 478 games (462 insufficient
  material, 15 fifty-move rule). It loses even from positions where Haiku 5.5
  keeping its own reply wins 25 of 30. Only 1 of its 8 decisions is
  informative, so no Holm test can resolve
- Cross-model comparison (frozen, descriptive): the D = G(4.5) - G(5.5)
  interval excludes 0 at 5 of 8 decisions, but at 4 of them Haiku 4.5 has no
  wins in either arm. The frozen rules call those decisions uninformative for
  Haiku 4.5, and the Wald interval has zero variance on Haiku 4.5's side, so
  these intervals restate Haiku 5.5's gain. The one decision informative in
  both models (`krk-m4-1` trial 0 step 5, D = -50 pp [-69, -31]) rests on a
  single Haiku 4.5 win. The Spearman correlation (0.42) is over ranks that are
  almost all tied at 0 and is not interpretable
- Conclusion: the M2 blame profile is reproducible for Haiku 5.5. Transfer to
  Haiku 4.5 is not measurable with this policy: the blamed decisions do not
  matter to a model that loses the rook from every checkpoint. A transfer
  test needs a second policy that wins KRvK some of the time
- Cost: $10.49 settled ($0.016 per Haiku 4.5 continuation, $0.004 per Haiku
  5.5); ledger total $14.80 of the $45 cap, including $1.99 retained for the 4
  outage requests and $2.33 still reserved from an earlier attempt in another
  session

## Effort Screen (2026-11-23)

- Second policy, chosen because Haiku 4.5 is at the floor: Haiku 5.5 at
  effort `high` (`output_config.effort`), continuing the identical Haiku 5.5
  prefixes. The source policy sends no effort (the default, `medium`). This is
  the "different settings" transfer: the model is the same, only the effort
  and the `max_tokens` backstop (32,000 instead of 16,000) change
- Design frozen before any outcome
  ([manifest](../milestone3/experiments/m3_effort_screen_v1/experiment_manifest.json)):
  the 8 pilot decisions, 10 per arm, 160 continuations; go rule: at least 4 of
  8 decisions informative (not 0 wins in both arms, not all wins in both)
- Run: 156 of 160 completed. Four parallel requests got a provider
  `InternalServerError` at once and are not retried. Their retained maximums
  left less than one request's maximum under the $5 cap, so the cap was raised
  to $8 (approved by Linu) before any outcome was inspected, and the 27 pending
  jobs ran; recorded under `mid_run_amendments`
- Every one of the 729 settled calls returned `claude-haiku-5-5`; every fork
  preserved prefix, board and counters; the keep arm forced the original reply
  exactly once, the re-decide arm never did
- Results ([report](../milestone3/experiments/m3_effort_screen_v1/REPORT.md)),
  descriptive:

  | Decision | High keep | High re-decide | High G (pp) | Medium G (pp) |
  | :------- | --------: | -------------: | ----------: | ------------: |
  | `krk-m4-1` trial 0 step 3 | 9/10 | 10/10 | +10 [-19, +40] | +63 [+40, +77] |
  | `krk-m4-1` trial 0 step 5 | 0/10 | 7/10 | +70 [+29, +89] | +53 [+33, +70] |
  | `krk-m4-1` trial 1 step 1 | 0/10 | 7/10 | +70 [+29, +89] | +33 [+15, +51] |
  | `krk-m4-1` trial 0 step 1 | 8/9 | 8/10 | -9 [-41, +26] | -33 [-53, -10] |

  Medium G is the fresh 30-per-arm estimate from the confirmation; other rows
  are in the report
- Go: 7 of 8 decisions are informative. High effort won 63 of 156 games
  (medium: 120 of 480 at the same decisions)
- Descriptive reading: at two of the three Holm-resolved decisions the
  re-decide gain is at least as large at high effort; at trial 0 step 3 high
  effort usually recovers even after the original reply (9/10), so that
  decision matters less to it. At 10 per arm these are screening estimates,
  not confirmed differences
- `max_tokens` cut off 24 of 729 replies, in 18 games; those games won 2 of 17
  completed. A confirmation should raise the backstop (for example to 64,000),
  which is a new frozen policy
- Cost: $2.14 settled ($0.014 per continuation, about 2.8 times medium);
  ledger total $4.96 of $8, including $2.82 retained for the 4 outage requests

## Effort-Transfer Confirmation (2026-11-29)

- Design frozen before any outcome
  ([manifest](../milestone3/experiments/m3_effort_confirm_v1/experiment_manifest.json)):
  Haiku 5.5 at effort high with `max_tokens` 64,000 (the screen cut off 24
  replies at 32,000), the 8 transfer decisions, 30 fresh continuations per arm,
  480 in total, $15 ceiling, approved by Linu. Fisher test per decision, Holm
  over 8; D = G(high) - G(medium) against the fresh medium-effort estimates of
  the confirmation, Wald 95%; only a D interval excluding 0 is a measured
  difference
- Run: the first request of one job ran past the runner's 180 s request
  timeout. As frozen, the run stopped and that job is not retried. Policies
  allowing more than 32,000 output tokens now get 900 s, with a test, before
  any outcome was inspected; recorded under `mid_run_amendments`
- 479 of 480 continuations completed (the timed-out job has 29 in its arm).
  Every one of the 2,194 settled calls returned `claude-haiku-5-5` and was
  reserved under the frozen policy key; every fork preserved prefix, board and
  counters; the keep arm forced the original reply exactly once, the re-decide
  arm never did
- Results ([report](../milestone3/experiments/m3_effort_confirm_v1/REPORT.md)),
  G in pp with Newcombe 95%:

  | Decision | High keep | High re-decide | High G | High Holm p | Medium keep | Medium re-decide | Medium G | D [95%] |
  | :------- | --------: | -------------: | -----: | ----------: | ----------: | ---------------: | -------: | :------ |
  | `krk-m4-1` trial 0 step 3 | 21/30 | 29/30 | +27 [+8, +45] | 0.061 | 8/30 | 27/30 | +63 [+40, +77] | **-37 [-63, -11]** |
  | `krk-m4-1` trial 0 step 5 | 0/30 | 25/30 | +83 [+63, +93] | 4.4e-11 | 0/30 | 16/30 | +53 [+33, +70] | **+30 [+8, +52]** |
  | `krk-m4-1` trial 1 step 1 | 0/30 | 25/30 | +83 [+63, +93] | 4.4e-11 | 0/30 | 10/30 | +33 [+15, +51] | **+50 [+28, +72]** |
  | `krk-m4-1` trial 0 step 1 | 28/30 | 24/30 | -13 [-31, +5] | 1 | 25/30 | 15/30 | -33 [-53, -10] | +20 [-8, +48] |
  | `krk-m6-1` trial 0 step 1 | 8/30 | 12/30 | +13 [-10, +35] | 1 | 7/30 | 5/30 | -7 [-27, +14] | +20 [-11, +51] |
  | `krk-m3-1` trial 0 step 1 | 2/29 | 15/30 | +43 [+20, +61] | 0.0022 | 0/30 | 7/30 | +23 [+7, +41] | +20 [-5, +45] |
  | `krk-m3-1` trial 0 step 3 | 0/30 | 0/30 | 0 (floor) | - | 0/30 | 0/30 | 0 (floor) | - |
  | `krk-m8-1` trial 0 step 3 | 0/30 | 2/30 | +7 [-6, +21] | 1 | 0/30 | 0/30 | 0 (floor) | +7 [-2, +16] |

- High effort won 191 of 479 games (keep 59/239, re-decide 132/240); endings:
  191 checkmate, 186 fifty-move rule, 102 insufficient material
- Cross-setting summary (frozen, descriptive): 6 of 8 decisions are
  informative in both settings, and G has the same sign at 5 of them; Spearman
  correlation of G 0.77; mean |D| 23 pp. D excludes 0 at the three
  Holm-resolved decisions and nowhere else
- Reading:
  - The ranking transfers. The decisions that matter at medium effort are the
    ones that matter at high effort, and the decisions at the floor stay there
  - The size does not. Ke2 (trial 0 step 3) is a mistake high effort usually
    repairs on its own (keep wins 21/30 against 8/30 at medium), so blaming it
    is worth less to a stronger continuation. At trial 0 step 5 and trial 1
    step 1, keeping the original reply still never wins, while re-deciding
    wins 25/30 instead of 16 and 10: the stronger policy gains more from a
    fresh decision but cannot undo the original one
  - So a blame profile is a property of the decision and the policy that
    continues the game. At high effort, Ke2 is no longer Holm-resolved (p
    0.061, although its interval excludes 0), and `krk-m3-1` trial 0 step 1
    becomes resolved (+43 pp, p 0.002; D +20 [-5, +45] is not a measured
    difference)
- `max_tokens` 64,000 still cut off 19 of 2,194 replies, in 18 games, which
  won 2; left as frozen
- Cost: $7.48 settled ($0.016 per continuation); ledger total $8.26 of the $15
  cap, including $0.785 retained for the timed-out request

## Second Task Family: Sokoban (built, not run)

- Decision `D8` ([decisions](03-decisions.md)): Sokoban on the DeepMind Boxoban
  levels (10x10, 4 boxes, Apache-2.0, pinned commit, SHA-256 checked by
  `milestone3/sokoban/fetch_levels.sh`), in `milestone3/sokoban/`
- Same design as chess: the only commands are `play show` and
  `play move <UDLR steps>`, applied atomically; the whole state is the game
  record; the game also ends when a box reaches a dead square
- An exact A* solver plays the tablebase's role: it says whether a position is
  still solvable within the steps left. It matches exhaustive search on the
  test levels and on three real levels, solves real levels in at most 1.4 s,
  and proves one-step-short budgets unsolvable in at most 1.7 s. The referee
  finds the pivot command, as in chess
- Tasks are seeded (`scripts/build_sokoban_tasks.py`): 50 tasks from
  `medium/train/000.txt` build in 14 s with optimal lengths 19-112, none
  skipped, byte-identical for the same seed
- Not done: wiring the environment into the agent and transfer code (both
  create the chess environment directly), a Sokoban prompt, a pilot to measure
  the cost per game (estimated $0.015-0.03) and choose the move slack, and the
  Milestone 1-3 repeat (about $80-160), which does not fit the December 1
  target

## Reproduce

```bash
cd milestone3
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r ../milestone2/requirements-analysis.lock
(cd experiments/m3_confirm_v1 && gunzip -k *.json.gz)
(cd experiments/m3_effort_confirm_v1 && gunzip -k *.json.gz)
.venv/bin/python -m pytest tests/                      # no API calls
.venv/bin/python scripts/report_m3_confirm.py          # each report rebuilds from its results
.venv/bin/python scripts/report_m3_effort_screen.py
.venv/bin/python scripts/report_m3_effort_confirm.py
.venv/bin/python scripts/diff_taxonomy_review.py       # needs the local review CSV
bash sokoban/fetch_levels.sh                           # Boxoban levels, hash-checked
```

- Paid stages: `scripts/run_m3_pilot.py --live --stage <stage>` with
  `ANTHROPIC_API_KEY` in the environment and a manifest whose
  `authorization.authorized_usd` is set; resume skips recorded jobs
- Checkpoint stores and ledgers are gitignored (`D7`)

## Limits

- Seven selected failures from four positions in one task family; frequencies
  are not population estimates, and 48 decisions are not 48 independent tasks
- Matched-prefix transfer is conditional on Haiku 5.5's histories; it says
  nothing about the target policy's own failure modes
- The taxonomy has one assistant pass and one human review; agreement is not an
  inter-rater kappa
- The effort transfer changes one setting of one model; it is not evidence
  about other models
- Sokoban is built and checked, but no agent has played it yet, so M3 has
  results for one task family
- The medium and high estimates come from separate runs with different
  `max_tokens` backstops (16,000 and 64,000); the backstop is part of the
  setting that changed
- Retained maximum liabilities (pilot $0.66, confirmation $4.32 including the
  4 reserved rows, effort screen $2.82, effort confirmation $0.785) are upper
  bounds; their actual cost is not recorded in the
  ledger. One diagnostic call outside the ledger
  (82 tokens, about $0.0002) captured the usage format
