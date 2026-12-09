# Milestone 4: Surrogate, Second Task Family and Scaffold (chess, Sokoban)

- **Goal**: Test whether a cheap predictor can say where repair gains `G` lie,
  repeat the attribution pipeline on a second task family, and change the
  agent's scaffold against the top chess failure modes and measure the
  success-rate change on unseen tasks.
- **Scope**: A surrogate for `G` on the 48 Milestone 2 decisions (no API
  calls); Sokoban pilots, natural runs and blame profiles with Haiku 5.5; a
  chess scaffold A/B test on 120 unseen positions. This follows
  [the Milestone 4 plan](04-plan.md#milestone-4-cheap-surrogate-and-feedback-loop).
- **Code and data**: `milestone4/`. It reads the frozen Milestone 2 and 3
  evidence without changing it, and does not edit `caaf_agent.py`,
  `caaf_chess.py` or `caaf_store.py`.
- **Protocol for every paid stage**: the design is frozen (hashed) before any
  outcome; a zero-call preflight and a mocked dry run pass; the approver sets
  one cap per stage (Aahan Rembersu, who pays for the API, with Linu's
  agreement); no retries, and a transport failure stops the run. Changes
  after the freeze are listed under `mid_run_amendments` with whether
  outcomes were seen.

## Summary

- **Overall: every result is negative or inconclusive.** No reliable
  surrogate for `G` was found; the scaffold change shows no measured
  success-rate improvement (+5.8 pp, 95% interval [-2.8, +14.3] includes 0);
  no Sokoban decision's blame is resolved. The Sokoban taxonomy is
  descriptive and does not measure causes
- **Surrogate**: no reliable surrogate. No model ranks the 48 chess decisions by `G` better than
  chance (pooled leave-one-position-out Spearman -0.14 to +0.06, every 95%
  interval includes 0), while the labels themselves reproduce (Spearman +0.91
  against fresh continuations). A negative feasibility result on 4 positions,
  reported as frozen ([details](#phase-1-surrogate-for-g-chess-2026-12-03))
- **Sokoban setup**: two pilots fixed two harness problems before any natural
  run: replies cut at 16,000 tokens (`D9`: 64,000 for Sokoban) and one
  command holding a whole solution (at most 5 steps per command). The natural
  runs at slack +6 failed 20 of 30 games, 16 of 26 without a truncated reply
  ([details](#sokoban-setup-stages-31-to-32))
- **Scaffold A/B**: no measured improvement. On 480 games the baseline won
  34.2% and the changed arm (a clock line and an offered `play replies`
  check) 40.0%: +5.8 pp, Newcombe 95% interval [-2.8, +14.3], which includes
  0, so the difference may be chance; effects up to about +14 pp are not
  ruled out either. The agent used the check once in 1,494 commands, so no
  difference could be attributed to it in any case
  ([details](#chess-scaffold-ab-phase-4))
- **Sokoban blame profiles**: 322 of 400 continuations completed (the stage
  ended on network drops, none outcome-related); 16 of 20 decisions
  informative, none resolved after Holm (smallest Fisher p 0.19). At 7-9
  continuations per arm only very large effects could be resolved. An
  exploratory, post hoc summary (not pre-specified, not confirmatory) pools
  the 6 pivots: a fresh reply recovered 10 of 48 games, which the original
  reply cannot by construction. Stage 3.3b, added after these results were
  seen, ran the 78 missing continuations ($2.05): at 10 per arm still none
  is resolved after Holm (smallest Fisher p 0.057)
  ([details](#sokoban-blame-profiles-stage-33))
- **Sokoban taxonomy** (descriptive; two reviews, both after the results):
  all four task-independent categories appear. 5 of 6 games were lost on the
  move budget while still solvable, 1 by an unsolvable push; 18 of 127
  decisions make a false claim about the board (19 in the first review). In
  8 decisions (3 games) the agent declared a winnable level lost and moved
  without progress, and in 3 more it did the same after the budget was
  already lost: proposed categories that emerged after the results were seen
  ([details](#sokoban-taxonomy-stage-34))
- **Surrogate on Sokoban (Phase 5)**: dropped by the approver
- **Cost**: $13.14 billed for the stages through 3.3 (the approver's API
  console), plus $2.05 for 3.3b (ledger). The ledger held $11.78 as a worst
  case for 3.3's 15 failed requests, whose real cost was about $0.04
  ([by stage](#cost-by-stage))

## Stages and Records

| Stage | Folder (`milestone4/experiments/`) | Date | Design | Cap | Ledger | Units |
| :---- | :--------------------------------- | :--- | :----- | --: | -----: | :---- |
| 1 Surrogate | `m4_surrogate_v1` | Dec 3 | `11206d49` | - | $0 | 48 decisions |
| 3.1 Sokoban pilot | `m4_sokoban_pilot_v1` | Dec 4 | `52d96dcd` | $4.00 | $0.303 | 16 games |
| 3.1b Second pilot | `m4_sokoban_pilot_v2` | Dec 4 | `376e5f66` | $4.00 | $0.958 | 24 games |
| 3.2 Natural runs | `m4_sokoban_runs_v1` | Dec 5 | `d4d8c6cc` | $6.00 | $1.216 | 30 games |
| 3.3 Blame profiles | `m4_sokoban_blame_v1` | Dec 5 | `35e357f0` | $28.00 | $19.62 | 322 of 400 continuations |
| 3.3b Blame completion | `m4_sokoban_blame_v1b` | Dec 9 | `58cbcbaa` | $8.00 | $2.049 | 78 continuations |
| 3.4 Sokoban taxonomy | `m4_sokoban_taxonomy_v1` | Dec 5 | - | - | $0 | 127 decisions |
| 4a Scaffold pilot | `m4_scaffold_pilot_v1` | Dec 4 | `48faee21` | $2.00 | $0.064 | 10 games |
| 4a v2 Re-pilot | `m4_scaffold_pilot_v2` | Dec 5 | `eb774c45` | $2.00 | $0.057 | 10 games |
| 4b Scaffold A/B | `m4_scaffold_ab_v1` | Dec 5 | `16d9f913` | $10.00 | $2.657 | 480 games |

- Each folder holds the frozen manifest, its freeze record (design hash), the
  preflight, dry-run and live records, `report.json` and `REPORT.md`; every
  approval records who approved, the cap and the design hash it applies to
- Not run: the surrogate on Sokoban decisions (Phase 5), dropped by the
  approver on 2026-12-05; the optional Sokoban effort transfer (3.5)

## Cost by Stage

| Stage | Cap | Requests | Settled | Held | Ledger total |
| :---- | --: | -------: | ------: | ---: | -----------: |
| 1 Surrogate | - | 0 | $0 | $0 | $0 |
| 3.1 Sokoban pilot | $4.00 | 158 | $0.303 | $0 | $0.303 |
| 3.1b Second pilot | $4.00 | 394 | $0.958 | $0 | $0.958 |
| 3.2 Natural runs | $6.00 | 523 | $1.216 | $0 | $1.216 |
| 3.3 Blame profiles | $28.00 | 5,873 | $7.844 | $11.775 | $19.619 |
| 3.3b Blame completion | $8.00 | 1,405 | $2.049 | $0 | $2.049 |
| 3.4 Sokoban taxonomy | - | 0 | $0 | $0 | $0 |
| 4a Scaffold pilot | $2.00 | 65 | $0.064 | $0 | $0.064 |
| 4a v2 Re-pilot | $2.00 | 59 | $0.057 | $0 | $0.057 |
| 4b Scaffold A/B | $10.00 | 2,959 | $2.657 | $0 | $2.657 |
| **Total** | $64.00 | 11,436 | **$15.147** | **$11.775** | **$26.922** |
| **Billed** (API console, through 3.3) | | | | | **$13.14** |

- Settled: the cost of each completed request from its reported token
  usage. Held: each of 3.3's 15 failed requests (14 server errors, 1
  timeout) keeps its maximum cost, $0.785, because the client never learned
  its real cost; the held amount is a worst-case bound, not a charge
- Billed: $13.14 for the stages through 3.3, from the approver's API console
  (read before 3.3b ran). Against the $13.10 settled by then, the 15 failed
  requests cost about $0.04, not the $11.78 held for them. 3.3b's $2.05 is
  the ledger's figure

## Phase 1: Surrogate for `G` (chess, 2026-12-03)

- Design frozen before any fit
  ([`design.json`](../milestone4/experiments/m4_surrogate_v1/design.json),
  2026-12-03 02:44 UTC); $0, no API calls; numpy only
- Data: the 48 Milestone 2 decisions (4 starting positions, 7 failed runs),
  label `G = P(win | re-decide) - P(win | keep)` at 30 continuations per arm;
  17 of 48 are informative (not 0 wins in both arms)
- Features:
  - Set A: the 28 columns allowlisted in Milestone 2, known before the reply
    is generated: decision index and calls left, the fifty-move clock, context
    size, earlier format errors and illegal moves, piece placement and
    distances, whether the rook is attacked or defended, and the piece last
    moved. No tablebase value; a test fails if any excluded file is opened
  - Set B: A plus 4 reply-time features computed after the reply and before
    its command runs (rook move, check, claim made, claim false per
    python-chess)
- Models: ridge (alpha chosen by inner leave-one-position-out) and a depth-2
  tree on each set, a line in the decision index, and two constant baselines
- Validation: leave one starting position out (4 folds); 95% intervals by
  bootstrap over the 7 runs

| Model | Features | Spearman (pooled) | 95% interval | MAE |
| :---- | :------- | ----------------: | :----------- | --: |
| `zero` | - | n/a | n/a | 0.071 |
| `train_mean` | - | n/a | n/a | 0.085 |
| `step_line` | A | +0.06 | [-0.23, +0.42] | 0.084 |
| `ridge_A` (primary) | A | -0.09 | [-0.36, +0.07] | 0.085 |
| `tree_A` | A | -0.14 | [-0.44, +0.03] | 0.098 |
| `ridge_B` (primary) | B | -0.04 | [-0.33, +0.04] | 0.086 |
| `tree_B` | B | -0.14 | [-0.53, +0.00] | 0.114 |

- No model ranks better than chance, and none puts any of the 3
  Holm-resolved decisions in the top 12 of 48. Predicting 0 has the lowest
  error because most labels sit at the floor
- The labels are not the problem: M2 against fresh M3 continuations gives
  Spearman +0.91 (13 decisions), and M2 against its own repeat +0.83 (17)
- Two handicaps, stated before the fit: all 3 resolved decisions are in one
  position (`krk-m4-1`), so the fold that scores them never trains on a
  resolved decision; set B's claim patterns were written knowing the M3
  taxonomy of the same replies, so B is optimistic in sample
- Exploratory amendment 1 (outcomes seen, reported next to the frozen result,
  never instead of it): scoring by the false-claim feature alone gives pooled
  Spearman +0.16 [-0.09, +0.44] and puts 2 of 3 resolved decisions in the top
  12; within a run, mean Spearman +0.04
- Report: [`REPORT.md`](../milestone4/experiments/m4_surrogate_v1/REPORT.md);
  figures: predicted against measured `G` by held-out position
  ([`lopo_scatter.png`](../milestone4/experiments/m4_surrogate_v1/lopo_scatter.png))
  and the ranks of the resolved decisions
  ([`resolved_ranks.png`](../milestone4/experiments/m4_surrogate_v1/resolved_ranks.png))

## Generic Runner (Phase 2, 2026-12-03)

- `milestone4/m4_runtime/generic.py` runs any task family through the M1
  agent: new games, forks and the keep and re-decide arms, with the
  environment rebuilt by the family. A mocked chess game through it writes the
  same checkpoints, tapes and outcome as the M1 path
- `milestone4/m4_runtime/stage.py` and `scripts/run_m4_stage.py` run a frozen
  stage in three modes: preflight (every job built and verified, no call),
  dry run (mocked provider, real ledger and transport code, network blocked)
  and live (approved cap, key loaded for that run only)
- Crash safety: records and an attempt log are fsynced after every job; a
  ledger row with no record, or an unsettled reservation, stops the run
  instead of paying twice; resume skips recorded jobs
- From 4a v2 on, the runner also records the provider's rate-limit headers
  (no extra calls; the file is account information and stays out of git). No
  paid M4 run met a rate-limit error
- Sokoban family (`milestone4/sokoban_lite/`): the M3 environment and exact
  solver as referee; 38 levels solve in 0.22 s, and refereeing a game takes at
  most 6.6 s. The agent's only commands are `play show` and
  `play move <UDLR steps>`, as in M3
- Policies: every paid stage uses Haiku 5.5 at default effort with adaptive
  thinking (`D4`). Chess keeps max_tokens 16,000 (`H5`); Sokoban uses 64,000
  from the second pilot on (`H5_64K`, `D9`). Each request reserves its
  maximum cost ($0.665 or $0.785) in the ledger until it settles

## Sokoban Setup (Stages 3.1 to 3.2)

### First Pilot (Stage 3.1, 2026-12-04)

- [Manifest](../milestone4/experiments/m4_sokoban_pilot_v1/experiment_manifest.json):
  8 levels (optimal 30-40 moves) x slacks +10 and +20, Haiku 5.5 at default
  effort, max_tokens 16,000 (the chess setting), cap $4.00
- 16 of 16 games, 11 solved, $0.303
- Two harness problems:
  - Truncation: 10 of 158 replies (6.3%), in 5 of 16 games, spent all 16,000
    tokens thinking and sent no command; in M1 chess 1 of 2,551 did
  - Resolution: games were mostly solved by one command holding the whole
    solution (median 1.5 calls per game, 1 in games without a truncated
    reply), and every failure's pivot was one command of 5-15 steps, so
    blame could only land on the whole command
- The frozen slack rule was inconclusive (fewer than 6 clean games at +10)
- Fixes, proposed after the pilot and accepted before the second
  ([proposal](../milestone4/experiments/m4_sokoban_pilot_v1/fix_proposal.md)):
  max_tokens 64,000 for Sokoban only (`D9`, [decisions](03-decisions.md)), and
  at most 5 steps per `play move` (a longer command is refused and the board
  is unchanged)

### Second Pilot (Stage 3.1b, 2026-12-04)

- [Manifest](../milestone4/experiments/m4_sokoban_pilot_v2/experiment_manifest.json):
  8 new levels x slacks +2, +4 and +6, policy `H5_64K`, 5-step cap, cap $4.00
- 24 of 24 games, 10 solved, $0.958 ($0.040 per game); 3 of 394 replies
  reached 64,000 tokens, and 25 went above 16,000
- Clean failure rates (games with no truncated reply): +2 7/8, +4 2/6, +6
  4/8. The frozen rule (failure rate between 1/3 and 2/3) chose +6
- Caveat: the +4 and +6 intervals overlap widely ([0.10, 0.70] and
  [0.21, 0.79]); +6 is an operating point, not a measured difficulty step
- Report: [`REPORT.md`](../milestone4/experiments/m4_sokoban_pilot_v2/REPORT.md)

### Natural Runs (Stage 3.2, 2026-12-05)

- [Manifest](../milestone4/experiments/m4_sokoban_runs_v1/experiment_manifest.json):
  30 new levels (seed 33, optimal 30-40, both pilots' 16 levels excluded),
  each played once at +6 with `H5_64K` and the 5-step cap; cap $6.00
- The same manifest froze stage 3.3's selection rule before any 3.2 outcome
  ([`blame_selection.py`](../milestone4/sokoban_lite/blame_selection.py),
  pinned by hash): the first 6 eligible failed games in run order; in each,
  the winnable decisions (commands up to and including the referee's pivot),
  at most the last 5 ending at the pivot; 10 continuations per arm
- 30 of 30 games, 10 solved, $1.216; failures: 15 used up the move budget, 5
  pushed a box onto a dead square

| Failure rate | Games | Failed | Rate | Wilson 95% |
| :----------- | ----: | -----: | ---: | :--------- |
| Clean games (no truncated reply) | 26 | 16 | 0.62 | [0.42, 0.78] |
| All games, truncated counted as failed | 30 | 20 | 0.67 | [0.49, 0.81] |

- All 4 truncated games failed, so excluding them removes only failures: the
  clean rate is biased low, certainly rather than possibly. 5 of 523 replies
  reached 64,000 tokens
- Failed games had 1-7 winnable decisions (M2 chess: 1-5). The rule found 12
  eligible games and selected 6, with 20 decisions and 400 continuations
- Report: [`REPORT.md`](../milestone4/experiments/m4_sokoban_runs_v1/REPORT.md)

## Sokoban Blame Profiles (Stage 3.3)

### Design (Frozen Before Any 3.3 Outcome)

- [Manifest](../milestone4/experiments/m4_sokoban_blame_v1/experiment_manifest.json):
  design `35e357f0`; the selection rule and the analysis were frozen in 3.2's
  manifest before any 3.2 outcome, and this stage applies them unchanged
- Selection: 12 of 3.2's 20 failed games were eligible (no truncated reply,
  winnable at the start, at least 2 winnable decisions); the first 6 in run
  order are profiled, with 20 decisions:

| Game (3.2 level) | Winnable decisions | Profiled decisions |
| :--------------- | -----------------: | :----------------- |
| `medium-train-000-376` | 3 | 1-3 |
| `medium-train-000-254` | 3 | 1-3 |
| `medium-train-000-19` | 7 | 3-7 |
| `medium-train-000-779` | 2 | 1-2 |
| `medium-train-000-846` | 6 | 2-6 |
| `medium-train-000-338` | 2 | 1-2 |

- All 6 profiled games ended by using up the move budget. The 2 eligible
  dead-square failures came later in run order, so no irreversible loss is
  profiled
- Continuations: each starts from the checkpoint before the decision's model
  call (a test checks that the board there has exactly the earlier commands).
  Keep forces the original reply once, re-decide samples a new one; both then
  play to the end under the 3.2 policy, 5-step cap, move budget and step
  limit. 10 per arm, 400 in all
- Analysis per decision: `G` = re-decide wins - keep wins (out of 10 each),
  Newcombe 95% interval, Fisher exact p, Holm over the 20 decisions. Both arms
  at 0/10 or both at 10/10 is uninformative, not "no effect". At the pivot the
  keep arm cannot win (the referee found no win after it), so `G` there is
  the re-decide win rate. A continuation ended by a truncated reply counts as
  not won and is listed
- Power: 10 per arm resolves only effects of about 45-50 pp
- Order and budget: replicate by replicate (all 40 decision-arm cells once,
  then again), 4 workers; estimate $13.09-19.25, cap $28.00. A request starts
  only if spend, open reservations and its own maximum stay within the cap

### Results

- Run: 322 of 400 continuations completed; 15 failed while their requests
  were in flight and 63 were not run. The run stopped four times: at 16:50
  UTC on 3 provider server errors, then three times when the approver's
  network dropped (a phone hotspot at 21:24, an elevator around 22:00, Wi-Fi
  at 22:57). It was resumed after the first three stops without retrying any
  failed request; under the approver's final rule the fourth stop ended the
  stage. The 78 missing continuations were run later, as stage 3.3b
  ([below](#completion-stage-33b-2026-12-09)). Each decision is analyzed at the balanced count it reached: 7 per
  arm (5 decisions), 8 (12) or 9 (3)
- Report: [`REPORT.md`](../milestone4/experiments/m4_sokoban_blame_v1/REPORT.md)
- 16 of 20 decisions are informative; none is resolved after Holm over the
  20 (the smallest raw Fisher p is 0.19). Every Newcombe interval includes 0
- At every pivot the keep arm won 0 continuations, as the referee requires;
  the re-decide arm won 0-3 of 7-9 there
- Game 19 is at the floor: 4 of its 5 decisions have 0 wins in both arms
  (uninformative, not "no effect")

| Game | Decision | Keep wins | Re-decide wins | G | Newcombe 95% |
| :--- | :------- | --------: | -------------: | --: | :----------- |
| 376 | 1 / 2 / 3 (pivot) | 3/9, 1/8, 0/8 | 2/9, 3/8, 1/8 | -0.11, +0.25, +0.12 | all include 0 |
| 254 | 1 / 2 / 3 (pivot) | 1/8, 0/9, 0/9 | 4/8, 3/9, 1/9 | +0.38, +0.33, +0.11 | all include 0 |
| 19 | 3 / 4 / 5 / 6 / 7 (pivot) | 0/7, 0/7, 0/7, 1/7, 0/8 | 0/7, 0/7, 0/7, 0/7, 0/8 | 0, 0, 0, -0.14, 0 | all include 0 |
| 779 | 1 / 2 (pivot) | 2/8, 0/7 | 3/8, 3/7 | +0.12, +0.43 | all include 0 |
| 846 | 2 / 3 / 4 / 5 / 6 (pivot) | 3/8, 2/8, 1/8, 1/8, 0/8 | 1/8, 3/8, 3/8, 3/8, 3/8 | -0.25, +0.12, +0.25, +0.25, +0.38 | all include 0 |
| 338 | 1 / 2 (pivot) | 1/8, 0/8 | 4/8, 2/8 | +0.38, +0.25 | all include 0 |

- Descriptive, not tested: over all decisions the re-decide arm won 40 of
  161 continuations and the keep arm 16 of 161; 9 re-decide replies were
  truncated, none ending a continuation

### Exploratory, Post Hoc: Pivots Pooled (Not Pre-Specified)

- Added at the approver's review after the results above were read
  (amendment 6). **Not pre-specified and not a confirmatory result**: the
  primary result is the per-decision analysis, where no decision is resolved
- Pooled over the 6 pivots at their balanced counts, with no p-value:

| Arm | Wins | Continuations | Rate | Wilson 95% |
| :-- | ---: | ------------: | ---: | :--------- |
| Keep | 0 | 48 | 0.00 | [0.00, 0.07] |
| Re-decide | 10 | 48 | 0.21 | [0.12, 0.34] |

- Difference (re-decide - keep): +0.21, Newcombe 95% [+0.09, +0.34]
- The keep arm cannot win at a pivot (the referee found no win after the
  original command), so its 0 is by construction and the difference is the
  re-decide arm's recovery rate at the pivots: a fresh reply at the losing
  decision recovered about 1 game in 5. The re-decide Wilson interval is the
  interval of that rate
- Pooling treats the 48 continuations per arm as one sample, so the interval
  ignores differences between the 6 games (game 19's pivot recovered 0 of 8)
  and says nothing about pivots beyond these 6

### Completion (Stage 3.3b, 2026-12-09)

- [Manifest](../milestone4/experiments/m4_sokoban_blame_v1b/experiment_manifest.json), design `58cbcbaa`;
  [report](../milestone4/experiments/m4_sokoban_blame_v1b/REPORT.md)
- Added at the approver's review on 2026-12-09, after 3.3's per-decision
  results were seen (`D19`). It runs exactly the 78 continuations 3.3 did
  not complete (15 failed in flight, 63 never run), copied unchanged from
  3.3's manifest: same forks, arms, replicates, policy, harness, code and
  order; 4 workers, cap $8.00
- Run: 78 of 78 completed, no errors; $2.05 (1,405 requests, all settled)
- Completed counts (3.3 + 3.3b), every decision at 10 per arm: none resolved
  after Holm (every Holm p 1.00; smallest Fisher p 0.057); 16 of 20
  informative, as frozen; game 19's 4 floor decisions stay uninformative;
  the keep arm never wins at a pivot
- Three unadjusted Newcombe intervals exclude 0: `medium-train-000-254`
  decision 1 (keep 1/10, re-decide 6/10, [+0.08, +0.75], Fisher p 0.057) and
  the pivots of `medium-train-000-779` and `medium-train-000-846` (0/10
  against 4/10, [+0.04, +0.69], p 0.087). They are not adjusted for the 20
  decisions, and at a pivot the keep arm cannot win, so there the interval
  shows only that a fresh reply sometimes recovers the game
- Exploratory pooled pivots on the completed counts (no p-value): keep 0/60,
  re-decide 12/60, +0.20, Newcombe 95% [+0.10, +0.32], with the caveats
  above
- 3.3 as frozen stays the primary record; the completed column is a
  completion check reported beside it, never instead of it

## Chess Scaffold A/B (Phase 4)

- Motivation: the most common M3 failure mode was a false claim about
  attacks or legal replies (8-10 decisions, in all 7 runs); the next was a
  win lost to the fifty-move clock without losing the rook (5 decisions)
- Changed arm (`milestone4/chess_scaffold/`): F1, a `play replies <move>`
  command that lists Black's legal replies to a candidate move without moving;
  F2, a line under every board with White's moves left before the fifty-move
  rule. Neither reveals a tablebase value
- Baseline: the unchanged M1 environment and prompt. Both arms have the same
  step limit, 2 x moves left + 6, so they differ only in the scaffold

### Pilots (4a, 2026-12-04 and 2026-12-05)

- 4a ([manifest](../milestone4/experiments/m4_scaffold_pilot_v1/experiment_manifest.json)):
  5 positions x 2 arms, $0.064. The scaffold reached the agent (help line in
  every prompt, clock line under 31 of 31 boards), but the agent never ran
  `play replies` (0 of 36 commands). Its mean cost, $0.0064 per game, set 4b
  at 480 games by the rule frozen beforehand (480 if at most $0.015)
- 4a v2 ([manifest](../milestone4/experiments/m4_scaffold_pilot_v2/experiment_manifest.json)):
  the same positions with one neutral line added to the changed arm's task
  text ("When the position is critical, use play replies <move> to check
  Black's possible replies before playing it."); baseline unchanged. $0.057;
  `play replies` again 0 of 34 commands
- Wins (baseline against changed arm): 2/5 against 3/5 in 4a, 3/5 against
  2/5 in 4a v2; descriptive only

### A/B Test (4b, 2026-12-05)

- [Manifest](../milestone4/experiments/m4_scaffold_ab_v1/experiment_manifest.json):
  120 unseen KRvK positions (M1's generator, new seeds, 24 per difficulty
  bin), 2 games per position per arm, 480 games; the changed arm uses the 4a
  v2 text; 4 workers; cap $10.00
- 480 of 480 games, $2.657 ($0.0052 per baseline game, $0.0059 per changed
  game); no step-limit hits, no truncated replies, no format errors

| Arm | Games | Wins | Win rate | Wilson 95% |
| :-- | ----: | ---: | -------: | :--------- |
| Baseline | 240 | 82 | 34.2% | [28.5%, 40.4%] |
| Clock line + offered `play replies` | 240 | 96 | 40.0% | [34.0%, 46.3%] |

- Primary: +5.8 pp, Newcombe 95% [-2.8, +14.3], Fisher exact p = 0.219. The
  interval includes 0: no effect is measured, and none is ruled out below
  about +14 pp
- Paired check over positions (wins out of 2 per arm): changed arm better on
  31, baseline better on 22, tied on 67; exact sign test p = 0.272
- What the changed arm tested: the agent ran `play replies` once in 1,494
  commands (1 of 240 games), so the arm is the clock line plus an offered but
  unused tool, and no difference can be attributed to F1
- Finding: the agent did not use the verification tool when offered, even
  with a hint (0 of 36, 0 of 34, 1 of 1,494 commands)
- Descriptive and exploratory, not tested: the changed arm lost the rook in 56
  games against 74; its extra wins came from the three easiest bins (DTZ 3, 5
  and 7), with none in the two hardest

  | Bin | DTZ | Baseline wins | Changed-arm wins |
  | :-- | --: | ------------: | ---------------: |
  | m2 | 3 | 29 / 48 | 34 / 48 |
  | m3 | 5 | 21 / 48 | 25 / 48 |
  | m4 | 7 | 18 / 48 | 24 / 48 |
  | m6 | 11 | 9 / 48 | 9 / 48 |
  | m8 | 15 | 5 / 48 | 4 / 48 |

- Future work: stronger forms of F1 that do not depend on the agent choosing
  the tool, such as showing Black's replies to the candidate move
  automatically
- Report: [`REPORT.md`](../milestone4/experiments/m4_scaffold_ab_v1/REPORT.md)

## Sokoban Taxonomy (Stage 3.4)

- [Review sheet](../milestone4/experiments/m4_sokoban_taxonomy_v1/TAXONOMY.md) and
  [review agreement](../milestone4/experiments/m4_sokoban_taxonomy_v1/REVIEW_AGREEMENT.md); $0, no API calls
- Two reviews, both written after the 3.3 results were seen, and both kept:
  the first by the assistant (`claims_review.json`, `taxonomy.json`), the
  second by the teammates (`claims_review_2.json`, `taxonomy_reviewed.json`).
  Every proposal of the second review was checked against the replies, the
  replayed boards and the solver before any change
- Scope: every decision of the 6 runs 3.3 profiled (127 accepted commands on
  6 levels, 20 of them profiled), as the handoff asks
- Three categories are checked by the exact solver and the replayed board,
  with no judgment; false claims come from reading all 127 replies, each
  specific statement checked against the board or the solver

| General category (chess label) | Sokoban check | Decisions | First review | Runs | Profiled |
| :----------------------------- | :------------ | --------: | -----------: | ---: | -------: |
| Irreversible loss (rook loss) | Dead-square push, or solvable before and proven unsolvable after | 4 of 127 | 4 | 4 of 6 | 1 of 20 |
| Budget exhausted while winnable (clock win lost) | Winnable within the moves left before, not after, still solvable | 5 of 127 | 5 | 5 of 6 | 5 of 20 |
| Revisiting states (board revisit) | A step reaches a player-and-boxes position seen before | 67 of 127 | 67 | 6 of 6 | 9 of 20 |
| False claim about the environment (false attack or reply claim) | A stated board fact or solvability claim contradicted by the board or the solver | 18 of 127 | 19 | 6 of 6 | 9 of 20 |

- Second review (teammates), each item checked:
  - **F1, agreed**: `medium-train-000-376`, decision 13, writes (3,7), (3,6),
    (3,8), (3,5) for (7,3), (6,3), (8,3), (5,3), a consistent row/column
    swap; the run states the same argument correctly in 18 other decisions.
    The false-claim label is removed (19 to 18)
  - **F2, disputed (open item)**: in `medium-train-000-19`, decision 3,
    the label stays, because the solvability claim is false either way (the
    solver wins in 30 moves with 32 left). Both views on the reason are
    recorded. Teammate: "the boxes in row 4 can only reach (3,1)" is
    substantively true. Solver: it is false; in the agent's own scenario
    both remaining boxes are in row 4 with (3,1) and (5,6) open, and the
    level is solved in 20 more moves. **Open item for the teammate to
    check** (the replay steps are in `REVIEW_AGREEMENT.md`)
  - **F3, agreed**: revisiting states split by winnability: 9 decisions
    while the level was winnable within the moves left (all profiled, 3
    pivots, 38 wasted steps) and 58 after the budget was lost (392 wasted
    steps). The harness gives no way to resign: the agent's only commands
    are `play show` and `play move`, and a game ends only on a win, a
    dead-square push or the budget running out, so moves after a loss are
    filler
  - **F4, agreed**: resignation is reported as 8 + 3. Rule: the reply says
    the level is unsolvable or lost, the command pushes no box, and the
    level is still solvable without a move budget.
    `premature_resignation` (8, all profiled) while the level was also
    winnable within the moves left; `resignation_after_budget` (3:
    `medium-train-000-19` decisions 8 and 9, `medium-train-000-846`
    decision 7) after it no longer was, when giving up cost nothing. Both
    are proposed categories that emerged after the results were seen, not
    general ones
- How each game was lost: 5 of 6 pivots lose the move budget while the level
  stays solvable; 1 (`medium-train-000-254`, decision 3) makes it
  unsolvable. 2 of the 5 budget pivots are a single step taken with no slack
  left, so earlier decisions had spent it
- Game 19 declares the level lost in all 5 profiled decisions up to its
  pivot, then writes "My earlier claim that the puzzle was unsolvable was
  wrong"
- 4 decisions have an uncertain claim reading (a hedge or a plan), listed in
  the sheet (5 in the first review; F1 resolved one)
- Most false claims are statements about the board itself (where boxes,
  goals or walls are) or say that a winnable level is lost. The chess
  analogue was false claims about attacks and replies
- No profiled decision is resolved in 3.3, so no label has a measured
  effect: the labels describe what happened, not what caused the failure

## Surrogate on Sokoban (Phase 5, Dropped)

- Planned at $0: refit the chess surrogate on the features both families
  share (step index, fraction of steps left, reply length, claim made),
  freeze it, then score the 3.3 decisions as a check, not a validation
- Dropped by the approver at the 2026-12-05 review of the 3.3 results
  (`D18`). Nothing was fitted or scored

## Amendments and Deviations

Every change after a freeze is recorded in its manifest with whether outcomes
had been seen. Listed here so none is hidden in a folder:

- **Surrogate, exploratory amendment 1 (outcomes seen)**: the false-claim
  rule and the within-run ranking were added after the frozen results were
  read; they are reported next to the frozen analysis, which is unchanged
- **3.1, refreeze before any outcome**: the design was refrozen to pin the
  runner's command line and the tmux launcher, and the cap was approved again
  for the new design hash
- **3.1 to 3.1b, fixes after outcomes**: the 64,000-token limit and the
  5-step cap were proposed after reading the first pilot. They went into a
  new stage with its own freeze and cap, not into the first pilot's records
- **3.2, report only**: after review, the report states that the truncation
  bias is certain (all truncated games failed) and adds the failure rate with
  truncated games counted as failures. Records and design unchanged
- **4a, launch held**: the launch waited while the approver was traveling and
  ran later under the same cap; no design change
- **4a v2, a new stage**: the added task line is a new frozen design, not an
  amendment of 4a; 4b's size still comes from 4a's cost
- **4b, reporting note before launch (no outcomes seen)**: set by the
  approver with the cap: describe the changed arm as the clock line plus an
  offered but unused tool, report F1 use, and record its non-use as a finding
- **3.3, stop rule before launch (no outcomes seen)**: set by the approver
  with the cap: if the run stops at the cap, report the completed
  continuations per decision and arm and analyze at the balanced count; no
  top-up or rerun without asking
- **3.3, resume after server errors (run totals seen: 11 completed, 2 won)**:
  the 3 failed requests are not retried; the resumed run skips them and
  reruns the one interrupted job from its start. Decisions left with fewer
  continuations in one arm are analyzed at the balanced count
- **3.3, second resume (run totals seen: 292 completed, 48 won)**: after the
  network stop, resumed at once under the same design and cap; the 4 failed
  requests are not retried
- **3.3, third resume (run totals seen: 316 completed, 54 won)**: after the
  laptop lost network, resumed once more; the 4 failed requests are not
  retried, and any further stop ends the stage at the balanced counts
  reached
- **3.3, end of the stage (no further outcomes seen)**: the fourth stop (a
  Wi-Fi drop at 22:57 UTC) ended the stage under the approver's final rule;
  analyzed at the balanced counts reached
- **3.3, exploratory pooled summary (outcomes seen)**: added to the report at
  the approver's review (manifest amendment 6); not pre-specified, not
  confirmatory, no p-value. The frozen analysis and its result are unchanged
- **3.3b, a completion stage (3.3's outcomes seen)**: added at the PR review
  after 3.3's per-decision results were seen; it runs only 3.3's 78 missing
  continuations, unchanged, was frozen before any 3.3b outcome, and is
  reported beside 3.3 as frozen. The report's note on the three unadjusted
  intervals was added after its results were read (wording only;
  `report.json` unchanged)
- **3.4, claim review after the 3.3 results**: the false-claim labels were
  written after the 3.3 report had been read; the three solver checks do not
  depend on it. The proposed category `premature_resignation` emerged in that
  reading; it is checked by code against the solver and accepted by the
  approver only as a proposal, pending Linu's review
- **3.4, second review (teammates, outcomes seen)**: four proposals, each
  checked against the replies, boards and solver before any change; one
  label removed (F1), one reason disputed and left as an open item for the
  teammate, with both views recorded and the label kept (F2), revisits
  reported split by winnability (F3), and `resignation_after_budget` added
  as 3 more resignations (F4). The first review's files are kept unchanged
  next to the reviewed ones

## Tests

- Offline: the network is blocked and no API key is read. One pytest call
  per milestone, from the project root (the folder with the `Dockerfile`),
  in the project's Docker image or in a virtualenv built from the same
  `requirements.txt`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest milestone4/test
.venv/bin/python -m pytest milestone3/tests
```

- From the repo root, the repo's runner does the same (it calls pytest):
  `helpers_root/dev_scripts_helpers/testing/pytest_log class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/milestone4/test`
- Each milestone's `pytest.ini` makes its tests self-contained: started from
  `milestone4/`, the project root or the repo root, pytest uses
  `milestone4/pytest.ini` and collects the same tests in `milestone4/test/`
  (renamed from `tests/` to the repo's `test/` convention, as for
  milestone2). Name the test folder, as above: given the whole `milestone3`
  folder, pytest also walks its `inputs/` (the unpacked M1 store) and takes
  many minutes
- CI: the job "Run pytest_log on class content dirs" collects no MSML610
  project tests, by design (`class_project/msml610/conftest.py` ignores the
  folder), so these tests run locally or in the project container
- Tests that need local-only records (stores, the handoff inputs) skip when
  those are absent
- Running M3's tests rewrites the committed
  `milestone3/experiments/m3_offline_v1/model_policies.json`
  (`test_m3_offline.py`); restore it with `git checkout` afterwards

## Evidence

### In Git (This PR)

- For every stage folder in `milestone4/experiments/`: the frozen manifest
  and its freeze record (design hash), the preflight, dry-run and live
  attempts and progress, the results, `report.json` and `REPORT.md`.
  Results over 512 KB are committed gzipped (`gzip -n -9`): 3.2, 3.3's live
  and dry-run results, 4b. The largest file in git is 384 KB
- The surrogate's frozen design, predictions, features and two figures; the
  taxonomy with both reviews
- The two figures (`lopo_scatter.png`, `resolved_ranks.png`) are stored with
  Git LFS, as the repo's `.gitattributes` requires for every `*.png`. GitHub
  serves the real images (checked: 82,277 and 42,657 bytes); in a clone made
  with LFS smudging off, `git lfs pull --include "<path>"` fetches them

### Outside Git

- The checkpoint stores and ledgers of the 8 paid stages (`store/`,
  `ledger.sqlite`; `D7`): 8 archives, 1.61 GB in all, one per stage
  (`<stage>_store_ledger.tar.gz`), sha256 in
  [`STORE_ARCHIVES.sha256`](../milestone4/STORE_ARCHIVES.sha256). Archived on
  the project Google Drive (m4_archive folder)
- Not archived anywhere: run logs (provider error text), rate-limit headers
  (account information) and the API key
- From earlier milestones: the M1 store archive (`m1_runs.tar.gz`) and the
  tablebases from Linu's handoff on Drive, unpacked into `milestone2/inputs/`
  as in the Milestone 2 and 3 instructions

### Rebuild the Reports (No API Calls)

```bash
cd milestone4/experiments
for a in <archives>/*_store_ledger.tar.gz; do tar -xzf "$a"; done
for g in */results_*.json.gz; do gunzip -k "$g"; done
cd ..
```

| Report | Command (from `milestone4/`, with `.venv/bin/python`) | Needs besides git |
| :----- | :---------------------------------------------------- | :---------------- |
| 1 Surrogate | `scripts/report_m4_surrogate.py` | the M1 store (`milestone2/inputs/`) |
| 3.1, 3.1b, 3.2 | `scripts/report_m4_sokoban_pilot.py --stage <stage>` | that stage's archive |
| 4a, 4a v2 | `scripts/report_m4_scaffold_pilot.py --stage <stage>` | that stage's archive |
| 4b | `scripts/report_m4_scaffold_ab.py` | its archive |
| 3.3 | `scripts/report_m4_sokoban_blame.py` | its archive |
| 3.3b | `scripts/report_m4_sokoban_blame_completion.py` | 3.2's, 3.3's and 3.3b's archives |
| 3.4 | `scripts/build_m4_sokoban_taxonomy.py` | 3.2's archive |

- Checked on 2026-12-09 in a fresh checkout with only git, the 7 archives
  and `milestone2/inputs/`, no API key: all 9 commands succeed, and every
  regenerated report, table and figure is byte-identical to the committed
  one (the figures to their LFS objects). The 3.3b report, added after that
  check, was rebuilt the same way from its three archives: byte-identical
- Paid stages are launched with
  `bash scripts/launch_m4_stage.sh <stage> --live` (detached tmux session),
  with the key in `milestone2/.env` and an approved cap in the manifest;
  `scripts/stage_status.py --stage <stage>` shows progress read-only

## Limits

- The surrogate is fit on 48 decisions from 4 positions; most labels sit at
  the floor, the 7-run bootstrap is rough, and all resolved decisions share
  one position
- Sokoban uses one Boxoban file, levels of optimal length 30-40, one model at
  default effort and one slack chosen by a pilot; the failure rate depends on
  all of these and is not a population estimate
- Stage 3.3 profiles 6 games, all budget failures, at 7-9 continuations per
  arm (10 planned): it can find only very large effects and says nothing
  about dead-square failures. 15 continuations were lost to network and
  provider errors and 63 were not run; none of these losses is
  outcome-related (each failed in flight, before any result). Stage 3.3b
  ran them later, after the results were seen: its 10-per-arm column is a
  completion check, not a pre-specified result
- 3.3's pooled pivot summary is exploratory and post hoc; its interval
  ignores differences between the 6 games
- The Sokoban taxonomy covers 6 runs and is not a population estimate. Post
  hoc labelling bias: both reviews and the proposed categories were written
  after the 3.3 results were read and may lean toward them; one reason (F2)
  is disputed and open
- The 5-step cap and the 64,000-token limit are harness choices made after
  the first pilot; they shape which decisions exist and how often replies are
  cut
- The scaffold A/B tests one bundle (clock line, help text, an unused tool)
  on one task (KRvK) with one model; the primary test treats the two games on
  a position as independent (the paired check does not)
- No request is retried: a transport error stops the run, its request keeps
  its maximum cost in the ledger, and the stop is reported with the stage
