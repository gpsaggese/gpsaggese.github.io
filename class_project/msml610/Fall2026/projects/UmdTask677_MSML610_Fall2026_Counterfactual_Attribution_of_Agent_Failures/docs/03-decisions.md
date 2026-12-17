# Counterfactual Attribution of Agent Failures: Decisions

## Task and Environment

### `D1` (Chess endgames replace SWE-rebench as the task)

- **Decision**: the agent plays King and Rook vs. King endgames as White and
  must checkmate before the fifty-move rule; the Syzygy tablebase scores every
  game
- **Why**: Zaratan has no Docker, and the SWE-rebench tasks need one container
  per task and an evaluator too slow to run thousands of continuations; the
  tablebase gives exact scores, instantly and for free
- **Alternatives**: SWE-rebench on a machine with Docker (no such machine, and
  too slow and costly to scale); other games without an exact scorer
- **Status**: accepted (2026-11-10)

### `D2` (The board runs inside the agent's process, without a container)

- **Decision**: the agent's only commands are `play show` and `play move
  <move>`; anything else is refused without running, and the environment's whole
  state is the game record (a small JSON document)
- **Why**: the environment is sealed by construction, its state is saved and
  restored exactly, and it runs in a plain virtualenv on a laptop or Zaratan
- **Alternatives**: a real shell in a container (needs Docker, and the state is
  a filesystem)
- **Status**: accepted (2026-11-10)

### `D3` (The tablebase is both the referee and Black's defender)

- **Decision**: Black plays the best tablebase defence (lowest value for White,
  then longest resistance, ties broken by the first move in UCI order)
- **Why**: Black is a fixed function of the position, so the environment is
  deterministic and every difference between continuations comes from the agent
- **Alternatives**: a chess engine (slower, and not exact in every position) or
  a random Black (adds noise that is not the agent's)
- **Status**: accepted (2026-11-10)

### `D8` (Sokoban is the second task family, in `milestone3/sokoban/`)

- **Decision**: the second task family for Milestone 3 is Sokoban on the
  DeepMind Boxoban levels (10x10, 4 boxes; Apache-2.0,
  `google-deepmind/boxoban-levels` at commit `78011d8`). It follows `D1`-`D3`:
  the agent's only commands are `play show` and `play move <steps>` (a string
  of U, D, L, R, applied atomically); the whole state is the game record (level,
  move budget, accepted commands); an exact A* solver says whether a position
  is still solvable within the steps left, as the tablebase does in chess; the
  game also ends when a box is pushed onto a dead square, like insufficient
  material. Tasks are seeded, with a budget of the optimal length plus a slack.
  The code lives in `milestone3/sokoban/`, with M3's virtualenv and tests,
  so the Milestone 1 code at the project root is unchanged
- **Why**: issue #677 asks for the analysis across task families; Sokoban has
  an exact, free scorer and its failures (pushing a box into a corner, running
  out of moves) are observable like the chess ones
- **Alternatives**: Connect Four, SQLite or Python bug-fix tasks, other chess
  endgames (chosen by Linu against these, 2026-11-29); Microban levels (license
  less clear); code at the project root next to `caaf_chess.py` (would change
  the Milestone 1 code)
- **Status**: accepted (2026-11-29); environment, solver and referee built
  without any model calls; agent wiring and paid runs not started

### `D12` (A Sokoban command moves at most 5 steps)

- **Decision**: from the second Sokoban pilot on, `play move <UDLR steps>`
  takes at most 5 steps; a longer command is refused and the board is
  unchanged
- **Why**: in the first pilot most games were solved by one command holding
  the whole solution, and every failure's pivot was one command of 5-15
  steps, so blame could only land on the whole command. Replayed on the
  pilot's moves, a cap of 5 gives failed games 1-4 winnable decisions, the
  range of M2 chess (1-5), at $0.024 per game against $0.019
- **Alternatives**: no cap (blame unresolvable); at most 10 (1-3 winnable
  decisions per failed game); at most 1, as in chess (3-4 times as many decisions, 2.7 times
  the cost per game, and about 36 calls per counterfactual continuation
  instead of 8)
- **Status**: accepted (2026-12-04, Aahan) after the first pilot and before
  the second ([proposal](../milestone4/experiments/m4_sokoban_pilot_v1/fix_proposal.md));
  it shapes which decisions exist (`milestone4.md`, Limits)

### `D13` (Sokoban runs at slack +6, chosen by a frozen pilot rule)

- **Decision**: the natural runs give each level a move budget of its optimal
  length + 6
- **Why**: the second pilot's frozen rule picks the slack whose failure rate
  among games without a truncated reply is in [1/3, 2/3], the one closer to
  1/2 if several are, so that about half the games fail and leave failures to
  profile. +2 failed 7/8 (too hard), +4 2/6 and +6 4/8: +6 is closer to 1/2
- **Alternatives**: +4 (also in the band, further from 1/2); choosing the
  slack from the natural runs' outcomes (not allowed: no tuning on 3.2 or
  3.3)
- **Status**: accepted (2026-12-04, by the rule frozen before the pilot); the
  +4 and +6 intervals overlap widely ([0.10, 0.70] and [0.21, 0.79]), so +6 is
  an operating point, not a measured difficulty step

### `D14` (The chess scaffold change: a reply check and a clock line)

- **Decision**: the changed arm (`milestone4/chess_scaffold/`) adds F1, a
  `play replies <move>` command that lists Black's legal replies to a
  candidate move without playing it, and F2, a line under every board with
  White's moves left before the fifty-move rule. From the re-pilot (4a v2)
  on, its task text adds one line offering F1 when the position is critical
- **Why**: they target the two most common M3 failure modes: false claims
  about attacks or legal replies (8-10 decisions, all 7 runs), and wins lost
  to the fifty-move clock without losing the rook (5 decisions). Neither
  reveals a tablebase value, so the referee stays independent
- **Alternatives**: tablebase hints (leak the referee); showing Black's
  replies automatically (does not depend on the agent choosing the tool;
  left as future work after the agent ignored F1)
- **Status**: accepted (2026-12-04, Aahan); the line added for 4a v2 is a new
  frozen design, not an amendment of 4a

## Policy

### `D4` (Haiku 5.5 plays with thinking on)

- **Decision**: the policy is Claude Haiku 5.5 with adaptive thinking at the
  default effort (`config/chess_haiku_think.yaml`)
- **Why**: with thinking off, Haiku won 0 of 10 pilot games and 15 of 16
  still-won checkpoints never recovered, so no checkpoint had a mixed outcome
  for the A/A check; with thinking on it won 3 of 10, and 12 of 30 checkpoints
  had `V` in [0.3, 0.7] (`docs/milestone1.md`)
- **Alternatives**: a stronger model such as Sonnet 5.5 (several times the
  cost); the A/A check at a lower `V` (a weaker check)
- **Status**: accepted (2026-11-11); supersedes the thinking-off policy of the
  original plan, which stays as `config/chess_haiku.yaml`

### `D5` (Earlier replies are sent back as text, without thinking blocks)

- **Decision**: the conversation sent to the model keeps each earlier reply's
  text only; the thinking and the raw response are kept on the tape
- **Why**: the conversation in a checkpoint is then exactly what the model
  receives, so a restored run sends byte-identical input and replays are exact
  (62/62 replay checks); the API allows leaving out earlier thinking blocks
- **Alternatives**: sending the thinking blocks back (the conversation depends
  on signed, account-bound blocks, and the model's input is harder to check)
- **Status**: accepted (2026-11-11)

### `D9` (Sokoban replies may use 64,000 output tokens; chess stays at 16,000)

- **Decision**: from the second Sokoban pilot (Milestone 4) on, Sokoban runs
  use the policy `H5_64K` (`milestone4/m4_runtime/policies_m4.py`): the same
  model, default effort, adaptive thinking and prompt as `D4`, with
  max_tokens 64,000 and the 900 s request timeout; chess stays at 16,000
  (`H5`)
- **Why**: in the first Sokoban pilot 10 of 158 replies (6.3%), in 5 of 16
  games, spent all 16,000 tokens thinking and sent no command, a harness limit
  rather than an agent decision; in Milestone 1 chess 1 of 2,551 replies
  (0.04%) did. Raising the limit for Sokoban makes it as rarely binding as in
  chess, so the two families differ only in a limit that neither reaches
  often, not in the agent's instructions or effort. A reply that would have
  stopped at 16,000 costs at most $0.024 more
- **Alternatives**: effort high with 32,000 tokens (`H5_HIGH`; changes the
  agent, and M3 found the repair gain depends on effort); a prompt note to keep
  reasoning short (the Sokoban agent would get an instruction the chess agent
  does not); 32,000 at default effort (may still cut replies)
- **Status**: accepted (2026-12-04, Aahan); replies that still reach 64,000
  tokens are reported as truncated and the games kept out of the slack rule

## Infrastructure

### `D6` (A shared ledger caps the API spending)

- **Decision**: every model call is checked against, and charged to, one
  file-locked ledger (`runs/api_usage.jsonl`); no call starts once the cap in
  the config is reached
- **Why**: hundreds of continuations run in parallel; a hard cap prevents a bug
  from spending the budget
- **Alternatives**: a limit per run (does not bound the total)
- **Status**: accepted (2026-11-10); cap $20 for Milestone 1, $2.59 spent

### `D7` (Experiment stores stay out of git)

- **Decision**: the checkpoint stores (`runs/`, 218 MB after Milestone 1) and the
  tablebase files (`data/syzygy/`, downloaded and checksummed by
  `data/fetch_tablebases.sh`) are git-ignored; the small JSON summaries in
  `results/` are committed; the stores go to the project's Google Drive dir
- **Why**: the class rules forbid binary and large files in the repo
- **Alternatives**: none
- **Status**: accepted (2026-11-11); uploaded to Google Drive on 2026-11-11
  (`docs/milestone1.md`, "Original Runs on Google Drive")

### `D11` (A generic runner in `milestone4/`, with the core files unchanged)

- **Decision**: `milestone4/m4_runtime/generic.py` runs any task family
  through the M1 agent (new games, forks, keep and re-decide arms) from an
  environment factory and a referee; `stage.py` runs a frozen stage as a
  zero-call preflight, a mocked dry run or a live run with an approved cap
- **Why**: M2 manifests pin the hashes of `caaf_agent.py`, `caaf_chess.py`
  and `caaf_store.py`, so they cannot change, and the handoff asks for
  environment-generic `run_task`, `fork` and `run_to_end`. A mocked chess
  game through the runner writes the same checkpoints, tapes and outcome as
  the M1 path, so chess and Sokoban share one code path
- **Alternatives**: editing the core files (not allowed: the M2 manifests
  pin their hashes)
- **Status**: accepted (2026-12-03); records and attempts are fsynced per
  job, and a ledger row with no record stops the run instead of paying twice

## Analysis

### `D10` (Surrogate features are known before the decision's command runs)

- **Decision**: the surrogate for `G` uses set A, the 28 columns allowlisted
  in Milestone 2 and known before the reply is generated (decision index,
  calls left, the fifty-move clock, context size, earlier errors, piece
  placement, whether the rook is attacked or defended), and a declared set
  B, A plus 4 features of the reply computed before its command runs (rook
  move, check, claim made, claim false per python-chess)
- **Why**: a screen for where to spend continuations is useful only if it is
  available before any continuation; nothing it uses may come from the
  outcome or the referee
- **Alternatives**: tablebase values (leak the referee); the `NOT_FEATURES`
  diagnostics (computed from outcomes)
- **Status**: accepted (2026-12-03), frozen in
  [`design.json`](../milestone4/experiments/m4_surrogate_v1/design.json)
  before any fit; a test fails if an excluded file is opened. Set B's claim
  patterns were written knowing the M3 taxonomy of the same replies, so B is
  optimistic in sample

### `D15` (The scaffold A/B: 480 games on 120 unseen positions)

- **Decision**: 120 unseen KRvK positions (M1's generator, new seeds, the
  same 5 difficulty bins, 24 per bin, every M1 task position excluded), 2
  games per position per arm, 480 games; primary: the win-rate difference
  with a Newcombe 95% interval and a Fisher exact p; secondary: a sign test
  over positions
- **Why**: the goal is the change in win rate on positions the change was not
  designed on. The size comes from a rule frozen before the pilot (480 games
  if the pilot's cost per game is at most $0.015; it was $0.0064): with a
  baseline near 30%, 240 games detect only about 17 pp, 480 about 12 pp
- **Alternatives**: the base design of 240 games on 60 positions (about
  17 pp); the M1 task positions (the failures that motivated the change came
  from them)
- **Status**: accepted (2026-12-05, Aahan, cap $10.00); the result (+5.8 pp,
  [-2.8, +14.3]) is not a measured effect, and the agent used F1 once in
  1,494 commands

### `D16` (Stage 3.3 is analyzed at the balanced count each decision reached)

- **Decision**: failed requests are not retried; each decision is analyzed at
  n = the smaller of its two arms' completed counts, each arm keeping its n
  lowest-numbered replicates, with the analysis on every completed
  continuation reported next to it. After the third resume, any further stop
  ends the stage
- **Why**: the jobs ran replicate by replicate, so a stop cuts every cell at
  about the same count; dropping the highest replicates uses no outcome to
  choose which continuations count, and equal arms keep `G` comparable
- **Alternatives**: retrying failed jobs (against the stop-and-record rule);
  a top-up run (a new cap and a new approval); unequal arms (mixes counts in
  one `G`)
- **Status**: accepted (2026-12-05, Aahan): 322 of 400 continuations, 7-9 per
  arm. An exploratory, post hoc pooled summary over the 6 pivots was added at
  the review (amendment 6); it is not pre-specified and not confirmatory

### `D17` (The Sokoban taxonomy labels every decision of the profiled runs)

- **Decision**: label all 127 decisions of the 6 runs 3.3 profiled with the
  four task-independent categories: three by the exact solver and the
  replayed board, false claims by reading every reply and checking each
  statement against the board or the solver. `premature_resignation` (a
  winnable level declared lost, followed by a move without progress) is kept
  as a proposed new category, not a fifth general one
- **Why**: the handoff asks for every decision of the profiled runs; solver
  checks need no judgment. The proposed category emerged while reading the
  replies after the 3.3 results were seen, so it stays a proposal
- **Alternatives**: labelling only the 20 profiled decisions (misses how
  games were lost after the profiled window); adding the category to the
  general set now (it was found after the results)
- **Status**: accepted by the approver (2026-12-05) as a single review;
  post hoc labelling bias is listed in the limits. Second review by the
  teammates (2026-12-09, after the results), each proposal checked against
  the boards and the solver: one label removed (19 to 18 false claims),
  revisits split by winnability, `resignation_after_budget` added (8 + 3),
  and one reason disputed and left as an open item for the teammate (F2).
  Both reviews are kept side by side

### `D18` (Phase 5, the chess surrogate on Sokoban decisions, is dropped)

- **Decision**: the planned $0 check of the chess-trained surrogate on the
  3.3 decisions is not run; nothing was fitted or scored
- **Why**: the approver's decision at the 2026-12-05 review; in the handoff's
  order of what to drop, it comes right after the optional stage 3.5
- **Alternatives**: running it as a check, not a validation, as planned
- **Status**: accepted (2026-12-05, Aahan)

### `D19` (Stage 3.3b completes 3.3 with its 78 missing continuations)

- **Decision**: a separate stage, `m4_sokoban_blame_v1b`, runs exactly the 78
  continuations stage 3.3 did not complete (15 failed in flight, 63 never
  run), copied unchanged from 3.3's frozen manifest: same forks, arms,
  replicates, policy, harness, code and order, 4 workers. The report shows 3.3
  as frozen and, beside it, the same per-decision analysis on the completed
  3.3 + 3.3b continuations
- **Why**: 3.3 ended at 7-9 continuations per arm on network drops, none
  outcome-related; completing it brings every decision to the planned 10
  per arm without changing 3.3's record
- **Alternatives**: leave 3.3 at its balanced counts (its final rule; still
  its frozen result); resume 3.3 itself (would rewrite a stage closed under
  the approver's final rule); new replicates beyond 10 (not the planned
  design)
- **Status**: accepted (2026-12-09, Aahan, cap $8.00, design `58cbcbaa`).
  Added after 3.3's per-decision results were seen, so the completed column
  is a completion check reported next to 3.3 as frozen, never instead of it.
  Ran 78/78 on 2026-12-09 for $2.05: at 10 per arm no decision is resolved
  after Holm (smallest Fisher p 0.057)

### `D20` (Tests live in `milestone4/test/` and run one milestone at a time)

- **Decision**: the M4 tests are in `milestone4/test/` (renamed from
  `tests/`), run with their own `pytest.ini` by naming the test folder, from
  the project root in the project's Docker image or a virtualenv built from
  its `requirements.txt`
- **Why**: the repo's convention is `test/` (63 folders; milestone2 was
  renamed the same way); the repo's CI collects no MSML610 project tests by
  design (`class_project/msml610/conftest.py`), so the project container is
  where they run
- **Alternatives**: changing the shared conftest so CI collects them (would
  affect every MSML610 project); one pytest call for all milestones (their
  configurations differ)
- **Status**: accepted (2026-12-09, after the PR review)
