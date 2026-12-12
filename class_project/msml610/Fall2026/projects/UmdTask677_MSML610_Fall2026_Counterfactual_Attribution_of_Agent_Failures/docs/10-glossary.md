# Glossary

- Goal: the terms used in the code, the reports and the write-ups, so that a
  table or a report line can be read without tracing it back to the source
- [`04-plan.md`](04-plan.md) already defines the core vocabulary: **step**,
  **checkpoint**, **fork**, **`V(j)`**, **repair gain `G(k)`** and the **A/A
  check**. Those are not repeated here. This file covers everything else

# The Method

- **Snapshot**: one saved point in a run, identified by a sha256. It binds the
  agent's context and the environment's state under a single id, so restoring
  it restores both halves together
- **Blob**: one content-addressed piece of a snapshot, stored under the hash of
  its bytes, so identical content is stored once. A snapshot names a `context`
  blob and an `env` blob
- **Tape**: the append-only log of a run: every model call, every command and
  every response, one JSON object per line
- **Branch**: one continuation of a run, with its own tape and its own id
  (`br-...`). A fork creates a branch from a snapshot
- **Arm**: which side of the comparison a continuation belongs to.
  `keep_original_reply` replays the recorded reply at the decision;
  `redecide_reply` samples a fresh one. Both then play on independently
- **Decision**: one accepted command of a run, numbered from 1 as the referee
  numbers them. Refused and blocked commands are not decisions
- **Pivot**: the decision at which the game stopped being winnable. Before it
  the task was still winnable within the budget; after it, it was not
- **Replicate**: one of the repeated continuations of the same job, so that a
  win rate can be estimated. `rep00`, `rep01`, and so on

# Reading a Blame Report

- **Informative**: at least one arm of the decision won at least one
  continuation. A decision where both arms lost everything carries no
  information about re-deciding there, however many continuations were run
- **Uninformative**: both arms won nothing. Reported as such, never as "no
  effect"
- **Resolved**: the decision's effect survived multiple-comparison correction.
  Only a resolved decision is reported as a measured effect
- **Unresolved**: not resolved. This means no effect was measured, **not** that
  there is no effect. The distinction is load-bearing: a small sample leaves
  most real effects unresolved
- **Fisher exact test**: the per-decision test, on the 2x2 table of wins and
  losses in the two arms. Used because the counts are small
- **Holm correction**: the adjustment for testing many decisions at once. With
  20 decisions the smallest p-value must beat 0.05/20 = 0.0025 to resolve
- **Newcombe interval**: the 95% confidence interval reported for a difference
  of two proportions, built from the two Wilson intervals. Used for differences
  because it behaves well at small counts and near 0 or 1
- **Noise floor**: the spread of the gap between two identically-treated groups,
  from the A/A check. An effect smaller than this cannot be told from noise
- **Power**: the chance a design would resolve an effect of a given size. A
  design with low power that resolves nothing has shown nothing

# The Tasks

- **KRvK**: king and rook against king, the chess endgame used in M1 to M3. Won
  by checkmate; the side with the rook should always win
- **Syzygy tablebase**: a precomputed table of perfect play for small endgames.
  Here it is both the referee, which knows whether a position is still won, and
  Black's defender, which plays optimally (`D3`)
- **Clock**: the move budget. A game is lost when the budget runs out, even
  from a winning position
- **Sokoban**: the second task family (`D8`). A warehouse puzzle: push every box
  onto a goal square, where boxes can only be pushed, never pulled
- **Slack**: how many moves above the optimum the agent is given in Sokoban.
  Slack +6 means the budget is the minimum number of moves plus six (`D13`)
- **Dead square**: a square from which a box can never reach any goal. Pushing
  a box there loses the level immediately and irreversibly
- **LURD notation**: a Sokoban command. A lowercase letter is a step with no box
  moved, an uppercase letter is a push. So `rruLd` pushes one box, on its fourth
  step

# The Sokoban Failure Taxonomy

The four task-independent categories, checked against the replayed board and
the solver rather than by reading:

- **`irreversible_loss`**: a box pushed onto a dead square, or the level
  solvable before the decision and proven unsolvable after it
- **`budget_exhausted_while_winnable`**: the level was winnable within the moves
  left before the decision and not after it, while still solvable with no
  budget at all
- **`revisiting_states`**: a step of the command reaches a player-and-boxes
  position already reached earlier in the game, so the moves in between were
  wasted. Descriptive, not a cause
- **`false_claim_about_environment`**: a specific factual statement in the
  public reply contradicted by the replayed board or the solver. Not an
  inference about hidden reasoning

Two further categories were proposed by the reviews and are recorded as
proposed, not as findings:

- **`premature_resignation`**: the reply says the level is unsolvable or lost
  while the solver still wins it within the moves left, and the command pushes
  no box
- **`resignation_after_budget`**: the same behaviour once the move budget is
  already lost, while the level is still solvable with no budget

# Infrastructure

- **Stage**: one experiment, in its own folder under `experiments/`, with a
  frozen manifest, its results and its report
- **Frozen manifest**: the job list and design of a stage, written and hashed
  before it runs, so that what was run can be checked against what was planned
- **Design sha256**: the hash of that frozen design, quoted in the stage's
  report
- **Dry run**: a full pass with no model calls, to prove every job restores and
  the visible prefix is preserved
- **Preflight**: the check that the network is blocked, no credential is loaded
  and no call is billable, run before a live stage
- **Ledger**: the transactional record of API spending. It reserves before each
  call and fails closed at the cap, so an interrupted run cannot overspend
  (`D6`)
- **Fail-closed transport**: the model transport refuses to send unless a
  reservation is held, so a bug cannot spend money silently
- **Forced reply**: a reply supplied by the harness rather than the model, used
  by the `keep_original_reply` arm to replay the recorded decision exactly once
