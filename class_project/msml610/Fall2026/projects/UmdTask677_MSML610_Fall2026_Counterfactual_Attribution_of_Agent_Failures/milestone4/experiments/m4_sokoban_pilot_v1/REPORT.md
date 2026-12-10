# M4 Stage 3.1: Sokoban Pilot

- Design sha256 `52d96dcdc2cd0590...`, frozen before any outcome; cap $4.00; Haiku 5.5, default effort, max_tokens 16,000
- Games: 16 completed of 16; 11 with no truncated reply
- Ledger: $0.3030 for 158 requests; within the cap: True

# Endings

- Truncated reply: the reply reached the output-token limit with no command (the thinking used the whole budget). This is a harness limit, not an agent decision
- Truncated game: ended by 3 format errors in a row, at least one of them a truncated reply

| Ending | Games |
| :----- | ----: |
| solved | 11 |
| dead square | 1 |
| move budget used up | 1 |
| step limit | 2 |
| truncated | 1 |

- Truncated replies: 10 in 5 games; replies at the 16,000-token limit: 10 of 158
- Output tokens per reply: median 1996.0; below the limit, median 1966.0 and max 15584
- Seconds per call (mean over games): 19.1677

# Failures per Slack

The frozen rule is applied only to games with no truncated reply.

| Slack | Games | Clean games | Clean solved | Clean failed | Clean failure rate | Wilson 95% |
| ----: | ----: | ----------: | -----------: | -----------: | -----------------: | :--------- |
| +10 | 8 | 5 | 4 | 1 | 0.2 | [0.04, 0.62] |
| +20 | 8 | 6 | 5 | 1 | 0.167 | [0.03, 0.56] |

- **Frozen slack rule: inconclusive: slack [10] has fewer than 6 games without a truncated reply; no slack is chosen**
- Excluding truncated games is not neutral: if harder levels make the model think longer, the clean games lean toward the easier ones

# Cost

- Per game: mean $0.0190, max $0.0811; clean games: mean $0.0101
- Calls per game: mean 9.875; clean games: mean 6.7273, max 62
- Per request: $0.00192

# Chess Comparison

| Run | Effort | max_tokens | Replies at the limit |
| :-- | :----- | ---------: | -------------------: |
| M1 chess (Haiku 5.5) | default | 16,000 | 1 of 2,551 |
| M3 effort screen (high) | high | 32,000 | 24 of 729 |
| M3 effort confirmation (high) | high | 64,000 | 19 of 2,194 |
| This pilot (Sokoban) | default | 16,000 | 10 of 158 |

- M1 chess replies: median 1,500 output tokens, 99th percentile 6,997

# Decisions per Game under a Move Cap (Estimate)

- same moves, split into commands of at most the cap; the agent may plan differently when it cannot send a whole solution
- Each added call: 1,940 output tokens (median of later untruncated pilot replies) and 307 new prompt tokens; 15 games with commands (1 excluded: no command sent)
- Chess: M1 games made 6.2 calls on average (max 12); the 7 M2 failed runs had [7, 7, 8, 1, 10, 3, 12] decisions, of which [2, 2, 5, 1, 5, 3, 5] were taken while the tablebase still found a win (chess plays on after the pivot until the fifty-move rule)
- Winnable decisions of a failed game: move commands up to and including the pivot, split by the cap (an upper bound: the chunks of the pivot command after the losing push are counted)

| Steps per command | Calls per game (mean, median, max) | Calls per failed game (mean) | Winnable decisions per failed game | Cost per game (mean, max) |
| :---------------- | :--------------------------------- | ---------------------------: | :--------------------------------- | :------------------------ |
| no cap (pilot) | 10.3, 1, 62 | 34.8 | [1, 3, 1, 1] | $0.0186, $0.0811 |
| at most 10 | 12.6, 4, 62 | 35.0 | [2, 3, 1, 1] | $0.0209, $0.0811 |
| at most 5 | 15.7, 8, 64 | 36.5 | [3, 4, 2, 1] | $0.0241, $0.0823 |
| at most 3 | 20.1, 13, 68 | 39.2 | [5, 7, 3, 2] | $0.0288, $0.0858 |
| at most 1 | 41.1, 36, 82 | 51.2 | [15, 18, 8, 5] | $0.0519, $0.0989 |

# Failure Rate at Smaller Slacks (Estimate)

- the agent plays the same moves with a smaller budget; clean games only
- Excess moves over optimal, solved clean games: [0, 0, 1, 1, 4, 4, 5, 10, 18]

| Slack | Games | Failed | Failure rate |
| ----: | ----: | -----: | -----------: |
| +0 | 11 | 9 | 0.818 |
| +1 | 11 | 7 | 0.636 |
| +2 | 11 | 7 | 0.636 |
| +3 | 11 | 7 | 0.636 |
| +4 | 11 | 5 | 0.455 |
| +5 | 11 | 4 | 0.364 |
| +6 | 11 | 4 | 0.364 |
| +8 | 11 | 4 | 0.364 |
| +10 | 11 | 3 | 0.273 |

# Games

| Job | Optimal | Budget | Ending | Truncated | Calls | Commands | Moves | Cost |
| :-- | ------: | -----: | :----- | --------: | ----: | -------: | ----: | ---: |
| `medium-train-000-577:slack10:rep00` | 37 | 47 | move budget used up | 2 | 24 | 20 | 47 | $0.0489 |
| `medium-train-000-577:slack20:rep00` | 37 | 57 | truncated | 3 | 3 | 0 | 0 | $0.0241 |
| `medium-train-000-106:slack10:rep00` | 31 | 41 | solved | 0 | 2 | 2 | 36 | $0.0029 |
| `medium-train-000-106:slack20:rep00` | 31 | 51 | solved | 0 | 2 | 1 | 49 | $0.0049 |
| `medium-train-000-822:slack10:rep00` | 30 | 40 | solved | 2 | 3 | 1 | 30 | $0.0238 |
| `medium-train-000-822:slack20:rep00` | 30 | 50 | solved | 1 | 2 | 1 | 34 | $0.0145 |
| `medium-train-000-448:slack10:rep00` | 32 | 42 | solved | 0 | 1 | 1 | 33 | $0.0068 |
| `medium-train-000-448:slack20:rep00` | 32 | 52 | solved | 0 | 1 | 1 | 33 | $0.0025 |
| `medium-train-000-642:slack10:rep00` | 34 | 44 | solved | 0 | 1 | 1 | 34 | $0.0056 |
| `medium-train-000-642:slack20:rep00` | 34 | 54 | solved | 0 | 1 | 1 | 34 | $0.0044 |
| `medium-train-000-810:slack10:rep00` | 36 | 46 | step limit | 2 | 52 | 3 | 18 | $0.0811 |
| `medium-train-000-810:slack20:rep00` | 36 | 56 | step limit | 0 | 62 | 3 | 23 | $0.0661 |
| `medium-train-000-250:slack10:rep00` | 33 | 43 | solved | 0 | 1 | 1 | 37 | $0.0040 |
| `medium-train-000-250:slack20:rep00` | 33 | 53 | solved | 0 | 1 | 1 | 37 | $0.0042 |
| `medium-train-000-806:slack10:rep00` | 40 | 50 | dead square | 0 | 1 | 1 | 5 | $0.0027 |
| `medium-train-000-806:slack20:rep00` | 40 | 60 | solved | 0 | 1 | 1 | 50 | $0.0068 |

# Proposal for the Next Manifest

Written after the pilot, with its outcomes seen. Nothing below is frozen: the
combined second pilot is a draft
(`experiments/m4_sokoban_pilot_v2/experiment_manifest.draft.json`, built by
`scripts/build_m4_sokoban_pilot2_manifest.py`) until the approver accepts it.

## Truncation Fix

- In this pilot 10 of 158 replies (6.3%), in 5 of 16 games, spent all 16,000
  output tokens thinking and sent no command
- In M1 chess, with the same model, effort, thinking and max_tokens, 1 of 2,551
  replies did: the limit almost never binds in chess
- Options, with their cost:

| Option | Policy change | Comparable to chess | Cost |
| :----- | :------------ | :------------------ | :--- |
| **`H5_64K`: max_tokens 64,000, default effort, 900 s timeout** (proposed) | new registry entry | yes: only the limit moves, and it binds in neither family | a reply that would have stopped at 16,000 costs at most $0.024 more; reservation $0.785 instead of $0.665 per request |
| max_tokens 32,000, default effort, 180 s timeout | new registry entry | yes | at most $0.008 more per reply; may still cut replies (M3 at high effort: 24 of 729 at 32,000) |
| `H5_HIGH` (existing: effort high, 32,000) | none | no: effort changes the agent (M3 found its repair gain differs from medium) | about 1.6x per continuation in M3 |
| Prompt note to keep reasoning short | none | no: the Sokoban agent gets an instruction the chess agent does not | saves at most $0.008 per cut reply; failures would partly reflect the note |

- At the pilot's rate (6.3% of replies) and under a 5-step cap, the 64,000
  limit adds at most about $0.57 to a 24-game pilot
- A 16,000-token reply took about 38 s, so a 64,000-token reply should take
  about 2.5 min, inside the 900 s timeout
- Replies that still hit 64,000 tokens are reported as truncated, as here

## Move Cap

- Pilot games were mostly solved by one command holding the whole solution
  (median 1 call per game)
- Failed games had many calls (mean 35), but most came after the pivot: for
  example, 46 and 59 `play show` calls in the two step-limit games
- Every failure's pivot was a single command of 5-15 steps, so blame could only
  land on the whole command
- The cap controls how finely the pivot is resolved; it does not add calls to
  failed games
- Estimate from the pilot records, if the agent played the same moves split
  into commands of at most the cap:

| Steps per command | Calls per game (mean, median) | Winnable decisions per failed game | Cost per game (mean) |
| :---------------- | :---------------------------- | :--------------------------------- | -------------------: |
| no cap (pilot) | 10.3, 1 | [1, 3, 1, 1] | $0.019 |
| at most 10 | 12.6, 4 | [2, 3, 1, 1] | $0.021 |
| **at most 5** (proposed) | 15.7, 8 | [3, 4, 2, 1] | $0.024 |
| at most 3 | 20.1, 13 | [5, 7, 3, 2] | $0.029 |
| at most 1 (chess-literal) | 41.1, 36 | [15, 18, 8, 5] | $0.052 |

- M2 chess failed runs took [2, 2, 5, 1, 5, 3, 5] decisions while still
  winnable: a cap of 5 gives the same range
- A cap of 1 gives 3-4 times as many and costs 2.7 times as much per game
- It would also make every later counterfactual continuation about 36 calls
  instead of about 8
- The estimate assumes the same moves: the agent may plan differently when it
  cannot send a whole solution, which is one reason the cap goes into a pilot
  before stage 3.2

## Slacks

- Both slacks were too easy for the frozen band: the clean failure rates were
  1/5 at +10 and 1/6 at +20
  - The Wilson upper bounds, 0.62 and 0.56, cannot exclude the band, but both
    point estimates are below 1/3
- The move budget never decided a game: every failure was a dead position, and
  no live game ran out of moves
- Solved clean games used [0, 0, 1, 1, 4, 4, 5, 10, 18] moves over optimal
- With the same moves, the failure rate would be about 0.64 at +2, 0.45 at +4
  and 0.36 at +6
- Proposed slacks: **2, 4 and 6**, on 8 new levels (seed 32, excluding this
  pilot's 8): 24 games
- A small slack adds failures by running out of moves, spread over many
  decisions; that is the failure most M2 chess runs had (fifty-move rule, 5 of
  7)

## Second Pilot

- A second pilot is needed before stage 3.2, for three reasons:
  - the policy changes (a new registry entry)
  - the harness changes (the cap)
  - this pilot's slack rule was inconclusive
- The draft combines both fixes and the new slacks in one 24-game pilot
- Its frozen rule picks no slack if none lands in [1/3, 2/3]. In that case the
  approver sets stage 3.2's slack from the per-slack rates, without a third
  pilot
- Expected spend: $0.58-1.15
- Bound: $2.19-3.29 if every game ran to its step limit
- Proposed cap: $4.00 (the bound at $0.002 per call plus $1.57 of open
  reservations)

## Considered and Not Proposed

- Ending a game once the referee's solver finds no win in the moves left
- It would have saved $0.15 of this pilot's $0.30, the post-pivot `play show`
  calls
- Chess plays on after its pivot (5 of 7 M2 failed runs, until the fifty-move
  rule), so this rule would make Sokoban less like chess
- Whether to profile post-pivot calls is a stage 3.3 decision

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_sokoban_pilot.py
```
