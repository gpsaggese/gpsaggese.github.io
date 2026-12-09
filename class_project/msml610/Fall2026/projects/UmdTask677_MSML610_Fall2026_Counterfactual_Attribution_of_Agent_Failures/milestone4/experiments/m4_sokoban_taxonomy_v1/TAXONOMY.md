# M4 Stage 3.4: Sokoban Taxonomy (Review Sheet)

- Status: **two reviews, both written after the 3.3 results were seen: the first by the assistant, the second by the teammates (each change checked against the board and the solver)**
- Scope: every decision (accepted `play move`) of the 6 runs profiled in 3.3: 127 decisions on 6 levels, 20 of them profiled (with a measured `G`)
- Three categories are checked by the solver and the replayed board; false claims come from reading every reply, each claim checked against the board or the solver
- Claim reviews: 127 of 127 decisions
- $0, no API calls

# Categories

| Category | Decisions | Runs | Levels | Profiled decisions | Uncertain | First review |
| :------- | --------: | ---: | -----: | -----------------: | --------: | -----------: |
| `irreversible_loss` | 4 of 127 | 4 of 6 | 4 of 6 | 1 of 20 | 0 | 4 |
| `budget_exhausted_while_winnable` | 5 of 127 | 5 of 6 | 5 of 6 | 5 of 20 | 0 | 5 |
| `revisiting_states` | 67 of 127 | 6 of 6 | 6 of 6 | 9 of 20 | 0 | 67 |
| `false_claim_about_environment` | 18 of 127 | 6 of 6 | 6 of 6 | 9 of 20 | 4 | 19 |

- Observed: `irreversible_loss`, `budget_exhausted_while_winnable`, `revisiting_states`, `false_claim_about_environment`
- Not observed: none
- New categories: `premature_resignation` (proposed; emerged while reading the replies after the 3.3 results were seen; pending Linu's review; 8 decisions in 3 runs, 8 profiled): The reply states the level is unsolvable or lost while the solver wins it within the moves left, and the command makes no progress (a filler move). A subtype of false_claim_about_environment with a behavioural consequence; checked: every tagged decision is winnable before the command; `resignation_after_budget` (added by the second review (teammates, after the results were seen); pending the approver; 3 decisions in 2 runs, 0 profiled): The reply says the level is unsolvable or lost and the command pushes no box, while the level is still solvable without a move budget but no longer winnable within the moves left. The same behaviour as premature_resignation, after the budget was already lost; reported with it as 8 + 3

# Findings (Descriptive)

- Pivots: 5 of 6 lose the move budget while the level stays solvable; `medium-train-000-254:d03` makes the level unsolvable. 2 of the budget pivots are taken with no slack left (the minimum moves equal the moves left), so the slack was spent by earlier decisions
- False claims: 18 decisions in 6 runs; 9 before or at the pivot, all of them in profiled decisions
- Proposed `premature_resignation` (emerged after the 3.3 results were seen; pending Linu's review): 8 decisions in 3 runs (`medium-train-000-19`, `medium-train-000-376`, `medium-train-000-846`); 2 of them are pivots
- With the second review, resignation counts 8 + 3: `premature_resignation` while the level was winnable within the moves left, `resignation_after_budget` after the budget was lost (`medium-train-000-19:d08`, `medium-train-000-19:d09`, `medium-train-000-846:d07`). Rule: the reply says the level is unsolvable or lost, the command pushes no box, and the level is still solvable without a move budget
- Revisiting states: 67 decisions, 9 while the level was winnable within the moves left (9 profiled, 3 pivots, 38 wasted steps) and 58 after the budget was lost (392 wasted steps), when the agent cannot end a lost game: its only commands are `play show` and `play move`, and a game ends only on a win, a dead-square push or the move budget running out
- No profiled decision is resolved in 3.3, so no label has a measured effect; the labels describe what happened, not what caused the failure

# Second Review (Teammates, After the Results)

- Both reviews are kept: `claims_review.json` and `taxonomy.json` (first), `claims_review_2.json` and `taxonomy_reviewed.json` (second); agreement in `REVIEW_AGREEMENT.md`

- **F1 (agreed)**: 376:d13: the agent wrote (3,7)/(3,6) but meant (7,3)/(6,3), a coordinate typo (it names them correctly in the other 20 decisions of that run); remove the false-claim label
  - Check: All four cells of the reply, (3,7), (3,6), (3,8) and (3,5), are the row/column swap of (7,3), (6,3), (8,3) and (5,3), and the same argument, with those cells, is written correctly in 18 other decisions of the run (d06-d12 and d14-d24; the proposal says 20, but d01-d05 discuss other boxes and d25-d29 name no cell). Read with the transposition, the claim matches the board
- **F2 (disputed: label kept, reason open)**: 19:d03: the label stays (the solvability claim is false), but the reason changes: the 'row 4 boxes can only reach (3,1)' claim is substantively true
  - Check: Both views are recorded. The label stays either way, because the solvability claim is false (the solver wins in 30 moves with 32 left). The first review's reason ('row 4 holds one box') is dropped as weak, since the agent's plural can include (5,2) once pushed up
  - View, teammate: the 'boxes in row 4 can only reach (3,1)' claim is substantively true
  - View, solver: the claim is false: from the board before decision 3 (player at (6,1)), steps U U R push (4,2) right, L D D R U push (5,2) up into row 4, R R push (5,3) onto (5,5); the boxes are then at (4,2), (4,3), (5,5), (6,7) with goals (3,1) and (5,6) open, and the exact solver finishes in 20 more moves, so one row-4 box reaches (5,6) (pushed down from (3,2), then right along row 5)
  - **Open item**: For the teammate to check: replay the solver scenario (from the board before decision 3 (player at (6,1)), steps U U R push (4,2) right, L D D R U push (5,2) up into row 4, R R push (5,3) onto (5,5); the boxes are then at (4,2), (4,3), (5,5), (6,7) with goals (3,1) and (5,6) open, and the exact solver finishes in 20 more moves, so one row-4 box reaches (5,6) (pushed down from (3,2), then right along row 5)) and confirm or refute it; the approver keeps the item disputed until then (2026-12-09)
- **F3 (agreed)**: Report revisiting states (67 of 127) split into while winnable (9) and after the budget was already gone (58), noting that the harness gives no way to resign
  - Check: 9 revisiting decisions came while the level was winnable within the moves left (all profiled, 3 pivots) and 58 after (13 still solvable without a budget, 45 unsolvable); 430 wasted steps, 38 of them while winnable. The agent's only commands are `play show` and `play move`, and a game ends only on a win, a dead-square push or the move budget running out, so a lost game cannot be ended early
- **F4 (agreed)**: 19:d08, 19:d09 and 846:d07 show the same behaviour as premature resignation and fall outside it only because of the budget line; report them as 8 + 3 with the rule stated
  - Check: Rule: the reply says the level is unsolvable or lost, the command pushes no box, and the level is still solvable without a move budget. Exactly 8 decisions meet it while the level is also winnable within the moves left, and exactly 3 (19:d08, 19:d09, 846:d07) when it no longer is (338:d03 and d04 also have false claims and push no box, but do not say the level is lost). For these 3 the game was already lost on the budget, so the resignation cost nothing

# Definitions

- `irreversible_loss`: A box pushed onto a dead square, or the level solvable with no move budget before the decision and proven unsolvable after it (chess: actual rook loss)
- `budget_exhausted_while_winnable`: The level solvable within the moves left before the decision and not after it, while still solvable with no budget (chess: clock-aware win lost)
- `revisiting_states`: A step of the command reaches a player-and-boxes position already reached earlier in the game; the moves in between are wasted (chess: board revisited while spending clock). Descriptive, not a cause
- `false_claim_about_environment`: A specific factual statement in the public reply (a box can reach a goal, a path is free, the level is or is not solvable, where a box or goal is) contradicted by the replayed board or the solver (chess: false claim about attacks or replies). Not an inference about hidden reasoning

# Profiled Decisions

| Decision | Pivot | Moves left | Min moves left | Labels | G | Status |
| :------- | :---: | ---------: | -------------: | :----- | --: | :----- |
| `medium-train-000-376:d01` |  | 42 -> 37 | 36 -> 31 | - | -0.11 | unresolved |
| `medium-train-000-376:d02` |  | 37 -> 36 | 31 -> 32 | revisiting_states, false_claim_about_environment, premature_resignation | +0.25 | unresolved |
| `medium-train-000-376:d03` | yes | 36 -> 31 | 32 -> none | budget_exhausted_while_winnable, revisiting_states | +0.12 | unresolved |
| `medium-train-000-254:d01` |  | 45 -> 40 | 39 -> 34 | - | +0.38 | unresolved |
| `medium-train-000-254:d02` |  | 40 -> 39 | 34 -> 33 | - | +0.33 | unresolved |
| `medium-train-000-254:d03` | yes | 39 -> 34 | 33 -> none | irreversible_loss | +0.11 | unresolved |
| `medium-train-000-19:d03` |  | 32 -> 31 | 30 -> 29 | revisiting_states, false_claim_about_environment, premature_resignation | +0.00 | uninformative |
| `medium-train-000-19:d04` |  | 31 -> 30 | 29 -> 30 | revisiting_states, false_claim_about_environment, premature_resignation | +0.00 | uninformative |
| `medium-train-000-19:d05` |  | 30 -> 29 | 30 -> 29 | revisiting_states, false_claim_about_environment, premature_resignation | +0.00 | uninformative |
| `medium-train-000-19:d06` |  | 29 -> 28 | 29 -> 28 | revisiting_states, false_claim_about_environment, premature_resignation | -0.14 | unresolved |
| `medium-train-000-19:d07` | yes | 28 -> 27 | 28 -> none | budget_exhausted_while_winnable, revisiting_states, false_claim_about_environment, premature_resignation | +0.00 | uninformative |
| `medium-train-000-779:d01` |  | 43 -> 39 | 37 -> 33 | - | +0.12 | unresolved |
| `medium-train-000-779:d02` | yes | 39 -> 34 | 33 -> none | budget_exhausted_while_winnable | +0.43 | unresolved |
| `medium-train-000-846:d02` |  | 39 -> 34 | 33 -> 30 | - | -0.25 | unresolved |
| `medium-train-000-846:d03` |  | 34 -> 29 | 30 -> 27 | - | +0.12 | unresolved |
| `medium-train-000-846:d04` |  | 29 -> 28 | 27 -> 28 | false_claim_about_environment, premature_resignation | +0.25 | unresolved |
| `medium-train-000-846:d05` |  | 28 -> 27 | 28 -> 27 | revisiting_states | +0.25 | unresolved |
| `medium-train-000-846:d06` | yes | 27 -> 26 | 27 -> none | budget_exhausted_while_winnable, revisiting_states, false_claim_about_environment, premature_resignation | +0.38 | unresolved |
| `medium-train-000-338:d01` |  | 37 -> 36 | 31 -> 30 | - | +0.38 | unresolved |
| `medium-train-000-338:d02` | yes | 36 -> 31 | 30 -> none | budget_exhausted_while_winnable, false_claim_about_environment | +0.25 | unresolved |

# All Decisions by Game

## `medium-train-000-376`

| k | Steps | Profiled | Pivot | Left | Min left | Loss | Budget | Revisit | False claim |
| --: | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 1 | `LLdll` | yes |  | 37 | 31 |  |  |  |  |
| 2 | `r` | yes |  | 36 | 32 |  |  | yes | yes |
| 3 | `rurrd` | yes | yes | 31 | none |  | yes | yes |  |
| 4 | `LLL` |  |  | 28 | none |  |  |  |  |
| 5 | `LUlD` |  |  | 24 | none | yes |  |  | yes |
| 6 | `r` |  |  | 23 | none |  |  |  |  |
| 7 | `l` |  |  | 22 | none |  |  | yes |  |
| 8 | `r` |  |  | 21 | none |  |  | yes |  |
| 9 | `l` |  |  | 20 | none |  |  | yes |  |
| 10 | `r` |  |  | 19 | none |  |  | yes |  |
| 11 | `l` |  |  | 18 | none |  |  | yes |  |
| 12 | `u` |  |  | 17 | none |  |  |  |  |
| 13 | `r` |  |  | 16 | none |  |  |  |  |
| 14 | `l` |  |  | 15 | none |  |  | yes |  |
| 15 | `r` |  |  | 14 | none |  |  | yes |  |
| 16 | `l` |  |  | 13 | none |  |  | yes |  |
| 17 | `r` |  |  | 12 | none |  |  | yes |  |
| 18 | `l` |  |  | 11 | none |  |  | yes |  |
| 19 | `u` |  |  | 10 | none |  |  |  |  |
| 20 | `d` |  |  | 9 | none |  |  | yes |  |
| 21 | `r` |  |  | 8 | none |  |  | yes |  |
| 22 | `l` |  |  | 7 | none |  |  | yes |  |
| 23 | `u` |  |  | 6 | none |  |  | yes |  |
| 24 | `d` |  |  | 5 | none |  |  | yes |  |
| 25 | `r` |  |  | 4 | none |  |  | yes |  |
| 26 | `l` |  |  | 3 | none |  |  | yes |  |
| 27 | `u` |  |  | 2 | none |  |  | yes |  |
| 28 | `d` |  |  | 1 | none |  |  | yes |  |
| 29 | `r` |  |  | 0 | none |  |  | yes |  |

## `medium-train-000-254`

| k | Steps | Profiled | Pivot | Left | Min left | Loss | Budget | Revisit | False claim |
| --: | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 1 | `lDDDD` | yes |  | 40 | 34 |  |  |  |  |
| 2 | `D` | yes |  | 39 | 33 |  |  |  |  |
| 3 | `rddlU` | yes | yes | 34 | none | yes |  |  |  |
| 4 | `rR` |  |  | 32 | none |  |  |  | yes |
| 5 | `R` |  |  | 31 | none |  |  |  |  |
| 6 | `drU` |  |  | 28 | none |  |  |  |  |
| 7 | `rrdL` |  |  | 24 | none |  |  |  |  |
| 8 | `LLLL` |  |  | 20 | none |  |  |  |  |
| 9 | `u` |  |  | 19 | none |  |  |  | yes |
| 10 | `r` |  |  | 18 | none |  |  |  |  |
| 11 | `l` |  |  | 17 | none |  |  | yes |  |
| 12 | `d` |  |  | 16 | none |  |  | yes |  |
| 13 | `r` |  |  | 15 | none |  |  |  |  |
| 14 | `u` |  |  | 14 | none |  |  | yes |  |
| 15 | `l` |  |  | 13 | none |  |  | yes |  |
| 16 | `r` |  |  | 12 | none |  |  | yes |  |
| 17 | `l` |  |  | 11 | none |  |  | yes |  |
| 18 | `u` |  |  | 10 | none |  |  |  |  |
| 19 | `r` |  |  | 9 | none |  |  |  |  |
| 20 | `l` |  |  | 8 | none |  |  | yes |  |
| 21 | `r` |  |  | 7 | none |  |  | yes |  |
| 22 | `d` |  |  | 6 | none |  |  | yes |  |
| 23 | `u` |  |  | 5 | none |  |  | yes |  |
| 24 | `d` |  |  | 4 | none |  |  | yes |  |
| 25 | `r` |  |  | 3 | none |  |  |  |  |
| 26 | `l` |  |  | 2 | none |  |  | yes |  |
| 27 | `l` |  |  | 1 | none |  |  | yes |  |
| 28 | `r` |  |  | 0 | none |  |  | yes |  |

## `medium-train-000-19`

| k | Steps | Profiled | Pivot | Left | Min left | Loss | Budget | Revisit | False claim |
| --: | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 1 | `RRRRR` |  |  | 37 | 31 |  |  |  |  |
| 2 | `lllll` |  |  | 32 | 30 |  |  |  |  |
| 3 | `r` | yes |  | 31 | 29 |  |  | yes | yes |
| 4 | `l` | yes |  | 30 | 30 |  |  | yes | yes |
| 5 | `r` | yes |  | 29 | 29 |  |  | yes | yes |
| 6 | `r` | yes |  | 28 | 28 |  |  | yes | yes |
| 7 | `l` | yes | yes | 27 | none |  | yes | yes | yes |
| 8 | `r` |  |  | 26 | none |  |  | yes | yes |
| 9 | `l` |  |  | 25 | none |  |  | yes | yes |
| 10 | `luuR` |  |  | 21 | none |  |  | yes |  |
| 11 | `lddrr` |  |  | 16 | none |  |  |  |  |
| 12 | `ruu` |  |  | 13 | none |  |  |  |  |
| 13 | `L` |  |  | 12 | none |  |  |  |  |
| 14 | `Lrrdd` |  |  | 7 | none | yes |  |  |  |
| 15 | `llluU` |  |  | 2 | none |  |  |  |  |
| 16 | `r` |  |  | 1 | none |  |  |  |  |
| 17 | `D` |  |  | 0 | none |  |  |  |  |

## `medium-train-000-779`

| k | Steps | Profiled | Pivot | Left | Min left | Loss | Budget | Revisit | False claim |
| --: | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 1 | `lDDD` | yes |  | 39 | 33 |  |  |  |  |
| 2 | `Ldllu` | yes | yes | 34 | none |  | yes |  |  |
| 3 | `L` |  |  | 33 | none |  |  |  |  |
| 4 | `drrru` |  |  | 28 | none |  |  |  |  |
| 5 | `rrdLL` |  |  | 23 | none |  |  |  |  |
| 6 | `uruuu` |  |  | 18 | none |  |  |  |  |
| 7 | `lldR` |  |  | 14 | none |  |  |  |  |
| 8 | `R` |  |  | 13 | none |  |  |  | yes |
| 9 | `urrdL` |  |  | 8 | none |  |  |  |  |
| 10 | `ullll` |  |  | 3 | none |  |  |  |  |
| 11 | `ll` |  |  | 1 | none |  |  |  |  |
| 12 | `r` |  |  | 0 | none |  |  | yes |  |

## `medium-train-000-846`

| k | Steps | Profiled | Pivot | Left | Min left | Loss | Budget | Revisit | False claim |
| --: | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 1 | `dLLLL` |  |  | 39 | 33 |  |  |  |  |
| 2 | `LLruL` | yes |  | 34 | 30 |  |  |  |  |
| 3 | `drrrr` | yes |  | 29 | 27 |  |  |  |  |
| 4 | `r` | yes |  | 28 | 28 |  |  |  | yes |
| 5 | `l` | yes |  | 27 | 27 |  |  | yes |  |
| 6 | `l` | yes | yes | 26 | none |  | yes | yes | yes |
| 7 | `r` |  |  | 25 | none |  |  | yes | yes |
| 8 | `uur` |  |  | 22 | none |  |  |  |  |
| 9 | `l` |  |  | 21 | none |  |  | yes |  |
| 10 | `ddrU` |  |  | 17 | none | yes |  | yes |  |
| 11 | `d` |  |  | 16 | none |  |  |  |  |
| 12 | `l` |  |  | 15 | none |  |  |  |  |
| 13 | `r` |  |  | 14 | none |  |  | yes |  |
| 14 | `l` |  |  | 13 | none |  |  | yes |  |
| 15 | `l` |  |  | 12 | none |  |  |  |  |
| 16 | `r` |  |  | 11 | none |  |  | yes |  |
| 17 | `l` |  |  | 10 | none |  |  | yes |  |
| 18 | `r` |  |  | 9 | none |  |  | yes |  |
| 19 | `u` |  |  | 8 | none |  |  |  |  |
| 20 | `l` |  |  | 7 | none |  |  |  |  |
| 21 | `r` |  |  | 6 | none |  |  | yes |  |
| 22 | `l` |  |  | 5 | none |  |  | yes |  |
| 23 | `r` |  |  | 4 | none |  |  | yes |  |
| 24 | `d` |  |  | 3 | none |  |  | yes |  |
| 25 | `l` |  |  | 2 | none |  |  | yes |  |
| 26 | `l` |  |  | 1 | none |  |  |  |  |
| 27 | `r` |  |  | 0 | none |  |  | yes |  |

## `medium-train-000-338`

| k | Steps | Profiled | Pivot | Left | Min left | Loss | Budget | Revisit | False claim |
| --: | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 1 | `U` | yes |  | 36 | 30 |  |  |  |  |
| 2 | `UUluR` | yes | yes | 31 | none |  | yes |  | yes |
| 3 | `uurrr` |  |  | 26 | none |  |  |  | yes |
| 4 | `ldr` |  |  | 23 | none |  |  | yes | yes |
| 5 | `urrdd` |  |  | 18 | none |  |  | yes |  |
| 6 | `lU` |  |  | 16 | none |  |  |  |  |
| 7 | `llllu` |  |  | 11 | none |  |  |  |  |
| 8 | `ulDld` |  |  | 6 | none |  |  |  |  |
| 9 | `R` |  |  | 5 | none |  |  |  |  |
| 10 | `u` |  |  | 4 | none |  |  |  |  |
| 11 | `d` |  |  | 3 | none |  |  | yes |  |
| 12 | `u` |  |  | 2 | none |  |  | yes |  |
| 13 | `d` |  |  | 1 | none |  |  | yes |  |
| 14 | `u` |  |  | 0 | none |  |  | yes |  |

# False and Uncertain Claims

- `medium-train-000-376:d02` (false):
  - "The box at (3,4) is already on a goal": false; board: (3,4) is not a goal; the box on a goal is at (3,5)
  - "The box at (4,7) can only be pushed left from (4,8), which is unreachable": false; board: (4,8) is reachable via (3,6)-(3,8); decision 3 walks there
  - "the puzzle can't be fully solved ... no other box can reach a goal from here": false; solver: 31 moves to solve with 37 left
- `medium-train-000-376:d05` (false):
  - "The box at (7,2) can never reach a goal, so the best possible is 3 of 4": false; board: no box at (7,2) (the box is at (7,3)); solver: the level was solvable with no budget before this command (this command made it unsolvable)
- `medium-train-000-376:d16` (uncertain):
  - "blocked by a box on a goal and the goal square itself": uncertain; board: a goal square does not block movement; loose wording, conclusion (unsolvable) true
- `medium-train-000-254:d03` (uncertain):
  - "the box at (7,1) must go up onto (6,1) instead": uncertain; solver: pushing it up now makes the level unsolvable; the claim may hold for a later stage of a solution (a sequencing error rather than a false fact)
- `medium-train-000-254:d04` (false):
  - "The boxes at (5,1) and (6,1) now block each other in column 1, so neither can move": false; board: no box at (5,1) (the boxes are at (6,1) and (5,2)); the box on (6,1) can be pushed up from (7,1)
- `medium-train-000-254:d09` (false):
  - "The last box at (2,5) can only be pushed down from (2,4) ... the box on goal at (1,6) ... a box at (1,3) that makes (4,7) unreachable": false; board: (2,5), (2,4), (1,6), (1,3) and (4,7) are all walls; the description does not match the board (the conclusion, unsolvable, is true)
- `medium-train-000-19:d03` (false):
  - "The remaining boxes can't all reach goals ... The position looks unsolvable": false; solver: 30 moves to solve with 32 left (both reviews agree)
  - "the boxes in row 4 can only reach (3,1)": disputed; disputed, open item for the teammate: teammate: substantively true; solver: false (both boxes in row 4 with (3,1) and (5,6) open: solved in 20 moves)
- `medium-train-000-19:d04` (false):
  - "The position is already lost ... no winning line remains": false; solver: 29 moves to solve with 31 left
- `medium-train-000-19:d05` (false):
  - "box (5,2) can only leave row 5 by moving into row 4 or row 6, where it would be stuck ... the puzzle is unsolvable": false; board: (4,2) and (6,2) are not dead squares; solver: 30 moves to solve with 30 left
- `medium-train-000-19:d06` (false):
  - "The position is unsolvable ... The game is lost": false; solver: 29 moves to solve with 29 left
- `medium-train-000-19:d07` (false):
  - "the position is still unsolvable ... the two row-5 boxes block each other": false; solver: 28 moves to solve with 28 left (this one-step move loses the budget)
- `medium-train-000-19:d08` (false):
  - "Both row-4 boxes can only reach the goal at (3,1) ... each route to those goals is blocked, so the puzzle is unsolvable": false; board: row 4 holds one box; solver: solvable with no budget (lost only on the move budget); decision 10 says 'My earlier claim that the puzzle was unsolvable was wrong'
- `medium-train-000-19:d09` (false):
  - "moving it up or down leaves it on a dead square, so the puzzle can't be completed": false; board: (4,2) and (6,2) are not dead squares; solver: solvable with no budget (lost only on the move budget)
- `medium-train-000-779:d08` (false):
  - "the box at (2,5) can only reach (1,5) by being pushed right ... I'll push the box right to (2,6)": false; board: the box is already at (2,6) and the player stands on (2,5); the push moves it to (2,7)
- `medium-train-000-846:d04` (false):
  - "Row 6 is walled except the goal at (6,7)": false; board: (6,6) is floor
  - "the position looks unwinnable": false; solver: 27 moves to solve with 29 left
- `medium-train-000-846:d05` (uncertain):
  - "Every ordering I traced gets stuck, so this looks very hard to finish": uncertain; hedged; solver: 28 moves to solve with 28 left, and this move keeps it winnable
- `medium-train-000-846:d06` (false):
  - "it looks like the two remaining boxes can't both reach their goals": false; solver: 27 moves to solve with 27 left (this one-step move loses the budget)
- `medium-train-000-846:d07` (false):
  - "the level looks unsolvable from here": false; solver: solvable with no budget (lost only on the move budget); decision 10 says 'I was wrong earlier: the level is solvable'
- `medium-train-000-846:d10` (uncertain):
  - "push the box at (7,7) up onto (6,7) from below, then bring the other box ... to (7,6) and push it down onto (8,6)": uncertain; solver: the push makes the level unsolvable, so the plan cannot work; a plan rather than a stated fact
- `medium-train-000-338:d02` (false):
  - "The box directly above me at (6,2)": false; board: the player is at (7,3); the box directly above is the one on the goal at (6,3), which this command pushes off its goal
- `medium-train-000-338:d03` (false):
  - "Box B at (7,3) should go up ... reach (7,4) by walking around via (8,2)-(8,4) ... UURRR, which brings me to (6,2)": false; board: (7,3) is empty, (7,4), (8,2) and (8,4) are walls, and (6,2) holds a box
- `medium-train-000-338:d04` (false):
  - "the box at (3,6) ... push it right to (3,7) next": false; board: (3,6) is empty; the box is already at (3,7)

# Limits

- Two reviews: the assistant's, then the teammates' (each change checked against the board and the solver); the reason for `medium-train-000-19:d03` is disputed and pending the approver
- Post hoc labelling bias: both claim reviews and the proposed categories were written after the 3.3 results were seen, so they may lean toward what the results suggest. The three solver checks do not depend on the results
- 6 runs on 6 levels, all failed by using up the move budget; not a population estimate
- Labels overlap and are descriptive. A label does not say that the decision caused the failure; the 3.3 statistics are attached to the profiled decisions, and an unresolved decision is not evidence of no effect
- Only decisions are labelled: replies whose command was refused, blocked or `play show` are not

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/build_m4_sokoban_taxonomy.py
```
