# Review Agreement: M4 Sokoban Taxonomy (Stage 3.4)

- First review: assistant (Claude), single review of all public replies; not Linu
- Second review: teammates (second review, relayed by Aahan on 2026-12-09); seen before it: the 3.3 results and the first review
- Checks: the assistant checked every proposal against the replies, the replayed boards and the exact solver before any change
- False-claim label: same on 126 of 127 decisions; changed on `medium-train-000-376:d13`
- Uncertain flag: same on 126 of 127
- Categories added: `medium-train-000-19:d08` (resignation_after_budget), `medium-train-000-19:d09` (resignation_after_budget), `medium-train-000-846:d07` (resignation_after_budget)

## Items

### F1: agreed

- Proposal: 376:d13: the agent wrote (3,7)/(3,6) but meant (7,3)/(6,3), a coordinate typo (it names them correctly in the other 20 decisions of that run); remove the false-claim label
- Check: All four cells of the reply, (3,7), (3,6), (3,8) and (3,5), are the row/column swap of (7,3), (6,3), (8,3) and (5,3), and the same argument, with those cells, is written correctly in 18 other decisions of the run (d06-d12 and d14-d24; the proposal says 20, but d01-d05 discuss other boxes and d25-d29 name no cell). Read with the transposition, the claim matches the board
- `medium-train-000-376:d13`: false claim in the first review: yes; in the second: no; categories added: none

### F2: disputed: label kept, reason open

- Proposal: 19:d03: the label stays (the solvability claim is false), but the reason changes: the 'row 4 boxes can only reach (3,1)' claim is substantively true
- Check: Both views are recorded. The label stays either way, because the solvability claim is false (the solver wins in 30 moves with 32 left). The first review's reason ('row 4 holds one box') is dropped as weak, since the agent's plural can include (5,2) once pushed up
- View, teammate: the 'boxes in row 4 can only reach (3,1)' claim is substantively true
- View, solver: the claim is false: from the board before decision 3 (player at (6,1)), steps U U R push (4,2) right, L D D R U push (5,2) up into row 4, R R push (5,3) onto (5,5); the boxes are then at (4,2), (4,3), (5,5), (6,7) with goals (3,1) and (5,6) open, and the exact solver finishes in 20 more moves, so one row-4 box reaches (5,6) (pushed down from (3,2), then right along row 5)
- `medium-train-000-19:d03`: false claim in the first review: yes; in the second: yes; categories added: none

### F3: agreed

- Proposal: Report revisiting states (67 of 127) split into while winnable (9) and after the budget was already gone (58), noting that the harness gives no way to resign
- Check: 9 revisiting decisions came while the level was winnable within the moves left (all profiled, 3 pivots) and 58 after (13 still solvable without a budget, 45 unsolvable); 430 wasted steps, 38 of them while winnable. The agent's only commands are `play show` and `play move`, and a game ends only on a win, a dead-square push or the move budget running out, so a lost game cannot be ended early

### F4: agreed

- Proposal: 19:d08, 19:d09 and 846:d07 show the same behaviour as premature resignation and fall outside it only because of the budget line; report them as 8 + 3 with the rule stated
- Check: Rule: the reply says the level is unsolvable or lost, the command pushes no box, and the level is still solvable without a move budget. Exactly 8 decisions meet it while the level is also winnable within the moves left, and exactly 3 (19:d08, 19:d09, 846:d07) when it no longer is (338:d03 and d04 also have false claims and push no box, but do not say the level is lost). For these 3 the game was already lost on the budget, so the resignation cost nothing
- `medium-train-000-19:d08`: false claim in the first review: yes; in the second: yes; categories added: resignation_after_budget
- `medium-train-000-19:d09`: false claim in the first review: yes; in the second: yes; categories added: resignation_after_budget
- `medium-train-000-846:d07`: false claim in the first review: yes; in the second: yes; categories added: resignation_after_budget

## Open Items

- F2: For the teammate to check: replay the solver scenario (from the board before decision 3 (player at (6,1)), steps U U R push (4,2) right, L D D R U push (5,2) up into row 4, R R push (5,3) onto (5,5); the boxes are then at (4,2), (4,3), (5,5), (6,7) with goals (3,1) and (5,6) open, and the exact solver finishes in 20 more moves, so one row-4 box reaches (5,6) (pushed down from (3,2), then right along row 5)) and confirm or refute it; the approver keeps the item disputed until then (2026-12-09)

## How to Read This

This compares the teammates' review with one earlier assistant pass. It is not an inter-rater kappa, and agreement does not make either pass correct. Both reviews were written after the 3.3 results were seen. Both versions are kept; neither replaces the other.
