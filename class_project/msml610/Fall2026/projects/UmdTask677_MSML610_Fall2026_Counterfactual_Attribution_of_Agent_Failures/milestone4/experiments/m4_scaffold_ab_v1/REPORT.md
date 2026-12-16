# M4 Phase 4b: Chess Scaffold A/B Test

- Design sha256 `16d9f913606d8cf3...`, frozen before any outcome; cap $10.00; 4 workers; Haiku 5.5, default effort, max_tokens 16,000 in both arms
- Games: 480 completed of 480 (120 unseen positions x 2 arms x 2)
- Ledger: $2.6572 for 2959 requests ({'settled': 2959}); within the cap: True

# What the Arms Test

- Baseline: the unchanged chess environment and agent config
- Changed arm: a clock line under every board (White's moves left before the fifty-move rule), the help text for `play replies <move>`, and one task line suggesting it before critical moves
- The agent ran `play replies` once in 1,494 changed-arm commands (1 of 240 games). The changed arm therefore tests the clock line plus an offered but rarely used verification tool: a difference cannot be attributed to F1

# Primary Result: Win Rate per Arm

| Arm | Games | Wins | Win rate | Wilson 95% |
| :-- | ----: | ---: | -------: | :--------- |
| baseline | 240 | 82 | 34.2% | [28.5%, 40.4%] |
| scaffold | 240 | 96 | 40.0% | [34.0%, 46.3%] |

- **Difference (changed arm - baseline): +5.8 pp, Newcombe 95% [-2.8, +14.3] pp; Fisher exact two-sided p = 0.2192**
- The test treats the two games on each position as independent; the paired check below does not
- **The interval includes 0: no win-rate improvement is shown.** Effects up to the interval's upper end (+14.3 pp) are not ruled out

# Paired Check over Positions

- 120 positions: changed arm better on 31, baseline better on 22, tied on 67 (wins out of 2 per arm)
- Exact sign test over the 53 positions that differ: two-sided p = 0.2717

# Finding: the Agent Did Not Use the Verification Tool

- `play replies` in the changed arm: 1 of 1,494 commands, in 1 of 240 games (mean 0.0042 per game)
- `m4b-m3-7:scaffold:rep01`: `play replies Rd2+` (exit code 0); the game ended by fifty_move_rule, not won
- The agent did not use the verification tool when offered, even with a hint: 0 of 36 commands in the 4a pilot, 0 of 34 in the re-pilot that added the task line, and 1 of 1,494 here
- The scaffold reached the agent: help line in every changed-arm prompt: True; clock line under 1253 of 1253 boards shown during play; baseline free of the scaffold: True

# Secondary Measures (Descriptive and Exploratory)

None of these was a frozen test: no p-values, and no claim rests on them.

| Arm | Endings | Calls per game | Cost per game | Step-limit hits | Replies at 16,000 | Format errors |
| :-- | :------ | -------------: | ------------: | --------------: | ----------------: | ------------: |
| baseline | checkmate 82, fifty_move_rule 84, insufficient_material 74 | 6.1042 | $0.0052 | 0 | 0 | 0 |
| scaffold | checkmate 96, fifty_move_rule 88, insufficient_material 56 | 6.225 | $0.0059 | 0 | 0 | 0 |

- Endings: `insufficient_material` means White lost the rook. The difference in lost rooks between the arms is descriptive and exploratory, not a tested result

Win rate per difficulty bin (descriptive and exploratory: 24 positions x 2 games per arm, not powered for per-bin claims; no test):

| Bin | DTZ | Baseline | Changed arm |
| :-- | --: | -------: | ----------: |
| m2 | 3 | 29/48 | 34/48 |
| m3 | 5 | 21/48 | 25/48 |
| m4 | 7 | 18/48 | 24/48 |
| m6 | 11 | 9/48 | 9/48 |
| m8 | 15 | 5/48 | 4/48 |

# Future Work

- Stronger forms of F1 that do not rely on the agent choosing the tool: show Black's replies to the candidate move automatically, or make one check a required step before each move

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_scaffold_ab.py
```
