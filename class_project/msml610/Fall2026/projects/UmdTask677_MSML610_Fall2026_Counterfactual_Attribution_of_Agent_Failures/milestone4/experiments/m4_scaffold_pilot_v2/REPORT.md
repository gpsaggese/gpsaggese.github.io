# M4 Phase 4a v2: Chess Scaffold Re-Pilot

- Design sha256 `eb774c45ee8177c5...`, frozen before any outcome; cap $2.00; Haiku 5.5, default effort, max_tokens 16,000 in both arms
- Games: 10 completed of 10 (5 positions x 2 arms)
- Ledger: $0.0573 for 59 requests ({'settled': 59}); largest reply 14,380 output tokens

# Does the Scaffold Work Live

- `play replies` commands in the changed arm: 0 of 34 commands, in 0 of 5 games
- Help line in every changed-arm prompt: True; clock line in every changed-arm prompt: True
- Clock line under every board shown during play: 29 of 29 (the final position, after the game ends, has none by design)
- Baseline arm free of the scaffold: True
- v1 (same positions, without the added line): 0 `play replies` in 36 changed-arm commands; baseline 2/5 wins, $0.0049 per game; scaffold 3/5 wins, $0.0079 per game

# Arms (Descriptive Only)

Five games per arm cannot show a difference: these rows check the arms run as designed.

| Arm | Games | Wins | Endings | Calls per game | Cost per game | Replies at 16,000 | Step-limit hits | Format errors |
| :-- | ----: | ---: | :------ | -------------: | ------------: | ----------------: | --------------: | ------------: |
| baseline | 5 | 3 | checkmate 3, insufficient_material 2 | 5.0 | $0.0039 | 0 | 0 | 0 |
| scaffold | 5 | 2 | checkmate 2, fifty_move_rule 2, insufficient_material 1 | 6.8 | $0.0076 | 0 | 0 | 0 |

# Size Rule for 4b

- Mean cost per game over all 10 games: $0.0057; frozen threshold $0.015
- **Phase 4b runs 480 games**

# Games

| Job | Won | End | Calls | Step limit | `play replies` | Cost |
| :-- | :-- | :-- | ----: | ---------: | -------------: | ---: |
| `m4a-m2-1:baseline:rep00` | True | checkmate | 2 | 18 | 0 | $0.0009 |
| `m4a-m2-1:scaffold:rep00` | True | checkmate | 2 | 18 | 0 | $0.0012 |
| `m4a-m3-1:baseline:rep00` | True | checkmate | 4 | 20 | 0 | $0.0044 |
| `m4a-m3-1:scaffold:rep00` | False | insufficient_material | 3 | 20 | 0 | $0.0052 |
| `m4a-m4-1:baseline:rep00` | False | insufficient_material | 5 | 22 | 0 | $0.0038 |
| `m4a-m4-1:scaffold:rep00` | False | fifty_move_rule | 8 | 22 | 0 | $0.0083 |
| `m4a-m6-1:baseline:rep00` | True | checkmate | 7 | 26 | 0 | $0.0068 |
| `m4a-m6-1:scaffold:rep00` | True | checkmate | 9 | 26 | 0 | $0.0154 |
| `m4a-m8-1:baseline:rep00` | False | insufficient_material | 7 | 30 | 0 | $0.0035 |
| `m4a-m8-1:scaffold:rep00` | False | fifty_move_rule | 12 | 30 | 0 | $0.0078 |

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_scaffold_pilot.py --stage m4_scaffold_pilot_v2
```
