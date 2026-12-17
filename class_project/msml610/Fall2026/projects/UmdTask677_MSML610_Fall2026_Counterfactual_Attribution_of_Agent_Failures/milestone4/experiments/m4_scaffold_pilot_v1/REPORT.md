# M4 Phase 4a: Chess Scaffold Pilot

- Design sha256 `48faee21f634cf08...`, frozen before any outcome; cap $2.00; Haiku 5.5, default effort, max_tokens 16,000 in both arms
- Games: 10 completed of 10 (5 positions x 2 arms)
- Ledger: $0.0641 for 65 requests ({'settled': 65}); largest reply 9,293 output tokens

# Does the Scaffold Work Live

- `play replies` commands in the changed arm: 0 of 36 commands, in 0 of 5 games
- Help line in every changed-arm prompt: True; clock line in every changed-arm prompt: True
- Clock line under every board shown during play: 31 of 31 (the final position, after the game ends, has none by design)
- Baseline arm free of the scaffold: True

# Arms (Descriptive Only)

Five games per arm cannot show a difference: these rows check the arms run as designed.

| Arm | Games | Wins | Endings | Calls per game | Cost per game | Replies at 16,000 | Step-limit hits | Format errors |
| :-- | ----: | ---: | :------ | -------------: | ------------: | ----------------: | --------------: | ------------: |
| baseline | 5 | 2 | checkmate 2, fifty_move_rule 2, insufficient_material 1 | 5.8 | $0.0049 | 0 | 0 | 0 |
| scaffold | 5 | 3 | checkmate 3, fifty_move_rule 2 | 7.2 | $0.0079 | 0 | 0 | 0 |

# Size Rule for 4b

- Mean cost per game over all 10 games: $0.0064; frozen threshold $0.015
- **Phase 4b runs 480 games**

# Games

| Job | Won | End | Calls | Step limit | `play replies` | Cost |
| :-- | :-- | :-- | ----: | ---------: | -------------: | ---: |
| `m4a-m2-1:baseline:rep00` | False | fifty_move_rule | 6 | 18 | 0 | $0.0053 |
| `m4a-m2-1:scaffold:rep00` | True | checkmate | 2 | 18 | 0 | $0.0010 |
| `m4a-m3-1:baseline:rep00` | True | checkmate | 4 | 20 | 0 | $0.0063 |
| `m4a-m3-1:scaffold:rep00` | True | checkmate | 4 | 20 | 0 | $0.0073 |
| `m4a-m4-1:baseline:rep00` | False | fifty_move_rule | 8 | 22 | 0 | $0.0058 |
| `m4a-m4-1:scaffold:rep00` | False | fifty_move_rule | 8 | 22 | 0 | $0.0073 |
| `m4a-m6-1:baseline:rep00` | False | insufficient_material | 1 | 26 | 0 | $0.0010 |
| `m4a-m6-1:scaffold:rep00` | False | fifty_move_rule | 10 | 26 | 0 | $0.0155 |
| `m4a-m8-1:baseline:rep00` | True | checkmate | 10 | 30 | 0 | $0.0060 |
| `m4a-m8-1:scaffold:rep00` | True | checkmate | 12 | 30 | 0 | $0.0086 |

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_scaffold_pilot.py
```
