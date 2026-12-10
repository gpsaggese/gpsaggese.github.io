# M4 Stage 3.2: Sokoban Natural Runs

- Design sha256 `d4d8c6ccd7d4ea54...`, frozen before any outcome; cap $6.00; Haiku 5.5, default effort, max_tokens 64,000
- Games: 30 completed of 30; 26 with no truncated reply
- Ledger: $1.2157 for 523 requests; within the cap: True

# Endings

- Truncated reply: the reply reached the output-token limit with no command (the thinking used the whole budget). This is a harness limit, not an agent decision
- Truncated game: ended by 3 format errors in a row, at least one of them a truncated reply

| Ending | Games |
| :----- | ----: |
| solved | 10 |
| dead square | 5 |
| move budget used up | 15 |

- Truncated replies: 5 in 4 games; replies at the 64,000-token limit: 5 of 523
- Output tokens per reply: median 1724; below the limit, median 1721.5 and max 63715
- Seconds per call (mean over games): 19.2138

# Failures per Slack

Clean games: games with no truncated reply.

| Slack | Games | Clean games | Clean solved | Clean failed | Clean failure rate | Wilson 95% |
| ----: | ----: | ----------: | -----------: | -----------: | -----------------: | :--------- |
| +6 | 30 | 26 | 10 | 16 | 0.615 | [0.42, 0.78] |

- The slack is fixed (no slack rule in this stage): +6, chosen by the second pilot's frozen rule
- All 4 truncated games failed: excluding them removes only failures, so the clean failure rate is biased low (certainly, not possibly)
- **Failure rate with truncated games counted as failures: 20 of 30 = 0.667, Wilson 95% [0.49, 0.81]**

# Cost

- Per game: mean $0.0405, max $0.1178; clean games: mean $0.0321
- Calls per game: mean 17.4333; clean games: mean 16.7308, max 46
- Per request: $0.00232

# Chess Comparison

| Run | Effort | max_tokens | Replies at the limit |
| :-- | :----- | ---------: | -------------------: |
| M1 chess (Haiku 5.5) | default | 16,000 | 1 of 2,551 |
| M3 effort screen (high) | high | 32,000 | 24 of 729 |
| M3 effort confirmation (high) | high | 64,000 | 19 of 2,194 |
| 3.2 natural runs | default | 64,000 | 5 of 523 |

- M1 chess replies: median 1,500 output tokens, 99th percentile 6,997

# Decisions per Game (at most 5 steps per command)

- Calls per solved game: mean 9.3, median 10.0, max 11; per failed game: mean 21.5, max 46
- Replies above 16,000 output tokens (cut at pilot 1's and chess's limit): 32
- Over-long commands refused by the cap: 6 in 6 games; `play show` commands: 24
- Winnable decisions per failed game (move commands up to and including the pivot): [3, 1, 3, 3, 1, 7, 2, 6, 2, 5, 4, 3, 1, 3, 3, 5, 4, 1, 3, 2]; M2 chess failed runs: [2, 2, 5, 1, 5, 3, 5]
- Second pilot (same policy and cap): mean $0.0399 per game; clean failure rates with Wilson 95%: +2 0.875 [0.53, 0.98]; +4 0.333 [0.10, 0.70]; +6 0.5 [0.21, 0.79]
- Caveat: in the second pilot +4 and +6 were both in the band and their intervals overlap widely; +6 is an operating point, not a measured difficulty step

# Failures

| Job | Ending | Pivot | Winnable decisions | Truncated | Eligible for 3.3 |
| :-- | :----- | ----: | -----------------: | --------: | :------- |
| `medium-train-000-376:slack06:rep00` | move budget used up | 3 | 3 | 0 | yes |
| `medium-train-000-65:slack06:rep00` | dead square | 1 | 1 | 0 | no |
| `medium-train-000-531:slack06:rep00` | move budget used up | 3 | 3 | 1 | no |
| `medium-train-000-254:slack06:rep00` | move budget used up | 3 | 3 | 0 | yes |
| `medium-train-000-965:slack06:rep00` | dead square | 1 | 1 | 0 | no |
| `medium-train-000-19:slack06:rep00` | move budget used up | 7 | 7 | 0 | yes |
| `medium-train-000-779:slack06:rep00` | move budget used up | 2 | 2 | 0 | yes |
| `medium-train-000-846:slack06:rep00` | move budget used up | 6 | 6 | 0 | yes |
| `medium-train-000-338:slack06:rep00` | move budget used up | 2 | 2 | 0 | yes |
| `medium-train-000-725:slack06:rep00` | move budget used up | 5 | 5 | 1 | no |
| `medium-train-000-305:slack06:rep00` | move budget used up | 4 | 4 | 0 | yes |
| `medium-train-000-149:slack06:rep00` | dead square | 3 | 3 | 0 | yes |
| `medium-train-000-646:slack06:rep00` | move budget used up | 1 | 1 | 0 | no |
| `medium-train-000-231:slack06:rep00` | dead square | 3 | 3 | 2 | no |
| `medium-train-000-123:slack06:rep00` | move budget used up | 3 | 3 | 0 | yes |
| `medium-train-000-253:slack06:rep00` | move budget used up | 5 | 5 | 1 | no |
| `medium-train-000-129:slack06:rep00` | move budget used up | 4 | 4 | 0 | yes |
| `medium-train-000-786:slack06:rep00` | move budget used up | 1 | 1 | 0 | no |
| `medium-train-000-680:slack06:rep00` | move budget used up | 3 | 3 | 0 | yes |
| `medium-train-000-36:slack06:rep00` | dead square | 2 | 2 | 0 | yes |

# Stage 3.3 Selection (Rule Frozen in This Manifest)

- Eligible failed games: 12; selected: 6; decisions: 20; continuations: 400 (10 per arm)
- Stage 3.3 may run (at least 4 eligible games): yes

| Game | Pivot | Winnable decisions | Profiled decisions |
| :--- | ----: | -----------------: | :----------------- |
| `medium-train-000-376:slack06:rep00` | 3 | 3 | [1, 2, 3] |
| `medium-train-000-254:slack06:rep00` | 3 | 3 | [1, 2, 3] |
| `medium-train-000-19:slack06:rep00` | 7 | 7 | [3, 4, 5, 6, 7] |
| `medium-train-000-779:slack06:rep00` | 2 | 2 | [1, 2] |
| `medium-train-000-846:slack06:rep00` | 6 | 6 | [2, 3, 4, 5, 6] |
| `medium-train-000-338:slack06:rep00` | 2 | 2 | [1, 2] |

Not eligible:
- `medium-train-000-65:slack06:rep00`: fewer than 2 winnable decisions
- `medium-train-000-531:slack06:rep00`: a truncated reply
- `medium-train-000-965:slack06:rep00`: fewer than 2 winnable decisions
- `medium-train-000-725:slack06:rep00`: a truncated reply
- `medium-train-000-646:slack06:rep00`: fewer than 2 winnable decisions
- `medium-train-000-231:slack06:rep00`: a truncated reply
- `medium-train-000-253:slack06:rep00`: a truncated reply
- `medium-train-000-786:slack06:rep00`: fewer than 2 winnable decisions

# Games

| Job | Optimal | Budget | Ending | Truncated | Calls | Commands | Moves | Cost |
| :-- | ------: | -----: | :----- | --------: | ----: | -------: | ----: | ---: |
| `medium-train-000-376:slack06:rep00` | 36 | 42 | move budget used up | 0 | 33 | 29 | 42 | $0.0466 |
| `medium-train-000-161:slack06:rep00` | 40 | 46 | solved | 0 | 10 | 10 | 43 | $0.0457 |
| `medium-train-000-213:slack06:rep00` | 35 | 41 | solved | 0 | 10 | 10 | 41 | $0.0136 |
| `medium-train-000-65:slack06:rep00` | 30 | 36 | dead square | 0 | 1 | 1 | 3 | $0.0025 |
| `medium-train-000-270:slack06:rep00` | 36 | 42 | solved | 0 | 10 | 9 | 36 | $0.0383 |
| `medium-train-000-531:slack06:rep00` | 39 | 45 | move budget used up | 1 | 17 | 15 | 45 | $0.1025 |
| `medium-train-000-254:slack06:rep00` | 39 | 45 | move budget used up | 0 | 30 | 28 | 45 | $0.0422 |
| `medium-train-000-965:slack06:rep00` | 38 | 44 | dead square | 0 | 15 | 11 | 35 | $0.0299 |
| `medium-train-000-19:slack06:rep00` | 36 | 42 | move budget used up | 0 | 20 | 17 | 42 | $0.0372 |
| `medium-train-000-779:slack06:rep00` | 37 | 43 | move budget used up | 0 | 14 | 12 | 43 | $0.0627 |
| `medium-train-000-846:slack06:rep00` | 38 | 44 | move budget used up | 0 | 27 | 27 | 44 | $0.0662 |
| `medium-train-000-338:slack06:rep00` | 31 | 37 | move budget used up | 0 | 15 | 14 | 37 | $0.0140 |
| `medium-train-000-236:slack06:rep00` | 40 | 46 | solved | 0 | 10 | 10 | 40 | $0.0123 |
| `medium-train-000-485:slack06:rep00` | 35 | 41 | solved | 0 | 8 | 8 | 35 | $0.0093 |
| `medium-train-000-725:slack06:rep00` | 37 | 43 | move budget used up | 1 | 30 | 28 | 43 | $0.0684 |
| `medium-train-000-305:slack06:rep00` | 37 | 43 | move budget used up | 0 | 14 | 13 | 43 | $0.0659 |
| `medium-train-000-149:slack06:rep00` | 37 | 43 | dead square | 0 | 3 | 3 | 12 | $0.0061 |
| `medium-train-000-116:slack06:rep00` | 33 | 39 | solved | 0 | 10 | 10 | 38 | $0.0497 |
| `medium-train-000-646:slack06:rep00` | 39 | 45 | move budget used up | 0 | 46 | 45 | 45 | $0.0394 |
| `medium-train-000-231:slack06:rep00` | 36 | 42 | dead square | 2 | 6 | 4 | 16 | $0.1178 |
| `medium-train-000-123:slack06:rep00` | 40 | 46 | move budget used up | 0 | 17 | 17 | 46 | $0.0275 |
| `medium-train-000-596:slack06:rep00` | 30 | 36 | solved | 0 | 8 | 8 | 34 | $0.0049 |
| `medium-train-000-482:slack06:rep00` | 39 | 45 | solved | 0 | 11 | 11 | 45 | $0.0138 |
| `medium-train-000-253:slack06:rep00` | 37 | 43 | move budget used up | 1 | 35 | 24 | 43 | $0.0915 |
| `medium-train-000-137:slack06:rep00` | 37 | 43 | solved | 0 | 8 | 8 | 39 | $0.0350 |
| `medium-train-000-129:slack06:rep00` | 30 | 36 | move budget used up | 0 | 22 | 22 | 36 | $0.0506 |
| `medium-train-000-841:slack06:rep00` | 31 | 37 | solved | 0 | 8 | 8 | 31 | $0.0079 |
| `medium-train-000-786:slack06:rep00` | 35 | 41 | move budget used up | 0 | 39 | 30 | 41 | $0.0352 |
| `medium-train-000-680:slack06:rep00` | 37 | 43 | move budget used up | 0 | 31 | 29 | 43 | $0.0348 |
| `medium-train-000-36:slack06:rep00` | 36 | 42 | dead square | 0 | 15 | 14 | 36 | $0.0443 |

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_sokoban_pilot.py --stage m4_sokoban_runs_v1
```
