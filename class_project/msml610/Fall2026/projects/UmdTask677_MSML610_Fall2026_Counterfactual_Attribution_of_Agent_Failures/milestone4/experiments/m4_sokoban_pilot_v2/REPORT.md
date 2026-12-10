# M4 Stage 3.1b: Second Sokoban Pilot

- Design sha256 `376e5f66e2a8f71b...`, frozen before any outcome; cap $4.00; Haiku 5.5, default effort, max_tokens 64,000
- Games: 24 completed of 24; 22 with no truncated reply
- Ledger: $0.9576 for 394 requests; within the cap: True

# Endings

- Truncated reply: the reply reached the output-token limit with no command (the thinking used the whole budget). This is a harness limit, not an agent decision
- Truncated game: ended by 3 format errors in a row, at least one of them a truncated reply

| Ending | Games |
| :----- | ----: |
| solved | 10 |
| dead square | 1 |
| move budget used up | 13 |

- Truncated replies: 3 in 2 games; replies at the 64,000-token limit: 3 of 394
- Output tokens per reply: median 1876.5; below the limit, median 1858 and max 61583
- Seconds per call (mean over games): 11.3833

# Failures per Slack

The frozen rule is applied only to games with no truncated reply.

| Slack | Games | Clean games | Clean solved | Clean failed | Clean failure rate | Wilson 95% |
| ----: | ----: | ----------: | -----------: | -----------: | -----------------: | :--------- |
| +2 | 8 | 8 | 1 | 7 | 0.875 | [0.53, 0.98] |
| +4 | 8 | 6 | 4 | 2 | 0.333 | [0.10, 0.70] |
| +6 | 8 | 8 | 4 | 4 | 0.5 | [0.21, 0.79] |

- **Frozen slack rule: failure rate in [1/3, 2/3] among games without a truncated reply**
- **Chosen slack: +6**
- Side of the band [1/3, 2/3], clean games: +2 above the band (too hard); +4 in the band; +6 in the band
- Excluding truncated games is not neutral: if harder levels make the model think longer, the clean games lean toward the easier ones

# Cost

- Per game: mean $0.0399, max $0.0986; clean games: mean $0.0346
- Calls per game: mean 16.4167; clean games: mean 15.6364, max 45
- Per request: $0.00243

# Chess Comparison

| Run | Effort | max_tokens | Replies at the limit |
| :-- | :----- | ---------: | -------------------: |
| M1 chess (Haiku 5.5) | default | 16,000 | 1 of 2,551 |
| M3 effort screen (high) | high | 32,000 | 24 of 729 |
| M3 effort confirmation (high) | high | 64,000 | 19 of 2,194 |
| This pilot (Sokoban) | default | 64,000 | 3 of 394 |

- M1 chess replies: median 1,500 output tokens, 99th percentile 6,997

# Decisions per Game (at most 5 steps per command)

- Calls per solved game: mean 9.4, median 9.0, max 15; per failed game: mean 21.4286, max 45
- Replies above 16,000 output tokens (cut at pilot 1's and chess's limit): 25
- Over-long commands refused by the cap: 8 in 8 games; `play show` commands: 32
- Winnable decisions per failed game (move commands up to and including the pivot): [2, 2, 6, 6, 5, 2, 4, 1, 1, 2, 3, 2, 2, 2]; M2 chess failed runs: [2, 2, 5, 1, 5, 3, 5]
- Pilot 1 (no cap, max_tokens 16,000): mean $0.0190 per game; estimated $0.0241 under this cap; clean failure rates +10 0.2, +20 0.167

# Games

| Job | Optimal | Budget | Ending | Truncated | Calls | Commands | Moves | Cost |
| :-- | ------: | -----: | :----- | --------: | ----: | -------: | ----: | ---: |
| `medium-train-000-638:slack02:rep00` | 37 | 39 | move budget used up | 0 | 29 | 28 | 39 | $0.0385 |
| `medium-train-000-638:slack04:rep00` | 37 | 41 | solved | 0 | 11 | 9 | 37 | $0.0099 |
| `medium-train-000-638:slack06:rep00` | 37 | 43 | move budget used up | 0 | 45 | 31 | 43 | $0.0663 |
| `medium-train-000-734:slack02:rep00` | 37 | 39 | move budget used up | 0 | 22 | 20 | 39 | $0.0862 |
| `medium-train-000-734:slack04:rep00` | 37 | 41 | move budget used up | 0 | 14 | 13 | 41 | $0.0766 |
| `medium-train-000-734:slack06:rep00` | 37 | 43 | solved | 0 | 9 | 9 | 43 | $0.0567 |
| `medium-train-000-681:slack02:rep00` | 32 | 34 | move budget used up | 0 | 12 | 11 | 34 | $0.0199 |
| `medium-train-000-681:slack04:rep00` | 32 | 36 | solved | 0 | 7 | 7 | 32 | $0.0154 |
| `medium-train-000-681:slack06:rep00` | 32 | 38 | move budget used up | 0 | 13 | 12 | 38 | $0.0229 |
| `medium-train-000-362:slack02:rep00` | 35 | 37 | move budget used up | 0 | 11 | 11 | 37 | $0.0462 |
| `medium-train-000-362:slack04:rep00` | 35 | 39 | solved | 1 | 9 | 8 | 39 | $0.0969 |
| `medium-train-000-362:slack06:rep00` | 35 | 41 | solved | 0 | 9 | 9 | 41 | $0.0201 |
| `medium-train-000-178:slack02:rep00` | 40 | 42 | move budget used up | 0 | 27 | 22 | 42 | $0.0407 |
| `medium-train-000-178:slack04:rep00` | 40 | 44 | solved | 0 | 14 | 9 | 42 | $0.0227 |
| `medium-train-000-178:slack06:rep00` | 40 | 46 | solved | 0 | 15 | 12 | 44 | $0.0294 |
| `medium-train-000-278:slack02:rep00` | 30 | 32 | solved | 0 | 6 | 6 | 30 | $0.0094 |
| `medium-train-000-278:slack04:rep00` | 30 | 34 | solved | 0 | 6 | 6 | 30 | $0.0051 |
| `medium-train-000-278:slack06:rep00` | 30 | 36 | solved | 0 | 8 | 7 | 30 | $0.0077 |
| `medium-train-000-869:slack02:rep00` | 37 | 39 | move budget used up | 0 | 25 | 24 | 39 | $0.0572 |
| `medium-train-000-869:slack04:rep00` | 37 | 41 | move budget used up | 2 | 41 | 36 | 41 | $0.0986 |
| `medium-train-000-869:slack06:rep00` | 37 | 43 | dead square | 0 | 5 | 5 | 19 | $0.0378 |
| `medium-train-000-790:slack02:rep00` | 37 | 39 | move budget used up | 0 | 16 | 13 | 39 | $0.0400 |
| `medium-train-000-790:slack04:rep00` | 37 | 41 | move budget used up | 0 | 18 | 17 | 41 | $0.0344 |
| `medium-train-000-790:slack06:rep00` | 37 | 43 | move budget used up | 0 | 22 | 20 | 43 | $0.0190 |

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_sokoban_pilot.py --stage m4_sokoban_pilot_v2
```
