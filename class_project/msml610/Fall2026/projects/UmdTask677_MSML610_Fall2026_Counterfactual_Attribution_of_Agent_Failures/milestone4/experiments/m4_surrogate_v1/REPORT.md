# M4 Surrogate on the 48 Chess Decisions

- Design: `design.json`, sha256 `fcd11d3e51f5df2b...`, frozen before any fit
  - With exploratory amendment 1 (outcomes seen); as frozen, sha256 `11206d49495ed959...`
- API calls: 0; cost: $0
- A cheap screen for where to spend continuations, checked by leaving one starting position out; 48 decisions from 4 positions and 7 runs, so this is a feasibility check, not a generalization claim

# Headline

| Model | Features | Spearman (pooled) | 95% interval (runs) | Spearman, informative | MAE |
| :---- | :------- | ----------------: | :------------------ | --------------------: | --: |
| `zero` | - | n/a | n/a | n/a | 0.071 |
| `train_mean` | - | n/a | n/a | n/a | 0.085 |
| `step_line` | A | +0.06 | [-0.23, +0.42] | -0.21 | 0.084 |
| `ridge_A` | A | -0.09 | [-0.36, +0.07] | -0.35 | 0.085 |
| `tree_A` | A | -0.14 | [-0.44, +0.03] | -0.09 | 0.098 |
| `ridge_B` | B | -0.04 | [-0.33, +0.04] | -0.12 | 0.086 |
| `tree_B` | B | -0.14 | [-0.53, +0.00] | -0.11 | 0.114 |

- **No reliable surrogate is shown: every ranked model's pooled interval includes 0 or lies below it; the lowest error is `zero`'s**
- Informative decisions (not 0 wins in both arms): 17 of 48

## Paired Differences (Same Bootstrap Resamples)

| Difference | Point | 95% interval | Excludes 0 |
| :--------- | ----: | :----------- | :--------- |
| `spearman(ridge_A) - spearman(step_line)` | -0.144 | [-0.477, +0.059] | no |
| `spearman(ridge_B) - spearman(ridge_A)` | +0.054 | [-0.151, +0.169] | no |
| `spearman(tree_B) - spearman(tree_A)` | -0.001 | [-0.166, +0.105] | no |
| `mae(zero) - mae(train_mean)` | -0.015 | [-0.020, -0.009] | yes |
| `mae(step_line) - mae(train_mean)` | -0.002 | [-0.003, +0.000] | no |
| `mae(ridge_A) - mae(train_mean)` | -0.000 | [-0.002, +0.001] | no |
| `mae(tree_A) - mae(train_mean)` | +0.012 | [-0.001, +0.030] | no |
| `mae(ridge_B) - mae(train_mean)` | +0.000 | [-0.002, +0.004] | no |
| `mae(tree_B) - mae(train_mean)` | +0.029 | [+0.009, +0.051] | yes |

## Ranks of the 3 Holm-Resolved Decisions

| Model | m4 t0 s3 (of 9 / of 48) | m4 t0 s5 (of 9 / of 48) | m4 t1 s1 (of 9 / of 48) | In top 12 of 48 |
| :---- | ---: | ---: | ---: | ---: |
| `zero` | 5 / 24.5 | 5 / 24.5 | 5 / 24.5 | 0 of 3 |
| `train_mean` | 5 / 44 | 5 / 44 | 5 / 44 | 0 of 3 |
| `step_line` | 4 / 39 | 6 / 42 | 1.5 / 35.5 | 0 of 3 |
| `ridge_A` | 5 / 41 | 7 / 46 | 4 / 36 | 0 of 3 |
| `tree_A` | 5 / 39 | 5 / 39 | 5 / 39 | 0 of 3 |
| `ridge_B` | 5 / 41 | 7 / 45 | 2 / 37 | 0 of 3 |
| `tree_B` | 5 / 38 | 5 / 38 | 5 / 38 | 0 of 3 |

- Ties get their average rank; a constant model puts every decision at rank 5 of 9 and 24.5 of 48

## Per Held-Out Position

| Model | krk-m3-1 | krk-m4-1 | krk-m6-1 | krk-m8-1 |
| :---- | ---: | ---: | ---: | ---: |
| `step_line` | +0.70 | -0.17 | -0.12 | +0.40 |
| `ridge_A` | +0.19 | -0.47 | -0.38 | -0.08 |
| `tree_A` | -0.55 | n/a | n/a | -0.04 |
| `ridge_B` | -0.17 | -0.26 | -0.25 | -0.15 |
| `tree_B` | -0.67 | n/a | +0.00 | -0.27 |

# Label Stability (the Ceiling for Any Surrogate)

| Check | Decisions | Spearman of the two label sets | Mean abs. difference | Same sign (informative in both) |
| :---- | --------: | -----------------------------: | -------------------: | :------------------------------ |
| M2 vs fresh M3 (`m3_confirm_v1`) | 13 | +0.91 | 0.077 | 7 of 8 |
| M2 vs M2 repeat (`stability_profiles.csv`) | 17 | +0.83 | 0.055 | 5 of 6 |

| Model | Spearman vs fresh M3 (13) | vs M2 on the same 13 | vs M2 repeat (17) | vs M2 on the same 17 |
| :---- | ---: | ---: | ---: | ---: |
| `step_line` | -0.19 | -0.16 | +0.18 | -0.06 |
| `ridge_A` | -0.12 | -0.26 | +0.05 | -0.07 |
| `tree_A` | -0.33 | -0.24 | -0.21 | -0.16 |
| `ridge_B` | -0.08 | -0.14 | +0.05 | -0.02 |
| `tree_B` | -0.33 | -0.24 | -0.14 | -0.04 |

# Cross-Policy Ranking Check (Effort High, 8 Decisions)

- Medium-effort vs high-effort labels: Spearman +0.77

| Model | Spearman vs high-effort G | vs medium-effort G (same 8) |
| :---- | ---: | ---: |
| `step_line` | -0.38 | -0.64 |
| `ridge_A` | -0.53 | -0.55 |
| `tree_A` | -0.55 | -0.40 |
| `ridge_B` | -0.44 | -0.47 |
| `tree_B` | -0.52 | -0.40 |

# Reply-Time Features (Set B)

- Computed after the reply is generated, before its command runs: `reply_move_is_rook`, `reply_move_gives_check`, `reply_claim_made`, `reply_claim_false`
- Counts over 48: `reply_move_is_rook` 28, `reply_move_gives_check` 13, `reply_claim_made` 43, `reply_claim_false` 8
- Agreement with the M3 false-claim annotations: 8 of 8 flagged by both; patterns only 0; M3 only 0
- The two `krk-m4-1` first decisions (trial 0 and trial 1) have identical set A features: True; G -0.33 and +0.37

# Exploratory Amendment 1 (Outcomes Seen, Not Confirmatory)

- Added after the frozen results above were seen; reported next to them, never instead of them
- (a) Rule: score = `reply_claim_false`, no fitting. The patterns behind it were written after reading these replies (handicap 2)
  - Pooled Spearman +0.16 [-0.09, +0.44]; resolved decisions in the top 12 of 48: 2 of 3
  - Ranks within `krk-m4-1` (of 9): m4 t0 s3 2, m4 t0 s5 6.5, m4 t1 s1 2
- (b) Within each failed run (how a screen would be used): Spearman between score and G inside each run, mean over runs where both vary

| Score | Mean within-run Spearman | 95% interval (runs) | Runs | m4 t0 s3 rank in run | m4 t0 s5 rank in run | m4 t1 s1 rank in run |
| :---- | ---: | :--- | ---: | ---: | ---: | ---: |
| `step_line` | +0.28 | [-0.19, +0.68] | 5 | 3 of 8 | 5 of 8 | 1 of 1 |
| `ridge_A` | -0.13 | [-0.41, +0.13] | 5 | 4 of 8 | 6 of 8 | 1 of 1 |
| `tree_A` | -0.40 | [-0.59, -0.05] | 3 | 4.5 of 8 | 4.5 of 8 | 1 of 1 |
| `ridge_B` | -0.25 | [-0.41, -0.13] | 5 | 4 of 8 | 6 of 8 | 1 of 1 |
| `tree_B` | -0.42 | [-0.71, -0.09] | 4 | 4.5 of 8 | 4.5 of 8 | 1 of 1 |
| `false_claim_rule` | +0.04 | [-0.20, +0.32] | 5 | 1.5 of 8 | 5.5 of 8 | 1 of 1 |

- `m4 t1 s1` is the only decision of its run, so its rank in run is always 1 of 1

# Limits

- **Handicap 1: all 3 resolved decisions are in `krk-m4-1`**: the fold that scores them trains on the other 3 positions, which have no resolved decision, so the models learn harm only from unresolved, smaller gains
- **Handicap 2: the claim patterns of set B were written after reading these 48 replies and the M3 labels**: their agreement with M3 and any gain of B over A are optimistic in sample; a new task family or new runs are the real test
- 4 positions and 7 runs: the run bootstrap has only 7 clusters and holds predictions fixed, so intervals are rough and miss refit noise
- Most labels sit at the floor (0 of 30 in both arms); a floor is uninformative, not a zero effect, so the pooled Spearman is dominated by ties
- Labels are for Haiku 5.5 at default effort; at effort high the gains change size (M3), so check the screen against the policy it will be used with

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_surrogate.py
```
