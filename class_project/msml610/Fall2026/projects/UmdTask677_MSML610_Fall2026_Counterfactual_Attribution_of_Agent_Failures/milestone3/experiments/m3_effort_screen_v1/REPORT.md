# M3 effort screen: Haiku 5.5 at effort high continuing Haiku 5.5 checkpoints

Descriptive screen, no multiplicity correction, no claim.

## Feasibility

| Check | Result |
| :--- | :--- |
| Jobs completed | 156 / 160 |
| Settled calls | 729 |
| Response model `claude-haiku-5-5` on every call | yes |
| Every call reserved under the effort policy | yes |
| Prefix, board and counters preserved on every fork | yes |
| Keep arm forced the original reply exactly once | yes |
| Re-decide arm forced no reply | yes |
| Longest reply, output tokens | 32000 of 32000 |
| Replies cut off at max_tokens | 24 of 729 |
| Settled cost | $2.1392 ($0.0137 per continuation) |
| Ledger total against the $8 cap | $4.9592 |

## Wins and repair gain (descriptive)

G = P(win | re-decide) - P(win | keep original reply), in percentage points, Newcombe 95% interval. High effort: up to 10 per arm (this screen; 4 jobs lost to a provider outage, not retried). Medium (default) effort: 30 per arm, fresh continuations from m3_confirm_v1.

| Decision | High keep | High re-decide | High G | High 95% | Medium keep | Medium re-decide | Medium G | Medium 95% |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `krk-m4-1_trial0_step003` | 9/10 | 10/10 | +10 | [-19, +40] | 8/30 | 27/30 | +63 | [+40, +77] |
| `krk-m4-1_trial0_step005` | 0/10 | 7/10 | +70 | [+29, +89] | 0/30 | 16/30 | +53 | [+33, +70] |
| `krk-m4-1_trial1_step001` | 0/10 | 7/10 | +70 | [+29, +89] | 0/30 | 10/30 | +33 | [+15, +51] |
| `krk-m4-1_trial0_step001` | 8/9 | 8/10 | -9 | [-41, +26] | 25/30 | 15/30 | -33 | [-53, -10] |
| `krk-m6-1_trial0_step001` | 4/10 | 2/10 | -20 | [-52, +19] | 7/30 | 5/30 | -7 | [-27, +14] |
| `krk-m3-1_trial0_step001` | 2/9 | 4/10 | +18 | [-22, +51] | 0/30 | 7/30 | +23 | [+7, +41] |
| `krk-m3-1_trial0_step003` | 0/9 | 0/9 | +0 | [-30, +30] | 0/30 | 0/30 | +0 | [-11, +11] |
| `krk-m8-1_trial0_step003` | 0/10 | 2/10 | +20 | [-11, +51] | 0/30 | 0/30 | +0 | [-11, +11] |

Overall wins at high effort: keep 23/77, re-decide 40/79. Game endings: checkmate 63, fifty_move_rule 56, insufficient_material 36, unfinished 1.

## Go rule (frozen)

A decision is informative for the high-effort policy unless both arms are 0/10 (floor) or both 10/10 (ceiling). The policy goes to a confirmation of the transfer if at least 4 of the 8 decisions are informative.

Informative decisions: 7 of 8. Go: yes.
