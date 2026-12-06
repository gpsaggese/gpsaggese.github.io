# M3 effort-transfer confirmation: Haiku 5.5 at effort high vs medium

## Feasibility

| Check | Result |
| :--- | :--- |
| Jobs completed | 479 / 480 |
| Settled calls | 2194 |
| Response model `claude-haiku-5-5` on every call | yes |
| Every call reserved under the frozen policy | yes |
| Prefix, board and counters preserved on every fork | yes |
| Keep arm forced the original reply exactly once | yes |
| Re-decide arm forced no reply | yes |
| Longest reply, output tokens | 64000 of 64000 |
| Replies cut off at max_tokens | 19 of 2194 |
| Settled cost | $7.4788 ($0.0156 per continuation) |
| Ledger total against the $15 cap | $8.2638 |

## Repair gain by setting

G = P(win | re-decide) - P(win | keep original reply), percentage points, Newcombe 95%. High effort: this stage, 30 per arm, Holm over 8. Medium (default) effort: fresh continuations from m3_confirm_v1, 30 per arm. D = G(high) - G(medium), Wald 95%.

| Decision | High keep | High re-decide | High G | High 95% | High Holm p | Medium G | Medium 95% | D | D 95% |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: | :--- |
| `krk-m4-1_trial0_step003` | 21/30 | 29/30 | +27 | [+8, +45] | 0.061 | +63 | [+40, +77] | -37 | [-63, -11] |
| `krk-m4-1_trial0_step005` | 0/30 | 25/30 | +83 | [+63, +93] | 4.4e-11 | +53 | [+33, +70] | +30 | [+8, +52] |
| `krk-m4-1_trial1_step001` | 0/30 | 25/30 | +83 | [+63, +93] | 4.4e-11 | +33 | [+15, +51] | +50 | [+28, +72] |
| `krk-m4-1_trial0_step001` | 28/30 | 24/30 | -13 | [-31, +5] | 1 | -33 | [-53, -10] | +20 | [-8, +48] |
| `krk-m6-1_trial0_step001` | 8/30 | 12/30 | +13 | [-10, +35] | 1 | -7 | [-27, +14] | +20 | [-11, +51] |
| `krk-m3-1_trial0_step001` | 2/29 | 15/30 | +43 | [+20, +61] | 0.0022 | +23 | [+7, +41] | +20 | [-5, +45] |
| `krk-m3-1_trial0_step003` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | +0 | [-11, +11] | +0 | [+0, +0] |
| `krk-m8-1_trial0_step003` | 0/30 | 2/30 | +7 | [-6, +21] | 1 | +0 | [-11, +11] | +7 | [-2, +16] |

Overall wins at high effort: keep 59/239, re-decide 132/240. Game endings: checkmate 191, fifty_move_rule 186, insufficient_material 102.

## Cross-setting summary (frozen, descriptive)

- Decisions compared: 8; informative in both settings: 6
- Same sign of G among those: 5 of 6
- Spearman correlation of G: 0.771
- Mean |D|: +23 pp
- Measured differences (D interval excludes 0): `krk-m4-1_trial0_step003`, `krk-m4-1_trial0_step005`, `krk-m4-1_trial1_step001`

Significance in one setting and not the other is not evidence of a difference; only a D interval that excludes 0 counts as a measured difference.
