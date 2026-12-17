# M3 confirmation: fresh repair gains for Haiku 5.5 and Haiku 4.5

1256 of 1260 continuations completed (Haiku 4.5 478, Haiku 5.5 778). Analysis as frozen in the manifest. G = P(win | re-decide) - P(win | keep original reply), in percentage points; Newcombe 95% intervals; Holm within each model family. A decision with no wins (or all wins) in both arms is uninformative for that model.

## Haiku 5.5

| Decision | Keep | Re-decide | G (pp) | 95% interval | Holm p | Informative |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| `krk-m4-1_trial0_step003` | 8/30 | 27/30 | +63 | [+40, +77] | 1.24e-05 | yes |
| `krk-m4-1_trial0_step005` | 0/30 | 16/30 | +53 | [+33, +70] | 2.33e-05 | yes |
| `krk-m4-1_trial1_step001` | 0/30 | 10/30 | +33 | [+15, +51] | 0.00877 | yes |
| `krk-m4-1_trial0_step001` | 25/30 | 15/30 | -33 | [-53, -10] | 0.114 | yes |
| `krk-m6-1_trial0_step001` | 7/30 | 5/30 | -7 | [-27, +14] | 1 | yes |
| `krk-m3-1_trial0_step001` | 0/30 | 7/30 | +23 | [+7, +41] | 0.105 | yes |
| `krk-m3-1_trial0_step003` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |
| `krk-m8-1_trial0_step003` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |
| `krk-m4-1_trial0_step002` | 23/30 | 20/30 | -10 | [-31, +12] | 1 | yes |
| `krk-m4-1_trial0_step004` | 10/30 | 12/30 | +7 | [-17, +29] | 1 | yes |
| `krk-m4-1_trial0_step006` | 0/30 | 0/29 | +0 | [-11, +12] | 1 | no |
| `krk-m4-1_trial0_step007` | 0/30 | 0/29 | +0 | [-11, +12] | 1 | no |
| `krk-m4-1_trial0_step008` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |

## Haiku 4.5

| Decision | Keep | Re-decide | G (pp) | 95% interval | Holm p | Informative |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| `krk-m4-1_trial0_step003` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |
| `krk-m4-1_trial0_step005` | 0/30 | 1/29 | +3 | [-8, +17] | 1 | yes |
| `krk-m4-1_trial1_step001` | 0/30 | 0/29 | +0 | [-11, +12] | 1 | no |
| `krk-m4-1_trial0_step001` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |
| `krk-m6-1_trial0_step001` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |
| `krk-m3-1_trial0_step001` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |
| `krk-m3-1_trial0_step003` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |
| `krk-m8-1_trial0_step003` | 0/30 | 0/30 | +0 | [-11, +11] | 1 | no |

## Cross-model comparison (8 transfer decisions)

D = G(Haiku 4.5) - G(Haiku 5.5), Wald 95% interval, descriptive. Significance in one model and not the other is not a measured difference; only a D interval excluding 0 is.

| Decision | G 4.5 (pp) | G 5.5 (pp) | D (pp) | 95% interval | Informative in both |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `krk-m4-1_trial0_step003` | +0 | +63 | -63 | [-82, -44] | no |
| `krk-m4-1_trial0_step005` | +3 | +53 | -50 | [-69, -31] | yes |
| `krk-m4-1_trial1_step001` | +0 | +33 | -33 | [-50, -16] | no |
| `krk-m4-1_trial0_step001` | +0 | -33 | +33 | [+11, +56] | no |
| `krk-m6-1_trial0_step001` | +0 | -7 | +7 | [-14, +27] | no |
| `krk-m3-1_trial0_step001` | +0 | +23 | -23 | [-38, -8] | no |
| `krk-m3-1_trial0_step003` | +0 | +0 | +0 | [+0, +0] | no |
| `krk-m8-1_trial0_step003` | +0 | +0 | +0 | [+0, +0] | no |

Informative in both models: 1 of 8; sign agreement among them: 1. Spearman correlation of G: 0.415. Mean |D|: +26 pp. Decisions with a measured difference: `krk-m4-1_trial0_step003`, `krk-m4-1_trial0_step005`, `krk-m4-1_trial1_step001`, `krk-m4-1_trial0_step001`, `krk-m3-1_trial0_step001`.

## Replication of the frozen M2 gains (Haiku 5.5)

| Decision | M2 G (pp) | M2 interval | M2 Holm p | Fresh G (pp) | Fresh interval | Fresh Holm p | Intervals overlap |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: | :--- |
| `krk-m4-1_trial0_step003` | +67 | [+43, +80] | 1.71e-05 | +63 | [+40, +77] | 1.24e-05 | yes |
| `krk-m4-1_trial0_step005` | +37 | [+18, +55] | 0.015 | +53 | [+33, +70] | 2.33e-05 | yes |
| `krk-m4-1_trial1_step001` | +37 | [+18, +55] | 0.015 | +33 | [+15, +51] | 0.00877 | yes |
| `krk-m4-1_trial0_step001` | -33 | [-53, -8] | 0.84 | -33 | [-53, -10] | 0.114 | yes |
| `krk-m6-1_trial0_step001` | -20 | [-38, -2] | 1 | -7 | [-27, +14] | 1 | yes |
| `krk-m3-1_trial0_step001` | +3 | [-13, +20] | 1 | +23 | [+7, +41] | 0.105 | yes |
| `krk-m3-1_trial0_step003` | +0 | [-11, +11] | 1 | +0 | [-11, +11] | 1 | yes |
| `krk-m8-1_trial0_step003` | +0 | [-11, +11] | 1 | +0 | [-11, +11] | 1 | yes |
| `krk-m4-1_trial0_step002` | -30 | [-49, -7] | 0.876 | -10 | [-31, +12] | 1 | yes |
| `krk-m4-1_trial0_step004` | -17 | [-38, +7] | 1 | +7 | [-17, +29] | 1 | yes |
| `krk-m4-1_trial0_step006` | +0 | [-11, +11] | 1 | +0 | [-11, +12] | 1 | yes |
| `krk-m4-1_trial0_step007` | +0 | [-11, +11] | 1 | +0 | [-11, +12] | 1 | yes |
| `krk-m4-1_trial0_step008` | +0 | [-11, +11] | 1 | +0 | [-11, +11] | 1 | yes |

## Cost

| Ledger status | Requests | USD |
| :--- | ---: | ---: |
| reserved | 4 | 2.3250 |
| settled | 3718 | 10.4867 |
| uncertain_maximum_retained | 4 | 1.9900 |
| total against the $45 cap | | 14.8017 |
