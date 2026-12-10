# M4 Stage 3.3b: Completing the Sokoban Blame Profiles

- Design sha256 `58cbcbaa54f1a3ef...`; it completes 3.3 (design `35e357f0`) with the 3.3 jobs that had no completed record, unchanged
- **Timing**: Specified before any 3.3b outcome but after 3.3's per-decision results were seen, so the completed analysis is not pre-specified in 3.3's sense; it is reported next to 3.3 as frozen, never instead of it
- Continuations: 78 completed of 78; 0 errors (not retried); 0 not run
- Ledger: $2.0486 ({'settled': {'requests': 1405, 'usd': 2.0486}}); cap $8.0; within the cap: True

# Per Decision: 3.3 as Frozen and Completed (3.3 + 3.3b)

| Decision | 3.3 n | 3.3 keep / re-decide | 3.3 G | 3.3 Holm p | Completed n | Keep / re-decide | G | Newcombe 95% | Fisher p | Holm p | Status |
| :------- | ----: | :------------------- | ----: | ---------: | ----------: | :--------------- | --: | :----------- | -------: | -----: | :----- |
| `medium-train-000-376:d01` | 9 | 3 / 2 | -0.11 | 1.000 | 10 | 3 / 2 | -0.10 | [-0.44, +0.26] | 1.000 | 1.000 |  |
| `medium-train-000-376:d02` | 8 | 1 / 3 | +0.25 | 1.000 | 10 | 1 / 4 | +0.30 | [-0.08, +0.60] | 0.303 | 1.000 |  |
| `medium-train-000-376:d03` (pivot) | 8 | 0 / 1 | +0.12 | 1.000 | 10 | 0 / 1 | +0.10 | [-0.19, +0.40] | 1.000 | 1.000 |  |
| `medium-train-000-254:d01` | 8 | 1 / 4 | +0.38 | 1.000 | 10 | 1 / 6 | +0.50 | [+0.08, +0.75] | 0.057 | 1.000 |  |
| `medium-train-000-254:d02` | 9 | 0 / 3 | +0.33 | 1.000 | 10 | 0 / 3 | +0.30 | [-0.04, +0.60] | 0.211 | 1.000 |  |
| `medium-train-000-254:d03` (pivot) | 9 | 0 / 1 | +0.11 | 1.000 | 10 | 0 / 1 | +0.10 | [-0.19, +0.40] | 1.000 | 1.000 |  |
| `medium-train-000-19:d03` | 7 | 0 / 0 | +0.00 | 1.000 | 10 | 0 / 0 | +0.00 | [-0.28, +0.28] | 1.000 | 1.000 | uninformative |
| `medium-train-000-19:d04` | 7 | 0 / 0 | +0.00 | 1.000 | 10 | 0 / 0 | +0.00 | [-0.28, +0.28] | 1.000 | 1.000 | uninformative |
| `medium-train-000-19:d05` | 7 | 0 / 0 | +0.00 | 1.000 | 10 | 0 / 0 | +0.00 | [-0.28, +0.28] | 1.000 | 1.000 | uninformative |
| `medium-train-000-19:d06` | 7 | 1 / 0 | -0.14 | 1.000 | 10 | 1 / 0 | -0.10 | [-0.40, +0.19] | 1.000 | 1.000 |  |
| `medium-train-000-19:d07` (pivot) | 8 | 0 / 0 | +0.00 | 1.000 | 10 | 0 / 0 | +0.00 | [-0.28, +0.28] | 1.000 | 1.000 | uninformative |
| `medium-train-000-779:d01` | 8 | 2 / 3 | +0.12 | 1.000 | 10 | 3 / 3 | +0.00 | [-0.36, +0.36] | 1.000 | 1.000 |  |
| `medium-train-000-779:d02` (pivot) | 7 | 0 / 3 | +0.43 | 1.000 | 10 | 0 / 4 | +0.40 | [+0.04, +0.69] | 0.087 | 1.000 |  |
| `medium-train-000-846:d02` | 8 | 3 / 1 | -0.25 | 1.000 | 10 | 5 / 1 | -0.40 | [-0.68, +0.00] | 0.141 | 1.000 |  |
| `medium-train-000-846:d03` | 8 | 2 / 3 | +0.12 | 1.000 | 10 | 2 / 4 | +0.20 | [-0.19, +0.52] | 0.628 | 1.000 |  |
| `medium-train-000-846:d04` | 8 | 1 / 3 | +0.25 | 1.000 | 10 | 1 / 4 | +0.30 | [-0.08, +0.60] | 0.303 | 1.000 |  |
| `medium-train-000-846:d05` | 8 | 1 / 3 | +0.25 | 1.000 | 10 | 2 / 3 | +0.10 | [-0.26, +0.44] | 1.000 | 1.000 |  |
| `medium-train-000-846:d06` (pivot) | 8 | 0 / 3 | +0.38 | 1.000 | 10 | 0 / 4 | +0.40 | [+0.04, +0.69] | 0.087 | 1.000 |  |
| `medium-train-000-338:d01` | 8 | 1 / 4 | +0.38 | 1.000 | 10 | 2 / 6 | +0.40 | [-0.02, +0.67] | 0.170 | 1.000 |  |
| `medium-train-000-338:d02` (pivot) | 8 | 0 / 2 | +0.25 | 1.000 | 10 | 0 / 2 | +0.20 | [-0.11, +0.51] | 0.474 | 1.000 |  |
- Unadjusted Newcombe intervals that exclude 0: `medium-train-000-254:d01`, `medium-train-000-779:d02` (pivot), `medium-train-000-846:d06` (pivot). They are not adjusted for the 20 decisions, and none is resolved after Holm. At a pivot the keep arm cannot win, so there the interval shows only that the re-decide arm's recovery rate is above 0

- Resolved after Holm, 3.3 as frozen: none; completed: none
- Informative decisions: 16 of 20 as frozen, 16 of 20 completed
- Check on every completed continuation (no balancing): resolved none
- Keep-arm wins at a pivot (the referee allows none): none
- The completed column is a completion check added after 3.3's per-decision results were seen; 3.3 as frozen stays the primary record. An interval that includes 0 shows no effect is measured, not that there is none

# Exploratory, Post Hoc: Pivots Pooled (Completed Counts)

- 3.3's amendment 6 summary on the completed counts, not pre-specified, not confirmatory, no p-value: keep 0/60, re-decide 12/60; difference +0.20, Newcombe 95% [+0.10, +0.32]
- The keep arm cannot win at a pivot, so the difference is the re-decide arm's recovery rate there; pooling ignores differences between the 6 games

# Amendments

- none

# Limits

- Added after 3.3's per-decision results were seen (see Timing); the completed analysis uses 3.3's code and rules unchanged, but its existence was decided with those results in view
- 10 continuations per arm resolve only effects of about 45-50 pp; 6 games, all failed by using up the move budget
- One model at default effort, one slack (+6), one Boxoban file

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_sokoban_blame_completion.py
```
