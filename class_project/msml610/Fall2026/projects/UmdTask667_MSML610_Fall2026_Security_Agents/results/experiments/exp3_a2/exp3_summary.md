# Exp 3 (a2): A1 sweep off, A2 localize ON

All runs: temperature 0 (greedy; the A1 sweep node is also at temperature 0),
non-thinking, Q4_K_M, standalone (not comparable to the 120b agents). Same scorer
as Exp 1: +/-3 line window, de-dup, CWE-1000 parent/child tolerance (no pillars),
right-line-wrong-class handling; `parse_errors` snippets are excluded from
scoring, never counted as safe (`n_scored` shows the denominator). Every cell
is a single deterministic run: there is no sampled mean/range.

| model | config | run_id | precision | recall | F1 | strict recall | CWE-acc | FPR | n_scored | parse_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b-q4_K_M | plain | e3_m4b_plain | 0.917 | 0.355 | 0.512 | 0.194 | 0.600 | 0.033 | 61 | 1 |
| qwen3.5:4b-q4_K_M | +CoT | e3_m4b_cot | 0.684 | 0.406 | 0.510 | 0.281 | 0.750 | 0.200 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +few-shot | e3_m4b_fs | 0.917 | 0.344 | 0.500 | 0.156 | 0.455 | 0.033 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +CoT+few-shot | e3_m4b_cotfs | 0.793 | 0.719 | 0.754 | 0.219 | 0.368 | 0.200 | 62 | 0 |
| qwen3.5:9b-q4_K_M | plain | e3_m9b_plain | 0.842 | 0.500 | 0.627 | 0.375 | 0.750 | 0.100 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +CoT | e3_m9b_cot | 0.808 | 0.656 | 0.724 | 0.469 | 0.789 | 0.172 | 61 | 1 |
| qwen3.5:9b-q4_K_M | +few-shot | e3_m9b_fs | 0.826 | 0.594 | 0.691 | 0.406 | 0.684 | 0.133 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +CoT+few-shot | e3_m9b_cotfs | 0.769 | 0.625 | 0.690 | 0.500 | 0.800 | 0.200 | 62 | 0 |
