# Exp 2 (a1): A1 sweep ON, A2 localize off

All runs: temperature 0 (greedy; the A1 sweep node is also at temperature 0),
non-thinking, Q4_K_M, standalone (not comparable to the 120b agents). Same scorer
as Exp 1: +/-3 line window, de-dup, CWE-1000 parent/child tolerance (no pillars),
right-line-wrong-class handling; `parse_errors` snippets are excluded from
scoring, never counted as safe (`n_scored` shows the denominator). Every cell
is a single deterministic run: there is no sampled mean/range.

| model | config | run_id | precision | recall | F1 | strict recall | CWE-acc | FPR | n_scored | parse_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b-q4_K_M | plain | e2_m4b_plain | 0.929 | 0.419 | 0.578 | 0.129 | 0.333 | 0.033 | 61 | 1 |
| qwen3.5:4b-q4_K_M | +CoT | e2_m4b_cot | 0.714 | 0.469 | 0.566 | 0.219 | 0.467 | 0.207 | 61 | 1 |
| qwen3.5:4b-q4_K_M | +few-shot | e2_m4b_fs | 0.933 | 0.438 | 0.596 | 0.156 | 0.357 | 0.034 | 61 | 1 |
| qwen3.5:4b-q4_K_M | +CoT+few-shot | e2_m4b_cotfs | 0.806 | 0.781 | 0.794 | 0.188 | 0.273 | 0.207 | 61 | 1 |
| qwen3.5:9b-q4_K_M | plain | e2_m9b_plain | 0.773 | 0.548 | 0.642 | 0.419 | 0.812 | 0.167 | 61 | 1 |
| qwen3.5:9b-q4_K_M | +CoT | e2_m9b_cot | 0.750 | 0.750 | 0.750 | 0.531 | 0.850 | 0.267 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +few-shot | e2_m9b_fs | 0.778 | 0.656 | 0.712 | 0.469 | 0.714 | 0.200 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +CoT+few-shot | e2_m9b_cotfs | 0.750 | 0.677 | 0.712 | 0.516 | 0.800 | 0.233 | 61 | 1 |
