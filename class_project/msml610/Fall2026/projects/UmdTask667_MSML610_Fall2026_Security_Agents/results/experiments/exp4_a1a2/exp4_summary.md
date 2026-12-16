# Exp 4 (a1a2): A1 sweep ON, A2 localize ON

All runs: temperature 0 (greedy; the A1 sweep node is also at temperature 0),
non-thinking, Q4_K_M, standalone (not comparable to the 120b agents). Same scorer
as Exp 1: +/-3 line window, de-dup, CWE-1000 parent/child tolerance (no pillars),
right-line-wrong-class handling; `parse_errors` snippets are excluded from
scoring, never counted as safe (`n_scored` shows the denominator). Every cell
is a single deterministic run: there is no sampled mean/range.

| model | config | run_id | precision | recall | F1 | strict recall | CWE-acc | FPR | n_scored | parse_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b-q4_K_M | plain | e4_m4b_plain | 0.929 | 0.419 | 0.578 | 0.226 | 0.583 | 0.033 | 61 | 1 |
| qwen3.5:4b-q4_K_M | +CoT | e4_m4b_cot | 0.714 | 0.469 | 0.566 | 0.375 | 0.800 | 0.200 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +few-shot | e4_m4b_fs | 0.933 | 0.438 | 0.596 | 0.219 | 0.500 | 0.033 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +CoT+few-shot | e4_m4b_cotfs | 0.806 | 0.781 | 0.794 | 0.281 | 0.409 | 0.200 | 62 | 0 |
| qwen3.5:9b-q4_K_M | plain | e4_m9b_plain | 0.783 | 0.562 | 0.655 | 0.438 | 0.824 | 0.172 | 61 | 1 |
| qwen3.5:9b-q4_K_M | +CoT | e4_m9b_cot | 0.724 | 0.677 | 0.700 | 0.516 | 0.842 | 0.267 | 61 | 1 |
| qwen3.5:9b-q4_K_M | +few-shot | e4_m9b_fs | 0.769 | 0.645 | 0.702 | 0.484 | 0.750 | 0.200 | 61 | 1 |
| qwen3.5:9b-q4_K_M | +CoT+few-shot | e4_m9b_cotfs | 0.724 | 0.700 | 0.712 | 0.533 | 0.800 | 0.267 | 60 | 2 |
