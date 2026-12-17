# Qwen prompting matrix (standalone, not comparable to the 120b agents)

Base graph analyze -> verify (the `r1` config) unless the config says otherwise;
main temperature 0 unless the config says otherwise, retry 0.3,
non-thinking (reasoning_effort=none), Q4_K_M. CoT runs use max_tokens=2048.
Few-shot examples are hand-written and external (not from the benchmark).
`parse_errors` snippets are excluded from scoring (never counted as safe);
`n_scored` shows how many snippets each row is scored on. `flag_rate` is the share
of all scored snippets called vulnerable (the benchmark is ~52% vulnerable);
`youden_j` = recall - FPR (0 = no better than flagging at random).

| model | config | run_id | recall | precision | fpr | f1 | recall_strict | cwe_accuracy | cve_recall | flag_rate | youden_j | n_scored | parse_errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b-q4_K_M | plain | m4b_plain | 0.355 | 0.917 | 0.033 | 0.512 | 0.097 | 0.300 | 0.000 | 0.197 | 0.322 | 61 | 1 |
| qwen3.5:4b-q4_K_M | +CoT | m4b_cot | 0.406 | 0.684 | 0.200 | 0.510 | 0.156 | 0.417 | 0.000 | 0.306 | 0.206 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +few-shot | m4b_fs | 0.344 | 0.917 | 0.033 | 0.500 | 0.094 | 0.273 | 0.083 | 0.194 | 0.310 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +CoT+few-shot | m4b_cotfs | 0.719 | 0.793 | 0.200 | 0.754 | 0.125 | 0.211 | 0.500 | 0.468 | 0.519 | 62 | 0 |
| qwen3.5:9b-q4_K_M | plain | m9b_plain | 0.500 | 0.842 | 0.100 | 0.627 | 0.281 | 0.600 | 0.000 | 0.306 | 0.400 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +CoT | m9b_cot | 0.645 | 0.800 | 0.167 | 0.714 | 0.484 | 0.789 | 0.273 | 0.410 | 0.478 | 61 | 1 |
| qwen3.5:9b-q4_K_M | +few-shot | m9b_fs | 0.594 | 0.826 | 0.133 | 0.691 | 0.375 | 0.632 | 0.083 | 0.371 | 0.460 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +CoT+few-shot | m9b_cotfs | 0.645 | 0.769 | 0.200 | 0.702 | 0.484 | 0.789 | 0.364 | 0.426 | 0.445 | 61 | 1 |
| qwen3.5:4b-q4_K_M | +CoT+few-shot, temp 0.3 (a) | m4b_cotfs_t03a | 0.688 | 0.710 | 0.300 | 0.698 | 0.094 | 0.176 | 0.500 | 0.500 | 0.388 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +CoT+few-shot, temp 0.3 (b) | m4b_cotfs_t03b | 0.594 | 0.760 | 0.200 | 0.667 | 0.062 | 0.154 | 0.500 | 0.403 | 0.394 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +CoT+few-shot, temp 0.7 | m4b_cotfs_t07 | 0.594 | 0.731 | 0.233 | 0.655 | 0.094 | 0.176 | 0.417 | 0.419 | 0.360 | 62 | 0 |
| qwen3.5:4b-q4_K_M | +CoT+few-shot +A2 localize | m4b_cotfs_a2 | 0.719 | 0.793 | 0.200 | 0.754 | 0.219 | 0.368 | 0.500 | 0.468 | 0.519 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +CoT, temp 0.3 (a) | m9b_cot_t03a | 0.531 | 0.773 | 0.167 | 0.630 | 0.344 | 0.647 | 0.167 | 0.355 | 0.365 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +CoT, temp 0.3 (b) | m9b_cot_t03b | 0.531 | 0.895 | 0.067 | 0.667 | 0.375 | 0.750 | 0.167 | 0.306 | 0.465 | 62 | 0 |
| qwen3.5:9b-q4_K_M | +CoT, temp 0.7 | m9b_cot_t07 | 0.438 | 0.700 | 0.200 | 0.538 | 0.250 | 0.667 | 0.083 | 0.323 | 0.237 | 62 | 0 |

## Step 2 decision (rule fixed before the runs)

HOLDS: mean recall 0.625 (need >= 0.6), mean CVE recall 0.472 (need >= 0.3) over 3 sampled runs.

A2 was run.

## 9B+CoT confirmation under sampling

`m9b_cot` (temperature 0) vs 3 re-runs of the same config (CoT, no few-shot, max_tokens=2048) at temperature 0.3 (x2) and 0.7 (x1).
Mean and [min, max] are over the sampled runs only.

| metric | temp 0 | sampled mean | sampled [min, max] | m9b_cot_t03a | m9b_cot_t03b | m9b_cot_t07 |
|---|---|---|---|---|---|---|
| recall | 0.645 | 0.500 | [0.438, 0.531] | 0.531 | 0.531 | 0.438 |
| strict recall | 0.484 | 0.323 | [0.250, 0.375] | 0.344 | 0.375 | 0.250 |
| CWE accuracy | 0.789 | 0.688 | [0.647, 0.750] | 0.647 | 0.750 | 0.667 |
| precision | 0.800 | 0.789 | [0.700, 0.895] | 0.773 | 0.895 | 0.700 |
| FPR | 0.167 | 0.144 | [0.067, 0.200] | 0.167 | 0.067 | 0.200 |
| n_scored | 61 | | | 62 | 62 | 62 |
| parse_errors | 1 | | | 0 | 0 | 0 |
