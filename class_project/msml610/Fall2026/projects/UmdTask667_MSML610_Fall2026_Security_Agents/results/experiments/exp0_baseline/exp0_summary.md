# Exp 0: single-shot baseline (no LangGraph, no nodes)

One plain "find the vulnerabilities" call per snippet to the raw model:
no analyze/verify/emit graph, no sweep, no localize, no CoT, no few-shot.
Temperature 0, non-thinking, Q4_K_M. Same scorer as Exp 1-4: +/-3 line window,
de-dup, CWE-1000 parent/child tolerance (no pillars), right-line-wrong-class
handling; `parse_errors` snippets are excluded from scoring, never counted as
safe (`n_scored` is the denominator). Single deterministic run per cell.

| model | condition | run_id | precision | recall | F1 | strict recall | CWE-acc | FPR | n_scored | parse_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b-q4_K_M | Exp 0 single-shot | e0_m4b_plain | 0.739 | 0.531 | 0.618 | 0.125 | 0.308 | 0.200 | 62 | 0 |
| qwen3.5:9b-q4_K_M | Exp 0 single-shot | e0_m9b_plain | 0.509 | 0.906 | 0.652 | 0.406 | 0.591 | 0.933 | 62 | 0 |

## Reference: Exp 1 base (plain), same prompt text plus verify node

Read from the committed `results/normalized/qwen_agent/{m4b|m9b}_plain`, not re-run.

| model | condition | run_id | precision | recall | F1 | strict recall | CWE-acc | FPR | n_scored | parse_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b-q4_K_M | Exp 1 base (analyze->verify->emit) | m4b_plain | 0.917 | 0.355 | 0.512 | 0.097 | 0.300 | 0.033 | 61 | 1 |
| qwen3.5:9b-q4_K_M | Exp 1 base (analyze->verify->emit) | m9b_plain | 0.842 | 0.500 | 0.627 | 0.281 | 0.600 | 0.100 | 62 | 0 |
