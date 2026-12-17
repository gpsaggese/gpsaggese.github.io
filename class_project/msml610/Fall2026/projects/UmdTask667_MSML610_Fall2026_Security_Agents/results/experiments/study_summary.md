# Qwen A1/A2 study: base vs +A1 vs +A2 vs +A1+A2

All runs: temperature 0 (greedy; the A1 sweep node is also at temperature 0),
non-thinking, Q4_K_M, standalone (not comparable to the 120b agents). Same scorer
as Exp 1: +/-3 line window, de-dup, CWE-1000 parent/child tolerance (no pillars),
right-line-wrong-class handling; `parse_errors` snippets are excluded from
scoring, never counted as safe (`n_scored` shows the denominator). Every cell
is a single deterministic run: there is no sampled mean/range.

Base = Exp 1 (analyze -> verify), taken from the committed runs in
`results/normalized/qwen_agent/` (`{m4b|m9b}_{cfg}`), not re-run.
Each cell: precision / recall / F1 / strict recall / CWE-acc / FPR.

## qwen3.5:4b-q4_K_M

| config | base (Exp 1) | +A1 (Exp 2) | +A2 (Exp 3) | +A1+A2 (Exp 4) |
|---|---|---|---|---|
| plain | 0.917 / 0.355 / 0.512 / 0.097 / 0.300 / 0.033 | 0.929 / 0.419 / 0.578 / 0.129 / 0.333 / 0.033 | 0.917 / 0.355 / 0.512 / 0.194 / 0.600 / 0.033 | 0.929 / 0.419 / 0.578 / 0.226 / 0.583 / 0.033 |
| +CoT | 0.684 / 0.406 / 0.510 / 0.156 / 0.417 / 0.200 | 0.714 / 0.469 / 0.566 / 0.219 / 0.467 / 0.207 | 0.684 / 0.406 / 0.510 / 0.281 / 0.750 / 0.200 | 0.714 / 0.469 / 0.566 / 0.375 / 0.800 / 0.200 |
| +few-shot | 0.917 / 0.344 / 0.500 / 0.094 / 0.273 / 0.033 | 0.933 / 0.438 / 0.596 / 0.156 / 0.357 / 0.034 | 0.917 / 0.344 / 0.500 / 0.156 / 0.455 / 0.033 | 0.933 / 0.438 / 0.596 / 0.219 / 0.500 / 0.033 |
| +CoT+few-shot | 0.793 / 0.719 / 0.754 / 0.125 / 0.211 / 0.200 | 0.806 / 0.781 / 0.794 / 0.188 / 0.273 / 0.207 | 0.793 / 0.719 / 0.754 / 0.219 / 0.368 / 0.200 | 0.806 / 0.781 / 0.794 / 0.281 / 0.409 / 0.200 |

## qwen3.5:9b-q4_K_M

| config | base (Exp 1) | +A1 (Exp 2) | +A2 (Exp 3) | +A1+A2 (Exp 4) |
|---|---|---|---|---|
| plain | 0.842 / 0.500 / 0.627 / 0.281 / 0.600 / 0.100 | 0.773 / 0.548 / 0.642 / 0.419 / 0.812 / 0.167 | 0.842 / 0.500 / 0.627 / 0.375 / 0.750 / 0.100 | 0.783 / 0.562 / 0.655 / 0.438 / 0.824 / 0.172 |
| +CoT | 0.800 / 0.645 / 0.714 / 0.484 / 0.789 / 0.167 | 0.750 / 0.750 / 0.750 / 0.531 / 0.850 / 0.267 | 0.808 / 0.656 / 0.724 / 0.469 / 0.789 / 0.172 | 0.724 / 0.677 / 0.700 / 0.516 / 0.842 / 0.267 |
| +few-shot | 0.826 / 0.594 / 0.691 / 0.375 / 0.632 / 0.133 | 0.778 / 0.656 / 0.712 / 0.469 / 0.714 / 0.200 | 0.826 / 0.594 / 0.691 / 0.406 / 0.684 / 0.133 | 0.769 / 0.645 / 0.702 / 0.484 / 0.750 / 0.200 |
| +CoT+few-shot | 0.769 / 0.645 / 0.702 / 0.484 / 0.789 / 0.200 | 0.750 / 0.677 / 0.712 / 0.516 / 0.800 / 0.233 | 0.769 / 0.625 / 0.690 / 0.500 / 0.800 / 0.200 | 0.724 / 0.700 / 0.712 / 0.533 / 0.800 / 0.267 |

