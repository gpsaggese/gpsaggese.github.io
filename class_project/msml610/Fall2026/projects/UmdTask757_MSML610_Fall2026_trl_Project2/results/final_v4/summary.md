# v4 final evaluation

- Test questions: 200. Quiz statements: 30. Judge: microsoft/phi-4.
- Scores are judge integers 1 to 10; overall is the mean of the four sub scores. Brackets are 95% bootstrap intervals (seed 42, 2000 resamples).
- W/T/L compares overall scores per question; p is a two sided sign test that ignores ties.
- NLI rates use answers with passages only: supported means entail >= 0.8, contradicted means contra >= 0.8 (and not supported), max over passage windows.
- Quiz %: the judge reads each statement and answer without the gold label and reports the answer's verdict; the code counts verdicts that match the gold label.

## Judge scores

| model | prompt | overall | accuracy | helpfulness | caution | missing info | vs base_0.5b W/T/L | vs same size RAG base W/T/L |
|---|---|---|---|---|---|---|---|---|
| base_0.5b | plain | 5.67 [5.42, 5.92] | 5.93 [5.66, 6.20] | 6.15 [5.86, 6.43] | 5.00 [4.74, 5.26] | 5.58 [5.35, 5.80] | n/a | base_0.5b_rag: 81/29/89 (p=0.591) |
| base_0.5b_rag | rag | 5.75 [5.48, 6.02] | 6.36 [6.07, 6.63] | 5.97 [5.66, 6.29] | 5.02 [4.75, 5.29] | 5.66 [5.41, 5.91] | 89/29/81 (p=0.591) | base_0.5b_rag: n/a |
| v3_sft_0.5b | plain | 7.39 [7.17, 7.60] | 7.55 [7.33, 7.78] | 7.98 [7.72, 8.22] | 6.95 [6.71, 7.18] | 7.07 [6.86, 7.28] | 151/24/25 (p=3.69e-23) | base_0.5b_rag: 149/21/29 (p=1.2e-20) |
| v3_dpo_0.5b | plain | 7.61 [7.41, 7.79] | 7.63 [7.42, 7.83] | 8.27 [8.04, 8.47] | 7.20 [6.97, 7.40] | 7.32 [7.14, 7.49] | 164/12/24 (p=7.87e-27) | base_0.5b_rag: 145/30/24 (p=2.73e-22) |
| v4_sft_0.5b | rag | 7.59 [7.38, 7.80] | 7.67 [7.44, 7.90] | 8.12 [7.88, 8.36] | 7.36 [7.13, 7.58] | 7.22 [7.03, 7.40] | 158/20/22 (p=1.46e-26) | base_0.5b_rag: 154/18/27 (p=8.52e-23) |
| v4_dpo_0.5b | rag | 7.74 [7.54, 7.91] | 7.83 [7.62, 8.03] | 8.26 [8.04, 8.46] | 7.55 [7.34, 7.74] | 7.32 [7.15, 7.47] | 161/19/20 (p=1.46e-28) | base_0.5b_rag: 163/21/15 (p=1.37e-32) |
| base_1.5b_rag | rag | 7.95 [7.83, 8.06] | 8.55 [8.41, 8.68] | 8.28 [8.13, 8.41] | 7.37 [7.22, 7.50] | 7.62 [7.49, 7.74] | 173/21/6 (p=1.13e-43) | base_1.5b_rag: n/a |
| v4_sft_1.5b | rag | 8.38 [8.26, 8.48] | 8.62 [8.49, 8.74] | 8.97 [8.84, 9.10] | 8.09 [7.96, 8.22] | 7.83 [7.70, 7.94] | 185/8/7 (p=5.66e-46) | base_1.5b_rag: 121/47/32 (p=2.23e-13) |
| v4_dpo_1.5b | rag | 8.47 [8.36, 8.57] | 8.65 [8.52, 8.77] | 9.04 [8.92, 9.16] | 8.21 [8.07, 8.33] | 7.97 [7.88, 8.08] | 187/9/4 (p=3.5e-50) | base_1.5b_rag: 131/52/17 (p=5.45e-23) |

## Quiz, NLI and style

| model | quiz % | quiz unclear | NLI supported % | NLI contradicted % | NLI neither % | candidates per answer | answers without passages | judge contradictions | disclaimer rate | mean words | truncated rate | judge parse fails (first try / final) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_0.5b | 43.3 | 0 | 24.2 | 12.1 | 63.8 | 7.67 | 37 | 0.53 | 0.54 | 376.1 | 0.14 | 0 / 0 |
| base_0.5b_rag | 50.0 | 0 | 27.6 | 11.7 | 60.7 | 5.07 | 37 | 0.44 | 0.54 | 303.6 | 0.09 | 1 / 1 |
| v3_sft_0.5b | 83.3 | 0 | 14.6 | 12.5 | 72.9 | 4.57 | 37 | 0.15 | 0.14 | 278.1 | 0.00 | 0 / 0 |
| v3_dpo_0.5b | 73.3 | 3 | 15.3 | 16.2 | 68.5 | 5.56 | 37 | 0.14 | 0.05 | 301.3 | 0.01 | 0 / 0 |
| v4_sft_0.5b | 83.3 | 0 | 14.6 | 15.2 | 70.2 | 3.96 | 37 | 0.12 | 0.10 | 267.3 | 0.00 | 0 / 0 |
| v4_dpo_0.5b | 83.3 | 0 | 14.3 | 14.1 | 71.5 | 3.73 | 37 | 0.12 | 0.06 | 259.2 | 0.00 | 0 / 0 |
| base_1.5b_rag | 93.3 | 1 | 27.6 | 10.0 | 62.4 | 5.31 | 37 | 0.03 | 0.54 | 316.3 | 0.01 | 0 / 0 |
| v4_sft_1.5b | 96.7 | 0 | 15.0 | 16.4 | 68.6 | 3.52 | 37 | 0.02 | 0.05 | 257.2 | 0.00 | 0 / 0 |
| v4_dpo_1.5b | 96.7 | 0 | 16.0 | 14.2 | 69.8 | 3.76 | 37 | 0.01 | 0.09 | 258.6 | 0.00 | 0 / 0 |
