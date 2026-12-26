# Experiment 1, Post Hoc Diagnostic Analysis

- **Post hoc**: computed on 2026-12-17, after the release of Experiment 1
  (`D75`), with the evaluator of `docs/02.9-design.diagnostic_metrics.md`
  (`D85`)
  - Every formal reward stays as it was: 0 of 6 for Goose `A5i`, 0 of 6 for
    OpenCode `A7i`
  - No submitted script ran: the analysis reads the saved files, the trial
    records, and the verifier test results
- **Inputs**: `experiments/followup_trials/results.json`,
  `experiments/followup_regrade/results.json`, the saved submissions in
  `experiments/followup_release/submissions/`, and, from the private follow-up
  dir, the per-test verifier results and the expected outputs of the visible
  inputs (public through the released seed of `D75`)
- **Reproduce**, from the project dir:
  ```bash
  > python3 experiments/exp2_diagnostics/fin_ts_agents_exp1_retrospective.py \
      --private_dir ~/.local/share/fin_ts_agents/followup_private
  ```
- **Output**: `exp1_retrospective.json`, counts and rates only

## Metrics per Configuration

- `n / d` is the numerator over the eligible denominator; 6 trials were
  scheduled per configuration, and all 12 were scored

| Metric                     | Goose `A5i`                                | OpenCode `A7i`                       |
| :------------------------- | :----------------------------------------- | :----------------------------------- |
| Verified task success      | 0 / 6                                      | 0 / 6                                |
| Code generation            | 4 / 6                                      | 3 / 6                                |
| Execution success          | 2 / 4 with a script                        | 0 / 3 with a script                  |
| Artifact completion        | 3 / 6                                      | 0 / 6                                |
| Schema compliance          | 0 / 3 with every output                    | not assessable: 0 eligible           |
| Numerical accuracy         | 263 / 761 comparable (34.6%)               | not assessable: 0 comparable         |
| Numerical coverage         | 761 / 3,247 expected values (23.4%)        | 0 / 3,247                            |
| Hidden test success        | 0 / 4 with a script                        | 0 / 3 with a script                  |
| Temporal correctness       | not assessable: no usable output           | not assessable: no usable output     |
| Timeout                    | 1 / 6                                      | 6 / 6                                |
| Error recovery             | not available: no instrumented trace       | not available                        |
| Agent runtime, median      | 78.0 s (Q1 67.7, Q3 189.1)                 | 600.1 s, every trial at the limit    |
| Reproducibility agreement  | 6 / 6 regrades                             | 6 / 6 regrades                       |
| Consistency                | not available: 1 attempt                   | not available: 1 attempt             |

## First-Failure Labels

| Label                | Goose `A5i`                         | OpenCode `A7i` |
| :------------------- | :---------------------------------- | :------------- |
| `timeout`            | 0                                   | 6              |
| `no_submission`      | 2 (FTS-03A, FTS-05A)                | 0              |
| `contract_violation` | 4 (FTS-01A, FTS-01B, FTS-02A, FTS-04A) | 0           |

- Other labels that apply, after the first:
  - Goose: `numerical_error` on FTS-01B; `execution_error` on FTS-02A and
    FTS-04A
  - OpenCode: `contract_violation` on FTS-01A, FTS-01B, FTS-02A, and FTS-05A;
    `execution_error` on FTS-01A, FTS-01B, and FTS-05A; `no_submission` on
    FTS-03A and FTS-04A

## Confirmed Findings

- **Goose FTS-01A**: 259 of 259 defined visible returns match, and the 1
  expected empty field is empty: a correct computation behind a schema failure
  (an extra `close` column); the binary reward is 0
- **Goose FTS-01B**: 0 of 248 comparable simple returns and 0 of 250
  cumulative returns match; 1 return is empty where a value is expected
- **Goose FTS-02A**: 4 of 4 missing sessions match; the returns file holds no
  defined value (253 extra empties), and the re-run of the final script fails
- **OpenCode**: 6 of 6 trials hit the 600-second limit; 3 left a script and
  none left every output

## Unresolved

- Whether the numerical results hold on the hidden inputs: the verifier keeps
  no hidden outputs of a submission
- Error recovery and tool-use failure: the Experiment 1 summaries hold no
  per-tool-call record
