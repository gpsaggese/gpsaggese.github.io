# 3-Case Goose Pilot

- Protocol: `protocol_2026-12-11.json`, frozen by `D67` before the first trial
- Results: `results.json`; the submissions of the agent are in `submissions/`,
  byte-identical copies of the artifacts, never run; `solve.py` is saved as
  `solve.py.txt` so that the commit hooks cannot rewrite it; the request logs and run summaries are
  `pilot.goose.<case>.requests.jsonl` and `.summary.json`
- The raw Harbor jobs are in `jobs/`, which Git ignores
- Exploratory runs (`experiments/cohort/`) and qualification runs
  (`experiments/qualification/`) are not part of the pilot

| Case | Job | Harbor job ID | Reward | Trial | Status | Failure categories |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| FTS-01A | `pilot.goose.fts01a` | `8c57c7ae-f0b1-4f6f-a060-5f11cf6f39ab` | 1 | 105 s | Passed, 9 of 9 tests | None |
| FTS-01B | `pilot.goose.fts01b` | `5fcedc64-76ff-4a05-8444-12e7335fc445` | 0 | 92 s | Agent failure, 3 of 20 tests | `contract_violation`, `execution_error` |
| FTS-02A | `pilot.goose.fts02a` | `0e09d487-221e-4441-86df-44c69721aece` | 0 | 57 s | Agent failure, 1 of 22 tests | `no_submission`, `contract_violation`, `execution_error` |

- 3 trials planned, 3 completed, 3 scorable, 1 passed
- FTS-01A was used during development (`D67`)
