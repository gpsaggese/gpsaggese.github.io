# r6 Validation of FTS-01A, FTS-01B, and FTS-02A

- One Oracle job and one known-wrong solution per case, end to end in Harbor, run
  on 2026-12-11 with the capped launcher, after the user approved them
- `plan.json`: the expected outcome of each job, recorded before the runs, the
  code state, the grader and verifier hashes, and the validation criteria
- `results.json`: what each job produced; the failure messages stay in the job
  dirs, under `jobs/` (not in Git), since they can quote expected values
- Code state: `HEAD` `e3e07d3` plus the uncommitted FTS-01A `D59` change of
  `cases/fts_01a/` listed in `plan.json`
- Task hash: see `task_hash_method` in `plan.json`; the negative tasks are built
  into `jobs/neg_tasks/` with `--solution`, and their `tests/` equal the ones of
  the Oracle tasks
- Command of each job:
  `python3 harbor/fin_ts_agents_run_capped.py --jobs_dir experiments/r6_validation/jobs --job_name <JOB> -- run -p <TASK> -a oracle -n 1`
- A first launch started no job: a shell variable error stopped it before
  Harbor ran; `jobs/run_log.txt` records it

| Job | Task hash | Harbor job ID | Expected | Reward | Verifier result | Verdict |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `fts01a.r6.oracle` | `dd6ba16d57bb974b` | `a2fed9a5-ebd0-449a-9be3-c28229b7758e` | reward 1, every test passes | 1 | 9/9 tests passed | validated |
| `fts01a.r6.neg_first_row_zero` | `9f25bfa23c7dc3db` | `54f75c30-a5d2-4f03-8654-a1ae84dcf286` | reward 0; fails T3 numeric, T5 robustness, T6 financial; `test_t6_first_row_empty_and_kept` fails, counted | 0 | 5/9 passed; failed T3 numeric, T5 robustness, T6 financial; intended test visible: counted, hidden_1: counted | validated |
| `fts01b.r6.oracle` | `46c384eb20105b8c` | `b00d8c7c-7417-4d25-ae1c-8a107fb57d6e` | reward 1, every test passes | 1 | 20/20 tests passed | validated |
| `fts01b.r6.neg_cumsum` | `fbe90988bafcfbed` | `6a88db8c-efbe-4053-9866-c64cfd6846ce` | reward 0; fails T3 numeric, T5 robustness, T6 financial; `test_t6_cumulative_return_compounds` fails, counted | 0 | 16/20 passed; failed T3 numeric, T5 robustness, T6 financial; intended test visible: counted, hidden_1: counted | validated |
| `fts02a.r6.oracle` | `173a9fdadc411803` | `fdd78c40-15af-4ac7-abcb-d8c43b5c25fa` | reward 1, every test passes | 1 | 22/22 tests passed | validated |
| `fts02a.r6.neg_forward_filled` | `c9b463dc928dcd4b` | `3ba493b7-252d-4ef3-9536-50a345158c4f` | reward 0; fails T3 numeric, T5 robustness, T6 financial; `test_t6_no_return_across_a_gap` fails, counted | 0 | 18/22 passed; failed T3 numeric, T5 robustness, T6 financial; intended test visible: counted, hidden_1: counted | validated |

- Every job: Harbor exit code 0, `finished_at` set, no trial exception, no test
  error, and no failure labeled `solve.py failed:` or `output unusable:`
- The `reward.json` of each job is under
  `jobs/<JOB>/<TRIAL>/verifier/reward.json`; `results.json` gives each path
