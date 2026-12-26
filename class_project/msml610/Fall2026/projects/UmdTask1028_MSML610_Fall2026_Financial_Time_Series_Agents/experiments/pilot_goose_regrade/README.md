# Regrade of the Goose Pilot Submissions

- The 3 submissions committed in `a938951` (`experiments/pilot_goose/submissions/`),
  graded once more by the frozen verifier, with no agent and no model, on
  2026-12-11
- Each task is a copy of the frozen task with only `solution/` changed: the
  reference is removed, `solve.sh` copies the saved files into `/app/solution` and
  `/app/output` and runs nothing; FTS-02A has no file, as recorded
- Reproduction, from the project dir:
  ```bash
  > bash experiments/pilot_goose_regrade/regrade.sh build
  > bash experiments/pilot_goose_regrade/regrade.sh run
  ```
  - `build` stops if a task in `tasks/` no longer has its frozen task hash
  - `run` runs each task once:
    `python3 harbor/fin_ts_agents_run_capped.py --jobs_dir experiments/pilot_goose_regrade/jobs --job_name regrade.goose.<case> -- run -p experiments/pilot_goose_regrade/jobs/tasks/<task> -a oracle -n 1`
- `plan.json` was recorded before the run; `results.json` holds the comparison; the
  jobs and the regrade tasks are in `jobs/`, which Git ignores

| Case | Original job | Regrade job | Original | Regrade | Failed tests |
| :-- | :-- | :-- | :-- | :-- | :-- |
| FTS-01A | `8c57c7ae-f0b1-4f6f-a060-5f11cf6f39ab` | `2070c229-2dc3-490e-96a8-b0825ecf563a` | reward 1, 9 of 9 | reward 1, 9 of 9 | Same: none |
| FTS-01B | `5fcedc64-76ff-4a05-8444-12e7335fc445` | `6214f50b-f511-4679-b400-5996bbb7bff8` | reward 0, 3 of 20 | reward 0, 3 of 20 | Same 17 tests and message kinds |
| FTS-02A | `0e09d487-221e-4441-86df-44c69721aece` | `826478ce-1663-4307-8e1c-2cf845eb16fe` | reward 0, 1 of 22 | reward 0, 1 of 22 | Same 21 tests and message kinds |

- The per-group scores match too; the graded files equal the saved submissions
- The files of `experiments/pilot_goose/` are unchanged (104 files, same hashes)
