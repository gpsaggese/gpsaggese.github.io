# Experiment 2, Harbor Validation of the Task Bundles

## FTS-09A on Development Data

- **What**: the Oracle reference and 1 planted negative of `FTS-09A` through
  Harbor, before any agent sees the case
  - Data: synthetic development data from the public `MASTER_SEED`, not an
    Experiment 2 instance
  - Environment: the isolated agent compose of `D70` and the networkless
    verifier of `D51` (`--environment followup`)
- **Plan first**: `fts09a_plan.json`, written before the jobs, names the
  negative (`fts_09a_neg_lookahead_peak`) and the expected test outcome of each
  job
- **Results**: `fts09a_results.json`, from the verifier files of each job
  - Oracle: reward 1, 11 of 11 tests passed
  - Negative `lookahead_peak`: reward 0; failed `T3`, `T5` (2 hidden variants),
    and the 2 temporal tests of `T6`; passed `T1` (3), `T2`, `T4`, and the
    financial test of `T6`: the failure set of `_NEGATIVES` in
    `cases/fts_09a/test_fts_09a_grader.py`
  - No exception, no grader error, no launcher label
  - The first launch of both jobs failed on a wrong launcher argument
    (`--job_name` missing) before Harbor started; the 2 jobs above are the
    runs with the corrected command
- **Reproduce**, from the project dir, with the dirs outside the repo:
  ```bash
  > python fin_ts_agents_generate_data.py --output_dir <DEV>/data --case_id FTS-09A
  > python fin_ts_agents_make_expected.py --data_dir <DEV>/data --case_id FTS-09A
  > python harbor/fin_ts_agents_build_tasks.py --output_dir <DEV>/tasks \
      --data_dir <DEV>/data --case_id FTS-09A --environment followup
  > python harbor/fin_ts_agents_build_tasks.py --output_dir <DEV>/neg_tasks \
      --data_dir <DEV>/data --case_id FTS-09A --environment followup \
      --solution cases/fts_09a/negatives/fts_09a_neg_lookahead_peak.py \
      --task_name fts-09a-neg-lookahead-peak
  > python3 harbor/fin_ts_agents_run_capped.py --jobs_dir <DEV>/jobs \
      --job_name val.fts09a.oracle -- run -p <DEV>/tasks/fts-09a -a oracle -n 1
  ```
  - The first 3 commands run in the bench image; the tree hashes of the 2 task
    dirs are in `fts09a_results.json`
- **Pending**: the same 2 jobs on the historical SPY instance, once the frozen
  file exists (`D86`)

## The Fresh Synthetic Instances

- **What**: the Oracle and 1 planted negative per case on the private
  synthetic instances of Experiment 2 (seed of `D76`, `data_version`
  `200f15bb2d82`): the 6 existing cases and `FTS-09A`, 14 jobs
  - The bundles stay private; `synthetic_results.json` gives a fingerprint per
    bundle
- **Plan first**: `synthetic_plan.json`, written before the bundles were built,
  names each negative and its expected failure set, from `_NEGATIVES` of the
  case grader test
- **Results**: 14 of 14 as planned
  - Oracle: reward 1 on all 7, every test passed
  - Negatives (`first_row_zero`, `cumsum`, `forward_filled`, `population_std`,
    `ma_includes_current`, `random_split`, `lookahead_peak`): reward 0 on all
    7, each with exactly its expected failure set
  - No exception, no launcher label
- **Commands**: as above, with `--data_dir <PRIVATE>/synthetic/data` and all 7
  `--case_id` values; one negative per case with `--solution`

## FTS-07A on Development Data

- **What**: the Oracle and the negative `keep_last_duplicate` of `FTS-07A`, on
  synthetic development data from the public `MASTER_SEED`; the formal instance
  is a SPY window with injected issues (`D82`) and waits for the SPY file
- **Plan first**: `fts07a_plan.json`, written before the build
- **Results**: `fts07a_results.json`
  - Oracle: reward 1, 12 of 12 tests passed
  - `keep_last_duplicate`: reward 0; failed `T3`, `T5` (`hidden_2`; `hidden_1`
    has no duplicate), and the `data_quality` test of `T6`, as planned
  - No exception, no launcher label

