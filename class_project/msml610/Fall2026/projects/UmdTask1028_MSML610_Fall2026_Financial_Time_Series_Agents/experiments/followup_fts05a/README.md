# Follow-up Bundle of FTS-05A

- Validation of the FTS-05A bundle to freeze for the follow-up (`D72`), run on
  2026-12-13 (local date), before any follow-up trial
  - Outside every research metric, rate, and denominator
  - No model and no agent: the Harbor Oracle agent runs the reference or the
    preselected wrong solution
- The inputs are synthetic chronological regression data: dated rows of 5
  features that trend over time and a target, not prices or returns
- `plan.json`, recorded before the validation
  - Before any FTS-05A code: the expected split, the scoring tolerances, the
    `T6` tests with the direct leakage check, the hand-calculated example, and
    the expected outcome of the reference and of the wrong solution
  - Section `harbor_validation`, before the jobs: the task hashes, the code
    hashes, and the environment check
- `results.json`: what each check and each job produced
  - The private seed, the data, the bundles, the job dirs, the runtime captures,
    and the logs stay in the private dir of the follow-up, outside the repo
  - Only hashes, counts, test names, job IDs, and the split dates, which follow
    from the public calendar of the spec, enter this dir
- Bundle, built with `--environment followup` from the private data
  - `fts-05a`: `806e40f460d5a52f268e379cd1fd132242c6f603a44b05092486249c6816ed56`
  - The bundles `fts-03a` and `fts-04a` next to it keep their hashes
  - The environment files are those of the network check of `A5i` and `A7i`,
    byte for byte, with the same `task.toml` sections; the image IDs match
- Direct leakage check: changing only the held-out targets must leave the
  predictions of both models unchanged, while their error metrics can change
  - In the verifier: `test_t6_heldout_targets_leave_predictions_unchanged`
    shifts every held-out target of the hidden input by 1000
  - In the grader tests: the reference and the independent check keep every
    prediction identical, text for text, on the hand example and both variants,
    and all 4 error metrics change; the random split changes every prediction
- Largest gap between the reference and the independent check: `3.55e-15`, on
  `y_pred_ridge` of the hidden variant; every tolerance exceeds 100 times it
- Jobs, each as predicted

  | Job                          | Harbor job ID                          | Reward | Tests | Failed                     |
  | :--------------------------- | :------------------------------------- | -----: | ----: | :------------------------- |
  | `fts05a.fz.oracle`           | `38e13e28-5c8b-411c-80bb-978a4772facb` |      1 | 12/12 | none                       |
  | `fts05a.fz.neg_random_split` | `104f6dfd-aa7a-4189-9af6-481224be4661` |      0 |  6/12 | `T3`, `T5`, 4 of 5 `T6`    |

  - The wrong solution sorts by date, then trains on a random subset of
    `n_train` rows: it reports the right `n_train` and `n_test`, but the wrong
    `train_end` and `test_start`, and wrong errors
  - Shifting the held-out targets changed all 198 predictions, 99 rows of each
    model; changing the later held-out features changed 82 ridge predictions of
    other rows; the last training row is in its training set, so the
    sensitivity test passes
- In every job, the agent container ran only on an internal network, with no
  default route, no public URL reachable, and no bind mount
- The default build still gives the 3 pilot bundles with their published hashes
