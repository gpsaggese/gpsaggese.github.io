# Follow-up Validation of FTS-03A

- Validation of the new case `FTS-03A` (`D70`), run on 2026-12-13, before any
  follow-up trial
  - Outside every research metric, rate, and denominator
- `plan.json`: the expected outcome of each check, recorded before the Harbor jobs
- `results.json`: what each check produced
  - The data, the bundles, the job dirs, and the logs stay in the private dir of
    the follow-up, outside the repo: they hold the private seed, the hidden
    inputs, and the expected values
  - Only hashes, counts, and ratios enter this dir
- Checks
  - `pytest cases/fts_03a` in the benchmark image, on the public and the private
    seed: 75 passed each
  - One Oracle job and one job with the population-standard-deviation solution,
    end to end in Harbor with the capped launcher, as `experiments/r6_validation/`
    - Oracle: reward 1, 9/9 tests passed
    - Population standard deviation: reward 0, failed `T3` and `T5` only; every
      defined row misses by the factor `sqrt((w - 1) / w)`
  - Default build of the working tree: the 3 pilot bundles keep their task hashes
    and `tree_sha256`
- The task hash of `fts-03a` comes from the current builder, with the pilot task
  environment
  - The follow-up environment of `D70` will change the bundle: record the hash
    again before trial 1
