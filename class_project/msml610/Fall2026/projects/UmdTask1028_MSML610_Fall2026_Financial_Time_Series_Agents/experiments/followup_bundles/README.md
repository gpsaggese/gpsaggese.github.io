# Follow-up Bundles of FTS-03A and FTS-04A

- Validation of the bundles to freeze for the follow-up (`D71`), run on
  2026-12-13, before any follow-up trial
  - Outside every research metric, rate, and denominator
  - No model and no agent: the Harbor Oracle agent runs the reference or one
    preselected wrong solution
- `plan.json`: the environment criteria, the task hashes, and the expected outcome
  of each job, recorded before the jobs
- `results.json`: what each check and each job produced
  - The private seed, the data, the bundles, the job dirs, the runtime captures,
    and the logs stay in the private dir of the follow-up, outside the repo
  - Only hashes, counts, test names, and job IDs enter this dir
- Bundles, built with `--environment followup` from the private data
  - `fts-03a`: `2c9d77af0f1866d0ade3be7b6c23c486511b3ebfeb4f6d459059dd60c64bb920`
    - Only `environment/Dockerfile` and `docker-compose.yaml` differ from the
      pilot-environment bundle of Step 2 (`ef0a272c...`)
  - `fts-04a`: `ae6f54d3dfb15a8519c36a03c044c0c844d5872fde383404247f0d1e0bcb9338`
  - Each bundle has the environment files of the network check of `A5i` and
    `A7i`, byte for byte, and the same `task.toml` sections; the image IDs match
    the demonstrated ones
- Jobs, each as predicted

  | Job                                 | Harbor job ID                          | Reward | Tests | Failed                               |
  | :---------------------------------- | :------------------------------------- | -----: | ----: | :----------------------------------- |
  | `fts03a.fz.oracle`                  | `343f268f-d5f6-415e-96a6-974d227c1b3a` |      1 |  9/9  | none                                 |
  | `fts03a.fz.neg_population_std`      | `6a3422cb-1263-4723-b4e4-282122cdbee5` |      0 |  7/9  | `T3`, `T5`: factor `sqrt((w - 1) / w)` |
  | `fts04a.fz.oracle`                  | `9b2a299b-8a7a-4567-82d7-a5f3cc57dcc4` |      1 | 14/14 | none                                 |
  | `fts04a.fz.neg_ma_includes_current` | `662c81a0-2615-473a-912f-6c8b29f34917` |      0 |  9/14 | `T3`, `T5`, `T6` future perturbation |

  - The FTS-04A wrong solution averages `r_{t-w+1}, ..., r_t`, so a feature uses
    its own target: changing the closes from the cut date on changes
    `ret_ma_5` and `ret_ma_20` of the cut-date row at all 3 cuts, while the prefix
    and the sensitivity tests pass
- In every job, the agent container ran only on an internal network, with no
  default route, no public URL reachable, and no bind mount
- The default build still gives the 3 pilot bundles with their published hashes
