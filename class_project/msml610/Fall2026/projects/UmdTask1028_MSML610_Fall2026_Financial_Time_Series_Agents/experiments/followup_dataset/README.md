# Follow-up Dataset of 6 Cases

- Completes the 6-task follow-up dataset of `D69` (Step 5), run on 2026-12-13
  (local date), before any follow-up trial
  - Fresh private instances of FTS-01A, FTS-01B, and FTS-02A, from the private
    master seed of `D70`, with the frozen generators, references, and graders
  - Built with `--environment followup`, the isolated environment of Goose
    `A5i` and OpenCode `A7i` (`D70`, `D71`)
  - Model-free validation: the Harbor Oracle agent runs each reference and one
    established wrong solution, outside every research metric, rate, and
    denominator
- `plan.json`: the bundle hashes, the expected outcome of each job, and the
  rejection rule, recorded before the jobs
- `results.json`: what each check and each job produced
- `manifest.json`: the readiness manifest of the 6 cases
- The private seed, the data, the bundles, the job dirs, the runtime captures,
  and the logs stay in the private dir of the follow-up, outside the repo
  - Only hashes, counts, test names, and job IDs enter this dir
- The new inputs differ from the published pilot inputs: every price file
  differs, with at most 1 equal close per file; the dates, the calendar, and
  `params.json` come from the spec and are the same
  - The instruction, the verifier, the grading library, the contract, and the
    tolerances of each bundle are byte-identical to the published pilot bundle
  - The published pilot still builds with its hashes `dd6ba16d`, `46c384eb`,
    `173a9fda`, and `tree_sha256` `f1b469ec`
- A wrong solution counts as rejected only if its job finishes without an
  exception, every failure is counted, and its intended financial test fails on
  every input: a zero from a crash or an infrastructure error does not count

## Readiness Manifest

- Isolation environment of every bundle: `environment/Dockerfile` `d53c3c4c...`
  and `docker-compose.yaml` `514bfda4...`, as in `net_check`; agents image
  `64eb45c8...`, relay image `2efb9dbd...`

| Case      | Final bundle hash | Reference job, reward | Negative job, reward  | Observed reason for rejection                                                  |
| :-------- | :---------------- | :-------------------- | :-------------------- | :----------------------------------------------------------------------------- |
| `FTS-01A` | `842ccf13...`     | `686381f2`, 1 (9/9)   | `36846d0f`, 0 (5/9)   | first-session return 0, not empty: `first_row_empty_and_kept` fails            |
| `FTS-01B` | `7f74908a...`     | `c4d805a7`, 1 (20/20) | `3f32bde4`, 0 (16/20) | returns summed, not compounded: `cumulative_return_compounds` fails            |
| `FTS-02A` | `990871be...`     | `d31fa07b`, 1 (22/22) | `be037623`, 0 (18/22) | prices forward-filled across gaps: `no_return_across_a_gap` fails              |
| `FTS-03A` | `2c9d77af...`     | `343f268f`, 1 (9/9)   | `6a3422cb`, 0 (7/9)   | population std: values low by `sqrt((w - 1) / w)` in `T3` and `T5`             |
| `FTS-04A` | `ae6f54d3...`     | `9b2a299b`, 1 (14/14) | `662c81a0`, 0 (9/14)  | moving average includes `r_t`: the 3 future perturbations fail                 |
| `FTS-05A` | `806e40f4...`     | `38e13e28`, 1 (12/12) | `104f6dfd`, 0 (6/12)  | random split: split boundary and held-out leakage tests fail                   |

- The full hashes and job IDs are in `manifest.json`
- FTS-03A to FTS-05A reuse the evidence of `experiments/followup_bundles/` and
  `experiments/followup_fts05a/`, after a check that the recorded bundle hashes
  equal the current ones
- A rebuild of all 6 bundles reproduces the 6 hashes, byte for byte
