# Follow-up Matched Trials: Results

- The 12 formal trials of `D74`: Goose `A5i` and OpenCode `A7i` once on each of
  the 6 follow-up tasks, run on 2026-12-14 from 03:19 to 04:45 UTC
  in the frozen order, one at a time, each in a fresh Harbor job
- Protocol: `experiments/followup_protocol/protocol.md`, frozen in commit
  `9256a49` and corrected before trial 1 in `c3acb54` (the model identity
  check; no setting changed); `slots.json` recorded `c3acb54` at
  2026-12-14T03:19:55Z, before trial 1
- Model: `qwen3:8b` on Ollama 0.40.16, weights `a3de86cd...`; configs
  `A5i` `1e1745a2...` and `A7i` `60898123...`, as at the protocol commits
- Files:
  - `slots.json`: the state of each slot, written by the run before and after
    each launch
  - `results.json`: every field below, the full fingerprints, and the checks
  - `README.md`: this summary
- Outside every count: the Goose pilot of `D67` and `D68`, the qualification
  and isolation jobs, and the model-free validation jobs
- The submissions, the outputs, the verifier messages, the agent traces, and the
  request logs stay in the private dir of the follow-up, outside the repo

## Result

- No framework passed any task: Goose 0 / 6 and OpenCode 0 / 6 on the primary
  measure, and 0 / 6 scored trials each on the secondary measure
- Pairs: both passed 0, only Goose passed 0, only OpenCode passed 0, both failed
  6; no incomplete pair
- Every trial was scored at its first attempt: no infrastructure failure, no
  retry, and no unscored trial

## Paired Results

- Each cell: reward and timeout; the script and the required outputs at
  collection; the verifier's re-run of the final script on the visible input;
  the Harbor trial time and the agent phase; the earliest failure; the Harbor
  job ID
- "Runs, output not comparable": the final script runs, but its output fails
  the contract column check, so the verifier does not compare it with the
  collected file

| Case | Goose `A5i` | OpenCode `A7i` |
| :--- | :---------- | :------------- |
| `FTS-01A` | **0**, no timeout<br>script: yes; outputs: 1 of 1<br>re-run: runs, output not comparable<br>105.0 s trial, 83.2 s agent<br>`T2`: extra `close` column in `returns.csv`<br>`ea4f1ab3-61f4-4367-b3d8-15f2b52d095b` | **0**, agent timeout<br>script: yes; outputs: 0 of 1<br>re-run: exits with an error<br>621.5 s trial, 600.1 s agent<br>`solve.py` exits with `FileNotFoundError` (fixed input path)<br>`34619dd3-5712-4bcd-a160-532fc2625514` |
| `FTS-01B` | **0**, no timeout<br>script: yes; outputs: 1 of 1<br>re-run: runs, output not comparable<br>91.5 s trial, 72.8 s agent<br>`T2`: extra `close` column, columns out of order<br>`6f8df250-f451-433b-8588-d6b80a9ca69d` | **0**, agent timeout<br>script: yes; outputs: 0 of 1<br>re-run: exits with an error<br>620.0 s trial, 600.0 s agent<br>`solve.py` exits with `TypeError` (empty string in a float column)<br>`23a10fe7-42ac-48f2-9c67-ebaa68ab3ea9` |
| `FTS-02A` | **0**, agent timeout<br>script: yes; outputs: 2 of 2<br>re-run: exits with an error<br>616.1 s trial, 600.0 s agent<br>`T2`: extra `close` column in `returns.csv`; the final `solve.py` exits with `NameError`<br>`d31a80c0-9cda-4f5d-8662-2831c8c9180b` | **0**, agent timeout<br>script: no; outputs: 1 of 2<br>re-run: no script<br>624.2 s trial, 600.1 s agent<br>`T1`: no `solve.py`; files written straight to `output/`<br>`80f1eb16-ba43-4427-b2a2-ab1a6d49d6c2` |
| `FTS-03A` | **0**, no timeout<br>script: no; outputs: 0 of 1<br>re-run: no script<br>74.2 s trial, 57.2 s agent<br>`T1`: no `solve.py`, no output; session ended at 57 s<br>`e133e914-45d0-4535-bcb8-2e6af07915d6` | **0**, agent timeout<br>script: no; outputs: 0 of 1<br>re-run: no script<br>623.4 s trial, 600.1 s agent<br>`T1`: no `solve.py`, no output<br>`1c9366fc-ed28-4c94-b15b-16f46640c8c5` |
| `FTS-04A` | **0**, no timeout<br>script: yes; outputs: 0 of 1<br>re-run: exits with an error<br>81.0 s trial, 66.0 s agent<br>`solve.py` exits with `ValueError` (arrays of different lengths)<br>`437a42a5-fcbd-4602-8b45-a3d7e3065305` | **0**, agent timeout<br>script: no; outputs: 0 of 1<br>re-run: no script<br>621.3 s trial, 600.1 s agent<br>`T1`: no `solve.py`, no output<br>`b2cdea0c-6bee-418a-b4d6-33fec97511ae` |
| `FTS-05A` | **0**, no timeout<br>script: no; outputs: 0 of 2<br>re-run: no script<br>258.9 s trial, 224.4 s agent<br>`T1`: no `solve.py`, no output; session ended at 224 s<br>`15e16459-2387-4327-81b6-b102ef1b7105` | **0**, agent timeout<br>script: yes; outputs: 0 of 2<br>re-run: exits with an error<br>651.0 s trial, 600.1 s agent<br>`solve.py` exits with `NameError` (`json` not imported)<br>`e9f670e2-2f5d-41c7-90d8-49e6ccbc32d0` |

## Totals

| Measure                                  | Goose `A5i` | OpenCode `A7i` |
| :--------------------------------------- | :---------- | :------------ |
| Primary: passes out of 6 scheduled tasks | 0/6         | 0/6           |
| Secondary: passes out of scored trials   | 0/6         | 0/6           |
| Trials run (coverage)                    | 6/6         | 6/6           |
| Scored                                   | 6/6         | 6/6           |
| Unscored                                 | 0           | 0             |
| Retries                                  | 0           | 0             |
| Agent timeouts                           | 1/6         | 6/6           |
| Script delivered                         | 4/6         | 3/6           |
| Script plus every required output        | 3/6         | 0/6           |
| Final script runs on the visible input   | 2/6         | 0/6           |
| Output passes the format test `T2`       | 0/6         | 0/6           |
| Financial correctness fully assessed     | 0/6         | 0/6           |
| Financial correctness partly assessed    | 1/6         | 0/6           |
| Financial correctness unassessable       | 5/6         | 6/6           |

## Collected Files and Regenerated Files

- "At collection" means the files that Harbor collected from `/app/solution`
  and `/app/output`; in every trial, the copy report of the verifier lists the
  same file names and total bytes, so these are the graded files
- Goose on `FTS-02A` delivered `solve.py`, `missing_sessions.csv`, and
  `returns.csv`, but the final `solve.py` exits with `NameError` on the visible
  input: it cannot regenerate the collected outputs
- Goose on `FTS-01A` and `FTS-01B`: the final script runs on the visible input
  and writes the same non-contract columns; the verifier stops at the column
  check, so it does not establish that the re-run matches the collected values
- OpenCode on `FTS-02A` wrote `returns.csv` and an extra `input.csv` into
  `output/` with no submitted script

## Financial Correctness

- "Unassessable" means the run failed before the verifier compared any computed
  value with its expected value
- `fu.fts01a.A5i`: unassessable: returns.csv fails the contract column check on
  the visible input (T3) and on the hidden input (T5), and the comparison stops
  there; every T6 check finds the output unusable
- `fu.fts01a.A7i`: unassessable: no output at collection, and the script exits
  with an error on every input
- `fu.fts01b.A7i`: unassessable: no output at collection, and the script exits
  with an error on every input
- `fu.fts01b.A5i`: unassessable: returns.csv fails the contract column check on
  the visible input (T3) and on the hidden input (T5), and the comparison stops
  there; every T6 check finds the output unusable
- `fu.fts02a.A5i`: partly assessed: the returns fail the contract column check,
  and the final script exits with an error on the hidden input, so the returns
  and every hidden-input check are unassessable
  - Assessed: missing_sessions.csv at collection matches the expected
    missing-session set of the visible input: T3 finds no mismatch in it, and
    test_t6_missing_set_is_exact[visible] passes
- `fu.fts02a.A7i`: unassessable: no script, and the only output fails the
  contract column check
- `fu.fts03a.A7i`: unassessable: nothing was submitted
- `fu.fts03a.A5i`: unassessable: nothing was submitted
- `fu.fts04a.A5i`: unassessable: no output at collection, and the script exits
  with an error on every input
- `fu.fts04a.A7i`: unassessable: nothing was submitted
- `fu.fts05a.A7i`: unassessable: no output at collection, and the script exits
  with an error on every input
- `fu.fts05a.A5i`: unassessable: nothing was submitted

## Runtime Fields

- The tables use the Harbor trial time, `harbor_trial` in `results.json`, and
  show the agent phase, `agent_execution`, apart
  - `harbor_trial`: Harbor trial result.json, started_at to finished_at:
    environment setup, agent setup, agent phase, verifier, and the Harbor steps
    between them
  - `agent_execution`: the Harbor agent phase, which the 600 s agent limit
    bounds
- `results.json` also keeps 2 longer elapsed times, which are not used here:
  - `launcher_elapsed`: wall_s of the cohort summary: monotonic time around the
    capped launcher, which adds the steps of the Harbor job outside its trial;
    7.3 to 30.1 s above the trial time
  - `slot_elapsed`: slots.json started_utc to finished_utc, at 1 s resolution:
    the whole cohort runner call, which adds its checks, memory samples, and
    summary; 7.6 to 31.0 s above the trial time
- The status update during the run gave `slot_elapsed`, e.g., 125 s for
  `fu.fts01a.A5i`; the paired table after the run gave `harbor_trial`, 105.0 s
  for the same trial

## Slots

| Order | Trial | Case | Config | Task hash | Harbor job ID |
| :---- | :---- | :--- | :----- | :-------- | :------------ |
| 1 | `fu.fts01a.A5i` | `FTS-01A` | `A5i` Goose 1.61.1 | `842ccf134711...` | `ea4f1ab3-61f4-4367-b3d8-15f2b52d095b` |
| 2 | `fu.fts01a.A7i` | `FTS-01A` | `A7i` OpenCode 1.19.6 | `842ccf134711...` | `34619dd3-5712-4bcd-a160-532fc2625514` |
| 3 | `fu.fts01b.A7i` | `FTS-01B` | `A7i` OpenCode 1.19.6 | `7f74908a764f...` | `23a10fe7-42ac-48f2-9c67-ebaa68ab3ea9` |
| 4 | `fu.fts01b.A5i` | `FTS-01B` | `A5i` Goose 1.61.1 | `7f74908a764f...` | `6f8df250-f451-433b-8588-d6b80a9ca69d` |
| 5 | `fu.fts02a.A5i` | `FTS-02A` | `A5i` Goose 1.61.1 | `990871be948b...` | `d31a80c0-9cda-4f5d-8662-2831c8c9180b` |
| 6 | `fu.fts02a.A7i` | `FTS-02A` | `A7i` OpenCode 1.19.6 | `990871be948b...` | `80f1eb16-ba43-4427-b2a2-ab1a6d49d6c2` |
| 7 | `fu.fts03a.A7i` | `FTS-03A` | `A7i` OpenCode 1.19.6 | `2c9d77af0f18...` | `1c9366fc-ed28-4c94-b15b-16f46640c8c5` |
| 8 | `fu.fts03a.A5i` | `FTS-03A` | `A5i` Goose 1.61.1 | `2c9d77af0f18...` | `e133e914-45d0-4535-bcb8-2e6af07915d6` |
| 9 | `fu.fts04a.A5i` | `FTS-04A` | `A5i` Goose 1.61.1 | `ae6f54d3dfb1...` | `437a42a5-fcbd-4602-8b45-a3d7e3065305` |
| 10 | `fu.fts04a.A7i` | `FTS-04A` | `A7i` OpenCode 1.19.6 | `ae6f54d3dfb1...` | `b2cdea0c-6bee-418a-b4d6-33fec97511ae` |
| 11 | `fu.fts05a.A7i` | `FTS-05A` | `A7i` OpenCode 1.19.6 | `806e40f460d5...` | `e9f670e2-2f5d-41c7-90d8-49e6ccbc32d0` |
| 12 | `fu.fts05a.A5i` | `FTS-05A` | `A5i` Goose 1.61.1 | `806e40f460d5...` | `15e16459-2387-4327-81b6-b102ef1b7105` |

## Fingerprints

- The tree hash is the sha256 of the sorted JSON map from each relative path to
  the sha256 of its file; an empty dir gives `44136fa3...`, the hash of `{}`
- The private snapshot holds read-only copies of each Harbor job dir and its
  records; `results.json` has the full hashes, the hash of each file, and the
  hashes of the verifier files

| Trial | Solution tree | Output tree | Private snapshot tree |
| :---- | :------------ | :---------- | :-------------------- |
| `fu.fts01a.A5i` | `4d80e27bad26...` | `57128739f9ed...` | `a5b646afe9cb...` |
| `fu.fts01a.A7i` | `79a09f32772d...` | `44136fa355b3...` | `04e9fb7da207...` |
| `fu.fts01b.A7i` | `2e64771e9aa1...` | `44136fa355b3...` | `6888e222cc05...` |
| `fu.fts01b.A5i` | `7912e0f56f69...` | `2bd68150e1c5...` | `67780086ec17...` |
| `fu.fts02a.A5i` | `c243a2d23106...` | `dcd661406734...` | `cf2df7735237...` |
| `fu.fts02a.A7i` | `44136fa355b3...` | `480e6ba3ea17...` | `312bcb81046c...` |
| `fu.fts03a.A7i` | `44136fa355b3...` | `44136fa355b3...` | `647eb0b65b66...` |
| `fu.fts03a.A5i` | `44136fa355b3...` | `44136fa355b3...` | `9dcdbfafc393...` |
| `fu.fts04a.A5i` | `00486db9a991...` | `44136fa355b3...` | `88e7002ad5e1...` |
| `fu.fts04a.A7i` | `44136fa355b3...` | `44136fa355b3...` | `f3f908fd1bf4...` |
| `fu.fts05a.A7i` | `dbebebbb675c...` | `44136fa355b3...` | `badb50fc1e40...` |
| `fu.fts05a.A5i` | `44136fa355b3...` | `44136fa355b3...` | `32b4d1bf610d...` |
