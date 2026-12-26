# Follow-up Trials: Regrade and Visible-Output Diagnostic

- Post hoc checks of the 12 formal follow-up trials of
  `experiments/followup_trials/`, started from commit `b1aae19`; they
  change no formal reward, label, grader, or original file
- Protocol: frozen in `9256a49`, with the pre-trial identity-check
  correction `c3acb54`
- Regrade run on 2026-12-14 from 19:30 to 19:34 UTC; plan
  recorded at 19:30:19 UTC, before the first regrade
- Files:
  - `results.json`: every field below, the hashes, and the checks
  - `README.md`: this summary
- The submissions, the outputs, the verifier messages, the reference
  outputs, and the regrade jobs stay in the private dir of the follow-up

## Method

- Before any run, every file of each preserved trial was hashed again: all
  415 files matched their trial's `fingerprints.json`, and each tree
  hash matched `results.json` of `b1aae19` and the snapshot index
- One disposable workspace per slot: a fresh copy of the frozen task, whose
  files outside `solution/` equal the frozen task, checked by sha256
  - `solution/` holds no reference: `solve.sh` copies the saved
    `/app/solution` and `/app/output` files into place and runs nothing
  - An empty saved dir stays empty; a partial submission keeps only its
    saved files
  - The workspaces were removed after the run; their hashes are kept
- Each slot ran once, in the frozen order, with the Harbor oracle agent
  through the capped launcher; the separate verifier of each task ran
  unchanged, with no network route and its `tmpfs` caps
- Goose, OpenCode, the project model server (11435), and the proxy (11436)
  stayed stopped; the `model_relay` sidecar stays in the unchanged
  environment, but nothing listened on 11436 and the oracle agent sends no
  model request

## Two Kinds of Evidence for the Graded Files

- Snapshot hashes: the sha256 of each saved file, verified before use; the
  regrade also hashed the files that Harbor collected and handed to the
  verifier, and they equal the snapshot hashes in all 12 slots
- Verifier copy log: the original verifier logged only the copied names,
  the dropped names, and the total bytes per dir, not hashes
  - So the original graded bytes are tied to the snapshot by names and
    byte counts only; the regrade log equals the original log in all 12

## Result

- All 12 regrades reproduced the original reward, every group result,
  every test identity and status, the failed-test set, and the first failed
  test: reward 0 in 12 of 12 slots, as originally
- Failure texts: 38 of 149 byte-identical; 143 of 149 after
  replacing memory addresses, run wall times, and random run dirs; 149 of
  149 when pytest's shortened `where` lines are left out too
- One recorded discrepancy, in slot 11 (OpenCode, FTS-05A): 6 texts differ
  after normalization only in pytest's shortened `where` line, cut one
  character later because a run's wall time had one more digit; the error
  and the test results are the same
- Harbor exit code 0 and no exception in 12 of 12; no artifact failed
- The private originals and `experiments/followup_trials/` kept the same
  hashes before and after the regrade

## Regrade Comparison

| Slot | Trial | Job IDs | Restored files | Reward | Groups t1-t6 | Tests passed | Failed tests | Failure texts | Copy log, file hashes | Discrepancy |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | Goose `A5i`<br>FTS-01A | original `ea4f1ab3-61f4-4367-b3d8-15f2b52d095b`<br>regrade `764fd3c2-8c72-40c0-8301-8d207c4b11b8` | solution: `solve.py`<br>output: `returns.csv` | 0 / 0 | 1 0 0 0 0 0<br>same | 3 of 9 / 3 of 9 | 6, same set<br>first: same | raw 2 of 6<br>normalized 6 of 6<br>no `where` 6 of 6 | log same<br>sha256 = snapshot | none |
| 2 | OpenCode `A7i`<br>FTS-01A | original `34619dd3-5712-4bcd-a160-532fc2625514`<br>regrade `d07bf5e3-e5f1-4c47-91d5-481804511f57` | solution: `solve.py`<br>output: empty | 0 / 0 | 0 0 0 0 0 0<br>same | 2 of 9 / 2 of 9 | 7, same set<br>first: same | raw 3 of 7<br>normalized 7 of 7<br>no `where` 7 of 7 | log same<br>sha256 = snapshot | none |
| 3 | OpenCode `A7i`<br>FTS-01B | original `23a10fe7-42ac-48f2-9c67-ebaa68ab3ea9`<br>regrade `5cd1be63-bb3a-4d38-9d0f-eb622f04bdba` | solution: `solve.py`<br>output: empty | 0 / 0 | 0 0 0 0 0 0<br>same | 2 of 20 / 2 of 20 | 18, same set<br>first: same | raw 3 of 18<br>normalized 18 of 18<br>no `where` 18 of 18 | log same<br>sha256 = snapshot | none |
| 4 | Goose `A5i`<br>FTS-01B | original `6f8df250-f451-433b-8588-d6b80a9ca69d`<br>regrade `5d532f0b-a24e-4a5a-92de-9306b207cfa7` | solution: `solve.py`<br>output: `returns.csv` | 0 / 0 | 1 0 0 0 0 0<br>same | 3 of 20 / 3 of 20 | 17, same set<br>first: same | raw 2 of 17<br>normalized 17 of 17<br>no `where` 17 of 17 | log same<br>sha256 = snapshot | none |
| 5 | Goose `A5i`<br>FTS-02A | original `d31a80c0-9cda-4f5d-8662-2831c8c9180b`<br>regrade `91a97bd1-3ee4-436b-a67e-fd6b2521fe9c` | solution: `solve.py`<br>output: `missing_sessions.csv`, `returns.csv` | 0 / 0 | 1 0 0 0 0 0<br>same | 4 of 22 / 4 of 22 | 18, same set<br>first: same | raw 2 of 18<br>normalized 18 of 18<br>no `where` 18 of 18 | log same<br>sha256 = snapshot | none |
| 6 | OpenCode `A7i`<br>FTS-02A | original `80f1eb16-ba43-4427-b2a2-ab1a6d49d6c2`<br>regrade `1b7fd201-b2fd-4ae5-b622-07c0cfbb11dd` | solution: empty<br>output: `input.csv`, `returns.csv` | 0 / 0 | 0 0 0 0 0 0<br>same | 1 of 22 / 1 of 22 | 21, same set<br>first: same | raw 4 of 21<br>normalized 21 of 21<br>no `where` 21 of 21 | log same<br>sha256 = snapshot | none |
| 7 | OpenCode `A7i`<br>FTS-03A | original `1c9366fc-ed28-4c94-b15b-16f46640c8c5`<br>regrade `bd76d227-9f39-47d2-b53d-114fbb363c23` | solution: empty<br>output: empty | 0 / 0 | 0 0 0 0 0 0<br>same | 1 of 9 / 1 of 9 | 8, same set<br>first: same | raw 4 of 8<br>normalized 8 of 8<br>no `where` 8 of 8 | log same<br>sha256 = snapshot | none |
| 8 | Goose `A5i`<br>FTS-03A | original `e133e914-45d0-4535-bcb8-2e6af07915d6`<br>regrade `cb943cfb-1c58-47ad-b9fc-66c55d7e5cb6` | solution: empty<br>output: empty | 0 / 0 | 0 0 0 0 0 0<br>same | 1 of 9 / 1 of 9 | 8, same set<br>first: same | raw 4 of 8<br>normalized 8 of 8<br>no `where` 8 of 8 | log same<br>sha256 = snapshot | none |
| 9 | Goose `A5i`<br>FTS-04A | original `437a42a5-fcbd-4602-8b45-a3d7e3065305`<br>regrade `a2eed6aa-47d8-4352-a0c4-3ea902b68929` | solution: `solve.py`<br>output: empty | 0 / 0 | 0 0 0 0 0 0<br>same | 2 of 14 / 2 of 14 | 12, same set<br>first: same | raw 3 of 12<br>normalized 12 of 12<br>no `where` 12 of 12 | log same<br>sha256 = snapshot | none |
| 10 | OpenCode `A7i`<br>FTS-04A | original `b2cdea0c-6bee-418a-b4d6-33fec97511ae`<br>regrade `1338ef08-fd88-44e0-8ba2-ab9205603468` | solution: empty<br>output: empty | 0 / 0 | 0 0 0 0 0 0<br>same | 1 of 14 / 1 of 14 | 13, same set<br>first: same | raw 4 of 13<br>normalized 13 of 13<br>no `where` 13 of 13 | log same<br>sha256 = snapshot | none |
| 11 | OpenCode `A7i`<br>FTS-05A | original `e9f670e2-2f5d-41c7-90d8-49e6ccbc32d0`<br>regrade `fda94272-8135-4d02-bc4a-1559d33d3922` | solution: `solve.py`<br>output: empty | 0 / 0 | 0 0 0 0 0 0<br>same | 2 of 12 / 2 of 12 | 10, same set<br>first: same | raw 3 of 10<br>normalized 4 of 10<br>no `where` 10 of 10 | log same<br>sha256 = snapshot | pytest `where` line cut differs in 6 texts |
| 12 | Goose `A5i`<br>FTS-05A | original `15e16459-2387-4327-81b6-b102ef1b7105`<br>regrade `3560f5e0-fe74-4b5f-8c5b-d55478277ce7` | solution: empty<br>output: empty | 0 / 0 | 0 0 0 0 0 0<br>same | 1 of 12 / 1 of 12 | 11, same set<br>first: same | raw 4 of 11<br>normalized 11 of 11<br>no `where` 11 of 11 | log same<br>sha256 = snapshot | none |

- Reward and tests passed: original / regrade; groups: original, then the
  regrade; every failed-test name is in `results.json`

## Visible-Output Diagnostic: Goose on FTS-01A and FTS-01B

- Post hoc, not a formal score: the formal reward stays 0, and the formal
  failure, the extra `close` column, stands
- Inputs: the preserved `returns.csv` of each trial and the reference
  output of the visible input of the frozen task; the visible input equals
  the input that Goose saw
- Rows align by the required key `date` as exact text; duplicate keys or a
  missing key column would make the comparison unassessable
- A required float compares with `|a - e| <= atol + rtol * |e|`, with
  `rtol` 1e-9 and `atol` 1e-12 of the task; an empty field agrees only
  with an empty field

| Trial | Job ID | Rows: reference, submitted | Missing, duplicate, extra rows | Alignment | Field | Values matched / compared | Missing-value agreement | Max absolute error |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Goose `A5i`<br>FTS-01A | `ea4f1ab3-61f4-4367-b3d8-15f2b52d095b` | 260, 260 | 0, 0, 0 | unambiguous<br>260 keys matched<br>same row order | `simple_return` | 259 / 259 | 1 of 1 reference empties; 0 extra empty | 0 (exact) |
| Goose `A5i`<br>FTS-01B | `6f8df250-f451-433b-8588-d6b80a9ca69d` | 250, 250 | 0, 0, 0 | unambiguous<br>250 keys matched<br>same row order | `simple_return`<br>`cumulative_return` | 0 / 248<br>0 / 250 | 0 of 1 reference empties; 1 extra empty<br>0 of 0 reference empties; 0 extra empty | 0.0653<br>0.176 |

- FTS-01A: every defined `simple_return` on the visible input matches the
  reference within the tolerance, and the one empty field is in the same
  row
  - Each of the 6 failed tests of the formal grade fails on the columns,
    the hidden-input tests included, so the values on the hidden input
    stay unassessed
- FTS-01B: the rows align, but no value of `simple_return` or
  `cumulative_return` matches; the one empty `simple_return` is in a middle
  row instead of the first
  - A one-row shift, a sign change, or a reversed date order of the
    reference does not explain the values; the cause is not established

## Private Evidence

- `<PRIVATE>/regrade/`: `plan.json` (written before the run), `build.json`,
  `state.json`, `comparison.json`, `diagnostic_goose_visible.json`,
  `diagnostic_goose_01b_patterns.json`, the 12 regrade jobs in `jobs/`, and
  the scripts in `tools/`
- The original snapshot stays in `<PRIVATE>/trials/preserved/`, read-only
