# Follow-up Release: Reproduce the 6 Tasks and Their Grades

- The materials and the commands to rebuild the 6 follow-up tasks of `D69` to
  `D74` and to regrade the 12 saved submissions of the formal trials, released
  by `D75`
- Results:
  - `experiments/followup_trials/README.md`: the 12 formal trials, Goose `A5i`
    0 / 6 and OpenCode `A7i` 0 / 6
  - `experiments/followup_regrade/README.md`: the regrade, which reproduced the
    reward, the group results, and the failed tests of all 12
- Protocol: `experiments/followup_protocol/protocol.md`, frozen in `9256a49`
  and corrected before trial 1 in `c3acb54`

## Files

| File | Content |
| :-- | :-- |
| `master_seed.txt` | The benchmark-only master seed of the follow-up data (`D70`) |
| `task_hashes.json` | The frozen hash of each task, the hash of each task file, `tree_sha256`, and the image IDs of the trials |
| `submissions/manifest.json` | Per slot: trial, framework, case, frozen task hash, Harbor job ID, reward, and each saved file with its sha256 and size; an empty dir is recorded as empty |
| `submissions/<trial>/` | The files Harbor collected from `/app/solution` and `/app/output` after the agent phase; `solve.py` is stored as `solve.py.txt` |
| `regrade.sh` | Checks the rebuilt tasks, builds the regrade task copies, runs them, and compares the grades |

- The submissions are untrusted agent files: do not run them on the host
  - `regrade.sh` restores `solve.py` only inside a task copy, and only the
    verifier container runs it, as `runner`, with no network
- The data, the expected outputs, and the task bundles are not stored here:
  the commands below regenerate them byte for byte from the seed

## Requirements

- A clone of the fork at this commit or later, and `bash` and `python3` on the
  host
- Docker, with 3 local images
  - `fin_ts_agents_bench:0.1.0`, from `bash bench/build.sh`; the rebuild below
    needs only this image
  - `fin_ts_agents_agents:0.1.0`, built from
    `experiments/followup_isolation/images/agents/Dockerfile`; it downloads
    Goose and OpenCode at build time; the regrade uses it only as the base of
    the agent container, and runs no agent
  - `fin_ts_agents_model_relay:0.1.0`, built from
    `experiments/followup_isolation/images/model_relay/`; the frozen task
    environment starts it, and the regrade sends it no request
  - The image IDs of the trials are in `task_hashes.json`; a rebuilt image may
    get another ID, which is not part of any task hash
- For the regrade: Harbor 0.27.0 as in `D50`, at
  `~/.local/share/fin_ts_agents/harbor-0.27.0/bin/harbor` or at the path of
  `FIN_TS_AGENTS_HARBOR_BIN`, and macOS, for the capped launcher of `D53`

## Rebuild the 6 Tasks

- Run in `bash`, from the root of the clone; the build runs in the bench image,
  with no network and read-only sources, into new dirs outside the repo
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents
  > docker image inspect --format '{{.Id}}' fin_ts_agents_bench:0.1.0
  > TMP=$(mktemp -d)
  > mkdir "$TMP/src" "$TMP/data" "$TMP/out"
  # Export the committed project dir.
  > git archive --format=tar HEAD | tar -x -C "$TMP/src"
  > CASES="--case_id FTS-01A --case_id FTS-01B --case_id FTS-02A --case_id FTS-03A --case_id FTS-04A --case_id FTS-05A"
  > RUN="docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v $TMP/src:/src:ro -v $TMP/data:/data -v $TMP/out:/out -w /src fin_ts_agents_bench:0.1.0"
  # Generate the visible and hidden inputs from the seed, then the expected
  # outputs, then the 6 bundles with the isolated environment of the trials.
  > $RUN python fin_ts_agents_generate_data.py --output_dir /data $CASES \
      --master_seed_file experiments/followup_release/master_seed.txt
  > $RUN python fin_ts_agents_make_expected.py --data_dir /data $CASES
  > $RUN python harbor/fin_ts_agents_build_tasks.py --output_dir /out \
      --data_dir /data $CASES --environment followup
  # Compare each task hash with the frozen one.
  > bash experiments/followup_release/regrade.sh check "$TMP/out"
  ```
- Expected: `generated 6 cases, data_version a985ce91db08`,
  `make_expected: 6 of 6 cases written, 0 problems`, and `built 6 task dirs`
  with `tree_sha256`
  `f93056972204ef81deb9e9eaecf0937f3bab084522c0727bf4addb0f4788b615`; `check`
  prints `matches` for each task

  | Task | Frozen task hash |
  | :-- | :-- |
  | `fts-01a` | `842ccf134711fdec57607c240390038ff200425093845dc69ef49d3e5ab7943a` |
  | `fts-01b` | `7f74908a764f3fca861e345801a4b27463699ceaa3eeb925f57eac56f79cc229` |
  | `fts-02a` | `990871be948bf4f088a9c2254faddda684b5f68bbf0337cc331a0ae80d13edda` |
  | `fts-03a` | `2c9d77af0f1866d0ade3be7b6c23c486511b3ebfeb4f6d459059dd60c64bb920` |
  | `fts-04a` | `ae6f54d3dfb15a8519c36a03c044c0c844d5872fde383404247f0d1e0bcb9338` |
  | `fts-05a` | `806e40f460d5a52f268e379cd1fd132242c6f603a44b05092486249c6816ed56` |

- The build warns that it cannot read the image IDs: the bench image has no
  `docker` CLI; the IDs are not part of the hashes

## Regrade the 12 Submissions

- Run in `bash`, from the project dir, after the rebuild, in the same shell
  ```bash
  > WORK=$(mktemp -d)
  # One task copy per slot: the rebuilt bundle with only solution/ changed.
  > bash experiments/followup_release/regrade.sh build "$TMP/out" "$WORK"
  # Each slot once, with the oracle agent; about 20 s per slot.
  > bash experiments/followup_release/regrade.sh run "$WORK"
  # The grade of each slot, against the original verifier results.
  > bash experiments/followup_release/regrade.sh report "$WORK"
  ```
- Expected: reward 0 in each slot, the tests passed below, and
  `12 of 12 slots equal the original verifier results`

  | Slot | Trial | Tests passed |
  | :-- | :-- | :-- |
  | 1 | Goose FTS-01A | 3 / 9 |
  | 2 | OpenCode FTS-01A | 2 / 9 |
  | 3 | OpenCode FTS-01B | 2 / 20 |
  | 4 | Goose FTS-01B | 3 / 20 |
  | 5 | Goose FTS-02A | 4 / 22 |
  | 6 | OpenCode FTS-02A | 1 / 22 |
  | 7 | OpenCode FTS-03A | 1 / 9 |
  | 8 | Goose FTS-03A | 1 / 9 |
  | 9 | Goose FTS-04A | 2 / 14 |
  | 10 | OpenCode FTS-04A | 1 / 14 |
  | 11 | OpenCode FTS-05A | 2 / 12 |
  | 12 | Goose FTS-05A | 1 / 12 |

- The formal trials themselves need the agents and the local model of
  `experiments/followup_protocol/protocol.md`; rerunning them gives new agent
  outputs, not the recorded ones

## Verified and Not Verified

- Verified on the project's Mac, from the committed files of the release
  commit: the rebuild above reproduced `tree_sha256`, every file hash, and the
  6 task hashes; `regrade.sh` reproduced the 12 grades
- Not verified: building the 3 images on a clean machine, and the regrade on
  Linux, where the capped launcher does not run
- Not released, and kept on the project's Mac: the agent traces, the model
  request logs, the container captures, the Harbor job dirs, and the server
  logs; they hold host paths, and no grade depends on them
