# Experiment 2 Release: Reproduce the 8 Tasks, the Grades, the Metrics, and the Figures

- The materials and the commands to rebuild the 8 synthetic tasks of
  Experiment 2, to inspect and regrade the 48 saved submissions of its formal
  trials without any model, to recompute its metrics, and to regenerate its 7
  figures
- Results: `experiments/exp2_trials/README.md`; primary outcome 2 of 48
  (Goose `A5i16` 0 / 16, OpenCode `A7i16` 1 / 16, OpenHands `A8b` 1 / 16)
- Protocol: `experiments/exp2_protocol/protocol.md` and `matrix.json`, frozen
  in `f864865` (`D92`); the one change to a frozen file during the matrix is
  `D93` (`ea85f96`), host-side bookkeeping after grading
- Decisions: `D89` to `D96` in `docs/03-decisions.md`
- The data is synthetic only: no historical market data was used, and the
  historical versus synthetic question stays open (`D89`)

## What This Release Shows

- Kept apart, each claimed only as far as it was run on 2026-12-18 (section
  "Verified and Not Verified"):

| Claim | Status |
| :-- | :-- |
| 1. Figure regeneration | Shown: the 7 PNGs byte-identical; the 7 PDFs identical except their `/CreationDate` |
| 2. Metric recomputation | Shown for every metric that the public files support; 3 metrics rest on records of the original runs (section "Recompute the Metrics") |
| 3. Saved-submission regrade | Shown: 48 of 48 rewards, group results, and per-test outcomes equal the original verifier results |
| 4. Original agent trial reproduction | Not possible and not claimed: the agents sample from `qwen3:8b` without a seed; a new run gives new submissions |
| 5. Independent clean-machine reproduction | Not shown: claims 1 to 3 ran on the project's Mac, from a fresh export of this release, with the existing local images |

## Files

| File | Content |
| :-- | :-- |
| `master_seed.txt` | The benchmark-only master seed of Experiment 2 (`D76`); it seeds the synthetic data and nothing else |
| `task_hashes.json` | The frozen hash of each task, the hash of each task file, `tree_sha256`, `data_version`, the instruction hashes, the sha256 of the frozen configuration files, the image IDs, and the model digests of the trials |
| `submissions/manifest.json` | Per slot: order, framework, config, case, attempt, task hash, Harbor job and trial, reward, exception, each saved file with its sha256 and size, each link as text, each excluded dir with its counts and tree hash, and whether the submission is empty |
| `submissions/<slot>/` | The regular files Harbor collected from `/app/solution` and `/app/output` after the agent phase; Python and shell sources are stored as `<name>.txt` |
| `evidence/original_tests.json` | The original verifier results of each slot: `reward.json` and, per test, its name, group, tag, and outcome; no failure message |
| `evidence/tool_events.json` | The tool-call outcomes of each trial in order, `1` a success and `0` a failure, with the record they come from (`D95`) |
| `regrade.sh` | Checks the rebuilt tasks, builds the regrade task copies, runs them, and compares the grades |
| `fin_ts_agents_exp2_metrics.py` | Recomputes the metrics from the public files and a regrade, and compares each with `experiments/exp2_trials/metrics.json` |

- The submissions are untrusted agent files: do not run them on the host
  - `regrade.sh` restores a `.txt` source under its original name only inside
    a task copy, and only the verifier container runs it, as `runner`, with no
    network
  - `fin_ts_agents_exp2_metrics.py` reads the saved outputs as data and runs
    nothing
- The data, the expected outputs, and the task bundles are not stored here: the
  commands below regenerate them byte for byte from the seed

## Public and Private Dependencies

| Step | Public: in the repo | Private: kept on the project's Mac |
| :-- | :-- | :-- |
| Rebuild the 8 tasks | This dir: seed and hashes; the generators, the cases, the builder, the `exp2` template | None |
| Verify the frozen task hashes | `task_hashes.json`, `experiments/exp2_protocol/matrix.json` | None |
| Inspect the 48 submissions | `submissions/` and its manifest | The 2 excluded virtual environments (below) |
| Regrade without a model | `regrade.sh`; Harbor 0.27.0 and the 3 images, rebuilt from the repo | None |
| Recompute the metrics | `fin_ts_agents_exp2_metrics.py`, `evidence/`, `experiments/exp2_trials/results.json` | The raw session stores and traces behind `evidence/tool_events.json`, the runner summaries behind the runtimes |
| Regenerate the figures | `experiments/exp2_figures/fin_ts_agents_exp2_figures.py`, `experiments/exp2_trials/results.json`, `metrics.json` | None |
| Verify the configuration | `experiments/exp2_eligibility/`, `protocol.md`, `task_hashes.json` | The model server log; the model weights are public (`qwen3:8b`, digest in `task_hashes.json`) |

## Excluded Artifacts

| Artifact | Why excluded | Does it limit reproduction? |
| :-- | :-- | :-- |
| The 2 Python virtual environments that Goose built in `/app/solution/venv/` (`x2.fts04a.A5i16.a2`, `x2.fts07a.A5i16.a2`), 859 regular files and 3 links each | Installed third-party packages and their links, not agent work; the verifier copies only regular files and never uses them | No for the grades: the regrade without them gave the original reward and every original test outcome; the manifest keeps their counts and tree hash, which only the private copy can check |
| Active links | A link can point anywhere on the machine that resolves it (`D39`, `D93`) | No: the 1 link outside the excluded dirs, `x2.fts01a.A7i16.a1` `solution/solve.py` to `/app/solution/solve.sh`, is recorded as text and recreated only inside the task container (`D96`) |
| Verifier failure messages | They hold untrusted agent stderr and random scratch paths | No: the regrade writes its own messages; the comparison uses rewards, groups, and test outcomes |
| Agent traces, session databases (`sessions.db`, `opencode.db`), stdout streams | Raw logs of the agents, with host paths; not needed for any grade | Partly: error recovery uses the released outcome sequences of `evidence/tool_events.json`, which cannot be rederived without them |
| Model request logs and runner summaries | Infrastructure logs with host paths | Partly: the runtimes and the request counts in `experiments/exp2_trials/results.json` cannot be rederived |
| Harbor job dirs and the server log | Host paths and container captures | No for the grades; yes for the original run times |
| The isolation captures of each trial | Container inspection output with host details | The isolation results stay as recorded in `experiments/exp2_trials/slots.json` |

## Requirements

- A clone of the fork at the commit of this release or later, with `bash` and
  `python3` on the host
  - The checks, the regrade comparison, and the metric script need only the
    Python standard library
  - The figures need `matplotlib` 3.11.2 and `numpy` 2.5.5 (tested on Python
    3.14.6)
- Docker, with 3 local images
  - `fin_ts_agents_bench:0.1.0`, from `bash bench/build.sh`; the rebuild
    needs only this image
  - `fin_ts_agents_agents:0.2.0`, built from
    `experiments/exp2_eligibility/images/agents_v2/Dockerfile` (`D78`, `D91`)
    on top of `fin_ts_agents_agents:0.1.0` of
    `experiments/followup_isolation/images/agents/Dockerfile`; the 2 builds
    download Goose, OpenCode, and the OpenHands SDK; the regrade uses the image
    only as the base of the task container and runs no agent
  - `fin_ts_agents_model_relay:0.1.0`, from
    `experiments/followup_isolation/images/model_relay/`; the frozen task
    environment starts it, and the regrade sends it no request
  - The image IDs of the trials are in `task_hashes.json`; a rebuilt image
    may get another ID, which is not part of any task hash
- For the regrade: Harbor 0.27.0 as in `D50`, at
  `~/.local/share/fin_ts_agents/harbor-0.27.0/bin/harbor` or at the path of
  `FIN_TS_AGENTS_HARBOR_BIN`, and macOS, for the capped launcher of `D53`
- No model server: `regrade.sh run` refuses to start while port 11435 or 11436
  listens

## 1. Rebuild the 8 Tasks

- Run in `bash`, from the root of the clone; the build runs in the bench image,
  with no network and read-only sources, into new dirs outside the repo
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents
  > docker image inspect --format '{{.Id}}' fin_ts_agents_bench:0.1.0
  > TMP=$(mktemp -d)
  > mkdir "$TMP/data" "$TMP/out"
  > CASES="--case_id FTS-01A --case_id FTS-01B --case_id FTS-02A --case_id FTS-03A --case_id FTS-04A --case_id FTS-05A --case_id FTS-07A --case_id FTS-09A"
  > RUN="docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v $(pwd):/src:ro -v $TMP/data:/data -v $TMP/out:/out -w /src fin_ts_agents_bench:0.1.0"
  # Generate the visible and hidden inputs from the seed, then the expected
  # outputs, then the 8 bundles with the isolated environment of the trials.
  > $RUN python fin_ts_agents_generate_data.py --output_dir /data $CASES \
      --master_seed_file experiments/exp2_release/master_seed.txt
  > $RUN python fin_ts_agents_make_expected.py --data_dir /data $CASES
  > $RUN python harbor/fin_ts_agents_build_tasks.py --output_dir /out \
      --data_dir /data $CASES --environment exp2
  # Compare each task hash with the frozen one.
  > bash experiments/exp2_release/regrade.sh check "$TMP/out"
  ```
- Expected: `data_version` `4fd4faef809b` in `$TMP/data/manifest.json`,
  `built 8 task dirs` with `tree_sha256`
  `9dd2a72351d7ec8e93908f89f1588c96ee9698001c2db1ef94272020f00a812a`, and
  `matches` for each task:

  | Task | Frozen task hash |
  | :-- | :-- |
  | `fts-01a` | `4d03451b28bad5ce5422d5fa8c203e0e77b379bacd4279b3c758bbd0b93544c6` |
  | `fts-01b` | `d3846f99dad8032e699113efb8d3db3bfa22c27f8911a97d277ae1499952d4ed` |
  | `fts-02a` | `ae98f563f3304f876519a1ae214147bd61e19548d43811952a911a8926cba220` |
  | `fts-03a` | `61bfae79c5b22916de6aa9e3b258c90fd297586bc5e61727988939036fb1facd` |
  | `fts-04a` | `3683cb13fdb48316e00af5c3571162a79d1649a7bb787cb9f1622faa2e2cdf4b` |
  | `fts-05a` | `499ea96f3120e5fdf6a7787e73c2756d19975437c69d53ba1d576ce1b7d6239c` |
  | `fts-07a` | `0dd16acd6cdf7ea11f6fcf3ab544b83470e43502dda9489ae8acfbde65a4ff35` |
  | `fts-09a` | `f435ff03ec3a8987c09389d5f009fac48f8553e73d340a69a70fc6ffe47cc4df` |

- The build warns that it cannot read the image IDs: the bench image has no
  `docker` CLI; the IDs are not part of the hashes

## 2. Inspect the Saved Submissions

- `submissions/manifest.json` lists all 48 slots in the frozen order
  - 38 saved files: 26 Python or shell sources stored as `.txt`, and 12 data
    outputs (`.csv`, `.json`) stored as collected
  - 21 slots are empty: Harbor collected no file from `/app/solution` or
    `/app/output`; `x2.fts07a.A5i16.a2` holds only an excluded virtual
    environment
  - 1 link, recorded in `links`; 2 excluded dirs, recorded in `excluded`
- Each saved file must have the sha256 of the manifest; `regrade.sh build`
  checks them all

## 3. Regrade the 48 Submissions

- Run in `bash`, from the project dir, after the rebuild, in the same shell
  ```bash
  > WORK=$(mktemp -d)
  # One task copy per slot: the rebuilt bundle with only solution/ replaced.
  > bash experiments/exp2_release/regrade.sh build "$TMP/out" "$WORK"
  # Each slot once, with the oracle agent; about 15 s per slot.
  > bash experiments/exp2_release/regrade.sh run "$WORK"
  # The grade of each slot, against the original verifier results.
  > bash experiments/exp2_release/regrade.sh report "$WORK"
  ```
- No model and no agent runs: Harbor's oracle agent only runs the `solve.sh` of
  the task copy, which copies the saved files and recreates the recorded link
  (`D96`); the relay of the task environment can only reach port 11436 of the
  host, which `run` requires to be closed; the verifier has no network
- Expected: `48 of 48 rewards equal the formal rewards` and `48 of 48 slots
  equal the original verifier results`; slots 12 (`x2.fts03a.A8b.a1`) and 45
  (`x2.fts01b.A7i16.a2`) give reward 1, every other slot reward 0
- The formal trials themselves need the agents and the local model of
  `experiments/exp2_protocol/protocol.md`; rerunning them gives new agent
  outputs, not the recorded ones

## 4. Recompute the Metrics

- Run from the project dir, after the regrade, in the same shell
  ```bash
  > python3 experiments/exp2_release/fin_ts_agents_exp2_metrics.py \
      --bundles_dir "$TMP/out" --work_dir "$WORK" \
      --output "$WORK/metrics_recomputed.json"
  ```
- It rebuilds the evaluator record of each trial from public files only and
  calls `compute_metric_tables()` of
  `experiments/exp2_trials/fin_ts_agents_exp2_results.py`, the function that
  wrote `metrics.json`
- Expected: `0 differ` and exit code 0
- Where each metric comes from:

| Metric | Source in the release | Recomputed? |
| :-- | :-- | :-- |
| Code generation, execution success, artifact completion, schema compliance, hidden-test success, temporal correctness | The saved files, the rebuilt bundles, and the verifier results of the regrade | Yes |
| Numerical accuracy and its coverage | The saved outputs against the expected outputs of the rebuilt bundles | Yes |
| Reproducibility agreement | The regrade reward against the formal reward | Yes |
| Verified task success, consistency | The formal rewards of `results.json`; the regrade gives the same rewards | From the original records, confirmed by the regrade |
| Timeout | The agent exception of each trial in `results.json` | No: a record of the original runs |
| Runtime | The agent, trial, and launcher times in `results.json` | No: a record of the original runs |
| Error recovery | `evidence/tool_events.json` | No: derived from private session stores (`D95`) |

## 5. Regenerate the Figures

- With a Python that has `matplotlib` and `numpy` (see "Requirements"), from the
  project dir:
  ```bash
  > python -I experiments/exp2_figures/fin_ts_agents_exp2_figures.py
  ```
- It reads only `experiments/exp2_trials/results.json` and `metrics.json` and
  writes `fig1_outcome_pipeline` to `fig7_strict_vs_diagnostic`, PNG and PDF,
  into `experiments/exp2_figures/`
- Expected: each PNG byte-identical to the committed one; each PDF identical
  except its `/CreationDate`, the time it was written

## Verified and Not Verified

- Verified on 2026-12-18 on the project's Mac (macOS 27.0, Docker 29.3.1,
  Harbor 0.27.0), from a fresh export of the staged files of this release into
  a temporary dir, with the existing local images and no download:
  - The export: `git checkout-index` of every staged file of the project dir
    into a new `mktemp -d` dir; every command above ran from that copy
  - Rebuild: `data_version` `4fd4faef809b` (the data manifest byte-identical to
    the one of the trials), `tree_sha256` `9dd2a723...`, and 8 of 8 task
    hashes `matches`
  - Submissions: `regrade.sh build` checked the sha256 of all 38 saved files
    against the manifest; the 48 task copies hold no link
  - Regrade: 48 jobs from 18:59:35 to 19:11:49 UTC, all with Harbor's `oracle`
    agent, no exception, and launcher exit 0; ports 11435 and 11436 closed
    throughout; `48 of 48 rewards equal the formal rewards` and `48 of 48 slots
    equal the original verifier results`, including the 2 slots without their
    virtual environment and the slot with the recreated link
  - Metrics: `862 metric values agree with metrics.json, 0 differ`; a negative
    control with 1 changed numerator in a scratch copy reported `1 differ`
  - Figures: the 7 PNGs byte-identical; the 7 PDFs identical except
    `/CreationDate`, with equal sizes
- Not verified:
  - A clean machine: building the 3 images, and the whole procedure, on
    another computer
  - Linux, where the capped launcher does not run
  - The original agent trials, which need the model and sample without a seed
