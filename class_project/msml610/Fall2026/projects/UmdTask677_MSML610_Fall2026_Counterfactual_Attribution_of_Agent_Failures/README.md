# Counterfactual Attribution of Agent Failures

- Issue: [#677](https://github.com/gpsaggese/gpsaggese.github.io/issues/677)
- Final paper: [M1 to M4 course report](paper/README.md)
- Documentation: [`docs/README.md`](docs/README.md) indexes every doc and says
  where to start. New here: [`docs/09-onboarding.md`](docs/09-onboarding.md)
- Status: Milestones 1 to 4 are done and merged
  - M1: checkpoint and resume, exact (62 of 62 replays reproduce the ending)
  - M2: repair gain per decision, 3 of 48 decisions resolved after correction
  - M3: which decisions matter transfers across effort, how much they matter
    does not
  - M4: every result negative or inconclusive, reported as such
- Idea: when an agent fails, restart the run from a checkpoint before each step,
  let the same agent re-decide, and measure how much the chance of success
  changes; the steps whose re-decision helps most are the ones to blame

## The Task

- Agent: [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) 2.4.6,
  extended by subclassing, with Claude Haiku 5.5 (thinking on; thinking off
  was the first Milestone 1 policy, see `docs/milestone1.md`)
- Task: King and Rook vs. King endgames. The agent plays White through two
  commands, `play show` and `play move <move>`; Black plays the best tablebase
  defence. The agent wins if it checkmates before the fifty-move rule
- Ground truth: the Syzygy tablebase gives the exact value of every position,
  so every run is scored exactly and for free

## Files

| Path | Contents |
| :--- | :------- |
| `run_all_tests.sh` | Runs the M1 to M4 suites and attributes every failure to a reason |
| `fetch_artifacts.sh` | Puts every artifact the tests need in place, sha256-checked |
| `docker_run.sh` | Runs a command in the project's image, in this directory |
| `classify_failures.py` | Tells an absent artifact apart from a real defect |
| `caaf_store.py` | Checkpoint store (content-addressed blobs, SQLite manifest), hash-chained tapes, spending ledger |
| `caaf_chess.py` | Board program and sealed environment, tablebase values, referee, start positions |
| `caaf_agent.py` | Recording agent (two hooks, a checkpoint after every step) and `record_run`, `fork`, `run_to_end` |
| `caaf_utils.py` | Parallel forks, checkpoint lookups, statistics (Wilson, Newcombe, Fisher) |
| `caaf_m1.py` | Milestone 1 experiments: `tasks`, `pilot`, `replay`, `screen`, `aa`, `report` |
| `milestone2/` | M2: blame profiles on chess, with its stages under `experiments/` |
| `milestone3/` | M3: transfer across models and effort, and the Sokoban environment and solver |
| `milestone4/` | M4: the surrogate, the Sokoban stages, the scaffold A/B |
| `config/` | Model, prompts, step limit and budget cap, one file per policy |
| `data/tasks.json` | The 20 tasks, 4 reserves and the 5-task pilot |
| `data/fetch_tablebases.sh` | Downloads and checks the KRvK tables (8 KB) |
| `results/` | Experiment summaries; the stores in `runs/` are not in git |
| `test/test_caaf.py` | M1 unit tests; no API calls |

**Milestone 1's code is at the top level, not under `milestone1/`.** It was
built first, in the project root, which is where the class template puts a
project's code; Milestones 2 to 4 then each took their own directory. M1 is
`caaf_store.py`, `caaf_chess.py`, `caaf_agent.py`, `caaf_utils.py` and
`caaf_m1.py`, with `config/`, `data/`, `results/` and `test/test_caaf.py`.
[`milestone1/README.md`](milestone1/README.md) is a pointer to them.

That layout is load-bearing, so it is kept: `milestone2/vendor/pr917` and
`milestone3/vendor/pr917` are symlinks to the project root and are how those
milestones resolve `import caaf_store`, `milestone4/m4_runtime/offline.py` puts
the project root on `sys.path` for the same reason, and
`milestone2/source_provenance.json` records M1's 50 files with their sha256 at
these paths.

Each milestone directory holds its own `pytest.ini` and tests, so pytest stops
there instead of inheriting the repository root configuration, which needs the
`helpers` package.

## What a Checkpoint Holds

| Half | Contents |
| :--- | :------- |
| Context | Rendered prompts, the full message list as sent, model id and settings, step and cost counters, agent config, harness commit, tablebase hashes |
| Environment | The game record (start position, moves, status) |
| Manifest | Checkpoint id, run, branch, step, parent, both hashes; branches with their parent checkpoint, intervention and outcome |
| Tape | One hash-chained line per model call (input hash, reply, usage) and per command (output, exit code) |

- Write order: context blob, environment blob, then the manifest row in one
  transaction; blobs are fsynced and renamed into place
- A fork restores both halves, checks their hashes, and starts a new branch;
  interventions: `free` (the model decides), `replay` (replies read from a
  tape), `force` (a planted reply)

## How to Run

Nothing below needs an API key, and nothing below costs anything.

```bash
> ./fetch_artifacts.sh                   # artifacts, sha256-checked
> ./fetch_artifacts.sh --with-m4-stores  # optional: the 1.6 GB M4 stores too
> ./docker_build.sh                      # once
> ./docker_run.sh ./run_all_tests.sh     # every milestone's tests
```

Use `docker_run.sh`, not `docker_cmd.sh`: the latter mounts the repository at
`/git_root` and leaves the working directory at `/`, so a relative command is
not found.

Without Docker, with Python 3.12:

```bash
> uv venv --python 3.12 .venv && uv pip install -r requirements.txt
> ./fetch_artifacts.sh
> ./run_all_tests.sh
```

With every artifact in place this reports 11 tests for M1, 19 for M2, 59 for
M3, and 110 with 11 skipped for M4. The skips are M4 tests that stand down when
a stage store is absent; `run_all_tests.sh` exits non-zero only when a failure
is not explained by a missing artifact.

A **paid** stage is different: it is frozen, dry-run and preflighted first, then
launched detached under `tmux` with a spending cap, and it needs
`ANTHROPIC_API_KEY` in a gitignored `.env`. Read
[`docs/08-how_we_work.md`](docs/08-how_we_work.md) before running one.

## Large Files

The checkpoint stores and ledgers are too large for the repository, so the
published record is the frozen manifest, the results and the report, and every
report rebuilds from those with no API calls.

- The M1 store archive is in the project's
  [Google Drive folder](https://drive.google.com/drive/folders/1LUvrqmsK3RAW-YqEDqNxw_61YBbmCBMZ),
  under `m1_think/`, with its sha256 in that folder's `README.txt` and in a
  `.sha256` file beside the archive
- The 8 M4 stage store and ledger archives (1.6 GB; the 3.3 blame profiles are
  the largest at about 1 GB) are in the
  [M4 store folder](https://drive.google.com/drive/folders/1GuxHvTi1YtvrFW7CQj5cy7eziexwoDyA)
  on the project Drive, with a `SHA256SUMS` beside them.
  [`milestone4/STORE_ARCHIVES.sha256`](milestone4/STORE_ARCHIVES.sha256) is the
  copy in git, and it is what `./fetch_artifacts.sh` checks each archive
  against before unpacking. `./fetch_artifacts.sh --with-m4-stores` downloads
  all eight, provided the folder is readable without signing in; if Google
  answers with a sign-in page instead, the script says so and you fetch the
  archives from the folder yourself. Without the flag they are left alone,
  because no test needs them.
  `docs/milestone4.md`, section "Evidence", covers extracting them and
  rebuilding every report with no API calls
- `./fetch_artifacts.sh` verifies any archive it finds before unpacking it
