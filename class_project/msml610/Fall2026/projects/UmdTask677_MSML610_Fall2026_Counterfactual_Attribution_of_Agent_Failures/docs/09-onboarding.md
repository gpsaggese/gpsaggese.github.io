# Onboarding

- Goal: from a fresh clone to a green test run, then to a first useful task
- If something here is wrong, fix it here. This file is the first thing the
  next person reads

# 1. What the Project Is (5 Minutes)

An agent plays a game and loses. Which decision lost it?

- The agent plays a chess endgame (M1, M2, M3) or a Sokoban level (M3, M4). It
  is a language model driving a referee through text commands
- After every step the run saves a **checkpoint**: the conversation and the
  environment, under one snapshot id. That is M1
- To blame a decision, restore the checkpoint just before it and let the agent
  decide again, many times. If the fresh replies win more often than the
  original did, re-deciding there repaired the game. That difference is the
  **repair gain**. That is M2
- M3 asks whether the blame carries across models and effort levels, and
  across a second kind of task. M4 asks whether a cheap predictor can guess the
  gain without paying for continuations, and whether a better scaffold helps
- The honest summary of the results: M1 and M2 worked; M3 transfers the
  *ranking* of blamed decisions but not the sizes; M4's three results are
  negative or inconclusive. Read [`07-progress.md`](07-progress.md) for the
  numbers and the milestone write-ups for the detail

Read [`04-plan.md`](04-plan.md) next; its `Definitions` section fixes the
vocabulary, and [`10-glossary.md`](10-glossary.md) covers the rest.

# 2. Access You Need

- Read access to `gpsaggese/gpsaggese.github.io`. Nothing else is needed to
  run the tests or rebuild any report
- The project Google Drive folder, for the checkpoint archives. Only needed to
  re-derive a report from raw records; see
  [`milestone4.md`](milestone4.md), section "Outside Git"
- An Anthropic API key, **only** to run a new paid stage. Reading, testing and
  rebuilding reports need no key and cost nothing

# 3. Setup

```bash
> git clone https://github.com/gpsaggese/gpsaggese.github.io.git
> cd gpsaggese.github.io/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures
> ./fetch_artifacts.sh
```

`fetch_artifacts.sh` is the whole setup for data. It fetches the 8 KB chess
tablebases, finds or downloads the M1 checkpoint store, verifies every archive
against its recorded sha256 before unpacking, and reports what is still absent.

The 1.6 GB M4 stage stores are the one thing it leaves alone by default, since
no test needs them. `./fetch_artifacts.sh --with-m4-stores` downloads those as
well, which you need only to re-run an M4 report from its own store. That
download needs the Drive folder to be readable without signing in: if it is
not, Google answers with a sign-in page, which the script detects and refuses
instead of unpacking, and you put the archives in the project directory by
hand.

Then either Docker or a local interpreter.

**Docker** (what the submission video shows):

```bash
> ./docker_build.sh                      # once
> ./docker_run.sh ./run_all_tests.sh
```

Use `docker_run.sh`, not `docker_cmd.sh`. `docker_cmd.sh` mounts the repository
at `/git_root` and leaves the working directory at `/`, so a relative command
is not found; `docker_run.sh` cds into the project inside the container first.

**Local**, with `uv`:

```bash
> uv venv --python 3.12 .venv
> uv pip install -r requirements.txt
```

# 4. Run the Tests

```bash
> ./run_all_tests.sh
```

It runs all four milestone suites, prints each milestone's counts and recorded
finding, and then attributes every failure to a reason. It exits non-zero only
when a failure is **not** explained by an absent artifact, so a green line means
the code is fine even on a machine with no archives.

With every artifact in place, the counts measured in the Docker image on
2026-12-10 were:

| Milestone | Passed | Skipped |
| :-------- | -----: | ------: |
| M1 | 11 | 0 |
| M2 | 19 | 0 |
| M3 | 59 | 0 |
| M4 | 108, plus 2 that needed `tmux` | 11 |

Those two M4 failures were `scripts/stage_status.py` raising
`FileNotFoundError` when `tmux` was not installed, instead of reporting that no
session is running. That is fixed, and the image installs `tmux` as well
because a paid stage is launched under it, so a current run shows 110 passed
and 0 failed whether or not you use Docker. macOS does not ship `tmux`.

Skips are normal and expected: three M4 test files stand down when a stage
store is absent (`skipif(not LOCAL)` on the store's own existence), so an
absent store costs skips and never failures.

# 5. Run the Code

Nothing here needs an API key.

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_sokoban_blame.py        # rebuild a report
> .venv/bin/python scripts/stage_status.py --stage m4_sokoban_blame_v1
```

Every stage report rebuilds from the committed manifest and results. A **paid**
stage is different: it is frozen first, dry-run, preflighted, then launched
detached under `tmux` with a spending cap. Read
[`08-how_we_work.md`](08-how_we_work.md) before running one, and never run one
without a frozen manifest.

# 6. Read the Code in This Order

1. `caaf_store.py` — the content-addressed store: blobs, snapshots, the
   manifest. Everything else rests on this
2. `caaf_chess.py` — the referee: the board, the tablebase, what a command does
3. `caaf_agent.py` — the agent loop and the tape
4. `caaf_m1.py` — M1's entry point: play, checkpoint, replay
5. `milestone3/m3_runtime/transfer.py` — `fork_transfer`, which restores a
   checkpoint and re-decides. This is the heart of the method
6. `milestone3/m3_runtime/budget.py` and `transport.py` — the ledger and the
   fail-closed transport
7. `milestone4/m4_runtime/stage.py` — how a stage is frozen, dry-run and run
8. A stage report script, e.g. `milestone4/scripts/report_m4_sokoban_blame.py`,
   to see how a result is computed from records

# 7. Things That Will Trip You Up

Each of these cost someone an hour. They are not bugs to fix; they are facts
about the layout.

- **The tablebases are needed in two places.** `caaf_chess.py` resolves them
  next to its own file, and `milestone3/` vendors its own copy of that module,
  so M1 reads `data/syzygy/` and M3 and M4 read
  `milestone2/inputs/tablebases/`. `fetch_artifacts.sh` fills both
- **`milestone3/inputs` is a committed symlink** to `../milestone2/inputs`,
  which is itself an archive directory. In a fresh clone the link dangles, and
  `mkdir -p` *through* a dangling symlink fails. Creating `milestone2/inputs/`
  fixes it, which `fetch_artifacts.sh` does first
- **macOS ships bash 3.2**, which has no associative arrays. `declare -A` does
  not fail loudly there: the array becomes indexed and a string subscript is
  evaluated as arithmetic. Keep the project's shell scripts to bash 3.2
- **`tmux` is a real dependency**, not a convenience. A paid stage runs detached
  in a tmux session named after it, and `scripts/stage_status.py` asks tmux
  whether that session is alive, so the stage CLI needs tmux even on a dry run
- **The repository root `pytest.ini` and `conftest.py` need the `helpers`
  package**, which is a submodule. Run pytest from inside a milestone directory,
  which has its own `pytest.ini` (`D20`). In an IDE, set the run
  configuration's working directory to the milestone
- **`docker_build.sh` writes `docker_build.log` one level above the project**,
  because the shared `class_project/project_template/utils.sh` does
  `tee ../docker_build.log`. That file is not ours to change. Leave the log
  untracked
- **A test must not write into a stage directory.** Stage records are dated
  evidence. Pass a temporary directory instead, as
  `milestone3/tests/test_m3_offline.py` does

# 8. A First Task

Pick an open item from [`07-progress.md`](07-progress.md), section "Open Work".
Before you touch a paid stage, read `D6`, `D7` and "Freeze the Design Before
You Look" in [`08-how_we_work.md`](08-how_we_work.md).
