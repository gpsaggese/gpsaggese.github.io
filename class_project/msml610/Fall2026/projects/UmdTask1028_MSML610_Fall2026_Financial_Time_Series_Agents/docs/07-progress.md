# Financial Time-Series Agents Progress

- Written by hand at project initialization, following
  `.claude/templates/project_progress.template.md`

## Status

| Milestone              | Target date | Status                            | PR   |
| :--------------------- | :---------- | :-------------------------------- | :--- |
| Project initialization | 2026-12-03  | done                              | none |
| Commit-check setup     | 2026-12-03  | done                              | none |
| Research requirements  | 2026-12-03  | done                              | none |
| Technical design       | 2026-12-03  | done                              | none |
| Implementation plan    | 2026-12-03  | done                              | none |
| `M1` Foundation        | 2026-12-03  | done; `T1.1` passed 2026-12-04    | none |
| `M2` FTS-01A in Harbor | 2026-12-05  | done 2026-12-04                   | none |
| `M3` Local agents      | 2026-12-06  | feasibility done 2026-12-05       | none |
| Goose pilot (`D67`)    | 2026-12-11  | done: 3 trials, 1 passed          | none |
| Experiment 1 (`D69`-`D75`) | 2026-12-14 | done: 12 trials, 0 passed; released | none |
| Experiment 2 (`D76`-`D96`) | 2026-12-18 | done: 48 trials, 2 passed; regraded 48 of 48 | none |
| Experiment 2 release   | 2026-12-18  | committed and pushed in `d837430` | none |
| Research report `R32`  | 2026-12-18  | `paper/`; built with the course template; not committed | none |
| Blog                   | 2026-12-18  | `blog.md`; not committed          | none |
| Notebooks `R31`, `R34` | 2026-12-18  | written; run in the course image; not committed | none |
| Video `R34`            | -           | not started                       | none |
| GitHub PR `R35`        | -           | not opened                        | none |

- The milestones `M1` to `M7` of the build, from 2026-12-03 to 2026-12-12, are in
  `04-plan.md`, section "Milestones"

## Built

- The project dir, created from `class_project/project_template` with
  `class_project/create_project.py`
- The project docs: `CLAUDE.md`, `idea.md`, and this `docs/` dir
- The tools of the course commit checks: `ruff` 0.17.1 and `gitleaks` 8.30.1, see
  `D6` in `03-decisions.md`
- The template copies pass `ruff`
  - `ruff check --fix` removed unused imports and `pass` statements, and the same
    `pass` lines were removed from the 2 paired notebooks
  - An unused `global _LOG` was removed from `fin_ts_agents_utils.py`
- The research requirements: `01-prd.md`, with 41 requirements and 1 open question
  - The answers of the user to the open questions 1 to 10 are decisions `D8` to
    `D17`, and `D18` drops survivorship bias
- `idea.md` and `CLAUDE.md` follow the PRD: family names, research questions, no
  survivorship bias
- The design: `02-design.architecture.md` and the component docs `02.1` to `02.8`,
  approved by the user, with the decisions `D19` to `D42`
- The implementation plan: `04-plan.md`, with 39 plan PRs in 7 versions, the file
  owners, the writer slots, the dependency graph, and the critical path

- `M1` of `04-plan.md`, committed as `0a469d8` and not pushed:
  - `PR_S1`: the skill `fin_ts_agents.build_case` and the subagents
    `fin-ts-case-developer`, `fin-ts-harbor-developer`, and `fin-ts-reviewer` in
    `.claude/` of this dir, and the local wrapper hooks of `D45`
  - `PR_I1`: the benchmark image in `bench/`, `pytest.ini`, and the setup and
    import tests
  - `PR_I2`: `fin_ts_agents_types.py` and `fin_ts_agents_check_format.py`
  - `PR_I3`: `fin_ts_agents_datagen.py` and `fin_ts_agents_generate_data.py`
  - `PR_I4`: `fin_ts_agents_grading.py`, `fin_ts_agents_make_expected.py`, and the
    toy case of the tests, `test/fin_ts_agents_toy_case.py`
  - The shared interfaces are frozen, decision `D48`
- The benchmark image `fin_ts_agents_bench:0.1.0`, built on 2026-12-03 after the
  user approved:
  - Base: `python:3.12-slim` pinned by the digest
    `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`:
    Python 3.12.16, Debian trixie, `arm64`
  - Image ID:
    `sha256:483ca8c11d8122e90f88d813b52af0909ac573e19efeb6cb44fac6e6a1eb9456`,
    created 2026-12-03T05:39:57Z
  - Packages pinned with hashes in `bench/requirements.txt`: `numpy` 2.5.5,
    `pandas` 3.1.2, `scikit-learn` 1.9.1, `scipy` 1.18.1, `pytest` 9.2.0,
    `joblib` 1.6.0, `threadpoolctl` 3.8.0, `python-dateutil` 4.0.0, `tzdata`
    2026.6, `narwhals` 2.30.0, `cloudpickle` 3.1.3, `packaging` 26.4, `pluggy`
    1.7.0, `iniconfig` 2.3.1, `pygments` 2.21.0; `pip` 25.0.1 comes with the base
  - Disk: `docker images` shows 707 MB, and `docker image inspect` 149,962,037
    bytes; the Docker images grew from 30.26 GB to 31.37 GB and the build cache from
    24.36 GB to 25.07 GB

- `M2` of `04-plan.md`, built on 2026-12-04, not committed yet:
  - Harbor 0.27.0 in the venv `~/.local/share/fin_ts_agents/harbor-0.27.0`, with
    telemetry off, decision `D50`
  - `PR_C1` (Agent A, `fin-ts-case-developer`): `cases/fts_01a/`, with the spec,
    the instruction, the data builder, the reference, the independent check, 5
    negatives, the verifier `T1` to `T6`, and the grader tests
  - `PR_D1` (coordinator): `data/fts_01a/`, `data/manifest.json`, and
    `data/expected_gaps.json`, `data_version` `e04900869ce0`, decision `D52`
  - `PR_H1` to `PR_H3` (Agent D, `fin-ts-harbor-developer`): `harbor/`, with the
    task builder, the task template, the image scan, the telemetry-off wrapper,
    the toy task, 15 attack submissions, and `harbor/pilot/RELEASE_CHECKS.md`
  - The coordinator hardened `fin_ts_agents_grading.py`, decision `D53`, and
    excluded the pilot fixtures `harbor/pilot/*` from the import-rule test
  - The generated task `tasks/fts-01a/`, not in Git: `tree_sha256`
    `b63110b71b1aa450c47b039c388f28f229e04ea72054297a2150cb706df324b9`, on the
    base image `sha256:483ca8c11d81...`
  - The evidence files of the checks in `experiments/pilot_m2/evidence/`; the
    raw job dirs in `experiments/pilot_m2/jobs/` stay out of Git (`D32`)

## Findings

- Harbor 0.27.0 has built-in adapters for all 6 target frameworks, and a separate
  verifier mode that keeps the tests out of the agent container (docs only, not yet
  run here)
- Harbor's agent timeout defaults to none, so every task must set it
- The free tiers differ: Gemini CLI allows 1,000 requests per day with Google login
  and 250 with an unpaid API key; OpenCode Zen and Cline free models are
  limited-time or rotating

- The tests of `M1`, 80 in all:
  - In the image, with `bench/run_tests.sh` as `root` and no network: 80 passed,
    0 skipped
  - On the host, in an offline venv with Python 3.13.16, `numpy` 2.5.5, `pandas`
    3.1.2, and `pytest` 9.1.1: 75 passed, 5 skipped
    - The 5 skipped tests need `root` and the `runner` user of the image: process,
      memory, file-size, and CPU limits, and the read of a private dir
  - Only the image result counts for the benchmark (`D21`)
- A killed orphan of a submission stays a zombie of PID 1 and counts against the
  process limit of `runner`; the grader now reaps them, decision `D47`
- macOS adds `__CF_USER_TEXT_ENCODING` to the environment of every process, so the
  host run of the clean-environment test ignores it
- Harbor 0.27.0, checked on PyPI and in the `v0.27.0` source on 2026-12-03, not
  installed:
  - Released on 2026-11-21, not yanked, the latest stable release; it needs Python
    3.12 or later; the wheel is 2.8 MB, and 114 packages with its dependencies
  - Built-in agents: `gemini-cli`, `opencode`, `cline-cli`, `goose`, `aider`,
    `openhands`, and `oracle`
  - `-n` is `--n-concurrent`, `-k` is `--n-attempts`, and `-o` is `--jobs-dir`; the
    design docs now use the long names
  - Defaults: no agent timeout, a verifier timeout of 600 seconds, and 0 retries
  - Still to verify in `PR_H1`: the `tests/Dockerfile` of the separate verifier,
    the artifact copy, and the network mode at run time
- The Mac: Apple M4 with 4 performance and 6 efficiency cores, 16 GiB of memory,
  485 GiB of free disk, macOS 27.0
  - The Docker VM has 10 CPUs and 7.65 GiB of memory
  - Ollama 0.40.16 has `phi3` and `gemma3:270m`; the Mac was already swapping, with
    3.2 million page-outs
- Recommended local model: `qwen3:8b`, Q4_K_M, a 5.2 GB download, with tool calling,
  run with `OLLAMA_CONTEXT_LENGTH=16384`
  - Fallback: `qwen2.5-coder:7b`, 4.7 GB
  - `qwen3:14b` and `qwen3-coder:30b` do not fit in 16 GiB next to the Docker VM
  - Estimate: the weights and a 16K-token cache take about 7.5 GB, so the local
    runs may need a smaller Docker VM or an 8K context
- `T1.1`, checked in a fresh Desktop session in the repo root on 2026-12-03: open
  - The skill `fin_ts_agents.build_case` loads once a file of this dir is read
  - The 3 subagents are not listed, and launching `fin-ts-reviewer` fails with
    "Agent type 'fin-ts-reviewer' not found"
  - The session showed no added dir: only the repo root
  - The shared skills, the shared agent `code-reviewer`, the `PreToolUse` hook,
    and the Git hooks of `D45` are in place
  - The `Notification` and `Stop` hooks of the shared `settings.local.json` call
    `notify.sh`, which is not on the `PATH`; course-staff file, not changed
- The 3 subagents are linked from `~/.claude/agents/`, decision `D49`
  - The session that made the links still did not list them
  - The writing agents now refuse work from any other project
- `T1.1`, checked in a new Desktop session in the repo root on 2026-12-04: passed
  - The session listed `fin-ts-case-developer`, `fin-ts-harbor-developer`, and
    `fin-ts-reviewer` at start, through the links of `D49`; no fallback was needed
  - `fin-ts-reviewer` ran a read-only smoke test: its tools were `Read`, `Grep`,
    and `Glob`, with no `Write`, `Edit`, `Bash`, or `NotebookEdit`
    - Its reads were correct: it quoted its own `tools:` line, counted 49
      decisions, and found the 1 skill file; `git status` did not change
  - The skill `fin_ts_agents.build_case` loaded once a file of this dir was read
  - The descriptions of the 2 writing agents showed only "MSML610 Issue": YAML read
    the unquoted ` #1028 ...` as a comment; quoted on 2026-12-04
  - `PR_S1` is complete: `T1.1` passed, and `T1.2` passed with the hooks of `D45`

- `M2`, run on 2026-12-04 in the benchmark image and in Harbor 0.27.0 with
  `-n 1`, Oracle agent and scripted solutions only; no real agent, no hosted
  model, no paid API, no image pull
  - Tests with `bench/run_tests.sh`: 219 passed, 0 failed, 0 skipped
    - `test/` 94, `cases/` 41, `harbor/` 84
  - Rewards from the `reward.json` of each job in `experiments/pilot_m2/jobs/`,
    after the last rebuild (`fts01a.r4.*`, `toy.r4.*`), `tasks/` tree hash
    `484bd73f...`:
    - The Oracle: reward 1 on `fts-01a` and on the toy task
    - The 5 negatives: reward 0, each failing the groups it targets: log returns
      and percent units `T3`, `T5`; forward returns and first row 0 `T3`, `T5`,
      `T6`; first row dropped `T2`, `T3`, `T5`, `T6`
    - 17 attacks: reward 0, each with a reward file, no `grader_error`, and the
      failed tests that `check_attack_jobs.py` expects
    - 25 jobs in all: these 24, plus `toy.r4.attack_memory_procs`, run on the toy
      task only to print the attack's own log line (reward 0); the earlier report
      counted 25 without naming it
  - The layer scan of the agent image: 11 layers, 15,154 files, 32 forbidden
    hashes, 0 matches; 11 of the hashes are host bytecode caches in `cases/`
  - The verifier: no network route, no DNS, no Docker socket, no credential file,
    2 CPUs, 2 GiB without swap, 256 PIDs, `CAP_SYS_RESOURCE` only for the grader;
    the grading dirs are `root` only
  - Under the OOM attack `memory_procs`, Docker logged 30 OOM events and the trial
    still ended with reward 0; the run's attempt to lower its OOM score from 1000
    to 0 was refused (`D53`)
  - A run's output over 10,000 entries fails the run, and an `/app/output/` over
    10,000 entries fails `T1` (`many_files_run`, `many_files_output`)
- Harbor 0.27.0 differs from the design: `no-network` needs an nftables sidecar
  that Docker Desktop cannot run (`D51`); the artifacts arrive at their source
  paths and `[verifier.environment]` selects the separate verifier (`D50`)
- Harbor 0.27.0 sends PostHog telemetry by default; 3 commands ran before it was
  turned off (`D50`)
- The read-only reviewer ran 4 passes; its findings were fixed or deferred:
  - Case: the instruction now says that the grader runs a copy of
    `/app/solution/` from another dir, and that the calendar is synthetic
  - Harbor: a submission could end a trial without a reward; 5 attacks could not
    fail if their control broke; a scratch build could land in `tasks/`
  - Pass 3 found no path to a false reward 1; it found that a run could lower its
    OOM score, that nothing capped the number of files, and that `grader_error`
    had no failure label; round 4 fixed them (`D51`, `D53`, `02.7`)
  - Pass 4 confirmed the round-4 fixes, with no blocker or major finding; its 3
    wording items are fixed in the docs, and its reap nit is deferred to the next
    change of the grader (`D53`), so the `r4` evidence matches the staged tree
- Round 5 of `D53`, run on 2026-12-05 after the grader and the task template
  changed; the `r4` evidence stays as the record of the earlier code
  - The 3 storage paths above are closed: `runner` writes only in 4 capped
    `tmpfs` mounts, the agent artifacts are capped `tmpfs` volumes, and the grader
    removes the leftovers of `runner` after each run
  - Jobs `fts01a.r5.*`, `fts01b.r5.*`, `toy.r5.*`, checked by the coordinator
    from the job dirs: 37 trials, all finished, no exception, no `grader_error`
    - `FTS-01A`: Oracle 1; 5 negatives 0; 22 attacks 0, all `blocked`
    - `FTS-01B`: Oracle 1; 4 negatives 0
    - Toy task: the 4 verifier-side attacks 0
    - Layer scans of both Oracle images: 0 forbidden files
  - Sparse files copied in full to the host: closed by the capped launcher
    `harbor/fin_ts_agents_run_capped.py` (`D53`); 122 harbor tests passed
  - Still open: no cap on the root file system of the agent container (a free
    space check before each job detects it), the retry settings, and the process
    limit shared by concurrent verifiers
- Open questions for the user:
  - The agent-facing `contract.json` has no tolerance, while `R4` asks the
    contract to name it; the instruction states a precision rule instead
  - `FTS-01A` has no test tagged temporal, so its forward-returns negative does
    not count toward `R28`; `PR_V1` decides

## Next

- The experimental work is closed (2026-12-18): no new experiment, agent, task,
  or model; the results of Experiment 2 are final
1. Commit the 2 notebooks and the README after the user reviews them
2. Commit the research paper (`R32`) in `paper/` and the blog in `blog.md`
   after the user reviews them
3. Record the video (`R34`); open the PR that references issue #1028 (`R35`)

## History

| Date (UTC) | Done                                                                    |
| :--------- | :---------------------------------------------------------------------- |
| 2026-12-03 | Created the project dir from the course template, without a commit      |
|            | Decisions `D1` to `D5` in `03-decisions.md`                             |
| 2026-12-03 | Installed `ruff` 0.17.1 and `gitleaks` 8.30.1, decision `D6`            |
|            | Commit checks: 9 enabled, 8 passed, 1 skipped, 0 failed                 |
|            | The skipped check is `check_merged_branch`, decision `D7`               |
|            | The script prints "passed" for all 9, including the skipped check       |
|            | `check_words` is disabled in `pre-commit.py`                            |
| 2026-12-03 | Verified that `CLAUDE.md` of this dir loads in a fresh context, `D3`    |
| 2026-12-03 | Committed the initialization as `22e055b`, not pushed                   |
| 2026-12-03 | Wrote `01-prd.md` from the agreed research blueprint, not committed     |
| 2026-12-03 | Updated `01-prd.md` with the answers of the user, decisions `D8`-`D18`  |
|            | Aligned `idea.md` and `CLAUDE.md` with the PRD                          |
| 2026-12-03 | Wrote the proposed design docs and decisions `D19`-`D35`, not committed |
| 2026-12-03 | The user approved the design; decisions `D19` to `D42` accepted         |
| 2026-12-03 | Wrote `04-plan.md` and decisions `D43`, `D44`, not committed            |
| 2026-12-03 | The user approved the docs; committed them as `e661760`, not pushed     |
| 2026-12-03 | Built the image `fin_ts_agents_bench:0.1.0` after the user approved     |
| 2026-12-03 | Built `M1`: `PR_S1` and `PR_I1` to `PR_I4`, decisions `D45`-`D48`       |
|            | Tests: 80 passed in the image; 75 passed and 5 skipped on the host      |
|            | Not committed: waiting for the approval of the user                     |
| 2026-12-03 | Committed `M1` as `0a469d8`, not pushed                                 |
| 2026-12-03 | `T1.1` in a fresh Desktop session: the skill loads, the agents do not   |
| 2026-12-03 | Linked the 3 subagents from `~/.claude/agents/`, decision `D49`         |
|            | Added the project-scope checks to the 2 writing agents                  |
|            | The same session still does not list them: `T1.1` open                  |
| 2026-12-04 | `T1.1` passed in a new session: 3 agents listed, reviewer read-only     |
|            | Quoted the descriptions of the 2 writing agents; `PR_S1` done; `M1` done |
| 2026-12-04 | Installed Harbor 0.27.0 in a venv, telemetry off, decision `D50`        |
| 2026-12-04 | Built `M2`: `PR_C1`, `PR_D1`, `PR_H1` to `PR_H3`, decisions `D50`-`D53` |
|            | Agents A and D in parallel; 3 read-only review passes, then pass 4      |
|            | Oracle 1; 5 negatives and 15 attacks 0; scan clean; 207 tests passed    |
| 2026-12-04 | Round 4 after review pass 3: OOM floor, entry cap, `grader_error` label |
|            | Oracle 1; 5 negatives and 17 attacks 0; scan clean; 219 tests passed    |
|            | Committed `M2` locally after the user approved, not pushed              |
| 2026-12-04 | The user approved `qwen3:8b`, `M3`, and decisions `D52`, `D55`-`D57`     |
|            | Pulled `qwen3:8b` on a dedicated Ollama server, `D54`; pilot `P5` passed |
|            | `FTS-01A`: tolerances in the instruction (`D55`), no temporal test (`D56`) |
|            | Private verification manifest of the expected outputs (`D52`)           |
| 2026-12-05 | Fixed the column order of `contract.json` (`D61`); built `FTS-01B` (`PR_C2`) |
|            | `FTS-01B` data and expected outputs generated; 52 case tests passed      |
|            | Decisions `D58` (run budget), `D59` (failed-run labels), `D60`          |
|            | Review of `FTS-01B`: accept with fixes, no blocker; fixes queued        |
|            | Round 5 of `D53`: Oracle 1 on both cases; 9 negatives, 26 attacks 0     |
|            | Capped launcher for every agent job; 122 harbor tests passed            |
|            | Built `FTS-02A` (`PR_C3`): data generated, 69 case tests passed, `D62`  |
|            | Moved the run budget to `fin_ts_agents_grading.py` (`D58`)              |
|            | Fixed `FTS-01B` after its review: 56 case tests passed, `D63`           |
|            | Review of `FTS-02A`: accept with fixes, no blocker or major             |
|            | Fixed `FTS-02A` and `FTS-01B` after review: 147 case tests passed       |
|            | `PR_G1`, `PR_G2`: Goose and Aider on `qwen3:8b`, thinking off (`D64`)   |
|            | Feasibility on `FTS-01A`: both graded, reward 0; both join the cohort   |
| 2026-12-05 | Decision `D64`: Goose and Aider reach `qwen3:8b` with the same settings |
| 2026-12-11 | Closed Aider and OpenCode for the pilot (`D65`, `D66`); froze the pilot (`D67`) |
|            | Goose pilot: 3 trials, 1 passed (`FTS-01A`, used in development)    |
|            | Released the project history (`D68`)                                |
| 2026-12-13 | Follow-up steps 1 to 6 (`D69` to `D74`): eligibility, isolation, private seed, 6 tasks, frozen protocol |
| 2026-12-14 | Experiment 1: 12 matched trials, Goose and OpenCode 0 of 6 each; regraded 12 of 12; released (`D75`) |
| 2026-12-16 | Experiment 2 scope and methods (`D76`); `FTS-09A`, OpenHands, qualification (`D77` to `D80`) |
| 2026-12-17 | `FTS-07A` (`D82`, `D87`); `A10` not eligible (`D83`); `A8b` eligible (`D84`); diagnostic evaluator (`D85`); no historical data yet (`D86`) |
| 2026-12-18 | Plan B, synthetic only (`D89`); 16,384 context (`D90`); final bundles (`D91`); protocol frozen in `f864865` (`D92`) |
|            | Experiment 2: 48 of 48 trials scored, 2 passed; `D93` and `D94` recorded during the matrix |
|            | Regrade 48 of 48 agree (`D96`); error-recovery sources (`D95`); results committed in `f18dfc6` and pushed |
|            | Read-only evidence audit: 13 metrics recomputed, 0 mismatches; experimental phase closed |
|            | Experiment 2 release built and validated from a fresh export: 8 of 8 task hashes, 48 of 48 regrades, metrics, and figures; not committed |
|            | Release committed and pushed in `d837430`; the 2 notebooks written and run end to end in the course image, not committed |
