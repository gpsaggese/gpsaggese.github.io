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

## Next

1. `M2` of `04-plan.md`: `PR_C1` (Agent A) and `PR_D1`, then `PR_H1` to `PR_H3`;
   the user approved the install of Harbor 0.27.0 on 2026-12-04
2. The user approves the 5.2 GB download of `qwen3:8b` for `PR_G1`
3. Ask the instructor whether hosted model inference is allowed: PRD open question 1
4. Confirm the title of issue #1028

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
