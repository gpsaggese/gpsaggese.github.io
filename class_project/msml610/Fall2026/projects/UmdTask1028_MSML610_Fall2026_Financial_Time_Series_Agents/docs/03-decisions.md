# Financial Time-Series Agents Decisions

- Written by hand at project initialization, following
  `.claude/templates/project_decisions.template.md`

## Project Setup

### `D1` (Template files use the fin_ts_agents prefix)

- **Decision**: rename the 5 files that `create_project.py` names after the dir to
  the prefix `fin_ts_agents`
  - `fin_ts_agents.API.ipynb`, `fin_ts_agents.API.py`
  - `fin_ts_agents.example.ipynb`, `fin_ts_agents.example.py`
  - `fin_ts_agents_utils.py`
- **Why**: the dir name is the branch name, which gives long names and a Python
  module name with uppercase letters
  - The course reference layout names the files after the subject, e.g.,
    `autogen.API.ipynb` and `autogen_utils.py` in `tutorials/Autogen`
- **Alternatives**: keep the names that the script generates
- **Status**: accepted

### `D2` (The Docker image name is lowercase)

- **Decision**: set `IMAGE_NAME` in
  [`docker_name.sh`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docker_name.sh)
  to `umd_project_umdtask1028_msml610_fall2026_financial_time_series_agents`
- **Why**: `create_project.py` writes `umd_project_<dir name>`, which has uppercase
  letters
  - Docker rejects repository names with uppercase letters, so `docker_build.sh`
    would fail
  - The template comment in `docker_name.sh` also asks for lowercase
- **Alternatives**: a short name, e.g., `umd_project_fin_ts_agents`, which is less
  clearly unique across the class projects
- **Status**: accepted

### `D3` (Project Claude config lives in the project dir)

- **Decision**: keep all the project Claude config in this dir and start Claude Code
  sessions in the repo root
  - Project instructions:
    [`CLAUDE.md`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/CLAUDE.md)
  - Skills: `.claude/skills/<name>/SKILL.md` of this dir
  - Subagents: `.claude/agents/<name>.md` of this dir
- **Why**: the repo-root `.claude/` is a link into the `helpers_root` submodule,
  which must not change
  - Claude Code loads the `CLAUDE.md` and the skills of a subdir once it reads or
    edits a file in that subdir
  - Claude Code does not discover subagents below the working dir: add this dir with
    `/add-dir` (CLI `--add-dir`) to load them
  - The shared hooks and the paths in `.claude/rules.md` resolve only from the repo
    root
  - Verified on 2026-12-03 with a fresh-context read-only subagent: after it read
    `requirements.txt` of this dir, Claude Code attached this `CLAUDE.md`, and the
    subagent quoted its branch, ownership, integrity, paid API, and commit rules
  - The load follows a file tool (`Read`, `Edit`, `Write`) on a file of this dir; a
    `Bash` command alone does not trigger it
- **Alternatives**:
  - Start sessions in this dir: it breaks the shared hooks and the rule paths
  - Put the config in the repo-root `.claude/`: it modifies the shared submodule
- **Status**: accepted

### `D4` (Docker files are copies of the template)

- **Decision**: keep the Docker files that `create_project.py` copies, instead of
  replacing them with links to `class_project/project_template` (`create_links`)
- **Why**: the project keeps a frozen copy, so a later change of the template does
  not change the environment of past runs
  - The files stay identical to the template, as the course guidelines ask, except
    `docker_name.sh`
- **Alternatives**: links to the template, which follow template updates
  automatically
- **Status**: accepted

### `D5` (One branch with a coordinator and file owners)

- **Decision**: develop on one branch and one working dir, with the main Claude
  session as the coordinator and subagents that own disjoint files
  - The rules are in
    [`CLAUDE.md`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/CLAUDE.md)
- **Why**: the course workflow uses one branch per project and the user asked for no
  extra branches or worktrees
  - Disjoint file ownership avoids conflicting writes in the shared working dir
- **Alternatives**: one worktree or branch per subagent
- **Status**: accepted

## Commit Checks

### `D6` (Commit-check tools are installed natively)

- **Decision**: install the tools that the course commit checks need on the Mac host
  - `ruff` 0.17.1 with `uv tool install ruff==0.17.1`, in `~/.local/bin/ruff`
  - `gitleaks` 8.30.1 with `brew install gitleaks`, in `/opt/homebrew/bin/gitleaks`
- **Why**: without `ruff`, `check_ruff_format` skips and still reports "passed";
  without `gitleaks`, `check_gitleaks` pulls `zricethezav/gitleaks:latest`
  - The version of `ruff` matches the pin `v0.17.1` in the shared
    `.pre-commit-config.yaml`
  - `check_gitleaks` prefers a native binary on the `PATH`, which is faster than a
    container
- **Alternatives**: the `zricethezav/gitleaks:latest` Docker image, which is not
  pinned to a version
- **Status**: accepted

### `D7` (The merged-branch check stays skipped)

- **Decision**: leave `check_merged_branch` skipped and do not fetch `master`
- **Why**: the check finds the default branch with `git branch --list master main`,
  which lists only local branches
  - A fetch creates only a remote-tracking ref, e.g., `refs/remotes/upstream/master`,
    so the check still skips
  - Passing the check needs a local `master` branch, and the project uses one branch
    only, see
    [`D5`](#d5-one-branch-with-a-coordinator-and-file-owners)
  - The check guards against commits to an already merged branch: this branch has
    no commits of its own yet
- **Alternatives**: create a local `master` from a shallow fetch of `upstream/master`
- **Status**: accepted

## Research Requirements

- The user answered the open questions 1 to 10 of `01-prd.md` on 2026-12-03
  - Each answer below changed the requirements of `01-prd.md`

### `D8` (Solutions are code and output files)

- **Decision**: in each of the 12 cases, the agent submits both executable solution
  code that follows one common interface and the output files of the case
  - Requirements: [`R4`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r4-output-contract), [`R36`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r36-code-and-output-submission) of the PRD
- **Why**: hidden input variants and the leakage perturbation tests can run only on
  code, and the output files keep the visible task concrete for the agent
- **Alternatives**:
  - Output files only: a hard-coded answer passes, and no hidden variant can run
  - Code only: the task loses a visible deliverable the agent can check
- **Status**: accepted

### `D9` (FTS-04B repairs a leaky feature pipeline)

- **Decision**: `FTS-04B` gives the agent an existing financial feature pipeline that
  leaks future data and asks the agent to repair it
  - Numerical reference tests and hidden future-data perturbations verify the repair
  - Requirement: [`R37`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r37-leakage-repair-case) of the PRD
- **Why**: `FTS-04A` already asks the agent to build past-only features, so a repair
  task tests a different skill: finding leakage in existing code
- **Alternatives**: ask the agent to build leak-free features checked only by hidden
  perturbation tests, which overlaps `FTS-04A`
- **Status**: accepted

### `D10` (Every case has a hidden input variant)

- **Decision**: every case has at least one meaningful hidden input variant, and the
  verification runs the submitted code on it in a restricted environment
  - The restricted environment exposes no reference answers, grading logic,
    credentials, or submissions of other runs
  - Requirements: [`R10`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r10-hidden-input-variations), [`R11`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r11-grading-material-isolation) of the PRD
- **Why**: a hidden variant catches solutions that hard-code the visible outputs or
  ignore an edge case
- **Alternatives**: hidden variants only in some cases, which makes the families
  unequal in difficulty
- **Status**: accepted

### `D11` (The task reward is binary)

- **Decision**: a run gets reward 1 when it passes every mandatory test of its case,
  including the hidden tests, and 0 otherwise
  - The result of each test is kept as a diagnostic metric
  - The numerical tolerances are fixed before the experiments
  - Requirements: [`R4`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r4-output-contract), [`R25`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r25-primary-metric), [`R26`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r26-diagnostic-metrics) of the PRD
- **Why**: a binary reward is simple to explain and to compare across cases, and the
  test results still show partial progress
- **Alternatives**: partial credit per test, which depends on how many tests each
  case has
- **Status**: accepted

### `D12` (Retries and the denominator)

- **Decision**:
  - A confirmed infrastructure failure is retried at most 2 times
  - An agent failure is never retried
  - An agent timeout is an agent failure, unless independent evidence establishes an
    infrastructure failure
  - The primary success rate excludes the unresolved infrastructure failures, and the
    report gives them next to the planned attempts, the completed attempts, and the
    coverage
  - Requirements: [`R21`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r21-denominator-and-retry-policy), [`R22`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r22-failure-attribution), [`R41`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r41-experiment-coverage) of the PRD
- **Why**: retrying only the failures that the agent did not cause keeps the rate a
  measure of the agent, and reporting coverage keeps the exclusions visible
- **Alternatives**: count every failure as a 0, which blames the agent for a broken
  machine
- **Status**: accepted

### `D13` (Cohort target and fallback)

- **Decision**: target 6 configurations across 5 frameworks, with OpenHands as an
  optional 7th configuration or a substitute
  - Keep both controlled comparisons when possible, but drop one rather than lose a
    framework
  - The minimum cohort is 4 configurations across 3 frameworks
  - Record each exclusion and freeze the cohort before the main experiments
  - Requirements: [`R16`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r16-controlled-comparisons), [`R17`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r17-cohort-and-protocol-freeze), [`R38`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r38-cohort-fallback) of the PRD
- **Why**: framework diversity answers `RQ4`, and the free tiers may not all work
- **Alternatives**: require all 6 targets, which can stop the study
- **Status**: accepted

### `D14` (Evidence of zero additional charges)

- **Decision**: before its first evaluated run, each hosted configuration records the
  dated free-tier terms, the exact model ID, the authentication method, the quotas,
  and the billing configuration
  - Paid fallbacks and automatic top-ups stay disabled
  - The feasibility test checks that the run added no charge
  - Requirement: [`R14`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r14-zero-additional-charges) of the PRD
- **Why**: free tiers change, and some tools fall back to paid models silently
- **Alternatives**: trust the provider's free-tier page alone
- **Status**: accepted

### `D15` (Hosted inference is an unconfirmed dependency)

- **Decision**: keep the benchmark execution, the datasets, the grading, and the
  analysis local, and treat the hosted model inference of `A1` to `A4` as a
  dependency that needs confirmation from the instructor
  - The instructor approved Harbor
  - The design continues without assuming the answer
  - Requirement: [`R40`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r40-local-benchmark-execution), open question 1 of the PRD
- **Why**: the course guidelines ask that projects run locally without cloud
  resources unless the project description says otherwise
- **Alternatives**: a local-only cohort, which leaves only `A5` and `A6`, below the
  minimum of [`D13`](#d13-cohort-target-and-fallback)
- **Status**: proposed

### `D16` (Provisional experiment settings)

- **Decision**:
  - A provisional agent time limit of 10 minutes per case, reassessed in the pilots
    and frozen before the main experiments
  - Fresh environments, no human assistance, controlled tool permissions, fixed task
    prompts, and recorded model settings
  - One local-model run at a time, and a hosted concurrency set from the verified
    free-tier limits
  - The first matrix is complete before any repetition starts
  - The target is 2 attempts, 144 runs for 6 configurations, subject to the pilots
  - With 1 attempt only, the report makes no consistency claim
  - Requirements: [`R20`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r20-run-count), [`R29`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r29-attempt-consistency), [`R39`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r39-run-settings) of the PRD
- **Why**: one Mac with 16 GB of RAM runs the local model, and the free tiers have
  request quotas
- **Alternatives**: run both attempts together, which risks an incomplete matrix
- **Status**: accepted

### `D17` (Next-semester extensions)

- **Decision**: real financial datasets, more cases, larger experiments, and
  comparisons with other benchmarks are next-semester extensions
  - The PRD lists them as non-goals of this semester
- **Why**: the 10-day window fits only the 12 synthetic cases and the 6 target
  configurations
- **Alternatives**: none considered
- **Status**: accepted

### `D18` (Survivorship bias is out of scope)

- **Decision**: drop survivorship bias from the benchmark scope and from `idea.md`
- **Why**: each case uses one synthetic price series, and survivorship bias needs a
  universe of assets that enter and leave it
  - No case of the 12 of the PRD tests it
- **Alternatives**: add a case on a synthetic asset universe, a next-semester
  extension of [`D17`](#d17-next-semester-extensions)
- **Status**: accepted

## Design

- Proposed by `.claude/skills/architecture.write_design/SKILL.md` on 2026-12-03, with
  the design docs `02-design.architecture.md` and `02.1` to `02.8`
- The user approved the design on 2026-12-03
- The Harbor facts come from the Harbor docs and code at tag `v0.27.0`, read on
  2026-12-02; none is verified on this Mac until its pilot passes

### `D19` (Harbor runs on the Mac host)

- **Decision**: install Harbor 0.27.0 on the Mac host with
  `uv tool install harbor==0.27.0`, after the user approves, and run it against
  Docker Desktop
- **Why**: Harbor needs Python 3.12 or later and starts its own containers through
  Docker
  - Inside the course container, it would need the Docker socket and identical host
    and container paths, which changes the course scripts
  - Harbor changes fast between releases, so the version is pinned
- **Alternatives**: Harbor in the course container with the Docker socket mounted
- **Status**: accepted on 2026-12-03

### `D20` (One pinned benchmark image)

- **Decision**: build one benchmark image from `bench/Dockerfile`, a digest-pinned
  `python:3.12-slim` base plus the pinned `bench/requirements.txt`, and use the same
  base and pins for the agent and verifier images of every task
- **Why**: the course image installs unpinned packages, and the answers depend on
  versions, e.g., `pct_change` forward-fills by default in pandas 2.x and accepts
  only `fill_method=None` in pandas 3.x
- **Alternatives**: the course image with extra `pip install` steps, which is not
  pinned
- **Status**: accepted on 2026-12-03

### `D21` (Data is generated once and committed with checksums)

- **Decision**: generate the data once in the benchmark image, commit the files and a
  manifest with SHA-256 checksums and the library versions, and never regenerate at
  verification time
- **Why**: NEP 19 gives `numpy.random.Generator` no stream guarantee across NumPy
  versions, so only committed files are stable
- **Alternatives**: regenerate from seeds at each run
- **Status**: accepted on 2026-12-03

### `D22` (The submission interface is a CLI script)

- **Decision**: every case asks for `solution/solve.py --input_dir --output_dir` and
  the output files in `/app/output`
- **Why**: every agent and model handles a script and a command line, and the
  verifier can run it as another user, on hidden inputs, with a timeout
- **Alternatives**: a Python function that the verifier imports, which runs the
  agent's code inside the grading process
- **Status**: accepted on 2026-12-03

### `D23` (Harbor grades in a separate verifier container)

- **Decision**: every task has `tests/Dockerfile`, so Harbor grades in a fresh
  container with no network that receives only the artifacts `/app/solution` and
  `/app/output`
- **Why**: in this mode the tests are built into the verifier image and never
  uploaded to the agent container, and no change that the agent made to its own
  container reaches the grading
- **Alternatives**: the shared mode, where Harbor copies `tests/` into the agent
  container after the agent stops
- **Status**: accepted on 2026-12-03; pilot `P3` must confirm it

### `D24` (The submitted code runs as an unprivileged user)

- **Decision**: the verifier runs `solve.py` as the user `runner`, with an empty
  environment, a 120-second timeout, and the inputs copied to a temp dir; `/tests` is
  owned by `root` with mode `0700`
- **Why**: the submitted code then cannot read the expected outputs or the tests,
  which [`R11`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r11-grading-material-isolation) requires
- **Alternatives**: run the code as `root` in the verifier container
- **Status**: accepted on 2026-12-03; pilot `P3` must confirm it

### `D25` (A clean regrade checks every reward)

- **Decision**: after the experiments, re-run the verifier image with
  `--network none` on every stored submission and compare every test outcome with
  the run record
- **Why**: it proves [`R24`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r24-reproducible-grading) and lets a reviewer regrade without running any agent
- **Alternatives**: trust Harbor's reward alone
- **Status**: accepted on 2026-12-03

### `D26` (Project tests run with a project-local pytest.ini)

- **Decision**: add `pytest.ini` to this dir, with `--confcutdir=.`, and run the
  project tests from this dir in the benchmark image
- **Why**: `class_project/msml610/conftest.py` stops collection below it and must not
  change; a local `pytest.ini` makes this dir the `rootdir`, and `--confcutdir` stops
  pytest from loading conftest files above it
- **Alternatives**: edit the shared conftest, which the course staff owns
- **Status**: accepted on 2026-12-03; pilot `P10` must confirm it

### `D27` (Ollama serves the local model on the host)

- **Decision**: run Ollama on the Mac host and reach it from the agent containers at
  `http://host.docker.internal:11434`
- **Why**: on the host, Ollama uses the Apple GPU and the memory outside the Docker
  VM; Docker Desktop resolves `host.docker.internal` to the host
- **Alternatives**: Ollama in a container, which has no GPU on Docker Desktop
- **Status**: accepted on 2026-12-03; pilot `P5` must confirm it

### `D28` (Run labels come from rules)

- **Decision**: label each run `passed`, `agent_failure`, or `infra_failure` from its
  Harbor exception type with a fixed table, and give each agent failure its
  categories from the tags of its failed tests
- **Why**: rule-based labels are reproducible, and they follow [`D12`](#d12-retries-and-the-denominator)
- **Alternatives**: label each run by hand
- **Status**: accepted on 2026-12-03

### `D29` (Leakage tests use perturbation, prefix, and sensitivity checks)

- **Decision**: the `temporal` tests change the inputs after a cut date and require
  the outputs up to that date to stay the same, require prefix invariance, and
  require that a change at the cut date changes some later output
- **Why**: the checks catch look-ahead without knowing how the code works, and the
  sensitivity check stops a constant output from passing
- **Alternatives**: read the code of the agent for `shift(-1)` and similar patterns,
  which misses other leaks
- **Status**: accepted on 2026-12-03

### `D30` (Each task ships a format checker without answers)

- **Decision**: put `check_format.py` and `contract.json` in every agent container;
  they check file names, columns, types, and row counts, never values
- **Why**: every agent gets the same help to meet the contract, so the study
  measures financial errors more than file-name errors
- **Alternatives**: no checker, which makes format failures dominate the results
- **Status**: accepted on 2026-12-03

### `D31` (Tolerances come from measured gaps)

- **Decision**: set each tolerance to at least 100 times the largest gap between the
  reference and the independent check, and keep the error of each negative at least
  100 times the tolerance; freeze the tolerances with the protocol
- **Why**: the tolerance then absorbs harmless differences, e.g., of summation order
  or solver, and still rejects every planted error
- **Alternatives**: one global tolerance, or the `numpy.isclose` defaults, which the
  NumPy docs call unsuitable for values below 1
- **Status**: accepted on 2026-12-03

### `D32` (Raw Harbor job dirs stay out of Git)

- **Decision**: commit the protocol, the cohort, the run records, the submissions,
  the regrade, and the metrics; keep the raw Harbor `jobs/` dirs and the generated
  `tasks/` out of Git with a `.gitignore` in this dir, and record the checksum of
  each trial dir
- **Why**: the agent logs can be large for a course PR, and the run records and
  submissions are enough to regrade
- **Alternatives**: commit everything
- **Status**: accepted on 2026-12-03

### `D33` (One dir per case, owned by the family agent)

- **Decision**: each case lives in `cases/fts_<id>/`, and the agent of its family
  owns the whole dir; the shared modules stay with the coordinator
- **Why**: disjoint dirs give the non-overlapping ownership of [`D5`](#d5-one-branch-with-a-coordinator-and-file-owners)
- **Alternatives**: one module per family, which mixes 2 cases in one file
- **Status**: accepted on 2026-12-03

### `D34` (The agent phase keeps the network)

- **Decision**: the agent containers use Harbor's `public` network mode
- **Why**: hosted models, the host's Ollama, and the agent installs need it, and
  allowlists need Harbor's egress sidecar, which may not work on Docker Desktop
- **Alternatives**: an allowlist of the model endpoint, if pilot `P2` passes
- **Status**: accepted on 2026-12-03

### `D35` (Grading material stays off the remote until the experiments end)

- **Decision**: keep the grading material off the public remote until the main
  experiments and the repetitions are complete
  - The grading material: the reference solutions, the hidden datasets, the hidden
    seeds, the expected outputs, the verifier tests, and any document that reveals a
    hidden answer
  - Local commits are allowed, each with the approval of the user
  - Every local commit after the first case contains grading material, so the branch
    is not pushed before the experiments end; the first push then carries the whole
    history
- **Why**: the agents have the network during their runs and could find a public
  copy of the grading material
- **Alternatives**: push as usual and accept the risk
- **Status**: accepted on 2026-12-03

## Design Review

- The user approved the design on 2026-12-03 with the answers and the safeguards
  below

### `D36` (Returns stay undefined across missing sessions)

- **Decision**: where a case asks for session-aligned returns, a return is a
  single-session return, defined only when the session and the previous calendar
  session both have a price; a return over a gap is a multi-session return and is
  never written in a single-session column
  - No case forward-fills missing prices unless its task text asks for it
  - In `FTS-02A`, finding the missing sessions stays the primary task
- **Why**: a multi-session return in a daily column mixes horizons and hides the gap
- **Alternatives**: report the multi-session return on the first session after a gap
- **Status**: accepted on 2026-12-03

### `D37` (Both Gemini authentication methods are candidates)

- **Decision**: test `A1` with both the Google login and an unpaid API key in the
  feasibility phase, and keep the method that gives verified no-charge runs, enough
  quota for the matrix, and the most reproducible model configuration
- **Why**: the Google login has the larger quota and the API key the more
  predictable model choice, and only a pilot shows which works headless
- **Alternatives**: choose one method now
- **Status**: accepted on 2026-12-03

### `D38` (The cohort stays at 6 targets until the feasibility tests end)

- **Decision**: keep the 6 target configurations across 5 frameworks, with OpenHands
  as an optional addition or substitute, and drop a target only after its
  feasibility test fails with a recorded reason
- **Why**: framework diversity answers `RQ4`, and an early cut loses it for good
- **Alternatives**: cut the risky targets, e.g., `A4`, before testing them
- **Status**: accepted on 2026-12-03

### `D39` (Submitted code is untrusted)

- **Decision**: treat every submitted file as untrusted, and run submitted code in
  the verifier with:
  - The unprivileged user `runner`, an empty environment, and no credentials
  - No access to `/tests`, the expected outputs, `/logs/verifier`, or a Docker socket
  - Limits on CPU time, memory, process count, and file size, and a wall-clock
    timeout
  - A copy of the artifacts that drops symbolic links and caps the total size
- **Why**: the agent writes the code, and a mistake or a shortcut in it must not read
  answers, change the reward, or harm the machine
- **Alternatives**: rely on the container boundary alone
- **Status**: accepted on 2026-12-03

### `D40` (Isolation and tampering tests gate the feasibility phase)

- **Decision**: before any real agent runs, deliberate attack submissions must fail
  to read the answers, reach the network, find credentials or a Docker socket, write
  the reward, or exhaust the machine, and the agent image layers must hold no grading
  material
- **Why**: the isolation of the design is untested until a submission tries to break
  it
- **Alternatives**: test the isolation only by reading the configuration
- **Status**: accepted on 2026-12-03

### `D41` (Harbor features are verified against the pinned release)

- **Decision**: check every Harbor feature that the design uses against the installed
  Harbor 0.27.0, its CLI help, its task schema, and a run, not against the latest
  docs
- **Why**: the Harbor docs on the main branch already differ from 0.27.0, e.g., the
  attempts flag
- **Alternatives**: follow the latest docs
- **Status**: accepted on 2026-12-03

### `D42` (Agent and verifier images share only a pinned base)

- **Decision**: build the agent image and the verifier image separately from one
  pinned base image
  - The agent image builds from `environment/` only and never holds a reference
    solution or grading material in any layer
  - The verifier image builds from `tests/` and sets `no-network` explicitly
- **Why**: a shared base keeps the library versions equal, and separate builds keep
  the grading material out of every layer the agent can read
- **Alternatives**: one image with the tests removed after the build, which leaves
  them in a lower layer
- **Status**: accepted on 2026-12-03

## Plan

- Written by `.claude/skills/project.create_plan/SKILL.md` on 2026-12-03, with
  `04-plan.md`

### `D43` (Plan PRs land as approved local commits)

- **Decision**: each `PR_<id>` of `04-plan.md` is a review unit that lands as one or
  more local commits on the project branch, after the user approves it; the course
  submission is one GitHub PR at the end
- **Why**: the project uses one branch, and the course grades one PR per project
- **Alternatives**: one GitHub PR per plan PR, which needs more branches
- **Status**: accepted on 2026-12-03

### `D44` (Project skills, subagents, and hooks)

- **Decision**: add to this dir one skill that encodes how to build a case, and 3
  subagent definitions: a case developer, a Harbor developer, and a read-only
  reviewer; install the course commit hooks with the course installer
  `helpers_root/dev_scripts_helpers/git/git_hooks/install_hooks.py`
- **Why**: the 3 case agents follow one recipe, the reviewer cannot write by
  construction, and the hooks run the course checks at every commit
  - The installer writes only links in `.git/hooks`, which Git does not track
- **Alternatives**: general-purpose subagents with long prompts, and manual checks
- **Status**: accepted on 2026-12-03; the hook install was changed by
  [`D45`](#d45-local-wrapper-hooks-run-the-course-checks)

## Implementation

### `D45` (Local wrapper hooks run the course checks)

- **Decision**: install the course hooks as 2 local shell scripts, `pre-commit` and
  `commit-msg`, in `.git/hooks` of this clone, instead of the links that
  `helpers_root/dev_scripts_helpers/git/git_hooks/install_hooks.py` creates
  - Each script sets `PYTHONPATH` to `helpers_root`, puts `~/.local/bin` and
    `/opt/homebrew/bin` first on the `PATH`, and runs the course script
    `pre-commit.py` or `commit-msg.py` unchanged with `python3`
  - `pre-commit` deletes `tmp.precommit_output.txt` after a pass and keeps it after
    a failure
- **Why**: the links of the installer fail on this Mac
  - `commit-msg.py` starts with `#!/usr/bin/env python`, and `python` is not on the
    `PATH`
  - Both scripts import `dev_scripts_helpers`, which needs `helpers_root` on the
    `PYTHONPATH`
  - `ruff` and `gitleaks` must be on the `PATH`, or their checks skip and still
    print "passed"
  - The scripts stay local: Git does not track `.git/hooks`, `core.hooksPath` is
    unset, and the 4 Git LFS hooks are untouched
- **Verified** on 2026-12-03 with a bare `PATH` and no `PYTHONPATH`:
  - A message that starts with a lowercase letter fails `commit-msg`, exit code 1
  - A staged file that does not compile fails `pre-commit`, exit code 255
  - A clean tree passes all 9 checks
  - `check_ruff_format` rewrites badly formatted files in place and does not fail;
    restage the rewritten files before the commit
- **Not used**: `pre-commit-dry-run.py`, which calls the missing function
  `python_compile()` and writes its log into the `helpers_root` submodule
- **Alternatives**:
  - The installer links plus a `python` link and a global `PYTHONPATH` in the shell
    profile: changes the user environment outside the repo
  - Manual checks before each commit: easy to forget
- **Status**: accepted on 2026-12-03

### `D46` (Benchmark code does not use the course helpers)

- **Decision**: the benchmark modules and their tests import only the standard
  library, `numpy`, `pandas`, `scikit-learn`, and `pytest`, never the course
  packages `helpers`, `dev_scripts_helpers`, or `config_root`
  - Checks raise `ValueError` instead of `hdbg.dassert()`
  - Tests are plain `pytest` classes `Test_<function>` with methods `test1`,
    `test2`, ..., the 4 section comments of `.claude/skills/testing.rules.md`, and
    the `tmp_path` fixture instead of `hunitest` scratch dirs
- **Why**: the code runs in the benchmark image and in the Harbor task containers,
  which do not have the course packages
  - `fin_ts_agents_grading.py` and `fin_ts_agents_check_format.py` are copied alone
    into the containers
  - `test/test_fin_ts_agents_imports.py` fails on any import of a course package
- **Scope**: the course template files `fin_ts_agents_utils.py` and the notebooks
  run in the course container and keep the course helpers
- **Alternatives**: install the `helpers` package in the benchmark image: it adds
  unpinned dependencies to the image of every task
- **Status**: accepted on 2026-12-03

### `D47` (The grader kills and reaps every process of `runner`)

- **Decision**: after each run of submitted code, `run_submission()` kills every
  process of `runner` and reaps them
  - A short process of `runner` calls `kill(-1, SIGKILL)`, which reaches a child
    that left the process group of the run
  - On Linux the grader is a child subreaper (`prctl(PR_SET_CHILD_SUBREAPER)`
    through `ctypes`), so it adopts the orphans of the run and reaps them
- **Why**: a killed orphan stays a zombie of PID 1, and PID 1 of a container
  without an init does not reap it
  - The zombies still count against the 64-process limit of `runner`
    ([`D24`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/03-decisions.md#d24-the-submitted-code-runs-as-an-unprivileged-user)),
    so one fork loop would make every later run of `runner` fail at `exec`
  - `test/test_fin_ts_agents_grading.py` (`Test_run_submission.test6`) checks that
    no process of `runner` is left, zombies included
- **Alternatives**:
  - `docker run --init`: Harbor starts the verifier container, so the project
    cannot rely on it
  - A user sweep without reaping: it leaves the zombies
- **Status**: accepted on 2026-12-03

### `D48` (The shared interfaces are frozen after `M1`)

- **Decision**: from the `M1` commit on, only the coordinator changes the shared
  interfaces, and each change gets a decision
  - `fin_ts_agents_types.py`: `CaseSpec`, `OutputSpec`, `VariantSpec`, `Tolerance`,
    the seeds, the schemas of `contract.json` and `tolerances.json`, and the path
    getters
  - `fin_ts_agents_check_format.py`: `check_output_dir()` and its messages
  - `fin_ts_agents_datagen.py`: the random streams and the data primitives
  - `fin_ts_agents_generate_data.py`: the case modules, i.e., `SPEC` in
    `fts_<id>_spec.py` and `build_variant()` in `fts_<id>_data.py`, and the
    manifest schema
  - `fin_ts_agents_grading.py`: `copy_artifacts()`, `run_submission()`,
    `compare_outputs()`, `perturb_after()`, `write_reward()`, and the JUnit
    properties `group` and `tag`
  - `fin_ts_agents_make_expected.py`: the files `fts_<id>_reference.py` and
    `fts_<id>_check.py`, the layout of `expected/`, and `expected_gaps.json`
- **Why**: the case developers and the Harbor developer write their files against
  these interfaces in parallel; a silent change would break their files
  - `04-plan.md` sets the freeze as the acceptance of `PR_I4`
- **Status**: accepted on 2026-12-03; it takes effect with the `M1` commit

### `D49` (User-level links register the 3 subagents)

- **Decision**: link the 3 subagent files of this dir from `~/.claude/agents/`, so
  that Claude Code Desktop sessions started in the repo root load them
  - A narrow exception to `D3`, approved by the user on 2026-12-03
  - The files in `.claude/agents/` of this dir stay the only definitions: the links
    hold no content
  - The skill stays in `.claude/skills/` of this dir, where it loads as `D3` says
  - `fin-ts-case-developer` and `fin-ts-harbor-developer` refuse an assignment
    unless the prompt names this project, the clone contains this dir, the branch
    is the project branch, and every owned path is inside this dir, see their
    section "Project Scope"
- **Why**: a Desktop session in the repo root did not list the 3 subagents in the
  `T1.1` check of 2026-12-03
  - Claude Code does not discover `.claude/agents/` below the working dir
  - The user chose not to troubleshoot the CLI login or `--add-dir` further
  - The repo-root `.claude/` is the shared submodule and cannot hold them
- **Registered** on 2026-12-03 as absolute links; no user-level agent existed
  before:
  ```bash
  > P=/Users/rushil/Downloads/MSML610_1028_clean/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents
  > mkdir -p ~/.claude/agents
  > for n in fin-ts-case-developer fin-ts-harbor-developer fin-ts-reviewer; do
      ln -s "$P/.claude/agents/$n.md" ~/.claude/agents/$n.md; done
  ```
  - `ln -s` fails instead of overwriting an existing file
  - No user-level `settings.json`, `settings.local.json`, model, or permission
    setting changed
- **Update**: edit only the files of this dir; the links follow them
  - The Claude Code subagent docs, read on 2026-12-03: Claude Code watches
    `~/.claude/agents/` and uses a changed definition at the next delegation, with
    no restart
  - If the clone moves, the links break: remove them and register them again
  - A project-level agent with the same name wins over a user-level one, so a
    session that also loads this dir uses the same file
- **Remove**:
  ```bash
  > rm ~/.claude/agents/fin-ts-case-developer.md \
      ~/.claude/agents/fin-ts-harbor-developer.md \
      ~/.claude/agents/fin-ts-reviewer.md
  > rmdir ~/.claude/agents
  ```
  - `rm` on a link deletes only the link, never the project file
  - `rmdir` fails if the dir holds other agents, and then the dir stays
- **Verification**: open, see `T1.1` in `04-plan.md`
  - The session that made the links did not list them: `~/.claude/agents/` did not
    exist when it started, so Claude Code did not watch it
  - In a new session, launch `fin-ts-reviewer` with a read-only prompt
  - If it is not found, replace each link with an identical copy (`cp`), check with
    `cmp`, and launch it once more: the docs do not say whether Claude Code follows
    links
    - With copies, every edit of a project file needs a new `cp` and a `cmp` check
- **Fallback**, if the copies are not found either: stop troubleshooting
  - Writing work: `general-purpose` subagents, with the body of the agent file and
    an explicit `Owned paths` list in the prompt
  - Review: `Explore` with a read-only prompt
    - `Explore` has no `Edit` or `Write` but has `Bash`, so read-only is an
      instruction, not a restriction: the coordinator runs `git status` after each
      review
  - `T1.1` stays open: it passes only when a custom agent runs
- **Verified** on 2026-12-04 in a new Desktop session in the repo root: `T1.1`
  passed, with the links and no fallback
  - The session listed all 3 subagents at start, so Claude Code follows the links
  - `fin-ts-reviewer` ran a read-only smoke test and reported the tools `Read`,
    `Grep`, `Glob`, and no `Write`, `Edit`, `Bash`, or `NotebookEdit`; `git status`
    did not change
  - The skill `fin_ts_agents.build_case` loaded once a file of this dir was read
  - The descriptions of the 2 writing agents started with `MSML610 Issue #1028`
    unquoted, so YAML read ` #1028 ...` as a comment and the session showed only
    "MSML610 Issue"; the descriptions are now quoted
- **Alternatives**:
  - `--add-dir` in the CLI: the CLI login expired, and the user chose not to fix it
  - Links in the repo-root `.claude/agents/`: modifies the shared submodule
  - Sessions started in this dir: break the shared hooks, see `D3`
- **Status**: accepted on 2026-12-03; verified on 2026-12-04

### `D50` (Harbor 0.27.0 runs from a venv, with telemetry off)

- **Decision**: install Harbor 0.27.0 in a dedicated Python 3.12 venv, not with
  `uv tool install`, and run every Harbor command with `HARBOR_TELEMETRY=0`
  - A change of `D19`, approved by the user on 2026-12-04 as "an isolated tool
    environment"
  - Installed on 2026-12-04:
    ```bash
    > V=~/.local/share/fin_ts_agents/harbor-0.27.0
    > /opt/homebrew/bin/python3.12 -m venv "$V"
    > "$V/bin/python" -m pip install harbor==0.27.0
    > HARBOR_TELEMETRY=0 "$V/bin/harbor" --version
    0.27.0
    ```
  - Python 3.12.13 from Homebrew; 115 packages with `pip`; 459 MB on disk
  - The binary is not on the `PATH`: scripts call it by its absolute path
- **Why**:
  - `uv` is not installed on the Mac, and installing it is an extra system-level
    dependency; a standard-library venv gives the same isolation
  - Harbor 0.27.0 sends usage telemetry to PostHog (`us.i.posthog.com`) by default,
    from `harbor/telemetry.py`; `HARBOR_TELEMETRY=0` turns it off
    - The first 3 commands, `--version`, `--help`, and `run --help`, ran without
      the variable on 2026-12-04 and created the install id
      `~/Library/Application Support/harbor/telemetry_id`, so they likely sent
      their command names, flags, and the Harbor version; Harbor's allowlist
      excludes project data
- **Checked from the 0.27.0 source and CLI** on 2026-12-04, before any run (`D41`):
  - The CLI has `--n-attempts`, `--n-concurrent`, `--jobs-dir`, `--job-name`,
    `--ak`, `--ae`, and `--max-retries`
  - The `task.toml` sketch of `02.5` validates against `TaskConfig`;
    `network_mode` accepts only `no-network`, `public`, and `allowlist`
  - `TaskConfig` accepts unknown top-level keys without an error, so the builder
    tests assert the exact field names
  - The separate verifier builds its image from `tests/`, with the tests inside
  - The reward is `/logs/verifier/reward.txt` or `reward.json`
  - The Oracle copies `solution/` to `/solution` and runs `solve.sh`
  - The timeout errors are `AgentTimeoutError`, `AgentSetupTimeoutError`,
    `VerifierTimeoutError`, and `EnvironmentStartTimeoutError`
- **Corrected by the runs** of `PR_H1` on 2026-12-04; the first source reading
  was wrong on 3 points:
  - `[verifier.environment]` in `task.toml` selects the separate verifier; without
    it the mode is shared, even with a `Dockerfile` in `tests/`
  - The `artifacts` arrive in the verifier at their source paths, e.g.,
    `/app/output`, not under `/logs/artifacts/`
  - The verifier container had no mount; `test.sh` still locks `/logs/verifier` to
    `root` with mode `0700` and writes the reward last, and the `write_reward`
    attack could not set it
  - The run checks are in `harbor/pilot/RELEASE_CHECKS.md` (`PR_H1`)
- **Alternatives**:
  - Install `uv` with Homebrew, then `uv tool install harbor==0.27.0`
  - Keep the telemetry on: it sends data off the Mac with no benefit to the study
- **Status**: accepted on 2026-12-04

### `D51` (Docker removes the verifier network)

- **Decision**: the verifier runs with Docker's `network_mode: none`, set by a
  `tests/docker-compose.yaml` that the task builder writes, instead of Harbor's
  `network_mode = "no-network"`
  - `[verifier.environment]` stays in `task.toml`: it selects the separate verifier,
    see `D50`
  - It also sets `cpus = 2` and `memory_mb = 2048`, the limits of the agent; Harbor
    sets no limit on the verifier by default
  - The compose file also sets `pids_limit: 256` and `memswap_limit: 2048m`:
    Docker gives a container with a memory limit as much swap again by default,
    so without it the verifier could use about 4 GiB and the OOM path of `D53`
    would not trigger reliably (`experiments/pilot_m2/evidence/swap_default.txt`)
  - The compose file adds `cap_add: [SYS_RESOURCE]`, which Docker leaves out by
    default: with it, the grader's OOM score of 1000 for a run is also a floor
    that the run cannot lower, see `D53`; the run itself, as `runner`, has no
    capability
  - `[verifier] environment_mode = "separate"` is set explicitly, see `D50`
  - A change of `02.5` and of `D42`, which asked for `no-network` set explicitly
- **Why**: Harbor 0.27.0 rejects `no-network` and `allowlist` on this Mac
  - Its Docker environment enforces both with an egress sidecar that needs
    nftables with `CONFIG_NFT_FIB_INET`; the Docker Desktop kernel lacks it, and
    the sidecar images are not on this Mac
  - The job `toy.design_no_network` ended with `ValueError: network_mode=
    'no-network' is not supported by EnvironmentType.DOCKER`
  - With `network_mode: none`, the `network` attack and a check as `root` found an
    empty route table, no DNS, and no Docker socket, see
    `harbor/pilot/RELEASE_CHECKS.md`
- **Alternatives**:
  - Harbor's egress sidecar: needs another Docker host kernel and image pulls
  - Grade only in the benchmark image with `docker run --network none`, outside
    Harbor: loses Harbor's trial records
- **Open**, not part of `M2`:
  - The limit of 64 processes of `runner` counts every container of the Docker VM,
    so concurrent verifiers share it; the `M2` jobs run with `-n 1`, and `PR_E2`
    decides the concurrency
  - Nothing caps the total bytes that `runner` writes
  - The retry settings of the job config need `exclude_exceptions` too, for
    `PR_E2`
  - The host copy of the artifacts keeps absolute links and special files, so the
    collector of `PR_E3` never follows a link or opens a special file
  - When an artifact dir holds a relative link that leaves it, `docker cp` refuses
    it and Harbor drops the whole dir as a best-effort download: an agent that
    leaves such a link loses its own outputs, and no grading file moves
  - The agent container has no PID or storage limit and the default swap
- **Status**: accepted on 2026-12-04

### `D52` (The data manifest pins the inputs; tests pin the expected outputs)

- **Decision**: keep `data/manifest.json` and `data_version` for the generated
  inputs only, as `02.2` and the frozen `fin_ts_agents_generate_data.py` define
  them; pin the expected outputs with 2 other checks
  - `Test_committed_data` of each case regenerates the inputs and the expected
    outputs in the benchmark image and compares them byte for byte with `data/`
  - `tasks/tree_hash.json` holds the SHA-256 of every task file, including
    `tests/expected/`, and every run record stores it (`02.5`)
  - The acceptance of `PR_D1` reads "every input file of the case" instead of
    "every file of the case"
- **Why**: the review of `M2` found that the expected outputs have no checksum in
  the manifest
  - Adding them changes the manifest schema of the frozen interfaces (`D48`)
  - The 2 checks above already fail on a changed expected file, and the tree hash
    identifies the grading material of each run
- **Alternatives**: `fin_ts_agents_make_expected.py` records the SHA-256 and the
  row count of each expected file and folds them into `data_version`, a change of
  `D48`
- **Status**: accepted by the coordinator on 2026-12-04; the user may choose the
  alternative

### `D53` (Every trial ends with a reward, and a run cannot starve the grader)

- **Decision**: harden `fin_ts_agents_grading.py` and `test.sh`, so that a
  submission cannot end a trial without a reward file, or turn its own failure
  into a `grader_error`, by any path that the reviews found; 2 paths stay open,
  see **Open**
  - `run_submission()` keeps the stdout and stderr logs in a temp dir that only
    the grader can open, outside the work dir of `runner`, and reads them without
    following a link or blocking on a FIFO
  - A run as `runner` gets the OOM score adjustment 1000, so that the kernel kills
    the submitted code, not `pytest`, when the processes of a run fill the memory
    of the verifier: `RLIMIT_AS` bounds each process, not their sum
    - The grader sets its own score to 1000 around `Popen` and restores it: a
      child that changed its user cannot write its own `/proc/self` files
    - With `CAP_SYS_RESOURCE` (`D51`), the write also sets the floor
      `oom_score_adj_min`, which the run inherits; without it, the run could
      lower its own score back to 0 after `exec` and make `pytest` the victim
      again (review pass 3; `Test_run_submission.test11` fails without the
      capability)
    - If the restore fails, the run is killed and reaped before the error
      propagates
  - `write_reward()` gives 0 with `grader_error` = 1 when the JUnit file is missing
    or unreadable, and gives 1 only when every group `T1` to `T6` has a test
  - `copy_artifacts --max_bytes` lets `test.sh` apply one total cap of 50 MB to
    `solution/` and `output/` together, as `D39` and `02.4` state
  - `copy_artifacts()` also stops at 10,000 entries per copy (files, dirs, links,
    and special files), so the work of the grader is bounded for any tree: empty
    files and dirs cost no bytes
    - It lists a dir only up to the cap, and reports `too_large` and the entries
      seen, `n_entries`
    - An entry whose path the system rejects, e.g., one longer than `PATH_MAX` once
      copied, or a link in place of a file, is dropped instead of raising, so a
      deep tree cannot turn the copy into a `grader_error`
  - A run whose output exceeds 50 MB or 10,000 entries fails:
    `RunOutcome.output_too_large` is true and `is_success()` false, so the partial
    copy, which depends on the walk order, is never compared
    - Exception: a dir dropped for its path is not walked, so what lies below it
      is neither copied nor counted; no grading uses it, and the copy stays
      bounded (review pass 4); the instruction states the caps without this
      exception, which only a submission that hides files can reach
  - `test.sh` writes reward 0 with `grader_error` when any step fails before the
    reward, and checks that the verifier has no network route
- **Why**: the review of `M2` found 2 ways a submission could end a trial with
  `RewardFileNotFoundError` or `VerifierTimeoutError` instead of reward 0: a FIFO
  or a link in place of a log file, and many processes that fill the memory until
  the kernel kills `pytest`
  - Such a trial could count as an infrastructure failure and leave the
    denominator, against `D12`
- **Interfaces**: the frozen modules gain only optional parameters and fields
  (`D48`): `copy_artifacts(max_entries=)`, `CopyReport.n_entries`, and
  `RunOutcome.output_too_large`, which `is_success()` now checks; the command line
  gains the optional `--max_bytes` and `--max_entries`, and `reward.json` the
  optional key `grader_error`
- **Open**, for `PR_E2`/`PR_E3`:
  - Disk or inode exhaustion: `runner` can write in its work dir, `/tmp`, and
    `/var/tmp` until the disk of the Docker VM is full; only each file is capped,
    at 100 MB, and then `test.sh` cannot write the reward
  - Write volume: a run that creates files for its whole 120 seconds makes the
    grader delete them afterwards, which adds time to the verifier
    - Measured on 2026-12-04 in the verifier, 82,000 and 127,000 empty files per
      second created by one process; in a plain container with the limits of the
      verifier, 105,000 to 143,000 per second created and 156,000 to 248,000 per
      second deleted (`experiments/pilot_m2/evidence/fts01a.r4.write_volume.txt`)
    - One 120-second run could so create about 10 to 15 million files, 16% to 25%
      of the free inodes of the Docker VM, and the 2 runs of `FTS-01A` could take
      about 320 to 440 of the 600 seconds of the verifier: an estimate from runs
      of at most 300,000 files
  - Harbor copies every file of the artifacts to the host and into the verifier
    with no entry cap: the 12,000 files of `many_files_output` added about 1
    second to the transfer and 4 seconds to the verifier; only the copy of
    `test.sh` stops at 10,000 entries
  - A candidate fix for the 2 first: give `runner` only a size- and inode-limited
    `tmpfs` to write in; the third needs a storage limit on the agent container
  - With the next change of the grader: when the restore of the OOM score fails,
    reap the orphans of the run too, as the normal path does; today the next run
    reaps them (review pass 4)
- **Alternatives**: rely on the job config to retry verifier errors; a submission
  that causes them on purpose would cause them at every retry
- **Status**: accepted on 2026-12-04; amended on 2026-12-04 after review pass 3
