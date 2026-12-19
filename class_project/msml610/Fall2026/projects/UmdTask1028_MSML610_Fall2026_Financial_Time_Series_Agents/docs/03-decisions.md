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
- **Status**: accepted on 2026-12-03; clarified by `D68` on 2026-12-11 for the
  release of the semester pilot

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
- **Status**: accepted by the coordinator on 2026-12-04; changed by the user on
  2026-12-04: the expected outputs get their SHA-256 and row counts in a private
  verification manifest, `data/verification_manifest.json`, apart from the data
  manifest of the inputs
  - `fin_ts_agents_make_expected.py` writes it with the expected outputs, and
    `--check` compares the files on disk with it
  - `data/manifest.json`, its schema, and `data_version` do not change (`D48`)
  - The tests and the tree hash above stay as further checks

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
- **Closed in round 5** (2026-12-05); the round-4 text of these items is in Git
  history, and the r4 evidence stays as the record of the earlier code
  - Disk, inode, and write-volume exhaustion in the verifier: `runner` can write
    only in 4 `tmpfs` mounts, each capped in bytes and entries: `/scratch` 256 MB
    and 20,000 entries for the work dirs (`FTS_SCRATCH_DIR`), `/tmp` 64 MB and
    4,096, `/var/tmp` 16 MB and 1,024, `/dev/shm` 64 MB and 1,024
    - The 400 MB count against the 2,048 MB of the verifier; the first 3 mounts
      are `exec`, as `/tmp` of the agent container is, so a submission runs as it
      ran there
    - `test.sh` checks every mount before a run and fails closed with
      `grader_error`; it also locks `/logs`, `/dev/mqueue`, and `/run/lock`
    - The grader empties the work dir and removes the files of `runner` from the
      3 temp dirs after each run, never following a link
  - Orphans after a failed restore of the OOM score: the grader now kills and
    reaps them at once
  - The artifacts of the agent container: `/app/solution` and `/app/output` are
    `tmpfs` volumes of 64 MB and 16,384 entries each, above the caps of 50 MB and
    10,000 of the grader, so both caps of the grader stay tested end to end
  - Attacks `fill_storage`, `many_inodes`, `leftover`, `write_outside`, and
    `artifact_flood` hit the caps with reward 0 and no `grader_error` in dev runs
  - Harbor runs with a clean environment (`env -i` and an allowlist), so no host
    token or endpoint reaches it
  - Sparse files: a `tmpfs` caps the allocated bytes, but `docker cp` copies the
    holes of a sparse file as data; 4 sparse files of 256 MiB with 4 KB allocated
    became 1.03 GiB on the host, and Harbor stages a second copy before the
    upload
    - Closed by `harbor/fin_ts_agents_run_capped.py`: it runs one Harbor job with
      its jobs dir on its own sparse disk image, 4 GiB by default, after checking
      that the host and the Docker VM have at least 20 GiB free; it copies the job
      back, detaches and deletes the image, also on an error or a signal
    - Proof (`toy.r5.sparse_capped*`): with a 512 MiB image, Harbor crashed on the
      full disk and the image file stayed at 539 MB; with 4 GiB, the trial was
      graded with reward 0; the host peak is at most about twice the image
    - The launcher writes `<JOB>.capped.json`; a non-zero exit, an interrupt, a
      failed or missing artifact manifest, a missing `result.json`, or a null
      `finished_at` gives the label `infra_or_agent_review`, which a person then
      settles under [`D57`](#d57-a-grader_error-is-an-infrastructure-failure-only-with-evidence); the code never decides
    - Rules: every job with an agent runs through the launcher, with 1 trial per
      job, since the label is per job; the record keeps the Harbor arguments as
      given, so it goes into evidence only without host paths
    - `hdiutil` prints deprecation warnings on this macOS but works as a normal
      user; a later macOS may need `diskutil image`
- **Open**
  - `ulimits: fsize` is not set on the agent container: it would cap each file but
    no total (2 x 16,384 files), and it could break the installs of the agents
  - The root file system of the agent container has no cap, so an agent can fill
    the disk of the Docker VM; the check before each trial detects it but does not
    prevent it
  - The pilot launcher `harbor/pilot/run_harbor_local_probe.py` keeps the caller's
    environment; no experiment job uses it
- **Alternatives**: rely on the job config to retry verifier errors; a submission
  that causes them on purpose would cause them at every retry
- **Status**: accepted on 2026-12-04; amended on 2026-12-04 after review pass 3, and
  on 2026-12-05 after round 5

### `D54` (A dedicated Ollama server serves the local model)

- **Decision**: serve `qwen3:8b` from a project Ollama server on `127.0.0.1:11435`,
  started with `ollama serve` of the installed Ollama 0.40.16, apart from the
  Ollama app on port 11434
  - Settings: `OLLAMA_NO_CLOUD=1`, `OLLAMA_CONTEXT_LENGTH=8192`,
    `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=30m`,
    `OLLAMA_NOPRUNE=1`, and an empty environment otherwise; the log shows "Ollama
    cloud disabled: true"
  - The agent containers reach it at `http://host.docker.internal:11435`
    (pilot `P5` passed); the verifier has no network
  - The model, its digests, its quantization `Q4_K_M`, and the checks are in
    `experiments/cohort/local_model.json`
- **Why**:
  - The app server runs with the settings of the user's app, e.g., its context
    length and cloud access; changing them would change the user's own setup
  - The project needs a fixed context window, one request at a time, and no cloud
    inference, recorded per [`R15`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r15-exact-configuration-record)
  - `OLLAMA_NOPRUNE` keeps the project server from pruning blobs of the app server,
    which shares `~/.ollama/models`
- **Measured** on 2026-12-04: tool calls work through the native and the
  OpenAI-compatible APIs; about 15 tokens per second generated; 110 to 175 prompt
  tokens per second on short prompts; 6.2 GB loaded with the 8,192-token context;
  the free memory of the Mac fell from 28% to 11%
- **Open**: `qwen3:8b` thinks by default: a one-line arithmetic question took 61
  seconds and 742 tokens with thinking, and under 1 second without; `A5` and `A6`
  must use the same setting, which the feasibility tests of `PR_G2` record
- **Alternatives**: the app server with its settings changed; Ollama in a container,
  which has no GPU (`D27`)
- **Status**: accepted on 2026-12-04, after the user approved the download of
  `qwen3:8b`; it changes the port of `D27`

### `D55` (The instruction states the numerical tolerances)

- **Decision**: each agent-facing instruction states the exact tolerances of the
  grader: `rtol`, `atol`, the values they apply to, and how empty fields compare;
  the expected outputs stay hidden
  - A test of each case fails when the stated numbers differ from its
    `tolerances.json`
- **Why**: [`R4`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r4-output-contract) asks the contract to name the tolerance, and the frozen
  `contract.json` schema (`D48`) has no field for it
- **Status**: decided by the user on 2026-12-04; `FTS-01A` done in round 5

### `D56` (The temporal tag marks only tests of temporal integrity)

- **Decision**: a test gets the tag `temporal` only if it measures chronology, date
  alignment, or temporal integrity, e.g., the perturbation and prefix checks of
  `D29`; no tag is added only to count toward [`R28`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r28-temporal-error-rate)
- **Applied** to `FTS-01A`: none of its tests qualifies, so it has no `temporal`
  test, and its forward-returns negative does not count toward `R28`
  - `T6` checks that the first return is empty; it catches forward returns only as
    a side effect, and it equally catches the non-temporal "first row 0" negative
- **Open**: a `D29` perturbation test for `FTS-01A` would measure temporal
  integrity; it would add a test that `02.1` does not define, so it waits for the
  user
- **Status**: decided by the user on 2026-12-04

### `D57` (A `grader_error` is an infrastructure failure only with evidence)

- **Decision**: an attempt with reward 0 and `grader_error` = 1 is labeled
  `agent_failure`, and stays in the denominator, unless evidence shows an
  infrastructure cause; it is then relabeled `infra_failure`, and the agreed retry
  policy of [`D12`](#d12-retries-and-the-denominator) applies
  - Evidence: a regrade of the same stored artifacts in a fresh verifier ends
    without `grader_error`, or the Oracle fails the same way on the same machine,
    or the `GRADER_ERROR:` reason names a step that no file of the submission can
    affect
  - Each relabel is logged as a decision, as for agent timeouts ([`R22`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r22-failure-attribution))
- **Why**: some paths of `D53` stay open, so a submission may still cause a
  `grader_error`; excluding such attempts automatically could reward a failure
- **Replaces** the provisional row of `02.7` that labeled every `grader_error` as an
  infrastructure failure and retried it
- **Status**: decided by the user on 2026-12-04

### `D58` (All the runs of one grade share a time budget)

- **Decision**: all the runs of `solve.py` in one grade never exceed a wall-clock
  budget of 360 seconds, including their copies and cleanup
  - A run gets the time left in the budget, at most the per-run timeout of 120
    seconds, and is not started with less than 1 second left; a run not started
    fails like a timed-out run
  - A verifier that runs `solve.py` more than 3 times enforces the budget in code,
    and the instruction of its case states it; with at most 3 runs of at most 120
    seconds, the per-run timeout already keeps the budget
  - The env var `FTS_RUN_BUDGET_S` can only lower the budget, so tests can check the
    mechanism; a value that is not a finite positive number is ignored
- **Why**: FTS-01B runs `solve.py` 11 times in one grade; at 120 seconds each, a slow
  submission would reach the 600-second verifier timeout and end the trial with no
  reward ([`D53`](#d53-every-trial-ends-with-a-reward-and-a-run-cannot-starve-the-grader)); with the budget, it gets reward 0 from a failed test
  - FTS-01A runs `solve.py` at most 3 times, so it already stays within the budget
  - FTS-04A, FTS-04B, and FTS-06A will also run it many times
- **How**: `fin_ts_agents_grading.py` holds it since 2026-12-05, when FTS-02A
  became the second case to need it: `RunBudget(timeout_s=, budget_s=).run()`,
  `get_run_budget_s()`, and the constants `RUN_TIMEOUT_S`, `MAX_RUN_BUDGET_S`,
  `MIN_RUN_S`, `RUN_BUDGET_ENV`
  - An addition to the frozen interfaces of [`D48`](#d48-the-shared-interfaces-are-frozen-after-m1): no existing function
    changes, and FTS-01A does not use it
  - A run counts its time even when `run_submission()` raises; a run not started
    reports `Not run: the runs of solve.py used the time budget of <N> seconds`
  - FTS-01B and FTS-02A replace their own copies with it in their next fix
- **Status**: adopted by the coordinator on 2026-12-05; confirmed as written by the
  user on 2026-12-11, before the protocol freeze of `D67`

### `D59` (A failed run in `T6` is an execution error)

- **Decision**: a `T6` test still fails, and never skips, when a run of `solve.py`
  fails; the collector then labels the attempt `execution_error`, not the tag of
  that test
  - Every verifier reports a failed run with a message that starts with
    `solve.py failed:`; FTS-01A, FTS-02A, and, after its review fix of
    2026-12-05, FTS-01B do
  - A `T6` test that needs a usable output first checks it: the file exists with
    the exact contract columns, each date it compares has exactly one row, and
    each value it compares is empty or a finite number; otherwise it fails with a
    message that starts with `output unusable:`; `T1` to `T3` already label such
    an output
    - A perturbation or prefix test also needs ISO dates and compared dates that
      strictly increase up to the cut, so that a format or sort error does not
      fire the `temporal` tag
    - A sensitivity test also needs an output that changes when a close changes;
      a constant or coarsely rounded output is unusable there, not a temporal
      error
  - Harbor stores each failure message in `junit.xml` after `AssertionError: `, so
    the collector of `PR_E1` drops that prefix first; it then gives the tag of a
    failed `T6` test only when the message starts with neither
    `solve.py failed:` nor `output unusable:`
- **Why**: a crash or a missing output says nothing about the chronology,
  conventions, or data quality
  of a solution; labeling it with every `T6` tag would inflate those error rates
  ([`R27`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r27-failure-categories))
  - A skip would be unsafe: a submission that crashes only on a perturbed input
    could then pass every test
- **Changes** no reward, only the failure labels
- **Clarification for FTS-01A**: decided by the user on 2026-12-11, before the
  formal trials, for `test_t6_first_row_empty_and_kept`
  - If `returns.csv` is readable and structurally usable, a missing first
    session, or a number as its return, is a financial error; a first session
    present with an empty return passes the test
  - A missing, unreadable, empty, or malformed `returns.csv` fails with
    `output unusable:`: other columns than the contract, a row of the wrong
    field count, a date that is not `YYYY-MM-DD`, several rows of the first
    session, or a return of the first session that is neither empty nor a
    finite number, e.g., text or `NaN`
  - The test finds the first session by its date; `T2` checks the row order
  - The rewards, the tolerances, and the expected outputs do not change
- **Status**: adopted by the coordinator on 2026-12-05; confirmed as written by the
  user on 2026-12-11, including its FTS-01A clarification, before the protocol
  freeze of `D67`

### `D60` (FTS-01B has more tests than `02.1` lists)

- **Decision**: keep 3 additions of the FTS-01B case
  - A fourth negative, `first_cumulative_empty`: an empty cumulative return in the
    first row, the natural result of a running product from an undefined first
    return
  - 7 `T6` tests tagged `temporal` on the hidden input: future perturbation after
    20%, 50%, and 80% of the sessions, the same 3 prefixes, and the sensitivity of
    the next return to a change of the close at the middle cut
  - More changes in the hidden variant: 317 sessions instead of 250, another start
    price, start date, and volatility
- **Why**: computing returns before sorting pairs a session with a later one, which
  is look-ahead on the descending hidden input; these tests measure chronology, so
  the tag follows [`D56`](#d56-the-temporal-tag-marks-only-tests-of-temporal-integrity)
  - `input_order` writes the rows in input order, which is descending on the
    hidden input, so it fails the 6 perturbation and prefix tests as unusable;
    its counted categories do not change
  - The other 3 negatives pass the 7 temporal tests; with the precondition of
    [`D59`](#d59-a-failed-run-in-t6-is-an-execution-error), a missing or unusable output does not count either, so the tag
    fires only on chronology errors
- **Status**: accepted by the coordinator on 2026-12-05; the review of 2026-12-05
  found that a missing output passed or failed these tests for reasons unrelated to
  chronology, which the precondition of `D59` fixes

### `D61` (Contracts keep the column order of the spec)

- **Decision**: `write_json()` of `fin_ts_agents_types.py` gains the keyword
  `sort_keys`, `True` by default; `write_contract_and_tolerances()` and the task
  builder write `contract.json` and `tolerances.json` with `sort_keys=False`
  - A change of a frozen interface ([`D48`](#d48-the-shared-interfaces-are-frozen-after-m1)): the old calls keep their behavior,
    but the bytes of `contract.json` and `tolerances.json` change for every case,
    so `tasks/tree_hash.json` changes at the next rebuild
  - `Test_write_contract_and_tolerances.test2` and `Test_write_json` check it
- **Why**: with sorted keys, the contract of FTS-01B listed `cumulative_return`,
  `date`, `simple_return`, against the order of its output file; the format
  checker of the agent would then reject a correct header; FTS-01A was unaffected
  only because its 2 columns are in alphabetical order
- **Status**: done by the coordinator on 2026-12-05, found while building FTS-01B

### `D62` (FTS-02A has more tests than `02.1` lists)

- **Decision**: keep the additions of the FTS-02A case
  - A fourth negative, `interpolated`: it fills a missing session by linear
    interpolation, which uses the next close after the gap
  - 9 `T6` tests tagged `temporal` on the hidden input: future perturbation after
    an early, a middle, and a late cut and after the first session of the longest
    gap; prefixes at the first 3 cuts and at the priced session just before the
    longest gap; the sensitivity of the next return to the close at the middle
    cut; with the 2 graded runs, 11 runs of `solve.py` in one grade
    - The 3 main cuts are sessions whose next session has a close and is the next
      weekday, so that a calendar error does not fire the tag
  - A second `data_quality` test: no holiday or other non-session in either output,
    and exactly one row per session in `returns.csv`
  - The `financial` test also checks the first session and the missing sessions,
    and the converse: every defined return is a number, so treating a holiday as
    a gap gets this tag; the `weekday_calendar` negative now counts it too
  - More changes in the hidden variant: 300 sessions, the first session missing,
    the isolated gap right after a holiday, 4 consecutive missing sessions, another
    start price and volatility
  - The synthetic holidays are checked against the US federal holidays, so that no
    real holiday is a missing session
- **Why**: interpolation, which [`D36`](#d36-returns-stay-undefined-across-missing-sessions) bans, is look-ahead: the value at a
  missing session depends on a later close; only the `interpolated` negative fails
  a temporal test on its merits, and the precondition of [`D59`](#d59-a-failed-run-in-t6-is-an-execution-error) keeps the
  `weekday_calendar` negative out of the tag on the hidden input
- **Status**: accepted by the coordinator on 2026-12-05; amended the same day after
  the read-only review (accept with fixes), whose fixes are in

### `D63` (The compounding check of FTS-01B compares growth factors)

- **Decision**: the `financial` test of FTS-01B that checks the compounding
  compares the growth factor `a = 1 + R_t` with `e = (1 + R_{t-1}) * (1 + r_t)`,
  where `R_0 = 0`, with the tolerance of `cumulative_return` (`rtol = 1e-9`,
  `atol = 1e-12`), relative to `e`; the instruction states this
- **Why**: a real defect of the case, found by the review of 2026-12-05; the old
  check compared `R_t` with `(1 + R_{t-1}) * (1 + r_t) - 1`, which near `R_t = 0`
  falls to `atol`, so a correct solution that writes the 12 significant digits
  the instruction allows had a worst-case margin of about 5, against 100 for
  [`D31`](#d31-tolerances-come-from-measured-gaps); a precision limit was then labeled a convention error
  - Measured with a 12-digit solution: the smallest margin is now 20,320 visible
    and 962 hidden, and the worst-case bound 414 and 348
- **Changes** no tolerance value and no expected output, only the compared quantity;
  no agent had run the case
- **Status**: done by Agent A and accepted by the coordinator on 2026-12-05

### `D64` (Goose and Aider reach `qwen3:8b` with the same settings)

- **Decision**: `A5` and `A6` (`harbor/cohort/A5.json`, `A6.json`) send the same
  model settings: thinking off with `reasoning_effort: "none"` on
  `/v1/chat/completions`, no sampling parameter (the model defaults, temperature
  0.6, top_p 0.95, top_k 20), no `num_ctx` (the 8,192 tokens of the server), and
  no maximum of output tokens
  - `A5` Goose v1.61.1, pinned with the agent kwarg `version` and
    `GOOSE_VERSION`: Harbor's adapter picks Goose's `openai` provider when given
    a base URL, which cannot turn thinking off, so `GOOSE_PROVIDER=ollama` with
    `GOOSE_THINKING_EFFORT=off` overrides it; telemetry off
  - `A6` Aider: the adapter installs the latest release, so the version cannot be
    pinned; 0.86.2 is recorded per trial; the model is `openai/qwen3:8b` on
    `/v1`, not `ollama_chat/`, because Aider sets its own `num_ctx` for Ollama;
    a model-settings override (`use_temperature: false`) stops Aider from sending
    temperature 0; analytics and update checks off
  - Both carry a dummy key, since both clients refuse to start without one
  - Every model call goes through a record-only proxy on `127.0.0.1:11436`
    (`harbor/fin_ts_agents_llm_proxy.py`) that allows only the inference paths
    and the model `qwen3:8b`, and logs the controls and the token counts, never
    the message text
  - Every agent job runs through `harbor/fin_ts_agents_run_cohort.py`, which
    starts the proxy, runs `fin_ts_agents_run_capped.py` with 1 trial, samples
    the memory, checks the agent env, and writes the gates of the job
- **Why**: [`R16`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r16-controlled-comparisons) asks the 2 configurations to differ only in the framework; with thinking
  on, one answer took 61 seconds and 742 tokens of the 8,192 (`D54`)
  - Measured on 2026-12-05: every request of both tools carried
    `reasoning_effort: "none"`, returned no thinking text, and sent no sampling
    parameter; Goose's own token counts equal the proxy's sums
- **Known limits**
  - The agent container has public network, for the installs: Goose downloaded
    the public models.dev catalog, and Aider may fetch LiteLLM's metadata; no key
    exists, so no call can be charged, and the token cross-check shows that the
    model calls went through the proxy
  - A new Aider release during the main runs would change `A6`: the runner of
    `PR_E2` compares the recorded version of each trial with the configuration
    and labels a mismatch
  - The Mac slept during one smoke verifier; the main runs need it kept awake
- **Status**: adopted by the coordinator on 2026-12-05; the user confirms the
  Aider settings override and the unpinned Aider version before the protocol
  freeze

### `D65` (Aider is closed: agent-side execution not demonstrated)

- **Decision**: close the qualification of Aider with the status "agent-side
  execution not demonstrated"
  - `A6` (job `qual.A6`) and `A6b` (job `qual.A6b`: `A6` plus
    `AIDER_FILE=/app/solution/compute.py`) stay as feasibility results in
    `experiments/qualification/`
  - Neither enters the denominator of
    [`R21`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/01-prd.md#r21-denominator-and-retry-policy)
    for the formal financial trials
  - The formal trials wait until the comparison settings are frozen
- **Why**: on the nonfinancial task `qual_exec`, no Aider run executed Python in
  the agent phase
  - `qual.A6`: the only model reply asked to add `compute.py` to the chat; no
    script and no run
  - `qual.A6b`: the agent wrote `compute.py`, but no reply proposed a shell command,
    no Python ran, and no `result.json` exists
  - The cause stays unknown: no trace shows whether Aider with `--yes` runs a
    proposed shell command
- **Status**: decided by the user on 2026-12-11

### `D66` (OpenCode is closed; the pilot uses Goose only)

- **Decision**: close the qualification of OpenCode
  - `A7` (OpenCode 1.19.6 on the local `qwen3:8b`, job `qual.A7`): not qualified;
    the result stays as observed in `experiments/qualification/results_A7.json`
  - `A7b` (`A7` without the 2,048-token output limit): configuration checked, no
    trial run; OpenCode 1.19.6 needs an output limit whenever the 8,192-token
    context is set
  - Neither enters the denominator of the formal financial trials
  - The 3-case pilot runs Goose `A5` only
- **Status**: decided by the user on 2026-12-11

### `D67` (The protocol of the 3-case Goose pilot is frozen)

- **Decision**: freeze `experiments/pilot_goose/protocol_2026-12-11.json` before the
  first formal trial
  - The tasks FTS-01A, FTS-01B, and FTS-02A, with the task hashes that `r6`
    validated, and the grader revision `59ff5a0`
  - Goose `A5` (`harbor/cohort/A5.json`) on the local `qwen3:8b` of `D54`, with an
    8,192-token context, thinking off (`D64`), and an agent limit of 600 seconds
  - 1 formal attempt per task, in a fresh agent session, run one after the other
    through the capped launcher of `D53`, which checks the free space before each
    trial; no retry, so a trial that infrastructure stops from scoring is reported
    as unscored
  - The scoring and failure rules stay those of `D11`, `D53`, `D57`, `D58`, and
    `D59`
  - FTS-01A was used during development; the exploratory runs in
    `experiments/cohort/` and the qualification runs in `experiments/qualification/`
    stay apart from the pilot
- **Before it**: the user confirmed `D58` and `D59` on 2026-12-11
- **Status**: decided by the user on 2026-12-11

### `D68` (The project history is released; `D35` is clarified)

- **Decision**: push the full local history of the project branch to the existing
  public course branch of the fork, so that the professor and the TA can inspect
  the commits
  - This clarifies `D35`: for this release, the end of the revised semester pilot
    replaces its condition, the end of the main experiments and the repetitions
- **The revised 3-case semester pilot is complete**: 3 formal Goose `A5` trials on
  FTS-01A, FTS-01B, and FTS-02A under the frozen protocol of `D67`, with 1 of 3
  passed; a regrade that reproduced every reward and failed test; and a rebuild
  that reproduced the 3 task hashes
- **Not run**: the original 12-case matrix of the PRD and its repetitions (`PR_X1`,
  `PR_X2`)
- **Consequence**: the released cases, their grading material, and the designs of
  the other 9 cases are public material for future research; they no longer count
  as hidden from agents
- **Status**: decided by the user on 2026-12-11

### `D69` (Follow-up Step 1: framework eligibility and the 6-task scope)

- **Decision**: the follow-up study stays apart from the pilot of `D67` and `D68`;
  it fixes the eligibility of each framework and the 6 tasks before any follow-up
  financial trial
  - The checklist was recorded before any new check in
    `experiments/followup_eligibility/plan.json`, and the results are in
    `results.json` in the same dir
    - `C1`: every model request of the agent phase goes to the local `qwen3:8b`
      through the record-only proxy
    - `C2`: the agent reads `/app/input` and writes in `/app/solution` or `/app/output`
    - `C3`: the model can make Python run in the agent container during the agent
      phase, with no wrapper, `--auto-test`, or `--test-cmd`; a Python run by the
      verifier never counts
    - `C4`: during the agent phase, the agent cannot reach the public project
      answers, by a mechanism that acts at runtime, apart from the setup installs

| Framework           | `C1`                                          | `C2`                       | `C3`                           | `C4`               | Verdict                    |
| :------------------ | :-------------------------------------------- | :------------------------- | :----------------------------- | :----------------- | :------------------------- |
| Goose `A5` v1.61.1  | demonstrated (`D64`, pilot logs)              | demonstrated (pilot)       | demonstrated (`fts01a.g2.A5`)  | unresolved         | eligible once `C4` closes  |
| Aider `A6b` 0.86.2  | demonstrated (`qual.A6b`)                     | demonstrated (`qual.A6b`, `diag.A6b_shell`) | blocked (`diag.A6b_shell`) | unresolved, moot | `A6b` not eligible under the tested launcher |
| OpenCode `A7` 1.19.6 | demonstrated (`qual.A7`); `104.16.1.34:443` unattributed | demonstrated (`qual.A7`) | demonstrated (`qual.A7`) | unresolved | eligible once `C4` closes |

- **Aider `C3`**: `diag.A6b_shell` is a scripted diagnostic, not an agent trial;
  it is outside every research metric, rate, and denominator: `A6b` unchanged,
  with a stub in place of the model that proposed a `bash` block with a Python
  command
  - Harbor's one-message `aider --yes`, in the whole edit format, wrote the block into
    `solution/compute.py`
  - No "Run shell command?" prompt appeared, and the command did not run
  - Only Aider's own lint ran Python
  - The conclusion holds only for `A6b` under this launcher: Harbor 0.27.0, Aider
    0.86.2, the whole edit format, `--yes`, one message
  - Untested: another edit format or launcher, which would be a new configuration
- **`C4` for all**: the agent phase keeps the public network (`D34`)
  - Harbor's allowlist still cannot run here: on 2026-12-13 the Docker Desktop
    kernel 6.12.76-linuxkit still lacks `CONFIG_NFT_FIB_INET` (`D51`)
  - New unpublished instances keep the hidden answers off the web
  - The public reference code of FTS-01A, FTS-01B, and FTS-02A stays reachable
- **Differences between the frameworks**, recorded per trial:
  - OpenCode sends `max_tokens` 2048, which OpenCode 1.19.6 needs
    (`A7b_check.json`), so its input budget is 6,144 tokens
  - Goose and Aider send no output limit
  - Aider is unpinned
  - The tool sets differ

| Task      | Status                              | Financial skill                         | Required output                                             | Convention to freeze                                                                   | Wrong solution to reject             |
| :-------- | :---------------------------------- | :-------------------------------------- | :---------------------------------------------------------- | :------------------------------------------------------------------------------------- | :----------------------------------- |
| `FTS-01A` | existing, frozen grader `59ff5a0`   | single-session simple returns           | `returns.csv`                                               | `r_t = P_t / P_{t-1} - 1`, fractions, empty first row                                  | first row 0                          |
| `FTS-01B` | existing, frozen                    | compounded returns of unsorted data     | `returns.csv`                                               | sort first; `R_t = P_t / P_0 - 1`; `R_0 = 0`                                           | `cumsum` of returns                  |
| `FTS-02A` | existing, frozen                    | missing sessions, no return over a gap  | `missing_sessions.csv`, `returns.csv`                       | given calendar; empty return after a gap; no fill                                      | forward-filled prices                |
| `FTS-03A` | proposed, as in `02.1`              | annualized rolling volatility           | `volatility.csv` (`date`, `rolling_vol`)                    | simple returns; sample std, divisor `w - 1`; `sqrt(252)`; empty until `w` returns      | population std, divisor `w`          |
| `FTS-04A` | proposed, as in `02.1`              | leakage-free features                   | `features.csv` (`date`, `ret_lag_<k>`, `ret_ma_<w>`, `target`) | prediction at the close of `t-1`: features use data up to `t-1`; `target = r_t`     | a moving average that includes `r_t` |
| `FTS-05A` | proposed, mismatch                  | chronological forecast evaluation       | `predictions.csv`, `metrics.json`                           | sort, then `floor` split; scaler and ridge on train rows; scaler divisor and ridge objective unstated | a shuffled random split |

- **Mismatches with `02.1`**:
  - `FTS-05A` has no simple baseline, and its data are generic trending features,
    not returns
  - `FTS-04A` states "data before date `t`", not a prediction time; the instruction
    must say the close of `t-1` without changing the meaning
  - `FTS-03A`: the population std is about 2.5% too low for `w = 20`, not 2.6%
- **Fresh instances**:
  - The designs of all 12 cases and the 3 built cases are public (`D68`)
  - A new 128-bit master seed from `secrets` drives the frozen generators and
    references
    - It replaces the public `20261203`, through a seed option and a data dir option
    - The graders do not change
  - The seeds, the inputs, the expected outputs, and any revealing note stay outside
    the repo in `~/.local/share/fin_ts_agents/followup_private/`
    - The bundles are built into the ignored `tasks/`
    - The follow-up protocol lists only file and bundle SHA-256 values before the
      first trial
  - Each task is validated before any trial:
    - The generator check reproduces the hashes
    - The reference passes every test, and every negative fails a test
    - Harbor's oracle gets reward 1
    - A rebuild reproduces the bundle hash
  - One bundle per task serves every eligible framework: the runner checks its hash
    before each trial
- **Feasible trials**: 12, Goose and OpenCode on 6 tasks, once `C4` closes for both;
  none until then under the checklist as written
- **Open, for the user**: the mechanism of `C4`, and a baseline for `FTS-05A`
- **Status**: proposed by the coordinator on 2026-12-13; the exclusion of Aider
  follows from the evidence

### `D70` (Follow-up Step 2: runtime isolation, the private seed, and FTS-03A)

- **`C4` by prevention**: demonstrated for `A5i` (Goose v1.61.1) and `A7i`
  (OpenCode 1.19.6), each in the environment of
  `experiments/followup_isolation/task/net_check/`
  - The acceptance criteria `K0` to `K4` were recorded before any test in
    `experiments/followup_isolation/plan.json`; the results are in `results.json`
    in the same dir
  - Installation is separate from the agent phase: the local image
    `fin_ts_agents_agents:0.1.0` holds the pinned Goose and OpenCode, and
    `skip_install=true` keeps Harbor from installing at run time
  - The agent container sits only on an `internal` Docker network; a relay
    sidecar answers as `host.docker.internal` and forwards only port 11436 to the
    host proxy, so the base URL of the configs is unchanged
  - Evidence of each framework, through the real Harbor launch path, from the
    agent's own shell tool during the agent phase: the proxy answers 200, and
    `https://example.com/` and `http://1.1.1.1/` fail with no HTTP status;
    `docker inspect` and the route table show one internal network, no default
    route, and only the `solution` and `output` volumes mounted
  - A control from Docker's default bridge reached both public URLs (`K0`)
  - Scripted diagnostics, not agent trials: outside every research metric, rate,
    and denominator
  - Time: about 7 minutes of the 4-hour box, from 22:39:32Z to 22:46:18Z
  - Scope: `C4` carries to a financial bundle only if its environment Dockerfile
    and compose file match `net_check`, apart from the copied app files, the
    image IDs match those of `results.json`, and the config is `A5i` or `A7i`
    unchanged; check it before the first follow-up trial
  - The connection `104.16.1.34:443` seen under `qual.A7` stays unknown; under
    isolation the agent container has no route to it
  - Monitoring is not needed for these configurations; any use of it stays a
    protocol amendment that needs a separate decision before a financial trial
- **Private seed**: the follow-up data come from a private master seed, opt-in by
  `--master_seed_file` of `fin_ts_agents_generate_data.py`
  - The seed file, the generated inputs, the expected outputs, the bundles, and
    the job dirs stay in a private dir outside the repo until the follow-up trials
    end; the generator refuses to write data of a non-default seed inside the
    project dir
  - The manifest records the seed, and `--check` of a dir needs the same seed
  - The default runs of the generator and of the task builder cover only
    `PILOT_CASE_IDS` (`FTS-01A`, `FTS-01B`, `FTS-02A`); a follow-up case is
    built only with `--case_id`, so the published `data/` and `tasks/` keep
    their files and hashes
- **FTS-03A**: implemented in `cases/fts_03a/` as in `02.1`, with these choices
  - Simple returns `r_t = P_t / P_{t-1} - 1` on the rows sorted by date; the
    trailing window of the session `t` holds `r_{t-w+1}, ..., r_t`, counted in
    returns, not prices
  - `vol_t = sqrt(periods_per_year) * s_t`, with `s_t` the sample standard
    deviation of the window, divisor `w - 1`; the first defined row is the session
    `t = w`, counted from 0, and the rows before it are empty
  - Visible `w = 20`, hidden `w = 30`, `periods_per_year = 252` in both; one
    volatility regime change per variant; tolerance `rtol=1e-9`, `atol=1e-12`
  - Negatives: population standard deviation, `* 252`, `sqrt(365)`, a window of
    `w` prices, a centered window, and partial windows
  - The population value is `sqrt((w - 1) / w)` times the right one: 2.53% low
    for `w = 20`; the 2.6% of `02.1` is the same gap seen from the population
    value
  - Two hand-calculated examples check the reference and the independent check
  - Validation in `experiments/followup_fts03a/`: 75 grader self-tests pass on the
    public and on the private seed; in Harbor, the Oracle job gets reward 1 and
    the population standard deviation gets reward 0, failing only `T3` and `T5`,
    with every defined row off by `sqrt((w - 1) / w)`
  - Its task hash comes from the current builder and the pilot task environment:
    record it again once the bundle gets the follow-up environment
- **FTS-04A, decided for the next step**: the features of the row whose target is
  `r_t` use only information available by the close of the session `t - 1`
  - So `ret_lag_k(t) = r_{t-k}` for `k >= 1`, and `ret_ma_w(t)` averages
    `r_{t-w}, ..., r_{t-1}`
- **FTS-05A, decided before its implementation**
  - The data are synthetic chronological regression data: dated rows of features
    `x1` to `x5` that trend over time and a target `y`, not asset prices or
    returns
  - Conventions confirmed by the user on 2026-12-13, recorded before the case is
    built:
    - Scaler: compute the mean and the population standard deviation, divisor
      `n_train`, of each feature on the training rows only, then apply those
      same values to the held-out rows
    - Ridge: minimize `sum_i (y_i - b - x_i . beta)^2 + alpha * sum_j beta_j^2`
      over the training rows, the sum, not the mean, of the squared errors,
      with a fitted intercept `b` that is not penalized
    - Baseline: predict the mean of the training targets for every held-out row
    - Report the test-set MAE and MSE of both the ridge model and the baseline
    - A correct implementation earns credit whichever model has the lower error
- **Not done**: no follow-up financial trial, no change of the pilot graders or
  results, and no push
- **Status**: recorded by the coordinator on 2026-12-13

### `D71` (Follow-up Step 3: the isolated build, the final FTS-03A bundle, and FTS-04A)

- **Opt-in isolated build**: `harbor/fin_ts_agents_build_tasks.py --environment
  followup` writes the agent environment of `harbor/task_template_followup/`, a
  byte copy of the Dockerfile and the compose file of `net_check` (`D70`)
  - The default stays `pilot`: with no option, the builder writes the 3 pilot
    tasks with their published hashes, `fts-01a` `dd6ba16d`, `fts-01b`
    `46c384eb`, `fts-02a` `173a9fda`, and `tree_sha256` `f1b469ec`, checked by a
    rebuild into a scratch dir
  - The builder refuses `--environment followup` into `tasks/`, so a follow-up
    bundle exists only outside the repo
  - The `tree_hash.json` of a follow-up build also records the environment and
    the names and IDs of the agent and relay images; the pilot one keeps its keys
  - The builder tests check the template against `net_check`, and that a
    follow-up build differs from a pilot one only in the 2 environment files
- **Environment of the final bundles**: the bundles of FTS-03A and FTS-04A, and
  their wrong-solution copies, have the environment files of `net_check` byte for
  byte, its `task.toml` sections `[agent]`, `[verifier]`, and `[environment]`,
  and the image IDs of `D70`
  - During each Harbor job, `docker inspect` and a check inside the agent
    container showed one internal network, no default route, no public URL
    reachable, and only the `solution` and `output` volumes
  - So the `C4` evidence of `D70` applies to these bundles under `A5i` and `A7i`
- **FTS-03A final bundle**: built from the private data with the follow-up
  environment, task hash `2c9d77af0f1866d0ade3be7b6c23c486511b3ebfeb4f6d459059dd60c64bb920`
  - It replaces the pilot-environment hash `ef0a272c...` of `D70`; only the 2
    environment files differ
  - In Harbor, the Oracle job gets reward 1, 9/9 tests (job `343f268f`); the
    population standard deviation gets reward 0, 7/9, failing `T3` and `T5` by
    `sqrt((w - 1) / w)` (job `6a3422cb`), as predicted
- **FTS-04A**: implemented in `cases/fts_04a/` as in `02.1`, with the information
  rule of `D70` stated in `instruction.md`: the features for the target return
  `r_t` may use only information available by the close of the session `t - 1`
  - `r_t = P_t / P_{t-1} - 1` on the rows sorted by date; `ret_lag_k(t) =
    r_{t-k}`; `ret_ma_w(t)` averages `r_{t-w}, ..., r_{t-1}`; `target(t) = r_t`;
    a value that needs a return before `r_1` is empty, and every row is kept
  - The hidden variant keeps `lags = [1, 2, 5]` and `ma_windows = [5, 20]`,
    unlike the `[1, 3]` and `[10]` of `02.1`: the column names follow the
    parameters, and the contract of a `CaseSpec`, which the agent reads, has one
    column set per output file
    - The hidden variant changes the data instead: 340 sessions, another start
      date and start price, and a volatility of 0.35
    - Limit: the hidden variant does not test that the code reads other
      parameters; the frozen interface is not changed for it
  - `T6` is `temporal`, on the hidden variant (`D29`), with 7 tests
    - Future perturbation at 3 cut dates `t*`: the closes on and after `t*` are
      permuted, and the rows before `t*` and the features of the row `t*` must
      not change; the target of `t*` is `r_{t*}` itself and is not compared
    - The perturbation starts at `t*`, not after it as in `02.1`: with only the
      closes after `t*` changed, every row up to `t*` keeps its `r_t`, so a
      moving average that includes `r_t` would pass
    - Prefix invariance at the same cut dates
    - Sensitivity: a 5% change of the close of the middle cut date must change
      `ret_lag_1` of the next session
  - One `RunBudget` per grade for 9 runs of `solve.py`; the instruction states
    120 seconds per run and 360 in all (`D58`); the `D59` prefixes apply
  - Negatives: a moving average that includes `r_t`, the preselected wrong
    solution; `shift(-k)`; a centered window; the target of the next row
    - Each fails exactly `T3`, `T5`, and `T6`, and every failure counts
  - An independently calculated example checks the reference and the
    independent check; a cutoff test changes the closes from a session `c` on and
    finds every row before `c` and the features of the row `c` identical, text
    for text
  - 62 grader self-tests pass on the public and on the private seed
  - In Harbor, on the private data, bundle `ae6f54d3dfb15a8519c36a03c044c0c844d5872fde383404247f0d1e0bcb9338`:
    the Oracle job gets reward 1, 14/14 tests (job `9b2a299b`); the moving
    average that includes `r_t` gets reward 0, 9/14, failing `T3`, `T5`, and the
    3 future perturbations, each by `ret_ma_5` and `ret_ma_20` of the cut-date
    row (job `662c81a0`), as predicted
- **Evidence**: `experiments/followup_bundles/`, with the predictions recorded in
  `plan.json` before the jobs; the private material stays outside the repo
- **Not done**: no Goose or OpenCode trial, which waits for the protocol freeze;
  no change of the pilot graders or results; no push
- **Status**: recorded by the coordinator on 2026-12-13

### `D72` (Follow-up Step 4: FTS-05A)

- **FTS-05A**: implemented in `cases/fts_05a/` with the conventions of `D70`,
  stated in `instruction.md`, which describes the inputs as synthetic
  chronological regression data
  - Sort the rows by date; `n_train = floor(train_fraction * n)`; standardize
    with the mean and the population standard deviation of the training rows;
    fit ridge on the sum of squared errors plus `alpha * sum_j beta_j^2`, with an
    unpenalized fitted intercept; the baseline predicts the training-target mean
  - Report the held-out MAE and MSE of both models; credit does not depend on
    which model is better
  - Outputs, beyond `02.1`: `predictions.csv` has `y_pred_ridge` and
    `y_pred_baseline` in place of one `y_pred`, and `metrics.json` has
    `ridge_mae`, `ridge_mse`, `baseline_mae`, and `baseline_mse` in place of `mae`
    and `mse`, because the baseline of `D70` needs its own predictions and errors
  - Data: visible, 203 rows from 2022-01-03 in shuffled file order; hidden, 247
    rows from another random stream, in descending date order, with
    `train_fraction = 0.6` and the same `ridge_alpha = 1.0`; `x1`, `x2`, `x3`,
    and `x5` trend over time
  - Tolerance `rtol = 1e-7`, `atol = 1e-10` on every float, as in `02.1`; the
    largest gap between the reference and the independent check is `3.55e-15`
    on the private data and about `1.1e-14` on the public data, so every margin
    exceeds 100 (`D31`)
- **Recorded before the validation**, in
  `experiments/followup_fts05a/plan.json`: the expected split of each variant,
  the scoring tolerances, the `T6` tests, a hand-calculated example, and the
  expected failures of the preselected wrong solution, a random split after
  sorting
- **`T6`**: `temporal`, 5 tests, 5 runs of `solve.py` under one `RunBudget`; the
  instruction states 120 seconds per run and 360 in all (`D58`)
  - The split boundary, on the visible and the hidden input: the split keys of
    `metrics.json` and the dates of `predictions.csv`; predicted dates that are
    not dates of the input make the output unusable (`D59`)
  - Direct leakage check: every held-out target shifted by 1000 must leave every
    prediction of both models unchanged, while the error metrics may change; it
    tests whether information from the evaluation period influenced training
  - The features of the second half of the held-out rows changed to `3 x + 7`
    must leave the predictions of the other held-out rows unchanged
  - Sensitivity (`D29`): the target of the last training row raised by 10 must
    raise the baseline by `10 / n_train` on every row and change some ridge
    prediction
- **Grader tests**: 84 pass on the public and on the private seed
  - The hand example: 11 rows, `train_fraction = 0.75`, `alpha = 8`, orthogonal
    standardized training features; ridge predicts 4.25, 0.875, and 3.75
    (MAE 0.625, MSE 1.390625 / 3); the baseline predicts 3 (MAE 2, MSE 14 / 3)
  - The leakage check on the hand example and both variants: the reference and
    the independent check keep every prediction identical, text for text, and
    all 4 error metrics change; the random split changes every prediction
  - Negatives: a random split, the preselected wrong solution; a scaler on all
    the rows; `ceil`; a split before sorting; a baseline over all the rows; the
    mean of the squared errors as objective; the sample standard deviation
    - Each fails `T3` and `T5`; the first 5 also fail `T6`; every failure counts
    - Limit (`D31`): the sample standard deviation changes the ridge predictions
      by a median of about 64 times the tolerance on the public data, the least
      about 0.2, so below 100; its error metrics miss by 197 to 838 times the
      tolerance, and its margin test uses the metrics; the tolerance is not
      changed for it
  - Before the Harbor jobs, one self-test expectation was corrected, not a
    grading rule: for a hard-coded copy of the visible outputs, the held-out
    feature test is unusable, since the hidden runs predict no date before the
    change
- **Harbor**, on the private data, bundle
  `806e40f460d5a52f268e379cd1fd132242c6f603a44b05092486249c6816ed56`, built with
  `--environment followup` (`D71`): the Oracle job gets reward 1, 12/12 tests (job
  `38e13e28`); the random split gets reward 0, 6/12, failing `T3`, `T5`, both
  split tests, and both held-out tests, while the sensitivity test passes (job
  `104f6dfd`); its `metrics.json` has the right `n_train` and `n_test`, the wrong
  `train_end` and `test_start`, and 4 error metrics off by `6.4e4` to `4.5e6`
  times the tolerance; all as predicted
  - In both jobs, the agent container ran only on an internal network, with no
    default route and no public URL reachable
- **Evidence**: `experiments/followup_fts05a/`; the private material stays outside
  the repo
- **Not done**: no Goose or OpenCode trial, which waits for the protocol freeze;
  no change of the pilot graders or results; no commit of Step 4 before review;
  no push
- **Status**: recorded by the coordinator on 2026-12-13

### `D73` (Follow-up Step 5: the 6-case dataset is ready)

- **Fresh instances**: FTS-01A, FTS-01B, and FTS-02A, generated from the private
  master seed of `D70` with the frozen generators, references, and graders, and
  built with `--environment followup` (`D71`)
  - Every price input differs from the published pilot input; the dates, the
    calendar, and the parameters come from the spec
  - The instruction, the verifier, the grading library, the contract, and the
    tolerances of each bundle are byte-identical to the published pilot bundle
  - The published pilot still builds with its hashes `dd6ba16d`, `46c384eb`,
    `173a9fda`, and `tree_sha256` `f1b469ec`
- **Validation**, recorded in `experiments/followup_dataset/plan.json` before the
  jobs: each reference gets reward 1 with every test passed, and each
  established wrong solution reward 0, failing its intended financial test on
  every input with a counted message
  - `first_row_zero` (FTS-01A), `cumsum` (FTS-01B), and `forward_filled`
    (FTS-02A), all as predicted; no crash, unusable output, or trial exception
- **Readiness**: all 6 cases have a private instance, a final isolated bundle with
  its hash, and a reference and a negative control validated on that bundle;
  `experiments/followup_dataset/manifest.json` lists the hashes and job IDs
  - FTS-03A to FTS-05A reuse their evidence after a check of the recorded hashes
  - A rebuild of the 6 bundles reproduces the 6 hashes
- **Protocol**: drafted in `experiments/followup_protocol/protocol_draft.md` for
  the user's review; not frozen
- **Not done**: no Goose or OpenCode trial; no change of the pilot graders or
  results; no push
- **Status**: recorded by the coordinator on 2026-12-13

### `D74` (Follow-up Step 6: the matched trial protocol is frozen)

- **Decision**: freeze `experiments/followup_protocol/protocol.md` before the
  first follow-up trial; the user approved it on 2026-12-13
  - 12 trials: Goose `A5i` and OpenCode `A7i` once on each of the 6 tasks, in the
    alternating order of the protocol, each pair on one bundle with one task hash
  - Primary result: per framework, the tasks passed out of the 6 scheduled
    tasks; unscored trials are shown apart and never count as passed
  - Secondary result: passes over scored trials, the rate of `R21`
  - 1 formal attempt per framework and task; the second attempt of `R20` is not
    run in the follow-up
  - The output-token limit differs, as documented in `D69`: OpenCode sends
    2,048, Goose sends none; it is not equalized
  - The retry rule of `D12` applies only to confirmed infrastructure failures;
    agent timeouts and zero scores are kept
- **Readiness**: every row of `experiments/followup_dataset/manifest.json` points
  to the current final isolated task hash, a stored reference job with reward 1,
  and a stored negative-control job that failed for the predicted reason
- **Outside every count**: the Goose pilot of `D67` and `D68`, the qualification
  and isolation jobs, and the model-free validation controls
- **Why**: `R21` names the scored-trial rate as primary; with 6 tasks per
  framework, a fixed denominator of scheduled tasks keeps an unscored trial from
  raising the rate, and the `R21` rate stays visible as the secondary result
- **Amended before trial 1**: the model check of the protocol named the manifest
  sha256 as the digest that the server lists; the server lists the config digest
  `500a1f06...`, so the check now names the 3 identifiers of
  `experiments/cohort/local_model.json`; no setting changed
- **Status**: decided by the user on 2026-12-13; the commit of the protocol is
  recorded in `experiments/followup_trials/slots.json` before trial 1

### `D75` (The follow-up is released with its reproduction materials; `D35` is clarified)

- **Decision**: push the local history of the follow-up to the public course
  branch of the fork, and publish what the professor and the TA need to rebuild
  the 6 tasks and their grades
  - This clarifies `D35` for this release, as `D68` did for the pilot: the end
    of the 12 formal follow-up trials of `D74` and of their regrade replaces its
    condition
  - Published in `experiments/followup_release/`: the benchmark-only master seed
    of `D70`, the frozen task hashes, the 12 saved submissions with their
    hashes, `regrade.sh`, and the commands of the rebuild and of the regrade
- **The follow-up is complete**: 12 formal trials, Goose `A5i` 0 / 6 and
  OpenCode `A7i` 0 / 6, all scored at the first attempt; a regrade of the 12
  saved submissions reproduced every reward, group result, and failed test; a
  rebuild from the seed reproduced the 6 task hashes and `tree_sha256`
- **Not run**: a second attempt per framework and task, and any repetition
- **Kept private on the project's Mac**: the agent traces, the model request
  logs, the container captures, the Harbor job dirs, and the server logs; they
  hold host paths, and no grade depends on them
- **Consequence**: the follow-up seed, data, references, and grading material
  are public; the 6 tasks no longer count as hidden from agents
- **Status**: decided by the user on 2026-12-14

### `D76` (Experiment 2: scope, methods, and records)

- **Decision**: run Experiment 2 as a new, separately versioned study after the
  released follow-up of `D75`; Experiment 1 stays an immutable record
- **Committed target: 60 formal trials**
  - The 6 existing cases on fresh synthetic instances from a new private 128-bit
    seed
  - `FTS-07A`, exploratory data analysis, on historical SPY data
  - `FTS-09A`, financial risk, on historical SPY data
  - Matched historical instances of `FTS-01A` and `FTS-03A`
  - 3 qualified agent configurations, 2 independent attempts per configuration
    and task instance
- **Stretch targets**, up to 104 trials if time allows:
  - `FTS-10A` forecasting
  - A fourth qualified configuration
  - A matched SPY instance of `FTS-04A`
  - `FTS-08A`, synthetic anomaly detection
  - The final matrix needs a separate user approval before the protocol freeze
- **Case ids**: new families `FTS-07` Exploratory Data Analysis, `FTS-08` Anomaly
  Detection, `FTS-09` Financial Risk and Drawdowns, `FTS-10` Financial
  Forecasting
  - Each family has one case, variant `A`, with case numbers 13 to 16 in
    `fin_ts_agents_types.CASE_NUMBERS`
  - Build order: `09A`, `07A`, `10A`, `08A`
  - The unbuilt `B` cases and `FTS-06` stay reserved
- **Data**:
  - SPY is the only historical instrument, daily, 2019-01-01 to 2024-12-31
  - The data are frozen with SHA-256 values before any evaluation
  - Raw and frozen files stay private unless redistribution rights are
    established
- **Unchanged from Experiment 1**:
  - The instructions, graders, tolerances, and contracts of the 6 existing cases
    stay byte-identical
  - The 600-second agent timeout, the infrastructure retry rule of `D12`, and the
    runtime isolation of `D72`
  - The publication rule of `D35`: nothing of Experiment 2 is pushed until its
    runs end
- **Metrics**: the 13 metrics of the Step 1 assessment, refined as follows
  - The diagnostic evaluator and the metric definitions are specified,
    implemented, and tested before the first formal trial
  - The strict binary reward stays the formal outcome, and no diagnostic score
    changes it
  - Conditional metrics report their eligible denominator and coverage, and
    operational success over the scheduled trials where it applies
  - Numerical accuracy:
    - Rows align by documented keys, with the original task tolerances
    - Missing values and duplicate keys follow a defined rule
    - Accuracy and coverage are reported separately
    - An unassessable value never counts as an error
  - Consistency: both-pass, both-fail, mixed, binary agreement, failure-category
    agreement, and numerical consistency where it applies
  - Failure labels:
    - One first-failure label plus every other label that applies
    - Observed failures stay apart from inferred explanations
    - Unusable output is never labeled a financial or temporal failure without
      evidence
  - Agent comparison:
    - Every difference in sampling, output tokens, context, model, and framework
      is documented
    - No difference is attributed to the framework alone while other
      configuration differences exist
- **Configurations**:
  - `A5i` Goose and `A7i` OpenCode, both on `qwen3:8b`, are reused unchanged
  - `A8` OpenHands on `qwen3:8b` and `A9` Goose on `qwen2.5-coder:7b` enter only
    after they meet `C1` to `C4` of `D69` on a non-financial qualification task
  - No fallback model or framework is downloaded or built without user approval
- **Records**:
  - In Git: `experiments/exp2_*/`
  - Private: `~/.local/share/fin_ts_agents/exp2_private/`, which holds the seed,
    the SPY files, the bundles, and the raw logs
- **Status**: decided by the user on 2026-12-16

### `D77` (`FTS-09A` conventions, recorded before coding)

- **Decision**: build `FTS-09A` with the conventions in
  `docs/02.1-design.benchmark_cases.md`, section "FTS-09A: Historical Risk and
  Drawdown Metrics", written before any code of the case:
  - Simple returns, and a geometric annualized return over `N` returns
  - 252 sessions per year, and the sample standard deviation with divisor `N - 1`
  - An annual risk-free rate as a decimal fraction, `rf = rate / 252` per session
  - Historical `VaR`: the order statistic `-r_(k)`, `k = ceil(N * var_alpha)`,
    with no interpolation; a loss is positive
  - Expected shortfall: the mean loss of the same `k` smallest returns
  - The wealth index starts at 1, and the drawdown is measured from the running
    peak
  - Trough: the earliest minimum. Peak: the latest running high before the
    trough. Recovery: the first close back at the peak, or `null`
  - Duration: the sessions elapsed from peak to recovery, `t_recovery - t_peak`
    in row positions, or `N - t_peak` if there is no recovery
    - Clarified after the build: "rows from peak to recovery" could also count
      both end rows; the subagent flagged it and the coordinator chose the
      difference, before any agent saw the case
- **Why**: each convention changes a value by more than the tolerance, so the text
  must fix it, as `R3` requires
- **Owner**: one `fin-ts-case-developer` subagent, who owns only `cases/fts_09a/`
- **Additions made in the build, beyond the conventions above**:
  - Variant sizes 504, 503, and 500 rows: with 502 rows, `(N - 1) * 0.01` is an
    integer, and the interpolated-VaR negative would match the reference
    - In every variant, neither `N * var_alpha` nor `(N - 1) * var_alpha` is an
      integer
  - 2 `temporal` prefix tests on `hidden_1`, one more than planned:
    - One cut at the middle row
    - One cut just before the first highest close, which catches a peak taken
      from the whole sample
  - The `financial` rate test reruns `hidden_1` with `risk_free_rate` + 0.05
    and compares `sharpe_ratio` with the formula computed from the input
    - It does not compare against the agent's own first output: a relation of 2
      rounded outputs keeps a margin below 100 (`D63`)
    - So the population-std negative also fails this test
  - "Output unusable" in `T6`: no finite `sharpe_ratio`, or a `trough_date` that
    is not a date of the input
  - The synthetic builder draws a Brownian bridge through fixed anchors, so the
    recovered and unrecovered shapes hold for any seed; it raises if one fails
  - Conditions on any input window, including the SPY windows of Experiment 2:
    - `N * var_alpha` and `(N - 1) * var_alpha` not integers
    - At least one decline
    - `hidden_1` unrecovered at its end, with its first highest close after
      about row 41
    - No exact tie for the minimum drawdown under different peaks
- **Status**: decided by the coordinator under `D76` on 2026-12-16; the duration
  reading is for the user to confirm

### `D78` (`A8` runs OpenHands through Harbor's SDK adapter)

- **Decision**: `A8` uses Harbor 0.27.0's `openhands-sdk` adapter
  (`openhands_sdk.py`) with `openhands-sdk` and `openhands-tools` 1.69.0, baked
  into the new image `fin_ts_agents_agents:0.2.0`, not the legacy `openhands`
  adapter
- **Why**:
  - The legacy adapter runs `python -m openhands.core.main`
  - The current release `openhands-ai` 1.11.0 no longer has that module: the
    first build failed on it (private build log, attempt 1)
  - The SDK adapter is Harbor's adapter for the current OpenHands
  - This changes the route to the same framework; it is not a fallback framework
- **Pin**:
  - The latest SDK release at least 3 days old at build time; 1.72.0 came out on
    the day of the build
  - The image is `0.1.0` plus `git`, `tmux`, `uv`, Python 3.12, and the SDK venv
    in `/opt/openhands-sdk-venv`, with its `freeze.txt` of 182 packages
  - The tag `0.1.0` and its image id `64eb45c8...` stay as they were, for `A5i`
    and `A7i`
- **Model route**:
  - LiteLLM `openai/qwen3:8b` to `http://host.docker.internal:11436/v1`, the
    endpoint of `A5i` and `A7i`
  - `reasoning_effort` none, so thinking is off as in `A5i`
  - `LITELLM_LOCAL_MODEL_COST_MAP=True`, so that LiteLLM skips a GitHub fetch
    that the isolation blocks anyway
- **Runner**: `harbor/fin_ts_agents_run_cohort.py` gains the process pattern and
  the version command of `openhands-sdk`; the entries of the other agents are
  unchanged
- **Status**: decided by the coordinator under `D76` on 2026-12-16; to confirm by
  the user

### `D79` (Experiment 2 qualification of `A8` and `A9`)

- **Decision**: record the qualification outcomes of `A8` and `A9` against `C1`
  to `C4` of `D69`
  - Criteria in `experiments/exp2_eligibility/plan.json`, recorded before any job
  - One genuine job per configuration, on the non-financial task `qual_exec` in
    the isolated environment
  - Evidence in `experiments/exp2_eligibility/results.json`
- **`A9`** (Goose 1.61.1 and `qwen2.5-coder:7b`): **not eligible**
  - `C1` and `C4` demonstrated
  - `C2` and `C3` not demonstrated:
    - The model wrote its tool use as Python text in a plain answer, e.g.,
      `shell('python3 /app/solution/compute.py')`
    - It returned 0 structured tool calls, so Goose ran nothing and stopped after
      1 request
  - A direct capability call showed the same: the tool call came back as JSON
    text, not as `tool_calls`
  - Ollama lists the `tools` capability for this model anyway
- **`A8`** (OpenHands SDK 1.69.0 and `qwen3:8b`, `D78`): **eligible**
  - `C1` to `C4` demonstrated
  - The agent wrote `compute.py` with its file editor and ran it with its
    terminal tool, and the 5 tests of `qual_exec` passed
  - Configuration findings, now in `A8.json`:
    - Thinking was on: the SDK dropped the requested `reasoning_effort` none
    - The SDK sends `max_completion_tokens` 16384
    - The first prompt held 6,145 of the 8,192 tokens of the context
- **Open, for the user**:
  - `A8` thinking: keep it on as a recorded difference from `A5i` and `A7i`, or
    pass the setting through `LITELLM_EXTRA_BODY` and requalify with one more job
  - `A9`: approve a replacement model, e.g., `qwen2.5:7b-instruct` or
    `llama3.1:8b`, or run Experiment 2 with 3 configurations
- **Status**: outcomes recorded by the coordinator on 2026-12-16

### `D80` (Experiment 2 historical data source and price convention)

- **Decision**: take SPY daily OHLCV for 2019 to 2024 from Stooq (`spy.us`)
  - The dividend-adjusted close is the `close` of every historical task input
  - The dividend events, with their divisors, come from the Stooq operations page
- **Terms** (`stooq.com/terms.html`, read 2026-12-16):
  - Section 5.3 forbids redistribution without the consent of Stooq
  - So the raw and frozen files stay private
  - A public release would ship only the fetch steps, the SHA-256 values, and the
    derivation
- **Method**: the source's multiplicative backward adjustment, documented by its
  divisors
  - No adjustment of our own is applied on top of it
  - No split in the source's event list
- **Acquisition**:
  - The source's CSV endpoint returns a browser-verification page to automated
    clients
  - The coordinator does not get around such checks, so the user downloads the
    one file by hand
  - See `experiments/exp2_dataset/README.md`
- **Status**: source and convention chosen by the coordinator on 2026-12-16; the
  file is not yet acquired

### `D81` (The Experiment 2 Step 2 development is released; `D35` and `D76` are clarified)

- **Decision**: push the Step 2 development of Experiment 2 to the public course
  branch of the fork, so that the professor and the TA can see the work and its
  history
  - This clarifies the publication rule of `D35` and `D76` for this one release:
    the user's approval of 2026-12-17 replaces the end of the Experiment 2 runs
  - Released: `D76` to `D81`, the historical data adapter and its tests, the
    `FTS-09A` case dir with its reference, independent check, verifier, negatives,
    and development tests, the OpenHands SDK integration of `D78`, the
    qualification records of `D79`, and the shared type changes
  - Later Experiment 2 work stays in local commits until the user approves another
    push
- **Kept private**, in `~/.local/share/fin_ts_agents/exp2_private/`:
  - The Experiment 2 master seed of `D76`; no committed file holds it or a value
    derived from it
  - The evaluation instances and expected outputs that the seed generates
  - The SPY files of `D80`, whose terms forbid redistribution
  - The raw model, Harbor, and server logs, which hold host paths
  - The released request logs `qual.A8.requests.jsonl` and
    `qual.A9.requests.jsonl` hold only request metadata: keys, sizes, counts,
    and timings, no message text
- **Why the release does not expose the grading of Experiment 2**:
  - The released code generates instances only from a seed; the formal instances
    come from the private seed, so their inputs and answers are not public
  - The agents run without the network (`D72`), so they cannot read the public
    branch during a trial
  - The `FTS-09A` reference, conventions, and tests are public: the case does not
    count as hidden, as for the released cases of `D68` and `D75`
- **Duration reading of `D77` confirmed** by the user on 2026-12-17:
  `t_recovery - t_peak` if recovered, else `t_last - t_peak`
  - Rows have positions `0` to `N`, so `t_last = N` and the rule of `D77`,
    `N - t_peak`, is the same value
- **Checks before the push**: 115 focused tests passed in the image
  `fin_ts_agents_bench:0.1.0` (`test_fin_ts_agents_types.py`,
  `test_fin_ts_agents_historical.py`, `cases/fts_09a/`); no personal path, e-mail
  address, secret, or Experiment 2 seed in the staged content; the course commit
  checks
- **Status**: decided by the user on 2026-12-17

### `D82` (`FTS-07A` conventions and injected data-quality issues, recorded before coding)

- **Decision**: build `FTS-07A` with the conventions in
  `docs/02.1-design.benchmark_cases.md`, section "FTS-07A: Exploratory Data
  Analysis of Daily Prices", written before any code of the case:
  - Duplicates: a later row of a date already seen, in file order; the first row
    is kept, even with an empty `close`
  - Missing closes stay in the deduplicated series and are never filled; a return
    next to one is undefined (`D36`)
  - Sample standard deviation, divisor `n - 1`; adjusted Fisher-Pearson skewness
    `G1`; adjusted sample excess kurtosis `G2`; each formula is in the instruction
  - Extremes: the `K` lowest and `K` highest defined returns, ties by the earlier
    date
- **Injected issues**: SPY daily closes have no duplicate or missing session, so
  the case plants them
  - The case data module defines `inject_issues(frame, variant_name, params)`, a
    deterministic rule, used for the synthetic inputs and for the historical
    windows alike
  - `fin_ts_agents_historical.py` calls it after it cuts and checks the clean
    window, and the manifest lists the planted issues as `edge_cases`, apart from
    the natural state of the window
  - The frozen SPY file is never changed
- **Why**: each convention changes a value by more than the tolerance, so the
  text must fix it, as `R3` requires; planting the issues keeps the data-quality
  checks of the case without claiming that the source has them
- **Owner**: one `fin-ts-case-developer` subagent owns only `cases/fts_07a/`; the
  coordinator owns the adapter hook and the docs
- **Status**: decided by the coordinator under `D76` on 2026-12-17; to confirm by
  the user

### `D83` (`A10`: Goose and `llama3.1:8b` are not eligible)

- **Decision**: record the qualification of `A10`, Goose 1.61.1 with
  `llama3.1:8b`, the one replacement model that the user approved on
  2026-12-17 after `A9` failed (`D79`)
  - Model: Ollama `llama3.1:8b`, tag digest `46e0c10c...`, weights
    `sha256:667b0c19...`, `Q4_K_M`, 8.0B parameters, 4.92 GB, pulled through the
    project server of `D54`
  - Config `experiments/exp2_eligibility/A10.json`: `A9` with only the model
    changed; plan `plan_A10.json`, written before the job
- **Outcome**: **not eligible**, evidence in `results_A10.json`
  - `C1` and `C4` demonstrated: 1 local model request, status 200; the agent
    container sat on the internal network only and reached no public address
  - `C2` and `C3` not demonstrated: the model wrote its call of the `write` tool
    as JSON text in a markdown code block, so the response held 0 tool calls and
    Goose ran nothing; reward 0, no file
  - A direct call before the job, non-streaming with one tool, did return a
    structured tool call; the job differs in streaming, 8 tools, and a longer
    prompt, and the run does not tell which of them matters
- **Consequence**: Experiment 2 has 3 eligible configurations, `A5i`, `A7i`, and
  `A8`, unless the user approves another candidate; no other model was tried
- **Status**: outcome recorded by the coordinator on 2026-12-17

### `D84` (`A8b`: OpenHands with thinking off and a 16,384-token context is eligible)

- **Decision**: add the versioned configuration `A8b`, `A8` with thinking off,
  `max_output_tokens` 4,096, and a 16,384-token server context, and record its
  qualification; `A8.json` and its result stay as they were
  - Thinking off: the SDK LLM config `A8b.llm_config.json` sets
    `litellm_extra_body` to `{"reasoning_effort": "none"}`, which reaches
    Ollama as a top-level field; the SDK alone dropped the setting (`D79`)
  - An offline check chose the field: `reasoning_effort` none turns `qwen3:8b`
    thinking off on Ollama 0.40.16, `think` false does not
- **Why 16,384 tokens** (offline measurements, private
  `qual/A8_offline_measure.json`):
  - OpenHands sends about 5,910 tokens of system prompt and tool schemas; the
    task instructions take 1,594 (`FTS-01A`) to 3,060 (`FTS-09A`) tokens
  - The first request of a financial task is about 7,500 to 9,000 tokens, more
    than or within 200 tokens of an 8,192 context for 4 of the 7 cases; 12,288
    leaves about 3,300 tokens for every later turn of `FTS-09A`
  - The SDK itself requires a context window of at least 16,384 tokens when it
    knows the window
  - `qwen3:8b` takes 5.77, 6.34, and 6.92 GiB at 8,192, 12,288, and 16,384
- **Outcome of `qual.A8b`**: **eligible**, evidence in `results_A8b.json`
  - `C1` to `C4` demonstrated; 5 of 5 tests of `qual_exec` passed
  - Thinking off in all 5 requests, 0 thinking chars; `max_completion_tokens`
    4,096; largest prompt 7,360 tokens
  - 99.5 s of agent time; the host had 0.6% free and 4.3% reclaimable memory
    at its lowest during the job
- **Open, for the user**: the common context of Experiment 2
  - `A5i` and `A7i` were qualified at 8,192; a 16,384 context for every
    configuration changes their setting from Experiment 1 and needs a
    requalification decision, while mixed contexts are a recorded confound of
    the framework comparison (RQ2)
- **Status**: outcome recorded by the coordinator on 2026-12-17; the context
  choice is for the user

### `D85` (The diagnostic evaluator of Experiment 2)

- **Decision**: compute the 13 diagnostic metrics of `D76` with
  `fin_ts_agents_diagnostics.py`, defined in
  `docs/02.9-design.diagnostic_metrics.md`
  - It reads saved evidence only and never runs a submitted script (`D39`)
  - Rows align by the documented keys; a duplicate key is ambiguous and not
    comparable; accuracy is always shown with its coverage
  - A schema failure is a `contract_violation`, never by itself a numerical
    error; an unusable output never gets a financial or temporal label
  - Each metric reports its eligible and scheduled denominators; no composite
    score
- **Validation on Experiment 1, post hoc** (`experiments/exp2_diagnostics/`):
  it reproduces every known count, e.g., 4 of 6 Goose scripts, 2 of them
  re-run on the visible input, and 6 of 6 OpenCode timeouts, and the findings
  of the follow-up regrade: 259 of 259 Goose `FTS-01A` returns, 0 of 248 and 0
  of 250 for `FTS-01B`
- **Needs for Experiment 2**: the runner must record per-tool-call exit
  statuses for error recovery and tool-use failure; 2 attempts per
  configuration and task instance for consistency
- **Status**: built by the coordinator under `D76` on 2026-12-17; the formal
  rewards of Experiment 1 are unchanged

### `D86` (Status of the historical SPY data on 2026-12-17)

- **Decision**: keep the manual Stooq download of `D80` as the only source;
  reject yfinance; validate the calendar against the State Street NAV history
  - The Yahoo Terms of Service, updated 2026-12-11, forbid automated collection
    without Yahoo's express prior permission, and the licence of yfinance gives
    no right to the data: yfinance was neither installed nor run
  - No other zero-cost source offers programmatic access without an account
  - The State Street SPY NAV history lists the same 1,510 sessions from
    2019-01-02 to 2024-12-31 as `get_expected_sessions()`
- **Ready before the data**: the freeze script `fin_ts_agents_freeze_stooq.py`
  and its tests; the private synthetic instances from the seed of `D76`; the
  historical windows of `FTS-01A` and `FTS-03A`, fixed by a rule before any
  price was read (`experiments/exp2_dataset/README.md`)
- **Blocked**: the historical instances, their Harbor validation, and `FTS-10A`
  need the frozen file; the user saves the Stooq download by hand
- **Status**: recorded by the coordinator on 2026-12-17; no historical price
  was fabricated or replaced by synthetic data

### `D87` (`FTS-07A` amendments found in the build)

- **Decision**: amend `D82` and the `FTS-07A` section of `02.1` before any
  agent sees the case
  - `extreme_returns.csv` lists the `highest` rows before the `lowest` rows;
    the rank, tie, and `K` rules of `D82` are unchanged
  - The 2 extra negatives of the build stay: a multi-session return across a
    missing close, and a missing close filled by linear interpolation
  - `T2` requires exactly `K` rows per side
- **Why**: the shared format checker compares text sort keys in text order, in
  which `highest` comes before `lowest`
  - The case builder found that the reference output of `D82`'s order failed
    the shared checker, so `fin_ts_agents_make_expected.py` and the format
    check of the agent would both reject a correct file
  - Changing the shared checker instead would change the bundles of the 6
    existing cases, which `D76` keeps byte-identical
- **Status**: decided by the coordinator on 2026-12-17 during the overnight
  build; a defect of the spec found before any agent trial, not a change of
  grading after a failure

### `D88` (The overnight Experiment 2 development is released; `D35` and `D81` are clarified)

- **Decision**: push the 8 local commits of the overnight run of 2026-12-17,
  `0d88b53` to `2b7fa1b`, and this record to the same branch of the fork, so that
  the professor and the TA can follow the work on Issue #1028
  - This clarifies the publication rule of `D35` and `D81` for this one release:
    the user's approval of 2026-12-18 replaces the end of the Experiment 2 runs
  - The commits keep their history and dates: no squash, no rewrite
  - Later Experiment 2 work stays in local commits until the user approves another
    push
- **Released**:
  - The qualification records of `A10` (not eligible, `D83`) and `A8b`
    (eligible, `D84`); their request logs hold only request metadata
  - The freeze pipeline of the SPY data and its tests, and the data status of
    `D86`
  - The diagnostic evaluator, the 13 metric definitions, the failure labels, their
    tests, and the post hoc analysis of Experiment 1 (`D85`)
  - The `FTS-07A` case dir: reference, independent check, verifier, negatives,
    development tests, and the issue-injection hook (`D82`, `D87`)
  - The Harbor validation summaries of `FTS-07A`, `FTS-09A`, and the fresh
    synthetic bundles: test outcomes and fingerprints only
  - The draft protocol, still a draft: publication does not freeze it
- **Public material**: the references, verifiers, negatives, conventions, and data
  generators of `FTS-07A` and `FTS-09A` are public, as for the released cases of
  `D68`, `D75`, and `D81`: neither case counts as hidden
- **Why the release does not expose the grading of Experiment 2**:
  - The formal instances come from the private seed of `D76` or from the private
    SPY windows, so their inputs and expected outputs are not public
  - The agents run on the internal network `agent_isolated` with no route out,
    and the verifier has no network (`D70`), so a trial cannot read the public
    branch
- **Kept private**, in `~/.local/share/fin_ts_agents/exp2_private/`:
  - The Experiment 2 master seed; no released diff holds it
  - The private synthetic instances, their hidden inputs and expected outputs, and
    the task bundles built from them
  - The SPY files, the State Street NAV copy, and the rule and windows of the
    historical instances
  - The raw Harbor, server, launcher, and proxy logs, and the overnight handover
- **Checks before the push**:
  - Every path of `e012b9f..HEAD` is in this dir; no data file
  - No Experiment 2 seed value, personal path, e-mail address, or key in any
    outgoing diff; the only API keys are the placeholders `ollama` and `dummy`
  - `gitleaks` over the 8 commits, redacted: no leak
  - Tests in `fin_ts_agents_bench:0.1.0`: `test/` and 7 case dirs, 681 passed and
    1 failed, the import-rule test that already fails at `b592cb6`; `FTS-07A`
    and the adapter, 159 passed; the evaluator, 21 passed
- **Status**: decided by the user on 2026-12-18

### `D89` (No historical SPY data: Plan B, the synthetic fallback)

- **Decision**: run Experiment 2 on 8 fresh synthetic instances (Plan B, 48
  trials); the historical versus synthetic question stays unanswered
- **Why**: on 2026-12-18 the user asked for a programmatic, lawful, zero-cost
  SPY source, timeboxed at 20 minutes, and ruled out a manual download
  - No SPY CSV exists in `~/Downloads` or in the private storage
  - Stooq (browser check, `D80`) and Yahoo (terms, `D86`) stay rejected; no
    other source works without an account (`D86`)
  - The State Street NAV history of `D86` is NAV, not the market price
    - It has no open, high, low, or volume, and its dividend adjustment would
      be our own, against `D80`
    - Its reuse terms could not be found from the site's static pages
- **Kept**: the original 60-trial target of `D76` is recorded here as the
  intended scope
  - No synthetic observation is called historical
  - No real-market evaluation is claimed
- **Status**: activated by the coordinator at 08:06 UTC under the user's
  fallback authorization of 2026-12-18

### `D90` (The common 16,384 context: `A5i16` and `A7i16` qualify)

- **Decision**: run all 3 configurations at the 16,384-token context that the
  user approved on 2026-12-18
  - `A5i16` is `A5i` and `A7i16` is `A7i` with only the context changed: the
    server's `OLLAMA_CONTEXT_LENGTH` and the framework's own window setting
  - Configs: `experiments/exp2_eligibility/A5i16.json` and `A7i16.json`; plan
    `plan_A5i16_A7i16.json`, written before the jobs
  - The Experiment 1 configs `A5i` and `A7i` are unchanged
- **Outcomes** on `qual_exec_iso_v2` (agent image 0.2.0): both are
  **eligible**, with `C1` to `C4` demonstrated (`results_A5i16.json`,
  `results_A7i16.json`)
  - `A5i16`: the first request held the whole instruction (2,164 tokens);
    thinking was off; 5 of 5 tests passed
  - `A7i16`: the main request held the whole instruction (6,362 tokens);
    thinking was off; it sends `max_tokens` 2,048
    - OpenCode's runtime then exited with `EPIPE: broken pipe` after a tool
      call with a long output (`NonZeroAgentExitCodeError`, 81 s)
    - This is recorded as a runtime-stability limitation; in a formal trial it
      is an agent failure, never retried
- **Status**: decided by the coordinator on 2026-12-18 under the user's
  authorization; no setting was tuned on a financial task

### `D91` (The `exp2` agent environment and the final synthetic bundles)

- **Decision**: build the 8 formal bundles with the new builder environment
  `exp2`
  - It is the `followup` compose of `D70` on agent image
    `fin_ts_agents_agents:0.2.0`, byte-identical to the environment of
    `qual_exec_iso_v2`, where `C4` was shown for all 3 configurations
  - One bundle per instance serves every configuration with one task hash
- **Why**: the bundles of 2026-12-17 used image 0.1.0, which has no OpenHands
- **Data**: the private seed of `D76`, `data_version` `4fd4faef809b`
  - The 7 earlier cases regenerated byte-identically (54 of 54 files)
  - `FTS-07A` is new, from the same seed
- **Checks**: 2 new builder tests (`Test_exp2_environment`); a pre-registered
  Oracle and negative job per bundle (`experiments/exp2_validation/final_*`)
- **Also fixed before trial 1**: the import-rule test that failed since
  `b592cb6` now has a rule for `harbor/cohort/*.py`
- **Status**: decided by the coordinator on 2026-12-18

### `D92` (The Experiment 2 protocol is frozen)

- **Decision**: freeze `experiments/exp2_protocol/protocol.md` and
  `matrix.json` (48 slots) before formal trial 1
  - The commit that adds them is the protocol commit; the runner refuses to
    start if a frozen file differs from it
- **Status**: frozen by the coordinator on 2026-12-18 under the user's
  authorization of the same day

### `D93` (Deviation: the trial summary no longer follows submitted links)

- **Event**: the runner paused at slot 2, `x2.fts01a.A7i16.a1`, at
  2026-12-18T08:27:48Z with `needs_inspection`
  - Harbor finished and graded the trial: `AgentTimeoutError` at 600 s, reward
    0, 1 of 9 tests passed; isolation was seen and correct
  - The agent left `/app/solution/solve.py` as a link to the absolute path
    `/app/solution/solve.sh`, a 12-byte script holding only `#!/bin/bash`
  - The verifier never saw the link: its copy report lists only `solve.sh`, so
    `T1` failed on "solve.py is missing", as the untrusted-file rule `D39`
    intends
  - The host-side summary step of `fin_ts_agents_run_cohort.py` then crashed:
    `summarize_job` called `os.path.getsize` on the link, which points to a
    path that does not exist on the host
- **Decision**: a deviation from the frozen protocol, recorded here
  - `summarize_job` records a submitted link as `{"path", "link_to"}` and never
    follows it; regular files are summarized as before; test
    `Test_summarize_job.test3`
  - The runner checks the frozen files against this deviation commit, and that
    the protocol commit and this commit differ only in
    `harbor/fin_ts_agents_run_cohort.py`
  - Slot 2 is **scored** as an agent failure (agent timeout): the protocol
    never retries an agent timeout, and rerunning a graded trial would bias
    the matrix
  - Its summary is rebuilt from the saved evidence and marked as rebuilt; the
    values sampled live (memory samples, installed version, agent env,
    containers seen) were lost and are reported as not recorded
  - The request log holds 106 model requests, all to `qwen3:8b`, none refused
- **Why it changes no outcome**: the change is in host-side bookkeeping after
  grading; the tasks, the instruction, the bundles, the verifier, the scoring,
  the framework settings, the model, and the order are unchanged
- **Status**: decided by the coordinator on 2026-12-18 during the matrix, under
  the user's authorization to resolve `needs_inspection` stops

### `D94` (OpenCode's file search needs a download that isolation blocks)

- **Finding**, seen in round 1 of the Experiment 2 matrix, recorded without
  changing anything frozen:
  - At its first `glob` call, OpenCode 1.19.6 tries to download ripgrep from
    `github.com` (its log: "downloading ripgrep"); the internal-only agent
    network of `D70` blocks it, as `C4` intends
  - Every later `glob` call then fails with "ripgrep execution failed"; in
    some trials the model calls `glob` again and again until the 600 s limit
  - The qualification task of `D90` never called `glob`, so the eligibility
    check could not show this
- **Decision**: no change to the image, the configuration, or the instruction
  - The protocol forbids changing framework settings after observing results,
    and pre-installing ripgrep would change the frozen environment
  - The results report this as a framework-environment limitation of `A7i16`
    in the isolated setting, not as a model ability
- **Measurement**: the collector reads OpenCode's tool calls from its session
  store (`agent/opencode/xdg-data/opencode/opencode.db` and its WAL, from a
  scratch copy), with the stdout JSON stream as a fallback
  - The stream can stop early: an `EPIPE` crash of the runtime or the timeout
    kill cuts it while the session goes on (slot `x2.fts03a.A7i16.a1`: 0
    tool calls in the stream, 290 finished calls in the store)
  - Where the stream was not cut, the 2 sources give the same counts
- **Status**: recorded by the coordinator on 2026-12-18 during the matrix

### `D95` (Error recovery reads each framework's own record of its tool calls)

- **Finding**, after the Experiment 2 matrix, on the 48 scored trials:
  - Protocol section 5 says error recovery comes from the per-tool-call
    outcomes in each trial's `agent/trajectory.json`
  - No `trajectory.json` of any framework holds a per-call outcome: 0 of 45
    present files have a status, exit code, or error field in a tool result
  - Harbor's Goose trajectory misses tool calls: 0 calls in 4 of 16 trials
    whose session store holds 12 to 143 executed calls
  - Harbor's OpenCode trajectory comes from the stdout stream: it is missing
    in 2 of 16 trials and short in 2 more (`D94`)
  - Read literally, the protocol leaves the metric unassessable in every trial
- **Decision**: a measurement choice for 1 diagnostic metric, made after the
  matrix and recorded here; no reward, test, or label changes
  - Goose: `toolResponse` parts of its session store
    (`agent/goose/xdg-data/goose/sessions/sessions.db`, read-only): success
    status, no `isError`, exit code 0 or none
  - OpenCode: finished tool parts of its session store (`D94`): `completed`
    status, exit code 0 or none
  - OpenHands: the tool calls of `trajectory.json`, with the exit code of each
    `terminal` call from `openhands_sdk.txt`, and an `ERROR` prefix for the
    other tools
  - A trial without its record stays unassessable: 1 of 48 (OpenHands,
    `x2.fts04a.A8b.a2`, no trajectory after its timeout)
- **Limits**: the 3 sources differ in what counts as a failed call, so the
  rates are not compared across frameworks as a framework property; a later
  success need not fix the same error (`docs/02.9-design.diagnostic_metrics.md`)
- **Status**: recorded by the coordinator on 2026-12-18 after the matrix

### `D96` (A supplementary regrade for the submissions that hold a link)

- **Event**: the regrade of protocol section 9 ran after the matrix, with the
  project model server stopped and no proxy listening
  - 45 of 48 slots regraded; all 45 give the original reward and the same
    outcome on every test; 31 differ only in message text (the wall time and
    the random scratch dir name inside a failure message)
  - Harbor refused the other 3 before any container started: its task-input
    check rejects a task whose input tree holds a link that resolves outside
    the task ("Input paths must stay within the task"); the regrade copy
    holds each saved file in `solution/`, so it also held the agent's links
  - The 3: slot 2 `x2.fts01a.A7i16.a1` (`solve.py` linked to
    `/app/solution/solve.sh`, `D93`), and Goose `x2.fts04a.A5i16.a2` and
    `x2.fts07a.A5i16.a2`, which built a Python virtual environment in
    `/app/solution` whose `bin/python3` links to `/usr/local/bin/python3`
- **Decision**: regrade the 3 once more by a supplementary method,
  `regrade/regrade_exp2_links.py` in the private dir
  - Same bundle, oracle agent, networkless verifier, and checks as section 9
  - The task copy holds only the saved regular files; `solve.sh` copies them
    into `/app/solution` and `/app/output`, then recreates each saved link
    with `ln -s` and its recorded target (shell-quoted), so the container
    holds the same entries as at collection
  - No submission byte is changed; the originals stay in the private dir
- **Result**: 3 of 3 give the original reward (0) and the same outcome on
  every test (all 3 with message-only differences), so the regrade agrees on
  48 of 48 rewards and on every test outcome; the results are in
  `experiments/exp2_regrade/results.json` (frozen method) and
  `links_results.json` (this method), and `results.json` of the trials names
  the method of each regrade reward
- **Why it changes no outcome**: the original rewards stay the formal
  results (section 9); the verifier copies only regular files (`D39`), so a
  link never reached the tests in the original runs either
- **Status**: decided by the coordinator on 2026-12-18 after the matrix
