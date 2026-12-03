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
- **Why**: the repo-root `.claude/` is a link into the `helpers_root` submodule, which
  must not change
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
