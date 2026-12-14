# Benchmarking Data Science Agents on Financial Time-Series Data

- Written by hand at project initialization, following
  `.claude/templates/readme_dir.template.md`
- **Goal**: a reproducible benchmark that evaluates autonomous AI agents on financial
  time-series data science tasks
  - MSML610 Fall 2026 research project, issue
    [gpsaggese/gpsaggese.github.io#1028](https://github.com/gpsaggese/gpsaggese.github.io/issues/1028)
  - Status: the 6-task follow-up study is complete and released (`D75`); see
    "Follow-up Results and Reproduction" below
- **Input**: financial time-series datasets and the task of each benchmark case
- **Output**:
  - The grade of each agent configuration on each benchmark case
  - Notebooks that analyze the results
- **Users**: researchers who compare data science agents, and the course reviewers

## Follow-up Results and Reproduction

- `experiments/followup_trials/README.md`: the 12 formal trials, Goose and
  OpenCode on 6 tasks
- `experiments/followup_regrade/README.md`: the regrade of the 12 saved
  submissions and the visible-output diagnostic
- `experiments/followup_release/README.md`: the commands to rebuild the 6 tasks
  from the released seed and to regrade the saved submissions
- `docs/03-decisions.md`: the decisions `D69` to `D75` of the follow-up

## Structure of the Dir

| Dir     | Description                                                 |
| :------ | :---------------------------------------------------------- |
| `docs/` | Project docs: decisions, progress, and how we work          |
| `test/` | Tests that run the notebooks inside the Docker container    |

## Description of Files

- Python and Markdown files, alphabetical by path

| File                           | Description                                                  | Cluster      |
| :----------------------------- | :----------------------------------------------------------- | :----------- |
| `CLAUDE.md`                    | Project rules for Claude Code and its subagents              | Instructions |
| `README.md`                    | This file                                                    | Docs         |
| `docker_scripts.README.md`     | Course guide to the Docker scripts, copied from the template | Docker       |
| `docs/03-decisions.md`         | Why the project is set up and built this way                 | Docs         |
| `docs/07-progress.md`          | What is done, what we learned, and what is next              | Docs         |
| `docs/08-how_we_work.md`       | How we work on the project                                   | Docs         |
| `docs/README.md`               | Index of the docs                                            | Docs         |
| `fin_ts_agents.API.py`         | Paired script of the API notebook (template placeholder)     | Notebooks    |
| `fin_ts_agents.example.py`     | Paired script of the example notebook (template placeholder) | Notebooks    |
| `fin_ts_agents_utils.py`       | Shared helpers of the notebooks (template placeholder)       | Utilities    |
| `idea.md`                      | Research idea and scope of the benchmark                     | Docs         |
| `test/test_docker_template.py` | Run the 2 notebooks inside the Docker container              | Tests        |

# Description of Executables

- The executables are the Docker scripts of the course template
  - They read the image name from `docker_name.sh`
  - `docker_scripts.README.md` documents every script and its options

| Command             | Description                                          |
| :------------------ | :--------------------------------------------------- |
| `docker_bash.sh`    | Start a bash shell inside the container              |
| `docker_build.sh`   | Build the image                                      |
| `docker_clean.sh`   | Remove the image                                     |
| `docker_cmd.sh`     | Run one command inside the container                 |
| `docker_exec.sh`    | Open a shell in a running container                  |
| `docker_jupyter.sh` | Start Jupyter Lab inside the container               |
| `docker_push.sh`    | Push the image to the registry                       |
| `run_jupyter.sh`    | Start Jupyter Lab; `docker_jupyter.sh` runs it       |
| `version.sh`        | Print the Python, `pip`, and Jupyter versions        |

- `utils.sh` is the Bash library that all the scripts source

## Docker Setup

- **Base image**: `python:3.12-slim`, the default of the template
- **Dependencies**: the template `requirements.txt`, unchanged
  - Notebooks install extra packages with pinned `!pip install` cells
- **Changes from the template**: only `IMAGE_NAME` in `docker_name.sh`, which is
  lowercase as Docker requires
- Build the image:
  ```bash
  > ./docker_build.sh
  ```
- Start Jupyter Lab on port 8888:
  ```bash
  > ./docker_jupyter.sh
  ```

# Review Roadmap

- **Purpose**: benchmark autonomous AI agents on financial time-series data science
  tasks
- Entry points, in run order:
  - `docker_build.sh`: build the image
  - `docker_jupyter.sh`: start Jupyter Lab to run the notebooks
- The table of files with reading times is added with
  `.claude/skills/readme_dir.create/SKILL.md` once the benchmark code exists

## Testing

- `class_project/msml610/conftest.py` stops pytest from collecting the tests of this
  dir in repo-level runs
  - The design phase decides how to run them
