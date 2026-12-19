# Measuring LLM Compliance

How well does a language model follow a list of rules as the list gets longer?

This project gives a model a task w/ *n* rules attached, for *n* from 1 to 32, & checks every response against every rule automatically. It measures the **compliance curve** *C(n)*, compares three prompt layouts (rules before the task, after it, or in the system prompt), & looks at what drives non-compliance. The data here comes from `claude-haiku-5-5`, but the workflow is written to work for any model.

Everything is in one notebook, `Measuring_LLM_Compliance.ipynb`. Each section opens w/ a short explanation, & a linked table of contents sits at the top.

## Files

| File | What it is |
| :--- | :--- |
| `Measuring_LLM_Compliance.ipynb` | The project: rules, tasks, prompts, scoring, analysis & modeling |
| `Measuring_LLM_Compliance.py` | The same notebook as a Jupytext script (code & markdown, no outputs) |
| `run_tasks.py` | Sends the tasks w/o rules & saves the responses to `task_only_runs/` (run by hand, costs money) |
| `api_caller.py` | Sends every prompt in `prompts/` as one batch & saves the responses to `runs/` (run by hand, costs money) |
| `Dockerfile`, `docker_*.sh` & other setup files | Unchanged from the class project template |

**Not in the repo:**
- `runs/` & `task_only_runs/`: the saved responses, in `LLM_compliance_haiku_data.zip` on [Google Drive](https://drive.google.com/drive/u/1/folders/1xUuy3RAwZk44IgG3xLuPaTBGQ3U-65-p)
- `tasks.json`, `applicability_aggregate.csv` & `prompts/`: written by the notebook when it runs

## Notebook Sections

| Section | What it does |
| :--- | :--- |
| **Setup** | Installs the two pinned extras (`anthropic`, `statsmodels`) |
| **Rules** | The 40 rules, each w/ a checker (was it followed?) & an applicability test (would it change a rule-less response?), plus tests & a registry |
| **Tasks** | The 10 tasks, saved to `tasks.json` |
| **Sampling the Tasks** | How to collect rule-less responses w/ `run_tasks.py` |
| **Checking Applicability** | Scores how often each rule applies to each task, from the rule-less responses |
| **Building the Prompts** | Draws balanced rule lists for every *n* & writes the prompts for each layout to `prompts/` |
| **Running the Prompts** | How to send the prompts w/ `api_caller.py` |
| **Scoring the Responses** | Checks every response against its rules, weighted by applicability |
| **Analyzing Compliance** | Data checks, the compliance curve, layout comparisons & what drives non-compliance |
| **Modeling Compliance** | Logistic regression: every factor's effect at once, w/ the others held fixed |

## Reproducing the Haiku 5.5 Analysis

All commands run in a bash terminal (Linux, macOS or WSL on Windows), w/ Docker running.

**1. Get the code**

```bash
git clone https://github.com/gpsaggese/gpsaggese.github.io.git umd_classes1
cd umd_classes1
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init helpers_root
cd class_project/msml610/Fall2026/projects/UmdTask882_MSML610_Fall2026_How_to_measure_LLM_compliance
```

The Docker scripts need the `helpers_root` submodule; the third line fetches it over HTTPS, so no SSH key is needed. All later commands run from this project folder.

**2. Get the responses**

Download `LLM_compliance_haiku_data.zip` from [Google Drive](https://drive.google.com/drive/u/1/folders/1xUuy3RAwZk44IgG3xLuPaTBGQ3U-65-p) into the project folder & unzip it there:

```bash
unzip LLM_compliance_haiku_data.zip
```

The project folder should then contain:

```
runs/<layout>/results.jsonl
task_only_runs/responses_<date>_<time>.json
```

**3. Build & start the container**

```bash
./docker_build.sh
./docker_jupyter.sh
```

Open the `http://localhost:...` URL it prints. JupyterLab opens at the repo root; in the file browser on the left, go to:

```
class_project/msml610/Fall2026/projects/UmdTask882_MSML610_Fall2026_How_to_measure_LLM_compliance/
```

Or jump straight to the notebook (change `8888` if the printed URL uses another port):

[http://localhost:8888/lab/tree/class_project/msml610/Fall2026/projects/UmdTask882_MSML610_Fall2026_How_to_measure_LLM_compliance/Measuring_LLM_Compliance.ipynb](http://localhost:8888/lab/tree/class_project/msml610/Fall2026/projects/UmdTask882_MSML610_Fall2026_How_to_measure_LLM_compliance/Measuring_LLM_Compliance.ipynb)

The repo is mounted into the container, so the data & everything the notebook writes stay in the project folder.

**4. Run the notebook**

Run all cells (Run → Run All Cells). This makes **no API calls**: it scores the saved responses & redraws every table & chart. Without the data folders, it stops at *Checking Applicability* or *Loading the Responses* w/ an error saying where it looked.

## Applying It to Other Data

The notebook doesn't depend on Haiku or on these particular rules & tasks. Change what you need, then collect new responses:

- **Another Claude model:** change `MODEL` in both `run_tasks.py` & `api_caller.py` (keep `MAX_TOKENS` & `EFFORT` the same in both)
- **A non-Anthropic model:** swap the API call in the two scripts, keeping the saved fields the same:
  - `task_only_runs/*.json`: a list of `{"id", "task", "response"}`
  - `runs/<layout>/results.jsonl`: one line per prompt w/ `custom_id`, `request`, `meta`, `output` & `truncated`
- **Other rules:** add or edit rules in *Rules*, each w/ `register(Rule(...))`: its text, type, a checker & an applicability test (follow any existing rule's cell). Give new rules a scope & word-choice label in the dictionary in *4d*. Keep `SEEDS_PER_N` × *n* a multiple of the number of rules, so every rule appears equally often
- **Other tasks:** edit `TASKS` in *Tasks*
- **Other layouts:** edit `PROMPT_FORMATS` in *Building the Prompts: Code*
- **Other list sizes or more lists:** `PROMPT_NS` & `SEEDS_PER_N` in the same section's settings
- **Analysis settings:** `BASELINE` layout & `N_BOOT` in *Analyzing Compliance*

Keep each model's data separate: move or rename the old `runs/` & `task_only_runs/` before collecting new responses. `api_caller.py` refuses to mix responses from different prompts or settings.

**Collecting new responses** (needs an Anthropic API key & costs money). The notebook & the scripts take turns, since each step needs the last one's output. Start a terminal in JupyterLab (File → New → Terminal), then:

```bash
cd /git_root/class_project/msml610/Fall2026/projects/UmdTask882_MSML610_Fall2026_How_to_measure_LLM_compliance
export ANTHROPIC_API_KEY="sk-ant-..."
```

1. **Notebook:** run every cell from the top through *Tasks* (writes `tasks.json`)
2. **Terminal:** collect the rule-less responses (writes `task_only_runs/`)
   ```bash
   python run_tasks.py 10
   ```
3. **Notebook:** run from *Checking Applicability* through *Building the Prompts: Code* (writes `prompts/`)
4. **Terminal:** send the prompts as one batch (writes `runs/`)
   ```bash
   python api_caller.py --dry-run   # shows what would be sent
   python api_caller.py
   ```
5. **Notebook:** run from *Scoring the Responses* to the end

The step-by-step notes are in the notebook, under *Running the Task-Only Prompts* & *Running the Prompts*.
