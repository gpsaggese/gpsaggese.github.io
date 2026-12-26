# Comparison of Data Science Agents

- Class: MSML610, Fall 2026 (group 16)
- Team: Aditi Karanjkar (@aditik168), Rithvik Kommareddy (@rkommare)
- GitHub issue: [#850](https://github.com/gpsaggese/gpsaggese.github.io/issues/850)
- Project description:
  [`research/ideas/Comparison_of_Data_Science_Agents.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Comparison_of_Data_Science_Agents.md)

## Goal

- Data science agents are AI tools that automate parts of the data science
  workflow: loading and cleaning data, EDA, modeling and evaluation
- This project compares 8 agents on the same tasks and asks whether they notice
  errors in the data, and at what cost
- Each agent is scored on:
  - Model performance: ROC AUC (Heart), RMSE (Taxi)
  - Robustness to faulty data: did the agent report and handle the injected error
  - Code reproducibility: does the final script re-create the predictions
  - Explainability: model choice explained, validation score, important features
  - Cost: runtime and LLM tokens

## Results in Brief

- The AutoML tools (AutoGluon, PyCaret) matched or beat the LLM agents on clean
  data, in seconds and without tokens, but never reported an injected error
- Both leaks improved the test score of the AutoML tools on every split: PyCaret's
  Taxi RMSE fell from \$7.22 to \$0.65 with a leaked column
- PandasAI and the CrewAI crew reported 7 of the 8 injected errors, the AutoGen team
  6, and the single AutoGen and LangGraph agents only the 2 missing-value versions
- In both single-versus-team pairs, the team with an analyst reported 3 to 4 times
  as many errors, with 3.7 to 4.8 times the tokens
- Full results: [paper](paper/paper.pdf), [blog post](UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.blog.md)

## Agents

- `baseline_sklearn`: scikit-learn `HistGradientBoosting`, no data checks
- `autogluon`, `pycaret`: AutoML tools with a 2-minute budget
- `pandasai`: natural-language questions on a data frame
- `autogen_single`, `langgraph`: one agent with a `run_python` tool
- `autogen_team`, `crewai`: three agents (analyst, modeler, reviewer)
- All LLM agents use the same model (`openai/gpt-oss-120b` on Groq) and the same
  prompt, which never mentions the injected error

## Directory Layout

```text
UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents/
├── README.md                     # This file
├── <project>.API.ipynb / .py     # Minimal calls to each agent on a toy dataset
├── <project>.example.ipynb / .py # Full experiment: grid of runs, results, scorecard
├── <project>.EDA.ipynb / .py     # EDA by PandasAI, Jupyter AI and ChatGPT ADA
├── <project>_utils.py            # Harness: load, split, inject errors, run, score, plot
├── <project>.blog.md             # Blog post, with its figures in <project>.blog.md.figs/
├── run_autogen.py                # AutoGen single agent and team (main environment)
├── run_langgraph.py              # LangGraph single agent (main environment)
├── run_crewai.py                 # CrewAI crew (main environment)
├── run_pandasai.py               # PandasAI agent (run in the PandasAI environment)
├── run_pycaret.py                # PyCaret run (run in the PyCaret environment)
├── paper/                        # LaTeX paper, figures and make_figures.py
├── EDA_assessment/               # EDA grading (Grading.pdf) and its summary
├── results/
│   ├── runs.csv                  # One row per run: metrics, runtime, tokens, notes
│   ├── rubric.csv                # Hand-scored rubric with the evidence for each score
│   ├── figures/                  # Figures produced by the example notebook
│   └── runs/                     # Per-run files: code, report, predictions (git-ignored)
├── Dockerfile                    # Image with three Python environments
├── requirements*.txt             # Main, PandasAI and PyCaret environments
├── api_keys.example.txt          # Template for your (git-ignored) api_keys.txt
├── datasets/                     # Downloaded data (git-ignored)
├── docker_*.sh, run_jupyter.sh   # Scripts to build and run the container
├── docker_scripts.README.md      # Reference docs for the Docker scripts
└── test/                         # Tests that run the notebooks in Docker
```

- `<project>` is `UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents`
- The `.py` files are the `jupytext` pairs of the notebooks
- `paper/figures/make_figures.py` regenerates all the paper figures from
  `results/runs.csv` and `results/rubric.csv`

## How to Run

- Prerequisites: Docker installed and running, repo cloned locally

- Go to the project directory
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents
  ```

- Download the data into `datasets/`
  - Heart: `heart_disease_cleveland.csv` and `heart_disease_combined.csv` from the
    [Kaggle copy of the UCI Heart Disease dataset](https://www.kaggle.com/datasets/hamnawaseem112222222/uci-heart-disease-dataset)
  - Taxi: `yellow_tripdata_2026-09.parquet` from the
    [NYC TLC trip record page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

- Add your API key
  - Copy `api_keys.example.txt` to `api_keys.txt` and put your Groq key on the
    `Groq:` line (free keys at [console.groq.com](https://console.groq.com))
  - One key is enough for the API notebook; a full run of the example notebook
    needs about 2M tokens, so use a paid Groq tier rather than several free
    accounts, which Groq's
    [usage policy](https://console.groq.com/docs/legal/ai-policy) does not allow
  - To use Gemini instead, add a `Gemini: <key>` line and set
    `LLM_PROVIDER=gemini` before starting Jupyter
  - The EDA notebook (`<project>.EDA.ipynb`) needs an OpenAI API key on an
    `OpenAI:` line: PandasAI and Jupyter AI call OpenAI models there
    (keys at [platform.openai.com](https://platform.openai.com/api-keys))
  - `api_keys.txt` is listed in `.gitignore`, so it is never committed

- Build the Docker image
  ```bash
  > ./docker_build.sh
  ```

- Start Jupyter and open `http://localhost:8888`
  ```bash
  > ./docker_jupyter.sh
  ```
  - If port 8888 is already in use, stop the other container first
    (`docker ps`, then `docker rm -f <name>`)

- Jupyter has three kernels, because PandasAI and PyCaret pin package versions
  that conflict with AutoGluon and AutoGen:
  - `Python 3 (ipykernel)`: main environment (harness, AutoGluon, AutoGen,
    LangGraph, CrewAI); use it for the API and example notebooks
  - `Python (PandasAI)`: used by `<project>.EDA.ipynb`; the harness also calls it
    to run PandasAI
  - `Python (PyCaret)`: called by the harness to run PyCaret

- Run the notebooks with `Kernel > Restart Kernel and Run All Cells`
  - Start with `<project>.API.ipynb`: it runs on a toy dataset in a few minutes and
    skips the LLM cells if no key is set
  - Then `<project>.example.ipynb`: the grid is resumable, so runs already in
    `results/runs.csv` are skipped; a full run from scratch takes several hours
    and about 2 million Groq tokens
  - `<project>.EDA.ipynb` needs the `OpenAI:` key and the `Python (PandasAI)`
    kernel
    - Its ChatGPT Advanced Data Analysis sections are manual: the notebook saves
      each dataset to `ChatGPTADA/`, and you upload it to ChatGPT with the prompt
      "Perform Exploratory Data Analysis"
    - A paid ChatGPT plan is needed for the full analysis; a free account returns
      only a partial result
    - If you subscribe only for this experiment, cancel the subscription manually
      in your ChatGPT account settings afterwards, or it renews and keeps billing

- (Optional) Open a shell in the container
  ```bash
  > ./docker_bash.sh
  ```

## Tests

- `test/test_docker_*.py` runs the API and example notebooks inside Docker
- The example notebook needs the data in `datasets/` and a key in `api_keys.txt`,
  so its test is skipped when either is missing
