# Comparison of Data Science Agents

- Class: MSML610, Fall 2026 (group 16)
- Team: Aditi Karanjkar (@aditik168), Rithvik Kommareddy (@rkommare)
- GitHub issue: [#850](https://github.com/gpsaggese/gpsaggese.github.io/issues/850)
- Project description:
  [`research/ideas/Comparison_of_Data_Science_Agents.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Comparison_of_Data_Science_Agents.md)

## Goal

- Data Science Agents are AI tools that automate parts of the data science
  workflow: loading and cleaning data, EDA, modeling, and evaluation
- This project compares a small set of agents on the same datasets and tasks
  and scores them on:
  - Model performance (e.g., accuracy, F1, RMSE)
  - Code readability and reproducibility
  - Explainability of the results
  - Runtime and tokens used
  - Robustness to faulty data: does the agent detect and fix the errors?

## Directory Layout

```text
UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents/
├── README.md                     # This file
├── <project>.API.ipynb / .py     # How to use each agent's API
├── <project>.example.ipynb / .py # End-to-end comparison of the agents
├── <project>_utils.py            # Experiment harness: load, split, inject errors, score, log
├── EDA.ipynb / .py               # Manual vs. PandasAI exploratory data analysis
├── Dockerfile                    # Container definition (from the template)
├── requirements*.txt             # Main environment, PandasAI and PyCaret environments
├── api_keys.example.txt          # Template for your (git-ignored) api_keys.txt
├── datasets/                     # Downloaded data (git-ignored)
├── results/                      # runs.csv with one row per agent run
├── docker_*.sh, run_jupyter.sh   # Scripts to build and run the container
├── docker_scripts.README.md      # Reference docs for the Docker scripts
└── test/                         # Tests that run the notebooks in Docker
```

- `<project>` is `UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents`
- The `.py` files are the `jupytext` pairs of the notebooks

## How to Run

- Prerequisites: Docker installed and running, repo cloned locally

- Go to the project directory
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents
  ```

- Download Data
  - Download heart_disease_cleveland.csv and heart_disease_combined.csv from https://www.kaggle.com/datasets/hamnawaseem112222222/uci-heart-disease-dataset 
  - Download yellow_tripdata_2026-09.parquet from https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
  - Put data in the datasets directory

- Add your API key
  - Copy `api_keys.example.txt` to `api_keys.txt` and put your OpenAI key in it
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
    (`docker ps`, then `docker stop <name>`)

- Jupyter has three kernels, because PandasAI and PyCaret pin package versions
  that conflict with AutoGluon and AutoGen:
  - `Python 3 (ipykernel)`: main environment (AutoGluon, AutoGen, harness)
  - `Python (PandasAI)`: used by `EDA.ipynb`
  - `Python (PyCaret)`: PyCaret runs

- Open the notebooks in
  `git_root/class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents`
  and run `Kernel > Restart Kernel and Run All Cells`
  - Start with `<project>.API.ipynb`, then `<project>.example.ipynb`

- (Optional) Open a shell in the container
  ```bash
  > ./docker_bash.sh
  ```
