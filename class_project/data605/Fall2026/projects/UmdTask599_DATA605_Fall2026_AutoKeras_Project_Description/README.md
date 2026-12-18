# Volatility Forecasting with a Time-Series Search

**Name:** Dana R. Louie ([LinkedIn](https://www.linkedin.com/in/danalouie/))  
**Course:** DATA605 – Fall 2026, University of Maryland  
**Tool:** [AutoKeras](https://autokeras.com/), an open-source AutoML library for deep learning, built on Keras and TensorFlow.
- [version 1.1.0](https://github.com/keras-team/autokeras/releases#release-1.1.0), last version with public API for `TimeseriesForecaster`.

**Project description:** [`AutoKeras_Project_Description.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/project_descriptions/DATA605/AutoKeras_Project_Description.md)

---

In this project, I built models with AutoKeras version 1.1.0 `TimeseriesForecaster` to predict the next-day volatility of the S&P 500, evaluating whether neural architecture search beats standard volatility benchmarks and how stable the results are across random seeds.

I implemented and compared four forecasting approaches across three expanding walk-forward folds (`2020–2021`, `2022–2023`, and `2024–2025`):

1. **Persistence** (naive benchmark assuming tomorrow's log-variance equals today's)
2. **22-Day Moving Average** (rolling 1-month smoothing benchmark)
3. **HAR Regression** (Corsi's 2009 Heterogeneous Autoregressive benchmark using 1-day, 5-day, and 22-day predictors)
4. **AutoKeras `TimeseriesForecaster`** (Neural Architecture Search over 22-day multivariate sliding windows of `Log_return` and `log_GK_variance`)
   - **Experiment A:** Evaluates 5 random seeds (`[1, 6, 7, 9, 42]`) with `max_trials = 10` across all three walk-forward folds.
   - **Experiment B:** Analyzes RMSE and QLIKE vs. search time trade-offs across `max_trials` in `[5, 10, 20]` on Fold 3 (`2024–2025`).

### Key Findings (`autokeras.example.ipynb`)

- **Benchmark comparison (Experiment A):** AutoKeras outperforms the Persistence baseline on Folds 2 (`2022–2023`) and 3 (`2024–2025`) and beats the 22-Day Moving Average on Fold 3, though Corsi's HAR Regression remains the strongest overall model across all folds.
- **Regime sensitivity:** AutoKeras tracks day-to-day volatility trends well during normal market conditions, but underpredicts extreme volatility shocks (such as March 2020 and April 2025) and shows wider run-to-run variation across seeds during turbulent times, such as the COVID-19 pandemic.
- **Search budget trade-offs (Experiment B):** Increasing `max_trials` from `5` to `20` roughly triples runtime (`~213 s` to `~752 s`) and narrows cross-seed RMSE standard deviation (`0.0385` to `0.0061`), but slightly worsens mean test RMSE (`0.9070` to `0.9328`) due to validation-window overfitting during architecture selection.


Everything is wired so that anyone can:

- Run both **notebooks end-to-end inside Docker on CPU**, and
- Optionally **reload saved Experiment A and B CSV outputs** in `autokeras.example.ipynb` without re-running the full AutoKeras searches.

---

## 1. Project Structure

Main layout of the project folder:

```
UmdTask599_DATA605_Fall2026_AutoKeras_Project_Description/
│
├── autokeras_utils.py                   # Shared utilities for volatility data, baselines, model evaluation, and plotting
├── autokeras.API.ipynb                  # API demo notebook
├── autokeras.API.py                     # Jupytext-paired Python script for autokeras.API.ipynb
├── autokeras.example.ipynb              # Volatility forecasting experiment notebook
├── autokeras.example.py                 # Jupytext-paired Python script for autokeras.example.ipynb
│
├── bashrc
├── docker_bash.sh
├── docker_build.sh
├── docker_build.version.log
├── docker_clean.sh
├── docker_cmd.sh
├── docker_exec.sh
├── docker_jupyter.sh
├── docker_name.sh
├── docker_scripts.README.md             # Documentation for Docker template scripts, Dockerfile, bashrc, and etc_sudoers
├── Dockerfile                           # Container definition (Python 3.10 + AutoKeras 1.1.0)
├── etc_sudoers
├── in_60_mins.autokeras.md              # Companion blog post and overview for the AutoKeras tutorial
│
├── README.md                            # This file
│
├── requirements.txt                     # Pinned Python dependencies for ARM64 / TensorFlow 2.10.1 compatibility
├── run_jupyter.sh
├── utils.sh
├── version.sh
│
├── data/
│   └── spy_volatility_timeseries_2005_2025.csv  # Volatility time series data file
│
├── plots/
│   ├── api_*.png                        # PNG plots saved from code in autokeras.API.ipynb
│   └── ex_*.png                         # PNG plots saved from code in autokeras.example.ipynb
│
├── test/
│   └── test_docker_template.py          # Automated Docker template smoke test
│
├── time_series_forecaster_api/          # Output directory created upon running autokeras.API.ipynb
│   ├── seed_1/                          # Seed 1 directory containing best model and checkpoints
│   ├── seed_6/                          # Seed 6 directory containing best model and checkpoints
│   ├── seed_7/                          # Seed 7 directory containing best model and checkpoints
│   ├── seed_9/                          # Seed 9 directory containing best model and checkpoints
│   └── seed_42/                         # Seed 42 directory containing best model and checkpoints
│
└── time_series_forecaster_ex/           # Output directory created upon running autokeras.example.ipynb
    ├── Fold_*_trials10_seed_*/          # Best model & checkpoints; 10 trials; folds in [1, 2, 3]; seeds in [1, 6, 7, 9, 42]
    └── Fold_3_2024-2025_trials*seed_*/  # Best model & checkpoints; trials in [5, 20]; seeds in [1, 6, 7, 9, 42]
```
Note: Large AutoKeras files are intentionally not tracked because of GitHub’s 100MB limit. They can be regenerated from notebooks `autokeras.API.ipynb` and `autokeras.example.ipynb`.

---

## 2. Notebooks and Their Roles

### 2.1 `autokeras.API.ipynb` – Tool API Demonstration

This notebook is a **tool-only demonstration of AutoKeras** for time series forecasting. The notebook makes use of the same 2005-2025 SPY ETF S&P 500 data used in `autokeras.example.ipynb`.

The goal is to explain:
- What AutoKeras is,
- How the `ak.TimeseriesForecaster` API works,
- Use of `lookback`, `max_trials`, a cap on epochs, and random seeds, and
- How to train, evaluate, and export a model using AutoKeras.

This notebook is meant to document the **AutoKeras tool itself**, not the project implementation.

---

#### What this notebook covers

- Verifies the TensorFlow and AutoKeras installation and device availability.
- Loads the `spy_volatility_timeseries_2005_2025.csv` dataset for demonstration purposes.
- Creates an `ak.TimeseriesForecaster` with a very small search budget (`max_trials` and `epochs` kept small).
- Trains models across 5 random seeds (`1, 6, 7, 9, 42`) and computes mean squared error (MSE) loss on validation data for each seed.
- Saves MSE and validation loss across epochs for each seed to CSV. 
- Evaluates the trained model on a test set and records test MSE for each seed.
- Plots training and validation loss across epochs for the best seed.
- Builds a 22-day sliding window across `x_test` and uses the best overall Keras model's `predict()` method to generate next-day volatility forecasts.
- Plots a comparison of the best model's next-day volatility forecasts against actual values.
- Exports the best discovered architecture as a standard Keras model.

---

#### Key AutoKeras functionality demonstrated

- `ak.TimeseriesForecaster`
    - Automatically performs neural architecture search (NAS).
    - Tries multiple GRU and LSTM-based recurrent neural network architectures and tunes hyperparameters.
    - Selects the best model based on validation performance.
- `fit()` / `evaluate()`
    - Standard training and evaluation workflow.
- `export_model()`
    - Converts the best AutoKeras architecture into a reusable `tf.keras.Model`.

---

#### Design notes

- Training uses **few `max_trials` and epochs** so the notebook runs quickly on CPU.
- Accuracy is not the objective here — demonstrating **correct API usage** is.

---

### 2.2 `autokeras.example.ipynb` – Main Docker Experiment

This is the core experimental pipeline designed to run inside Docker.

It performs the following steps in order:

1. Data loading: Loads daily SPY ETF prices (2005–2025) and range-based volatility from `data/spy_volatility_timeseries_2005_2025.csv`.
2. Feature preparation and walk-forward splitting: Computes `log_GK_variance` and builds three chronological expanding folds testing on 2020–2021, 2022–2023, and 2024–2025 (holding out the last 20% of each pre-test window for validation and fitting scalers strictly on training data).
3. Econometric baselines: Evaluates Persistence, 22-Day Moving Average, and HAR Regression across all three folds using test RMSE (log volatility) and QLIKE loss.
4. Experiment A (Walk-forward forecast evaluation): Runs `ak.TimeseriesForecaster` (`max_trials = 10`, `epoch_cap = 20`, `lookback = 22`) across 5 random seeds (`1, 6, 7, 9, 42`), compares results against the three baselines, and plots actual vs. predicted volatility trajectories.
5. Experiment B (Search budget trade-offs): Evaluates `max_trials` budgets of `5`, `10`, and `20` across 5 seeds on Fold 3 (2024–2025), plotting RMSE versus search time and comparing forecast trajectories across budgets.
6. Conclusions and future work: Summarizes accuracy-vs.-runtime findings, validation-overfitting behavior at higher trial budgets, and next steps.

Running the full search across all experiments from scratch takes a few hours on CPU. To inspect tables and regenerate plots without re-running the searches, use the `autokeras_utils.py` loader helpers (`load_experimentA_results()` and `load_experimentB_results()`) to read the saved CSV outputs from `time_series_forecaster_ex/`.

---

## 3. Dataset and Data Setup

### 3.1 Dataset Source

- Data consists of SPY ETF daily prices from 2005 to 2025 downloaded using [yfinance](https://github.com/ranaroussi/yfinance), and saved to a CSV found at `data/spy_volatility_timeseries_2005_2025.csv` within this project.
- `Log_return` and `GK_variance` were computed and added to the data file using `Open`, `High`, `Low`, and `Close` prices:
  - `Log_return`: Daily logarithmic price return, measuring the day-over-day relative price change.
  - `GK_variance`: Garman-Klass range-based variance estimator computed from daily `Open`, `High`, `Low`, and `Close` (OHLC) prices to capture intraday volatility.
- The volatility time series includes `Date` as the index along with 6 columns: `Open`, `High`, `Low`, `Close`, `Log_return`, and `GK_variance`.
- The function `build_volatility_timeseries()` in `autokeras_utils.py` can be called to re-create the time series inside the Docker container.

### 3.2 Quick Data Sanity Check in Python (Docker)

Inside the container, you can load the dataset and inspect its summary statistics with:

```python
import autokeras_utils as utils

spy_df = utils.load_volatility_timeseries()
```
---

## 4. How to Run Everything in Docker

You only need Docker and the local dataset. No Conda, no manual pip juggling.

### Step 1 - Navigate to the project directory
From the root of the repository, go to the project directory:
```bash
cd class_project/data605/Fall2026/projects/UmdTask599_DATA605_Fall2026_AutoKeras_Project_Description
```

### Step 2 – Build the Docker image
From the project directory:
```bash
./docker_build.sh
``` 

This uses `Dockerfile` and installs required versions of all packages (Python 3.10, TensorFlow/Keras 2.10.1, AutoKeras 1.1.0, etc.).

### Step 3 – Start JupyterLab inside the container
From the same project directory:
```bash
./docker_jupyter.sh
``` 

This:
- Starts a container named `umd_project_umdtask599_data605_fall2026_autokeras_project_description.jupyter`,
- Launches JupyterLab on port 8888, and
- Prints the local JupyterLab URL in the terminal.
Open the `http://127.0.0.1:8888/...` or `http://localhost:8888/...` link in your browser.

### Step 4 – Run the notebooks

Inside the Jupyter interface:

1. Run `autokeras.API.ipynb`
- Verifies imports and loads `data/spy_volatility_timeseries_2005_2025.csv`
- Runs `ak.TimeseriesForecaster` with a small search budget to demonstrate the API workflow
- Saves trial checkpoints, training histories, and Keras model to `time_series_forecaster_api/`
- Saves loss and forecast plots to `plots/`

2. Run `autokeras.example.ipynb`
- Evaluates the three volatility baselines (Persistence, 22-Day Moving Average, and HAR Regression)
- Runs Experiment A (walk-forward forecasts across 3 folds and 5 seeds) and Experiment B (search budget trade-offs for `max_trials = 5, 10, 20`)
- Saves all run metrics, predictions, checkpoints, and exported models to `time_series_forecaster_ex/`
- Saves trade-off and forecast comparison figures to `plots/`

---

## 5. Outputs & Models

### 5.1 Outputs from `autokeras.API.ipynb`

After running the demo notebook in Docker, you should see:
```
time_series_forecaster_api/
├── seed_1/                            # checkpoints and best model for seed 1
├── seed_6/                            # checkpoints and best model for seed 6
├── seed_7/                            # checkpoints and best model for seed 7
├── seed_9/                            # checkpoints and best model for seed 9
├── seed_42/                           # checkpoints and best model for seed 42
└── seed_*_history.csv                 # training/validation loss history over epochs for each seed
```
The directories for each seed contain the KerasTuner checkpoints and exported best model for that seed, alongside 5 `seed_*_history.csv` files (`*` in `[1, 6, 7, 9, 42]`).

Plots:
```
plots/
├── api_TestActualVPredVolatility_BestSeed_9.png
└── api_TrainVal_LossOverEpochs_BestSeed_9.png
```

### 5.2 Outputs from `autokeras.example.ipynb`

After running the main experiment notebook in Docker, you should see:
```
time_series_forecaster_ex/
├── Fold_*_trials10_seed*/             # 15 sub-directories for Experiment A (max_trials = 10)
├── Fold_3_2024-2025_trials5_seed*/    # 5 sub-directories for Experiment B (max_trials = 5)
├── Fold_3_2024-2025_trials20_seed*/   # 5 sub-directories for Experiment B (max_trials = 20)
├── Fold_*_history.csv                 # per-run training/validation loss histories
├── expA_*.csv                         # Experiment A run metrics, fold summaries, and predictions
└── expB_*.csv                         # Experiment B run metrics, trade-off summaries, and predictions
```
Each `Fold_*` sub-directory contains the KerasTuner checkpoints and exported best model for that fold, `max_trials` budget, and seed:
- `Fold_*_trials10_seed*`: created for folds in `[1_2020-2021, 2_2022-2023, 3_2024-2025]` and seeds in `[1, 6, 7, 9, 42]`
- `Fold_3_2024-2025_trials5_seed*`: created for fold `3_2024-2025` and seeds in `[1, 6, 7, 9, 42]`
- `Fold_3_2024-2025_trials20_seed*`: created for fold `3_2024-2025` and seeds in `[1, 6, 7, 9, 42]`

Plots (five additional figures are saved to `plots/`):
```
plots/
├── api_TestActualVPredVolatility_BestSeed_9.png
├── api_TrainVal_LossOverEpochs_BestSeed_9.png
├── ex_ExperimentA_Forecast_Fold_1_2020-2021.png
├── ex_ExperimentA_Forecast_Fold_2_2022-2023.png
├── ex_ExperimentA_Forecast_Fold_3_2024-2025.png
├── ex_ExperimentB_Forecast_MaxTrials5_10_20.png
└── ex_ExperimentB_RMSEvsSearchTime_MaxTrials5_10_20.png
```

---

## 6. Key References

- **AutoKeras (v1.1.0):** Keras Team. *AutoKeras GitHub Repository (Release 1.1.0)*. https://github.com/keras-team/autokeras/tree/1.1.0
- **AutoKeras Paper:** Jin, H., Chollet, F., Song, Q., & Hu, X. (2023). AutoKeras: An AutoML Library for Deep Learning. *Journal of Machine Learning Research*, 24(6), 1–6. https://www.jmlr.org/papers/volume24/20-1355/20-1355.pdf
- **HAR Volatility Model:** Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics*, 7(2), 174–196. https://doi.org/10.1093/jjfinec/nbp001
- **QLIKE Loss & Volatility Evaluation:** Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256. https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf
- **Range-Based Volatility Estimators (Garman-Klass):** Portfolio Optimizer. (2023, September 20). *Range-Based Volatility Estimators: Overview and Examples of Usage*. https://portfoliooptimizer.io/blog/range-based-volatility-estimators-overview-and-examples-of-usage/#garman-klass-volatility-estimator

*For full implementation and documentation references, see `autokeras.example.ipynb`.*


