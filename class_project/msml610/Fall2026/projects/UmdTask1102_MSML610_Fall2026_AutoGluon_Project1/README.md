# AutoGluon Tutorial: Predicting NYC Airbnb Prices

Learn AutoGluon's automated machine learning (AutoML) workflow by training models to predict NYC Airbnb nightly prices. The tutorial includes an introduction to the AutoGluon API and a hands-on example using real Airbnb listings, covering automated feature engineering, model training, evaluation, model comparison, and saving and loading models.

**Tech Stack:** Python 3.11, AutoGluon 1.6.3, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, JupyterLab, Docker

## Learning Objectives

In this 60-minute tutorial, you will learn how to:

- Define a tabular regression problem using AutoGluon.
- Train a predictor, generate predictions, and evaluate MAE, RMSE, and R².
- Compare candidate models using validation and test results.
- Compare AutoGluon with a Linear Regression baseline using equivalent input features.
- Interpret permutation feature importance and investigate feature selection.
- Save and reload a trained predictor.

## Key Results

### NYC Airbnb Price Prediction

The following results are from the recorded execution of both notebooks in the course Docker environment. Training times and results may vary when the notebooks are rerun.

After filtering the original 48,895 listings, 19,630 observations remained. The data was split into 15,704 training observations and 3,926 held-out test observations.

| Model | Test MAE ($) | Test RMSE ($) | Test R² |
|---|---:|---:|---:|
| AutoGluon (with listing titles) | **42.19** | **83.21** | **0.56** |
| AutoGluon (without listing titles) | 46.38 | 89.34 | 0.49 |
| Linear Regression | 57.60 | 99.74 | 0.36 |

AutoGluon reduced test MAE by 19.5% compared with Linear Regression when both approaches used the same input features. The AutoGluon experiment with listing titles achieved a 9.0% lower MAE than the experiment without them.

AutoGluon generated 564 processed features from 11 original input features when listing titles were included. The number of text-derived features was automatically reduced during preprocessing due to available memory constraints.

Both AutoGluon predictors used the `medium` preset and a 300-second training time limit. Training took approximately 301 seconds with listing titles and 62 seconds without them. The predictors used the same training and test observations, although different candidate models completed training within the time budget. The comparison therefore reflects the performance of the two time-constrained workflows rather than an isolated measurement of the effect of title text.

### AutoGluon API Demonstration

The introductory notebook uses 240 synthetic observations (192 training and 48 test observations) to demonstrate the API without an external dataset. In the recorded run, seven base models and a weighted ensemble completed training. The best validation model, `WeightedEnsemble_L2`, achieved a validation MAE of $15.30. The synthetic example is intended to demonstrate the workflow rather than benchmark real Airbnb prices.

## Repository Structure

```text
UmdTask1102_MSML610_Fall2026_AutoGluon_Project1/
├── autogluon.API.ipynb      # AutoGluon API introduction
├── autogluon.example.ipynb  # Airbnb price prediction tutorial
├── Dockerfile              # Course-template Docker environment
├── requirements.txt        # Python dependencies
├── docker_build.sh         # Build the Docker image
├── docker_jupyter.sh       # Launch JupyterLab
├── docker_name.sh          # Docker image configuration
├── docker_bash.sh
├── docker_clean.sh
├── docker_cmd.sh
├── docker_exec.sh
├── docker_push.sh
├── run_jupyter.sh          # Start JupyterLab inside the container
├── version.sh              # Report package versions
├── bashrc
├── etc_sudoers
├── .dockerignore
├── .gitignore
├── in_60_mins.AutoGluon_Airbnb.md  # Tutorial blog
└── README.md
```

The dataset and generated model artifacts are stored locally under `data/` and `AutogluonModels/`, respectively, and are not committed to the repository. The build script also generates a version log.

## Requirements

- Git and a local checkout of the course repository.
- Docker Engine or Docker Desktop with a running Docker daemon.
- A Bash terminal (Linux, macOS, or WSL on Windows). Windows users should enable Docker Desktop's WSL integration and keep the course repository in the Linux filesystem.
- Sufficient memory and disk space for the image, dataset, and generated models (10 GB of free disk space recommended).

The Docker image provides Python 3.11 and the required packages. A GPU and a separate local Python installation are not required. The course Docker environment was tested using Ubuntu WSL and Docker Desktop.

## Setup and Execution

### 1. Open the Project Directory

From the root of your course repository checkout, run:

```bash
cd class_project/msml610/Fall2026/projects/UmdTask1102_MSML610_Fall2026_AutoGluon_Project1
```

Run the remaining commands from this directory. The build script uses the shared `class_project/project_template` utilities in the course repository.

### 2. Download the Dataset

Download `AB_NYC_2019.csv` from [New York City Airbnb Open Data on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).

```bash
mkdir -p data
```

Place the downloaded CSV at `data/AB_NYC_2019.csv`. This step is only required for the Airbnb example notebook; the API notebook generates its own dataset.

### 3. Build the Docker Image

Ensure Docker is running, then execute:

```bash
./docker_build.sh
```

The script builds the image `gabebekele/msml610_autogluon_project1` using the course Docker template and project dependencies.

To verify the main model dependencies:

```bash
docker run --rm gabebekele/msml610_autogluon_project1 \
    python -c "import autogluon.tabular, lightgbm, catboost, xgboost; print('All model dependencies imported successfully')"
```

### 4. Launch JupyterLab

```bash
./docker_jupyter.sh
```

Open the `http://127.0.0.1:8888/lab` URL containing the authentication token printed in the terminal. Use the localhost URL rather than the container's internal hostname. Keep the terminal open while working in JupyterLab.

The project directory is mounted at `/workspace`, so notebook changes and generated models persist locally. The project-specific Jupyter scripts do not require the shared `helpers_root` submodule.

Alternatively, the following direct Docker command launches the same environment:

```bash
docker run --rm -it \
    -p 127.0.0.1:8888:8888 \
    -v "$PWD:/workspace" \
    -w /workspace \
    gabebekele/msml610_autogluon_project1 \
    jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

### 5. Run the Notebooks

Start with [`autogluon.API.ipynb`](autogluon.API.ipynb), followed by [`autogluon.example.ipynb`](autogluon.example.ipynb). Run the cells in order or select **Kernel → Restart Kernel and Run All Cells**. Review the outputs and complete the checkpoint questions as you progress through the tutorial.

Press `Ctrl+C` in the terminal and confirm shutdown when finished. The container is removed, but local files and the Docker image remain available.

## Notebook Walkthrough

### 1. [AutoGluon API Introduction](autogluon.API.ipynb) (approximately 20 minutes)

The API notebook introduces the main methods used throughout the tutorial:

| API | Purpose |
|---|---|
| `TabularPredictor()` | Define the target, prediction task, evaluation metric, and save path. |
| `.fit()` | Train candidate models and construct an ensemble. |
| `.predict()` | Generate predictions for unseen observations. |
| `.evaluate()` | Calculate prediction performance on labeled data. |
| `.leaderboard()` | Compare individual models and ensembles. |
| `.feature_importance()` | Calculate permutation feature importance. |
| `TabularPredictor.load()` | Reload a saved predictor. |

The example generates synthetic nightly prices based on room type, borough, and random noise, with minimum nights included as an additional input feature. It concludes with a model-reloading demonstration and checkpoint questions.

### 2. [NYC Airbnb Hands-on Example](autogluon.example.ipynb) (approximately 40 minutes)

The second notebook applies the same workflow to real data through ten lessons:

1. Load and inspect the dataset.
2. Clean the data and create a reproducible train/test split.
3. Train an AutoGluon regression model.
4. Generate predictions and evaluate model performance.
5. Interpret permutation feature importance.
6. Compare AutoGluon with a Linear Regression baseline under equivalent input features.
7. Analyze mean and median prices by borough and room type.
8. Examine pricing patterns associated with amenities mentioned in listing titles.
9. Experiment with a different set of input features.
10. Review the methods, findings, and limitations.

## Modeling Approach

### Data Preparation

The prediction target is `price`, measured in US dollars per night. The tutorial retains listings with nightly prices between $15 and $1,000, availability of at least 52 days per year, and a non-missing `reviews_per_month` value.

Missing listing titles are filled with `No Name`. Identifiers, host names, and last-review dates are removed. The resulting dataset is split into 80% training data and 20% test data using a random seed of 42, with an explicit check that the two sets do not overlap.

### Model Training and Comparison

Three approaches are evaluated:

- **AutoGluon with listing titles:** Uses numerical, categorical, and text features.
- **AutoGluon without listing titles:** Removes the `name` column for a controlled comparison with Linear Regression.
- **Linear Regression:** Uses the same input columns as the controlled AutoGluon predictor. Its scikit-learn pipeline applies median imputation, Min-Max scaling, and one-hot encoding. Preprocessing is fitted on training data only.

The Linear Regression baseline explicitly scales numerical features. AutoGluon instead receives unscaled inputs and handles feature preprocessing internally, which is appropriate for the tree-based models used in this tutorial. Both approaches use the same original input columns in the controlled comparison.

All AutoGluon predictors use `presets="medium"` and `excluded_model_types=["NN_TORCH", "FASTAI"]`. The API demonstration has a 90-second training limit; each Airbnb predictor has a 300-second limit.

### Evaluation and Interpretation

| Metric | Description |
|---|---|
| MAE | Average absolute prediction error in dollars. Lower is better. |
| RMSE | Prediction error that places greater weight on larger mistakes. Lower is better. |
| R² | Performance relative to predicting the mean target value. Higher is better. |

AutoGluon reports MAE-based scores as negative values so that higher scores indicate better performance. The results tables use conventional positive MAE and RMSE values.

Use validation results to select models and make feature or hyperparameter changes. Reserve test data for final evaluation. For the feature-selection exercise, use a fixed validation split within the training data when comparing alternatives, rather than repeatedly selecting features based on test MAE.

Permutation feature importance measures how much predictive performance changes when individual feature values are shuffled. It does not establish causality, and correlated features can affect the rankings.

## Reproducibility and Model Dependencies

The environment includes LightGBM, CatBoost, XGBoost, Random Forest, and Extra Trees. PyTorch and FastAI are intentionally omitted to reduce dependencies, and their neural network model types are excluded from training. AutoGluon may still print PyTorch or CUDA availability warnings during hardware checks.

The Docker configuration is based on the MSML610 course project template. Python 3.11 is retained for consistency with the tested environment, and `libgomp1` is included to support the model dependencies. The course image was successfully built using `docker_build.sh`, and both notebooks were executed in that image using the direct Docker launch procedure. The project-specific Jupyter scripts use the same launch configuration to avoid the unavailable `helpers_root` submodule commit, retain token authentication, and restrict host access to localhost. Other auxiliary Docker scripts are retained from the course template and are not needed to execute the tutorial.

Model artifacts are saved locally under `AutogluonModels/`. Use a distinct save path for each new experiment to avoid overwriting earlier results. Restarting a notebook kernel does not delete saved predictors.

Although the train/test split uses a fixed random seed, exact model results are not guaranteed to be identical across runs. AutoGluon adjusts feature generation and model training based on available memory, CPU resources, and the specified time limit.

## Troubleshooting

| Issue | Solution |
|---|---|
| Docker command not found in WSL | Enable Docker Desktop integration for your WSL distribution. |
| Container hostname URL does not open | Use `127.0.0.1` with the mapped host port and token. |
| Dataset not found | Verify that `data/AB_NYC_2019.csv` exists relative to the project folder. |
| Port 8888 already in use | Stop any existing project Jupyter container, then run `JUPYTER_PORT=8889 ./docker_jupyter.sh` and open the localhost URL using port 8889 and the printed token. |
| Existing model path warning | Use a new predictor path if you need to preserve the previous model artifacts. |
| A candidate model is skipped | Inspect the training log for dependency, memory, or time-limit issues. |
| Dependencies changed | Run `./docker_build.sh` again and launch a new container. |
| Insufficient memory or disk space | Free local resources or adjust Docker/WSL resource limits. |

## Limitations

- The dataset contains 2019 listings and does not represent current NYC Airbnb prices.
- The filtering criteria exclude some listings and limit the population to which the findings apply.
- Listing titles may mention nearby facilities or descriptive terms rather than actual property amenities.
- The time-constrained model comparisons depend on available hardware and candidate model completion.
- Feature importance and descriptive pricing differences should not be interpreted as causal relationships.

## Course Contribution

This tutorial was developed by Gabriel Bekele for MSML610 (Advanced Machine Learning), Fall 2026, at the University of Maryland and adapted from my earlier Airbnb price prediction project.

- [Official AutoGluon Project Description](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/project_descriptions/MSML610/AutoGluon_Project_Description.md) — Project 1: Predicting Airbnb Nightly Prices.
- [Project Issue #1102](https://github.com/gpsaggese/gpsaggese.github.io/issues/1102) — Group 37.
- [Initial Pull Request #988](https://github.com/gpsaggese/gpsaggese.github.io/pull/988) — merged into the course repository.
- [Standalone Project Repository](https://github.com/gabebekele/autogluon-tutorial).

This version contains the course-specific Docker setup and updated tutorial documentation.

## References

- [AutoGluon Documentation](https://auto.gluon.ai/stable/)
- [AutoGluon Tabular Essentials](https://auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html)
- [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
