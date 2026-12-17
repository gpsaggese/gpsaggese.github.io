# Sentiment Analysis of Financial News with NLTK

- Classify financial news headlines as negative, neutral, or positive
- Compare a lexicon-based analyzer (VADER) with classifiers trained on labeled
  headlines
- Follow Project 2 of the
  [NLTK project description](../../../../project_descriptions/MSML610/NLTK_Project_Description.md)

## Quick Start

- Requirements: Git and a running Docker engine, e.g., Docker Desktop
- Clone the repository with its submodule, and go to the project directory:

  ```bash
  > git -c url."https://github.com/".insteadOf=git@github.com: clone --recursive https://github.com/gpsaggese/gpsaggese.github.io.git umd_classes1
  > cd umd_classes1/class_project/msml610/Fall2026/projects/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News
  ```

  - The `-c` option downloads the submodule through HTTPS, so no SSH key is needed

- Build the Docker image:

  ```bash
  > ./docker_build.sh
  ```

  - The script ends with `SUCCESS`, and saves the versions of the packages in
    `docker_build.version.log`

- Start Jupyter in the container:

  ```bash
  > ./docker_jupyter.sh
  ```

- Open the address printed by the script, and run the notebooks in this order:
  1. `*.API.ipynb`: the NLTK functions on a few headlines
  2. `*.example.ipynb`: the full experiment on the dataset

- The notebooks download the dataset and the NLTK data, so they need an Internet
  connection
  - No Kaggle account is needed
- For the other Docker commands see `docker_scripts.README.md`

## Project Files

- The names of the notebooks and of the utils module start with the name of the
  project directory

| File | Content |
| :--- | :--- |
| `*.API.ipynb` | Tokenization, lemmatization, `FreqDist`, VADER, and Naive Bayes |
| `*.example.ipynb` | Experiment, plots, error analysis, and leakage checks |
| `*.API.py`, `*.example.py` | Jupytext copies of the notebooks |
| `*_utils.py` | Data, preprocessing, models, evaluation, and plots |
| `test/test_financial_sentiment_utils.py` | Unit tests of the utils module |
| `test/test_docker_nltk_sentiment.py` | Build the image and run both notebooks |
| `requirements.txt` | Python packages with fixed versions |
| `paper/` | Research paper |

## Dataset

- The project uses the
  [Financial PhraseBank dataset](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)
  with 4,846 labeled headlines
- The cleaning leaves 4,836 headlines
  - It removes the headlines that have two different labels
  - It keeps one copy of the other repeated headlines
- The split is stratified, with a fixed random seed

| Split | Headlines |
| :--- | ---: |
| Training | 3,868 |
| Test | 968 |
| Total | 4,836 |

## Methods

| Model | Input | Training |
| :--- | :--- | :--- |
| Majority-class baseline | None | Most frequent label |
| VADER | Raw headline | None, it uses a lexicon |
| NLTK `NaiveBayesClassifier` | Presence of the preprocessed words | Labeled headlines |
| Logistic Regression | TF-IDF of single words and pairs | Labeled headlines |
| Linear SVM | TF-IDF of single words and pairs | Labeled headlines |
| Tuned Linear SVM | TF-IDF, with tuned parameters | Grid search with 5 folds |

- The preprocessing for Naive Bayes uses NLTK
  - Tokenize and lowercase
  - Remove the numbers, the punctuation, and the stopwords, but keep the negations
  - Lemmatize with WordNet
- The grid search uses only the training data
- The metrics are accuracy and macro F1
  - Macro F1 gives the same weight to each class, so it is the main metric for this
    imbalanced dataset

## Results

- All the models are evaluated on the same 968 test headlines

| Model | Accuracy | Macro F1 |
| :--- | ---: | ---: |
| Tuned Linear SVM | 78.82% | 0.7427 |
| Linear SVM | 77.58% | 0.7307 |
| Logistic Regression | 77.07% | 0.7275 |
| Naive Bayes | 65.08% | 0.6146 |
| VADER | 54.44% | 0.4947 |
| Majority-class baseline | 59.40% | 0.2484 |

- The tuned Linear SVM has the highest accuracy and macro F1
- VADER has a lower accuracy than the baseline, but a higher macro F1
  - A general lexicon can miss the meaning of financial statements

### Leakage Check

- No test headline is also in the training data, after normalizing case and
  whitespace
- Nine test headlines are near-duplicates of a training headline
- Without them the tuned Linear SVM has 78.73% accuracy and 0.7424 macro F1, so
  their effect on the results is small

## Tests

- Run the unit tests of the utils module inside the container, from the
  project directory:

  ```bash
  > PROJECT_DIR=/git_root/$(git rev-parse --show-prefix)
  > ./docker_cmd.sh "pytest ${PROJECT_DIR}test/test_financial_sentiment_utils.py"
  ```

- Run both notebooks from top to bottom inside the container:

  ```bash
  > ./docker_cmd.sh "cd $PROJECT_DIR && jupyter nbconvert --execute --to html --output-dir /tmp *.ipynb"
  ```

## Limitations

- The dataset has short headlines and not full articles, and few of them are negative
- The results come from one split of one dataset, so they do not show how the models
  work on other sources or time periods
- The project classifies sentiment, and does not predict prices or returns
