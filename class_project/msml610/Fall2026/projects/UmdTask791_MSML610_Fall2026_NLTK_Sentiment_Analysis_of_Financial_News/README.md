
# Financial News Sentiment Analysis Using NLTK and Machine Learning

## Project Overview

This MSML610 project studies sentiment classification in financial news headlines. The goal is to classify headlines as positive, negative, or neutral and compare traditional machine learning methods with a lexicon-based sentiment approach.

The project uses the Financial PhraseBank dataset and evaluates models using accuracy and macro F1-score. The main focus is to understand how different text representations and classification methods perform on financial language.

## Dataset

The Financial PhraseBank dataset contains 4,836 labeled financial news headlines used in this project.

The data was divided using a stratified 80/20 split:

| Split | Headlines |
| --- | ---: |
| Training | 3,868 |
| Testing | 968 |
| Total | 4,836 |

The three sentiment classes are positive, negative, and neutral.

## Methods

The project compares six approaches:

1. Majority-class baseline
2. VADER sentiment analysis
3. Multinomial Naive Bayes
4. TF-IDF with Logistic Regression
5. TF-IDF with Linear SVM
6. Tuned Linear SVM

The machine learning models use text features extracted from financial headlines. The tuned Linear SVM is evaluated using the same held-out test set as the other approaches.

## Results

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Majority-class baseline | 59.40% | 0.2484 |
| VADER | 54.44% | 0.4947 |
| Naive Bayes | 65.08% | 0.6146 |
| Logistic Regression | 77.07% | 0.7275 |
| Linear SVM | 77.58% | 0.7307 |
| Tuned Linear SVM | 78.82% | 0.7427 |

The tuned Linear SVM achieved the highest accuracy and macro F1-score among the evaluated approaches.

VADER performed less accurately than the trained machine learning models. This suggests that a general sentiment lexicon may have difficulty interpreting some financial headlines.

## Data Leakage Check

The project also examines possible overlap between training and testing headlines.

No exact matches were found after normalizing the headlines. Nine possible near-duplicate cases were identified.

After excluding these cases from the test set, the tuned model achieved:

- Accuracy: 78.73%
- Macro F1-score: 0.7424

The small difference suggests that these possible near-duplicates did not substantially affect the reported performance.

## Project Files

The project directory contains:

- `*.API.ipynb`: Notebook for API exploration.
- `*.example.ipynb`: Main sentiment analysis experiments and results.
- `*_utils.py`: Reusable text processing and evaluation functions.
- `test/`: Unit tests for the utility functions.
- `Dockerfile`: Container configuration.
- `requirements.txt`: Python dependencies.
- `docker_build.sh`: Script for building the project container.
- `docker_jupyter.sh`: Script for launching Jupyter.
- `docker_scripts.README.md`: General Docker setup documentation.

## Requirements

The project uses Python and the following packages:

- nltk
- scikit-learn
- kagglehub
- ipywidgets
- matplotlib
- numpy
- pandas
- seaborn
- tqdm

The main experiments are provided in Jupyter notebooks.

## Running the Project

Clone the repository and navigate to the project directory.

From the repository root, set the project path:

```bash
PROJECT_DIR="class_project/msml610/Fall2026/projects/UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News"
cd "$PROJECT_DIR"
```

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch Jupyter Lab:

```bash
jupyter lab
```

Open the notebook ending in `.example.ipynb` and execute its cells in order.

The notebook retrieves the dataset through the configured data-loading workflow. Internet access may be required for the initial download.

### Docker

The project includes Docker configuration and scripts inherited from the course template.

For the detailed container setup and available commands, refer to `docker_scripts.README.md`.

On macOS, the course scripts may select Apple's container engine by default. To request Docker Desktop explicitly, set:

```bash
export DOCKER_ENGINE=docker
```

Container execution will be verified separately as part of the final reproducibility checks.

## Testing

The utility functions have unit tests covering headline cleaning, normalization, evaluation, and model comparison.

From the project directory, run:

```bash
python -m unittest discover -s test -p "test_financial_sentiment_utils.py" -v
```

Seven unit tests passed during Phase 2 development.

## Limitations

The dataset is relatively small and contains labeled financial headlines rather than full articles.

The results reflect performance on the selected train and test split. They do not establish how well the models would perform on financial news collected in a different period or from another source.

The project focuses on three-class sentiment classification. It does not attempt to predict stock prices or investment returns.

## Conclusion

The experiments show that traditional machine learning methods can provide useful results for financial headline sentiment classification.

Among the tested approaches, the tuned Linear SVM performed best, achieving 78.82% accuracy and a macro F1-score of 0.7427.

Future work could explore additional financial datasets, alternative text representations, and evaluation on news from different time periods.
