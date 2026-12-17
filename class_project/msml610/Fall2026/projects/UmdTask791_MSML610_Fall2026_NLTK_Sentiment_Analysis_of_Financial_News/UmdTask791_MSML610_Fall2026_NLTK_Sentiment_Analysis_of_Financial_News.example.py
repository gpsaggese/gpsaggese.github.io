# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # NLTK: sentiment analysis of financial news
#
# - This notebook classifies financial news headlines as negative, neutral, or
#   positive, and compares a lexicon-based analyzer with trained classifiers
# - The pedagogical arc:
#   - Load, clean, and split the Financial PhraseBank dataset
#   - Set a majority-class baseline
#   - Apply VADER, which needs no training
#   - Train the NLTK Naive Bayes classifier, and inspect its words
#   - Train TF-IDF models with Logistic Regression and a Linear SVM
#   - Check for leakage between training and test data
#   - Compare all the models on the same test set
# - The NLTK functions are introduced in the paired `*.API.ipynb` notebook
# - References:
#   - [Financial news dataset](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)
#   - [NLTK documentation](https://www.nltk.org/)

# %%
# %load_ext autoreload
# %autoreload 2

import logging

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC

# %%
import helpers.hnotebook as hnotebook

import UmdTask791_MSML610_Fall2026_NLTK_Sentiment_Analysis_of_Financial_News_utils as utils

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # Part 1: Dataset

# %% [markdown]
# ## Cell 1.1: Load the headlines
#
# - The dataset is downloaded from Kaggle, and no account is needed
# - Each row has a headline and the sentiment assigned by human annotators

# %%
# Download the NLTK resources and the dataset.
utils.download_nltk_resources()
headlines_df = utils.load_headlines()
print("headlines_df.shape=", headlines_df.shape)
display(headlines_df.head())

# %% [markdown]
# ## Cell 1.2: Check the data quality

# %%
# Count the missing values and the repeated headlines.
print("missing values=", headlines_df.isnull().sum().sum())
print("repeated headlines=", headlines_df["headline"].duplicated().sum())
# Outcome: there are no missing values, but a few headlines are repeated.

# %%
# Show the headlines that appear with two different labels.
conflicting_headlines = utils.find_conflicting_headlines(headlines_df)
is_conflicting = headlines_df["headline"].isin(conflicting_headlines)
display(headlines_df[is_conflicting])
# Outcome: the annotators disagreed on two headlines.

# %% [markdown]
# ## Cell 1.3: Clean the data
#
# - Remove the headlines with conflicting labels, since the correct label is unknown
# - Keep one copy of the other repeated headlines

# %%
# Clean the dataset.
clean_df = utils.clean_dataset(headlines_df)
print("original headlines=", len(headlines_df))
print("clean headlines=", len(clean_df))
print("removed headlines=", len(headlines_df) - len(clean_df))

# %% [markdown]
# ## Cell 1.4: Sentiment distribution

# %%
# Plot the number of headlines of each sentiment.
utils.plot_sentiment_distribution(clean_df["sentiment"], figsize=(8, 5))

# %% [markdown]
# - The classes are imbalanced
#   - About 59% of the headlines are neutral
#   - Only about 12% are negative
# - A model can reach a high accuracy by predicting only the neutral class
# - For this reason the models are compared by macro F1, which gives the same weight
#   to each class, together with the accuracy

# %% [markdown]
# ## Cell 1.5: Split into training and test data
#
# - The split is 80/20 and stratified, so both sets have the same class distribution
# - The random seed is fixed, so the results are reproducible

# %%
# Split the headlines.
X_train, X_test, y_train, y_test = utils.split_dataset(clean_df)
print("training headlines=", len(X_train))
print("test headlines=", len(X_test))

# %%
# Compare the class distribution of the two sets.
distribution_df = y_train.value_counts(normalize=True).to_frame("training")
distribution_df["test"] = y_test.value_counts(normalize=True)
display(distribution_df.round(4))

# %% [markdown]
# ## Cell 1.6: Most frequent words of each sentiment
#
# - The words are counted on the training data only, after the preprocessing
#   - Tokenize and lowercase
#   - Remove the stopwords, the numbers, and the punctuation
#   - Lemmatize

# %%
# Show the effect of the preprocessing on one headline.
sample_headline = "The company reported strong profits and rising shares."
print("tokens=", utils.preprocess_text(sample_headline))

# %%
# Plot the `FreqDist` of the words of each sentiment.
word_freqs = utils.get_word_freqs(X_train, y_train)
utils.plot_top_words(word_freqs, 15, figsize=(18, 6))

# %% [markdown]
# - The amounts ("eur", "mn", "million") and the results ("profit", "sale") are
#   frequent in both the negative and the positive headlines
#   - The same topics appear in good and bad news, so counting words is not enough
#   - The direction of the change is what separates the two classes
# - The neutral headlines use more general business words, e.g., "company", "share",
#   and "service"
# - "loss" is among the top words only for the negative headlines

# %% [markdown]
# # Part 2: Majority-Class Baseline

# %% [markdown]
# ## Cell 2.1: Predict the most frequent class
#
# - The baseline predicts the most frequent training label for every headline
# - Any useful model must have a higher macro F1

# %%
# Evaluate the baseline, and collect the metrics of each model in `results`.
results = {}
baseline_predictions = utils.predict_majority_class(y_train, len(y_test))
results["Majority Baseline"] = utils.evaluate_predictions(
    y_test, baseline_predictions
)
print("majority class=", baseline_predictions[0])
print("metrics=", results["Majority Baseline"])

# %%
# Plot the confusion matrix of the baseline.
utils.plot_confusion_matrix(
    y_test, baseline_predictions, "Majority baseline", figsize=(7, 5)
)

# %% [markdown]
# - All the predictions are in the neutral column
# - The accuracy is 59.40% because most headlines are neutral
# - The macro F1 is only 0.2484, since the baseline never finds a negative or a
#   positive headline

# %% [markdown]
# # Part 3: VADER

# %% [markdown]
# ## Cell 3.1: Score the test headlines
#
# - VADER is a lexicon-based analyzer, so it needs no training
# - The compound score is converted into a label
#   - `positive` if the score is at least 0.05
#   - `negative` if the score is at most -0.05
#   - `neutral` otherwise

# %%
# Evaluate VADER on the test headlines.
vader_predictions = utils.predict_vader(X_test)
results["VADER"] = utils.evaluate_predictions(y_test, vader_predictions)
print("metrics=", results["VADER"])

# %%
# Show the metrics of each class.
display(utils.build_classification_report(y_test, vader_predictions).round(2))

# %%
# Plot the confusion matrix of VADER.
utils.plot_confusion_matrix(y_test, vader_predictions, "VADER", figsize=(7, 5))

# %% [markdown]
# - VADER has a lower accuracy than the baseline (54.44% and 59.40%), but a higher
#   macro F1 (0.4947 and 0.2484)
# - It finds only 38 of the 121 negative headlines
# - It labels 241 neutral headlines as positive
# - The lexicon was built for general text, so it can miss the meaning of financial
#   statements

# %% [markdown]
# # Part 4: NLTK Naive Bayes

# %% [markdown]
# ## Cell 4.1: Train on bag-of-words features
#
# - The features of a headline are the preprocessed words that it contains
# - The classifier learns how likely each word is in each class

# %%
# Train the classifier on the training headlines.
nb_classifier = utils.train_naive_bayes(X_train, y_train)
print("labels=", nb_classifier.labels())

# %%
# Evaluate the classifier on the test headlines.
nb_predictions = utils.predict_naive_bayes(nb_classifier, X_test)
results["Naive Bayes"] = utils.evaluate_predictions(y_test, nb_predictions)
print("metrics=", results["Naive Bayes"])

# %%
# Show the metrics of each class.
display(utils.build_classification_report(y_test, nb_predictions).round(2))

# %%
# Plot the confusion matrix of Naive Bayes.
utils.plot_confusion_matrix(
    y_test, nb_predictions, "Naive Bayes", figsize=(7, 5)
)

# %% [markdown]
# ## Cell 4.2: Most informative features
#
# - The likelihood ratio compares the class where a word is the most likely with the
#   class where it is the least likely

# %%
# Plot the words with the highest likelihood ratio.
features_df = utils.get_informative_features(nb_classifier, 20)
utils.plot_informative_features(features_df, figsize=(12, 8))

# %% [markdown]
# - Several words match the financial intuition
#   - "rose", "grew", and "increased" favor the positive class
#   - "decreased", "fell", and "loss" favor the negative class
# - Other words, such as "pm" and "item", have no clear link with the sentiment, so
#   the classifier also learns patterns that are specific to this dataset

# %% [markdown]
# ## Cell 4.3: Error analysis

# %%
# Show some of the headlines with a wrong prediction.
nb_errors_df = utils.get_misclassified(X_test, y_test, nb_predictions)
print("wrong predictions=", len(nb_errors_df), "out of", len(X_test))
display(nb_errors_df.head(10))

# %% [markdown]
# - Some headlines mix good and bad news
#   - E.g., "Sales fell abroad but increased in Finland" is neutral, but the
#     prediction is negative
# - Other headlines report a change through numbers
#   - E.g., an EBIT margin that goes from 1.4% to 5.1%
#   - The preprocessing removes the numbers, so this information is lost
# - Single words are not enough to capture the context of a headline

# %% [markdown]
# # Part 5: TF-IDF Classifiers

# %% [markdown]
# ## Cell 5.1: Logistic Regression
#
# - TF-IDF gives a higher weight to the words that are frequent in a headline and rare
#   in the dataset
# - The features are single words and pairs of words
# - The cross-validation uses only the training data

# %%
# Estimate the macro F1 with five-fold cross-validation.
lr_pipeline = utils.build_tfidf_pipeline(
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=utils.RANDOM_SEED,
    )
)
print(utils.cross_validate_macro_f1(lr_pipeline, X_train, y_train).round(4))

# %%
# Train on all the training data and evaluate on the test data.
lr_pipeline.fit(X_train, y_train)
lr_predictions = lr_pipeline.predict(X_test)
results["Logistic Regression"] = utils.evaluate_predictions(
    y_test, lr_predictions
)
print("TF-IDF features=", len(lr_pipeline["tfidf"].vocabulary_))
print("metrics=", results["Logistic Regression"])

# %%
# Show the metrics of each class.
display(utils.build_classification_report(y_test, lr_predictions).round(2))

# %%
# Plot the confusion matrix of Logistic Regression.
utils.plot_confusion_matrix(
    y_test, lr_predictions, "Logistic Regression", figsize=(7, 5)
)

# %% [markdown]
# - Logistic Regression reaches 77.07% accuracy and 0.7275 macro F1, more than the
#   baseline, VADER, and Naive Bayes
# - It makes fewer wrong negative predictions than Naive Bayes, but Naive Bayes finds
#   a larger share of the negative headlines
# - The cross-validation macro F1 is 0.7154, close to the test result

# %% [markdown]
# ## Cell 5.2: Linear SVM

# %%
# Estimate the macro F1 with five-fold cross-validation.
svm_pipeline = utils.build_tfidf_pipeline(
    LinearSVC(
        class_weight="balanced",
        random_state=utils.RANDOM_SEED,
        max_iter=5000,
    )
)
print(utils.cross_validate_macro_f1(svm_pipeline, X_train, y_train).round(4))

# %%
# Train on all the training data and evaluate on the test data.
svm_pipeline.fit(X_train, y_train)
svm_predictions = svm_pipeline.predict(X_test)
results["Linear SVM"] = utils.evaluate_predictions(y_test, svm_predictions)
print("metrics=", results["Linear SVM"])

# %%
# Show the metrics of each class.
display(utils.build_classification_report(y_test, svm_predictions).round(2))

# %%
# Plot the confusion matrix of the Linear SVM.
utils.plot_confusion_matrix(
    y_test, svm_predictions, "Linear SVM", figsize=(7, 5)
)

# %% [markdown]
# - The Linear SVM reaches 77.58% accuracy and 0.7307 macro F1, slightly more than
#   Logistic Regression
# - The most common error is a positive headline classified as neutral (85 cases)
# - The cross-validation macro F1 is 0.7285, close to the test result

# %% [markdown]
# ## Cell 5.3: Tune the Linear SVM
#
# - The grid search tries different features and regularization strengths
#   - `ngram_range`: single words, or single words and pairs
#   - `min_df`: minimum number of headlines that contain a word
#   - `C`: a small value means a stronger regularization
# - The parameters are selected by cross-validation on the training data, so the test
#   set is not used for the tuning

# %%
# Search for the parameters with the best cross-validation macro F1.
svm_param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2, 3],
    "classifier__C": [0.1, 1.0, 10.0],
}
svm_grid = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=svm_param_grid,
    scoring="f1_macro",
    cv=utils.get_cv(),
    n_jobs=-1,
)
svm_grid.fit(X_train, y_train)
print("best parameters=", svm_grid.best_params_)
print("best cross-validation macro F1=", round(svm_grid.best_score_, 4))

# %%
# Evaluate the best model on the test data.
tuned_svm_predictions = svm_grid.best_estimator_.predict(X_test)
results["Tuned Linear SVM"] = utils.evaluate_predictions(
    y_test, tuned_svm_predictions
)
print("metrics=", results["Tuned Linear SVM"])

# %%
# Show the metrics of each class.
display(
    utils.build_classification_report(y_test, tuned_svm_predictions).round(2)
)

# %%
# Plot the confusion matrix of the tuned Linear SVM.
utils.plot_confusion_matrix(
    y_test, tuned_svm_predictions, "Tuned Linear SVM", figsize=(7, 5)
)

# %% [markdown]
# ## Cell 5.4: Error analysis of the tuned Linear SVM

# %%
# Show some of the headlines with a wrong prediction.
svm_errors_df = utils.get_misclassified(X_test, y_test, tuned_svm_predictions)
print("wrong predictions=", len(svm_errors_df), "out of", len(X_test))
print("error rate=", round(len(svm_errors_df) / len(X_test), 4))
display(svm_errors_df.head(10))

# %% [markdown]
# - The best model still misses headlines where the sentiment depends on a comparison
#   or on mixed news
# - Some of them were also wrong for Naive Bayes, e.g., "Sales fell abroad but
#   increased in Finland"

# %% [markdown]
# # Part 6: Leakage Checks

# %% [markdown]
# ## Cell 6.1: Exact overlap
#
# - A headline that is in both sets makes the test results too optimistic
# - The headlines are normalized first, so differences in case and whitespace do not
#   hide a copy

# %%
# Look for test headlines that are also in the training data.
train_texts = set(X_train.map(utils.normalize_headline))
test_texts = set(X_test.map(utils.normalize_headline))
print("shared headlines=", len(train_texts & test_texts))

# %% [markdown]
# ## Cell 6.2: Near-duplicates
#
# - Two headlines are near-duplicates if the cosine similarity of their TF-IDF vectors
#   is at least 0.90

# %%
# Look for test headlines that are almost the same as a training headline.
near_duplicates_df = utils.find_near_duplicates(X_train, X_test)
print("near-duplicates=", len(near_duplicates_df))
display(near_duplicates_df)

# %%
# Evaluate the tuned model without the near-duplicates.
is_near_duplicate = [
    position in set(near_duplicates_df["test_position"])
    for position in range(len(X_test))
]
kept = [not flag for flag in is_near_duplicate]
print("remaining test headlines=", sum(kept))
print(
    "metrics without near-duplicates=",
    utils.evaluate_predictions(y_test[kept], tuned_svm_predictions[kept]),
)
print("metrics on the full test set=", results["Tuned Linear SVM"])

# %% [markdown]
# - There is no exact overlap between the two sets
# - Without the 9 near-duplicates the accuracy goes from 78.82% to 78.73%, and the
#   macro F1 from 0.7427 to 0.7424
# - The near-duplicates found by this check have a small effect on the results

# %% [markdown]
# # Part 7: Model Comparison

# %% [markdown]
# ## Cell 7.1: Compare all the models
#
# - All the metrics are computed above on the same 968 test headlines

# %%
# Sort the models by macro F1.
comparison_df = utils.build_model_comparison(results)
display(comparison_df.round(4))

# %%
# Plot the metrics of all the models.
utils.plot_model_comparison(comparison_df, figsize=(12, 7))

# %% [markdown]
# ## Cell 7.2: Findings
#
# - The tuned Linear SVM is the best model, with 78.82% accuracy and 0.7427 macro F1
# - The trained models have a higher macro F1 than VADER and the baseline
#   - Labeled financial headlines are more useful than a general lexicon
#   - The TF-IDF models are better than Naive Bayes on this test set
# - The tuning improves the accuracy of the Linear SVM from 77.58% to 78.82%
# - The neutral class is the easiest one, with an F1 of 0.85 for the best model
# - Limitations:
#   - The classes are imbalanced, and there are few negative headlines
#   - The results come from one split of one dataset
#   - Other near-duplicates could be missed by the similarity check
