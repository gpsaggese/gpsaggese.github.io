import numpy as np
import pandas as pd
import re
from itertools import combinations
from collections import Counter
from textblob import TextBlob
import matplotlib.pyplot as plt
from snorkel.preprocess import preprocessor
from snorkel.preprocess.nlp import SpacyPreprocessor
from snorkel.labeling import labeling_function, PandasLFApplier, LFAnalysis, LabelingFunction
from snorkel.labeling.model import MajorityLabelVoter, LabelModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, ConfusionMatrixDisplay

BEARISH = 0
BULLISH = 1
NEUTRAL = -1 # ABSTAIN

""" Unused Text Processing Functions """
"""
These were tested for text preprocessing, but only improved accuracy for Logistic
Regression, and either had a neutral effect or negatively impacted the central Snorkel tests. 
Thus, they are currently not in use.
"""
def remove_nonalphanum_space(txt):
    """
    takes in text and removes any character that is not alphanumeric, 
    a part of the subset of special characters ['.','-','?','%'], or whitespace
    
    Input: txt (str)
    Output: new_txt (str)
    """
    if txt:
        new_txt = re.sub(r'[^a-zA-Z0-9\.\-\?%\s]', '', txt)
    else:
        new_txt = txt
    return new_txt

def remove_nonenglish_ch(txt):
    """
    takes in text and removes any character that is not within unicode English
    
    Input: txt (str)
    Output: new_txt (str)
    """
    if txt:
        new_txt = re.sub(r'[^\x00-\x7f]',r'', txt)
    else:
        new_txt = txt
    return new_txt

def remove_nonenglish_words(txt):
    """
    takes in text and removes any word containing a character that is not 
    within unicode English
    
    Input: txt (str)
    Output: new_txt (str)
    """
    if txt:
        new_txt = re.sub(r'.*[^\x00-\x7f].*',r'', txt)
    else:
        new_txt = txt
    return new_txt

""" Used Text Processing Functions """
def remove_links(txt):
    """
    takes in text and removes hyperlink text
    
    Input: txt (str)
    Output: new_txt (str)
    """
    if txt:
        new_txt = re.sub(r"http.*\s?", "", txt)
    else:
        new_txt = txt
    return new_txt

def check_empty(txt):
    """
    checks if text is only whitespace
    
    Input: txt (str)
    Output: is_empty (bool)
    """
    if txt:
        is_empty = (txt.strip() == '')
    else:
        is_empty = True
    
    return is_empty
    
def remove_empty(df):
    """
    removes any pure whitespace rows from the DataFrame
    
    Input: df (DataFrame)
    Output: new_df (DataFrame)
    """
    new_df = df.loc[~df['text'].apply(check_empty)]
        
    return new_df

"""
The below functions are sourced from the snorkel-tutorials 01_spam_tutorial.ipynb notebook
Said notebook and its companions can be found at: https://github.com/snorkel-team/snorkel-tutorials
"""

def keyword_lookup(x, keywords, label):
    """
    a general lookup function that checks text for a given list of keywords
    and associates those substrings with a passed label
    
    Input: x (str), keywords (lst), label (int)
    Output: (int)
    """
    if any(word in x.text.lower() for word in keywords):
        return label
    return NEUTRAL


def make_keyword_lf(keywords, label=NEUTRAL):
    """
    a function that creates a custom labeling function that
    searches for a list of given keywords
    and associates those substrings with a passed label
    
    Input: keywords (lst), label (int)
    Output: (LabelingFunction)
    """
    return LabelingFunction(
        name=f"keyword_{keywords[0]}",
        f=keyword_lookup,
        resources=dict(keywords=keywords, label=label),
    )

"""
The below functions create Snorkel models and generate scores for the experiments and 
tests in the snorkel.api and snorkel.example notebooks.
"""
def get_majoritylabelvoter(L_train, L_test, Y_test, tie_break_policy="random"):
    """
    returns the generated MajorityLabelVoter model and f1_macro/accuracy scores
    from a given L_train and L_test
    
    Input: L_train (np.array), L_test (np.array), tie_break_policy (str)
    Output: majority_model(MajorityLabelVoter), majority_score (dict)
    """
    majority_model = MajorityLabelVoter(cardinality=2, verbose=False)
    preds_train = majority_model.predict(L=L_train)
    majority_score = majority_model.score(
        L=L_test, Y=Y_test, tie_break_policy=tie_break_policy, metrics=["f1_macro", "accuracy"]
    )

    return majority_model, majority_score

def get_labelmodel(L_train, L_test, Y_test, tie_break_policy="random"):
    """
    returns the generated LabelModel model and f1_macro/accuracy scores
    from a given L_train and L_test
    
    Input: L_train (np.array), L_test (np.array), tie_break_policy (str)
    Output: label_model(LabelModel), label_model_score (dict)
    """
    label_model = LabelModel(cardinality=2, verbose=False)
    label_model.fit(L_train=L_train, n_epochs=500, log_freq=100, seed=123)
    label_model_score = label_model.score(
        L=L_test, Y=Y_test, tie_break_policy=tie_break_policy, metrics=["f1_macro", "accuracy"]
    )

    return label_model, label_model_score

def get_scores(L_train, L_test, Y_test, tie_break_policy="random"):
    """
    prints the f1_macro/accuracy score percentages and 
    returns them, from a given L_train and L_test
    
    Input: L_train (np.array), L_test (np.array), tie_break_policy (str)
    Output: maj_f1 (float), maj_acc (float), label_f1 (float), label_acc (float)
    """
    majority_model, majority_score = get_majoritylabelvoter(L_train, L_test, Y_test, tie_break_policy=tie_break_policy)
    maj_f1 = majority_score["f1_macro"]
    maj_acc = majority_score["accuracy"]
    print(f"{'Majority Vote F1 Macro Score:':<25} {maj_f1 * 100:.1f}%")
    print(f"{'Majority Vote Accuracy Score:':<25} {maj_acc * 100:.1f}%")
    print()
    
    label_model, label_model_score = get_labelmodel(L_train, L_test, Y_test, tie_break_policy=tie_break_policy)
    label_f1 = label_model_score["f1_macro"]
    label_acc = label_model_score["accuracy"]
    print(f"{'Label Model F1 Macro Score:':<25} {label_f1 * 100:.1f}%")
    print(f"{'Label Model Accuracy Score:':<25} {label_acc * 100:.1f}%")

    return maj_f1, maj_acc, label_f1, label_acc

def get_confusion_matrix(L_arr, Y_arr, majority_model, label_model, title_add=""):
    """
    plots a confusion matrix for a given L array, and Y array
    
    Input: L_arr (np.array), Y_arr (np.array), majority_model (MajorityLabelVoter), label_model (LabelModel), title_add (str)
    Output: None
    """
    majority_res = majority_model.predict(L_arr)
    label_res = label_model.predict(L_arr)
    
    disp = ConfusionMatrixDisplay.from_predictions(Y_arr, majority_res, cmap='Blues')
    plt.title('MajorityLabelVoter Confusion Matrix' + title_add)
    plt.show()
    
    disp = ConfusionMatrixDisplay.from_predictions(Y_arr, label_res, cmap='Blues')
    plt.title('LabelModel Confusion Matrix' + title_add)
    plt.show()
    