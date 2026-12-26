---
title: "Text Classification with Snorkel Labeling Functions and Models"
authors:
  - Izzy Yizar (ayizar)
date: 2026-12-17
description: "A brief exploration into the usefulness of the Snorkel tool’s labeling functions and models, as compared to logistic regresson."
categories:
  - Text Classification
  - Machine Learning
---

# Text Classification with Snorkel Labeling Functions and Models

TLDR; A brief exploration into the usefulness of the Snorkel tool’s labeling functions and models, as compared to logistic regresson.

<!-- more -->

## Introduction
The team behind [the Snorkel project](https://github.com/snorkel-team/snorkel) describes it as "a system for quickly generating training data with weak supervision." Some of the tool's additional features are the use of 'labeling functions', which allow a user to designate a text pattern and associate it with a given classification label, as well as 'labeling models', which train a model to use those patterns for the classification task.

The functions utilized from the Snorkel package for experimentations with those features are: the **LabelingFunction** class, the **MajorityLabelVoter** class model, and the **LabelModel** class model, as well as several other functions from the package. The documentation for these classes can be found within the [Snorkel Labeling Package](https://snorkel.readthedocs.io/en/v0.9.1/packages/labeling.html) documentation page.

<!-- more -->

## The Utility and Potential of Labeling 
As stated in the [snorkel-tutorials](https://github.com/snorkel-team/snorkel-tutorials) notebooks, "labeling functions (LFs) help users encode domain knowledge and other supervision sources programmatically."

Creating a **LabelingFunction** object allows analysts to link strong textual patterns to class labels, without having to rely on a probabilistic model to identify them through statistical means. These functions also have the ability to 'abstain' from voting, which is useful when preference for error leans towards underprediction rather than overprediction.

The **MajorityLabelVoter** and **LabelModel** classifiers can then be trained to use the designated labeling functions to label text. The **MajorityLabelVoter** is as it sounds, and classifies by using the label most likely to be assigned to the text via 'majority vote'. The **LabelModel** is more probabilistic and uses conditional independence to learn weights for each LabelingFunction utilized for training; the model then returns the most probable label.

<!-- more -->

## The Dataset
The experiments were done over the [Hugging Face twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) dataset, which is used for training classifiers to find mention of financial trends in text data. The data within has one of three labels: BEARISH, BULLISH, and NEUTRAL.

BEARISH sentiments indicate downwards economic trends, such as recessions, company losses, or drops in stock prices. In all, “bearish” trends indicate decreasing economic value.

BULLISH sentiments indicate upwards economic trends, such as economic growth, company profits, or raised stock prices. In all, “bullish” trends indicate increasing economic value.
        
NEUTRAL sentiments indicate neither bearish nor bullish trends, and may not have anything to do with economics or financial news at all.

<!-- more -->

## The Experiments
To measure the efficacy of the following experiments, we use the majority class baseline, which is the percentage accuracy given the majority class is predicted for every data point.

![Majority Class Baselines](images/majority_class_baseline.png)

<!-- more -->

### Regex Labeling Functions
For the BEARISH label, the regex labeling function queried for:

‘-$xx.xx’, ‘down $xx.xx’, ‘fall $xx.xx’, ‘-xx.xx%’, ‘down xx.xx%’, ‘fall xx.xx%’.

For the BULLISH label, the regex labeling function queried for:

‘+$xx.xx’, ‘up $xx.xx’, ‘rise $xx.xx’, ‘+xx.xx%’, ‘up xx.xx%’, ‘rise xx.xx%’.

![Regex Dev Scores](./images/regex_scores.png)

<!-- more -->

### Keyword Labeling Functions
For BEARISH verbs, the keyword labeling functions queried for all tenses of:

‘fall’, ‘sink’, ‘slump’, ‘miss’, ‘dip’, ‘lower’, ‘plummet’, ‘layoff’, ‘lose’.

For BEARISH lone keywords, the keyword labeling function queried for:

‘down’, ‘low’, ‘recession’, ‘bearish’, ‘misses by’, ‘misses on’, ‘miss’.

From testing, the combination group with the highest performance used labeling functions for: 

‘fall’, ‘slump’, ‘dip’, and the lone bearish keywords.

![BEARISH Keyword Dev Scores](./images/bearish_key_scores_top.png)

<!-- more -->

For BULLISH verbs, the keyword labeling functions queried for all tenses of:

‘grow’, ‘raise’, ‘surge’, ‘beat’, ‘rise’, ‘jump’.
	    
For BULLISH lone keywords, the keyword labeling function queried for:

‘up’, ‘high’, ‘above’, ‘growth’, ‘bullish’, ‘beats by’, ‘beats on’, ‘beats’.

From testing, the combination group with the highest performance used labeling functions for: 

‘grow’, ‘surge’, ‘beat’, and the lone bullish keywords.

![BULLISH Keyword Dev Scores](./images/bullish_key_scores_top.png)

<!-- more -->

### Regex and Keywords Aggregated
From testing, the aggregated combination group with the highest performance used labeling functions for:

‘-xx.xx%’, ‘down xx.xx%’, ‘fall xx.xx%’,

‘+xx.xx%’, ‘up xx.xx%’, ‘rise xx.xx%’,

‘fall’, ‘slump’, ‘dip’, the lone bearish keywords,

‘grow’, ‘surge’, ‘beat’, and the lone bullish keywords.

![Aggregated Regex and Keyword Dev Scores](./images/agg_scores.png)

<!-- more -->

### Spacy Labeling Functions
Using the Spacy packages preexisting defined classifiers, 3 labeling functions were tested to classify based on a text's polarity, subjectivity, and relevance to economics and business. These were tested in combinations with some regex and keyword labeling functions.

From testing, the combination group with the highest performance used labeling functions for: 

the lone bearish keywords, the lone bullish keywords, ‘+xx.xx%’, ‘up xx.xx%’, ‘rise xx.xx%’, and the Spacy polarity.

![Spacy Dev Scores](./images/spacy_scores_top.png)

<!-- more -->

### Final Results vs Logistic Regression
Using the highest performing labeling functions, the final test used the highest performance combination of 10 labeling functions, which were for:

'fall', 'slump', 'dip', the lone bearish keywords, 'grow', 'surge', 'beat', the lone bullish keywords, ‘+xx.xx%’, ‘up xx.xx%’, ‘rise xx.xx%’, and the Spacy polarity.

This test resulted in the first metric above the baseline, with the MajorityLabelVoter class accuracy exceeding the baseline of 63.4% by 1.6% for the dev set, and exceeding the baseline of 65.6% by 0.8% for the test set. Still, the other scores leave something to be desired.

![Final Dev Scores](./images/final_dev.png)

![Final Test Scores](./images/final_test.png)

Meanwhile, the logistic regression model achieves an F1-score that is 11.9% above the 65.6% baseline, and an accuracy that exceeds the same baseline by 19.7%. 

![Logistic Regression Test Scores](./images/logistic_regression_scores.png)

<!-- more -->

## Conclusion
The Snorkel package's MajorityLabelVoter and LabelModel classifiers require a certain benchmark of domain knowledge to be useful. One of the main reasons for the lack of accuracy and the granular improvement across the experiments is a lack of ability to produce labeling functions that covered broad, accurate patterns within each label, due to a lack of domain knowledge about finance. All patterns utilized for labeling functions were aggregated through manual analysis of text in the training set for the BEARISH and BULLISH labels respectively.

Better results could potentially be produced if a more objective and computational analysis of text patterns are utilized, but that is outside of the scope of these experiments, and should be investigated further on a separate occasion.

Within the scope of the experiments reported, it can be surmised from the results that an analyst without thorough domain knowledge, or without a means to supplement the required knowledge, is able to create higher performance models through traditional classification methods such as logistic regression, which requires no human input for pattern analysis.

Thus, it can be concluded that the efficacy of the Snorkel labeling functions and models is dependent upon the analyst. An analyst familiar with the text label domains may find Snorkel labeling functions and models useful, while one who isn't may prefer traditional logistic regression.
