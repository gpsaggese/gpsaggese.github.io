# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python (PandasAI)
#     language: python
#     name: pandasai
# ---

# %% [markdown]
# # Imports

# %%
# %load_ext autoreload
# %load_ext jupyter_ai_magic_commands
# %autoreload 2

# System libraries.
import logging
import os

# %%
# Use this for most notebooks.
import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebook

# Third-party libraries.
import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset

_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
hdbg.init_logger(verbosity=logging.INFO)
hnotebook.config_notebook()

# Convert `display` into `print()`.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %%
# Importing AIs
import pandasai as pai
from pandasai_litellm.litellm import LiteLLM

# %% [markdown]
# # Load Data

# %% [markdown]
# Heart disease dataset for binary classification. The Cleveland dataset has very few missing values and the combined dataset has many missing values in certain columns. The combined dataset also has one additional column for which institute the record came from.

# %%
heart_disease_cleveland = pd.read_csv("./datasets/heart_disease_cleveland.csv")
heart_disease_combined = pd.read_csv("./datasets/heart_disease_combined.csv")

# %%
heart_disease_cleveland.head()

# %%
heart_disease_combined = heart_disease_combined.drop(columns=["source"])
heart_disease_combined.head()

# %% [markdown]
# NYC Yellow Taxi dataset for regression

# %%
yellow_taxi = pd.read_parquet("./datasets/yellow_tripdata_2026-09.parquet")

# %%
yellow_taxi = yellow_taxi.drop(
    columns=["store_and_fwd_flag", "request_source"]
).sample(n=1000, random_state=42)
yellow_taxi.head()

# %% [markdown]
# Amazon Product Reviews for Sentiment Analysis

# %%
dataset = load_dataset(
    "LoganKells/amazon_product_reviews_video_games", split="train"
)

# %% [markdown]
# Removing numeric features except for the target variable

# %%
amazon_reviews = (
    dataset.to_pandas()
    .sample(n=1000, random_state=42)
    .drop(
        columns=[
            "Unnamed: 0",
            "reviewerID",
            "asin",
            "reviewerName",
            "helpful",
            "unixReviewTime",
            "reviewTime",
        ]
    )
)
amazon_reviews.head()

# %% [markdown]
# # Configure AI

# %% [markdown]
# ### Read API keys

# %%
f = open("api_keys.txt", "r")
keys = {}
for line in f:
    provider, key = line.split(":")
    keys[provider] = key.strip()

# %% [markdown]
# ### Configure PandasAI

# %%
llm = LiteLLM(model="gpt-6-luna", api_key=keys["OpenAI"])
pai.config.set({"llm": llm})

# %% [markdown]
# ### Configure JupyterAI

# %%
os.environ["OPENAI_API_KEY"] = keys["OpenAI"]

# %% [markdown]
# # EDA

# %% [markdown]
# ## Heart Disease Cleveland

# %% [markdown]
# ### Manual

# %%
num_rows = len(heart_disease_cleveland)
print("number of rows:", num_rows)
print("number of missing values:")
print(heart_disease_cleveland.isna().sum())
print("mean values:")
print(heart_disease_cleveland.mean())

columns = heart_disease_cleveland.columns
fig, (axs) = plt.subplots(1, 14)

for i in range(len(axs)):
    axs[i].boxplot(heart_disease_cleveland[columns[i]].dropna())
    axs[i].set_title(columns[i])
plt.show()

# %% [markdown]
# ### PandasAI

# %%
pai.chat("Perform Exploratory Data Analysis", heart_disease_cleveland).value

# %%
pai.chat(
    "Generate And Display Exploratory Data Analysis Graphs",
    heart_disease_cleveland,
)

# %% [markdown]
# ### JupyterAI

# %%
# %%ai openai/gpt-6-luna --format code
Perform Exploratory Data Analysis on the heart_disease_cleveland DataFrame

# %%
# I can’t access a DataFrame in your Python session from here, but you can run this EDA in the same notebook where `heart_disease_cleveland` is defined. It prints the key summaries and displays plots.

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Work on a copy so the original DataFrame is unchanged
df = heart_disease_cleveland.copy()

# Standardize column names and common missing-value markers
df.columns = df.columns.astype(str).str.strip().str.lower()
df = df.replace(["?", "NA", "N/A", ""], pd.NA)

# Convert columns to numeric when possible
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

# Identify the outcome column, if present
target_candidates = ["num", "target", "disease", "heart_disease"]
target = next((c for c in target_candidates if c in df.columns), None)

print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nData types:\n", df.dtypes)
print("\nFirst five rows:\n", df.head())
print("\nSummary statistics:\n", df.describe(include="all").T)
print("\nMissing values:\n", df.isna().sum().sort_values(ascending=False))
print(f"\nDuplicate rows: {df.duplicated().sum()}")

if target:
    print(
        f"\nOutcome counts ({target}):\n", df[target].value_counts(dropna=False)
    )
    print(
        f"\nOutcome proportions ({target}):\n",
        df[target].value_counts(normalize=True, dropna=False).round(3),
    )

# Missingness plot
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if not missing.empty:
    missing.plot(kind="bar", figsize=(8, 4), title="Missing values by column")
    plt.ylabel("Missing count")
    plt.tight_layout()
    plt.show()
else:
    print("\nNo missing values found.")

# Distributions of numeric features
numeric_cols = df.select_dtypes(include="number").columns.tolist()
plot_numeric = [c for c in numeric_cols if c != target]

if plot_numeric:
    df[plot_numeric].hist(figsize=(14, 10), bins=20, edgecolor="black")
    plt.suptitle("Numeric feature distributions")
    plt.tight_layout()
    plt.show()

# Outcome comparisons
if target:
    # In the usual Cleveland data, num=0 means no disease and num=1–4 means disease.
    if target == "num":
        df["disease_binary"] = (df[target] > 0).astype("Int64")
        group_col = "disease_binary"
        print(
            "\nBinary disease counts (0 = absent, 1 = present):\n",
            df[group_col].value_counts(dropna=False),
        )
    else:
        group_col = target

    # Boxplots for numeric features
    compare_cols = [
        c
        for c in ["age", "trestbps", "chol", "thalach", "oldpeak"]
        if c in df.columns
    ]
    if compare_cols:
        long_df = df.melt(
            id_vars=group_col,
            value_vars=compare_cols,
            var_name="feature",
            value_name="value",
        )
        sns.catplot(
            data=long_df,
            x=group_col,
            y="value",
            col="feature",
            col_wrap=3,
            kind="box",
            sharey=False,
            height=3.5,
        )
        plt.show()

    # Counts for commonly coded categorical features
    cat_cols = [
        c
        for c in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
        if c in df.columns
    ]
    for col in cat_cols:
        plt.figure(figsize=(7, 4))
        sns.countplot(data=df, x=col, hue=group_col)
        plt.title(f"{col} by outcome")
        plt.tight_layout()
        plt.show()

# Correlations among numeric columns
if len(numeric_cols) > 1:
    plt.figure(figsize=(11, 8))
    sns.heatmap(
        df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0
    )
    plt.title("Numeric feature correlation matrix")
    plt.tight_layout()
    plt.show()

# For the standard Cleveland dataset, `num` is commonly the outcome: `0` means no disease, while `1`–`4` indicate disease. Coded fields such as `cp`, `slope`, and `thal` should generally be interpreted as categories, even if stored as numbers.

# %% [markdown]
# ### ChatGPT Advanced Data Analysis

# %%
heart_disease_cleveland.to_csv(
    "./ChatGPTADA/heart_disease_cleveland.csv", index=False
)

# %% [markdown]
# Upload the file to ChatGPT and use "Perform Exploratory Data Analysis" as the prompt. A paid account is required to complete the data analysis. If done with a free account, a partial result will be returned

# %% [markdown]
# ## Heart Disease Combined

# %% [markdown]
# ### Manual

# %%
num_rows = len(heart_disease_combined)
print("number of rows:", num_rows)
print("number of missing values:")
print(heart_disease_combined.isna().sum())
print("mean values:")
print(heart_disease_combined.mean())

columns = heart_disease_combined.columns
fig, (axs) = plt.subplots(1, 14)

for i in range(len(axs)):
    axs[i].boxplot(heart_disease_combined[columns[i]].dropna())
    axs[i].set_title(columns[i])
plt.show()

# %% [markdown]
# ### PandasAI

# %%
pai.chat("Perform Exploratory Data Analysis", heart_disease_combined).value

# %%
pai.chat(
    "Generate And Display Exploratory Data Analysis Graphs",
    heart_disease_combined,
)

# %% [markdown]
# ### JupyterAI

# %%
# %%ai openai/gpt-6-luna --format code
Perform Exploratory Data Analysis on the heart_disease_combined DataFrame

# %%
# I can’t directly access a DataFrame in your Python session, but you can run this EDA in the notebook where `heart_disease_combined` is defined. It summarizes the data and generates plots.

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = heart_disease_combined.copy()
df.columns = df.columns.astype(str).str.strip()

# Standardize common missing-value markers
df = df.replace(["?", "NA", "N/A", ""], pd.NA)

# Convert columns to numeric where their values allow it
for col in df.columns:
    converted = pd.to_numeric(df[col], errors="coerce")
    if (
        converted.notna().sum() > 0
        and converted.notna().sum() >= df[col].notna().sum() * 0.8
    ):
        df[col] = converted

print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nColumn types:\n", df.dtypes)
print("\nPreview:\n", df.head())
print("\nSummary statistics:\n", df.describe(include="all").T)
print("\nMissing values:\n", df.isna().sum().sort_values(ascending=False))
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# Identify a likely outcome column
target_names = {"target", "num", "disease", "heartdisease", "heart_disease"}
target = next(
    (
        c
        for c in df.columns
        if c.lower().replace(" ", "").replace("-", "_") in target_names
    ),
    None,
)

if target:
    print(f"\nOutcome column: {target}")
    print("\nOutcome counts:\n", df[target].value_counts(dropna=False))
    print(
        "\nOutcome proportions:\n",
        df[target].value_counts(normalize=True, dropna=False).round(3),
    )
else:
    print(
        "\nNo conventional outcome column detected. Set `target` manually if needed."
    )

# Missingness
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if not missing.empty:
    missing.plot(kind="bar", figsize=(8, 4), title="Missing values by column")
    plt.ylabel("Missing count")
    plt.tight_layout()
    plt.show()

# Feature distributions
numeric_cols = df.select_dtypes(include="number").columns.tolist()
if target in numeric_cols:
    numeric_features = [c for c in numeric_cols if c != target]
else:
    numeric_features = numeric_cols

if numeric_features:
    df[numeric_features].hist(figsize=(14, 10), bins=20, edgecolor="black")
    plt.suptitle("Numeric feature distributions")
    plt.tight_layout()
    plt.show()

# Numeric feature correlations
if len(numeric_features) > 1:
    plt.figure(figsize=(12, 9))
    sns.heatmap(
        df[numeric_features].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
    )
    plt.title("Correlation between numeric features")
    plt.tight_layout()
    plt.show()

# Compare features across outcome groups
if target:
    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Include low-cardinality numeric columns as categorical for plotting
    categorical_cols += [
        c
        for c in numeric_features
        if df[c].nunique(dropna=True) <= 10 and c not in categorical_cols
    ]

    for col in categorical_cols:
        if col != target and df[col].nunique(dropna=True) <= 15:
            plt.figure(figsize=(7, 4))
            sns.countplot(data=df, x=col, hue=target)
            plt.title(f"{col} by {target}")
            plt.xticks(rotation=30)
            plt.tight_layout()
            plt.show()

    continuous_cols = [
        c for c in numeric_features if df[c].nunique(dropna=True) > 10
    ]
    for col in continuous_cols:
        plt.figure(figsize=(6, 4))
        sns.boxplot(data=df, x=target, y=col)
        plt.title(f"{col} by {target}")
        plt.tight_layout()
        plt.show()

# For interpretation, check the outcome balance, columns with substantial missingness, duplicate rows, and whether feature distributions differ across outcome groups. If the outcome column has a different name, assign it manually—for example, `target = "HeartDisease"`.

# %% [markdown]
# ### ChatGPT Advanced Data Analysis

# %%
heart_disease_combined.to_csv(
    "./ChatGPTADA/heart_disease_combined.csv", index=False
)

# %% [markdown]
# Upload the file to ChatGPT and use "Perform Exploratory Data Analysis" as the prompt. A paid account is required to complete the data analysis. If done with a free account, a partial result will be returned.

# %% [markdown]
# ## Yellow Taxi

# %% [markdown]
# ### Manual

# %%
num_rows = len(yellow_taxi)
print("number of rows:", num_rows)
print("number of missing values:")
print(yellow_taxi.isna().sum())
print("mean values:")
print(yellow_taxi.mean())

columns = yellow_taxi.drop(
    columns=["tpep_pickup_datetime", "tpep_dropoff_datetime"]
).columns
fig, (axs) = plt.subplots(2, 9)

for i in range(len(columns)):
    axs[i // 9][i % 9].boxplot(yellow_taxi[columns[i]].dropna())
    axs[i // 9][i % 9].set_title(columns[i])
plt.show()

# %% [markdown]
# Graphs for time series columns:

# %%
fig, (axs) = plt.subplots(2, 2)
columns = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]
for i in range(len(columns)):
    axs[i][0].boxplot(yellow_taxi[columns[i]].apply(lambda x: x.day))
    axs[i][0].set_title(columns[i] + "_day")
    axs[i][1].boxplot(yellow_taxi[columns[i]].apply(lambda x: x.hour))
    axs[i][1].set_title(columns[i] + "_hour")
plt.show()

# %% [markdown]
# ### PandasAI

# %%
pai.chat("Perform Exploratory Data Analysis", yellow_taxi).value

# %%
pai.chat("Generate And Display Exploratory Data Analysis Graphs", yellow_taxi)

# %% [markdown]
# ### JupyterAI

# %%
# %%ai openai/gpt-6-luna --format code
Perform Exploratory Data Analysis on the yellow_taxi DataFrame

# %%
# I can’t access `yellow_taxi` in your Python session directly, but you can run this notebook cell to inspect its structure, data quality, trip patterns, and fare distributions.

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = yellow_taxi.copy()
df.columns = df.columns.astype(str).str.strip()

# Normalize common missing-value markers
df = df.replace(["", "NA", "N/A", "None", "NULL"], pd.NA)

print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print("\nColumns and types:\n", df.dtypes)
print("\nSample rows:\n", df.head())
print("\nSummary statistics:\n", df.describe(include="all").T)
print("\nMissing values:\n", df.isna().sum().sort_values(ascending=False))
print(f"\nDuplicate rows: {df.duplicated().sum():,}")


# Parse common pickup and drop-off timestamp column names
def find_column(candidates):
    lookup = {c.lower().replace(" ", "_"): c for c in df.columns}
    return next((lookup[name] for name in candidates if name in lookup), None)


pickup_col = find_column(
    ["tpep_pickup_datetime", "pickup_datetime", "pickup_time"]
)
dropoff_col = find_column(
    ["tpep_dropoff_datetime", "dropoff_datetime", "dropoff_time"]
)

for col in [pickup_col, dropoff_col]:
    if col:
        df[col] = pd.to_datetime(df[col], errors="coerce")

# Derive trip duration and pickup time fields when timestamps are available
if pickup_col and dropoff_col:
    df["trip_duration_min"] = (
        df[dropoff_col] - df[pickup_col]
    ).dt.total_seconds() / 60
    df["pickup_hour"] = df[pickup_col].dt.hour
    df["pickup_weekday"] = df[pickup_col].dt.day_name()
    df["pickup_date"] = df[pickup_col].dt.date

    print("\nTrip duration (minutes):\n", df["trip_duration_min"].describe())
    print(
        "Trips with non-positive duration:", (df["trip_duration_min"] <= 0).sum()
    )

# Numeric summaries, excluding likely identifier columns
numeric_cols = df.select_dtypes(include="number").columns.tolist()
id_cols = [
    c
    for c in numeric_cols
    if any(token in c.lower() for token in ["id", "license", "location"])
]
numeric_features = [c for c in numeric_cols if c not in id_cols]

if numeric_features:
    print("\nNumeric feature summaries:\n", df[numeric_features].describe().T)

# Missingness plot
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if not missing.empty:
    missing.plot(kind="bar", figsize=(10, 4), title="Missing values by column")
    plt.ylabel("Missing count")
    plt.tight_layout()
    plt.show()

# Use a sample for plotting if the DataFrame is large
plot_df = df.sample(min(len(df), 100_000), random_state=42)

# Distributions of key trip and payment measures
preferred = [
    "trip_distance",
    "fare_amount",
    "total_amount",
    "tip_amount",
    "tolls_amount",
    "extra",
    "mta_tax",
    "improvement_surcharge",
    "congestion_surcharge",
    "passenger_count",
    "trip_duration_min",
]
plot_cols = [c for c in preferred if c in plot_df.columns]

if plot_cols:
    plot_df[plot_cols].hist(figsize=(14, 10), bins=40, edgecolor="white")
    plt.suptitle("Yellow Taxi: selected numeric feature distributions")
    plt.tight_layout()
    plt.show()

# Inspect typical values and potential anomalies in common measures
for col in [
    "trip_distance",
    "fare_amount",
    "total_amount",
    "tip_amount",
    "passenger_count",
    "trip_duration_min",
]:
    if col in df.columns:
        print(f"\n{col} — smallest values:\n", df[col].nsmallest(10).to_list())
        print(f"{col} — largest values:\n", df[col].nlargest(10).to_list())

# Trip volume by pickup hour and weekday
if "pickup_hour" in df.columns:
    plt.figure(figsize=(9, 4))
    sns.countplot(data=plot_df, x="pickup_hour", color="steelblue")
    plt.title("Trips by pickup hour")
    plt.xlabel("Pickup hour")
    plt.tight_layout()
    plt.show()

if "pickup_weekday" in df.columns:
    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    plt.figure(figsize=(9, 4))
    sns.countplot(
        data=plot_df, x="pickup_weekday", order=weekday_order, color="steelblue"
    )
    plt.title("Trips by pickup weekday")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()

# Fare and distance relationships (limit extreme values for readability)
if {"trip_distance", "fare_amount"}.issubset(df.columns):
    scatter_df = plot_df[
        (plot_df["trip_distance"] >= 0)
        & (plot_df["trip_distance"] <= plot_df["trip_distance"].quantile(0.99))
        & (plot_df["fare_amount"] >= 0)
        & (plot_df["fare_amount"] <= plot_df["fare_amount"].quantile(0.99))
    ]
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=scatter_df, x="trip_distance", y="fare_amount", alpha=0.2, s=12
    )
    plt.title("Fare amount vs. trip distance (values up to 99th percentile)")
    plt.tight_layout()
    plt.show()

# Correlations among selected numeric measures
corr_cols = [c for c in preferred if c in df.select_dtypes("number").columns]
if len(corr_cols) > 1:
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0
    )
    plt.title("Correlation among trip and payment measures")
    plt.tight_layout()
    plt.show()

# When reviewing the results, pay particular attention to invalid timestamps, non-positive trip durations, negative fares or distances, unusually large values, and missing pickup/drop-off location IDs. The charts use a sample for speed when the DataFrame has more than 100,000 rows.

# %% [markdown]
# ### ChatGPT Advanced Data Analysis

# %%
yellow_taxi.to_csv("./ChatGPTADA/yellow_taxi.csv", index=False)

# %% [markdown]
# Upload the file to ChatGPT and use "Perform Exploratory Data Analysis" as the prompt. A paid account is required to complete the data analysis. If done with a free account, a partial result will be returned.

# %% [markdown]
# ## Amazon Reviews

# %% [markdown]
# ### Manual

# %%
num_rows = len(amazon_reviews)
print("number of rows:", num_rows)
print("number of missing values:")
print(amazon_reviews.isna().sum())
print("frequency of ratings:")
print(amazon_reviews.groupby(by=["overall"]).count())

plt.boxplot(amazon_reviews["overall"])
plt.title("rating")
plt.show()

# %% [markdown]
# ### PandasAI

# %%
pai.chat("Perform Exploratory Data Analysis", amazon_reviews).value

# %%
pai.chat("Generate And Display Exploratory Data Analysis Graphs", amazon_reviews)

# %% [markdown]
# ### JupyterAI

# %%
# %%ai openai/gpt-6-luna --format code
Perform Exploratory Data Analysis on the amazon_reviews DataFrame

# %%
# I can’t access `amazon_reviews` directly in your Python session. Run this cell to explore its columns, data quality, ratings, review dates, text lengths, and product/reviewer patterns. It detects common column-name variations automatically.

import ast
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = amazon_reviews.copy()
df.columns = df.columns.astype(str).str.strip()

# Normalize common missing-value markers
df = df.replace(["", "NA", "N/A", "NULL", "None"], pd.NA)

print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print("\nColumns and types:\n", df.dtypes)
print("\nSample rows:\n", df.head())
print(f"\nDuplicate rows: {df.duplicated().sum():,}")

# Keep describe() manageable for text-heavy datasets
print("\nSummary of non-text columns:\n", df.describe(include="all").T)

missing = df.isna().sum().sort_values(ascending=False)
print("\nMissing values:\n", missing[missing > 0])


def find_col(candidates):
    # Return the first matching column, ignoring case and punctuation.
    normalize = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
    lookup = {normalize(c): c for c in df.columns}
    return next(
        (lookup[normalize(x)] for x in candidates if normalize(x) in lookup),
        None,
    )


rating_col = find_col(["overall", "rating", "score", "stars"])
text_col = find_col(["reviewText", "review_text", "review", "text", "content"])
summary_col = find_col(["summary", "title", "review_title"])
date_col = find_col(["reviewTime", "review_date", "date", "timestamp"])
product_col = find_col(["asin", "product_id", "productId"])
reviewer_col = find_col(["reviewerID", "reviewer_id", "user_id"])
verified_col = find_col(["verified", "is_verified", "verified_purchase"])
helpful_col = find_col(["helpful", "helpfulness"])

# Ratings
if rating_col:
    df[rating_col] = pd.to_numeric(df[rating_col], errors="coerce")
    print(f"\nRating column: {rating_col}")
    print("Rating summary:\n", df[rating_col].describe())
    print(
        "Rating counts:\n",
        df[rating_col].value_counts(dropna=False).sort_index(),
    )

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=rating_col, color="steelblue")
    plt.title("Review rating distribution")
    plt.tight_layout()
    plt.show()

# Parse review dates when possible
if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    print(f"\nDate column: {date_col}")
    print("Date range:", df[date_col].min(), "to", df[date_col].max())

    dated = df.dropna(subset=[date_col]).copy()
    if not dated.empty:
        dated["review_month"] = (
            dated[date_col].dt.to_period("M").dt.to_timestamp()
        )
        monthly = dated.groupby("review_month").size()

        plt.figure(figsize=(11, 4))
        monthly.plot()
        plt.title("Reviews over time")
        plt.xlabel("Month")
        plt.ylabel("Number of reviews")
        plt.tight_layout()
        plt.show()

# Review text lengths
if text_col:
    text = df[text_col].fillna("").astype(str)
    df["review_chars"] = text.str.len()
    df["review_words"] = text.str.split().str.len()

    print(
        "\nReview text length summary:\n",
        df[["review_chars", "review_words"]].describe(),
    )

    df["review_words"].clip(upper=df["review_words"].quantile(0.99)).hist(
        bins=40, figsize=(8, 4), edgecolor="white"
    )
    plt.title("Review word count (clipped at 99th percentile)")
    plt.xlabel("Words per review")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

# Product and reviewer counts
for label, col in [("Products", product_col), ("Reviewers", reviewer_col)]:
    if col:
        counts = df[col].value_counts()
        print(f"\nDistinct {label.lower()}: {df[col].nunique(dropna=True):,}")
        print(f"Top {label.lower()} by review count:\n{counts.head(10)}")

# Rating patterns by verified-purchase status
if rating_col and verified_col:
    print(
        "\nRatings by verified status:\n",
        df.groupby(verified_col, dropna=False)[rating_col].agg(
            ["count", "mean", "median"]
        ),
    )

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=verified_col, hue=rating_col)
    plt.title("Ratings by verified-purchase status")
    plt.tight_layout()
    plt.show()

# Helpful-vote fields are often stored as strings such as "[3, 5]"
if helpful_col:
    def parse_helpful(value):
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return value[0], value[1]
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, (list, tuple)) and len(parsed) >= 2:
                    return parsed[0], parsed[1]
            except (ValueError, SyntaxError):
                pass
        return None, None

    parsed = df[helpful_col].apply(parse_helpful)
    df["helpful_votes"] = parsed.apply(
        lambda x: pd.to_numeric(x[0], errors="coerce")
    )
    df["total_votes"] = parsed.apply(
        lambda x: pd.to_numeric(x[1], errors="coerce")
    )

    print(
        "\nHelpful-vote summary:\n",
        df[["helpful_votes", "total_votes"]].describe(),
    )

# Missingness chart
missing = missing[missing > 0]
if not missing.empty:
    missing.plot(kind="bar", figsize=(10, 4), title="Missing values by column")
    plt.ylabel("Missing count")
    plt.tight_layout()
    plt.show()

# Review the output for rating imbalance, missing review text or dates, duplicate records, unusually short or long reviews, and products or reviewers with very high review counts. If the detected columns don’t match your DataFrame, set the relevant column variables manually.

# %% [markdown]
# ### ChatGPT Advanced Data Analysis

# %%
amazon_reviews.to_csv("./ChatGPTADA/amazon_reviews.csv", index=False)

# %% [markdown]
# Upload the file to ChatGPT and use "Perform Exploratory Data Analysis" as the prompt. A paid account is required to complete the data analysis. If done with a free account, a partial result will be returned.
