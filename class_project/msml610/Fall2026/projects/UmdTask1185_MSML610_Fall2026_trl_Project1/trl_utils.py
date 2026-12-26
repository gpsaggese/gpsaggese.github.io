"""
Utility functions for the "Learn trl in 60 minutes" tutorial.

The notebooks `trl.API.ipynb` and `trl.example.ipynb` call these functions to
keep the notebook cells short and focused on the `trl` API:
- Load and split the Twitter Financial News Sentiment dataset.
- Turn tweets into chat prompts that ask for one label word.
- Build the datasets in the formats expected by `SFTTrainer`,
  `RewardTrainer`, `DPOTrainer`, and `GRPOTrainer`.
- Define the verifiable reward functions used by `GRPOTrainer`.
- Generate answers in batches, parse them, and compute the metrics.
- Fit the TF-IDF + logistic regression baseline.
- Plot the reward curve and the confusion matrices.

Import as:

import trl_utils as utils
"""

import gc
import json
import logging
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import datasets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn.feature_extraction.text as skfetext
import sklearn.linear_model as sklinmod
import sklearn.metrics as skmetric
import sklearn.model_selection as skmodsel
import sklearn.pipeline as skpipeli
import torch
import transformers

_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Share the notebook logger with this module.

    Use `helpers.hnotebook` when it is available (i.e., inside the class
    container), and fall back to the standard `logging` module otherwise.

    :param notebook_log: logger of the calling notebook
    """
    global _LOG
    try:
        import helpers.hnotebook as hnotebo

        hnotebo.init_loggers(notebook_log, utils_log=_LOG)
    except ImportError:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        _LOG = notebook_log
    # The `kernels` package (used by `transformers` for fused GPU layers) logs one
    # INFO line per layer through the root logger, which floods the notebook.
    logging.getLogger().addFilter(_DropKernelHubMessages())


class _DropKernelHubMessages(logging.Filter):
    """
    Drop the per-layer "Using function/layer from repo ..." INFO messages.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not str(record.getMessage()).startswith("Using function/layer from repo")


# #############################################################################
# Constants
# #############################################################################

# Hugging Face dataset with the tweets and the names of its two CSV files.
DATASET_REPO_ID = "zeroshot/twitter-financial-news-sentiment"
TRAIN_FILE = "sent_train.csv"
VALID_FILE = "sent_valid.csv"

# The dataset encodes the labels as integers in this order.
LABELS = ["bearish", "bullish", "neutral"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
# Name of the extra column used for answers that cannot be parsed.
INVALID = "invalid"

SYSTEM_PROMPT = (
    "You are a financial analyst. You classify the sentiment of financial "
    "news tweets for traders."
)
USER_TEMPLATE = (
    "Tweet: {text}\n\n"
    "Is this tweet bearish, bullish, or neutral for the market? "
    "Answer with exactly one word: bearish, bullish, or neutral."
)


def set_seed(seed: int = 42) -> None:
    """
    Seed Python, NumPy, and PyTorch for reproducible runs.

    :param seed: random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    transformers.set_seed(seed)


def get_device() -> str:
    """
    Return "cuda" when a GPU is visible, and "cpu" otherwise.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def precision_kwargs() -> Dict[str, bool]:
    """
    Return the precision options for the `trl` configs.

    `trl` 1.20 enables `bf16` by default, which fails on a machine without a
    GPU, so we enable it only when CUDA is available.

    :return: kwargs to pass to `SFTConfig`, `GRPOConfig`, etc.
    """
    if torch.cuda.is_available():
        return {"bf16": True, "use_cpu": False}
    return {"bf16": False, "use_cpu": True}


def save_json(obj: Any, path: str) -> None:
    """
    Save a JSON-serializable object, creating the parent directory.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str) -> Any:
    """
    Load a JSON file.
    """
    with open(path) as f:
        return json.load(f)


def free_gpu_memory() -> None:
    """
    Release the GPU memory of models and trainers that are no longer referenced.

    `del trainer` alone is not enough: a `Trainer` holds reference cycles (e.g.,
    through its callbacks), so its model and optimizer state stay on the GPU
    until the garbage collector runs. Call this after deleting every variable
    that points to the trainer or its model.

    If the memory is not released, the next trainer loads its models with
    `device_map="auto"`, which offloads layers to the CPU when the GPU is full
    and makes training an order of magnitude slower.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        _LOG.info(
            "GPU memory in use after cleanup: %.2f GB",
            torch.cuda.memory_allocated() / 1e9,
        )


# #############################################################################
# Data
# #############################################################################


def load_tweets(data_dir: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the training and validation tweets.

    The function reads `sent_train.csv` and `sent_valid.csv` from `data_dir`
    when both files are there, and downloads them from the Hugging Face Hub
    otherwise. A `label_name` column is added with the label as a word.

    :param data_dir: optional local directory with the two CSV files
    :return: training and validation dataframes with columns `text`, `label`,
        `label_name`
    """
    paths = []
    for file_name in (TRAIN_FILE, VALID_FILE):
        local_path = os.path.join(data_dir, file_name) if data_dir else ""
        if local_path and os.path.exists(local_path):
            paths.append(local_path)
        else:
            import huggingface_hub

            paths.append(
                huggingface_hub.hf_hub_download(
                    repo_id=DATASET_REPO_ID, filename=file_name, repo_type="dataset"
                )
            )
    dfs = []
    for path in paths:
        df = pd.read_csv(path)
        assert set(df.columns) >= {"text", "label"}, df.columns
        df["label_name"] = df["label"].map(lambda x: LABELS[int(x)])
        dfs.append(df.reset_index(drop=True))
    _LOG.info("Loaded %d training and %d validation tweets", len(dfs[0]), len(dfs[1]))
    return dfs[0], dfs[1]


def sample_training_tweets(
    train_df: pd.DataFrame, n_sft: int = 200, n_rl: int = 2000, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Keep `n_sft + n_rl` training tweets and split them into SFT and RL sets.

    Both samples are stratified by label, so that each split keeps the class
    proportions of the full training file.

    :param train_df: full training dataframe
    :param n_sft: number of tweets for the SFT warm start
    :param n_rl: number of tweets for the RL stage
    :param seed: random seed
    :return: SFT and RL dataframes
    """
    n_total = n_sft + n_rl
    assert n_total <= len(train_df), (n_total, len(train_df))
    if n_total < len(train_df):
        kept_df, _ = skmodsel.train_test_split(
            train_df, train_size=n_total, stratify=train_df["label"], random_state=seed
        )
    else:
        kept_df = train_df
    sft_df, rl_df = skmodsel.train_test_split(
        kept_df, train_size=n_sft, stratify=kept_df["label"], random_state=seed
    )
    return sft_df.reset_index(drop=True), rl_df.reset_index(drop=True)


def class_count_table(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Count the tweets and the labels of each split.

    :param splits: split name -> dataframe with a `label_name` column
    :return: one row per split with the counts and the share of each label
    """
    rows = []
    for name, df in splits.items():
        row: Dict[str, Any] = {"split": name, "n_tweets": len(df)}
        counts = df["label_name"].value_counts()
        for label in LABELS:
            n = int(counts.get(label, 0))
            row[label] = n
            row[f"{label}_%"] = round(100.0 * n / max(len(df), 1), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("split")


def sample_per_label(df: pd.DataFrame, n_per_label: int = 3, seed: int = 0) -> pd.DataFrame:
    """
    Draw the same number of tweets for each label, e.g., for a quick probe.

    The CSV files are sorted by label, so the first rows are all bearish: a
    probe on `df.head()` would only test one class.

    :param df: dataframe with `label_name`
    :param n_per_label: tweets per label
    :param seed: random seed
    :return: sampled dataframe, grouped by label
    """
    parts = [
        df[df["label_name"] == label].sample(n_per_label, random_state=seed)
        for label in LABELS
    ]
    return pd.concat(parts).reset_index(drop=True)


def build_messages(text: str) -> List[Dict[str, str]]:
    """
    Turn a tweet into the chat prompt that asks for one label word.

    :param text: tweet text
    :return: list of chat messages (system + user)
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(text=text)},
    ]


def to_sft_dataset(df: pd.DataFrame) -> datasets.Dataset:
    """
    Build a conversational prompt-completion dataset for `SFTTrainer`.

    The completion is the single label word, so the loss (computed only on
    the completion by default) teaches the answer format.

    :param df: dataframe with `text` and `label_name`
    :return: dataset with columns `prompt` and `completion`
    """
    records = [
        {
            "prompt": build_messages(text),
            "completion": [{"role": "assistant", "content": label}],
        }
        for text, label in zip(df["text"], df["label_name"])
    ]
    return datasets.Dataset.from_list(records)


def to_grpo_dataset(df: pd.DataFrame) -> datasets.Dataset:
    """
    Build a prompt-only dataset for `GRPOTrainer`.

    The extra `label` column is not seen by the model: `GRPOTrainer` passes it
    to the reward functions as a keyword argument.

    :param df: dataframe with `text` and `label_name`
    :return: dataset with columns `prompt` and `label`
    """
    records = [
        {"prompt": build_messages(text), "label": label}
        for text, label in zip(df["text"], df["label_name"])
    ]
    return datasets.Dataset.from_list(records)


def to_preference_dataset(df: pd.DataFrame, seed: int = 42) -> datasets.Dataset:
    """
    Build a conversational preference dataset for `RewardTrainer` and
    `DPOTrainer`.

    For each tweet, `chosen` is the correct one-word label and `rejected` is
    either a wrong label or the correct label buried in extra text, so the
    preference encodes both the correctness and the format.

    :param df: dataframe with `text` and `label_name`
    :param seed: random seed
    :return: dataset with columns `prompt`, `chosen`, `rejected`
    """
    rng = random.Random(seed)
    records = []
    for text, label in zip(df["text"], df["label_name"]):
        if rng.random() < 0.5:
            rejected = rng.choice([x for x in LABELS if x != label])
        else:
            rejected = f"I think the sentiment of this tweet is probably {label}."
        records.append(
            {
                "prompt": build_messages(text),
                "chosen": [{"role": "assistant", "content": label}],
                "rejected": [{"role": "assistant", "content": rejected}],
            }
        )
    return datasets.Dataset.from_list(records)


# #############################################################################
# Parsing and rewards
# #############################################################################


def completion_to_text(completion: Any) -> str:
    """
    Return the text of a completion in standard or conversational format.

    :param completion: a string, or a list of chat messages
    :return: the completion text
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return str(completion[-1].get("content", ""))
    return str(completion)


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


def is_exact_format(text: str) -> bool:
    """
    Check that the answer is exactly one label word (case and surrounding
    punctuation are ignored).
    """
    return text.strip().strip(".!\"'`*").strip().lower() in LABELS


def parse_label(text: str) -> Optional[str]:
    """
    Extract the predicted label from a generated answer.

    - An answer in the exact format (e.g., "Bullish.") gives its label
    - Otherwise, the answer is accepted if it mentions exactly one distinct
      label word (e.g., "The tweet is bullish")
    - Answers with no label or with several labels (e.g., "bullish or
      bearish") are invalid and return `None`

    :param text: generated answer
    :return: label word, or `None` for an invalid answer
    """
    if is_exact_format(text):
        return text.strip().strip(".!\"'`*").strip().lower()
    found = {word for word in _words(text) if word in LABELS}
    if len(found) == 1:
        return found.pop()
    return None


def correctness_reward(
    completions: List[Any], label: List[str], **kwargs: Any
) -> List[float]:
    """
    Verifiable reward: 1.0 if the parsed answer equals the gold label, else 0.

    `GRPOTrainer` calls each reward function with the generated `completions`
    and, as keyword arguments, every extra column of the dataset (here
    `label`), plus `prompts`, `completion_ids`, `trainer_state`, etc., which
    are absorbed by `**kwargs`.

    :param completions: generated completions of the batch
    :param label: gold label of each completion
    :return: one reward per completion
    """
    _ = kwargs
    rewards = []
    for completion, gold in zip(completions, label):
        pred = parse_label(completion_to_text(completion))
        rewards.append(1.0 if pred == gold else 0.0)
    return rewards


def format_penalty_reward(
    completions: List[Any], penalty_per_word: float = 0.1, max_penalty: float = 0.5, **kwargs: Any
) -> List[float]:
    """
    Penalty for extra text: 0 for a one-word answer, -0.1 for each extra
    word, capped at -0.5. An empty answer gets the maximum penalty.

    The cap keeps the penalty below the correctness reward, so that a correct
    but verbose answer still beats a wrong one.

    :param completions: generated completions of the batch
    :param penalty_per_word: penalty for each word after the first one
    :param max_penalty: largest penalty (as a positive number)
    :return: one reward (<= 0) per completion
    """
    _ = kwargs
    rewards = []
    for completion in completions:
        text = completion_to_text(completion)
        n_words = len(_words(text))
        if n_words == 0:
            rewards.append(-max_penalty)
        else:
            # `0.0 - x` instead of `-x`, so that no penalty prints as 0.0, not -0.0.
            rewards.append(0.0 - min(max_penalty, penalty_per_word * (n_words - 1)))
    return rewards


def make_class_weighted_correctness_reward(labels: Sequence[str]):
    """
    Build a correctness reward weighted by the inverse frequency of each class.

    A correct answer earns `n_tweets / (n_classes * n_tweets_of_its_class)`,
    e.g., ~2.2 for bearish, ~1.7 for bullish, and ~0.5 for neutral with the class
    balance of this dataset, so that the expected reward of a perfect model is
    1.0 and each class contributes equally, as in macro-F1.

    Note: GRPO's default `scale_rewards="group"` divides the rewards of each
    prompt by their std, which cancels any per-prompt weight. Use it with
    `scale_rewards="batch"` (or `"none"`) so that the weights have an effect.

    :param labels: training labels used to compute the class frequencies
    :return: reward function with the `GRPOTrainer` signature; the weights are
        stored in its `weights` attribute
    """
    counts = pd.Series(list(labels)).value_counts()
    weights = {
        label: len(labels) / (len(LABELS) * int(counts.get(label, 1))) for label in LABELS
    }

    def class_weighted_correctness_reward(
        completions: List[Any], label: List[str], **kwargs: Any
    ) -> List[float]:
        _ = kwargs
        rewards = []
        for completion, gold in zip(completions, label):
            pred = parse_label(completion_to_text(completion))
            rewards.append(weights[gold] if pred == gold else 0.0)
        return rewards

    class_weighted_correctness_reward.weights = weights  # type: ignore[attr-defined]
    return class_weighted_correctness_reward


def asymmetric_correctness_reward(
    completions: List[Any], label: List[str], **kwargs: Any
) -> List[float]:
    """
    Bonus variant of `correctness_reward` that punishes harder the costly
    confusion of bullish with bearish (and vice versa).

    - Correct label: +1.0
    - Neutral confused with a direction, invalid answers: 0.0
    - Bullish confused with bearish, or the opposite: -1.0

    :param completions: generated completions of the batch
    :param label: gold label of each completion
    :return: one reward per completion
    """
    _ = kwargs
    opposite = {"bullish": "bearish", "bearish": "bullish"}
    rewards = []
    for completion, gold in zip(completions, label):
        pred = parse_label(completion_to_text(completion))
        if pred == gold:
            rewards.append(1.0)
        elif pred is not None and opposite.get(gold) == pred:
            rewards.append(-1.0)
        else:
            rewards.append(0.0)
    return rewards


# #############################################################################
# Models and generation
# #############################################################################


def load_model_and_tokenizer(
    model_name_or_path: str, device: Optional[str] = None
) -> Tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]:
    """
    Load a causal LM and its tokenizer for batched generation.

    The tokenizer pads on the left, which is required for batched generation
    with decoder-only models.

    :param model_name_or_path: Hugging Face model id or local directory
    :param device: "cuda" or "cpu" (default: autodetect)
    :return: model in eval mode and tokenizer
    """
    device = device or get_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_answers(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    texts: Sequence[str],
    batch_size: int = 64,
    max_new_tokens: int = 16,
) -> List[str]:
    """
    Generate one greedy answer per tweet.

    Greedy decoding makes the evaluation deterministic, unlike the sampling
    used during GRPO training.

    :param model: causal LM
    :param tokenizer: tokenizer with left padding
    :param texts: tweets to classify
    :param batch_size: number of prompts per forward pass
    :param max_new_tokens: maximum length of each answer
    :return: decoded answers (without the prompt)
    """
    answers: List[str] = []
    device = next(model.parameters()).device
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                build_messages(text), tokenize=False, add_generation_prompt=True
            )
            for text in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        answers.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return [answer.strip() for answer in answers]


# #############################################################################
# Evaluation
# #############################################################################


def evaluate_answers(answers: Sequence[str], gold: Sequence[str]) -> Dict[str, Any]:
    """
    Parse the answers and compute the metrics against the gold labels.

    Invalid answers count as wrong: they lower the accuracy and the recall of
    their true class, and thus the macro-F1.

    :param answers: generated answers (or predicted labels)
    :param gold: gold label words
    :return: metrics and the parsed predictions (`INVALID` for invalid ones)
    """
    preds = [parse_label(answer) or INVALID for answer in answers]
    metrics = compute_metrics(preds, gold)
    metrics["exact_format_rate"] = float(np.mean([is_exact_format(a) for a in answers]))
    metrics["preds"] = preds
    return metrics


def compute_metrics(preds: Sequence[str], gold: Sequence[str]) -> Dict[str, Any]:
    """
    Compute macro-F1, accuracy, macro-recall, and the rate of invalid answers.

    :param preds: predicted labels, possibly `INVALID`
    :param gold: gold labels
    :return: dict of metrics
    """
    return {
        "macro_f1": float(
            skmetric.f1_score(gold, preds, labels=LABELS, average="macro", zero_division=0)
        ),
        "accuracy": float(skmetric.accuracy_score(gold, preds)),
        # Mean of the per-class recalls (a.k.a. balanced accuracy).
        "macro_recall": float(
            skmetric.recall_score(gold, preds, labels=LABELS, average="macro", zero_division=0)
        ),
        "invalid_rate": float(np.mean([p == INVALID for p in preds])),
    }


def fit_tfidf_baseline(
    train_df: pd.DataFrame, seed: int = 42
) -> skpipeli.Pipeline:
    """
    Fit the classical baseline: TF-IDF features + logistic regression.

    :param train_df: dataframe with `text` and `label_name`
    :param seed: random seed
    :return: fitted scikit-learn pipeline
    """
    pipeline = skpipeli.Pipeline(
        [
            (
                "tfidf",
                skfetext.TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
            ),
            (
                "logreg",
                sklinmod.LogisticRegression(
                    max_iter=2000, class_weight="balanced", random_state=seed
                ),
            ),
        ]
    )
    pipeline.fit(train_df["text"], train_df["label_name"])
    return pipeline


def results_table(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Collect the metrics of each model in one table.

    :param results: model name -> metrics dict
    :return: one row per model
    """
    cols = ["macro_f1", "accuracy", "macro_recall", "invalid_rate", "exact_format_rate"]
    rows = {
        name: {col: metrics.get(col, np.nan) for col in cols}
        for name, metrics in results.items()
    }
    return pd.DataFrame(rows).T.round(4)


def examples_table(
    texts: Sequence[str],
    gold: Sequence[str],
    answers_by_model: Dict[str, Sequence[str]],
    n: int = 10,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Show the answers of each model on a random sample of tweets.

    :param texts: tweets
    :param gold: gold labels
    :param answers_by_model: model name -> raw answers
    :param n: number of tweets to show
    :param seed: random seed
    :return: dataframe with one row per tweet
    """
    idx = np.random.default_rng(seed).choice(len(texts), size=min(n, len(texts)), replace=False)
    data: Dict[str, List[Any]] = {
        "tweet": [texts[i][:100] for i in idx],
        "gold": [gold[i] for i in idx],
    }
    for name, answers in answers_by_model.items():
        data[name] = [answers[i] for i in idx]
    return pd.DataFrame(data)


# #############################################################################
# Training logs and plots
# #############################################################################


def reward_history(log_history: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Extract the GRPO training metrics from `trainer.state.log_history`.

    :param log_history: list of dicts logged by the trainer
    :return: dataframe indexed by step with the reward columns and the KL
    """
    rows = [entry for entry in log_history if "reward" in entry]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("step")
    keep = [
        c
        for c in df.columns
        if c in ("reward", "reward_std", "kl", "entropy", "loss", "frac_reward_zero_std")
        or (c.startswith("rewards/") and c.endswith("/mean"))
        or c == "completions/mean_length"
    ]
    return df[keep]


def plot_reward_curve(history: pd.DataFrame, window: int = 10) -> plt.Figure:
    """
    Plot the mean reward per step (raw and smoothed), each reward component,
    and the KL divergence to the reference model.

    :param history: output of `reward_history()`
    :param window: rolling window for the smoothed curve
    :return: matplotlib figure
    """
    has_kl = "kl" in history.columns
    fig, axes = plt.subplots(1, 2 if has_kl else 1, figsize=(13 if has_kl else 7, 4))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    ax.plot(history.index, history["reward"], alpha=0.3, color="C0", label="total (per step)")
    ax.plot(
        history.index,
        history["reward"].rolling(window, min_periods=1).mean(),
        color="C0",
        label=f"total ({window}-step mean)",
    )
    for i, col in enumerate(c for c in history.columns if c.startswith("rewards/")):
        name = col.split("/")[1]
        ax.plot(
            history.index,
            history[col].rolling(window, min_periods=1).mean(),
            color=f"C{i + 1}",
            label=name,
        )
    ax.set_xlabel("training step")
    ax.set_ylabel("mean reward")
    ax.set_title("GRPO reward")
    ax.legend()
    if has_kl:
        axes[1].plot(history.index, history["kl"], color="C3")
        axes[1].set_xlabel("training step")
        axes[1].set_ylabel("KL(policy || reference)")
        axes[1].set_title("Drift from the reference model")
    fig.tight_layout()
    return fig


def plot_confusion_matrices(
    preds_by_model: Dict[str, Sequence[str]], gold: Sequence[str]
) -> plt.Figure:
    """
    Plot one row-normalized confusion matrix per model.

    The rows are the true labels and the columns the predictions, with an
    extra `invalid` column for answers that cannot be parsed.

    :param preds_by_model: model name -> predicted labels
    :param gold: gold labels
    :return: matplotlib figure
    """
    cols = LABELS + [INVALID]
    fig, axes = plt.subplots(1, len(preds_by_model), figsize=(5.5 * len(preds_by_model), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (name, preds) in zip(axes, preds_by_model.items()):
        cm = skmetric.confusion_matrix(gold, preds, labels=cols)[: len(LABELS)]
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        sns.heatmap(
            cm_norm,
            annot=cm,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=cols,
            yticklabels=LABELS,
            cbar=False,
            ax=ax,
        )
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(name)
    fig.tight_layout()
    return fig
