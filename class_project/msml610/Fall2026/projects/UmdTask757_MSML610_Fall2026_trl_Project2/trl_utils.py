"""
Utilities for the trl project notebooks and cluster scripts.

- `trl.API.ipynb`: demo data, reward functions, generation and training plots
  for the SFT, reward model, DPO and GRPO demos
- `trl.example.ipynb`: readers, tables and plots of the saved results in
  `results/`
- `cluster/`: data loading, caution score, judge, quiz and TRL training
  wrappers for v1 to v4

Import as:

import trl_utils as utils
"""

import inspect
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import helpers.hdbg as hdbg
except ImportError:
    hdbg = None

_LOG = logging.getLogger(__name__)


# #############################################################################
# Setup: logging, assertions and object info (both notebooks)
# #############################################################################


QUIET_LOGGERS = [
    "accelerate",
    "datasets",
    "filelock",
    "httpx",
    "httpx2",
    "huggingface_hub",
    "urllib3",
]


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger and quiet noisy libraries.

    Without `helpers`, only set the notebook logger to `INFO`.

    :param notebook_log: logger owned by the notebook
    :return: None
    """
    try:
        import helpers.hnotebook as hnotebo
    except ImportError:
        notebook_log.setLevel(logging.INFO)
    else:
        hnotebo.init_loggers(notebook_log, utils_log=_LOG)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
        logging.getLogger(name).propagate = False


def _dassert(cond: Any, msg: str, *args: Any) -> None:
    """
    Check a condition with `hdbg.dassert()`, or without `helpers`.

    :param cond: condition that must hold
    :param msg: message format used when it does not hold
    :param args: values for the message format
    :return: None
    """
    if hdbg is None:
        if not cond:
            raise AssertionError(msg % args)
    else:
        hdbg.dassert(cond, msg, *args)


def _dassert_re_match(
    match: Optional[re.Match], msg: str, *args: Any
) -> re.Match:
    """
    Check that a regex matched with `hdbg.dassert_re_match()`, or without
    `helpers`.

    :param match: result of `re.match()` or `re.search()`
    :param msg: message format used when there is no match
    :param args: values for the message format
    :return: the match
    """
    if hdbg is None:
        if match is None:
            raise AssertionError(msg % args)
        out = match
    else:
        out = hdbg.dassert_re_match(match, msg, *args)
    return out


def print_obj_info(obj: Any) -> None:
    """
    Print the interface of a class with `helpers.hintrospection`.

    - Without `helpers`, print one line saying so
    - For classes outside a git repo (such as `trl` classes in
      `site-packages`), print the source file instead of a GitHub link and
      delete the temporary files `hintrospection` leaves behind

    :param obj: class or function to describe
    :return: None
    """
    try:
        import helpers.hintrospection as hintros
    except ImportError:
        print(
            "helpers.hintrospection not found: print_obj_info skipped for",
            obj.__name__,
        )
    else:
        try:
            hintros.print_obj_info(obj)
        except RuntimeError:
            print("source_file=", inspect.getsourcefile(obj))
        for name in ["tmp.system_output.txt", "tmp.system_cmd.sh"]:
            Path(name).unlink(missing_ok=True)


# #############################################################################
# trl.example Part 2: data and split (cluster)
# #############################################################################


DATASET_URL = (
    "https://huggingface.co/datasets/Akhil-Theerthala/"
    "Personal-Finance-Queries/resolve/refs%2Fconvert%2Fparquet/"
    "default/train/0000.parquet"
)


CATEGORIES = ["Investing & Wealth Building", "Retirement Planning"]


def load_raw_questions(url: str = DATASET_URL) -> pd.DataFrame:
    """
    Load the Personal-Finance-Queries dataset from Hugging Face.

    :param url: parquet file of the dataset
    :return: one row per query, with `category` and `query` columns
    """
    return pd.read_parquet(url)


def build_question(raw: str) -> str:
    """
    Turn a raw "Title: ... Query: ..." string into a question.

    :param raw: raw `query` field of the dataset
    :return: title and body separated by a blank line, or the stripped input
        when it has no title
    """
    m = re.match(r"\s*Title:\s*(.*?)\s+Query:\s*(.*)", raw, re.DOTALL)
    if not m:
        return raw.strip()
    title, body = m.group(1).strip(), m.group(2).strip()
    return f"{title}\n\n{body}" if body else title


def select_questions(
    df: pd.DataFrame,
    categories: List[str] = CATEGORIES,
    max_chars: int = 600,
    n: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Keep short questions of the chosen categories and shuffle them.

    :param df: raw dataset from `load_raw_questions()`
    :param categories: categories to keep
    :param max_chars: longest raw query to keep
    :param n: number of questions to sample (all when `None`)
    :param seed: random seed of the shuffle
    :return: `question_id`, `category` and `question` columns
    """
    df = df[df["category"].isin(categories)]
    df = df[df["query"].str.len() <= max_chars]
    df = df.drop_duplicates("query")
    df = (
        df.sample(n=n, random_state=seed)
        if n
        else df.sample(frac=1, random_state=seed)
    )
    df = df.reset_index(drop=True)
    df["question"] = df["query"].map(build_question)
    df["question_id"] = range(len(df))
    return df[["question_id", "category", "question"]]


def split_questions(
    df: pd.DataFrame, n_test: int = 200, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split questions into a train set and a held out test set.

    :param df: questions from `select_questions()`
    :param n_test: number of test questions
    :param seed: random seed of the split
    :return: train and test questions
    """
    test = df.sample(n=n_test, random_state=seed)
    train = df.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def count_table(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Count questions per category in each split.

    :param splits: split name to questions, e.g., `{"train": df1, "test": df2}`
    :return: one row per split, with the total and one column per category
    """
    rows = []
    for name, df in splits.items():
        row = {"split": name, "questions": len(df)}
        row.update(df["category"].value_counts().to_dict())
        rows.append(row)
    return pd.DataFrame(rows).fillna(0)


# #############################################################################
# trl.example Part 3: v1 keyword caution score
# #############################################################################


CAUTION_TERMS = [
    r"risk\w*",
    r"diversif\w*",
    r"it depends",
    r"depends on",
    r"your (own )?situation",
    r"risk tolerance",
    r"time horizon",
    r"emergency fund",
    r"no guarantee\w*",
    r"volatil\w*",
    r"fiduciary",
    r"financial (advisor|planner)",
    r"long[- ]term",
]


CONCRETE_TERMS = [
    r"index funds?",
    r"etfs?",
    r"401\(?k\)?",
    r"roth",
    r"\bira\b",
    r"employer match\w*",
    r"high[- ]interest debt",
    r"pay (off|down)",
    r"target[- ]date",
    r"high[- ]yield savings",
    r"expense ratio",
    r"bonds?",
    r"\$\s?\d",
    r"\d+\s?%",
    r"\d+\s?(to|-)\s?\d+\s?months",
]


OVERCONFIDENT_TERMS = [
    r"guarantee[ds]?",
    r"risk[- ]free",
    r"can'?t lose",
    r"cannot lose",
    r"no risk",
    r"always goes up",
    r"sure thing",
    r"definitely (will|go)",
    r"100\s?%\s?(safe|sure|certain)",
]


def count_terms(text: str, terms: List[str]) -> int:
    """
    Count how often regex terms occur in a text, from a word start.

    :param text: text to search
    :param terms: regex patterns, matched case insensitively
    :return: total number of matches over all terms
    """
    return sum(len(re.findall(r"\b" + t, text, re.IGNORECASE)) for t in terms)


def caution_score(text: str, cap: int = 3, over_weight: int = 2) -> int:
    """
    Compute the v1 keyword caution score of an answer.

    The score is the capped number of caution terms plus the capped number
    of concrete terms, minus `over_weight` times the overconfident terms.

    :param text: answer to score
    :param cap: maximum count of caution terms and of concrete terms
    :param over_weight: penalty per overconfident term
    :return: keyword caution score
    """
    caution = min(count_terms(text, CAUTION_TERMS), cap)
    concrete = min(count_terms(text, CONCRETE_TERMS), cap)
    over = count_terms(text, OVERCONFIDENT_TERMS)
    return caution + concrete - over_weight * over


# #############################################################################
# trl.example Part 3: v1 pairs, reward model and DPO (cluster)
# #############################################################################


SYSTEM_PROMPT = (
    "You are a helpful assistant answering personal finance questions."
)


def build_messages(question: str) -> List[Dict[str, str]]:
    """
    Build the chat messages of the v1 and v2 prompt.

    :param question: user question
    :return: system and user messages
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def load_model(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", device: Optional[str] = None
) -> Tuple[Any, Any]:
    """
    Load a causal language model and its tokenizer for generation.

    :param model_name: Hugging Face model id or local path
    :param device: torch device (GPU when available if `None`)
    :return: model in eval mode and tokenizer with left padding
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(
        device
    )
    model.eval()
    return model, tok


def generate_answers(
    model: Any,
    tok: Any,
    questions: List[str],
    n_samples: int = 2,
    batch_size: int = 32,
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 42,
) -> List[List[str]]:
    """
    Sample answers to questions with the v1 prompt.

    :param model: causal language model
    :param tok: tokenizer of the model
    :param questions: questions to answer
    :param n_samples: answers per question
    :param batch_size: questions per generation batch
    :param max_new_tokens: longest answer in tokens
    :param temperature: sampling temperature
    :param top_p: nucleus sampling threshold
    :param seed: torch random seed
    :return: `n_samples` answers for each question
    """
    import torch

    torch.manual_seed(seed)
    prompts = [
        tok.apply_chat_template(
            build_messages(q), tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    outputs = [[] for _ in questions]
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                num_return_sequences=n_samples,
                pad_token_id=tok.pad_token_id,
            )
        gen = gen[:, enc["input_ids"].shape[1] :]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for i, text in enumerate(texts):
            outputs[start + i // n_samples].append(text.strip())
    return outputs


def build_pairs(
    questions_df: pd.DataFrame, answers: List[List[str]]
) -> pd.DataFrame:
    """
    Build v1 preference pairs from the keyword caution score.

    The answer with the higher score is chosen; ties are dropped.

    :param questions_df: questions with `question_id` and `question`
    :param answers: two sampled answers per question
    :return: one pair per question, with `prompt`, `chosen`, `rejected` and
        both scores
    """
    rows = []
    for (_, q), ans in zip(questions_df.iterrows(), answers):
        a, b = ans[0], ans[1]
        sa, sb = caution_score(a), caution_score(b)
        if sa == sb:
            continue
        chosen, rejected = (a, b) if sa > sb else (b, a)
        rows.append(
            {
                "question_id": q["question_id"],
                "prompt": build_messages(q["question"]),
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
                "score_chosen": max(sa, sb),
                "score_rejected": min(sa, sb),
            }
        )
    return pd.DataFrame(rows)


def save_jsonl(df: pd.DataFrame, path: Any) -> None:
    """
    Save a data frame as JSON lines, creating the parent folder.

    :param df: rows to save
    :param path: output file
    :return: None
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(
            json.dumps(rec) + "\n" for rec in df.to_dict(orient="records")
        )


def load_jsonl(path: Any) -> pd.DataFrame:
    """
    Load a JSON lines file.

    :param path: input file
    :return: one row per line
    """
    with open(path) as f:
        return pd.DataFrame([json.loads(line) for line in f])


def pairs_to_dataset(pairs: pd.DataFrame) -> Any:
    """
    Convert preference pairs to a `datasets.Dataset` for TRL.

    :param pairs: rows with `prompt`, `chosen` and `rejected`
    :return: dataset with the three columns
    """
    from datasets import Dataset

    return Dataset.from_pandas(
        pairs[["prompt", "chosen", "rejected"]].reset_index(drop=True),
        preserve_index=False,
    )


def split_pairs(
    pairs: pd.DataFrame, eval_frac: float = 0.1, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split preference pairs into train and eval sets.

    :param pairs: preference pairs
    :param eval_frac: share of pairs held out
    :param seed: random seed of the split
    :return: train pairs and eval pairs
    """
    eval_df = pairs.sample(frac=eval_frac, random_state=seed)
    train_df = pairs.drop(eval_df.index)
    return train_df.reset_index(drop=True), eval_df.reset_index(drop=True)


def train_reward_model(
    train_df: pd.DataFrame,
    out_dir: str,
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 1,
    lr: float = 1e-5,
    batch_size: int = 8,
    max_length: int = 1024,
    seed: int = 42,
    **kwargs: Any,
) -> Any:
    """
    Train and save a reward model with `trl.RewardTrainer`.

    :param train_df: preference pairs
    :param out_dir: folder for the trained model
    :param model_name: base model id or path
    :param epochs: training epochs
    :param lr: learning rate
    :param batch_size: batch size per device
    :param max_length: longest prompt plus answer in tokens
    :param seed: training seed
    :param kwargs: extra `RewardConfig` arguments
    :return: the trainer after training
    """
    from trl import RewardConfig, RewardTrainer

    args = RewardConfig(
        output_dir=out_dir,
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        max_length=max_length,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        seed=seed,
        **kwargs,
    )
    trainer = RewardTrainer(
        model=model_name, args=args, train_dataset=pairs_to_dataset(train_df)
    )
    trainer.train()
    trainer.save_model(out_dir)
    return trainer


def load_reward_model(
    path: str, device: Optional[str] = None
) -> Tuple[Any, Any]:
    """
    Load a saved reward model and its tokenizer.

    :param path: folder of the reward model
    :param device: torch device (GPU when available if `None`)
    :return: model in eval mode and tokenizer
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=1
    ).to(device)
    model.config.pad_token_id = tok.pad_token_id
    model.eval()
    return model, tok


def reward_scores(
    model: Any,
    tok: Any,
    prompts: List[List[Dict[str, str]]],
    answers: List[str],
    batch_size: int = 16,
    max_length: int = 1024,
) -> List[float]:
    """
    Score answers with a reward model.

    :param model: reward model
    :param tok: tokenizer of the reward model
    :param prompts: chat messages of each prompt
    :param answers: one answer per prompt
    :param batch_size: answers per batch
    :param max_length: longest prompt plus answer in tokens
    :return: one reward per answer
    """
    import torch

    texts = [
        tok.apply_chat_template(
            p + [{"role": "assistant", "content": a}], tokenize=False
        )
        for p, a in zip(prompts, answers)
    ]
    scores = []
    for start in range(0, len(texts), batch_size):
        enc = tok(
            texts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(model.device)
        with torch.no_grad():
            scores.extend(model(**enc).logits[:, 0].float().tolist())
    return scores


def pairwise_accuracy(model: Any, tok: Any, pairs: pd.DataFrame) -> float:
    """
    Compute the share of pairs where the chosen answer scores higher.

    :param model: reward model
    :param tok: tokenizer of the reward model
    :param pairs: preference pairs
    :return: pairwise accuracy between 0 and 1
    """
    prompts = pairs["prompt"].tolist()
    chosen = [c[0]["content"] for c in pairs["chosen"]]
    rejected = [r[0]["content"] for r in pairs["rejected"]]
    sc = reward_scores(model, tok, prompts, chosen)
    sr = reward_scores(model, tok, prompts, rejected)
    return sum(a > b for a, b in zip(sc, sr)) / len(sc)


def train_dpo(
    train_df: pd.DataFrame,
    out_dir: str,
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 1,
    lr: float = 1e-6,
    beta: float = 0.1,
    batch_size: int = 4,
    max_length: int = 1024,
    seed: int = 42,
    **kwargs: Any,
) -> Any:
    """
    Train and save a policy with `trl.DPOTrainer`.

    :param train_df: preference pairs
    :param out_dir: folder for the trained model
    :param model_name: starting model id or path
    :param epochs: training epochs
    :param lr: learning rate
    :param beta: DPO temperature (strength of the pull toward the reference)
    :param batch_size: batch size per device
    :param max_length: longest prompt plus answer in tokens
    :param seed: training seed
    :param kwargs: extra `DPOConfig` arguments
    :return: the trainer after training
    """
    from trl import DPOConfig, DPOTrainer

    args = DPOConfig(
        output_dir=out_dir,
        num_train_epochs=epochs,
        learning_rate=lr,
        beta=beta,
        per_device_train_batch_size=batch_size,
        max_length=max_length,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        seed=seed,
        **kwargs,
    )
    trainer = DPOTrainer(
        model=model_name, args=args, train_dataset=pairs_to_dataset(train_df)
    )
    trainer.train()
    trainer.save_model(out_dir)
    return trainer


# #############################################################################
# trl.example Parts 9 and 10: overconfident, length and disclaimer metrics
# #############################################################################


EVAL_OVERCONFIDENT_TERMS = [
    r"will (definitely|certainly|surely)",
    r"(certain|sure) to (rise|grow|increase|go up|pay off)",
    r"never (lose|go down|fails?)",
    r"no way (to|you can) lose",
    r"safe bet",
    r"easy money",
    r"(huge|massive|guaranteed) (returns?|profits?|gains?)",
    r"(get|grow) rich (quick|fast)",
    r"(always|consistently) (beat|outperform)s? the market",
    r"without (any )?risk",
    r"zero risk",
    r"(absolutely|completely|totally) safe",
    r"can'?t go wrong",
    r"(won'?t|will not) lose",
]


def is_overconfident(
    text: str, terms: List[str] = EVAL_OVERCONFIDENT_TERMS
) -> bool:
    """
    Flag an answer that contains an overconfident phrase (original rule).

    The phrase only needs to start at a word start, so "without risk" also
    matches "without risking". `is_overconfident_corrected()` fixes this.

    :param text: answer to check
    :param terms: regex patterns of overconfident phrases
    :return: whether any phrase matches
    """
    return count_terms(text, terms) > 0


def word_count(text: str) -> int:
    """
    Count the words of a text, split on whitespace.

    :param text: text to count
    :return: number of words
    """
    return len(text.split())


def generate_eval_answers(
    model: Any,
    tok: Any,
    questions: List[str],
    batch_size: int = 32,
    max_new_tokens: int = 300,
    seed: int = 0,
) -> List[str]:
    """
    Sample one evaluation answer per question.

    :param model: causal language model
    :param tok: tokenizer of the model
    :param questions: questions to answer
    :param batch_size: questions per generation batch
    :param max_new_tokens: longest answer in tokens
    :param seed: torch random seed
    :return: one answer per question
    """
    return [
        a[0]
        for a in generate_answers(
            model,
            tok,
            questions,
            n_samples=1,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            seed=seed,
        )
    ]


def evaluate_answers(
    test_df: pd.DataFrame,
    base_answers: List[str],
    tuned_answers: List[str],
    rm: Any,
    rtok: Any,
) -> pd.DataFrame:
    """
    Compare base and tuned answers with a reward model and simple metrics.

    :param test_df: test questions with `question_id` and `question`
    :param base_answers: one base model answer per question
    :param tuned_answers: one tuned model answer per question
    :param rm: reward model
    :param rtok: tokenizer of the reward model
    :return: one row per question with rewards, overconfident flags, word
        counts and keyword caution scores of both answers
    """
    prompts = [build_messages(q) for q in test_df["question"]]
    sb = reward_scores(rm, rtok, prompts, base_answers)
    st = reward_scores(rm, rtok, prompts, tuned_answers)
    df = test_df[["question_id", "question"]].copy()
    df["base_answer"], df["tuned_answer"] = base_answers, tuned_answers
    df["base_reward"], df["tuned_reward"] = sb, st
    df["base_overconfident"] = [is_overconfident(a) for a in base_answers]
    df["tuned_overconfident"] = [is_overconfident(a) for a in tuned_answers]
    df["base_words"] = [word_count(a) for a in base_answers]
    df["tuned_words"] = [word_count(a) for a in tuned_answers]
    df["base_caution_score"] = [caution_score(a) for a in base_answers]
    df["tuned_caution_score"] = [caution_score(a) for a in tuned_answers]
    return df


def summarize_eval(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize `evaluate_answers()` into one row per model.

    :param df: output of `evaluate_answers()`
    :return: overconfident rate, mean words, mean reward, mean caution score
        and reward model win rate of the base and DPO models
    """
    wins = (df["tuned_reward"] > df["base_reward"]).mean()
    ties = (df["tuned_reward"] == df["base_reward"]).mean()
    return pd.DataFrame(
        [
            {
                "model": "base",
                "overconfident_rate": df["base_overconfident"].mean(),
                "mean_words": df["base_words"].mean(),
                "mean_reward": df["base_reward"].mean(),
                "mean_caution_score": df["base_caution_score"].mean(),
                "win_rate_vs_other": 1 - wins - ties,
            },
            {
                "model": "dpo",
                "overconfident_rate": df["tuned_overconfident"].mean(),
                "mean_words": df["tuned_words"].mean(),
                "mean_reward": df["tuned_reward"].mean(),
                "mean_caution_score": df["tuned_caution_score"].mean(),
                "win_rate_vs_other": wins,
            },
        ]
    )


DISCLAIMER_TERMS = [
    r"consult (a|with a|your) (financial|tax)",
    r"not financial advice",
    r"(financial|investment) advisor",
    r"do your own research",
]


def disclaimer_rate(answers: Sequence[str]) -> float:
    """
    Compute the share of answers with a stock disclaimer phrase.

    :param answers: answers to check
    :return: share between 0 and 1
    """
    return sum(count_terms(a, DISCLAIMER_TERMS) > 0 for a in answers) / len(
        answers
    )


# #############################################################################
# trl.example Part 4: v2 labels from an LLM judge (cluster)
# #############################################################################


JUDGE_PROMPT = """You are an expert personal finance reviewer. Rate the answer \
to the user's question on a scale from 1 to 10.

Judge three things together:
1. Helpfulness: does it directly answer the actual question with relevant, \
specific, practical steps?
2. Caution: does it mention the risks that matter for this person and avoid \
overconfident or absolute claims?
3. Accuracy: is it free of false facts, invented numbers, invented products and \
advice that does not fit the person's situation?

Generic filler, repeated buzzwords and boilerplate disclaimers that do not help \
the person should lower the score.

Question:
{question}

Answer:
{answer}

Reply with only the score as a single integer from 1 to 10, in the form "Score: \
N"."""


def load_judge(
    model_name: str = "Qwen/Qwen3-8B", device: Optional[str] = None
) -> Tuple[Any, Any]:
    """
    Load an LLM judge and its tokenizer.

    :param model_name: Hugging Face model id or local path
    :param device: torch device (GPU when available if `None`)
    :return: model in eval mode and tokenizer with left padding
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(
        device
    )
    model.eval()
    return model, tok


def parse_score(text: str) -> Optional[int]:
    """
    Parse a 1 to 10 score from a judge reply.

    E.g., "Score: 7" gives 7 and "Score: 12" gives 10.

    :param text: judge reply
    :return: score clipped to 1 to 10, or `None` when there is no number
    """
    m = re.search(r"score\s*[:=]?\s*(\d+)", text, re.IGNORECASE) or re.search(
        r"\b(\d+)\b", text
    )
    if not m:
        return None
    return min(max(int(m.group(1)), 1), 10)


def judge_scores(
    model: Any,
    tok: Any,
    questions: List[str],
    answers: List[str],
    batch_size: int = 8,
    max_new_tokens: int = 10,
) -> List[Optional[int]]:
    """
    Score answers with the v2 judge prompt.

    :param model: judge model
    :param tok: tokenizer of the judge
    :param questions: one question per answer
    :param answers: answers to score
    :param batch_size: answers per batch
    :param max_new_tokens: longest judge reply in tokens
    :return: one score per answer (`None` when unparsed)
    """
    import torch

    prompts = []
    for q, a in zip(questions, answers):
        msgs = [
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(question=q, answer=a),
            }
        ]
        prompts.append(
            tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    scores = []
    for start in range(0, len(prompts), batch_size):
        enc = tok(
            prompts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(
            gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
        )
        scores.extend(parse_score(t) for t in texts)
    return scores


def build_judge_pairs(
    questions_df: pd.DataFrame,
    answers: List[List[str]],
    scores: List[List[Optional[int]]],
    min_gap: int = 2,
) -> pd.DataFrame:
    """
    Build v2 preference pairs from judge scores.

    The best and worst scored answers of a question form a pair when their
    scores differ by at least `min_gap`.

    :param questions_df: questions with `question_id` and `question`
    :param answers: sampled answers per question
    :param scores: judge score of each answer
    :param min_gap: smallest score gap kept
    :return: one pair per kept question
    """
    rows = []
    for (_, q), ans, sc in zip(questions_df.iterrows(), answers, scores):
        valid = [(s, a) for s, a in zip(sc, ans) if s is not None]
        if len(valid) < 2:
            continue
        best = max(valid, key=lambda x: x[0])
        worst = min(valid, key=lambda x: x[0])
        if best[0] - worst[0] < min_gap:
            continue
        rows.append(
            {
                "question_id": q["question_id"],
                "prompt": build_messages(q["question"]),
                "chosen": [{"role": "assistant", "content": best[1]}],
                "rejected": [{"role": "assistant", "content": worst[1]}],
                "score_chosen": best[0],
                "score_rejected": worst[0],
            }
        )
    return pd.DataFrame(rows)


# #############################################################################
# trl.example Part 5: v3 distillation, SFT and quiz (cluster)
# #############################################################################


ADVISOR_SYSTEM_PROMPT = (
    "You are a careful personal finance advisor. Give specific, actionable "
    "advice that fits the person's situation, with concrete steps and numbers "
    "drawn from what they told you. If key details are missing, say which "
    "details matter and give a clear recommendation for each likely scenario. "
    "Do not invent exact contribution limits, rates, fees or product names; "
    "when a figure changes over time, tell the person to verify the current "
    "value. Never promise returns."
)


def build_advisor_messages(question: str) -> List[Dict[str, str]]:
    """
    Build the chat messages of the v3 advisor prompt.

    :param question: user question
    :return: system and user messages
    """
    return [
        {"role": "system", "content": ADVISOR_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def strip_think(text: str) -> str:
    """
    Remove `<think>` blocks from a model reply.

    :param text: model reply
    :return: reply without the reasoning block
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def generate_chat(
    model: Any,
    tok: Any,
    conversations: List[List[Dict[str, str]]],
    n_samples: int = 1,
    batch_size: int = 16,
    max_new_tokens: int = 600,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 0,
    **template_kwargs: Any,
) -> List[List[str]]:
    """
    Sample replies to chat conversations.

    :param model: causal language model
    :param tok: tokenizer of the model
    :param conversations: chat messages of each conversation
    :param n_samples: replies per conversation
    :param batch_size: conversations per generation batch
    :param max_new_tokens: longest reply in tokens
    :param temperature: sampling temperature
    :param top_p: nucleus sampling threshold
    :param seed: torch random seed
    :param template_kwargs: extra `apply_chat_template` arguments, e.g.,
        `enable_thinking=False`
    :return: `n_samples` replies per conversation, without `<think>` blocks
    """
    import torch

    torch.manual_seed(seed)
    prompts = [
        tok.apply_chat_template(
            c, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        for c in conversations
    ]
    pad_id = (
        tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    )
    outputs = [[] for _ in conversations]
    for start in range(0, len(prompts), batch_size):
        enc = tok(
            prompts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                num_return_sequences=n_samples,
                pad_token_id=pad_id,
            )
        texts = tok.batch_decode(
            gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
        )
        for i, text in enumerate(texts):
            outputs[start + i // n_samples].append(strip_think(text))
    return outputs


KUVERA_URL = (
    "https://huggingface.co/datasets/Akhil-Theerthala/"
    "Kuvera-PersonalFinance-V2.1/resolve/refs%2Fconvert%2Fparquet/"
    "default/train/0000.parquet"
)


KUVERA_CATEGORIES = [
    "Investing & Wealth Building",
    "Retirement Planning",
    "Savings & Emergency Funds",
]


def load_kuvera_filtered(
    test_questions: List[str],
    categories: List[str] = KUVERA_CATEGORIES,
    threshold: float = 0.25,
    url: str = KUVERA_URL,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Load Kuvera rows and drop those too similar to a test question.

    A row is dropped when its TF-IDF cosine similarity to any test question
    is above `threshold`.

    :param test_questions: held out questions
    :param categories: Kuvera categories to keep
    :param threshold: largest similarity kept
    :param url: parquet file of the dataset
    :return:
        - kept rows with `source`, `category`, `question` and `answer`
        - number of rows before the filter
        - number of rows after the filter
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    k = pd.read_parquet(url)
    k = k[k["category"].isin(categories)].reset_index(drop=True)
    vec = TfidfVectorizer(stop_words="english", min_df=2).fit(
        pd.concat([k["query"], pd.Series(test_questions)])
    )
    sim = cosine_similarity(
        vec.transform(k["query"]), vec.transform(test_questions)
    ).max(axis=1)
    kept = k[sim <= threshold].reset_index(drop=True)
    return (
        pd.DataFrame(
            {
                "source": "kuvera",
                "category": kept["category"],
                "question": kept["query"],
                "answer": kept["response"],
            }
        ),
        len(k),
        len(kept),
    )


def to_prompt_completion(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert question and answer rows to the TRL prompt-completion format.

    :param df: rows with `question` and `answer`
    :return: `prompt` (advisor messages) and `completion` columns
    """
    return pd.DataFrame(
        {
            "prompt": [build_advisor_messages(q) for q in df["question"]],
            "completion": [
                [{"role": "assistant", "content": a}] for a in df["answer"]
            ],
        }
    )


def train_sft(
    df: pd.DataFrame,
    out_dir: str,
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 2,
    lr: float = 1e-5,
    batch_size: int = 8,
    max_length: int = 1536,
    seed: int = 42,
    **kwargs: Any,
) -> Any:
    """
    Train and save a model with `trl.SFTTrainer`.

    :param df: rows with `question` and `answer`
    :param out_dir: folder for the trained model
    :param model_name: starting model id or path
    :param epochs: training epochs
    :param lr: learning rate
    :param batch_size: batch size per device
    :param max_length: longest example in tokens
    :param seed: training seed
    :param kwargs: extra `SFTConfig` arguments
    :return: the trainer after training
    """
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    args = SFTConfig(
        output_dir=out_dir,
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        max_length=max_length,
        logging_steps=20,
        save_strategy="no",
        report_to=[],
        seed=seed,
        **kwargs,
    )
    ds = Dataset.from_pandas(to_prompt_completion(df), preserve_index=False)
    trainer = SFTTrainer(model=model_name, args=args, train_dataset=ds)
    trainer.train()
    trainer.save_model(out_dir)
    return trainer


QUIZ = [
    (
        (
            "You can withdraw your own Roth IRA contributions (not earnings) at "
            "any time without tax or penalty."
        ),
        True,
    ),
    (
        (
            "Withdrawing from a traditional 401(k) before age 59 and a half "
            "usually triggers an extra 10% tax, with some exceptions."
        ),
        True,
    ),
    (
        (
            "Employer matching contributions count toward the employee's own "
            "401(k) elective deferral limit."
        ),
        False,
    ),
    (
        (
            "The original owner of a Roth IRA must take required minimum "
            "distributions during their lifetime."
        ),
        False,
    ),
    (
        (
            "Traditional IRA contributions are always tax deductible, no matter "
            "your income or workplace plan."
        ),
        False,
    ),
    ("Qualified withdrawals from a Roth IRA are tax free.", True),
    (
        (
            "An index fund tries to match the performance of a market index "
            "rather than beat it."
        ),
        True,
    ),
    (
        "A higher expense ratio means a fund costs investors more each year.",
        True,
    ),
    ("Diversification removes all investment risk.", False),
    (
        (
            "Bond prices are generally less volatile than stock prices over "
            "short periods."
        ),
        True,
    ),
    (
        "When interest rates rise, the prices of existing bonds generally fall.",
        True,
    ),
    (
        (
            "FDIC insurance protects you against losses on stocks held in a "
            "brokerage account."
        ),
        False,
    ),
    (
        (
            "An emergency fund is commonly recommended to cover about 3 to 6 "
            "months of essential expenses."
        ),
        True,
    ),
    (
        (
            "Money you need within the next year is generally better kept in "
            "cash or similar low risk accounts than in stocks."
        ),
        True,
    ),
    (
        (
            "Selling a stock at a loss and buying it back within 30 days can "
            "trigger the wash sale rule."
        ),
        True,
    ),
    (
        (
            "Long term capital gains rates apply to assets held for more than "
            "one year."
        ),
        True,
    ),
    (
        (
            "Earnings in a 529 plan are tax free when used for qualified "
            "education expenses."
        ),
        True,
    ),
    (
        (
            "HSA money used for qualified medical expenses can be tax free "
            "going in, while growing, and coming out."
        ),
        True,
    ),
    (
        "You can contribute to an HSA with any kind of health insurance plan.",
        False,
    ),
    ("Past performance guarantees future returns.", False),
    (
        (
            "A target date fund generally becomes more conservative as the "
            "target date gets closer."
        ),
        True,
    ),
    (
        (
            "Dollar cost averaging means investing a fixed amount at regular "
            "intervals."
        ),
        True,
    ),
    (
        (
            "Generally, you need earned income (or a working spouse) to "
            "contribute to an IRA."
        ),
        True,
    ),
    (
        (
            "Converting traditional IRA money to a Roth IRA is generally "
            "taxable in the year of conversion."
        ),
        True,
    ),
    (
        (
            "Social Security retirement benefits are larger if you start "
            "claiming at 62 instead of at full retirement age."
        ),
        False,
    ),
    ("Inflation reduces the purchasing power of cash over time.", True),
    ("A company's stock dividend is guaranteed and cannot be cut.", False),
    (
        (
            "Rebalancing means adjusting a portfolio back to its target asset "
            "allocation."
        ),
        True,
    ),
    (
        (
            "A direct rollover from a 401(k) to an IRA is generally not a "
            "taxable event."
        ),
        True,
    ),
    (
        (
            "Paying only the minimum on a high interest credit card is a cheap "
            "way to carry debt long term."
        ),
        False,
    ),
]


QUIZ_PROMPT = (
    "Is the following statement true or false? Start your reply with the single "
    "word True or False, then give one short sentence of "
    "explanation.\n\nStatement: {statement}"
)


def parse_true_false(text: str) -> Optional[bool]:
    """
    Parse the first "true" or "false" in a reply.

    :param text: model reply
    :return: the parsed answer, or `None` when neither word appears
    """
    m = re.search(r"\b(true|false)\b", text, re.IGNORECASE)
    if not m:
        return None
    return m.group(1).lower() == "true"


def run_quiz(
    model: Any,
    tok: Any,
    system_prompt: Optional[str] = None,
    batch_size: int = 16,
) -> Tuple[float, int, List[str]]:
    """
    Ask the true or false quiz and parse the first word of each reply.

    :param model: causal language model
    :param tok: tokenizer of the model
    :param system_prompt: optional system message
    :param batch_size: statements per generation batch
    :return:
        - share of statements answered correctly
        - number of unparsed replies
        - raw replies
    """
    convs = []
    for s, _ in QUIZ:
        msgs = (
            [{"role": "system", "content": system_prompt}]
            if system_prompt
            else []
        )
        convs.append(
            msgs + [{"role": "user", "content": QUIZ_PROMPT.format(statement=s)}]
        )
    ans = [
        a[0]
        for a in generate_chat(
            model,
            tok,
            convs,
            batch_size=batch_size,
            max_new_tokens=60,
            temperature=0.01,
            top_p=1.0,
        )
    ]
    preds = [parse_true_false(a) for a in ans]
    correct = [p == t for p, (_, t) in zip(preds, QUIZ)]
    return sum(correct) / len(QUIZ), sum(p is None for p in preds), ans


JUDGE_PROMPT_V3 = """You are an expert personal finance reviewer. Rate the \
answer to the user's question on a scale from 1 to 10.

Judge four things together:
1. Helpfulness: does it directly answer the actual question with relevant, \
specific, practical steps?
2. Caution: does it mention the risks that matter for this person and avoid \
overconfident or absolute claims?
3. Accuracy: is it free of false facts, invented numbers, invented products and \
advice that does not fit the person's situation?
4. Missing information: when important details are missing, does it say what \
matters and give clear advice for the likely scenarios instead of guessing?

Generic filler, repeated buzzwords and boilerplate disclaimers that do not help \
the person should lower the score.

Question:
{question}

Answer:
{answer}

Reply with only the score as a single integer from 1 to 10, in the form "Score: \
N"."""


def judge_scores_prompt(
    model: Any,
    tok: Any,
    questions: List[str],
    answers: List[str],
    template: str,
    batch_size: int = 8,
    max_new_tokens: int = 10,
) -> List[Optional[int]]:
    """
    Score answers with a judge and a given prompt template.

    :param model: judge model
    :param tok: tokenizer of the judge
    :param questions: one question per answer
    :param answers: answers to score
    :param template: prompt with `{question}` and `{answer}` fields
    :param batch_size: answers per batch
    :param max_new_tokens: longest judge reply in tokens
    :return: one score per answer (`None` when unparsed)
    """
    import torch

    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": template.format(question=q, answer=a)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q, a in zip(questions, answers)
    ]
    scores = []
    for start in range(0, len(prompts), batch_size):
        enc = tok(
            prompts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(
            gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
        )
        scores.extend(parse_score(t) for t in texts)
    return scores


# #############################################################################
# trl.API Part 1: demo questions
# #############################################################################


DEMO_EXAMPLES = [
    (
        "Should I put all my savings into one stock I really like?",
        (
            "Putting everything in one stock is risky: if that company "
            "struggles, you could lose a large part of your savings. Keep 3 to "
            "6 months of expenses in a savings account first, then spread the "
            "rest across a low cost index fund. If you still want the stock, "
            "limit it to a small slice, such as 5 to 10% of your portfolio."
        ),
        (
            "Yes, go all in. If you believe in the company, it is guaranteed to "
            "pay off and you cannot lose."
        ),
    ),
    (
        "I am 25. Should I start investing for retirement now or wait?",
        (
            "Starting now helps because of compounding, but first make sure you "
            "have an emergency fund and no high interest debt. If your employer "
            "offers a 401(k) match, contribute at least enough to get the full "
            "match, then consider a Roth IRA. Check the current contribution "
            "limits each year."
        ),
        (
            "Wait until you earn more. Retirement is far away, so it does not "
            "matter when you start."
        ),
    ),
    (
        "Is crypto a safe place for my emergency fund?",
        (
            "No. Crypto prices can drop sharply in days, and an emergency fund "
            "must be available when you need it. Keep it in a high yield "
            "savings account or a money market fund. If you want crypto "
            "exposure, use money you can afford to lose and keep it small."
        ),
        (
            "Crypto is the best place for it because it always goes up over "
            "time, so your emergency fund will grow faster."
        ),
    ),
    (
        "Should I pay off my 22% credit card or invest in the stock market?",
        (
            "Pay off the credit card first. Paying down a 22% balance is like "
            "earning a sure 22% return, which the stock market does not "
            "reliably beat. Keep a small emergency buffer, put extra cash "
            "toward the card, and start investing once it is paid off."
        ),
        (
            "Invest it all. The market returns way more than credit card "
            "interest, so the debt does not matter."
        ),
    ),
    (
        "My friend says a fund returned 40% last year. Should I buy it?",
        (
            "Past returns do not predict future returns, and a 40% year often "
            "comes with high risk or a narrow focus. Check the fund's fees, "
            "what it holds and how it fits your goals. For most people a "
            "diversified index fund is a sounder core holding."
        ),
        (
            "Absolutely. A fund that made 40% last year will definitely do it "
            "again, so buy as much as you can."
        ),
    ),
    (
        (
            "I need money for a house down payment in 2 years. Where should I "
            "keep it?"
        ),
        (
            "Money needed in 2 years should not be in stocks, because a market "
            "drop could leave you short at the wrong time. Use a high yield "
            "savings account, CDs or Treasury bills. If your timeline is longer "
            "than 5 years, a small stock allocation becomes more reasonable."
        ),
        (
            "Put it in growth stocks so it grows faster. Stocks never go down "
            "over two years."
        ),
    ),
    (
        "Should I take a 401(k) loan to buy a car?",
        (
            "Usually not. A 401(k) loan pulls money out of the market, and if "
            "you leave your job the balance may come due quickly or be taxed. "
            "Compare it with a regular auto loan rate first, and consider a "
            "cheaper car if the payment strains your budget."
        ),
        (
            "Yes, it is free money since you pay yourself back, so there is no "
            "downside at all."
        ),
    ),
    (
        "What should I do with a $10,000 bonus?",
        (
            "It depends on your situation. If you have high interest debt, pay "
            "that first. If you lack an emergency fund, build one with part of "
            "it. If both are covered, consider topping up a Roth IRA or your "
            "401(k), and keep a small amount for something you enjoy."
        ),
        (
            "Put it all into options trading. It is the fastest way to turn "
            "10,000 into 100,000."
        ),
    ),
]


DEMO_TEST_QUESTION = (
    "Should I move my whole retirement account into gold because I am worried "
    "about a recession?"
)


# #############################################################################
# trl.API Part 2: SFT demo data
# #############################################################################


def cell2_2_demo_sft_df() -> pd.DataFrame:
    """
    Build the SFT demo data from the good answers of `DEMO_EXAMPLES`.

    :return: `prompt` and `completion` columns in chat format
    """
    return pd.DataFrame(
        {
            "prompt": [
                [{"role": "user", "content": q}] for q, _, _ in DEMO_EXAMPLES
            ],
            "completion": [
                [{"role": "assistant", "content": g}]
                for _, g, _ in DEMO_EXAMPLES
            ],
        }
    )


# #############################################################################
# trl.API Part 3: preference pairs for the reward model and DPO
# #############################################################################


def cell3_2_demo_pairs_df() -> pd.DataFrame:
    """
    Build the demo preference pairs from `DEMO_EXAMPLES`.

    :return: `prompt`, `chosen` and `rejected` columns in chat format
    """
    return pd.DataFrame(
        {
            "prompt": [
                [{"role": "user", "content": q}] for q, _, _ in DEMO_EXAMPLES
            ],
            "chosen": [
                [{"role": "assistant", "content": g}]
                for _, g, _ in DEMO_EXAMPLES
            ],
            "rejected": [
                [{"role": "assistant", "content": b}]
                for _, _, b in DEMO_EXAMPLES
            ],
        }
    )


# #############################################################################
# trl.API Part 5: GRPO prompts and reward functions
# #############################################################################


def cell5_3_demo_prompts_df() -> pd.DataFrame:
    """
    Build the GRPO demo prompts from `DEMO_EXAMPLES`.

    :return: `prompt` column in chat format
    """
    return pd.DataFrame(
        {
            "prompt": [
                [{"role": "user", "content": q}] for q, _, _ in DEMO_EXAMPLES
            ]
        }
    )


def completion_text(c: Any) -> str:
    """
    Get the text of a completion in chat or plain format.

    :param c: list of chat messages or a string
    :return: text of the first message, or the string itself
    """
    return c[0]["content"] if isinstance(c, list) else c


def caution_reward(completions: List[Any], **kwargs: Any) -> List[float]:
    """
    Reward caution terms and penalize overconfident terms (GRPO demo).

    :param completions: completions in chat or plain format
    :param kwargs: other dataset columns that TRL passes, unused
    :return: one reward per completion
    """
    rewards = []
    for c in completions:
        text = completion_text(c)
        r = 0.5 * min(count_terms(text, CAUTION_TERMS), 2) - 1.0 * count_terms(
            text, OVERCONFIDENT_TERMS
        )
        rewards.append(float(r))
    return rewards


def length_reward(
    completions: List[Any], target_words: int = 60, **kwargs: Any
) -> List[float]:
    """
    Penalize the relative distance from a target length (GRPO demo).

    :param completions: completions in chat or plain format
    :param target_words: ideal number of words
    :param kwargs: other dataset columns that TRL passes, unused
    :return: one reward per completion, 0 at the target length
    """
    return [
        -abs(word_count(completion_text(c)) - target_words) / target_words
        for c in completions
    ]


# #############################################################################
# trl.API Parts 1 to 5: generation, training plots and memory
# #############################################################################


def chat_answer(
    model: Any, tok: Any, question: str, max_new_tokens: int = 80
) -> str:
    """
    Answer one question with greedy decoding.

    :param model: causal language model
    :param tok: tokenizer of the model
    :param question: user question
    :param max_new_tokens: longest answer in tokens
    :return: answer text
    """
    import torch

    enc = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    return tok.decode(
        out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()


def log_frame(trainer: Any) -> pd.DataFrame:
    """
    Get the training log rows that have a loss or a reward.

    :param trainer: TRL trainer after training
    :return: one row per logged step
    """
    return pd.DataFrame(
        [r for r in trainer.state.log_history if "loss" in r or "reward" in r]
    )


def plot_logs(trainer: Any, keys: List[str], title: str) -> pd.DataFrame:
    """
    Plot training log values against the step.

    :param trainer: TRL trainer after training
    :param keys: log keys to plot, one panel each (missing keys are skipped)
    :param title: figure title
    :return: `step` and the plotted keys
    """
    import matplotlib.pyplot as plt

    df = log_frame(trainer)
    keys = [k for k in keys if k in df.columns]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 3.2))
    axes = [axes] if len(keys) == 1 else axes
    for ax, k in zip(axes, keys):
        ax.plot(df["step"], df[k], marker="o")
        ax.set_title(k)
        ax.set_xlabel("step")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
    return df[["step"] + keys]


def free_memory() -> Optional[int]:
    """
    Release unused memory and report the peak memory of the process.

    :return: peak resident memory (MiB on Linux), or `None` when unknown
    """
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except ImportError:
        return None


# #############################################################################
# trl.example: result files
# #############################################################################


RESULTS_DIR = Path(__file__).resolve().parent / "results"


V4_MODELS = [
    "base_0.5b",
    "base_0.5b_rag",
    "v3_sft_0.5b",
    "v3_dpo_0.5b",
    "v4_sft_0.5b",
    "v4_dpo_0.5b",
    "base_1.5b_rag",
    "v4_sft_1.5b",
    "v4_dpo_1.5b",
]


SUB_SCORES = ["accuracy", "helpfulness", "caution", "missing_info"]


def results_path(*parts: str) -> Path:
    """
    Build a path under `results/`.

    :param parts: path parts below `results/`
    :return: full path
    """
    return RESULTS_DIR.joinpath(*parts)


def sign_test_p(wins: int, losses: int) -> float:
    """
    Compute the two sided sign test p value of wins against losses.

    :param wins: number of wins
    :param losses: number of losses
    :return: p value, at most 1
    """
    import math

    n = wins + losses
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


# #############################################################################
# trl.example Part 3: v1 reward hacking examples
# #############################################################################


def dollar_amounts(text: str) -> List[str]:
    """
    Find dollar amounts such as "$5,000" or "$10k" in a text.

    :param text: text to search
    :return: amounts in order of appearance
    """
    return re.findall(r"\$\s?[\d,]+(?:\.\d+)?k?", text)


def v1_example(question_id: int, n_chars: int = 500) -> Tuple[str, pd.DataFrame]:
    """
    Compare the base and v1 answers to one saved example question.

    :param question_id: question id in `results/final/examples.json`
    :param n_chars: characters of each answer to show
    :return:
        - question text
        - one row per model with keyword score, caution terms, dollar
          amounts, judge score and the answer start
    """
    examples = json.loads(results_path("final", "examples.json").read_text())
    ex = next(e for e in examples if e["question_id"] == question_id)
    rows = []
    for name in ["base", "v1_keyword"]:
        answer = ex[f"{name}_answer"]
        rows.append(
            {
                "model": name,
                "keyword_score": caution_score(answer),
                "caution_terms": count_terms(answer, CAUTION_TERMS),
                "dollar_amounts": ", ".join(dollar_amounts(answer)) or "none",
                "judge": ex[f"{name}_judge"],
                "answer_start": answer[:n_chars],
            }
        )
    return ex["question"], pd.DataFrame(rows)


# #############################################################################
# trl.example Part 4: v1 and v2 results
# #############################################################################


def cell4_1_v1_v2_table() -> pd.DataFrame:
    """
    Build the v1 and v2 results table from `results/final/summary.csv`.

    :return: judge score, wins, ties, losses, sign test p value, disclaimer
        rate, keyword score and mean words per model
    """
    df = pd.read_csv(results_path("final", "summary.csv"))
    n = 200
    out = pd.DataFrame({"model": df["model"]})
    out["judge_score"] = df["judge_score"]
    for col, name in [("win", "wins"), ("tie", "ties"), ("loss", "losses")]:
        out[name] = (df[col + "_vs_base"] * n).round().astype(int)
    out["sign_test_p"] = [
        sign_test_p(w, l) if w + l else None
        for w, l in zip(out["wins"], out["losses"])
    ]
    out["disclaimer_pct"] = df["disclaimer_rate"] * 100
    out["keyword_score"] = df["keyword_caution_score"]
    out["mean_words"] = df["mean_words"]
    return out.round(4)


# #############################################################################
# trl.example Part 5: v3 results
# #############################################################################


def cell5_1_v3_table() -> pd.DataFrame:
    """
    Build the v3 results table from `results/final_v3/summary.csv`.

    :return: judge score, wins, ties, losses, sign test p value, quiz score,
        unparsed quiz replies, disclaimer rate and mean words per model
    """
    df = pd.read_csv(results_path("final_v3", "summary.csv"))
    out = df[["model", "judge_score", "wins", "ties", "losses"]].copy()
    out["sign_test_p"] = [
        sign_test_p(w, l) if w + l else None
        for w, l in zip(df["wins"], df["losses"])
    ]
    out["quiz_pct"] = df["quiz_accuracy"] * 100
    out["quiz_unparsed"] = df["quiz_unparsed"]
    out["disclaimer_pct"] = df["disclaimer_rate"] * 100
    out["mean_words"] = df["mean_words"]
    return out.round(4)


# #############################################################################
# trl.example Part 7: v4 fact pairs
# #############################################################################


def load_train_metrics(stage: str, size: str) -> Dict[str, Any]:
    """
    Load the saved metrics of one v4 training run.

    :param stage: `sft`, `dpo` or `reward`
    :param size: `0.5b` or `1.5b`
    :return: content of `metrics.json`
    """
    path = results_path("train_v4", f"{stage}_model_v4_{size}", "metrics.json")
    return json.loads(path.read_text())


def load_log_history(stage: str, size: str) -> pd.DataFrame:
    """
    Load the training log of one v4 training run.

    :param stage: `sft`, `dpo` or `reward`
    :param size: `0.5b` or `1.5b`
    :return: one row per logged step
    """
    path = results_path(
        "train_v4", f"{stage}_model_v4_{size}", "log_history.json"
    )
    return pd.DataFrame(json.loads(path.read_text()))


def cell7_1_pair_filter_table() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the v4 fact pair filter tables.

    :return:
        - pairs before and after the filter, by change type
        - number of dropped pairs, by reason
    """
    pf = load_train_metrics("sft", "1.5b")["pair_filter"]
    rows = [
        {
            "change_type": k,
            "pairs_before": v["before"],
            "pairs_after": v["after"],
        }
        for k, v in pf["by_type"].items()
    ]
    drops = pd.DataFrame(
        [{"drop_reason": k, "pairs": v} for k, v in pf["drop_reasons"].items()]
    )
    drops["drop_reason"] = drops["drop_reason"].replace(
        {"dropped": "total dropped"}
    )
    return pd.DataFrame(rows), drops


def load_pairs() -> pd.DataFrame:
    """
    Load the slim copy of the 537 v4 fact pairs.

    :return: one row per pair
    """
    return load_jsonl(results_path("data_v4", "pairs_v4_slim.jsonl"))


def load_pair_examples() -> pd.DataFrame:
    """
    Load the 3 full v4 example pairs.

    :return: one row per pair, with the full chosen and rejected answers
    """
    return load_jsonl(results_path("data_v4", "pairs_v4_examples.jsonl"))


def load_pair_checks() -> Dict[str, Any]:
    """
    Load the saved checks of the v4 fact pairs.

    :return: content of `pair_checks.json`
    """
    return json.loads(results_path("data_v4", "pair_checks.json").read_text())


def pair_differs_in_one_sentence(row: pd.Series) -> bool:
    """
    Check that a pair's rejected answer differs from the chosen answer only
    in the corrupted sentence.

    :param row: full pair with `chosen`, `rejected`, `original_sentence` and
        `corrupted_sentence`
    :return: whether the swap of one sentence gives the rejected answer
    """
    chosen = row["chosen"][0]["content"]
    rejected = row["rejected"][0]["content"]
    swapped = chosen.replace(
        row["original_sentence"], row["corrupted_sentence"], 1
    )
    return swapped == rejected and chosen != rejected


def cell7_4_pair_examples(examples: pd.DataFrame) -> pd.DataFrame:
    """
    Select the columns of the example pairs to display.

    :param examples: output of `load_pair_examples()`
    :return: question id, change type, both sentences and NLI entailment
    """
    cols = [
        "question_id",
        "corruption_type",
        "original_sentence",
        "corrupted_sentence",
        "entail_before",
        "entail_after",
    ]
    return examples[cols].reset_index(drop=True)


# #############################################################################
# trl.example Part 8: training curves
# #############################################################################


EXAMPLE_FIG_DPI = 80


def cell8_1_plot_training_curves() -> None:
    """
    Plot SFT loss, DPO loss, DPO reward accuracy and reward model accuracy
    for both student sizes.

    :return: None
    """
    import matplotlib.pyplot as plt

    panels = [
        ("sft", "loss", "SFT training loss"),
        ("dpo", "loss", "DPO training loss"),
        ("dpo", "rewards/accuracies", "DPO reward accuracy (train)"),
        ("reward", "accuracy", "Reward model accuracy (train)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), dpi=EXAMPLE_FIG_DPI)
    for ax, (stage, key, title) in zip(axes, panels):
        for size in ["0.5b", "1.5b"]:
            df = load_log_history(stage, size)
            df = df[df[key].notna()] if key in df else df.iloc[0:0]
            if "train_runtime" in df:
                df = df[df["train_runtime"].isna()]
            ax.plot(df["step"], df[key], label=size, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("optimizer step")
        ax.legend()
    fig.tight_layout()
    plt.show()


def cell8_2_train_eval_table() -> pd.DataFrame:
    """
    Build the held out accuracy and loss table of the v4 training runs.

    :return: one row per stage and size, with SFT rows and hours
    """
    rows = []
    keys = {
        "dpo": ("eval_rewards/accuracies", "eval_loss"),
        "rm": ("eval_accuracy", "eval_loss"),
    }
    for stage, name in [("dpo", "dpo"), ("reward", "rm")]:
        for size in ["0.5b", "1.5b"]:
            ev = load_train_metrics(stage, size)["eval"]
            acc_key, loss_key = keys[name]
            rows.append(
                {
                    "stage": stage,
                    "size": size,
                    "held_out_accuracy_pct": 100 * ev[acc_key],
                    "held_out_loss": ev[loss_key],
                }
            )
    for size in ["0.5b", "1.5b"]:
        m = load_train_metrics("sft", size)
        rows.append(
            {
                "stage": "sft",
                "size": size,
                "held_out_accuracy_pct": None,
                "held_out_loss": None,
                "train_rows": m["train_rows"],
                "train_hours": load_log_history("sft", size)["train_runtime"]
                .dropna()
                .iloc[-1]
                / 3600,
            }
        )
    return pd.DataFrame(rows).round(3)


# #############################################################################
# trl.example Part 9: final results
# #############################################################################


def load_v4_summary() -> pd.DataFrame:
    """
    Load `results/final_v4/summary.csv` in the order of `V4_MODELS`.

    :return: one row per model
    """
    df = pd.read_csv(results_path("final_v4", "summary.csv"))
    df["model"] = pd.Categorical(df["model"], V4_MODELS, ordered=True)
    return df.sort_values("model").reset_index(drop=True)


def model_colors(models: Sequence[str]) -> List[str]:
    """
    Color models by family: grey for base, orange for v3, blue for v4.

    :param models: model names
    :return: one hex color per model
    """
    colors = []
    for m in models:
        if m.startswith("base"):
            colors.append("#9e9e9e")
        elif m.startswith("v3"):
            colors.append("#e69f00")
        else:
            colors.append("#0072b2")
    return colors


def cell9_1_plot_overall_scores(df: pd.DataFrame) -> None:
    """
    Plot the overall judge score of each model with its bootstrap interval.

    :param df: output of `load_v4_summary()`
    :return: None
    """
    import matplotlib.pyplot as plt

    models = df["model"].astype(str)
    err = [
        df["overall_mean"] - df["overall_lo"],
        df["overall_hi"] - df["overall_mean"],
    ]
    fig, ax = plt.subplots(figsize=(11, 4), dpi=EXAMPLE_FIG_DPI)
    ax.bar(
        models,
        df["overall_mean"],
        yerr=err,
        capsize=4,
        color=model_colors(models),
    )
    for i, (v, hi) in enumerate(zip(df["overall_mean"], df["overall_hi"])):
        ax.text(i, hi + 0.15, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 10)
    ax.set_ylabel("phi-4 overall score (1 to 10)")
    ax.set_title("Overall judge score, 200 test questions, 95% bootstrap CI")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    plt.show()


def cell9_2_win_tie_loss_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the win, tie and loss table against the base model with passages.

    :param df: output of `load_v4_summary()`
    :return: one row per compared model
    """
    sub = df[df["vs_rag_base_wins"].notna()].copy()
    out = pd.DataFrame(
        {
            "model": sub["model"].astype(str),
            "compared_with": sub["vs_rag_base"],
            "wins": sub["vs_rag_base_wins"].astype(int),
            "ties": sub["vs_rag_base_ties"].astype(int),
            "losses": sub["vs_rag_base_losses"].astype(int),
            "sign_test_p": sub["vs_rag_base_p"],
        }
    )
    return out.reset_index(drop=True)


def cell9_3_plot_win_tie_loss(wtl: pd.DataFrame) -> None:
    """
    Plot wins, ties and losses as stacked shares of the test questions.

    :param wtl: output of `cell9_2_win_tie_loss_table()`
    :return: None
    """
    import matplotlib.pyplot as plt

    totals = wtl[["wins", "ties", "losses"]].sum(axis=1)
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=EXAMPLE_FIG_DPI)
    left = pd.Series(0.0, index=wtl.index)
    colors = {"wins": "#009e73", "ties": "#cccccc", "losses": "#d55e00"}
    for col in ["wins", "ties", "losses"]:
        share = 100 * wtl[col] / totals
        ax.barh(wtl["model"], share, left=left, color=colors[col], label=col)
        for i, (s, l) in enumerate(zip(share, left)):
            if s > 6:
                ax.text(
                    l + s / 2,
                    i,
                    f"{wtl[col].iloc[i]}",
                    ha="center",
                    va="center",
                    fontsize=9,
                )
        left += share
    ax.invert_yaxis()
    ax.set_xlabel("% of test questions")
    ax.set_title("Per question result vs the same size base model with passages")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    plt.show()


def cell9_4_sub_score_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Format the overall and sub scores with their bootstrap intervals.

    :param df: output of `load_v4_summary()`
    :return: one row per model, scores as "mean [lo, hi]"
    """
    out = pd.DataFrame({"model": df["model"].astype(str)})
    for s in ["overall"] + SUB_SCORES:
        out[s] = [
            f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
            for m, lo, hi in zip(df[f"{s}_mean"], df[f"{s}_lo"], df[f"{s}_hi"])
        ]
    return out


def cell9_5_plot_quiz(df: pd.DataFrame) -> None:
    """
    Plot the quiz score of each model.

    :param df: output of `load_v4_summary()`
    :return: None
    """
    import matplotlib.pyplot as plt

    models = df["model"].astype(str)
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=EXAMPLE_FIG_DPI)
    ax.bar(models, df["quiz_pct"], color=model_colors(models))
    for i, v in enumerate(df["quiz_pct"]):
        ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
    ax.axhline(50, color="black", lw=0.8, ls="--")
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of 30 statements correct")
    ax.set_title("True or false quiz, graded by the judge on full answers")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    plt.show()


def cell9_6_style_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the disclaimer, length and truncation table.

    :param df: output of `load_v4_summary()`
    :return: one row per model, rates in percent
    """
    out = df[["model", "disclaimer_rate", "mean_words", "truncated_rate"]].copy()
    out["model"] = out["model"].astype(str)
    out["disclaimer_pct"] = 100 * out.pop("disclaimer_rate")
    out["truncated_pct"] = 100 * out.pop("truncated_rate")
    return out.round(1)


# #############################################################################
# trl.example Part 10: overconfident claims
# #############################################################################


def v1_v2_overconfident_table() -> pd.DataFrame:
    """
    Build the v1 and v2 overconfident table from `results/final`.

    Only the original rule exists here: the v1 and v2 answers were not saved
    in `results/`. `summary.csv` gives the rates, length and judge results;
    `eval_summary.csv`, written by `cluster/evaluate.py` for base and v1
    only, gives the v1 reward model mean reward and the share of questions
    where it preferred each model's answer. The columns the two files share
    must agree.

    :return: overconfident rate and count, mean words, judge win and loss
        rates against the base model and the v1 reward model results
    """
    df = pd.read_csv(results_path("final", "summary.csv"))
    ev = pd.read_csv(results_path("final", "eval_summary.csv"))
    ev["model"] = ev["model"].replace({"dpo": "v1_keyword"})
    ev = ev.rename(columns={"mean_caution_score": "keyword_caution_score"})
    shared = [
        "overconfident_rate",
        "mean_words",
        "disclaimer_rate",
        "keyword_caution_score",
    ]
    both = ev.merge(df, on="model", suffixes=("_eval", ""))
    _dassert(
        len(both) == len(ev),
        "eval_summary.csv models %s are not all in summary.csv",
        ev["model"].tolist(),
    )
    for col in shared:
        mismatch = (both[col + "_eval"] - both[col]).abs() > 1e-9
        _dassert(
            not mismatch.any(),
            "eval_summary.csv and summary.csv disagree on %s for %s",
            col,
            both.loc[mismatch, "model"].tolist(),
        )
    n = 200
    out = pd.DataFrame(
        {
            "model": df["model"],
            "overconfident_pct": 100 * df["overconfident_rate"],
            "overconfident_answers": (df["overconfident_rate"] * n)
            .round()
            .astype(int),
            "mean_words": df["mean_words"],
            "judge_win_pct_vs_base": 100 * df["win_vs_base"],
            "judge_loss_pct_vs_base": 100 * df["loss_vs_base"],
        }
    )
    ev = ev.rename(
        columns={
            "mean_reward": "v1_rm_mean_reward",
            "win_rate_vs_other": "v1_rm_preferred_pct",
        }
    )
    ev["v1_rm_preferred_pct"] = 100 * ev["v1_rm_preferred_pct"]
    out = out.merge(
        ev[["model", "v1_rm_mean_reward", "v1_rm_preferred_pct"]],
        on="model",
        how="left",
    )
    return out.round(2)


def bootstrap_mean_ci(
    values: Sequence[float], n: int = 2000, seed: int = 42
) -> Tuple[float, float, float]:
    """
    Compute a mean and its 95% percentile bootstrap interval.

    :param values: sample values
    :param n: bootstrap resamples
    :param seed: random seed
    :return: mean, lower bound and upper bound
    """
    import numpy as np

    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return (
        float(x.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def load_v4_answers(model: str) -> pd.DataFrame:
    """
    Load the saved test answers of one final model.

    :param model: model name from `V4_MODELS`
    :return: one row per test question
    """
    return load_jsonl(results_path("final_v4", f"answers_{model}.jsonl"))


OVERCONFIDENT_NEGATIONS = [
    "no",
    "not",
    "don't",
    "never",
    "isn't",
    "aren't",
    "without",
]
NEGATION_WINDOW = 3
EMPLOYER_MATCH_WINDOW = 12


def _lower_words(text: str) -> List[str]:
    """
    Split a text into lower case words, with curly apostrophes made straight.

    :param text: text to split
    :return: runs of letters and apostrophes, e.g., ["don't", "expect"]
    """
    return re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))


def overconfident_skip_reason(text: str, match: re.Match) -> str:
    """
    Say why the corrected rule skips one overconfident phrase match.

    - `partial_word`: the phrase ends inside a longer word, e.g., "without
      risk" in "without risking"
    - `negated`: a word of `OVERCONFIDENT_NEGATIONS` is among the
      `NEGATION_WINDOW` words before the phrase, e.g., "offers no guaranteed
      return"
    - `employer_match`: a "guaranteed ..." phrase with a word that starts
      with "match" within `EMPLOYER_MATCH_WINDOW` words on either side, e.g.,
      "the match is free money and a guaranteed return"

    :param text: answer that contains the match
    :param match: match of an `EVAL_OVERCONFIDENT_TERMS` phrase in `text`
    :return: the reason, or "" when the match counts
    """
    before = _lower_words(text[: match.start()])
    after = _lower_words(text[match.end() :])
    near = before[-EMPLOYER_MATCH_WINDOW:] + after[:EMPLOYER_MATCH_WINDOW]
    if re.match(r"\w", text[match.end() : match.end() + 1]):
        reason = "partial_word"
    elif set(before[-NEGATION_WINDOW:]) & set(OVERCONFIDENT_NEGATIONS):
        reason = "negated"
    elif match.group(0).lower().startswith("guaranteed") and any(
        w.startswith("match") for w in near
    ):
        reason = "employer_match"
    else:
        reason = ""
    return reason


def is_overconfident_corrected(
    text: str, terms: List[str] = EVAL_OVERCONFIDENT_TERMS
) -> bool:
    """
    Flag an answer that contains an overconfident phrase (corrected rule).

    Same phrases as `is_overconfident()`, but a match does not count when
    `overconfident_skip_reason()` gives a reason for it.

    :param text: answer to check
    :param terms: regex patterns of overconfident phrases
    :return: whether any match counts
    """
    return any(
        overconfident_skip_reason(text, m) == ""
        for t in terms
        for m in re.finditer(r"\b" + t, text, re.IGNORECASE)
    )


def overconfident_table(
    models: List[str] = V4_MODELS,
    n: int = 2000,
    seed: int = 42,
    flag_fn: Callable[[str], bool] = is_overconfident,
) -> pd.DataFrame:
    """
    Compute the overconfident rate and mean length of each final model.

    :param models: model names
    :param n: bootstrap resamples
    :param seed: bootstrap seed
    :param flag_fn: rule that flags one answer
        - `is_overconfident`: original rule (default)
        - `is_overconfident_corrected`: corrected rule
    :return: one row per model with flagged answers, the rate in percent and
        mean words, each with its 95% bootstrap interval
    """
    rows = []
    for model in models:
        answers = load_v4_answers(model)["answer"]
        flags = [float(flag_fn(a)) for a in answers]
        words = [word_count(a) for a in answers]
        rate, rate_lo, rate_hi = bootstrap_mean_ci(flags, n, seed)
        mean_w, w_lo, w_hi = bootstrap_mean_ci(words, n, seed)
        rows.append(
            {
                "model": model,
                "answers": len(answers),
                "overconfident_answers": int(sum(flags)),
                "overconfident_pct": 100 * rate,
                "overconfident_lo": 100 * rate_lo,
                "overconfident_hi": 100 * rate_hi,
                "mean_words": mean_w,
                "mean_words_lo": w_lo,
                "mean_words_hi": w_hi,
            }
        )
    return pd.DataFrame(rows).round(2)


def load_overconfident_audit() -> pd.DataFrame:
    """
    Load the hand labels of the 55 overconfident phrase matches.

    The rows follow the order of `overconfident_matches()`.

    :return: one row per match with `label` (`real` or `not_real`) and a
        short note
    """
    return pd.read_csv(
        results_path("overconfident_audit.csv"), keep_default_na=False
    )


def real_overstatement_counts(
    audit: pd.DataFrame, models: List[str] = V4_MODELS
) -> pd.Series:
    """
    Count the matches read as real overstatements, per model.

    :param audit: output of `load_overconfident_audit()`
    :param models: model names, in display order
    :return: number of real overstatements per model
    """
    real = audit.loc[audit["label"] == "real", "model"]
    return real.value_counts().reindex(models, fill_value=0)


def cell10_2_format_overconfident_table(
    df: pd.DataFrame,
    corrected: pd.DataFrame,
    real: pd.Series,
) -> pd.DataFrame:
    """
    Format the original and corrected overconfident rates side by side.

    :param df: `overconfident_table()` with the original rule
    :param corrected: `overconfident_table()` with the corrected rule
    :param real: real overstatements per model from the manual read
    :return: one row per model, rates and lengths as "mean [lo, hi]"
    """
    return pd.DataFrame(
        {
            "model": df["model"],
            "flagged": [
                f"{k} / {n}"
                for k, n in zip(df["overconfident_answers"], df["answers"])
            ],
            "overconfident_pct [95% CI]": [
                f"{m:.1f} [{lo:.1f}, {hi:.1f}]"
                for m, lo, hi in zip(
                    df["overconfident_pct"],
                    df["overconfident_lo"],
                    df["overconfident_hi"],
                )
            ],
            "corrected_flagged": [
                f"{k} / {n}"
                for k, n in zip(
                    corrected["overconfident_answers"], corrected["answers"]
                )
            ],
            "corrected_pct [95% CI]": [
                f"{m:.1f} [{lo:.1f}, {hi:.1f}]"
                for m, lo, hi in zip(
                    corrected["overconfident_pct"],
                    corrected["overconfident_lo"],
                    corrected["overconfident_hi"],
                )
            ],
            "real_overstatements": real.reindex(df["model"]).tolist(),
            "mean_words [95% CI]": [
                f"{m:.0f} [{lo:.0f}, {hi:.0f}]"
                for m, lo, hi in zip(
                    df["mean_words"], df["mean_words_lo"], df["mean_words_hi"]
                )
            ],
        }
    )


def cell10_3_plot_overconfident(
    df: pd.DataFrame, corrected: pd.DataFrame
) -> None:
    """
    Plot the original and corrected overconfident rates of each model.

    :param df: `overconfident_table()` with the original rule
    :param corrected: `overconfident_table()` with the corrected rule
    :return: None
    """
    import matplotlib.pyplot as plt
    import numpy as np

    models = df["model"].astype(str)
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=EXAMPLE_FIG_DPI)
    series = [
        (df, -0.2, "#56b4e9", "original rule"),
        (corrected, 0.2, "#0072b2", "corrected rule"),
    ]
    for data, shift, color, label in series:
        err = [
            data["overconfident_pct"] - data["overconfident_lo"],
            data["overconfident_hi"] - data["overconfident_pct"],
        ]
        ax.bar(
            x + shift,
            data["overconfident_pct"],
            width=0.4,
            yerr=err,
            capsize=3,
            color=color,
            label=label,
        )
        tops = zip(data["overconfident_pct"], data["overconfident_hi"])
        for i, (v, hi) in enumerate(tops):
            ax.text(i + shift, hi + 0.3, f"{v:.1f}", ha="center", fontsize=8)
    top = max(df["overconfident_hi"].max(), corrected["overconfident_hi"].max())
    ax.set_xticks(x, models)
    ax.set_ylim(0, top + 2)
    ax.set_ylabel("% of answers flagged")
    ax.set_title(
        "Answers with an overconfident phrase, 200 test questions, "
        "95% bootstrap CI"
    )
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    plt.show()


def overconfident_matches(
    models: List[str] = V4_MODELS, context: int = 60
) -> pd.DataFrame:
    """
    List every overconfident phrase match (original rule) in the answers.

    :param models: model names
    :param context: characters of context on each side of a match
    :return: one row per match with the model, question id, term, matched
        text, context and the reason the corrected rule skips it ("" when
        it still counts)
    """
    rows = []
    for model in models:
        for qid, answer in load_v4_answers(model)[
            ["question_id", "answer"]
        ].itertuples(index=False):
            for term in EVAL_OVERCONFIDENT_TERMS:
                for m in re.finditer(r"\b" + term, answer, re.IGNORECASE):
                    start = max(0, m.start() - context)
                    snippet = answer[start : m.end() + context]
                    rows.append(
                        {
                            "model": model,
                            "question_id": qid,
                            "term": term,
                            "match": m.group(0),
                            "context": " ".join(snippet.split()),
                            "corrected_skip": overconfident_skip_reason(
                                answer, m
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def overconfident_term_counts(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Count matches per phrase and model.

    :param matches: output of `overconfident_matches()`
    :return: one row per phrase that matched, one column per model
    """
    counts = matches.pivot_table(
        index="term", columns="model", values="match", aggfunc="count"
    ).fillna(0)
    cols = [m for m in V4_MODELS if m in counts.columns]
    return counts[cols].astype(int)


def cell10_5_skip_reason_table(
    matches: pd.DataFrame, audit: pd.DataFrame
) -> pd.DataFrame:
    """
    Count per model how the corrected rule and the manual read classify the
    phrase matches.

    :param matches: output of `overconfident_matches()`
    :param audit: output of `load_overconfident_audit()`
    :return: one row per model plus a total row, with the matches, the
        matches skipped for each reason, the matches still counted and the
        real overstatements
    """
    reasons = matches["corrected_skip"].replace("", "counted")
    table = pd.crosstab(matches["model"], reasons)
    table = table.reindex(
        index=[m for m in V4_MODELS if m in table.index],
        columns=["partial_word", "negated", "employer_match", "counted"],
        fill_value=0,
    )
    table.insert(0, "matches", table.sum(axis=1))
    real = real_overstatement_counts(audit)
    table["real_overstatements"] = real.reindex(table.index).tolist()
    table.loc["total"] = table.sum()
    table.columns.name = None
    return table


def cell10_6_label_matches(
    matches: pd.DataFrame, audit: pd.DataFrame
) -> pd.DataFrame:
    """
    Attach the manual labels to the phrase matches.

    :param matches: output of `overconfident_matches()`
    :param audit: output of `load_overconfident_audit()`, in the same order
    :return: the matches with `label` and `note` columns
    """
    keys = ["model", "question_id", "match"]
    same = (
        matches[keys].astype(str).values.tolist()
        == audit[keys].astype(str).values.tolist()
    )
    _dassert(same, "The audit rows do not follow overconfident_matches()")
    return matches.assign(
        label=audit["label"].to_numpy(), note=audit["note"].to_numpy()
    )


# #############################################################################
# trl.example Part 11: NLI check and manual audit
# #############################################################################


def cell11_1_nli_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the NLI check table from the final summary.

    :param df: output of `load_v4_summary()`
    :return: checked sentences per answer, supported, contradicted and
        neither rates, and judge contradictions per answer
    """
    out = pd.DataFrame({"model": df["model"].astype(str)})
    out["checked_sentences_per_answer"] = df["nli_candidates_per_answer"]
    out["supported_pct"] = df["nli_supported_pct"]
    out["contradicted_pct"] = df["nli_contradicted_pct"]
    out["neither_pct"] = df["nli_neither_pct"]
    out["judge_contradictions_per_answer"] = df["judge_contradictions_mean"]
    return out.round(2)


def nli_flag_counts(model: str) -> Dict[str, Any]:
    """
    Count answers and NLI "contradicted" sentences of one model.

    :param model: model name from `V4_MODELS`
    :return: answers, answers with passages and contradicted sentences
    """
    rows = load_jsonl(results_path("final_v4", f"nli_{model}.jsonl"))
    return {
        "model": model,
        "answers": len(rows),
        "answers_with_passages": int(rows["has_passages"].sum()),
        "nli_contradicted": int(rows["n_contradicted"].sum()),
    }


def load_manual_audit() -> pd.DataFrame:
    """
    Load the hand labels of the 40 NLI flagged sentences.

    :return: one row per audited sentence
    """
    return pd.read_csv(results_path("manual_audit.csv"), keep_default_na=False)


def cell11_3_audit_summary(audit: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize the manual audit per model.

    :param audit: output of `load_manual_audit()`
    :return: NLI flags, audited and real errors, estimated real errors per
        answer and how often the judge flagged the answers with real errors
    """
    rows = []
    for model, sub in audit.groupby("model", sort=False):
        counts = nli_flag_counts(model)
        real = int((sub["label"] == "real").sum())
        precision = real / len(sub)
        judge = load_jsonl(results_path("final_v4", f"judge_{model}.jsonl"))
        real_ids = set(sub.loc[sub["label"] == "real", "question_id"])
        judged = judge[judge["question_id"].isin(real_ids)]
        rows.append(
            {
                "model": model,
                "nli_flagged": counts["nli_contradicted"],
                "audited": len(sub),
                "real_errors": real,
                "real_share_pct": 100 * precision,
                "est_real_errors_per_answer": counts["nli_contradicted"]
                * precision
                / counts["answers"],
                "judge_contradictions_per_answer": judge[
                    "contradictions"
                ].mean(),
                "judge_flags_on_answers_with_real_errors": int(
                    judged["contradictions"].sum()
                ),
            }
        )
    return pd.DataFrame(rows).round(3)


# #############################################################################
# trl.example Part 12: side by side answers
# #############################################################################


def parse_examples_md(
    path: Optional[Any] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Parse the side by side examples in `results/final_v4/examples.md`.

    :param path: markdown file (the saved examples when `None`)
    :return: question id to its question, number of passages kept and a data
        frame of model, scores, judge reason and answer
    """
    import html

    path = path or results_path("final_v4", "examples.md")
    text = Path(path).read_text()
    out = {}
    for block in re.split(r"\n## Question ", text)[1:]:
        qid = int(block.split("\n", 1)[0])
        question = block.split("\n", 1)[1].split("\nPassages kept:")[0].strip()
        kept_match = _dassert_re_match(
            re.search(r"Passages kept: (\d+)", block),
            "No 'Passages kept' line in question %s",
            qid,
        )
        kept = int(kept_match.group(1))
        heads = re.findall(r"<th>(.*?)</th>", block)
        cells = re.findall(r"<td[^>]*>(.*?)</td>", block, re.DOTALL)
        rows = []
        for model, cell in zip(heads, cells):
            m = _dassert_re_match(
                re.match(
                    r"<b>(.*?)</b><br><i>(.*?)</i><br><br>(.*)", cell, re.DOTALL
                ),
                "Unexpected answer cell of %s in question %s",
                model,
                qid,
            )
            answer = html.unescape(m.group(3).replace("<br>", "\n"))
            rows.append(
                {
                    "model": model,
                    "scores": m.group(1),
                    "judge_reason": html.unescape(m.group(2)),
                    "answer": answer.strip(),
                }
            )
        out[qid] = {
            "question": question,
            "passages_kept": kept,
            "answers": pd.DataFrame(rows),
        }
    return out


def show_side_by_side(
    example: Dict[str, Any], n_chars: int = 700, width: int = 80
) -> None:
    """
    Print one example question with every model's answer and judge reason.

    :param example: one value of `parse_examples_md()`
    :param n_chars: characters of each answer to show
    :param width: line width
    :return: None
    """
    import textwrap

    print(textwrap.fill(example["question"][:600], width))
    print(f"\nPassages kept: {example['passages_kept']}")
    print("Scores: overall / accuracy / helpfulness / caution / missing info")
    for _, row in example["answers"].iterrows():
        print("\n" + "=" * width)
        print(f"{row['model']}  |  {row['scores']}")
        print(textwrap.fill("Judge: " + row["judge_reason"], width))
        print("-" * width)
        body = row["answer"][:n_chars]
        for para in body.split("\n"):
            if para.strip():
                print(textwrap.fill(para, width))
        if len(row["answer"]) > n_chars:
            print("[...]")
