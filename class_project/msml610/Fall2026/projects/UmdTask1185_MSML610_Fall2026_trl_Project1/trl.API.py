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
# # Learn `trl` in 60 Minutes: The API
#
# - `trl` (Transformer Reinforcement Learning) is the Hugging Face library to
#   _post-train_ language models: it takes a pre-trained model and steers it
#   towards a goal that is hard to write as a plain loss (a format, a style, a
#   preference, a task with a checkable answer)
# - This notebook walks through the four trainers of the alignment recipe on
#   one small task, labeling financial tweets as `bearish`, `bullish`, or
#   `neutral`:
#   - Part 1: datasets and their formats
#   - Part 2: supervised fine-tuning with `SFTTrainer`
#   - Part 3: reward modeling with `RewardTrainer`
#   - Part 4: preference optimization with `DPOTrainer`
#   - Part 5: reinforcement learning with `GRPOTrainer` and a custom reward
#     function
#   - Part 6: cheat sheet of the main knobs, and comparison with `trlx`
# - Each trainer runs for a few dozen steps only, to show the API and the logs:
#   the full experiment with the evaluation is in `trl.example.ipynb`
# - Version: `trl==1.20.0` (pinned in `requirements.txt`): the `trl` API changes
#   often across releases, and the notes below flag what changed recently

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import os

import pandas as pd
import torch
import transformers
import trl
from IPython.display import display

import trl_utils as utils

# %%
# Initialize the notebook logger (uses `helpers` in the class container).
_LOG = logging.getLogger(__name__)
try:
    import helpers.hnotebook as hnotebook

    hnotebook.config_notebook()
except ImportError:
    pass
utils.init_loggers(_LOG)

print("trl:", trl.__version__, "| transformers:", transformers.__version__)
print("torch:", torch.__version__, "| device:", utils.get_device())

# %% [markdown]
# ## Configuration
#
# - `MODEL_NAME`: `Qwen2.5-0.5B-Instruct` is small enough to fine-tune fully on
#   a 16 GB GPU, and already follows chat instructions
# - `TRL_SMOKE=1` runs every trainer for 2 steps, to check the code on a
#   machine without a GPU

# %%
SMOKE_TEST = os.environ.get("TRL_SMOKE", "0") == "1"
MODEL_NAME = os.environ.get("TRL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DATA_DIR = os.environ.get("TRL_DATA_DIR")
OUTPUT_DIR = os.path.join(os.environ.get("TRL_OUTPUT_DIR", "outputs"), "api")
# Number of optimizer steps of each demo run.
DEMO_STEPS = 2 if SMOKE_TEST else 30
SEED = 42
utils.set_seed(SEED)


# %%
def common_args(name: str) -> dict:
    """
    Return the options shared by every trainer config in this notebook.

    All `trl` configs subclass `transformers.TrainingArguments`, so the usual
    options (learning rate, batch size, logging, saving) work everywhere.
    """
    return dict(
        output_dir=os.path.join(OUTPUT_DIR, name),
        max_steps=DEMO_STEPS,
        logging_steps=max(1, DEMO_STEPS // 10),
        save_strategy="no",
        report_to=[],
        seed=SEED,
        **utils.precision_kwargs(),
    )


# %% [markdown]
# - Between parts, each trainer is deleted and `utils.free_gpu_memory()` runs
#   the garbage collector: otherwise the models of the previous parts stay on
#   the GPU, the next trainer has to offload layers to the CPU, and training
#   takes minutes instead of seconds

# %% [markdown]
# # Part 1: Datasets
#
# - The data is the
#   [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
#   dataset: short financial tweets with a label in {bearish, bullish, neutral}
# - This notebook uses only a small slice of the training file

# %%
train_df, valid_df = utils.load_tweets(DATA_DIR)
demo_df, rl_df = utils.sample_training_tweets(train_df, n_sft=200, n_rl=200, seed=SEED)
display(utils.class_count_table({"train": train_df, "demo": demo_df, "valid": valid_df}))

# %% [markdown]
# ## The Dataset Formats of `trl`
#
# - Every trainer expects a `datasets.Dataset` with specific column names:
#
# | Trainer | Dataset type | Columns |
# |:--|:--|:--|
# | `SFTTrainer` | language modeling or prompt-completion | `text`, or `prompt` + `completion` |
# | `RewardTrainer` | preference | `prompt` + `chosen` + `rejected` |
# | `DPOTrainer` | preference | `prompt` + `chosen` + `rejected` |
# | `GRPOTrainer` | prompt-only | `prompt` (+ any extra column for the reward) |
#
# - Each column can be _standard_ (a plain string) or _conversational_ (a list
#   of `{"role", "content"}` messages)
#   - With conversational data, the trainer applies the tokenizer chat template
#     itself, so the same dataset works with any chat model

# %%
sft_dataset = utils.to_sft_dataset(demo_df)
pref_dataset = utils.to_preference_dataset(demo_df, seed=SEED)
grpo_dataset = utils.to_grpo_dataset(rl_df)
for name, ds in [("SFT", sft_dataset), ("preference", pref_dataset), ("GRPO", grpo_dataset)]:
    print(f"{name:>10}: columns={ds.column_names} conversational={trl.is_conversational(ds[0])}")

# %%
# Show one preference example: the prompt, a preferred answer, and a worse one.
example = pref_dataset[1]
print("prompt  :", example["prompt"][-1]["content"][:120], "...")
print("chosen  :", example["chosen"])
print("rejected:", example["rejected"])

# %% [markdown]
# - `trl.maybe_apply_chat_template()` shows the text the model actually sees
#   after the chat template is applied

# %%
tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
rendered = trl.maybe_apply_chat_template(sft_dataset[0], tokenizer)
print(rendered["prompt"] + rendered["completion"])


# %% [markdown]
# ## A Quick Probe of the Base Model
#
# - Before training anything, check what the base model answers on a few
#   validation tweets
# - The same probe runs after each trainer to see how the behavior changes

# %%
# 3 tweets per label: the CSV is sorted by label, so the first rows are all bearish.
probe_df = utils.sample_per_label(valid_df, n_per_label=3, seed=SEED)
PROBE_TWEETS = list(probe_df["text"])
PROBE_GOLD = list(probe_df["label_name"])


def probe(model_or_path, name: str) -> pd.DataFrame:
    """
    Generate greedy answers on the probe tweets and score them.
    """
    if isinstance(model_or_path, str):
        model, tok = utils.load_model_and_tokenizer(model_or_path)
    else:
        model = model_or_path
        model.eval()
        tok = transformers.AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    answers = utils.generate_answers(model, tok, PROBE_TWEETS, batch_size=16)
    metrics = utils.evaluate_answers(answers, PROBE_GOLD)
    print(f"{name}: accuracy={metrics['accuracy']:.2f} invalid_rate={metrics['invalid_rate']:.2f}")
    return pd.DataFrame({"tweet": [t[:70] for t in PROBE_TWEETS], "gold": PROBE_GOLD, name: answers})


display(probe(MODEL_NAME, "base"))

# %% [markdown]
# # Part 2: Supervised Fine-Tuning with `SFTTrainer`
#
# - SFT is plain next-token prediction on demonstrations: the model imitates
#   the completions of the dataset
# - The 3 objects of every `trl` trainer:
#   - A config (`SFTConfig`), a dataclass of options that subclasses
#     `TrainingArguments`
#   - A model: a Hub id or a local path (the trainer loads it), or a
#     `PreTrainedModel` object
#   - A dataset in the expected format
# - Options worth knowing:
#   - `completion_only_loss`: for prompt-completion data the loss covers only
#     the completion tokens (on by default), so the model does not learn to
#     reproduce the prompt
#   - `max_length`: longer sequences are truncated
#   - `packing`: concatenates short examples into full-length sequences, to
#     speed up training on large corpora
#   - `peft_config`: pass a `peft.LoraConfig` to train LoRA adapters instead of
#     all the weights

# %%
sft_args = trl.SFTConfig(
    learning_rate=1e-5,
    per_device_train_batch_size=8,
    max_length=256,
    **common_args("sft"),
)
sft_trainer = trl.SFTTrainer(model=MODEL_NAME, args=sft_args, train_dataset=sft_dataset)
sft_trainer.train()

# %% [markdown]
# - `trainer.state.log_history` keeps the logged metrics; `SFTTrainer` adds
#   `mean_token_accuracy` (share of completion tokens predicted correctly) and
#   `entropy` to the usual `loss`

# %%
sft_logs = pd.DataFrame(sft_trainer.state.log_history)
display(sft_logs[[c for c in ["step", "loss", "mean_token_accuracy", "entropy"] if c in sft_logs]].dropna())

# %%
sft_dir = os.path.join(OUTPUT_DIR, "sft")
sft_trainer.save_model(sft_dir)
display(probe(sft_trainer.model, "sft"))
del sft_trainer
utils.free_gpu_memory()

# %% [markdown]
# # Part 3: Reward Modeling with `RewardTrainer`
#
# - A reward model maps (prompt, answer) to a scalar score
#   - It is needed when the quality of an answer cannot be checked by a program
#     (e.g., helpfulness), and is learned from human or AI preferences
# - `RewardTrainer` loads the model as a sequence classifier with one output
#   (`AutoModelForSequenceClassification`, `num_labels=1`) and trains it with the
#   Bradley-Terry loss: `-log sigmoid(r(chosen) - r(rejected))`
#   - Only the _difference_ of the scores matters, so the scale is arbitrary;
#     `center_rewards_coefficient` keeps the scores around 0
# - Our preference pairs prefer the correct one-word label over a wrong label
#   or a verbose answer

# %%
pref_split = pref_dataset.train_test_split(test_size=0.25, seed=SEED)
rm_args = trl.RewardConfig(
    learning_rate=1e-5,
    per_device_train_batch_size=8,
    max_length=256,
    **common_args("reward_model"),
)
rm_trainer = trl.RewardTrainer(model=MODEL_NAME, args=rm_args, train_dataset=pref_split["train"])
rm_trainer.train()


# %% [markdown]
# - The trained reward model can score any (prompt, answer) pair: the pairwise
#   accuracy on held-out pairs is the share of pairs where
#   `r(chosen) > r(rejected)`

# %%
@torch.no_grad()
def score(model, tok, prompt: list, completion: list) -> float:
    """
    Return the reward model score of one conversational (prompt, completion).
    """
    text = tok.apply_chat_template(prompt + completion, tokenize=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    return model(**enc).logits[0, 0].item()


rm_model, rm_tok = rm_trainer.model.eval(), rm_trainer.processing_class
rows = []
for ex in pref_split["test"].select(range(min(48, len(pref_split["test"])))):
    rows.append(
        {
            "rejected": ex["rejected"][0]["content"][:50],
            "r_chosen": score(rm_model, rm_tok, ex["prompt"], ex["chosen"]),
            "r_rejected": score(rm_model, rm_tok, ex["prompt"], ex["rejected"]),
        }
    )
scores = pd.DataFrame(rows)
print("Held-out pairwise accuracy:", (scores["r_chosen"] > scores["r_rejected"]).mean())
display(scores.head())
del rm_trainer, rm_model
utils.free_gpu_memory()

# %% [markdown]
# - Such a reward model could be passed to `GRPOTrainer` as `reward_funcs`
#   (Part 5); in this task we do not need it, because the label is known and
#   the reward can be computed exactly

# %% [markdown]
# # Part 4: Preference Optimization with `DPOTrainer`
#
# - DPO (Direct Preference Optimization) learns from the same preference pairs,
#   but skips the reward model and the RL loop:
#   - It increases the log-probability of `chosen` relative to `rejected`,
#     measured against a frozen _reference model_ (the starting point)
#   - `beta` controls how far the policy may move from the reference: a small
#     `beta` allows larger changes
# - The logs show the _implicit reward_ of each answer,
#   `beta * (log pi(y|x) - log pi_ref(y|x))`:
#   - `rewards/margins` = implicit reward of chosen minus rejected
#   - `rewards/accuracies` = share of pairs with a positive margin
# - As in the usual recipe, DPO starts from the SFT model of Part 2, which is
#   also its reference model
#   - Started from the base model, a short DPO run lowers the probability of
#     _both_ answers (`rewards/chosen` goes negative too), and the freed
#     probability goes to text in neither answer: the model stops ending its
#     turn after the label and starts explaining ("likelihood displacement")

# %%
dpo_args = trl.DPOConfig(
    beta=0.1,
    learning_rate=5e-6,
    per_device_train_batch_size=8,
    max_length=256,
    **common_args("dpo"),
)
dpo_trainer = trl.DPOTrainer(model=sft_dir, args=dpo_args, train_dataset=pref_split["train"])
dpo_trainer.train()

# %%
dpo_logs = pd.DataFrame(dpo_trainer.state.log_history)
cols = ["step", "loss", "rewards/chosen", "rewards/rejected", "rewards/margins", "rewards/accuracies"]
display(dpo_logs[[c for c in cols if c in dpo_logs]].dropna())
display(probe(dpo_trainer.model, "dpo"))
del dpo_trainer
utils.free_gpu_memory()

# %% [markdown]
# # Part 5: Reinforcement Learning with `GRPOTrainer`
#
# - GRPO (Group Relative Policy Optimization) is online RL: the model
#   _generates_ answers during training and learns from their rewards
#   - For each prompt it samples a group of `num_generations` answers
#   - The advantage of each answer is its reward normalized within the group:
#     `(r - mean(group)) / std(group)`, so no value network is needed (unlike PPO)
#   - An optional KL penalty (`beta`) keeps the policy close to a reference model
# - The reward can come from:
#   - A reward model (a Hub id or a `PreTrainedModel`)
#   - **A Python function**: the natural choice when the answer can be checked
#     by a program (a label, a number, a unit test), i.e., a _verifiable reward_

# %% [markdown]
# ## A Custom Reward Function
#
# - The signature is `f(completions, **kwargs) -> list[float]`:
#   - `completions`: the generated answers of the batch (strings, or lists of
#     messages for conversational data)
#   - Every extra dataset column is passed as a keyword argument with one value
#     per completion: our dataset has a `label` column, so the function
#     receives `label=[...]`
#   - `trl` also passes `prompts`, `completion_ids`, `trainer_state`, and
#     logging helpers, which `**kwargs` absorbs
#   - Returning `None` for an element means "not applicable" for that sample
# - With several functions, the total reward is their (optionally weighted,
#   `reward_weights`) sum, and each one is logged as `rewards/<name>/mean`

# %%
completions = [
    [{"role": "assistant", "content": "bullish"}],
    [{"role": "assistant", "content": "Neutral."}],
    [{"role": "assistant", "content": "I would say this is bullish news"}],
    [{"role": "assistant", "content": "bearish or bullish"}],
]
labels = ["bullish", "bullish", "bullish", "bullish"]
display(
    pd.DataFrame(
        {
            "completion": [c[0]["content"] for c in completions],
            "correctness_reward": utils.correctness_reward(completions, label=labels),
            "format_penalty_reward": utils.format_penalty_reward(completions),
        }
    )
)

# %% [markdown]
# ## Train
#
# - We start from the SFT model of Part 2, which already answers in the right
#   format: RL then improves _which_ label is picked
# - Notes on `GRPOConfig`:
#   - `per_device_train_batch_size` counts completions, not prompts, and must
#     be a multiple of `num_generations`
#   - `beta` defaults to `0.0` in `trl` 1.20 (no KL, no reference model): set
#     it explicitly to get a KL penalty
#   - `loss_type` defaults to `"dapo"` (token-level normalization), and
#     `scale_rewards="group"` divides by the group std
#   - `use_vllm=True` speeds up generation on large runs (not needed here)

# %%
grpo_args = trl.GRPOConfig(
    num_generations=4 if SMOKE_TEST else 8,
    per_device_train_batch_size=8 if SMOKE_TEST else 32,
    max_completion_length=16,
    temperature=1.0,
    beta=0.04,
    learning_rate=2e-6,
    **common_args("grpo"),
)
grpo_trainer = trl.GRPOTrainer(
    model=sft_dir,
    reward_funcs=[utils.correctness_reward, utils.format_penalty_reward],
    args=grpo_args,
    train_dataset=grpo_dataset,
)
grpo_trainer.train()

# %% [markdown]
# - The GRPO logs to watch:
#   - `reward` and `rewards/<func>/mean`: should go up
#   - `kl`: distance from the reference model, controlled by `beta`
#   - `frac_reward_zero_std`: share of groups where all answers got the same
#     reward, which give no gradient; if it is close to 1, the task is too easy
#     or too hard for the current policy, or the sampling is not diverse enough
#   - `completions/mean_length`: should shrink towards 1-2 tokens with the
#     format penalty

# %%
grpo_logs = pd.DataFrame(grpo_trainer.state.log_history)
cols = [
    "step",
    "reward",
    "rewards/correctness_reward/mean",
    "rewards/format_penalty_reward/mean",
    "kl",
    "frac_reward_zero_std",
    "completions/mean_length",
]
display(grpo_logs[[c for c in cols if c in grpo_logs]].dropna())
display(probe(grpo_trainer.model, "grpo"))
del grpo_trainer
utils.free_gpu_memory()

# %% [markdown]
# ## What Happened in This Run
#
# - After ~6 steps, `frac_reward_zero_std` reached 1.0 and the probe answers
#   `neutral` to every tweet: the policy _collapsed_ to the majority class
#   - About 65% of the tweets are neutral, so always answering `neutral` already
#     earns a mean reward of ~0.65, which is where the reward settles
#   - Once all the answers of a group are the same, their rewards are equal, the
#     advantages are 0, and GRPO gets no gradient to move away; only the KL term
#     slowly pulls the policy back
# - The lesson: a correctness reward that pays every class the same rewards
#   predicting the majority class
#   - `trl.example.ipynb` shows the same drift over 500 steps, and fixes it with a
#     class-weighted reward (Part 6)
# - Signals of a collapse: `frac_reward_zero_std` close to 1, a constant
#   `completions/mean_length`, and spikes in `kl`

# %% [markdown]
# # Part 6: Cheat Sheet and Comparison with `trlx`

# %% [markdown]
# ## Which Trainer When
#
# | Goal | Data you have | Trainer |
# |:--|:--|:--|
# | Teach a format or a skill by imitation | demonstrations | `SFTTrainer` |
# | Learn a scorer of answer quality | preference pairs | `RewardTrainer` |
# | Align to preferences, offline, without RL | preference pairs | `DPOTrainer` |
# | Optimize a checkable objective, online | prompts + reward function or model | `GRPOTrainer` (or `RLOOTrainer`) |
#
# ## Main Knobs
#
# | Knob | Trainer | Effect |
# |:--|:--|:--|
# | `completion_only_loss` | SFT | loss on the answer only |
# | `peft_config` | all | train LoRA adapters instead of all weights |
# | `beta` | DPO, GRPO | strength of the pull towards the reference model |
# | `num_generations` | GRPO | group size; larger groups give better advantage estimates |
# | `max_completion_length` | GRPO | cap on generated tokens (cost and verbosity) |
# | `temperature` | GRPO | sampling diversity, i.e., the exploration |
# | `reward_weights` | GRPO | weights of the reward functions in the sum |

# %% [markdown]
# ## `trl` vs `trlx` from the Training Loop Point of View
#
# - `trlx` (CarperAI) was an earlier library for RLHF built around PPO and ILQL;
#   it has seen little development since 2023
#
# | Aspect | `trl` 1.20 | `trlx` |
# |:--|:--|:--|
# | Reward | Python functions (batched, any dataset column as kwargs), Hub reward models, or a mix with weights | one `reward_fn(samples, prompts, outputs)` returning a list of floats |
# | KL control | `beta` on the per-token KL to a frozen reference model; `beta=0` drops the reference model entirely | adaptive or fixed KL controller (`init_kl_coef`, `target`, `horizon`) on the PPO reward |
# | Algorithms | SFT, reward modeling, DPO, KTO, GRPO, RLOO, online DPO, distillation, and more in `trl.experimental` | PPO and ILQL (offline), plus SFT |
# | Value function | none for GRPO / RLOO (group baseline) | PPO value head on the policy |
# | API | one `XxxConfig` + `XxxTrainer` per method, built on `transformers.Trainer` | `trlx.train(model, reward_fn=..., prompts=..., config=...)` with a YAML-like config |
# | Scaling | `accelerate`, DeepSpeed, PEFT, vLLM generation | `accelerate`, NeMo backend |
#
# - Note: `PPOTrainer`, the trainer that matched the `trlx` training loop most
#   closely, is **not part of `trl` 1.20** (neither in `trl` nor in
#   `trl.experimental`); GRPO and RLOO replace it for online RL with a cheaper, critic-free baseline

# %% [markdown]
# # Summary
#
# - Every `trl` method follows the same pattern: a dataset in the right format,
#   an `XxxConfig`, and an `XxxTrainer(model, args, train_dataset)`
# - SFT teaches the format, reward modeling and DPO use preferences, and GRPO
#   optimizes any reward you can compute, including the wrong one: the reward
#   has to match what you actually measure
# - In `trl.example.ipynb`, the SFT + GRPO recipe is trained on the full
#   splits and evaluated against the base model and a TF-IDF baseline
