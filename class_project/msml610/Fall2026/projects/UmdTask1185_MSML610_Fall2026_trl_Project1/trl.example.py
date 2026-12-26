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
# # Financial News Sentiment with a Verifiable Reward
#
# - This notebook teaches a small language model to label financial news tweets
#   as `bearish`, `bullish`, or `neutral`, using `trl` end to end:
#   - Zero-shot base model and a TF-IDF + logistic regression baseline
#   - Supervised fine-tuning (`SFTTrainer`) on 200 tweets as a warm start, so
#     that the model learns the answer format
#   - Reinforcement learning (`GRPOTrainer`) on 2,000 other tweets against a
#     _verifiable_ reward: +1 for the correct label, a penalty for extra text
#   - Evaluation of the four models on the untouched validation file
#     (macro-F1, accuracy, rate of invalid answers)
#   - Reward curve and confusion matrices
#   - A GRPO variant with a class-weighted reward, to see what each reward
#     really optimizes
# - The `trl` API itself is explained in `trl.API.ipynb`: read it first
# - Runtime on an RTX 5070 Ti (16 GB) with `Qwen2.5-0.5B-Instruct`: about 10
#   minutes in total, ~3-4 minutes for each 500-step GRPO run
#   - All the results are cached in `outputs/`, so a second run of the notebook
#     only reloads them (set `FORCE_RERUN = True` to retrain)

# %%
# %load_ext autoreload
# %autoreload 2

import dataclasses
import logging
import os

import pandas as pd
import torch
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

print("trl:", trl.__version__, "| torch:", torch.__version__, "| device:", utils.get_device())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# %% [markdown]
# ## Configuration
#
# - `MODEL_NAME`: a small instruct model with a chat template
#   - `Qwen2.5-0.5B-Instruct` fits a full fine-tune (policy + reference model +
#     optimizer state) in 16 GB of GPU memory with `bf16`
# - `SMOKE_TEST`: when the environment variable `TRL_SMOKE=1` is set, every
#   stage runs for a handful of steps on a subset, to check that the code runs
#   (e.g., on a laptop without a GPU)

# %%
SMOKE_TEST = os.environ.get("TRL_SMOKE", "0") == "1"
MODEL_NAME = os.environ.get("TRL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
# Directory with `sent_train.csv` and `sent_valid.csv`; `None` downloads them
# from the Hugging Face Hub.
DATA_DIR = os.environ.get("TRL_DATA_DIR")
OUTPUT_DIR = os.environ.get("TRL_OUTPUT_DIR", "outputs")
FORCE_RERUN = False
# Optional bonus experiments (see the end of the notebook).
RUN_BONUS = False
SEED = 42

SFT_DIR = os.path.join(OUTPUT_DIR, "sft_model")
GRPO_DIR = os.path.join(OUTPUT_DIR, "grpo_model")
os.makedirs(OUTPUT_DIR, exist_ok=True)
utils.set_seed(SEED)
print(f"SMOKE_TEST={SMOKE_TEST} MODEL_NAME={MODEL_NAME} OUTPUT_DIR={OUTPUT_DIR}")


# %%
def is_cached(path: str) -> bool:
    """
    Return True when a result can be reloaded instead of recomputed.
    """
    return os.path.exists(path) and not FORCE_RERUN


# %% [markdown]
# # Part 1: Data

# %% [markdown]
# ## Load and Split the Tweets
#
# - The dataset has 9,543 training and 2,388 validation tweets with 3 labels
#   (0 = bearish, 1 = bullish, 2 = neutral)
# - Following the project spec:
#   - Keep 2,200 training tweets, stratified by label
#   - 200 for the SFT warm start, 2,000 for GRPO
#   - The validation file is never used for training or model selection

# %%
train_df, valid_df = utils.load_tweets(DATA_DIR)
sft_df, rl_df = utils.sample_training_tweets(train_df, n_sft=200, n_rl=2000, seed=SEED)
if SMOKE_TEST:
    valid_df = valid_df.sample(64, random_state=SEED).reset_index(drop=True)

counts = utils.class_count_table(
    {"full train": train_df, "SFT (200)": sft_df, "RL (2,000)": rl_df, "validation": valid_df}
)
counts.to_csv(os.path.join(OUTPUT_DIR, "class_counts.csv"))
display(counts)

# %% [markdown]
# - The classes are imbalanced: about 65% of the tweets are neutral
#   - A model that always answers `neutral` gets ~65% accuracy but a macro-F1 of
#     only ~0.26, which is why macro-F1 is the main metric

# %% [markdown]
# ## From Tweets to Prompts
#
# - Each tweet becomes a chat prompt (system + user message) that asks for
#   exactly one label word
# - `trl` accepts conversational datasets directly and applies the model chat
#   template itself

# %%
example = utils.build_messages(sft_df["text"][0])
for message in example:
    print(f"[{message['role']}]\n{message['content']}\n")
print("[gold]", sft_df["label_name"][0])

# %% [markdown]
# # Part 2: Baselines

# %% [markdown]
# ## TF-IDF + Logistic Regression
#
# - The classical baseline is trained on the same 2,200 tweets as the language
#   model, so the comparison is fair
# - For reference, we also train it on the full training file (9,543 tweets)

# %%
y_valid = list(valid_df["label_name"])
results = {}
preds_by_model = {}
answers_by_model = {}

for name, df in [("TF-IDF (2,200)", pd.concat([sft_df, rl_df])), ("TF-IDF (full)", train_df)]:
    pipeline = utils.fit_tfidf_baseline(df, seed=SEED)
    preds = list(pipeline.predict(valid_df["text"]))
    metrics = utils.compute_metrics(preds, y_valid)
    metrics["exact_format_rate"] = 1.0
    results[name] = metrics
    preds_by_model[name] = preds
display(utils.results_table(results))


# %% [markdown]
# ## Zero-Shot Base Model
#
# - The base instruct model is prompted without any training
# - Decoding is greedy, so the evaluation is deterministic
# - The answers are parsed with `utils.parse_label()`:
#   - "Bullish." is accepted, and so is "The tweet is bullish"
#   - An answer with no label or with several labels is _invalid_ and counts as
#     wrong

# %%
def evaluate_model(name: str, model_path: str) -> None:
    """
    Generate answers on the validation tweets, cache them, and store the
    metrics in the global result dicts.
    """
    path = os.path.join(OUTPUT_DIR, f"answers_{name.split()[0].lower()}.json")
    if is_cached(path):
        answers = utils.load_json(path)
        _LOG.info("Loaded cached answers from %s", path)
    else:
        model, tokenizer = utils.load_model_and_tokenizer(model_path)
        answers = utils.generate_answers(model, tokenizer, list(valid_df["text"]), batch_size=128)
        utils.save_json(answers, path)
        del model
        utils.free_gpu_memory()
    metrics = utils.evaluate_answers(answers, y_valid)
    preds_by_model[name] = metrics.pop("preds")
    answers_by_model[name] = answers
    results[name] = metrics


evaluate_model("Base (zero-shot)", MODEL_NAME)
display(utils.results_table(results))

# %%
display(
    utils.examples_table(list(valid_df["text"]), y_valid, {"base": answers_by_model["Base (zero-shot)"]})
)

# %% [markdown]
# # Part 3: Supervised Fine-Tuning Warm Start

# %% [markdown]
# - `SFTTrainer` trains on prompt-completion pairs where the completion is the
#   single label word followed by the end-of-turn token
#   - The loss is computed only on the completion (`completion_only_loss`
#     defaults to on for prompt-completion data), so the model learns _what to
#     answer_ and _when to stop_, not to reproduce the prompt
# - 200 tweets are enough to teach the format; the goal is not to reach the
#   best accuracy, but to give GRPO a policy that already produces valid
#   answers, so that its samples get informative rewards

# %%
sft_config = trl.SFTConfig(
    output_dir=SFT_DIR,
    num_train_epochs=2,
    max_steps=4 if SMOKE_TEST else -1,
    per_device_train_batch_size=16,
    learning_rate=1e-5,
    lr_scheduler_type="cosine",
    # A float in [0, 1) is a ratio of the total steps (`warmup_ratio` was removed
    # in `transformers` 5).
    warmup_steps=0.1,
    max_length=256,
    logging_steps=1,
    save_strategy="no",
    report_to=[],
    seed=SEED,
    **utils.precision_kwargs(),
)
if is_cached(os.path.join(SFT_DIR, "config.json")):
    _LOG.info("Reusing the SFT model in %s", SFT_DIR)
else:
    sft_trainer = trl.SFTTrainer(
        model=MODEL_NAME,
        args=sft_config,
        train_dataset=utils.to_sft_dataset(sft_df),
    )
    sft_trainer.train()
    sft_trainer.save_model(SFT_DIR)
    pd.DataFrame(sft_trainer.state.log_history).to_csv(os.path.join(OUTPUT_DIR, "sft_history.csv"))
    del sft_trainer
    utils.free_gpu_memory()

# %%
evaluate_model("SFT (200)", SFT_DIR)
display(utils.results_table(results))

# %% [markdown]
# # Part 4: Reinforcement Learning with GRPO

# %% [markdown]
# ## The Verifiable Reward
#
# - The label of each tweet is known, so the reward can be computed exactly,
#   without a learned reward model (_RL with verifiable rewards_, RLVR)
# - The total reward is the sum of two functions, each logged separately:
#   - `correctness_reward`: 1.0 if the parsed answer equals the gold label
#   - `format_penalty_reward`: -0.1 per extra word, capped at -0.5
# - The cap matters: a correct but verbose answer (1 - 0.5 = 0.5) still beats
#   a wrong one-word answer (0), so the model is never pushed to give up
#   correctness for brevity

# %%
test_completions = ["bullish", "Bearish.", "The sentiment is bullish because of the beat", "neutral or bullish"]
test_labels = ["bullish", "bullish", "bullish", "bullish"]
display(
    pd.DataFrame(
        {
            "completion": test_completions,
            "correctness": utils.correctness_reward(test_completions, label=test_labels),
            "format_penalty": utils.format_penalty_reward(test_completions),
        }
    )
)

# %% [markdown]
# ## GRPO Configuration
#
# - For each prompt, GRPO samples a _group_ of `num_generations` answers,
#   scores them, and uses `(reward - group mean) / group std` as the advantage
#   - No value network is needed, unlike PPO
#   - A group where all answers get the same reward has zero advantage and
#     gives no gradient: `frac_reward_zero_std` in the logs tracks this
# - Key choices:
#   - `per_device_train_batch_size=32` counts _completions_: with
#     `num_generations=8`, each step sees 4 tweets, so the 2,000 tweets give
#     500 steps
#   - `max_completion_length=16`: a valid answer is 1-2 tokens, and longer
#     answers are penalized anyway
#   - `temperature=1.0`: sampling diversity inside each group is what creates
#     a learning signal
#   - `beta=0.04`: KL penalty to the reference model (the SFT model)
#     - **`trl` 1.20 uses `beta=0.0` by default**, i.e., no KL term and no
#       reference model, so it must be set explicitly
#   - `logging_steps=1`: log the mean reward at every step

# %%
# Keep the options in a dict, so that the bonus run can reuse them with another
# output dir (`GRPOConfig` objects cannot be copied with `dataclasses.replace`).
grpo_kwargs = dict(
    num_train_epochs=1,
    max_steps=4 if SMOKE_TEST else -1,
    per_device_train_batch_size=8 if SMOKE_TEST else 32,
    num_generations=4 if SMOKE_TEST else 8,
    max_completion_length=16,
    temperature=1.0,
    beta=0.04,
    learning_rate=2e-6,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=0.03,
    logging_steps=1,
    save_strategy="no",
    report_to=[],
    seed=SEED,
    **utils.precision_kwargs(),
)
grpo_config = trl.GRPOConfig(output_dir=GRPO_DIR, **grpo_kwargs)
grpo_dataset = utils.to_grpo_dataset(rl_df.head(64) if SMOKE_TEST else rl_df)
print(grpo_dataset)

# %% [markdown]
# ## Train
#
# - The policy starts from the SFT model, and so does the frozen reference
#   model used in the KL term

# %%
history_path = os.path.join(OUTPUT_DIR, "grpo_history.csv")
if is_cached(os.path.join(GRPO_DIR, "config.json")) and os.path.exists(history_path):
    _LOG.info("Reusing the GRPO model in %s", GRPO_DIR)
    history = pd.read_csv(history_path, index_col="step")
else:
    grpo_trainer = trl.GRPOTrainer(
        model=SFT_DIR,
        reward_funcs=[utils.correctness_reward, utils.format_penalty_reward],
        args=grpo_config,
        train_dataset=grpo_dataset,
    )
    grpo_trainer.train()
    grpo_trainer.save_model(GRPO_DIR)
    history = utils.reward_history(grpo_trainer.state.log_history)
    history.to_csv(history_path)
    del grpo_trainer
    utils.free_gpu_memory()
display(history.head())

# %% [markdown]
# ## Reward Curve

# %%
fig = utils.plot_reward_curve(history, window=1 if SMOKE_TEST else 20)
fig.savefig(os.path.join(OUTPUT_DIR, "reward_curve.png"), dpi=120)

# %% [markdown]
# - What to look for:
#   - The total reward should rise over the steps, driven by the correctness
#     component
#   - The format penalty should stay close to 0, since SFT already taught the
#     format
#   - The KL grows slowly: the policy moves away from the SFT model, and
#     `beta` limits how far

# %%
evaluate_model("GRPO (SFT + RL)", GRPO_DIR)

# %% [markdown]
# # Part 5: Evaluation

# %% [markdown]
# ## Metrics on the Validation Tweets

# %%
table = utils.results_table(results)
table.to_csv(os.path.join(OUTPUT_DIR, "results.csv"))
display(table)

# %%
base_f1 = results["Base (zero-shot)"]["macro_f1"]
for name in ["SFT (200)", "GRPO (SFT + RL)"]:
    print(f"{name}: macro-F1 gain over the base model = {results[name]['macro_f1'] - base_f1:+.4f}")
print(
    "GRPO vs SFT:",
    f"{results['GRPO (SFT + RL)']['macro_f1'] - results['SFT (200)']['macro_f1']:+.4f}",
)

# %% [markdown]
# ## Confusion Matrices
#
# - Rows are the true labels, columns the predictions, with an extra column for
#   invalid answers; the colors are normalized by row (recall)

# %%
fig = utils.plot_confusion_matrices(
    {name: preds_by_model[name] for name in ["Base (zero-shot)", "SFT (200)", "GRPO (SFT + RL)"]},
    y_valid,
)
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=120)

# %%
display(utils.examples_table(list(valid_df["text"]), y_valid, answers_by_model, n=10))

# %% [markdown]
# ## Discussion
#
# - Numbers from the reference run (RTX 5070 Ti, seed 42):
#   - The zero-shot model reaches a macro-F1 of 0.384: it answers in the right
#     format, but labels almost every tweet neutral (bearish recall: 2 of 347)
#   - SFT on only 200 tweets jumps to 0.791 (+0.41), above TF-IDF trained on
#     the same 2,200 tweets (0.655) and even on all 9,543 tweets (0.737)
#   - GRPO on top of SFT lands at 0.773 (-0.018): the invalid rate stays at 0
#     and the accuracy barely moves (0.836 -> 0.831), but bullish recall drops
#     from 0.82 to 0.60 as the model answers `neutral` more often
# - Why: `correctness_reward` pays +1 for any correct answer, so GRPO optimizes
#   _accuracy_; with ~65% neutral tweets, `neutral` is the safe bet when the
#   tweet is ambiguous, which costs macro-F1
#   - The reward curve is flat around 0.8: the SFT model already earns most of
#     the reward, so RL mostly reshuffles the uncertain cases
# - Part 6 tests whether a reward that weights the classes fixes this

# %% [markdown]
# # Part 6: Aligning the Reward with Macro-F1

# %% [markdown]
# ## Why GRPO Can Lose Macro-F1
#
# - `correctness_reward` gives the same +1 to every correct answer, so GRPO
#   maximizes _accuracy_, while we evaluate _macro-F1_
#   - With ~65% neutral tweets, saying `neutral` when unsure is the cheapest way
#     to raise accuracy: compare the bullish row of the SFT and GRPO confusion
#     matrices
# - A fix that keeps the reward verifiable: weight a correct answer by the
#   inverse frequency of its class, so that each class counts equally, as in
#   macro-F1
# - A subtle point of GRPO: the default `scale_rewards="group"` divides the
#   rewards of each prompt by their std, so a weight that is constant for a
#   prompt (its class weight) **cancels out** and has no effect
#   - With `scale_rewards="batch"`, the rewards are scaled by the std of the
#     whole batch, and the class weights survive

# %%
balanced_reward = utils.make_class_weighted_correctness_reward(list(rl_df["label_name"]))
print({label: round(weight, 3) for label, weight in balanced_reward.weights.items()})

# %%
GRPO_BAL_DIR = os.path.join(OUTPUT_DIR, "grpo_balanced_model")
bal_history_path = os.path.join(OUTPUT_DIR, "grpo_balanced_history.csv")
if is_cached(os.path.join(GRPO_BAL_DIR, "config.json")) and os.path.exists(bal_history_path):
    _LOG.info("Reusing the class-weighted GRPO model in %s", GRPO_BAL_DIR)
    bal_history = pd.read_csv(bal_history_path, index_col="step")
else:
    grpo_bal_trainer = trl.GRPOTrainer(
        model=SFT_DIR,
        reward_funcs=[balanced_reward, utils.format_penalty_reward],
        args=trl.GRPOConfig(output_dir=GRPO_BAL_DIR, scale_rewards="batch", **grpo_kwargs),
        train_dataset=grpo_dataset,
    )
    grpo_bal_trainer.train()
    grpo_bal_trainer.save_model(GRPO_BAL_DIR)
    bal_history = utils.reward_history(grpo_bal_trainer.state.log_history)
    bal_history.to_csv(bal_history_path)
    del grpo_bal_trainer
    utils.free_gpu_memory()
fig = utils.plot_reward_curve(bal_history, window=1 if SMOKE_TEST else 20)
fig.savefig(os.path.join(OUTPUT_DIR, "reward_curve_balanced.png"), dpi=120)

# %%
evaluate_model("GRPObal (class-weighted)", GRPO_BAL_DIR)
table = utils.results_table(results)
table.to_csv(os.path.join(OUTPUT_DIR, "results.csv"))
display(table)

# %%
fig = utils.plot_confusion_matrices(
    {name: preds_by_model[name] for name in ["SFT (200)", "GRPO (SFT + RL)", "GRPObal (class-weighted)"]},
    y_valid,
)
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices_balanced.png"), dpi=120)

# %% [markdown]
# ## What the Class-Weighted Reward Did
#
# - Reference run: macro-F1 0.743, below both SFT (0.791) and plain GRPO (0.773),
#   but the **highest macro-recall** of all the models (0.798 vs. 0.786 for SFT)
#   - Bearish recall jumps from 0.66 (SFT) to 0.87, and bullish recall recovers
#     to 0.76 after plain GRPO dropped it to 0.60
#   - The price: 290 neutral tweets are now labeled bearish, so bearish
#     precision falls from 0.82 to 0.49, and macro-F1 drops with it
# - **Each reward optimizes its own metric**:
#   - Equal reward for every correct answer -> accuracy
#   - Reward weighted by inverse class frequency -> macro-recall (balanced
#     accuracy)
#   - Macro-F1 also depends on precision, which is a property of _all_ the
#     predictions together, so no reward computed on one answer at a time can
#     target it directly
# - Takeaways:
#   - With only 200 labels, SFT gives the best macro-F1 here; RL with a
#     verifiable reward is the tool to choose _which_ errors to trade off
#   - For a trader who must not miss bad news, the class-weighted model (87% of
#     bearish tweets caught) may be the better choice despite its lower macro-F1
#   - Check what a reward really optimizes before training on it: the confusion
#     matrix shows it faster than the headline metric

# %% [markdown]
# # Part 7 (Bonus): Ablations
#
# - Set `RUN_BONUS = True` in the configuration cell to run them
# - Bonus 1: plain SFT on all 2,200 training tweets, to see whether RL adds
#   anything over spending the same labels on supervised learning
# - Bonus 2: GRPO with `asymmetric_correctness_reward`, which gives -1 when
#   bullish is confused with bearish (and vice versa), the costliest mistake for
#   a trader

# %%
if RUN_BONUS:
    sft_all_dir = os.path.join(OUTPUT_DIR, "sft_all_model")
    if not is_cached(os.path.join(sft_all_dir, "config.json")):
        trainer = trl.SFTTrainer(
            model=MODEL_NAME,
            args=dataclasses.replace(sft_config, output_dir=sft_all_dir),
            train_dataset=utils.to_sft_dataset(pd.concat([sft_df, rl_df])),
        )
        trainer.train()
        trainer.save_model(sft_all_dir)
        del trainer
        utils.free_gpu_memory()
    evaluate_model("SFTall (2,200)", sft_all_dir)
    display(utils.results_table(results))

# %%
if RUN_BONUS:
    grpo_asym_dir = os.path.join(OUTPUT_DIR, "grpo_asym_model")
    if not is_cached(os.path.join(grpo_asym_dir, "config.json")):
        trainer = trl.GRPOTrainer(
            model=SFT_DIR,
            reward_funcs=[utils.asymmetric_correctness_reward, utils.format_penalty_reward],
            args=trl.GRPOConfig(output_dir=grpo_asym_dir, **grpo_kwargs),
            train_dataset=grpo_dataset,
        )
        trainer.train()
        trainer.save_model(grpo_asym_dir)
        del trainer
        utils.free_gpu_memory()
    evaluate_model("GRPOasym (SFT + RL)", grpo_asym_dir)
    display(utils.results_table(results))
    fig = utils.plot_confusion_matrices(
        {name: preds_by_model[name] for name in ["GRPO (SFT + RL)", "GRPOasym (SFT + RL)"]},
        y_valid,
    )
