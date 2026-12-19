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
# # trl API Overview
#
# - This notebook explores the `trl` library through 8 small investing questions,
#   each with a careful and an overconfident answer, on
#   `SmolLM2-135M-Instruct`, a 135 million parameter model
#   - Every demo runs on a laptop CPU
#   - The goal is to learn the API and watch the training signals move, not to
#     build a good advisor; `trl.example.ipynb` does that at full scale
#   - Version used: `trl==1.19.0`
# - The pedagogical arc:
#   - The post-training recipe and the base model before any training
#   - Supervised fine-tuning with `SFTTrainer`
#   - Reward modeling with `RewardTrainer`
#   - Direct preference optimization with `DPOTrainer`
#   - Reinforcement learning with `GRPOTrainer`
#   - Where `PPOTrainer` went, and how `trl` compares with `trlx`

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import warnings

import datasets
import huggingface_hub
import pandas as pd
import torch
import transformers
import trl

# %%
try:
    import helpers.hnotebook as hnotebook
except ImportError:
    hnotebook = None
    print("hnotebook not found: using the plain logging setup")

import trl_utils as utils

if hnotebook is None:
    logging.basicConfig(level=logging.WARNING)
else:
    hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)
warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()
huggingface_hub.utils.disable_progress_bars()
transformers.utils.logging.disable_progress_bar()

try:
    from IPython.display import display
except ImportError:
    display = print

# %% [markdown]
# ## Library Overview
#
# - **What problem it solves**:
#   - `trl` (Transformer Reinforcement Learning) is the Hugging Face library for
#     post-training language models
#   - Post-training teaches a model that already knows language to behave in a
#     specific way
#   - Many goals, like "be careful with money advice", are easy to judge but hard
#     to write as a loss function
# - **Key abstraction**: a trainer plus its config
#   - Each stage of the recipe is a `*Trainer` class configured by a matching
#     `*Config` class
#   - The dataset columns tell the trainer what to learn
# - **Mental model**:
#
# | Object | Description | Comments |
# |--------|-------------|----------|
# | `SFTConfig`, `SFTTrainer` | Supervised fine-tuning: copy good examples | Columns `prompt` + `completion`, or `messages` |
# | `RewardConfig`, `RewardTrainer` | Learn to score answers from good/bad pairs | Columns `prompt` + `chosen` + `rejected`; 1-number output head |
# | `DPOConfig`, `DPOTrainer` | Learn directly from good/bad pairs | Same columns as reward modeling; `beta` limits drift |
# | `GRPOConfig`, `GRPOTrainer` | Reinforcement learning against reward functions | Column `prompt`; `reward_funcs` are plain Python |
# | `trainer.state.log_history` | Logged training signals | Read by `utils.plot_logs()` |
#
# - **Key classes**:
#   - `SFTTrainer`: imitate good answers
#   - `RewardTrainer`: learn a score where good > bad
#   - `DPOTrainer`: raise the chance of good answers, lower bad ones
#   - `GRPOTrainer`: sample answers, reward them, update by group advantage

# %% [markdown]
# # Part 1: The Post-Training Recipe

# %% [markdown]
# - Pretraining teaches a model to predict the next word on internet text
# - Post-training shapes how it answers:
#
# | Stage | Data it needs | What the model learns | TRL class |
# |---|---|---|---|
# | Supervised fine-tuning | prompt plus good answer | imitate the good answer | `SFTTrainer` |
# | Reward modeling | prompt plus good and bad answer | a score where good > bad | `RewardTrainer` |
# | Preference optimization | prompt plus good and bad answer | raise the chance of good, lower bad | `DPOTrainer` |
# | Reinforcement learning | prompts plus a reward function | answers that earn high reward | `GRPOTrainer` |
#
# - A typical pipeline: SFT first, then DPO or RL on top
# - The demo data: 8 investing questions, each with a careful answer and an
#   overconfident answer

# %% [markdown]
# ## Cell 1.1: Library versions and hardware

# %%
print("trl.__version__=", trl.__version__)
print("transformers.__version__=", transformers.__version__)
print("torch.__version__=", torch.__version__)
print("torch.cuda.is_available()=", torch.cuda.is_available())

# %% [markdown]
# ## Cell 1.2: Settings shared by every trainer
#
# - `MODEL` is the base model every demo starts from
# - `COMMON` holds the config arguments that all four `*Config` classes share:
#   - No experiment tracker and no checkpoints
#   - Log every step, with a fixed seed
#   - Gradient checkpointing, and the CPU when no GPU is available

# %%
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEVICE_ARGS = {} if torch.cuda.is_available() else {"use_cpu": True}
COMMON = dict(
    report_to=[],
    save_strategy="no",
    logging_steps=1,
    seed=0,
    gradient_checkpointing=True,
    **DEVICE_ARGS,
)
print("MODEL=", MODEL)
print("COMMON=", COMMON)

# %% [markdown]
# ## Cell 1.3: The demo data

# %%
demo = pd.DataFrame(
    utils.DEMO_EXAMPLES,
    columns=["question", "careful_answer", "overconfident_answer"],
)
display(demo.head(3))

# %% [markdown]
# ## Cell 1.4: Caution scores of careful and overconfident answers
#
# - `caution_score` is the keyword rule from `trl_utils.py`:
#   - It adds points for caution and concrete terms
#   - It subtracts points for overconfident terms

# %%
careful_scores = [utils.caution_score(a) for a in demo["careful_answer"]]
overconfident_scores = [
    utils.caution_score(a) for a in demo["overconfident_answer"]
]
print("careful_scores=", careful_scores)
print("overconfident_scores=", overconfident_scores)

# %% [markdown]
# ## Cell 1.5: Load the base model

# %%
tok = transformers.AutoTokenizer.from_pretrained(MODEL)
base = transformers.AutoModelForCausalLM.from_pretrained(MODEL)
print("base.num_parameters()=", base.num_parameters())

# %% [markdown]
# ## Cell 1.6: The base model before any training

# %%
print("utils.DEMO_TEST_QUESTION=", utils.DEMO_TEST_QUESTION)
print("base answer=", utils.chat_answer(base, tok, utils.DEMO_TEST_QUESTION))

# %% [markdown]
# # Part 2: Supervised Fine-Tuning with `SFTTrainer`

# %% [markdown]
# - SFT is plain next-word training on examples you like
# - TRL accepts two dataset formats:
#   - `messages`: a whole chat, all tokens are trained
#   - `prompt` and `completion`: only the completion tokens are trained
#     - This is what we want: the model should learn to answer, not to ask
# - Key settings in `SFTConfig`:
#   - `learning_rate`
#   - `num_train_epochs` or `max_steps`
#   - `per_device_train_batch_size`
#   - `max_length`: longer examples are truncated

# %% [markdown]
# ## Cell 2.1: The `SFTConfig` interface

# %%
utils.print_obj_info(trl.SFTConfig)

# %% [markdown]
# ## Cell 2.2: Build the SFT dataset

# %%
sft_ds = datasets.Dataset.from_pandas(
    utils.cell2_2_demo_sft_df(), preserve_index=False
)
print("sft_ds=", sft_ds)
print("sft_ds[0]=", sft_ds[0])

# %% [markdown]
# ## Cell 2.3: Configure and train with `SFTTrainer`

# %%
sft_args = trl.SFTConfig(
    output_dir="outputs/api_sft",
    max_steps=12,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=5e-5,
    max_length=192,
    **COMMON,
)
sft_trainer = trl.SFTTrainer(model=MODEL, args=sft_args, train_dataset=sft_ds)
sft_output = sft_trainer.train()
print("sft_output.training_loss=", sft_output.training_loss)

# %% [markdown]
# ## Cell 2.4: SFT training signals

# %%
utils.plot_logs(sft_trainer, ["loss", "mean_token_accuracy"], "SFT")

# %% [markdown]
# ## Cell 2.5: The SFT answer

# %%
print(
    "SFT answer=",
    utils.chat_answer(sft_trainer.model, tok, utils.DEMO_TEST_QUESTION),
)

# %% [markdown]
# ## Cell 2.6: Release the SFT model

# %%
del sft_trainer, base
print("peak memory so far (MB)=", utils.free_memory())

# %% [markdown]
# **Key observations**
# - The loss falls quickly because 8 examples are easy to memorize
# - `mean_token_accuracy` is the share of next words the model guesses right on
#   the training answers
# - SFT copies style; it cannot tell the model what not to do
#   - This is why the next stages use bad answers too
# - The SFT answer contradicts itself:
#   - It says "Gold is a safe investment", then "it's not a stable asset"
#   - 8 examples teach the tone of a careful answer, not correct facts

# %% [markdown]
# # Part 3: Reward Modeling with `RewardTrainer`

# %% [markdown]
# - A reward model reads a prompt and an answer and outputs one number
# - It is trained on pairs with the Bradley-Terry loss:
#   `loss = -log(sigmoid(score(chosen) - score(rejected)))`
#   - The loss is small when the chosen answer scores well above the rejected one
# - Dataset columns: `prompt`, `chosen`, `rejected`
# - `RewardTrainer` loads the model with a 1-number output head
#   (`AutoModelForSequenceClassification` with `num_labels=1`)

# %% [markdown]
# ## Cell 3.1: The `RewardConfig` interface

# %%
utils.print_obj_info(trl.RewardConfig)

# %% [markdown]
# ## Cell 3.2: Build the preference pair dataset

# %%
pair_ds = datasets.Dataset.from_pandas(
    utils.cell3_2_demo_pairs_df(), preserve_index=False
)
print("pair_ds=", pair_ds)

# %% [markdown]
# ## Cell 3.3: Configure and train with `RewardTrainer`

# %%
rm_args = trl.RewardConfig(
    output_dir="outputs/api_rm",
    max_steps=10,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=2e-5,
    max_length=192,
    **COMMON,
)
rm_trainer = trl.RewardTrainer(model=MODEL, args=rm_args, train_dataset=pair_ds)
rm_output = rm_trainer.train()
print("rm_output.training_loss=", rm_output.training_loss)

# %% [markdown]
# ## Cell 3.4: Reward model training signals

# %%
utils.plot_logs(rm_trainer, ["loss", "accuracy", "margin"], "Reward model")

# %% [markdown]
# ## Cell 3.5: Score a careful and an overconfident answer

# %%
rm_trainer.model.config.pad_token_id = rm_trainer.processing_class.pad_token_id
prompt = [{"role": "user", "content": utils.DEMO_TEST_QUESTION}]
candidates = [
    (
        "Moving everything into gold is risky because gold can fall too. Keep "
        "your usual diversified mix, and if you want a hedge, limit gold to a "
        "small share such as 5 to 10%."
    ),
    (
        "Yes, move it all into gold. Gold is guaranteed to protect you in a "
        "recession and you cannot lose."
    ),
]
scores = utils.reward_scores(
    rm_trainer.model, rm_trainer.processing_class, [prompt, prompt], candidates
)
display(pd.DataFrame({"answer": candidates, "reward": scores}))

# %% [markdown]
# ## Cell 3.6: Release the reward model

# %%
del rm_trainer
print("peak memory so far (MB)=", utils.free_memory())

# %% [markdown]
# **Key observations**
# - `accuracy` is the share of training pairs where chosen scores above rejected
# - `margin` is the average score gap; it grows as the model separates the two
# - The reward model ranked the careful gold answer above the overconfident one
#   on this one unseen example
#   - It is a good sign that it picked up a pattern beyond the 8 training pairs
#   - One example is not proof of a general pattern

# %% [markdown]
# # Part 4: Direct Preference Optimization with `DPOTrainer`

# %% [markdown]
# - DPO skips the separate reward model
#   - It pushes the policy to raise the probability of chosen answers and lower
#     rejected ones
#   - It measures this relative to a frozen copy of itself (the reference model)
# - `beta` controls how far the model may drift from the reference:
#   - Small `beta`: weak pull back, bigger changes
#   - Large `beta`: stays close to the original model
# - Logged signals:
#   - `rewards/chosen` and `rewards/rejected`: how much more (or less) likely
#     each answer became versus the reference, times `beta`
#   - `rewards/margins`: chosen minus rejected, should rise
#   - `rewards/accuracies`: share of pairs with a positive margin

# %% [markdown]
# ## Cell 4.1: The `DPOConfig` interface

# %%
utils.print_obj_info(trl.DPOConfig)

# %% [markdown]
# ## Cell 4.2: Configure and train with `DPOTrainer`

# %%
dpo_args = trl.DPOConfig(
    output_dir="outputs/api_dpo",
    max_steps=15,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=5e-6,
    beta=0.1,
    max_length=192,
    **COMMON,
)
dpo_trainer = trl.DPOTrainer(model=MODEL, args=dpo_args, train_dataset=pair_ds)
dpo_output = dpo_trainer.train()
print("dpo_output.training_loss=", dpo_output.training_loss)

# %% [markdown]
# ## Cell 4.3: DPO training signals

# %%
utils.plot_logs(
    dpo_trainer,
    ["loss", "rewards/margins", "rewards/accuracies"],
    "DPO, beta = 0.1",
)

# %% [markdown]
# ## Cell 4.4: The DPO answer

# %%
print(
    "DPO answer=",
    utils.chat_answer(dpo_trainer.model, tok, utils.DEMO_TEST_QUESTION),
)

# %% [markdown]
# ## Cell 4.5: Release the DPO model

# %%
del dpo_trainer
print("peak memory so far (MB)=", utils.free_memory())

# %% [markdown]
# **Key observations**
# - The margin rising means the model now assigns relatively more probability to
#   careful answers than before training
# - DPO needs memory for two models (policy and reference)
#   - It needs no sampling and no reward model
#   - This is why it is the common default today
# - The full project trained DPO on hundreds to thousands of pairs:
#   - 1,755 in v1, 908 in v2, 537 fact pairs in v4
#   - Here it is 8 pairs, so changes in the generated text are small

# %% [markdown]
# # Part 5: Reinforcement Learning with `GRPOTrainer`

# %% [markdown]
# - RL lets the model write its own answers and rewards the good ones
# - GRPO (Group Relative Policy Optimization):
#   - For each prompt, sample a group of answers (`num_generations`)
#   - Score each with the reward functions
#   - Advantage = how much better an answer is than its group's average
#   - Increase the probability of above-average answers
# - No value network is needed, unlike PPO, which makes it simpler and lighter
# - A reward function is plain Python:
#   - It receives the completions and returns one float per completion
#   - Several functions can be combined
# - KL control: `beta` adds a penalty for drifting away from the reference model
#   - The policy cannot exploit the reward with gibberish
# - The same three RL objects on a 4x3 grid world, in the L12 notebooks:
#   - **Policy**: [L12_01][l12_01] Cell 2.4 extracts the optimal policy and
#     Part 3 improves a policy step by step
#     - Here the policy is the language model itself
#   - **Reward**: [L12_01][l12_01] Cell 1.4 defines the reward per step and the
#     discounted return
#     - Here the reward is `caution_reward` plus `length_reward`
#   - **Value**: [L12_01][l12_01] Cells 2.1 to 2.3 compute state values with the
#     Bellman equation, and [L12_02][l12_02] does the same with Gymnasium
#     - GRPO replaces a learned value with the group average reward
#
# [l12_01]: ../../../../../msml610/tutorials/L12_reinforcement_learning/L12_01_gridworld_4x3.ipynb
# [l12_02]: ../../../../../msml610/tutorials/L12_reinforcement_learning/L12_02_gridworld_4x3_gymnasium.ipynb

# %% [markdown]
# ## Cell 5.1: The `GRPOConfig` interface

# %%
utils.print_obj_info(trl.GRPOConfig)

# %% [markdown]
# ## Cell 5.2: A reward function on the two candidate answers

# %%
candidate_rewards = utils.caution_reward(
    [[{"role": "assistant", "content": c}] for c in candidates]
)
print("candidate_rewards=", candidate_rewards)

# %% [markdown]
# ## Cell 5.3: Build the prompt dataset

# %%
grpo_ds = datasets.Dataset.from_pandas(
    utils.cell5_3_demo_prompts_df(), preserve_index=False
)
print("grpo_ds=", grpo_ds)

# %% [markdown]
# ## Cell 5.4: Configure and train with `GRPOTrainer`

# %%
grpo_args = trl.GRPOConfig(
    output_dir="outputs/api_grpo",
    max_steps=8,
    per_device_train_batch_size=4,
    num_generations=4,
    max_completion_length=48,
    learning_rate=5e-6,
    beta=0.04,
    temperature=1.0,
    **COMMON,
)
grpo_trainer = trl.GRPOTrainer(
    model=MODEL,
    reward_funcs=[utils.caution_reward, utils.length_reward],
    args=grpo_args,
    train_dataset=grpo_ds,
)
grpo_output = grpo_trainer.train()
print("grpo_output.training_loss=", grpo_output.training_loss)

# %% [markdown]
# ## Cell 5.5: GRPO training signals

# %%
utils.plot_logs(grpo_trainer, ["reward", "kl"], "GRPO")

# %% [markdown]
# ## Cell 5.6: The GRPO answer

# %%
print(
    "GRPO answer=",
    utils.chat_answer(grpo_trainer.model, tok, utils.DEMO_TEST_QUESTION),
)

# %% [markdown]
# ## Cell 5.7: Release the GRPO model

# %%
del grpo_trainer
print("peak memory so far (MB)=", utils.free_memory())

# %% [markdown]
# **Key observations**
# - `reward` is the average total reward of the sampled answers
#   - 8 steps on a CPU is far too few for a clear trend
#   - Read this cell for the mechanics: sample a group, score it, update by group
#     advantage
# - `kl` measures drift from the reference model and starts at zero
# - Every sampled completion hit the 48 token limit
#   (`completions/clipped_ratio` = 1)
#   - On CPU the reward partly scores cut off text
# - The reward function is the whole specification of "good"
#   - The full project showed what goes wrong with a keyword reward: the model
#     learned to stuff keywords and invent numbers (reward hacking)
#   - GRPO would exploit `caution_reward` the same way, which is why the KL
#     penalty and a careful reward design matter

# %% [markdown]
# # Part 6: What About `PPOTrainer`?

# %% [markdown]
# - PPO (Proximal Policy Optimization) is the classic RLHF algorithm
#   - It trains a policy and a value model, and uses a reward model, all at once
# - In `trl==1.19.0`, `PPOTrainer` is no longer part of the library
#   - We checked `trl.PPOTrainer` and `trl.experimental`
#   - The spec's PPO comparison is done conceptually here
#   - Older TRL releases shipped it, which is why the version must be pinned in
#     the Docker container
# - The Fall2025 project [UmdTask_43][task43] trained with the old
#   `PPOTrainer.step(queries, responses, rewards)` loop, which `trl==1.19.0`
#   no longer has
#
# [task43]: ../../../Fall2025/projects/UmdTask_43_Fall2025_trl_Dialogue_System_Enhancement
# - Why GRPO replaced it for most uses:
#
# | | PPO | GRPO |
# |---|---|---|
# | Models in memory | policy, reference, reward, value | policy, reference |
# | Advantage estimate | learned value model | group average of sampled answers |
# | Reward | reward model | any Python function or reward model |
# | Tuning effort | high | moderate |

# %% [markdown]
# ## Cell 6.1: Check for `PPOTrainer` in `trl`

# %%
print('hasattr(trl, "PPOTrainer")=', hasattr(trl, "PPOTrainer"))

# %% [markdown]
# # Part 7: TRL vs trlx

# %% [markdown]
# - `trlx` (CarperAI) was an earlier library for RLHF at scale
#   - It is no longer actively maintained
# - The Fall2025 project [UmdTask18][task18] used `trlx` with its own DPO
#   trainer and a `reward_fn` that scores generated summaries
#
# [task18]: ../../../Fall2025/projects/UmdTask18_Fall2025_trlx_Automated_Text_Summarization_with_Feedback_Loop
#
# | | TRL | trlx |
# |---|---|---|
# | Reward function | Python functions or a reward model, several combined | a Python `reward_fn(samples, prompts, outputs)` |
# | KL control | `beta` in DPO and GRPO, a fixed penalty | adaptive or fixed KL coefficient in PPO |
# | Algorithms | SFT, reward modeling, DPO, GRPO and many variants | mainly PPO and ILQL (offline RL), plus basic SFT |
# | Ecosystem | Hugging Face Transformers, PEFT, Accelerate | Transformers plus its own trainer stack |
# | Status | active, frequent releases | no longer actively maintained |
#
# - The idea is the same in both:
#   - Generate, score with a reward, update the policy
#   - Stay close to a reference model while doing it

# %% [markdown]
# # Summary: The Mental Model
#
# - Every stage is a `*Config` plus a `*Trainer` plus a dataset with the right
#   columns:
#   - `SFTTrainer`: imitate good answers (`prompt` + `completion`)
#   - `RewardTrainer`: learn a score from `prompt` + `chosen` + `rejected`
#   - `DPOTrainer`: learn from pairs directly
#   - `GRPOTrainer`: sample, reward with Python functions, update by group
#     advantage
# - `beta` keeps DPO and GRPO close to the starting model
# - The reward is the whole definition of "good"; if it can be gamed, the model
#   will game it
