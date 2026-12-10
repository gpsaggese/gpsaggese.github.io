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
# # Small Language Models for Math and Logic: API
#
# This notebook shows the building blocks of the project on tiny examples, in
# the order the data flows through them:
#
# 1. **Synthetic data generators** (M1-M3 math, L1-L3 logic) with worked steps
# 2. **The solution format** (`Problem: ... Solution: <steps> #### <answer>`)
# 3. **Step checking**: math steps recomputed exactly, logic steps proved with z3
# 4. **The tokenizer**: one token per digit, reserved logic symbols
# 5. **The models**: six Qwen2.5-style sizes from ~1M to ~1.31B parameters
# 6. **Metrics**: exact match and unbiased pass@k
# 7. **A tiny training run on CPU**: corpus -> pretraining -> SFT, with the
#    same scripts as the real runs
#
# Everything runs on a laptop CPU in about a minute. The trained models and
# their results are in `UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic.example.ipynb`.
#
# The logic lives in `UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic_utils.py`
# and in the `logic_slm_*.py` modules; the notebook only calls them.
#
# References:
# - Project `README.md`: setup, how to run each stage, design decisions.
# - `references/format_v1.md`, `references/format_v2.md`: the solution format.
# - Chen et al. 2021, "Evaluating Large Language Models Trained on Code" (pass@k).
# - Cobbe et al. 2021, "Training Verifiers to Solve Math Word Problems" (GSM8K).

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import logging
import tempfile

# Third-party libraries.
import pandas as pd

# %%
import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebook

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
# Project modules (the notebook runs from the project directory).
import logic_slm_format as lsform
import logic_slm_scorers as lssco
import UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic_utils as ut

ut.init_loggers(_LOG)
pd.set_option("display.max_colwidth", 120)

# %% [markdown]
# ## 1. Synthetic data generators
#
# Each generator samples a problem, computes its answer with a program and
# writes the solution as checkable steps. The answers are correct by
# construction, so the data never needs human labels and can be generated in
# unlimited amounts (it is streamed during pretraining).

# %%
display(ut.generators_table())

# %% [markdown]
# One example per generator (same seed, same examples):

# %%
for name in ut.GENERATORS:
    ex = ut.generate_examples(name, n=1, seed=1)[0]
    print(f"===== {name}")
    print(lsform.render_example(ex))
    print()

# %% [markdown]
# Difficulty is a parameter. Training uses 1-4 arithmetic operations; the
# "extrapolation" test sets use 5-8, which the model never saw:

# %%
for ex in ut.generate_examples("M1", n=2, seed=3, n_ops_range=(6, 6)):
    print(lsform.render_example(ex), "\n")

# %% [markdown]
# ## 2. The solution format
#
# Every source, synthetic or real (GSM8K, MetaMathQA, ...), is rendered the
# same way. The prompt ends with `Solution:\n`; the model writes one step per
# line and the final answer after `####`. Parsing is the same for model
# outputs and gold solutions.

# %%
ex = ut.generate_examples("M1", n=1, seed=7)[0]
prompt, solution = lsform.render_prompt(ex), lsform.render_solution(ex)
print(repr(prompt))
print(repr(solution))
print("steps :", lsform.parse_steps(solution))
print("answer:", lsform.parse_answer(solution))

# %% [markdown]
# Answers are compared after normalization: leading zeros, a `+` sign, `$` and
# `%`, thousands separators, decimals and fractions are normalized, so `0051`,
# `$51`, `51.0` and `102/2` all match `51`. Trailing words are not removed
# (`51 apples` does not match): the model must write a bare number after
# `####`, as in the training data.

# %%
for pred in ["51", "0051", "+51", "$51", "51.0", "102/2", "51 apples", "52"]:
    print(f"{pred!r:12} matches 51: {lsform.answers_match(pred, '51', 'math')}")

# %% [markdown]
# ## 3. Checking every step
#
# A correct final answer can come from wrong reasoning. Because our steps are
# in a fixed form, each one can be verified:
# - math: `a op b = c` is recomputed exactly (with fractions);
# - logic: `premises => conclusion` is proved with the z3 SMT solver.

# %%
good = "17 + 4 = 21\n21 * 3 = 63\n63 - 12 = 51\n#### 51"
lucky = "17 + 4 = 22\n22 * 3 = 63\n63 - 12 = 51\n#### 51"
display(ut.check_steps(good, "math"))
display(ut.check_steps(lucky, "math"))

# %%
logic_ok = "p, p -> q => q\nq, q -> r => r\n#### yes"
logic_bad = "p, p -> q => q\nq, r -> q => r\n#### yes"
display(ut.check_steps(logic_ok, "logic"))
display(ut.check_steps(logic_bad, "logic"))

# %% [markdown]
# The scorer aggregates these checks. `correct_invalid_steps` counts right
# answers reached through a wrong step, a failure that exact match alone
# cannot see:

# %%
scores = lssco.score_completions([good, lucky, "17 + 4 = 21\n#### 21"], ["51"] * 3, "math")
display(pd.Series(scores).round(3))

# %% [markdown]
# ## 4. The tokenizer
#
# Byte-level BPE with two project-specific rules:
# - every digit is its own token, so `1234` is `1 2 3 4` and the model can
#   do column arithmetic (a standard BPE would merge digits unpredictably);
# - format markers and logic symbols (`####`, `->`, `=>`, `Solution:`, ...)
#   are reserved tokens that are never split.
#
# The real tokenizer has 32,763 tokens and was trained on the full corpus; here a
# small one is trained on 2,000 generated examples in a second.

# %%
texts = [lsform.render_example(ex) for name in ("M1", "M3", "L1", "L2")
         for ex in ut.generate_examples(name, n=500, seed=11)]
tok = ut.train_demo_tokenizer(texts, vocab_size=400)
print("vocabulary size:", len(tok))
display(ut.tokenize(tok, "Problem: 1234 + 56 = ?\nSolution:\n1234 + 56 = 1290\n#### 1290").T)

# %%
display(ut.tokenize(tok, "p & q -> r. forall x (Cat(x) -> Mammal(x)).").T)

# %% [markdown]
# ## 5. The models
#
# All models are decoder-only transformers in the Qwen2.5 layout (RMSNorm,
# rotary positions, SwiGLU, grouped-query attention, bias on Q/K/V, tied input
# and output embeddings), trained from scratch with our tokenizer. The two
# large sizes use exactly the layer shapes of Qwen2.5-0.5B and Qwen2.5-1.5B.
#
# Sizes are quoted as non-embedding parameters. With a 32k vocabulary the
# shared embedding dominates the smallest models (the "1M" model has ~5M
# parameters in total).

# %%
display(ut.model_sizes_table())

# %% [markdown]
# ## 6. Metrics: exact match and pass@k
#
# - **Exact match (greedy)**: one answer per problem, the most likely one.
# - **pass@k**: the probability that at least one of `k` sampled answers is
#   correct, estimated without bias from `n >= k` samples with `c` correct
#   (Chen et al. 2021): `1 - C(n-c, k) / C(n, k)`.
# - **majority@k**: the most frequent of `k` sampled answers.
#
# pass@k measures what the model *can* produce; it is the target that
# rejection sampling and GRPO turn into greedy accuracy. SFT checkpoints are
# selected by pass@8 on a validation set.

# %%
display(ut.pass_at_k_table(n=8, correct=[0, 1, 2, 4, 8], ks=[1, 4, 8]).round(3))

# %% [markdown]
# ## 7. A tiny training run on CPU
#
# The same scripts as the real experiments, with tiny settings:
# - `build_corpus.py` generates train / validation / test data and trains the
#   tokenizer;
# - `pretrain.py` trains a 2-layer model from random weights (next-token loss
#   on whole examples);
# - `sft.py` fine-tunes it with the loss on the solution tokens only, scores
#   pass@k each epoch and keeps the best checkpoint.
#
# On the cluster the same commands run on H100 GPUs with the real corpus (6.9B
# tokens), see the `README.md`. Post-training (RFT and GRPO) uses
# `posttrain_sample.py` and `grpo.py`; `smoke_cpu.py` runs every stage on CPU.

# %%
tmp_dir = tempfile.mkdtemp(prefix="slm_api_")
run = ut.train_tiny_model(tmp_dir)
print("pretrained model:", run["pretrained"])
print("SFT model       :", run["sft"])

# %% [markdown]
# Pretraining lowers the validation loss (next-token cross-entropy, from ~5.4
# at the start), so the model is learning token statistics:

# %%
keys = ["non_embedding_params", "train_time_s", "tokens_per_s", "val_loss"]
display(pd.Series({k: run["pretrain_metrics"][k] for k in keys}).round(4).to_frame("pretraining"))

# %% [markdown]
# But ~100k parameters and a few seconds of CPU training are far from enough
# to solve problems: the output below is not a valid solution. Even the ~1M
# model trained on 0.5B tokens on a GPU solves only half of the one-step
# problems; the example notebook shows how accuracy grows with size:

# %%
model, model_tok = ut.load_model(run["sft"])
problem = ut.generate_examples("M1", n=1, seed=5, n_ops_range=(1, 1))[0]
completion = ut.solve(model, model_tok, lsform.render_prompt(problem), max_new_tokens=24)
print(lsform.render_prompt(problem) + completion)
print("gold answer:", problem.answer, "| correct:",
      lssco.exact_match(completion, problem.answer, "math"))
