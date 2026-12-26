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
# # Small Language Models for Math and Logic: Results
#
# We trained decoder-only language models **from scratch** at six sizes, from
# ~1M to ~1.31B non-embedding parameters, on real open math data plus our own
# program-verified synthetic data, in four stages:
#
# 1. **pretraining** on 6.9B tokens (FineMath, TinyGSM, OpenMathInstruct-2,
#    MetaMathQA, Orca-Math, GSM8K train, synthetic math and logic);
# 2. **SFT + fixes**: supervised fine-tuning on worked solutions, plus targeted
#    fixes for failures found after pretraining (ProofWriter proofs,
#    state-tracking arithmetic steps);
# 3. **RFT** (rejection-sampling fine-tuning): sample 8 answers per problem,
#    keep the correct ones, fine-tune on them;
# 4. **GRPO**: reinforcement learning with the exact-match reward (TRL).
#
# This notebook loads the evaluation results of every model and stage and
# answers the project's questions:
#
# - What is the **minimum size** for reliable multi-step reasoning? *Reliable*
#   means at least 80% accuracy at every length from 2 to 4 steps, on both
#   synthetic arithmetic (M1) and word problems (M3), for the GRPO models.
# - How do accuracy and generalization **scale with size**?
# - What does **each training stage** add?
# - Does **real data** help over synthetic-only data? Does a **curriculum**?
#   Does **logic data** transfer to arithmetic?
# - Is a **checkable reward (GRPO)** better than supervised training at the
#   same compute?
# - How do our models compare with **open models** of similar size, and what
#   did they **cost**?
#
# All numbers come from `results/` (evaluation summaries committed to git), so
# the notebook runs on a laptop without GPUs or checkpoints. The last section
# solves problems with a trained model when one is available.
#
# References:
# - Project `README.md` and `reports/final_report.md`.
# - Cobbe et al. 2021 (GSM8K), Patel et al. 2021 (SVAMP), Hendrycks et al.
#   2021 (MATH), Tafjord et al. 2021 (ProofWriter).
# - Shao et al. 2024, "DeepSeekMath" (GRPO); Yuan et al. 2023 (RFT).

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import logging
import os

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
import logic_slm_format as lsform
import UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic_utils as ut

ut.init_loggers(_LOG)
pd.set_option("display.width", 160)
# Run with `SAVE_FIGURES=1` in the environment to (re)write the figures in
# `reports/figures/` used by the report.
SAVE_FIGURES = os.environ.get("SAVE_FIGURES", "") == "1"


def fig_name(name: str) -> str:
    """
    Return the file name to save a figure under, or "" to skip saving.
    """
    return name if SAVE_FIGURES else ""


# %% [markdown]
# ## Load the results
#
# One row per (model run, evaluation set). Run names encode the stage and the
# size: `pt2_` pretrained, `sftfix_` SFT + fixes, `rft_`, `grpo2_`, with sizes
# `q1m` ... `q1.5b`. Ablations add a suffix (`_cur` curriculum, `_nologic`).

# %%
df = ut.load_eval_results()
print(f"{df['run'].nunique()} runs, {df['set'].nunique()} evaluation sets")
display(df.groupby("stage")["run"].nunique().rename("runs").to_frame())

# %% [markdown]
# The six sizes (non-embedding parameters; the shared 32k-token embedding adds
# ~4M-19M, so the "1M" model has ~5M parameters in total):

# %%
display(ut.model_sizes_table())

# %% [markdown]
# ## 1. Minimum size for multi-step reasoning
#
# The synthetic test sets break accuracy down by the number of reasoning
# steps. Training used 1-4 steps; 5-8 steps test extrapolation.
#
# **Arithmetic (M1):** one operation per step, e.g. `(17 + 4) * 3 - 12`.

# %%
m1 = ut.accuracy_by_steps(df, "m1", stage="grpo")
display(m1)
_ = ut.plot_accuracy_by_steps(m1, "Arithmetic (M1), GRPO models",
                              save_as=fig_name("m1_accuracy_by_steps"))

# %% [markdown]
# **Word problems (M3):**

# %%
m3 = ut.accuracy_by_steps(df, "m3", stage="grpo")
display(m3)
_ = ut.plot_accuracy_by_steps(m3, "Word problems (M3), GRPO models",
                              save_as=fig_name("m3_accuracy_by_steps"))

# %% [markdown]
# **Propositional logic (L1)**, by proof depth (answers are yes / no /
# unknown, so chance is ~33%):

# %%
display(ut.accuracy_by_steps(df, "l1", stage="grpo"))

# %% [markdown]
# **Reading.**
# - The ~1M model fails beyond one step (51% at 1 step, 14% at 3 steps of
#   arithmetic): it learned the format, not the computation.
# - ~10M is the first size that handles 2 steps most of the time (80%) but is
#   unreliable at 3 and 4 (66% / 49% on arithmetic).
# - **~50M is the smallest reliable size** (≥ 80% at 2-4 steps: 80-93% on
#   arithmetic, 88-96% on word problems). Bigger models mainly add robustness
#   at more steps.
# - Beyond the training range everything degrades. Arithmetic extrapolates
#   partly (the 1.31B model keeps 52% at 8 steps), word problems collapse after
#   5 steps at every size: the models learned the lengths they saw.

# %% [markdown]
# ## 2. Accuracy by size and stage on real benchmarks
#
# Greedy exact match (%). GSM8K (1,319 grade-school word problems) is the
# main benchmark; SVAMP (300) tests robustness to rephrasing; MATH-500 is
# competition math (a stretch goal); ProofWriter depth-5 is English logic
# with proofs up to 5 steps.

# %%
for set_name in ["real_gsm8k-test", "real_svamp", "real_math500@1024", "real_pw-depth5"]:
    print(ut.SET_LABELS[set_name])
    display(ut.accuracy_table(df, set_name))

# %%
_ = ut.plot_accuracy_by_size(
    df, ["real_gsm8k-test", "real_svamp", "real_pw-depth5"],
    stages=["pretrained", "sft_fixes", "rft", "grpo"],
    save_as=fig_name("accuracy_by_size_and_stage"))

# %% [markdown]
# **Are the differences real?** 95% bootstrap intervals over problems, and
# paired differences between stages (`*` = the interval excludes 0), from
# `confidence_intervals.py`:

# %%
ci = ut.read_markdown_tables()
display(ci["GSM8K: greedy accuracy, % [95% interval]"])
display(ci["GSM8K: paired difference, points [95% interval]; * = interval excludes 0"])
display(ci["ProofWriter-d5: paired difference, points [95% interval]; * = interval excludes 0"])

# %% [markdown]
# **Reading.**
# - **Size is the main lever on GSM8K**: 2.9% (1M) -> 17.3% (10M) -> 27.4%
#   (50M) -> 38.4% (119M) -> 42.3% (358M) -> 46.3% (1.31B) after GRPO. Gains
#   shrink with size: x3.7 parameters from 358M to 1.31B buy 4 points.
# - **Most of the math ability comes from pretraining.** SFT + fixes does not
#   raise GSM8K at any size (differences within noise, -2.4 at 10M); its large
#   effect is on ProofWriter (+45 to +62 points at every size), where it added
#   worked proofs in ProofWriter's style.
# - **RFT** is within noise on GSM8K at every size.
# - **GRPO** is the first stage after pretraining that raises GSM8K, with
#   significant gains at 10M (+4.8) and 119M (+3.0) and smaller, not
#   significant ones elsewhere.

# %% [markdown]
# ## 3. Generalization beyond the training distribution
#
# Synthetic test sets of the GRPO models: `id` = same distribution as
# training, `extrap` = longer problems (5-8 steps / deeper proofs), `heldout` =
# phrasing templates never seen in training.

# %%
gen = ut.generalization_table(df, stage="grpo")
display(gen[[c for c in gen.columns if c.startswith(("m1", "m3", "l3"))]])

# %% [markdown]
# Held-out templates cost ~45 points on word problems (M3: 99% -> 52% at
# 358M): the models partly memorize phrasings. Extrapolation to more steps is
# the hardest test at every size.

# %% [markdown]
# ## 4. Data ablations
#
# ### Real + synthetic (plan v2) vs. synthetic-only (plan v1)
#
# The v1 model (125M, synthetic data only) against the v2 model of the same
# size (119M, 90% real + 10% synthetic), both after pretraining only:

# %%
display(ut.compare_runs(
    df, {"v1 125M synthetic only": "v1_125m", "v2 119M real + synthetic": "pt2_q125m"},
    ["real_gsm8k-test", "real_svamp", "m1_test_extrap", "m3_test_heldout", "real_pw-depth5"]))

# %% [markdown]
# Real data is what makes GSM8K / SVAMP possible at all (0.6% -> 36.5%), and
# it also improves extrapolation and robustness to new phrasings on our own
# synthetic tasks. ProofWriter is the exception (32.8% vs. 4.5%): after
# pretraining the v2 model gives a final answer on only 22% of ProofWriter
# problems (the v1 model on all of them); SFT + fixes corrected this with
# ProofWriter-style proofs (60.4% at 119M, section 2).
#
# ### Curriculum and logic-data ablations (10M and 50M)
#
# - **Curriculum (E9):** easy -> hard ordering instead of a fixed mixture,
#   same tokens.
# - **No logic (E10):** the logic generators removed from pretraining.

# %%
sets = ["real_gsm8k-test", "real_svamp", "m1_test_id", "m1_test_extrap", "m3_test_id",
        "l1_test_id"]
for size in ["q10m", "q50m"]:
    print(ut.SIZE_LABELS[size], "pretrained")
    display(ut.compare_runs(df, {"fixed mixture": f"pt2_{size}",
                                 "curriculum": f"pt2_{size}_cur",
                                 "no logic": f"pt2_{size}_nologic"}, sets))

# %% [markdown]
# - The curriculum does not help: slightly worse at 10M (GSM8K 13.4 -> 11.3),
#   the same within noise at 50M.
# - Removing logic data makes real math slightly better (GSM8K +0.6 / +1.9,
#   the tokens go to math instead), 5-8-step arithmetic slightly worse, and of
#   course removes logic ability: **we see no transfer from logic to
#   arithmetic** at these sizes.

# %% [markdown]
# ## 5. GRPO vs. supervised training at the same compute (E11)
#
# Is the GRPO gain due to the reward, or just to more training? From the same
# RFT checkpoint, the control (E11) trains with plain supervised learning on
# the same problems with the datasets' own solutions, for slightly more GPU
# time than GRPO used.

# %%
for size in ["q125m", "q0.5b"]:
    print(ut.SIZE_LABELS[size])
    display(ut.compare_runs(df, {"RFT (start)": f"rft_{size}",
                                 "E11 supervised": f"e11_{size}",
                                 "GRPO": f"grpo2_{size}"},
                            ["real_gsm8k-test", "real_svamp", "real_math500@1024", "real_pw-depth5"]))

# %% [markdown]
# At matched compute GRPO beats supervised fine-tuning by 8-11 points on
# GSM8K. The control even falls below its starting point (it overfits: ~21
# passes over the 25k problems, best checkpoint after ~10), so the
# conservative estimate of GRPO's own gain is the smaller GRPO - RFT
# difference: +3.0 GSM8K points at 119M (significant) and +0.9 at 358M
# (within noise).
#
# GRPO's training reward rose at every size:

# %%
grpo = ut.load_posttrain_summary("grpo")
display(grpo[["init", "lr", "steps", "correct_start", "correct_end", "train_time_s"]])

# %% [markdown]
# ## 6. Comparison with open models (E12)
#
# SmolLM2 and Qwen2.5 base models, evaluated few-shot in our format with our
# scorer (greedy). They are reference points: they were trained on far more
# data (SmolLM2: 2-11T tokens, Qwen2.5: 18T) and never on our training sets.

# %%
display(ut.open_model_table(df))

# %% [markdown]
# - Our 119M model (38.4% GSM8K) beats every open model up to 1.7B parameters
#   except Qwen2.5-1.5B, with ~5B pretraining tokens.
# - At ~1.5B, Qwen2.5 is 16 points ahead on GSM8K (62.2% vs. 46.3%).
# - ProofWriter favors our models because they were fine-tuned on its training
#   split, while the open models see 6 examples.

# %% [markdown]
# ## 7. Training cost
#
# Compute of each released model's lineage (pretraining -> SFT + fixes -> RFT
# -> GRPO), from the cluster accounting. SU = Zaratan service units (one H100
# GPU-hour = 144 SU).

# %%
cost = ut.load_training_cost()
display(cost.xs("su", axis=1, level=1).round(0))
display(cost.xs("gpu_hours", axis=1, level=1).round(1))

# %%
_ = ut.plot_cost_vs_accuracy(df, cost, save_as=fig_name("cost_vs_gsm8k"))

# %% [markdown]
# Pretraining dominates the cost of the large models (80% of the 1.31B
# model's 12.8k SU) and post-training is cheap there (RFT + GRPO: 6%). For the
# small models it is the other way round: pretraining is cheap and post-
# training is 34-42% of the total at 1M / 10M. Returns diminish at the top:
# going from 358M to 1.31B costs 3.3x the compute (3.9k -> 12.8k SU) for 4
# GSM8K points.

# %% [markdown]
# ## 8. Try a trained model
#
# The checkpoints are not in git. The six GRPO models are public on Hugging
# Face (huggingface.co/ShigaGo9); download one into `models/grpo2_<size>/final`,
# e.g.
#
# ```bash
# > hf download ShigaGo9/logi-zoro-358M --local-dir models/grpo2_q0.5b/final
# ```
#
# or set `LOGIC_SLM_MODEL=/path/to/model`. The cell below then solves a few
# problems with it; otherwise it is skipped.

# %%
checkpoint = ut.find_checkpoint("q0.5b")
questions = [
    "A baker makes 12 trays of 24 cookies and sells 150 cookies. How many cookies are left?",
    "(17 + 4) * 3 - 12 = ?",
]
if checkpoint is None:
    print("No checkpoint found on this machine: skipping (see the cell above).")
else:
    model, tok = ut.load_model(checkpoint)
    for q in questions:
        prompt = ut.math_prompt(q)
        completion = ut.solve(model, tok, prompt)
        print(prompt + completion)
        print("answer:", lsform.parse_answer(completion), "\n")

# %% [markdown]
# ## Conclusions
#
# 1. **Minimum size:** ~50M non-embedding parameters is the smallest size with
#    reliable multi-step reasoning (≥ 80% at 2-4 steps on arithmetic and word
#    problems, GRPO models); ~1M learns only the format, ~10M handles 2 steps
#    but not 3-4.
# 2. **Scale:** GSM8K accuracy rises steadily with size (2.9% -> 46.3% from 1M
#    to 1.31B) with diminishing returns per parameter.
# 3. **Stages:** pretraining provides most of the math ability. SFT + fixes
#    matters for logic (ProofWriter +45 to +62 points), RFT adds little, and
#    GRPO is the only later stage that raises GSM8K, significantly at 10M and
#    119M.
# 4. **Checkable reward:** at matched compute, GRPO beats supervised
#    fine-tuning on the same problems by 8-11 GSM8K points; because that control
#    overfit, the conservative estimate of GRPO's own gain is +3.0 (119M) and
#    +0.9 (358M) points over RFT.
# 5. **Data:** real data is essential for real benchmarks; a curriculum did
#    not help and logic data did not transfer to arithmetic.
# 6. **Generalization** remains the weak point: new phrasings cost ~45 points
#    on word problems and accuracy falls quickly beyond the training lengths.
