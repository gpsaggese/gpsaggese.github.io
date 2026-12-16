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
# # Description
#
# This notebook walks through the main results of LEDGE.
#
# **Research question.** When a text-to-image model corrects its own images
# with a critic and an editor, does the correction fail because the critic
# gives the wrong diagnosis, or because the editor cannot execute a correct
# instruction?
#
# **Approach.** LEDGE compiles *oracle* instructions from the GenEval
# requirements of each prompt. The oracle is a perfect critic, so the editor's
# score with oracle instructions is the ceiling that any critic can reach with
# that editor. The gap between a critic and the oracle is the critic's fault;
# the gap between the oracle and 100% is the editor's. The same oracle
# instructions are used to fine-tune the critic (Qwen3-VL-8B with LoRA).
#
# The experiments take days on GPUs, so this notebook reads their saved
# GenEval results from `pipeline/results/` and runs in seconds. The
# building blocks are explained in `ledge.API.ipynb`.
#
# Flow:
# 1. Where do diffusion models fail on GenEval?
# 2. Table 1: critics against the oracle, with SD1.5 and VAREdit-8B
# 3. Which tasks the editor cannot fix, even with perfect instructions
# 4. Examples from the demo
# 5. Conclusions and limitations
#
# References:
# - Paper: see the arXiv link in `README.md`
# - Ghosh et al., GenEval (2023)
# - Mao et al., VAREdit (2025)
# - Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (2021)

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import pandas as pd

import ledge_utils as utils

_LOG = logging.getLogger(__name__)

# Use the class helpers for logging when they are available.
try:
    import helpers.hdbg as hdbg
    import helpers.hnotebook as hnotebook

    hdbg.init_logger(verbosity=logging.WARNING)
    hnotebook.config_notebook()
except ImportError:
    logging.basicConfig(level=logging.WARNING)

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 100)

# Convert `display` into `print()`.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # 1. Where do diffusion models fail?
#
# We ran four open text-to-image models on all 553 GenEval prompts, 4 images
# per prompt (2,212 images), with their recommended settings
# (`pipeline/configs/models.json`).

# %%
baselines = utils.load_baseline_summaries()
baselines.round(1)

# %%
utils.plot_per_task(baselines.T, title="GenEval accuracy of the unedited generators")

# %% [markdown]
# Single objects are easy for every model. The failures are compositional:
# counting, position, and binding a color to the right object (`color_attr`).
# Larger models are better but do not solve position.
#
# The rest of the study uses SD1.5, the smallest model, because it leaves the
# most room for correction. Here is where its wrong images come from.

# %%
sd15 = utils.load_geneval_results(utils.results_path(utils.ORIGINAL_SD15))
utils.failure_breakdown(sd15)

# %% [markdown]
# # 2. Table 1: critics against the oracle
#
# Each row edits the same 2,212 SD1.5 images with VAREdit-8B. Only the source of
# the instructions changes:
#
# - **baseline critic**: Qwen3-VL-8B, no fine-tuning, one error type per image
# - **zero-shot structured**: the same model with the LEDGE prompt and schema
# - **Molmo rules / Molmo QLoRA**: a second critic family, as a control
# - **LEDGE critic**: Qwen3-VL-8B fine-tuned with LoRA on oracle labels from a
#   disjoint set of training prompts (step-400 checkpoint)
# - **oracle**: instructions compiled from the GenEval requirements
#
# Repairs and regressions are counted against the original images. The
# p-values are exact McNemar tests, against the original and, paired, against
# the baseline critic.

# %%
table1 = utils.build_table1()
table1

# %% [markdown]
# If a row is missing, its results file is not in `pipeline/results/` (see the
# README for where to get it).
#
# What to look for:
#
# - How far each critic gets between the original and the oracle. In the
#   paper (macro): 42.2% original, 50.9% baseline critic, 59.4% LEDGE critic and
#   64.3% oracle.
# - Even the oracle stays far below 100%. With perfect instructions, the editor
#   is the bottleneck.
# - The regressions column: a critic that says `keep` leaves the image
#   unchanged, and every instruction asks to preserve the rest, so an edit
#   should rarely break a correct image.

# %%
if "LEDGE critic" in table1.index and "oracle" in table1.index:
    original = table1.loc["original", "macro"]
    critic = table1.loc["LEDGE critic", "macro"]
    oracle = table1.loc["oracle", "macro"]
    print(f"Share of the oracle's gain reached by the LEDGE critic: "
          f"{100 * (critic - original) / (oracle - original):.0f}%")
    print(f"Gap left to 100% with oracle instructions: {100 - oracle:.1f} points")

# %% [markdown]
# # 3. What the editor cannot fix
#
# Per-task accuracy shows where the remaining errors are. If the LEDGE critic
# and the oracle reach the same score on a task, the critic is good enough
# there, and only a better editor would help.

# %%
runs = {"original": utils.results_path(utils.ORIGINAL_SD15)}
for name, path in utils.available_table1_rows().items():
    if name in ("baseline critic", "LEDGE critic", "oracle"):
        runs[name] = path
per_task = utils.per_task_table(runs)
per_task.round(1)

# %%
utils.plot_per_task(per_task, title="SD1.5 + VAREdit-8B: accuracy per task")

# %% [markdown]
# In the paper, counting and position are most of the failures that remain with
# the oracle, and a second editor (FLUX.1 Kontext [dev]) reaches almost the same
# ceiling (64.9%). So these limits come from instruction-following editors in
# general, not from one model.
#
# A few images the LEDGE critic repaired, and a few it broke:

# %%
if "LEDGE critic" in runs:
    ours = utils.load_geneval_results(runs["LEDGE critic"])
    display(utils.changed_images(sd15, ours, kind="repairs"))
    display(utils.changed_images(sd15, ours, kind="regressions"))

# %% [markdown]
# # 4. Examples from the demo
#
# The demo (`ledge_demo/`) runs the full pipeline on new prompts with both
# critics. A saved run is in `demo_outputs/`. Single examples vary; the numbers
# above are averages over 2,212 images.

# %%
jobs = utils.list_demo_jobs()
utils.demo_table(jobs)

# %%
for job in jobs:
    utils.plot_demo_job(job)

# %% [markdown]
# # 5. Conclusions and limitations
#
# - **The critic matters.** Fine-tuning the critic on oracle labels raises
#   SD1.5's GenEval score much more than the baseline critic does, with the same
#   editor and the same images.
# - **The editor sets the ceiling.** With perfect instructions, two different
#   editors stop at about the same score. Counting and position edits are the
#   main failures.
# - **Transfer.** The critic was trained only on SD1.5 images, yet in the paper
#   it also improves SD3.5-Large (72.0% to 76.0%) and the T2I-CompBench scores.
#
# Limitations:
#
# - GenEval uses an object detector to score images, so its errors become our
#   errors. The paper checks the main results with an independent benchmark,
#   T2I-CompBench.
# - The oracle depends on GenEval's structured metadata. Free-form prompts have
#   no such metadata, so the oracle is a tool for analysis, not a product.
# - Each edit is one pass. Several rounds of critique and editing may do better,
#   at a higher cost.
