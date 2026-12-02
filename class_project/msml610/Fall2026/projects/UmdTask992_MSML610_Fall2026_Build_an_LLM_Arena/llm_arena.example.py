# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.0
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # LLM Arena: end-to-end study
#
# This notebook will hold our end-to-end study: collecting votes in the arena,
# ranking the contestants, and answering our three questions.
#
# 1. **Vote budget**: how many votes does a stable ranking need, and does picking
#    the most uncertain pairs first reduce that number?
# 2. **Judge vs. human**: does an LLM judge rank the contestants the way human
#    voters do, and where does it disagree?
# 3. **Category flips**: does the winner change from one kind of prompt to
#    another?
#
# It is built up over the next iterations of the PR. For now it only loads the
# data, using the functions introduced in `llm_arena.API.ipynb`.

# %%
# %pip install --quiet --root-user-action=ignore pyarrow==23.0.1

# %%
# %load_ext autoreload
# %autoreload 2

import logging

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils

_LOG = logging.getLogger(__name__)
lautils.init_loggers(_LOG)

DATA_DIR = "data"

# %%
raw = lautils.load_mt_bench(DATA_DIR)
votes = lautils.build_vote_log(raw)
lautils.summarize_votes(votes)
