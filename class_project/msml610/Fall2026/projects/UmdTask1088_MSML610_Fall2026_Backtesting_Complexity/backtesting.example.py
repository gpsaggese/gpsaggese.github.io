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
# # How much does searching change a backtest?
#
# The first experiment will select the highest in-sample Sharpe ratio in
# each candidate pool and evaluate the same strategy on independent data.

# %%
import backtesting_utils as utils

print(f"Candidate counts = {utils.SEARCH_SIZES}")
