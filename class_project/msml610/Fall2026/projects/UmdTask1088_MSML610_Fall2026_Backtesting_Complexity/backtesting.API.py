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
# # Backtesting Complexity
#
# The simulation measures risk-adjusted excess returns with the annualized
# Sharpe ratio. Each year contains 252 trading days.

# %%
import backtesting_utils as utils

print(f"Trading days per year = {utils.TRADING_DAYS}")
