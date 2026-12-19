# %% [markdown]
# # Price-label sentiment: API walkthrough
#
# Author: @ypeng12, MSML610 Fall 2026, research project, course issue #861.
#
# This notebook introduces the functions that the example notebook uses.
#
# | Module | Purpose |
# | --- | --- |
# | `price_label_study` | Main 2026 study: model comparison and move attribution |
# | `financial_sentiment_utils` | 2023 BERT study, trading audit, label arithmetic |

# %%
import json
from pathlib import Path

import pandas as pd

import financial_sentiment_utils as utils
import price_label_study as plst

# %% [markdown]
# ## 1. A price label
#
# `price_label()` returns the stock return minus the benchmark return. The prices
# below are made-up numbers that only show the arithmetic.

# %%
label = utils.price_label([100, 102, 101, 105], [100, 101, 101, 102], 0, 3)
assert abs(label["excess_return"] - 0.03) < 1e-12
label

# %% [markdown]
# An outcome that has not happened yet is an error, and never a zero.

# %%
try:
    utils.price_label([100, 102], [100, 101], 0, 10)
except ValueError as error:
    print("Rejected:", error)

# %% [markdown]
# ## 2. Scoring a model
#
# `load_ranks()` returns one row per stock and session. `daily_rank_ic()` gives
# one Spearman correlation per session, and `newey_west_tstat()` tests their mean.
# Use `lag = horizon - 1` when label windows overlap.

# %%
ranks = plst.load_ranks()
ic = plst.daily_rank_ic(ranks, "ridge_gap_ex", "gap_ex")
print(f"mean {ic.mean():.4f}, t {plst.newey_west_tstat(ic):.2f}, n {len(ic)}")
ic.head()

# %% [markdown]
# `compare_models()` does this for every model on one label.

# %%
plst.compare_models(ranks, "gap_ex")

# %% [markdown]
# ## 3. Move attribution
#
# `load_attribution_counts()` checks that flagged <= with news <= all moves.
# `attribution_rates()` turns the counts into rates.

# %%
counts = plst.load_attribution_counts()
pd.Series(plst.attribution_rates(counts))

# %% [markdown]
# ## 4. The 2023 study
#
# `load_evidence()` verifies the checksums of saved results. `model_comparison()`
# returns errors in percentage points, and `audit_strategy()` recomputes profit
# from the daily equity curve. Loading a result does not retrain its model.

# %%
bert, strategy, hashes = utils.load_evidence()
pd.DataFrame(utils.model_comparison(bert)).head(9)

# %%
pd.DataFrame(utils.audit_strategy(strategy)["models"])

# %% [markdown]
# `refit_baselines()` really fits four models on 91 company-days and tests them on
# 87 later ones.

# %%
packet = json.loads(Path("data/historical_features.json").read_text())
print("data kind:", packet["data_kind"])
pd.DataFrame(utils.refit_baselines())
