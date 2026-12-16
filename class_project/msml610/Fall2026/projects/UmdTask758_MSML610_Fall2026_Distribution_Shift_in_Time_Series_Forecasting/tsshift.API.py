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
# This notebook shows how to use the tools of the project on one series:
#
# - Create a series and shift it with a known type, start, and severity
# - Forecast it with models that share one interface
# - Measure the degradation against an unshifted twin
# - Score the stream of the errors with drift detectors
#
# It uses only synthetic data, so it needs no download of datasets. The last
# section downloads the weights of Chronos-Bolt.
#
# References:
# - Full study: `tsshift.example.ipynb`
# - Ansari et al., Chronos: Learning the Language of Time Series (2024)
# - Bifet and Gavalda, Learning from Time-Changing Data with Adaptive Windowing
#   (2007)

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import warnings

import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebook

import tsshift_utils as utils

_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
hdbg.init_logger(verbosity=logging.WARNING)
hnotebook.config_notebook()
warnings.filterwarnings("ignore")
utils.set_style()

# Convert `display` into `print()`.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # Load the data
#
# A `Task` is a series with the time `t0` of its shift. The data before
# `t0 - 400` trains the models, and the next 400 steps are clean: they give the
# error without shift and the reference of the detectors.

# %%
# Build a synthetic series: level + weekly seasonality + autoregressive noise.
task = utils.synthetic_task(seed=8)
print("length=", len(task.series), "t0=", task.t0, "train_end=", task.train_end)
display(task.series.describe().round(1))

# %% [markdown]
# # Shift the data
#
# - Covariate: the series is multiplied by `1 + severity`
# - Concept: the autoregressive coefficient goes from `c` to `c * (1 - 2 *
#   severity)`
# - Temporal: the seasonality is multiplied by `1 - 2 * severity`
#
# The shifted series and its twin share the same random draws, so they are equal
# before `t0` and differ after it only because of the shift.

# %%
# Plot the three shifts at the strongest severity.
utils.plot_shifts(task, severity=1.0)

# %%
# Show that the past is unchanged and that the future is shifted.
twin = task.values("none", 0.0)
shifted = task.values("covariate", 1.0)
print("equal before t0:", (twin[: task.t0] == shifted[: task.t0]).all())
print("ratio after t0:", (shifted[task.t0 :] / twin[task.t0 :]).mean())

# %% [markdown]
# # Forecast
#
# All the models have `fit(train, period)` and `predict(history, horizon,
# dates)`.

# %%
# List the models.
print(utils.list_models())

# %%
# Forecast the twin and the shifted series with Seasonal Naive.
naive_twin = utils.forecast_task(task, "snaive")
naive_shifted = utils.forecast_task(
    task, "snaive", shift="covariate", severity=1.0
)
display(naive_shifted.tail(3).round(2))

# %% [markdown]
# # Measure the degradation
#
# Doubling a series doubles the error of any model, even of a perfect one. So
# `delta_adj` divides by how much harder the problem is (here 2).

# %%
# Compare the errors of the shifted series and of its twin.
display(utils.summarize_phases(naive_shifted, naive_twin, ratio=2.0).round(3))

# %% [markdown]
# The raw degradation never goes away, while the adjusted one is 0 after the
# history is all after the shift: the model has recovered.

# %% [markdown]
# # Detect the shift
#
# Each detector gives a score at each step, using only past errors.

# %%
# Score the stream of the one-step errors.
scores = utils.detector_scores(naive_shifted)
display(scores.iloc[[0, 5, 10, 20, 40]].round(2))

# %%
# Plot the stream, the errors, and the Wasserstein score.
utils.plot_stream(naive_shifted, scores)

# %% [markdown]
# # Use a foundation model
#
# Chronos-Bolt uses the same interface. It is zero-shot: `fit()` only loads it.

# %%
# Forecast every 4 steps, to be fast.
chronos_twin = utils.forecast_task(task, "chronos_bolt", step=4)
chronos_shifted = utils.forecast_task(
    task, "chronos_bolt", shift="covariate", severity=1.0, step=4
)
display(
    utils.summarize_phases(chronos_shifted, chronos_twin, ratio=2.0).round(3)
)

# %% [markdown]
# # Shift the labels
#
# A label shift changes how often each target value appears. It does not change
# the series, only the weight of each window.

# %%
# Weigh the windows so that high targets are more frequent.
targets = naive_twin["actual"].to_numpy()
weights = utils.label_weights(targets, severity=1.0)
print(
    "mean target:",
    targets.mean().round(1),
    "->",
    (weights * targets).sum().round(1),
)
print(
    "error:",
    naive_twin["mae"].mean().round(2),
    "->",
    (weights * naive_twin["mae"]).sum().round(2),
)
