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
# This notebook answers four questions about forecasting models under
# distribution shift:
#
# 1. Does each shift degrade the models in a predictable way?
# 2. Do foundation models handle covariate shift better than classical models,
#    but not concept drift?
# 3. Can alarms on the errors come before the error visibly rises?
# 4. Is it better to choose models by robustness, and to retrain on alarms?
#
# The experiments take several hours on a laptop, so the notebook reads the
# tables in `results/tables`. To compute them again, run
# `experiments/run_all.sh`. A live example on one series is in
# `tsshift.API.ipynb`.
#
# References:
# - Project:
#   `research/ideas/draft.Distribution_Shift_in_Time_Series_Forecasting.md`
# - Report with the method and the limitations: `report/report.md`
# - Ansari et al., Chronos: Learning the Language of Time Series (2024)
# - Gama et al., A Survey on Concept Drift Adaptation (2014)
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
import pandas as pd

import tsshift_utils as utils

_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
hdbg.init_logger(verbosity=logging.WARNING)
hnotebook.config_notebook()
warnings.filterwarnings("ignore")
utils.set_style()
pd.set_option("display.width", 200)

# Convert `display` into `print()`.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # Load the data
#
# - **Energy**: daily demand of 12 US balancing authorities (EIA)
# - **Finance**: daily Parkinson volatility of 12 assets (Yahoo Finance)
# - **Weather**: daily maximum temperature of 12 US stations (NOAA)
# - **Synthetic**: 20 series with known process, and 40 only for false alarms
#
# The shift date of the real data, 2025-10-15, is after the release of the three
# foundation models, so they can't have seen the test period.

# %%
# Show the quality of the data.
quality = pd.concat(
    [
        utils.read_table(f"data_quality_{n}")
        for n in ("energy", "finance", "weather")
    ]
)
display(
    quality.groupby("dataset").agg(
        series=("unique_id", "size"),
        start=("start", "min"),
        end=("end", "max"),
        outliers=("n_outliers", "sum"),
        filled=("n_filled", "sum"),
    )
)

# %%
# Plot one series of each dataset, if the data was downloaded.
if utils.has_real_data():
    names = ("energy", "finance", "weather")
    utils.plot_examples(
        {n: utils.load_real(n) for n in names}, ("PJM", "SPY", "NYC")
    )
else:
    print(
        "No data in `data/`, so the plot of the series is skipped. To see "
        "it, run `python -m experiments.download_data` (about 1 minute). "
        "The rest of the notebook uses only the stored tables."
    )

# %% [markdown]
# - The outliers are reporting errors: e.g., one hour with 9971 GW in TVA, whose
#   median is 18 GW
# - Energy and weather have strong seasonality; volatility has little seasonality
#   and sudden jumps

# %% [markdown]
# # Create the shifts
#
# Each shifted series has a twin without shift on the same dates.

# %% [markdown]
# ![shifts_energy](results/figures/shifts_energy.png)

# %% [markdown]
# # Compute the accuracy without shift
#
# All the models see the same 128 values, and the classical ones are fit only on
# data that ends 400 steps before the shift.

# %%
# Show the MASE of the 7-step forecasts (below 1 beats a naive forecast).
clean = utils.read_table("clean_accuracy").query("horizon == 7")
display(clean.pivot(index="model", columns="dataset", values="mase").round(2))

# %% [markdown]
# - The foundation models are the best on finance, but ARIMA or the echo state
#   network are about as good on the other datasets
# - Prophet is worse than Seasonal Naive on finance

# %% [markdown]
# # Measure the degradation
#
# - `transition`: forecasts made in the first 28 steps after the shift
# - `settled`: all of the history is after the shift
# - The degradation is adjusted: 0 means no harm beyond what makes the problem
#   harder for any model

# %% [markdown]
# ![heatmap](results/figures/heatmap.png)

# %% [markdown]
# - Covariate shift is the most harmful, and almost all the models recover
#   completely; the exceptions are Prophet and the echo state network, which keep
#   the
#   old scale, and ARIMA on energy (+20%)
# - Volatility has little structure to break, so the shifts change little
# - Concept drift makes most of the series harder to predict
# - Shifts do not always hurt, as reported by Simeone (2026) for energy

# %% [markdown]
# ![recovery](results/figures/recovery.png)

# %% [markdown]
# # Question 1: is the degradation predictable?
#
# The rankings of the models are compared across the three real datasets.
# Support needs Kendall's W of at least 0.7 and an interval above 0.5.

# %%
# Show the agreement of the rankings.
q1 = utils.read_table("q1_agreement_real")
columns = [
    "shift",
    "phase",
    "kendall_w",
    "w_low",
    "w_high",
    "n_flips",
    "supported",
]
display(q1[columns].round(2))

# %%
# Show the pairs of models with a significant opposite order.
display(utils.read_table("q1_flips_real").round(2))

# %% [markdown]
# **Answer: mostly no.** At severity 1, only settled concept drift passes the
# threshold (0.75). At severity 0.5 only settled temporal shift passes, and at
# 0.25
# no case does (`q1_by_severity`). At severity 1 there
# are 9 flips in the Bonferroni bootstrap, and 4 are confirmed by a t-test. They
# are
# the counterexample in the project description. Three datasets are few, so this
# does not exclude some agreement.

# %%
# Show if the ranking of two halves of the same domain agree (1 = no noise).
display(
    utils.read_table("q1_reliability")
    .pivot(index="dataset", columns=["shift", "phase"], values="split_half")
    .round(2)
)
# Show the agreement across domains and across shift dates.
display(utils.read_table("q1_cells").round(2))

# %% [markdown]
# - For covariate shift the rankings are reliable in one domain, so the
#   disagreement across domains is not noise
# - Rankings agree more across dates of one domain than across domains

# %% [markdown]
# # Question 2: are foundation models more robust?
#
# Negative differences mean that the foundation models degrade less.

# %% [markdown]
# ![families](results/figures/families.png)

# %%
# Compare with all the classical models, and with parts of them.
parts = []
for name in ("real", "no_prophet", "arima", "scaled", "no_weather"):
    table = utils.read_table(f"q2_families_{name}")
    parts.append(
        table[["shift", "phase", "diff", "diff_low", "diff_high"]].assign(
            classical=name
        )
    )
q2 = pd.concat(parts)
q2["text"] = [
    f"{d:+.2f} [{low:+.2f}, {high:+.2f}]"
    for d, low, high in zip(
        q2["diff"], q2["diff_low"], q2["diff_high"], strict=False
    )
]
display(q2.pivot(index=["shift", "phase"], columns="classical", values="text"))

# %% [markdown]
# - Covariate shift: the foundation models degrade much less than the classical
#   models as a group, but **not less than ARIMA alone**
# - Concept drift: they degrade less, also than ARIMA alone
#
# This suggests that the large difference comes from models that keep the old
# scale. The next test changes only that.

# %%
# Show an echo state network with and without the normalization of each window.
ablation = utils.read_table("normalization_ablation").query(
    "shift == 'covariate'"
)
display(
    ablation.pivot_table(
        index=["phase", "model"], columns="dataset", values="delta_adj"
    ).round(2)
)
display(
    utils.read_table("normalization_ablation_clean")
    .pivot(index="model", columns="dataset", values="mase")
    .round(2)
)

# %% [markdown]
# **Answer: it depends on the severity.** The rule written before the runs
# (covariate difference below 0 and concept difference within +-10 points) is met
# at severities 0.25 and 0.5, and not at 1 (`q2_preset_rule`). At severity 1 the
# foundation models also degrade less under concept drift (settled: -0.14 [-0.18,
# -0.12]), but this comes from energy: without it the families are equivalent. On
# finance the foundation models degrade more under covariate shift in the
# transition (`q2_by_dataset`). Normalizing each window is enough to remove all
# of
# the settled damage of a covariate shift, without any pretraining, with a small
# loss of accuracy. This last result is post-hoc, so it is exploratory.

# %%
# Show the rule written before the runs, and the families at each severity.
display(utils.read_table("q2_preset_rule"))
grid = utils.read_table("q2_grid").query("metric == 'mae' and horizon == 7")
display(
    grid[grid["shift"].isin(["covariate", "concept"])]
    .pivot(index=["shift", "phase"], columns="severity", values="diff")
    .round(2)
)

# %%
# Show the result with the (domain, date) cell and with the domain as the unit.
cells = utils.read_table("q2_cells").query("classical == 'all'")
display(cells.round(2))

# %% [markdown]
# With the domain as the unit there are only 3, and the intervals include 0, so
# we
# can't claim that the result holds for other domains.

# %%
# Show the covariate shift of the temperature in two units (0 = no damage).
display(
    utils.read_table("units")
    .pivot(index="model", columns="unit", values="delta_adj")
    .round(2)
)

# %% [markdown]
# Multiplying a temperature depends on where its zero is, so the size of the
# damage on weather is arbitrary. Without weather the answer is the same.

# %% [markdown]
# ## Context length
#
# Chronos-Bolt recovers more slowly with a longer context.

# %% [markdown]
# ![context](results/figures/context.png)

# %% [markdown]
# A longer context is more accurate without shift, but it keeps old values for
# longer. The length of the context is a choice between the two.

# %% [markdown]
# # Question 3: can alarms come early?
#
# The detectors and the visible rise (rolling error) have the same false-alarm
# target (5%), and the thresholds come from the clean streams of other series.

# %%
# Show the alarms over all the streams and severities.
q3 = utils.read_table("q3_overall")
columns = [
    "detector",
    "miss",
    "median_delay",
    "median_lead",
    "mean_lead",
    "share_earlier",
    "share_later",
    "fpr",
]
display(q3[~q3["detector"].str.contains("default")][columns].round(2))

# %% [markdown]
# ![alarms](results/figures/alarms.png)

# %% [markdown]
# **Answer: no.** The median lead is 0 and more than 60% of the streams have no
# alarm, so the conditions for support (lead above 0, at most 20% of misses)
# fail. The rolling error is as fast as the detectors, and KS is much slower.
# The target of 5% false alarms is not met on weather (7-18%), since its errors
# change with the season. The answer is the same for targets from 2% to 20%, and
# if
# only harmful shifts count.

# %%
# Show the detectors with their usual thresholds and no calibration.
display(q3[q3["detector"].str.contains("default")][columns].round(2))

# %% [markdown]
# DDM with its published threshold looks early, but it alarms on 42% of the
# streams without drift. The comparison is fair only at the same false-alarm
# rate.

# %% [markdown]
# # Question 4: what should change in practice?

# %% [markdown]
# ## Choose by robustness
#
# The choice by accuracy uses the clean error on the dataset itself. The choice
# by
# robustness uses the degradation measured on the *other* datasets. `combined`
# multiplies the two.

# %%
# Show the change of the error after the shift, versus the choice by accuracy.
display(utils.read_table("q4a_test").round(3))

# %%
# Show how much the result depends on one shift and on some of the models.
display(utils.read_table("q4a_sensitivity").round(3))

# %% [markdown]
# **Answer: only for strong shifts.** At severity 1, choosing by `robustness`
# lowers the error by 18%, and `combined` by 22-24%, but most of it comes from
# covariate shift and from avoiding models that keep the old scale. At severity
# 0.25 `robustness` raises the error by 11-14%, and at 0.5 the change is not
# significant (`q4a_by_severity`). Without covariate shift `robustness` gives no
# significant gain. The type and the severity of the shift are assumed known, so
# the gain is an upper bound.

# %%
# Show the choice of the model at each severity.
display(utils.read_table("q4a_by_severity").round(3))

# %% [markdown]
# ## Retrain on alarms

# %% [markdown]
# ![retrain](results/figures/retrain.png)

# %%
# Show the test of the policies.
q4b = utils.read_table("q4b_test").query(
    "shift == 'all shifts' and dataset == 'all'"
)
display(q4b.round(3))

# %% [markdown]
# **Answer: for ARIMA, not in general.** With each dataset weighted equally,
# alarms use 85% fewer retrains than the monthly schedule, with a 7.7% larger
# error, above the limit of 5%. The alarm threshold was calibrated on shorter
# streams, so a third of the streams without shift retrain. With a threshold
# calibrated on streams like the retraining one, the error is 12.6% larger, and
# 19% of the streams without shift still retrain (61% on weather). ARIMA keeps
# its accuracy under both calibrations; Prophet does not.

# %% [markdown]
# # Real events
#
# Errors in the 28 steps after an event versus the 60 steps before it. Four
# events are before the release of all three foundation models, which may have
# seen them. The tariff shock (April 2025) is after the release of Moirai 1.1 and
# Chronos-Bolt, and before TimesFM 2.5. The numbers are descriptive.

# %%
# Show the change of the error (0 = none) around the events.
events = utils.read_table("events")
display(events.pivot(index="model", columns="event", values="ratio").round(2))

# %% [markdown]
# - The COVID crash and the tariff shock hit all the models, also the foundation
#   models
# - The heat dome in Seattle changes the error little
# - In the COVID lockdowns the error of energy forecasts of most of the models
#   decreased, as reported by Simeone (2026)

# %% [markdown]
# # Controls: other shift dates
#
# The same study with a shift in October 2023 (before the release of the models)
# and in
# March 2025 (before the release of TimesFM).

# %%
# Compare the family differences on the three dates.
parts = []
for name in ("real", "old", "spring"):
    table = utils.read_table(f"q2_families_{name}")
    table["text"] = [
        f"{d:+.2f} [{low:+.2f}, {high:+.2f}]"
        for d, low, high in zip(
            table["diff"], table["diff_low"], table["diff_high"], strict=False
        )
    ]
    parts.append(table.assign(date=name))
display(
    pd.concat(parts).pivot(
        index=["shift", "phase"], columns="date", values="text"
    )
)

# %% [markdown]
# The signs are the same for covariate shift and for settled concept drift. This
# control gives no sign that the conclusions depend on memorized data, but it
# can't
# prove that there is no contamination.

# %% [markdown]
# # Conclusions
#
# - Robustness rankings do not transfer reliably across domains, at any severity
# - Foundation models recover from a change of scale, but so does any model that
#   normalizes its input. They degrade less under concept drift only at severity
#   1, because of the energy data
# - Three domains are too few to generalize
# - No detector beats a rolling error at the same false-alarm rate
# - Choosing by robustness is useful only for strong shifts; retraining on alarms
#   keeps the accuracy only for ARIMA, with about 85% fewer retrains
#
# The limitations are in `report/report.md`.
