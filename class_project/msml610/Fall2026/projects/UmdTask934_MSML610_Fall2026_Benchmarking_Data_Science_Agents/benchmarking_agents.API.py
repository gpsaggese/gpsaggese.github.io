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
# # Benchmark Leaderboards API Overview
#
# This notebook demonstrates the local API for combining SWE-bench, GAIA,
# MLE-bench and DSBench results. It uses small offline fixtures for the
# loaders and the committed snapshots to build the complete scores table.

# %% [markdown]
# ## Imports and paths

# %%
import logging
import os

import pandas as pd

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hnotebook as hnotebook

import benchmarking_agents_utils as bagutil

_LOG = logging.getLogger(__name__)
hdbg.init_logger(verbosity=logging.INFO)
hnotebook.config_notebook()

try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

project_dir = os.getcwd()
fixture_dir = os.path.join(project_dir, "test", "outcomes")

# %% [markdown]
# ## Unified score schema
#
# Scores use a long-format table: each row represents a submission and one
# difficulty level. Both loaders return these columns in the same order.

# %%
schema_descriptions = [
    "Benchmark identifier.",
    "Published benchmark split or leaderboard.",
    "Submitted agent or system.",
    "Model name as published by the source.",
    "Normalized model identifier.",
    "Type of task the benchmark measures.",
    "Score metric.",
    "Difficulty level for the score.",
    "Score as a fraction from zero to one.",
    "Submission cost in US dollars, when available.",
    "Date associated with the leaderboard result.",
    "URL identifying the data source.",
    "Date the source snapshot was retrieved.",
]
schema = pd.DataFrame(
    {"column": bagutil.SCHEMA_COLUMNS, "description": schema_descriptions}
)
display(schema)

# %% [markdown]
# ## Normalize model names
#
# Normalized names are lowercase identifiers that make exact name matching
# easier across benchmarks. A later project milestone adds curated aliases.

# %%
model_names = ["Claude 3.7 Sonnet", "  "]
normalized_names = [
    bagutil.normalize_model_name(name) for name in model_names
]
display(
    pd.DataFrame(
        {"model_raw": model_names, "model": normalized_names}
    )
)

# %% [markdown]
# ## Load SWE-bench results
#
# The loader reads local JSON, converts the published resolved percentage to
# a fraction, and validates the resulting unified table.

# %%
swe_bench_file = os.path.join(
    fixture_dir,
    "Test_load_swe_bench.test1",
    "input",
    "leaderboards.json",
)
swe_bench_url = "https://example.com/leaderboards.json"
retrieved = "2026-11-20"
swe_bench_scores = bagutil.load_swe_bench(
    swe_bench_file,
    source_url=swe_bench_url,
    retrieved=retrieved,
)
display(
    swe_bench_scores[
        ["split", "agent", "model_raw", "model", "score", "cost_usd"]
    ]
)

# %% [markdown]
# ## Load GAIA results
#
# GAIA publishes a score for the full benchmark and for three levels. Its
# scores are already fractions, so the loader preserves their values.

# %%
gaia_file = os.path.join(
    fixture_dir,
    "Test_load_gaia.test1",
    "input",
    "gaia_results.json",
)
gaia_url = (
    "https://huggingface.co/datasets/gaia-benchmark/results_public"
)
gaia_scores = bagutil.load_gaia(
    gaia_file,
    source_url=gaia_url,
    retrieved=retrieved,
)
display(
    gaia_scores[
        ["split", "agent", "model_raw", "model", "difficulty", "score"]
    ]
)

# %% [markdown]
# ## Load MLE-bench results
#
# MLE-bench publishes its leaderboard as a markdown table in its README. The
# loader reads only the main table, removes links, footnotes and the `±`
# error bars, and returns one row per agent and difficulty
# (`low`, `medium`, `high`, `all`). The score is the share of the 75 Kaggle
# competitions where the agent earned any medal.

# %%
mle_bench_file = os.path.join(
    fixture_dir, "Test_load_mle_bench.test1", "input", "README.md"
)
mle_bench_scores = bagutil.load_mle_bench(
    mle_bench_file,
    source_url="https://example.com/README.md",
    retrieved=retrieved,
)
display(
    mle_bench_scores.loc[
        mle_bench_scores["difficulty"] == "all",
        ["agent", "model_raw", "model", "score", "date"],
    ]
)

# %% [markdown]
# ## Load DSBench results
#
# DSBench reports its results only in its paper, so the rows were typed in
# from Tables 4 and 6 of arXiv 2409.07703v3 into `data/manual/dsbench.csv`.
# `data/manual/sources.json` records the paper version and the typing date.
# Data analysis uses task-level accuracy; data modeling uses the Relative
# Performance Gap (RPG).

# %%
manual_dir = os.path.join(project_dir, "data", "manual")
sources = hio.from_json(os.path.join(manual_dir, bagutil.MANUAL_SOURCES_FILE))
dsbench_source = sources[bagutil.DSBENCH_FILE]
dsbench_scores = bagutil.load_dsbench(
    os.path.join(manual_dir, bagutil.DSBENCH_FILE),
    source_url=dsbench_source["url"],
    date=dsbench_source["date"],
    retrieved=dsbench_source["retrieved"],
)
display(
    dsbench_scores.groupby(["split", "metric"]).size().rename("rows").to_frame()
)
display(dsbench_scores[["split", "agent", "model_raw", "score"]].head())

# %% [markdown]
# ## Map model aliases
#
# Leaderboards spell the same model differently, e.g., `claude-sonnet-4` and
# `claude-4-sonnet`. `data/model_aliases.csv` maps each spelling to one
# canonical name. An alias can apply to every benchmark or to one: DSBench's
# "Claude" is Claude 3.5 Sonnet (paper Appendix A), while a bare GAIA
# "claude" can be any version, so it stays as it is.

# %%
aliases_file = os.path.join(project_dir, "data", bagutil.ALIASES_FILE)
aliases = bagutil.load_model_aliases(aliases_file)
examples = pd.DataFrame(
    {
        "benchmark": ["gaia", "mle_bench", "dsbench", "gaia"],
        "model": [
            "claude-sonnet-4",
            "gemini-3-pro-preview",
            "claude",
            "claude",
        ],
    }
)
examples["canonical"] = bagutil.apply_model_aliases(examples, aliases)["model"]
display(examples)

# %% [markdown]
# ## Benchmark taxonomy
#
# `data/taxonomy.csv` classifies each benchmark by task style, metric and the
# tools an agent needs. `in_table` says whether its results are in the scores
# table; the others come from the repo's survey of data science benchmarks.

# %%
taxonomy = bagutil.load_taxonomy(
    os.path.join(project_dir, "data", bagutil.TAXONOMY_FILE)
)
display(taxonomy[["benchmark", "task_style", "metric", "tools", "in_table"]])

# %% [markdown]
# ## Validate score data
#
# A percentage that was not converted to a fraction violates the score range.
# Catch the expected assertion to show how validation reports invalid data.

# %%
invalid_scores = swe_bench_scores.head(1).copy()
invalid_scores.loc[invalid_scores.index[0], "score"] = 72.7
try:
    bagutil.validate_scores(invalid_scores)
except AssertionError as error:
    print(f"Expected validation error: {error}")
else:
    raise AssertionError("Expected the percent-scale score to be rejected.")

# %% [markdown]
# ## Build the committed scores table
#
# `build_scores_table` verifies each raw snapshot against its SHA-256 entry in
# `provenance.json`, loads the 3 downloaded benchmarks and the hand-typed
# DSBench rows, applies the model aliases, removes exact duplicates, sorts the
# rows, and validates the combined table. It reads local files only.

# %%
raw_dir = os.path.join(project_dir, "data", "raw")
scores = bagutil.build_scores_table(
    raw_dir, manual_dir=manual_dir, aliases_file=aliases_file
)
display(pd.DataFrame({"rows": [len(scores)], "columns": [len(scores.columns)]}))
display(
    scores.groupby(["benchmark", "split"], sort=True)
    .size()
    .rename("rows")
    .reset_index()
)
display(scores.head())

# %% [markdown]
# ## Select one score per model and benchmark
#
# `get_model_scores()` selects one split per benchmark, keeps overall rows,
# and aggregates submissions from the same model. The default maximum shows
# each model's best submitted system; the median is a sensitivity check.

# %%
comparison_splits = {
    "swe_bench": "verified",
    "gaia": "test",
    "mle_bench": "main",
    "dsbench": "data_analysis",
}
model_scores = bagutil.get_model_scores(
    scores, splits=comparison_splits, agg="max"
)
median_model_scores = bagutil.get_model_scores(
    scores, splits=comparison_splits, agg="median"
)
models_on_multiple_benchmarks = model_scores.notna().sum(axis=1) >= 2
display(model_scores.loc[models_on_multiple_benchmarks].head())

# %% [markdown]
# ## Compute pairwise rank correlations
#
# `compute_rank_correlations()` compares only models scored on both
# benchmarks. It reports the shared-model count and a model-resampled
# bootstrap 95% interval; pairs with fewer than five models are not estimated.

# %%
rank_correlations = bagutil.compute_rank_correlations(
    model_scores, min_n=5, n_boot=1000, seed=0
)
display(rank_correlations)

# %% [markdown]
# ## Check difficulty-level stability
#
# `compute_level_stability()` compares rankings between difficulty levels
# within one benchmark and split. It reduces multiple submissions per model
# and level to their maximum score.

# %%
level_stability = pd.concat(
    [
        bagutil.compute_level_stability(
            scores, benchmark="gaia", split="validation",
            levels=["level1", "level2", "level3"],
        ),
        bagutil.compute_level_stability(
            scores, benchmark="gaia", split="test",
            levels=["level1", "level2", "level3"],
        ),
        bagutil.compute_level_stability(
            scores, benchmark="mle_bench", split="main",
            levels=["low", "medium", "high"],
        ),
    ],
    ignore_index=True,
)
display(level_stability)

# %% [markdown]
# ## Plot the correlation heatmap
#
# `plot_correlation_heatmap()` annotates each pair with Spearman's rho and
# its sample size. An `NA` cell is below the minimum sample-size threshold.

# %%
ax = bagutil.plot_correlation_heatmap(rank_correlations)
display(ax.figure)

# %% [markdown]
# ## Plot a pair of benchmark scores
#
# `plot_capability_scatter()` labels each model shared by the selected
# benchmarks. The axes retain their original score scales; compare ranks,
# not the raw values across different metrics.

# %%
ax = bagutil.plot_capability_scatter(
    model_scores, x="swe_bench", y="gaia"
)
display(ax.figure)

# %% [markdown]
# ## Plot rank percentiles across benchmarks
#
# `plot_capability_radar()` puts each benchmark on a within-benchmark rank
# percentile scale. Missing scores remain gaps and are not treated as zero.

# %%
radar_coverage = model_scores.notna().sum(axis=1)
radar_models = radar_coverage.loc[radar_coverage >= 3].head(4).index.tolist()
ax = bagutil.plot_capability_radar(model_scores, models=radar_models)
display(ax.figure)
