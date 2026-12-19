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
# # Published benchmark results: a first look
#
# - Explore the committed SWE-bench, GAIA, MLE-bench and DSBench results
#   offline
# - The walkthrough:
#   - Check the table and its sources
#   - Inspect scores within each benchmark and the best SWE-bench score over time
#   - Compare model rankings and difficulty-level stability across benchmarks
# - Scores are fractions between 0 and 1
#   - SWE-bench measures resolved coding tasks
#   - GAIA measures accuracy on reasoning questions
#   - MLE-bench measures the share of Kaggle competitions with a medal
#   - DSBench measures data analysis accuracy and data modeling quality
#   - The metrics describe different tasks and are not interchangeable

# %%
# %load_ext autoreload
# %autoreload 2

import json
import logging

import matplotlib.pyplot as plt
import pandas as pd

# %%
import helpers.hnotebook as hnotebook

import benchmarking_agents_utils as bagutil

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
bagutil.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # Part 1: Explore the saved leaderboard table
#
# ## Cell 1.1: Load the table and check its provenance
#
# - Run from the project directory so the relative data path resolves
# - Gzip compression is detected automatically by `pandas`
# - Preserve empty published model names when reading the CSV
# - Each row describes one submission at one difficulty
#   - The same GAIA submission can contribute up to four rows
#   - `date` is the submission date; `retrieved` is the download date

# %%
# Read the saved table; no download or API credentials are needed.
scores = pd.read_csv(
    "data/scores.csv.gz",
    keep_default_na=False,
    na_values={"cost_usd": [""]},
)
bagutil.validate_scores(scores)
print("table_shape=", scores.shape)
display(scores.head())

# %%
# Show the source URLs and retrieval dates stored on the actual table rows.
provenance = scores[["benchmark", "source_url", "retrieved"]]
display(provenance.drop_duplicates().reset_index(drop=True))

# %% [markdown]
# ## Cell 1.2: Count rows by benchmark and split
#
# - Count long-format rows separately from overall submission rows
# - GAIA difficulty rows explain why its row count exceeds its submissions
# - Counts reflect the saved snapshot after exact duplicate removal

# %%
# Count every score row in the long-format table.
row_counts = scores.groupby(["benchmark", "split"]).size()
display(row_counts.rename("score_rows").to_frame())

# %%
# Count overall-score submissions without also counting their difficulty rows.
overall = scores.loc[scores["difficulty"] == "all"]
submission_counts = overall.groupby(["benchmark", "split"]).size()
display(submission_counts.rename("overall_submissions").to_frame())

# %% [markdown]
# ## Cell 1.3: Inspect the top 10 SWE-bench Verified submissions
#
# - Rank submissions by their fraction of resolved tasks
# - Show both the agent and the published base model
# - A model can appear more than once under different submitted systems
# - A missing cost means that the leaderboard did not report it

# %%
# Select a single benchmark and split before ranking its submissions.
verified = overall.loc[
    (overall["benchmark"] == "swe_bench")
    & (overall["split"] == "verified")
]
top_verified = verified.nlargest(10, "score")
display(top_verified[["agent", "model_raw", "score", "cost_usd", "date"]])

# %% [markdown]
# ## Cell 1.4: Compare GAIA test scores across difficulties
#
# - Compute the mean published submission score for each difficulty
# - Include the number of contributing submissions beside each mean
# - Missing level scores were skipped by the loader
#   - Difficulty groups can therefore have different sample sizes
# - These are submission averages, not a question-weighted benchmark score
# - An unknown model family still represents a valid published submission

# %%
# Summarize test submissions separately for each GAIA difficulty.
gaia_test = scores.loc[
    (scores["benchmark"] == "gaia") & (scores["split"] == "test")
]
gaia_summary = gaia_test.groupby("difficulty").agg(
    mean_score=("score", "mean"),
    n_submissions=("score", "size"),
)
display(gaia_summary.reindex(["all", "level1", "level2", "level3"]))

# %% [markdown]
# ## Cell 1.5: Follow the best SWE-bench Verified score over time
#
# **Goal**
#
# - See how the best recorded overall score changes by submission date
#
# **Description**
#
# - Input: the saved table filtered to SWE-bench Verified overall scores
# - Panel: cumulative best score, on a fixed 0 to 1 scale
# - The line stays flat when a later submission has a lower score

# %%
# Draw the curve using the tested utility rather than inline plotting logic.
ax = bagutil.plot_best_score_over_time(
    scores, benchmark="swe_bench", split="verified"
)
plt.show()

# %% [markdown]
# **Interpretation**
#
# - Read upward steps as improvements among the recorded submissions
# - Flat sections mean no improvement among those submissions
#   - They do not establish that research progress stopped
# - The history is reconstructed from dates in one saved leaderboard snapshot
#   - It is not a collection of daily historical leaderboard snapshots
#
# **Implementation** `plot_best_score_over_time()`
#
# - Selects the requested benchmark and split at overall difficulty
# - Takes the maximum score on each submission date
# - Sorts dates and plots their cumulative maximum

# %% [markdown]
# ## Cell 1.6: Inspect the top 10 MLE-bench submissions
#
# - Rank agents by the share of the 75 competitions where they won a medal
# - The `low`, `medium` and `high` rows split the same runs by competition
#   complexity; `all` is the headline score
# - `unknown` marks ensembles or undisclosed models

# %%
# Select the overall MLE-bench rows before ranking.
mle_bench = overall.loc[overall["benchmark"] == "mle_bench"]
top_mle_bench = mle_bench.nlargest(10, "score")
display(top_mle_bench[["agent", "model_raw", "model", "score", "date"]])

# %% [markdown]
# ## Cell 1.7: Find the models scored on two or more benchmarks
#
# - The `model` column holds one canonical name per model, from
#   `data/model_aliases.csv`; `model_raw` keeps the published name
# - These counts summarize overall coverage across each benchmark's available
#   splits; selected-split sample sizes for the correlation are shown in Part 2
# - Small selected-split overlap limits precision and can leave pairs unestimated

# %%
# Count, for each model, the benchmarks with an overall score.
coverage = bagutil.get_model_coverage(scores)
multi = coverage.loc[coverage["n_benchmarks"] >= 2]
print("models_on_2_or_more_benchmarks=", len(multi))
display(multi.head(15))

# %%
# Count the shared models of each pair of benchmarks.
pairs = [
    (a, b)
    for i, a in enumerate(bagutil.BENCHMARKS)
    for b in bagutil.BENCHMARKS[i + 1 :]
]
shared = pd.DataFrame(
    [(a, b, int((coverage[a] & coverage[b]).sum())) for a, b in pairs],
    columns=["benchmark_a", "benchmark_b", "shared_models"],
)
display(shared.sort_values("shared_models", ascending=False))

# %% [markdown]
# ## Cell 1.8: Compare the benchmarks by task and tools
#
# - `data/taxonomy.csv` classifies the 4 loaded benchmarks and 5 more from
#   the repo's survey of data science benchmarks
# - The heatmap shows which tools an agent needs for each benchmark
# - Task style and tools are our classification, from each benchmark's paper

# %%
# Load the taxonomy and show its main columns.
taxonomy = bagutil.load_taxonomy("data/taxonomy.csv")
display(taxonomy[["benchmark", "task_style", "metric", "n_tasks", "in_table"]])

# %%
# Draw the benchmark x tool grid with the tested utility.
ax = bagutil.plot_taxonomy_heatmap(taxonomy)
plt.show()

# %% [markdown]
# # Part 2: Do benchmarks agree?
#
# Compare model rankings using one overall score per benchmark. The chosen
# splits are SWE-bench Verified, GAIA test, MLE-bench main, and DSBench data
# analysis. Metrics differ, so the analysis compares ranks rather than raw
# scores. Each model's maximum submitted score is the primary result; the
# median is a sensitivity check.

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
comparison_coverage = model_scores.notna().sum(axis=1).sort_values(
    ascending=False
)
print("models_on_two_or_more_selected_splits=",
      int((comparison_coverage >= 2).sum()))
multi_benchmark_models = comparison_coverage.loc[
    comparison_coverage >= 2
].index
display(model_scores.loc[multi_benchmark_models].head(10))

# %% [markdown]
# ## Cell 2.1: Compare benchmark rankings
#
# - Each coefficient uses only models with scores on both benchmarks
# - Bootstrap intervals resample models with replacement and use a fixed seed
# - Pairs with fewer than five shared models are shown as `NA`
# - SWE-bench measures resolved coding tasks, GAIA accuracy, MLE-bench medal
#   rates, and DSBench analysis accuracy; the different metrics are not
#   directly comparable
# - The best agent per model is the primary summary; the median is shown as a
#   sensitivity check
#
# **Interpretation**
#
# - Positive rho means models with higher ranks on one benchmark tend to rank
#   higher on the other; negative rho means the ordering tends to reverse
# - The `n` beside every cell is the number of shared models, not submissions
# - Small samples give wide intervals; the DSBench pairs below the threshold
#   are deliberately not estimated
# - GAIA and MLE-bench have only 5 shared models; rho flips from 0.70 (max)
#   to -0.30 (median), and the max 95% interval spans [-1, 1], so treat this
#   result as unstable
# - These associations are not causal: model versions, evaluation dates,
#   scaffolds and tools differ across leaderboards

# %%
max_correlations = bagutil.compute_rank_correlations(
    model_scores, min_n=5, n_boot=1000, seed=0
)
median_correlations = bagutil.compute_rank_correlations(
    median_model_scores, min_n=5, n_boot=1000, seed=0
)
rank_sensitivity = max_correlations.merge(
    median_correlations[["benchmark_a", "benchmark_b", "spearman"]],
    on=["benchmark_a", "benchmark_b"],
    suffixes=("_max", "_median"),
)
display(rank_sensitivity)

# %%
ax = bagutil.plot_correlation_heatmap(max_correlations)
plt.show()

# %% [markdown]
# ## Cell 2.2: See where models are strong or weak
#
# - Each point is one shared model; labels preserve the canonical alias
# - The x and y values use different benchmark metrics, so use the plot to
#   inspect rank patterns, not to compare the numeric score scales

# %%
ax = bagutil.plot_capability_scatter(
    model_scores, x="swe_bench", y="gaia"
)
plt.show()

# %%
ax = bagutil.plot_capability_scatter(
    model_scores, x="swe_bench", y="mle_bench"
)
plt.show()

# %% [markdown]
# ## Cell 2.3: Compare within-benchmark rank percentiles
#
# - Each spoke ranks models only against other submissions in that benchmark
# - A larger percentile means a stronger relative score
# - Gaps mean a model has no selected result for that benchmark; they are not
#   zero scores

# %%
radar_models = comparison_coverage.loc[comparison_coverage >= 3].head(4)
radar_models = radar_models.index.tolist()
print("models_on_three_or_more_selected_splits=", radar_models)
ax = bagutil.plot_capability_radar(model_scores, models=radar_models)
plt.show()

# %% [markdown]
# ## Cell 2.4: Check ranking stability across difficulty
#
# Compare GAIA's level rankings on validation and test, and MLE-bench's low,
# medium and high competition rankings. Each model contributes its maximum
# score per level. Small shared-model counts make these estimates uncertain.
# The GAIA test n=371 includes opaque numeric labels such as 000, 1 and 11,
# so interpret that stability estimate cautiously.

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
# **Limitations**
#
# - Metric, model-version, date, scaffold and tool differences remain even
#   after canonicalizing model names
# - The overlap is small and the uncertainty intervals can be wide
# - The maximum-over-agents result favors a model's strongest reported system;
#   the median is only a sensitivity analysis
# - Correlation describes association, not causation or a universal ranking
# - Use the API notebook for the schema, loader and alias walkthrough


# %% [markdown]
# # Part 3: Can a published result be reproduced?
#
# - This is an **adapted audit**, not an exact replication
# - Groq `openai/gpt-oss-120b` and smolagents `CodeAgent` change the model,
#   framework, prompts, tools, and execution limits relative to the 2024 target
# - Read saved results only: this notebook makes no model calls or downloads
# - Pilot results stay separate and are excluded from every calculation below

# %%
# Read permitted results, the frozen sample, and non-sensitive accounting.
audit_results = pd.read_csv("data/audit/gaia_audit.csv", keep_default_na=False)
audit_summary = bagutil.summarize_audit_results("data/audit/gaia_audit.csv")
audit_sample = pd.read_csv("data/audit/sample.csv", keep_default_na=False)
with open("data/audit/audit_state.json") as stream:
    audit_state = json.load(stream)
with open("data/audit/published_references.json") as stream:
    published_references = pd.DataFrame(json.load(stream)["rows"])
assert len(audit_summary) <= 1, "Expected one frozen audit setup"
print("Completed selected questions:", len(audit_results), "/", 20)
display(audit_summary)
display(audit_results)

# %% [markdown]
# ## Cell 3.1: Audit the sampling and operational failures
#
# - All 53 validation level-1 IDs were considered before scoring
# - All 11 attachment questions were excluded because attachment tools are absent
# - Seed 42 selected 20 of the remaining 42; the other 22 are unselected
# - Selected failures remain in the denominator; no question is replaced
# - Token totals include full reservation estimates for known rejected requests
#   and any partial attempts before a clean resume
# - Dashboard-derived quota credits were invalidated and never release budget

# %%
# Show selection and execution failures without private question text.
display(audit_sample.groupby(["selected", "exclusion_reason"]).size()
        .rename("question_count").reset_index())
display(audit_sample.loc[audit_sample["exclusion_reason"] != ""])
print("Estimated generation rejections:",
      len(audit_state.get("estimated_requests", [])))
print("Retained unknown requests:",
      len(audit_state.get("retained_unknown_requests", [])))
print("Run status:", audit_state.get("run_status", {}).get("status", "unknown"))
print("Questions with recorded generation rejections:",
      len({row["task_id"] for row in audit_state.get("estimated_requests", [])}))
failure_reasons = pd.Series(audit_state.get("failure_reasons", {}), dtype=str)
display(failure_reasons.rename("failure_reason")
        .rename_axis("task_id").to_frame())

# %% [markdown]
# ## Cell 3.2: Compare accuracy with uncertainty
#
# - The original reference is 16/53, or 30.19%, over all level-1 validation tasks
# - Wilson intervals describe binomial sampling uncertainty for the stated counts
#   - They do not correct selection bias or differences in tools and models
# - Related smolagents open-model runs provide context
#   - They are not matched baselines
#   - Their aggregate source does not provide a denominator or exact task IDs
#   - Display their published points without confidence intervals
# - The source dataset configuration name is not a verified evaluation date

# %%
# Select the original published row from the committed leaderboard snapshot.
original_reference = scores.loc[
    (scores["benchmark"] == "gaia") & (scores["split"] == "validation")
    & (scores["difficulty"] == "level1")
    & (scores["agent"] == "HuggingFace Agents + Llama3-70B")
]
assert len(original_reference) == 1
assert abs(original_reference["score"].item() - 16 / 53) < 1e-12
display(original_reference[
    ["agent", "score", "date", "source_url", "retrieved"]
])
display(published_references)

# %%
# Plot completed final results only; an unfinished run is labelled explicitly.
if audit_summary.empty:
    print("No scored final results yet; audit accuracy is unavailable.")
else:
    audit = audit_summary.iloc[0]
    original_interval = bagutil.wilson_interval(16, 53)
    comparison = pd.DataFrame({
        "label": ["2024 Llama-3-70B reference (16/53)",
                  f"Adapted gpt-oss-120b audit ({int(audit.n_correct)}/"
                  f"{int(audit.n_questions)}; target 20)",
                  "Related smolagents Qwen3-32B (n not reported)",
                  "Related smolagents Llama-4-Scout (n not reported)"],
        "accuracy": [16 / 53, audit.accuracy,
                     published_references.loc[
                         published_references.model_id == "Qwen/Qwen3-32B",
                         "acc"].item(),
                     published_references.loc[
                         published_references.model_id.str.contains("Scout"),
                         "acc"].item()],
        "ci_low": [original_interval[0], audit.ci_low,
                   float("nan"), float("nan")],
        "ci_high": [original_interval[1], audit.ci_high,
                    float("nan"), float("nan")],
    })
    display(comparison)
    ax = bagutil.plot_audit_comparison(comparison)
    plt.show()
    print("Audit accuracy minus original published score (percentage points):",
          round(100 * (audit.accuracy - 16 / 53), 2))
    print("Published point inside audit Wilson interval:",
          bool(audit.ci_low <= 16 / 53 <= audit.ci_high))
    print("Final sample complete:", int(audit.n_questions) == 20)

# %% [markdown]
# ## Interpretation and limits
#
# - Final adapted-audit result: 2/20, or 10.00%, with 95% Wilson interval
#   2.79% to 30.10%; the original published point is 30.19%
#   - The descriptive gap is -20.19 percentage points
#   - The published point lies only about 0.08 percentage points above our bound
#   - The original reference interval, 19.52% to 43.54%, overlaps our interval
#   - These different setups and populations do not support a matched test
# - A gap measures end-to-end performance under this recorded adapted setup
#   - It cannot establish reproducibility of the original submission
#   - Model, framework, prompt, tools, and dataset revision differ simultaneously
# - The 20-question sample omits attachments and is not the full 53-question set
#   - Sampling uncertainty is large, and omitted attachments may bias accuracy
#   - Interval overlap does not demonstrate equivalence or successful replication
# - Context limits and provider rejections can reduce success
#   - The state records these failures; their causal impact cannot be isolated
#   - Both unsuccessful pilots remain documented rather than hidden or pooled
# - Protocol development used some of the same selected IDs
#   - This is not an independent held-out evaluation; adaptation bias is possible
# - Consult `data/audit/README.md` for limits, dates, provenance, and rerun steps
# - Free-tier feasibility remains subject to the course clarification with Dev
