"""
Helper functions for the Benchmarking Data Science Agents project.

Used by the 2 notebooks and by `fetch_leaderboards.py`:
- The unified scores table: its columns and the checks every row must pass
- Model name normalization
- Loaders that turn each leaderboard snapshot into rows of the table
- Building the table from the snapshots
- Downloading the leaderboard snapshots and recording where they came from

Import as:

import benchmarking_agents_utils as bagutil
"""

import datetime
import gzip
import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.axes as maxes
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hnotebook as hnotebo

_LOG = logging.getLogger(__name__)


# #############################################################################
# Schema
# #############################################################################


# Columns of the unified scores table, in order. The table is in long format:
# one row per (submission, difficulty).
SCHEMA_COLUMNS: List[str] = [
    "benchmark",
    "split",
    "agent",
    "model_raw",
    "model",
    "task_type",
    "metric",
    "difficulty",
    "score",
    "cost_usd",
    "date",
    "source_url",
    "retrieved",
]

# Benchmarks that the table can hold (PR 2 extends this set).
BENCHMARKS: List[str] = ["swe_bench", "gaia", "mle_bench", "dsbench"]

_BENCHMARK_LABELS: Dict[str, str] = {
    "swe_bench": "SWE-bench",
    "gaia": "GAIA",
    "mle_bench": "MLE-bench",
    "dsbench": "DSBench",
}

# Format of the `date` and `retrieved` columns.
_DATE_FORMAT = "%Y-%m-%d"


def _dassert_dates(df: pd.DataFrame, col: str) -> None:
    """
    Check that every value of a column is an ISO `YYYY-MM-DD` date.

    :param df: scores table
    :param col: name of the column to check
    """
    dates = pd.to_datetime(df[col], format=_DATE_FORMAT, errors="coerce")
    bad = df.loc[dates.isna(), col].tolist()
    hdbg.dassert(
        not bad,
        "Column '%s' has values that are not %s dates: %s",
        col,
        _DATE_FORMAT,
        bad[:5],
    )


def validate_scores(df: pd.DataFrame) -> None:
    """
    Check that a scores table follows the schema, and raise otherwise.

    The checks are:
    - the columns are `SCHEMA_COLUMNS`, in order
    - `benchmark` is one of `BENCHMARKS`
    - `score` is a fraction in [0, 1], with no NaN
    - `date` and `retrieved` are `YYYY-MM-DD` dates
    - `source_url` is never empty

    :param df: scores table
    """
    hdbg.dassert_isinstance(df, pd.DataFrame)
    hdbg.dassert_eq(list(df.columns), SCHEMA_COLUMNS)
    hdbg.dassert_is_subset(set(df["benchmark"]), set(BENCHMARKS))
    # A score above 1 is usually a percent that was not divided by 100.
    score = pd.to_numeric(df["score"], errors="coerce")
    bad = df.loc[score.isna() | (score < 0) | (score > 1), "score"].tolist()
    hdbg.dassert(
        not bad,
        "Column 'score' must be a fraction in [0, 1] with no NaN, got: %s",
        bad[:5],
    )
    _dassert_dates(df, "date")
    _dassert_dates(df, "retrieved")
    source_url = df["source_url"].fillna("").astype(str).str.strip()
    n_empty = int((source_url == "").sum())
    hdbg.dassert_eq(
        n_empty, 0, "Column 'source_url' has %s empty values", n_empty
    )


# #############################################################################
# Model names
# #############################################################################


def normalize_model_name(name: str) -> str:
    """
    Turn a model name into a lowercase id that can be matched across
    benchmarks.

    E.g., "Claude 3.7 Sonnet" becomes "claude-3.7-sonnet". A blank name
    becomes "unknown". A curated alias map is added on top of this in PR 2.

    :param name: model name as published on a leaderboard
    :return: normalized model name
    """
    hdbg.dassert_isinstance(name, str)
    normalized = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")
    if not normalized:
        normalized = "unknown"
    return normalized


# #############################################################################
# Model aliases
# #############################################################################


# Curated map from normalized to canonical model names.
ALIASES_FILE = "model_aliases.csv"
# Scope of an alias that applies to every benchmark.
_ALL_BENCHMARKS = "all"


def load_model_aliases(file_name: str) -> Dict[Tuple[str, str], str]:
    """
    Load the curated map from normalized to canonical model names.

    The CSV has columns `benchmark,model,canonical,note`. `benchmark` is
    `all` or one id of `BENCHMARKS`: a scoped alias handles a name that is
    ambiguous elsewhere (e.g., DSBench's "Claude" is Claude 3.5 Sonnet, while
    a GAIA "claude" can be any version). The file is rejected if a key
    repeats, a canonical name is empty, or an alias leads to another alias.

    :param file_name: path to the aliases CSV
    :return: canonical name keyed by `(benchmark, model)`
    """
    raw = pd.read_csv(file_name, dtype=str, keep_default_na=False)
    hdbg.dassert_eq(
        list(raw.columns), ["benchmark", "model", "canonical", "note"]
    )
    hdbg.dassert_is_subset(
        set(raw["benchmark"]), set(BENCHMARKS) | {_ALL_BENCHMARKS}
    )
    keys = list(zip(raw["benchmark"], raw["model"]))
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    hdbg.dassert(not duplicates, "Duplicate aliases: %s", duplicates)
    empty = raw.loc[raw["canonical"].str.strip() == "", "model"].tolist()
    hdbg.dassert(not empty, "Aliases with an empty canonical name: %s", empty)
    aliases = dict(zip(keys, raw["canonical"]))
    # A canonical name must not be renamed again in a scope it applies to:
    # aliases are applied once, so a chain would stop halfway.
    models_by_scope = {}
    for benchmark, model in keys:
        models_by_scope.setdefault(benchmark, set()).add(model)
    for (benchmark, model), canonical in aliases.items():
        if benchmark == _ALL_BENCHMARKS:
            scopes = list(models_by_scope)
        else:
            scopes = [benchmark, _ALL_BENCHMARKS]
        chained = [
            scope
            for scope in scopes
            if canonical in models_by_scope.get(scope, set())
        ]
        hdbg.dassert(
            not chained,
            "Alias '%s' -> '%s' leads to another alias in %s",
            model,
            canonical,
            chained,
        )
    return aliases


def apply_model_aliases(
    df: pd.DataFrame, aliases: Dict[Tuple[str, str], str]
) -> pd.DataFrame:
    """
    Replace `model` with its canonical name where an alias matches.

    A benchmark-scoped alias wins over an `all` alias. `model_raw` keeps the
    published name, and the input is not modified.

    :param df: scores table
    :param aliases: map returned by `load_model_aliases()`
    :return: copy of the table with canonical names in `model`
    """
    df = df.copy()
    pairs = zip(df["benchmark"], df["model"])
    df["model"] = [
        aliases.get(
            (benchmark, model), aliases.get((_ALL_BENCHMARKS, model), model)
        )
        for benchmark, model in pairs
    ]
    return df


def get_model_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Report on which benchmarks each model has an overall score.

    Only `difficulty == "all"` rows count, and `unknown` is left out. This is
    the sample available to a cross-benchmark comparison.

    :param df: scores table
    :return: one row per model, one bool column per benchmark of
        `BENCHMARKS`, plus `n_benchmarks`; sorted by `n_benchmarks`
        (descending), then by model
    """
    overall = df.loc[(df["difficulty"] == "all") & (df["model"] != "unknown")]
    coverage = (
        pd.crosstab(overall["model"], overall["benchmark"])
        .reindex(columns=BENCHMARKS, fill_value=0)
        .gt(0)
    )
    coverage["n_benchmarks"] = coverage[BENCHMARKS].sum(axis=1)
    coverage = coverage.reset_index().sort_values(
        ["n_benchmarks", "model"], ascending=[False, True]
    )
    coverage = coverage.set_index("model")
    coverage.columns.name = None
    return coverage


# #############################################################################
# Correlation
# #############################################################################


def get_model_scores(
    df: pd.DataFrame, *, splits: Dict[str, str], agg: str = "max"
) -> pd.DataFrame:
    """
    Return one overall score per model and selected benchmark.

    Only `difficulty="all"` rows are used. Multiple submissions for one model
    and benchmark are combined with `agg`; models with no score on a benchmark
    remain NaN. Rows for `unknown` models are excluded.

    :param df: unified scores table
    :param splits: benchmark-to-split selection
    :param agg: `max` or `median` across agents and submissions
    :return: model-indexed scores with one column per selected benchmark
    """
    validate_scores(df)
    hdbg.dassert_isinstance(splits, dict)
    hdbg.dassert_lt(0, len(splits), "At least one benchmark split is required")
    hdbg.dassert(
        all(benchmark in BENCHMARKS for benchmark in splits),
        "Unknown benchmark in splits: %s",
        splits,
    )
    hdbg.dassert(
        all(isinstance(split, str) and split for split in splits.values()),
        "Each split must be a non-empty string: %s",
        splits,
    )
    hdbg.dassert_in(agg, ["max", "median"], "Unsupported aggregation: %s", agg)
    selected = df.loc[df["benchmark"].isin(splits)].copy()
    selected = selected.loc[
        selected["split"].eq(selected["benchmark"].map(splits))
        & selected["difficulty"].eq("all")
        & selected["model"].ne("unknown")
    ]
    model_scores = (
        selected.groupby(["model", "benchmark"])["score"]
        .agg(agg)
        .unstack("benchmark")
        .reindex(columns=list(splits))
    )
    model_scores.index.name = "model"
    model_scores.columns.name = None
    return model_scores


def _spearman_correlation(x: pd.Series, y: pd.Series) -> float:
    """
    Compute Spearman correlation using pandas only.

    :param x: first score vector
    :param y: second score vector
    :return: Spearman's rho, or NaN when it is undefined
    """
    paired = pd.DataFrame({"x": x, "y": y})
    return float(paired.corr(method="spearman").loc["x", "y"])


def compute_rank_correlations(
    scores: pd.DataFrame,
    *,
    min_n: int = 5,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Compute pairwise Spearman correlations and bootstrap confidence intervals.

    Models are the resampling units. A pair with fewer than `min_n` shared
    models keeps its sample size and has NaN correlation and interval bounds.

    :param scores: model-indexed score matrix
    :param min_n: minimum number of shared models required
    :param n_boot: number of bootstrap resamples
    :param seed: random seed for reproducible resampling
    :return: pairwise benchmark correlations with sample sizes and 95% CIs
    """
    hdbg.dassert_isinstance(scores, pd.DataFrame)
    hdbg.dassert_lte(2, len(scores.columns), "At least two benchmarks are needed")
    hdbg.dassert(scores.index.is_unique, "Scores must have one row per model")
    hdbg.dassert_lte(2, min_n, "min_n must be at least 2")
    hdbg.dassert_lte(1, n_boot, "n_boot must be positive")
    hdbg.dassert_lte(0, seed, "seed must be non-negative")
    rows = []
    rng = np.random.default_rng(seed)
    benchmarks = list(scores.columns)
    for i, benchmark_a in enumerate(benchmarks):
        for benchmark_b in benchmarks[i + 1 :]:
            pair = scores[[benchmark_a, benchmark_b]].apply(
                pd.to_numeric, errors="raise"
            ).dropna()
            n = len(pair)
            rho = float("nan")
            ci_low = float("nan")
            ci_high = float("nan")
            if n >= min_n:
                rho = _spearman_correlation(pair[benchmark_a], pair[benchmark_b])
                if np.isfinite(rho):
                    estimates = []
                    values = pair.to_numpy(dtype=float)
                    for _ in range(n_boot):
                        sample = rng.integers(0, n, size=n)
                        estimate = _spearman_correlation(
                            pd.Series(values[sample, 0]),
                            pd.Series(values[sample, 1]),
                        )
                        if np.isfinite(estimate):
                            estimates.append(estimate)
                    if estimates:
                        ci_low, ci_high = np.percentile(
                            estimates, [2.5, 97.5]
                        )
            rows.append(
                {
                    "benchmark_a": benchmark_a,
                    "benchmark_b": benchmark_b,
                    "n": n,
                    "spearman": rho,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "benchmark_a",
            "benchmark_b",
            "n",
            "spearman",
            "ci_low",
            "ci_high",
        ],
    )


def compute_level_stability(
    df: pd.DataFrame,
    *,
    benchmark: str,
    split: str,
    levels: List[str],
) -> pd.DataFrame:
    """
    Compare model rankings across difficulty levels within one benchmark.

    Multiple submissions by the same model at one level are reduced to their
    maximum score before comparing the levels.

    :param df: unified scores table
    :param benchmark: benchmark identifier
    :param split: benchmark split to analyze
    :param levels: difficulty levels to compare
    :return: one Spearman correlation and shared-model count per level pair
    """
    validate_scores(df)
    hdbg.dassert_in(benchmark, BENCHMARKS)
    hdbg.dassert_isinstance(levels, list)
    hdbg.dassert_lte(2, len(levels), "At least two levels are required")
    hdbg.dassert_eq(len(set(levels)), len(levels), "Levels must be unique")
    selected = df.loc[
        (df["benchmark"] == benchmark)
        & (df["split"] == split)
        & df["difficulty"].isin(levels)
        & (df["model"] != "unknown")
    ]
    hdbg.dassert_lt(
        0,
        len(selected),
        "No scores for benchmark '%s', split '%s', levels %s",
        benchmark,
        split,
        levels,
    )
    level_scores = (
        selected.groupby(["model", "difficulty"])["score"]
        .max()
        .unstack("difficulty")
        .reindex(columns=levels)
    )
    rows = []
    for i, level_a in enumerate(levels):
        for level_b in levels[i + 1 :]:
            pair = level_scores[[level_a, level_b]].dropna()
            rho = float("nan")
            if len(pair) >= 2:
                rho = _spearman_correlation(pair[level_a], pair[level_b])
            rows.append(
                {
                    "benchmark": benchmark,
                    "split": split,
                    "level_a": level_a,
                    "level_b": level_b,
                    "n": len(pair),
                    "spearman": rho,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "benchmark",
            "split",
            "level_a",
            "level_b",
            "n",
            "spearman",
        ],
    )


# #############################################################################
# File I/O
# #############################################################################


def _from_json(file_name: str) -> Any:
    """
    Read a JSON file, gzipped if its name ends in `.gz`.

    :param file_name: path of the file
    :return: the parsed JSON
    """
    if file_name.endswith(".gz"):
        with gzip.open(file_name, "rt", encoding="utf-8") as file:
            data = json.load(file)
    else:
        with open(file_name, encoding="utf-8") as file:
            data = json.load(file)
    return data


def _to_json_gz(file_name: str, obj: Any) -> None:
    """
    Write an object as gzipped JSON, with the same bytes for the same object.

    The gzip header normally holds the write time. It's set to 0 so that the
    sha256 in `provenance.json` only changes when the data changes.

    :param file_name: path of the file to write, ending in `.json.gz`
    :param obj: object to write
    """
    hdbg.dassert(file_name.endswith(".json.gz"), "Bad name '%s'", file_name)
    hio.create_dir(os.path.dirname(file_name), incremental=True)
    txt = json.dumps(obj, indent=4)
    with open(file_name, "wb") as file:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=file, compresslevel=9, mtime=0
        ) as gz_file:
            gz_file.write(txt.encode("utf-8"))


def _file_sha256(file_name: str) -> str:
    """
    Return the sha256 of a file's bytes, as a hex string.

    :param file_name: path of the file
    :return: sha256 hex digest
    """
    with open(file_name, "rb") as file:
        sha256 = hashlib.sha256(file.read()).hexdigest()
    return sha256


# #############################################################################
# SWE-bench
# #############################################################################


def load_swe_bench(
    file_name: str, *, source_url: str, retrieved: str
) -> pd.DataFrame:
    """
    Load slim SWE-bench leaderboard JSON into the unified scores schema.

    :param file_name: path to the slim leaderboard JSON file
    :param source_url: URL of the published leaderboard snapshot
    :param retrieved: date the snapshot was retrieved, in `YYYY-MM-DD` format
    :return: leaderboard results using `SCHEMA_COLUMNS`
    """
    payload = hio.from_json(file_name)
    rows: List[Dict[str, Any]] = []
    for leaderboard in payload["leaderboards"]:
        split = leaderboard["name"].lower()
        for result in leaderboard["results"]:
            for key in ["resolved", "date", "agent"]:
                hdbg.dassert(
                    key in result,
                    "SWE-bench result is missing required key '%s'",
                    key,
                )
            model_raw = result.get("model_display") or result.get("name", "")
            rows.append(
                {
                    "benchmark": "swe_bench",
                    "split": split,
                    "agent": result["agent"],
                    "model_raw": model_raw,
                    "model": normalize_model_name(model_raw),
                    "task_type": "coding",
                    "metric": "resolved_rate",
                    "difficulty": "all",
                    "score": result["resolved"] / 100,
                    "cost_usd": result.get("cost", float("nan")),
                    "date": result["date"],
                    "source_url": source_url,
                    "retrieved": retrieved,
                }
            )
    df = pd.DataFrame(rows, columns=SCHEMA_COLUMNS)
    validate_scores(df)
    return df


# #############################################################################
# GAIA
# #############################################################################


def load_gaia(
    file_name: str, *, source_url: str, retrieved: str
) -> pd.DataFrame:
    """
    Load a local GAIA snapshot into the unified scores schema.

    Each submission yields up to four rows: `all`, `level1`, `level2`,
    and `level3`. Scores are already fractions, so no scaling is applied.
    Null scores are skipped; an empty `model_family` is kept as an unknown
    model. Duplicate submissions are left for `build_scores_table()`.

    :param file_name: JSON list of submissions saved by `fetch_gaia()`
    :param source_url: source URL recorded for the snapshot
    :param retrieved: snapshot retrieval date, as `YYYY-MM-DD`
    :return: validated scores table with `SCHEMA_COLUMNS` in order
    """
    _LOG.debug("Loading GAIA snapshot '%s'", file_name)
    data = _from_json(file_name)
    hdbg.dassert_isinstance(data, list, "GAIA snapshot must be a list")
    score_columns = {
        "score": "all",
        "score_level1": "level1",
        "score_level2": "level2",
        "score_level3": "level3",
    }
    required = ["split", "model", "model_family", "date"] + list(score_columns)
    rows: List[Dict[str, Any]] = []
    n_null = 0
    for row_index, submission in enumerate(data):
        # Missing fields indicate a changed snapshot format, not null scores.
        hdbg.dassert_isinstance(submission, dict, "GAIA row must be a dict")
        for field in required:
            hdbg.dassert_in(
                field,
                submission,
                "GAIA row %s is missing '%s'",
                row_index,
                field,
            )
        hdbg.dassert_in(
            submission["split"], ["validation", "test"], "Invalid GAIA split"
        )
        model_raw = submission["model_family"]
        model = normalize_model_name(model_raw)
        for column, difficulty in score_columns.items():
            score = submission[column]
            if pd.isna(score):
                _LOG.debug(
                    "Skipping null GAIA score '%s' for row '%s'",
                    column,
                    row_index,
                )
                n_null += 1
                continue
            # Preserve the published system name separately from its base model.
            rows.append(
                {
                    "benchmark": "gaia",
                    "split": submission["split"],
                    "agent": submission["model"],
                    "model_raw": model_raw,
                    "model": model,
                    "task_type": "reasoning",
                    "metric": "accuracy",
                    "difficulty": difficulty,
                    "score": score,
                    "cost_usd": float("nan"),
                    "date": submission["date"],
                    "source_url": source_url,
                    "retrieved": retrieved,
                }
            )
    # Explicit columns also preserve the schema for an empty snapshot.
    df = pd.DataFrame(rows, columns=SCHEMA_COLUMNS)
    validate_scores(df)
    _LOG.info(
        "GAIA: loaded %s score rows; skipped %s null scores", len(df), n_null
    )
    return df


# #############################################################################
# MLE-bench
# #############################################################################


# Columns of the MLE-bench leaderboard table that hold scores, with the
# difficulty each one maps to.
_MLE_BENCH_SCORE_COLUMNS: Dict[str, str] = {
    "Low == Lite (%)": "low",
    "Medium (%)": "medium",
    "High (%)": "high",
    "All (%)": "all",
}
# Columns that must be in the table header.
_MLE_BENCH_COLUMNS: List[str] = (
    ["Agent", "LLM(s) used"] + list(_MLE_BENCH_SCORE_COLUMNS) + ["Date"]
)


def _strip_markdown(cell: str) -> str:
    """
    Turn a markdown table cell into plain text.

    E.g., "[CAIR](url) [MARS+](url)" becomes "CAIR MARS+", and
    "Gemini-3-Pro-Preview[^4]" becomes "Gemini-3-Pro-Preview".

    :param cell: content of the cell
    :return: the cell without links, footnotes and line breaks
    """
    # Drop footnote marks like `[^3]`.
    text = re.sub(r"\[\^\w+\]", "", cell)
    # Keep the text of each link.
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    # Turn HTML line breaks into spaces and collapse whitespace.
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_mle_bench_score(cell: str) -> float:
    """
    Parse an MLE-bench score cell into a fraction.

    E.g., "80.3 ± 1.52" becomes 0.803. The error bar after `±` and any
    footnote mark are dropped.

    :param cell: content of a score cell, as a percent
    :return: the mean score as a fraction
    """
    text = _strip_markdown(cell)
    mean = text.split("±")[0].strip()
    score = float(mean) / 100
    return score


def _split_markdown_row(line: str) -> List[str]:
    """
    Split a markdown table row into its stripped cells.

    :param line: row like "| a | b |"
    :return: the cells, e.g., ["a", "b"]
    """
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return cells


def load_mle_bench(
    file_name: str, *, source_url: str, retrieved: str
) -> pd.DataFrame:
    """
    Load the MLE-bench README leaderboard into the unified scores schema.

    Only the main table under `## Leaderboard` is read: the README says the
    "Additional Leaderboard Submissions" are not comparable. Each agent
    yields 4 rows (`low`, `medium`, `high`, `all`), with the "Any Medal (%)"
    mean as a fraction.

    :param file_name: path to the saved MLE-bench README
    :param source_url: URL of the README snapshot
    :param retrieved: date the snapshot was retrieved, as `YYYY-MM-DD`
    :return: validated scores table with `SCHEMA_COLUMNS` in order
    """
    lines = hio.from_file(file_name).split("\n")
    stripped = [line.strip() for line in lines]
    hdbg.dassert_in(
        "## Leaderboard", stripped, "No '## Leaderboard' heading in the README"
    )
    # Keep the table rows between the heading and the next heading.
    table = []
    for line in stripped[stripped.index("## Leaderboard") + 1 :]:
        if line.startswith("#"):
            break
        if line.startswith("|"):
            table.append(line)
    hdbg.dassert_lte(3, len(table), "No MLE-bench table under the heading")
    header = _split_markdown_row(table[0])
    for column in _MLE_BENCH_COLUMNS:
        hdbg.dassert_in(
            column, header, "MLE-bench table is missing column '%s'", column
        )
    rows: List[Dict[str, Any]] = []
    # Skip the header and the `|---|` separator.
    for line in table[2:]:
        cells = _split_markdown_row(line)
        hdbg.dassert_eq(len(cells), len(header), "Bad MLE-bench row: %s", line)
        record = dict(zip(header, cells))
        model_raw = _strip_markdown(record["LLM(s) used"])
        for column, difficulty in _MLE_BENCH_SCORE_COLUMNS.items():
            rows.append(
                {
                    "benchmark": "mle_bench",
                    "split": "main",
                    "agent": _strip_markdown(record["Agent"]),
                    "model_raw": model_raw,
                    "model": normalize_model_name(model_raw),
                    "task_type": "ml_engineering",
                    "metric": "any_medal_rate",
                    "difficulty": difficulty,
                    "score": _parse_mle_bench_score(record[column]),
                    "cost_usd": float("nan"),
                    "date": record["Date"],
                    "source_url": source_url,
                    "retrieved": retrieved,
                }
            )
    df = pd.DataFrame(rows, columns=SCHEMA_COLUMNS)
    validate_scores(df)
    _LOG.info("MLE-bench: loaded %s score rows", len(df))
    return df


# #############################################################################
# DSBench
# #############################################################################


# Hand-typed DSBench results and the file recording their source.
DSBENCH_FILE = "dsbench.csv"
MANUAL_SOURCES_FILE = "sources.json"
# Metric of each DSBench split: task-level accuracy is the paper's headline
# number for data analysis; for data modeling, the Relative Performance Gap
# measures model quality, while "task success" only counts bug-free runs.
_DSBENCH_METRICS: Dict[str, str] = {
    "data_analysis": "accuracy",
    "data_modeling": "rpg",
}
_DSBENCH_COLUMNS: List[str] = [
    "split",
    "framework",
    "model_raw",
    "score_pct",
    "cost_usd",
    "reference",
]


def load_dsbench(
    file_name: str, *, source_url: str, date: str, retrieved: str
) -> pd.DataFrame:
    """
    Load the DSBench results typed in from the paper.

    DSBench publishes results only in its paper (Tables 4 and 6 of arXiv
    2409.07703v3), so `file_name` holds one row per framework and model, with
    the score as a percent.

    :param file_name: path to the hand-typed CSV with `_DSBENCH_COLUMNS`
    :param source_url: URL of the paper version the rows come from
    :param date: publication date of that paper version, as `YYYY-MM-DD`
    :param retrieved: date the rows were typed in, as `YYYY-MM-DD`
    :return: validated scores table with `SCHEMA_COLUMNS` in order
    """
    raw = pd.read_csv(file_name)
    hdbg.dassert_eq(list(raw.columns), _DSBENCH_COLUMNS)
    hdbg.dassert_is_subset(set(raw["split"]), set(_DSBENCH_METRICS))
    # A score above 100 is a typo, e.g., a misplaced decimal point.
    bad = raw.loc[(raw["score_pct"] < 0) | (raw["score_pct"] > 100)]
    hdbg.dassert(bad.empty, "DSBench scores outside 0-100:\n%s", bad)
    df = pd.DataFrame(
        {
            "benchmark": "dsbench",
            "split": raw["split"],
            "agent": raw["framework"],
            "model_raw": raw["model_raw"],
            "model": raw["model_raw"].map(normalize_model_name),
            "task_type": raw["split"],
            "metric": raw["split"].map(_DSBENCH_METRICS),
            "difficulty": "all",
            "score": raw["score_pct"] / 100,
            "cost_usd": raw["cost_usd"],
            "date": date,
            "source_url": source_url,
            "retrieved": retrieved,
        },
        columns=SCHEMA_COLUMNS,
    )
    validate_scores(df)
    _LOG.info("DSBench: loaded %s score rows", len(df))
    return df


# #############################################################################
# Table build
# #############################################################################


def build_scores_table(
    raw_dir: str,
    *,
    manual_dir: Optional[str] = None,
    aliases_file: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build the unified scores table from the raw snapshots in a directory.

    The function:
    - checks that each snapshot's sha256 matches `provenance.json`, so a file
      edited after the download is caught
    - loads each snapshot, stamping its rows with the file's URL and download
      date
    - adds the hand-typed rows in `manual_dir`, if given
    - maps `model` to canonical names with `aliases_file`, if given
    - drops exact duplicate rows, sorts the rows and validates the table

    :param raw_dir: directory with `SWE_BENCH_FILE`, `GAIA_FILE`,
        `MLE_BENCH_FILE` and `PROVENANCE_FILE`
    :param manual_dir: directory with `DSBENCH_FILE` and
        `MANUAL_SOURCES_FILE`; `None` loads only the downloaded snapshots
    :param aliases_file: CSV read by `load_model_aliases()`; `None` keeps
        the names from `normalize_model_name()`
    :return: scores table with `SCHEMA_COLUMNS`
    """
    loaders = {
        SWE_BENCH_FILE: load_swe_bench,
        GAIA_FILE: load_gaia,
        MLE_BENCH_FILE: load_mle_bench,
    }
    provenance = hio.from_json(os.path.join(raw_dir, PROVENANCE_FILE))
    hdbg.dassert_eq(sorted(provenance), sorted(loaders))
    dfs = []
    for file_name, loader in loaders.items():
        entry = provenance[file_name]
        path = os.path.join(raw_dir, file_name)
        sha256 = _file_sha256(path)
        hdbg.dassert_eq(
            sha256,
            entry["sha256"],
            "The sha256 of '%s' doesn't match '%s': the file changed after "
            "the download",
            file_name,
            PROVENANCE_FILE,
        )
        df = loader(path, source_url=entry["url"], retrieved=entry["retrieved"])
        dfs.append(df)
    if manual_dir is not None:
        # The paper's results were typed in by hand, so there's no download
        # hash: `sources.json` records the paper version and the typing date.
        sources = hio.from_json(os.path.join(manual_dir, MANUAL_SOURCES_FILE))
        entry = sources[DSBENCH_FILE]
        df = load_dsbench(
            os.path.join(manual_dir, DSBENCH_FILE),
            source_url=entry["url"],
            date=entry["date"],
            retrieved=entry["retrieved"],
        )
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    if aliases_file is not None:
        df = apply_model_aliases(df, load_model_aliases(aliases_file))
    # Drop exact duplicates only: distinct submissions of a model all stay.
    n_rows = len(df)
    df = df.drop_duplicates()
    _LOG.info("Dropped %s exact duplicate rows", n_rows - len(df))
    df = df.sort_values(["benchmark", "split", "date", "agent"], kind="stable")
    df = df.reset_index(drop=True)
    validate_scores(df)
    _LOG.info(
        "Scores table: %s rows (%s)",
        len(df),
        df["benchmark"].value_counts().to_dict(),
    )
    return df


# #############################################################################
# Fetch
# #############################################################################


# Commit of `SWE-bench/swe-bench.github.io` to read `data/leaderboards.json`
# from.
SWE_BENCH_SITE_SHA = "193160a463a435d05cf44a1fa9dc5eac832113c3"
# Revision of the Hugging Face dataset `gaia-benchmark/results_public` that we
# expect. The datasets-server only serves the latest revision, so
# `fetch_gaia()` records the revision it actually got.
GAIA_REVISION = "4b950a33b8d76784ea3dc2e660c7823a0fde03c0"
# Commit of `openai/mle-bench` to read `README.md` from.
MLE_BENCH_SHA = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"

# Names of the raw snapshot files.
SWE_BENCH_FILE = "swe_bench_leaderboards.json"
MLE_BENCH_FILE = "mle_bench_readme.md"
# The GAIA snapshot and the scores table are gzipped to stay under the repo's
# 500 KB limit per file.
GAIA_FILE = "gaia_results.json.gz"
PROVENANCE_FILE = "provenance.json"
SCORES_FILE = "scores.csv.gz"

# Fields kept for each SWE-bench result. The others (logs, trajectories,
# per-task details) are large and not needed.
SWE_BENCH_FIELDS: List[str] = [
    "name",
    "model_display",
    "agent",
    "agent_org",
    "model_org",
    "date",
    "resolved",
    "cost",
    "instance_cost",
    "os_model",
    "os_system",
    "checked",
    "folder",
]

# GAIA splits to download.
GAIA_SPLITS: List[str] = ["validation", "test"]

_SWE_BENCH_URL = (
    "https://raw.githubusercontent.com/SWE-bench/swe-bench.github.io/"
    "{sha}/data/leaderboards.json"
)
_MLE_BENCH_URL = (
    "https://raw.githubusercontent.com/openai/mle-bench/{sha}/README.md"
)
_GAIA_DATASET = "gaia-benchmark/results_public"
_GAIA_CONFIG = "2023"
_GAIA_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset={dataset}"
    "&config={config}&split={split}&offset={offset}&length={length}"
)
_GAIA_API_URL = "https://huggingface.co/api/datasets/{dataset}"
_GAIA_SOURCE_URL = (
    "https://huggingface.co/datasets/{dataset}/tree/{revision}/{config}"
)
# Largest page the datasets-server returns.
_GAIA_PAGE_LENGTH = 100
# Pause between 2 page requests, to stay under the datasets-server rate limit.
_GAIA_PAGE_WAIT_IN_SECS = 1.0
_TIMEOUT_IN_SECS = 60


def _is_temporary_error(error: Exception) -> bool:
    """
    Return whether a download error is worth retrying.

    Server errors (5xx), rate limits (429), timeouts and dropped connections
    are temporary. Other HTTP errors (e.g., 404) are not.

    :param error: error raised by `urllib.request.urlopen()`
    :return: whether to retry
    """
    if isinstance(error, urllib.error.HTTPError):
        is_temporary = error.code >= 500 or error.code == 429
    else:
        is_temporary = isinstance(error, (urllib.error.URLError, TimeoutError))
    return is_temporary


def _download_text(
    url: str, *, n_attempts: int = 5, wait_in_secs: float = 5.0
) -> str:
    """
    Download a URL as text, retrying temporary errors.

    :param url: URL to download
    :param n_attempts: number of attempts before giving up
    :param wait_in_secs: wait before the first retry, doubled at each retry
    :return: the body of the response, decoded as UTF-8
    """
    hdbg.dassert_lte(1, n_attempts)
    for attempt in range(1, n_attempts + 1):
        _LOG.debug("Downloading %s (attempt %s)", url, attempt)
        try:
            with urllib.request.urlopen(
                url, timeout=_TIMEOUT_IN_SECS
            ) as response:
                txt = response.read().decode("utf-8")
            return txt
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == n_attempts or not _is_temporary_error(error):
                raise
            wait = wait_in_secs * 2 ** (attempt - 1)
            _LOG.warning(
                "Download failed (%s), retrying in %s s: %s", error, wait, url
            )
            time.sleep(wait)
    # Not reachable: the loop either returns or raises.
    hdbg.dfatal(f"Could not download {url}")


def _download_json(
    url: str, *, n_attempts: int = 5, wait_in_secs: float = 5.0
) -> Any:
    """
    Download a URL and parse it as JSON, retrying temporary errors.

    :param url: URL to download
    :param n_attempts: number of attempts before giving up
    :param wait_in_secs: wait before the first retry, doubled at each retry
    :return: the parsed JSON
    """
    txt = _download_text(url, n_attempts=n_attempts, wait_in_secs=wait_in_secs)
    data = json.loads(txt)
    return data


def _today() -> str:
    """
    Return today's date in UTC, as `YYYY-MM-DD`.
    """
    today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    return today


def slim_swe_bench(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep only the leaderboard names and the `SWE_BENCH_FIELDS` of each result.

    A field missing from a result stays missing, so the loader can report it.

    :param data: content of `data/leaderboards.json`
    :return: the same structure with only the kept fields
    """
    hdbg.dassert_in("leaderboards", data)
    leaderboards = []
    for leaderboard in data["leaderboards"]:
        results = []
        for result in leaderboard["results"]:
            kept = {k: result[k] for k in SWE_BENCH_FIELDS if k in result}
            results.append(kept)
        leaderboards.append({"name": leaderboard["name"], "results": results})
    slim = {"leaderboards": leaderboards}
    return slim


def parse_gaia_page(page: Dict[str, Any], *, split: str) -> List[Dict[str, Any]]:
    """
    Turn one page of the datasets-server `rows` response into GAIA rows.

    Each row loses `system_prompt` (long and not needed) and gains `split`.

    :param page: parsed JSON of one `rows` request
    :param split: GAIA split the page belongs to (e.g., "validation")
    :return: one dict per row
    """
    hdbg.dassert(not page["partial"], "The server returned a partial page")
    rows = []
    for item in page["rows"]:
        # Only `system_prompt` may be cut short by the server, and it's dropped.
        truncated = set(item["truncated_cells"]) - {"system_prompt"}
        hdbg.dassert(
            not truncated,
            "Row %s has truncated cells: %s",
            item["row_idx"],
            truncated,
        )
        row = {k: v for k, v in item["row"].items() if k != "system_prompt"}
        row["split"] = split
        rows.append(row)
    return rows


def make_provenance_entry(
    file_name: str, *, url: str, revision: str, retrieved: str
) -> Dict[str, str]:
    """
    Describe where a raw snapshot file came from.

    The sha256 lets `build_scores_table()` detect a file edited after the
    download.

    :param file_name: path of the saved snapshot
    :param url: URL the data was downloaded from
    :param revision: commit or dataset revision of the data
    :param retrieved: download date, as `YYYY-MM-DD`
    :return: dict with `url`, `revision`, `retrieved` and `sha256`
    """
    entry = {
        "url": url,
        "revision": revision,
        "retrieved": retrieved,
        "sha256": _file_sha256(file_name),
    }
    return entry


def update_provenance(
    file_name: str, entries: Dict[str, Dict[str, str]]
) -> None:
    """
    Add or replace entries of `provenance.json`, keeping the others.

    Refetching one benchmark must not drop the provenance of the snapshots
    that were not refetched.

    :param file_name: path of `provenance.json`; created if missing
    :param entries: provenance entries keyed by snapshot file name
    """
    provenance: Dict[str, Dict[str, str]] = {}
    if os.path.exists(file_name):
        provenance = hio.from_json(file_name)
    provenance.update(entries)
    hio.to_json(file_name, provenance)


def fetch_swe_bench(dst_dir: str, *, sha: str) -> Dict[str, str]:
    """
    Download the SWE-bench leaderboards at a commit and save a slim copy.

    :param dst_dir: directory to save `SWE_BENCH_FILE` into
    :param sha: commit of `SWE-bench/swe-bench.github.io`
    :return: provenance entry of the saved file
    """
    url = _SWE_BENCH_URL.format(sha=sha)
    data = slim_swe_bench(_download_json(url))
    n_results = sum(len(lb["results"]) for lb in data["leaderboards"])
    _LOG.info(
        "SWE-bench: %s leaderboards, %s results",
        len(data["leaderboards"]),
        n_results,
    )
    file_name = os.path.join(dst_dir, SWE_BENCH_FILE)
    hio.to_json(file_name, data)
    entry = make_provenance_entry(
        file_name, url=url, revision=sha, retrieved=_today()
    )
    return entry


def fetch_mle_bench(dst_dir: str, *, sha: str) -> Dict[str, str]:
    """
    Download the MLE-bench README at a commit and save it unchanged.

    The leaderboard is a markdown table in the README; `load_mle_bench()`
    parses it.

    :param dst_dir: directory to save `MLE_BENCH_FILE` into
    :param sha: commit of `openai/mle-bench`
    :return: provenance entry of the saved file
    """
    url = _MLE_BENCH_URL.format(sha=sha)
    txt = _download_text(url)
    file_name = os.path.join(dst_dir, MLE_BENCH_FILE)
    hio.to_file(file_name, txt)
    _LOG.info("MLE-bench: saved the README (%s bytes)", len(txt))
    entry = make_provenance_entry(
        file_name, url=url, revision=sha, retrieved=_today()
    )
    return entry


def _get_gaia_revision() -> str:
    """
    Return the current revision of the GAIA results dataset on Hugging Face.
    """
    info = _download_json(_GAIA_API_URL.format(dataset=_GAIA_DATASET))
    revision = info["sha"]
    return revision


def fetch_gaia(dst_dir: str, *, revision: str) -> Dict[str, str]:
    """
    Download every GAIA results row of `GAIA_SPLITS` and save them.

    The datasets-server only serves the latest revision of the dataset. So the
    function warns if that differs from `revision`, records the revision it
    actually got, and fails if the dataset changes during the download.

    :param dst_dir: directory to save `GAIA_FILE` into
    :param revision: revision of the dataset that is expected
    :return: provenance entry of the saved file
    """
    served = _get_gaia_revision()
    if served != revision:
        _LOG.warning(
            "GAIA results are at revision %s, not the expected %s: "
            "saving revision %s",
            served,
            revision,
            served,
        )
    rows: List[Dict[str, Any]] = []
    for split in GAIA_SPLITS:
        offset = 0
        n_total = None
        while n_total is None or offset < n_total:
            url = _GAIA_ROWS_URL.format(
                dataset=_GAIA_DATASET,
                config=_GAIA_CONFIG,
                split=split,
                offset=offset,
                length=_GAIA_PAGE_LENGTH,
            )
            if offset > 0:
                time.sleep(_GAIA_PAGE_WAIT_IN_SECS)
            page = _download_json(url)
            n_total = page["num_rows_total"]
            page_rows = parse_gaia_page(page, split=split)
            hdbg.dassert_lt(0, len(page_rows), "Empty page at offset %s", offset)
            rows.extend(page_rows)
            offset += len(page_rows)
        _LOG.info("GAIA %s: %s rows", split, n_total)
    hdbg.dassert_eq(
        _get_gaia_revision(),
        served,
        "The GAIA dataset changed during the download: run it again",
    )
    file_name = os.path.join(dst_dir, GAIA_FILE)
    _to_json_gz(file_name, rows)
    url = _GAIA_SOURCE_URL.format(
        dataset=_GAIA_DATASET, revision=served, config=_GAIA_CONFIG
    )
    entry = make_provenance_entry(
        file_name, url=url, revision=served, retrieved=_today()
    )
    return entry


# #############################################################################
# Taxonomy
# #############################################################################


# One row per benchmark, loaded in the table or not.
TAXONOMY_FILE = "taxonomy.csv"
_TAXONOMY_COLUMNS: List[str] = [
    "benchmark",
    "full_name",
    "task_style",
    "metric",
    "tools",
    "n_tasks",
    "in_table",
    "source_url",
]
# Tools a benchmark can require, in the order of the heatmap columns.
TAXONOMY_TOOLS: List[str] = [
    "python",
    "bash",
    "web_browser",
    "file_io",
    "sql",
    "vision",
]


def load_taxonomy(file_name: str) -> pd.DataFrame:
    """
    Load the benchmark taxonomy table.

    `tools` is a `;`-separated subset of `TAXONOMY_TOOLS`, and `in_table`
    says whether the benchmark's results are in the scores table. Every
    benchmark of `BENCHMARKS` must be present with `in_table == "yes"`.

    :param file_name: path to the taxonomy CSV
    :return: the taxonomy, one row per benchmark, all columns as strings
    """
    taxonomy = pd.read_csv(file_name, dtype=str, keep_default_na=False)
    hdbg.dassert_eq(list(taxonomy.columns), _TAXONOMY_COLUMNS)
    hdbg.dassert(
        taxonomy["benchmark"].is_unique, "Benchmarks repeat in the taxonomy"
    )
    hdbg.dassert_is_subset(set(taxonomy["in_table"]), {"yes", "no"})
    for tools in taxonomy["tools"]:
        hdbg.dassert_is_subset(tools.split(";"), TAXONOMY_TOOLS)
    loaded = set(taxonomy.loc[taxonomy["in_table"] == "yes", "benchmark"])
    missing = sorted(set(BENCHMARKS) - loaded)
    hdbg.dassert(
        not missing,
        "Benchmarks in the table but not in the taxonomy: %s",
        missing,
    )
    return taxonomy


# #############################################################################
# Notebook helpers
# #############################################################################


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Connect the notebook and shared utility loggers.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


def plot_best_score_over_time(
    df: pd.DataFrame, *, benchmark: str, split: str
) -> maxes.Axes:
    """
    Plot the cumulative best overall score by submission date.

    Select only `difficulty="all"` so that GAIA levels are not mixed with
    overall scores. Aggregate submissions on the same date by their maximum,
    sort dates, and take the cumulative maximum. For example, daily scores
    `[0.2, 0.1, 0.5]` produce `[0.2, 0.2, 0.5]`. The input is not modified.

    :param df: unified scores table
    :param benchmark: benchmark identifier, e.g., `swe_bench`
    :param split: split identifier, e.g., `verified`
    :return: axes containing one cumulative-best score line
    """
    _LOG.debug("Plotting benchmark '%s', split '%s'", benchmark, split)
    validate_scores(df)
    mask = (
        (df["benchmark"] == benchmark)
        & (df["split"] == split)
        & (df["difficulty"] == "all")
    )
    selected = df.loc[mask, ["date", "score"]].copy()
    hdbg.dassert_lt(
        0,
        len(selected),
        "No overall scores for benchmark '%s', split '%s'",
        benchmark,
        split,
    )
    # A single maximum per date makes the curve independent of row ordering.
    selected["date"] = pd.to_datetime(selected["date"], format=_DATE_FORMAT)
    selected["score"] = pd.to_numeric(selected["score"])
    daily_best = selected.groupby("date", sort=True)["score"].max()
    best_so_far = daily_best.cummax()
    # Steps change only when a dated submission improves the published best.
    _, ax = plt.subplots()
    ax.plot(
        best_so_far.index,
        best_so_far.to_numpy(),
        drawstyle="steps-post",
        linewidth=2,
        label="Best overall score to date",
    )
    label = _BENCHMARK_LABELS.get(benchmark, benchmark)
    ax.set_title(f"{label} {split.title()}: best published score")
    ax.set_xlabel("Submission date")
    ax.set_ylabel("Score (fraction)")
    ax.set_ylim(0, 1)
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    _LOG.debug("Plotted '%s' submission dates", len(best_so_far))
    return ax


def plot_taxonomy_heatmap(taxonomy: pd.DataFrame) -> maxes.Axes:
    """
    Plot which tools each benchmark requires, as a benchmark x tool grid.

    :param taxonomy: table returned by `load_taxonomy()`
    :return: axes with one row per benchmark and one column per tool of
        `TAXONOMY_TOOLS`; a filled cell means the tool is needed
    """
    # 1 where the benchmark lists the tool, 0 otherwise.
    cells = [
        [int(tool in tools.split(";")) for tool in TAXONOMY_TOOLS]
        for tools in taxonomy["tools"]
    ]
    _, ax = plt.subplots(figsize=(7, 0.5 * len(cells) + 1.5))
    ax.imshow(cells, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(TAXONOMY_TOOLS)), labels=TAXONOMY_TOOLS)
    ax.set_yticks(range(len(cells)), labels=taxonomy["benchmark"].tolist())
    ax.tick_params(axis="x", labelrotation=30)
    ax.set_title("Tools each benchmark requires")
    ax.figure.tight_layout()
    return ax


def plot_correlation_heatmap(corr: pd.DataFrame) -> maxes.Axes:
    """
    Plot pairwise benchmark correlations with sample sizes.

    :param corr: result returned by `compute_rank_correlations()`
    :return: axes with rho and n annotated in each off-diagonal cell
    """
    expected_columns = [
        "benchmark_a",
        "benchmark_b",
        "n",
        "spearman",
        "ci_low",
        "ci_high",
    ]
    hdbg.dassert_eq(list(corr.columns), expected_columns)
    n_benchmarks = len(BENCHMARKS)
    values = np.full((n_benchmarks, n_benchmarks), np.nan)
    counts = np.zeros((n_benchmarks, n_benchmarks), dtype=int)
    for row in corr.itertuples(index=False):
        hdbg.dassert_in(row.benchmark_a, BENCHMARKS)
        hdbg.dassert_in(row.benchmark_b, BENCHMARKS)
        i = BENCHMARKS.index(row.benchmark_a)
        j = BENCHMARKS.index(row.benchmark_b)
        values[i, j] = row.spearman
        values[j, i] = row.spearman
        counts[i, j] = row.n
        counts[j, i] = row.n
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#d9d9d9")
    _, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(
        np.ma.masked_invalid(values),
        cmap=cmap,
        vmin=-1,
        vmax=1,
        aspect="equal",
    )
    labels = [_BENCHMARK_LABELS.get(name, name) for name in BENCHMARKS]
    ax.set_xticks(range(n_benchmarks), labels=labels, rotation=30, ha="right")
    ax.set_yticks(range(n_benchmarks), labels=labels)
    for i in range(n_benchmarks):
        for j in range(n_benchmarks):
            if i == j:
                continue
            rho = values[i, j]
            annotation = (
                f"rho={rho:.2f}\nn={counts[i, j]}"
                if np.isfinite(rho)
                else f"NA\nn={counts[i, j]}"
            )
            ax.text(j, i, annotation, ha="center", va="center")
    ax.set_title("Cross-benchmark Spearman rank correlations")
    ax.figure.colorbar(image, ax=ax, label="Spearman's rho")
    ax.figure.tight_layout()
    return ax


def plot_capability_scatter(
    scores: pd.DataFrame, *, x: str, y: str
) -> maxes.Axes:
    """
    Plot one labeled point per model shared by two benchmarks.

    :param scores: model-indexed score matrix
    :param x: benchmark column for the horizontal axis
    :param y: benchmark column for the vertical axis
    :return: axes with shared models labeled
    """
    hdbg.dassert_in(x, scores.columns)
    hdbg.dassert_in(y, scores.columns)
    paired = scores[[x, y]].dropna()
    hdbg.dassert_lt(
        0, len(paired), "No models are shared by '%s' and '%s'", x, y
    )
    _, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(paired[x], paired[y])
    for model, row in paired.iterrows():
        ax.annotate(model, (row[x], row[y]), xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(_BENCHMARK_LABELS.get(x, x) + " score")
    ax.set_ylabel(_BENCHMARK_LABELS.get(y, y) + " score")
    ax.set_title(f"{_BENCHMARK_LABELS.get(x, x)} vs. {_BENCHMARK_LABELS.get(y, y)}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.figure.tight_layout()
    return ax


def plot_capability_radar(
    scores: pd.DataFrame, *, models: List[str]
) -> maxes.Axes:
    """
    Compare selected models using within-benchmark rank percentiles.

    Missing model/benchmark scores remain gaps rather than being treated as
    zero. A percentile near one indicates a stronger relative score.

    :param scores: model-indexed score matrix
    :param models: model names to plot
    :return: polar axes with one rank-percentile line per model
    """
    hdbg.dassert_lte(3, len(scores.columns), "At least three benchmarks are needed")
    hdbg.dassert_isinstance(models, list)
    hdbg.dassert_lt(0, len(models), "At least one model is required")
    hdbg.dassert_eq(len(set(models)), len(models), "Models must be unique")
    missing_models = [model for model in models if model not in scores.index]
    hdbg.dassert(not missing_models, "Unknown models: %s", missing_models)
    percentiles = scores.rank(axis=0, method="average", pct=True)
    angles = np.linspace(0, 2 * np.pi, len(scores.columns), endpoint=False)
    closed_angles = np.append(angles, angles[0])
    _, ax = plt.subplots(
        figsize=(7, 7), subplot_kw={"projection": "polar"}
    )
    for model in models:
        values = percentiles.loc[model].to_numpy(dtype=float)
        ax.plot(
            closed_angles,
            np.append(values, values[0]),
            marker="o",
            label=model,
        )
    labels = [
        _BENCHMARK_LABELS.get(name, name) for name in scores.columns
    ]
    ax.set_xticks(angles, labels=labels)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_title("Model rank percentile by benchmark")
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.05))
    ax.figure.tight_layout()
    return ax
