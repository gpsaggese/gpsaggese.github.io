"""
Core utilities for measuring human forecasting skill vs. luck and selection.

Implements:
1. GJP v1.0 manifest verification and leak-free forecast panel construction.
2. Proper Brier scoring, exact Murphy (1973) decomposition, and peer-crowd
   excess scoring.
3. Heteroscedastic Empirical Bayes (DerSimonian-Laird) shrinkage, spectral
   effective candidate count (N_eff), and correlation-aware multiple testing
   (studentized question-bootstrap max-t, Bonferroni, N_eff-adjusted, BH-FDR).
4. Condition-stratified chronological evaluation across Top-K cohorts and
   persistence diagnostics.
5. Exact synthetic simulator for selection optimism, null FPR calibration,
   and detection power vs. resolved question count.
"""

import hashlib
import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

try:
    import helpers.hnotebook as hnotebo
except ImportError:
    hnotebo = None

_LOG = logging.getLogger(__name__)

_GJP_SOURCE_FILES = {
    2917330: "ifps.csv",
    2917338: "readme-markets.txt",
    2917350: "readme-survey.txt",
    2917351: "survey_fcasts.yr1.csv",
    2917352: "survey_fcasts.yr2.csv",
    2917353: "survey_fcasts.yr3.csv",
    2917354: "survey_fcasts.yr4.csv",
}

CONDITION_LABELS = {
    "1": "Cond 1: Isolated individuals",
    "2": "Cond 2: Crowd-visible individuals",
    "4": "Cond 4: Regular teams",
    "5": "Cond 5: Superforecaster teams",
}


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire a notebook logger into this utility module's logger.

    :param notebook_log: logger owned by the calling notebook
    """
    if hnotebo is not None:
        hnotebo.init_loggers(notebook_log, utils_log=_LOG)
    else:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# #############################################################################
# 1. GJP Data Verification and Leak-Free Panel Builder (Milestone 1)
# #############################################################################


def verify_gjp_manifest(raw_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Validate GJP v1.0 raw files against Dataverse metadata sizes and MD5s.

    :param raw_dir: directory containing downloaded Harvard Dataverse v1.0 files
    :return: mapping of filename to verified byte size, MD5, SHA-256, and URL
    """
    metadata_path = os.path.join(raw_dir, "dataverse-v1.0.json")
    with open(metadata_path, "r", encoding="utf-8") as f:
        version = json.load(f)["data"]
    if (version["versionNumber"], version["versionMinorNumber"]) != (1, 0):
        raise ValueError("Expected Harvard Dataverse dataset version 1.0")
    manifest: Dict[str, Dict[str, Any]] = {}
    for entry in version["files"]:
        source = entry["dataFile"]
        file_id = source["id"]
        if file_id not in _GJP_SOURCE_FILES:
            continue
        name = _GJP_SOURCE_FILES[file_id]
        is_original = name.startswith("survey_fcasts.")
        size_key = "originalFileSize" if is_original else "filesize"
        url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"
        if is_original:
            url += "?format=original"
        path = os.path.join(raw_dir, name)
        with open(path, "rb") as f:
            md5 = hashlib.file_digest(f, "md5").hexdigest()
            f.seek(0)
            sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        size = os.path.getsize(path)
        expected_md5 = source["checksum"]["value"].lower()
        if size != source[size_key] or md5 != expected_md5:
            raise ValueError(f"Checksum or size mismatch for {name}")
        manifest[name] = {
            "file_id": file_id,
            "bytes": size,
            "md5": md5,
            "sha256": sha256,
            "url": url,
        }
    if len(manifest) != len(_GJP_SOURCE_FILES):
        raise ValueError("Missing one or more required GJP v1.0 source files")
    return manifest


def _load_gjp_questions(raw_dir: str) -> pd.DataFrame:
    """
    Load GJP question metadata and flag resolved unconditional binary questions.

    :param raw_dir: directory containing `ifps.csv`
    :return: question metadata table with normalized calendar dates
    """
    columns = [
        "ifp_id",
        "q_status",
        "q_type",
        "n_opts",
        "outcome",
        "date_start",
        "date_suspend",
        "date_to_close",
        "date_closed",
        "short_title",
    ]
    questions = pd.read_csv(
        os.path.join(raw_dir, "ifps.csv"),
        usecols=columns,
        dtype="string",
        encoding="latin-1",
    )
    if questions["ifp_id"].isna().any() or not questions["ifp_id"].is_unique:
        raise ValueError("Question IDs must be non-null and unique")
    for col in ("date_start", "date_suspend", "date_to_close", "date_closed"):
        questions[col] = pd.to_datetime(
            questions[col], format="mixed", errors="coerce"
        ).dt.normalize()
    questions["forecast_end"] = questions[
        ["date_suspend", "date_to_close", "date_closed"]
    ].min(axis=1)
    questions["is_binary_closed"] = (
        questions["q_status"].eq("closed")
        & questions["q_type"].eq("0")
        & questions["n_opts"].eq("2")
        & questions["outcome"].isin(["a", "b"])
    )
    return questions


def _load_gjp_year(
    raw_dir: str, year: int, questions: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Reconstruct survey submissions for one GJP tournament year.

    :param raw_dir: directory containing `survey_fcasts.yr{year}.csv`
    :param year: tournament year in {1, 2, 3, 4}
    :param questions: question table from `_load_gjp_questions()`
    :return: binary submissions DataFrame and year-level audit statistics
    """
    name = f"survey_fcasts.yr{year}.csv"
    raw = pd.read_csv(
        os.path.join(raw_dir, name), dtype="string", encoding="latin-1"
    )
    raw["probability"] = pd.to_numeric(raw["value"], errors="coerce")
    raw["invalid_prob"] = ~raw["probability"].between(0.0, 1.0).fillna(False)
    raw["p_a"] = raw["probability"].where(raw["answer_option"].eq("a"))
    raw["p_b"] = raw["probability"].where(raw["answer_option"].eq("b"))
    raw["new_or_update"] = raw["fcast_type"].isin(["0", "1"])
    # Reconstruct full forecast vectors (Year 4 reuses forecast_id across rows).
    keys = ["forecast_id", "ifp_id", "user_id", "timestamp"]
    groups = raw.groupby(keys, sort=False, dropna=False)
    meta_fields = ["fcast_date", "ctt", "cond", "team"]
    consistent = groups[meta_fields].nunique(dropna=False).le(1).all(axis=1)
    type_nunique = groups["fcast_type"].nunique(dropna=False)
    subs = groups.agg(
        fcast_date=("fcast_date", "first"),
        fcast_type=("fcast_type", "first"),
        only_new_or_update=("new_or_update", "all"),
        option_rows=("answer_option", "size"),
        p_a=("p_a", "first"),
        p_b=("p_b", "first"),
        invalid_prob=("invalid_prob", "any"),
        condition=("ctt", "first"),
        condition_group=("cond", "first"),
        team_id=("team", "first"),
    )
    mixed = type_nunique.gt(1)
    subs.loc[mixed & subs["only_new_or_update"], "fcast_type"] = "0/1"
    subs.loc[mixed & ~subs["only_new_or_update"], "fcast_type"] = "mixed"
    subs["valid_metadata"] = consistent
    subs["tournament_year"] = year
    subs = subs.reset_index()
    subs["timestamp"] = pd.to_datetime(subs["timestamp"], errors="coerce")
    subs["fcast_date"] = pd.to_datetime(
        subs["fcast_date"], errors="coerce"
    ).dt.normalize()
    subs = subs.merge(questions, on="ifp_id", how="left", validate="many_to_one")
    subs["date_agrees"] = subs["timestamp"].dt.normalize().eq(subs["fcast_date"])
    subs["valid_binary"] = (
        subs["valid_metadata"]
        & ~subs["invalid_prob"]
        & subs["option_rows"].eq(2)
        & (subs["p_a"] + subs["p_b"] - 1.0).abs().le(1e-6)
    ).fillna(False)
    year_stats = {
        "option_rows": int(len(raw)),
        "submissions": int(len(subs)),
        "forecasters": int(raw["user_id"].nunique()),
        "questions": int(raw["ifp_id"].nunique()),
        "user_ids": set(subs["user_id"].dropna()),
        "question_ids": set(subs["ifp_id"].dropna()),
    }
    binary = subs.loc[subs["is_binary_closed"].fillna(False)].copy()
    return binary, year_stats


def build_gjp_panel(
    raw_dir: str,
    *,
    snapshot_days: int = 7,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Verify GJP v1.0 inputs and construct a leak-free binary forecast panel.

    Retains each forecaster's latest active forecast strictly before
    `question_open_date + snapshot_days`, restricted to questions remaining open
    past that cutoff. Withdrawals (`fcast_type == '4'`) and ambiguous equal-time
    states are excluded.

    :param raw_dir: directory containing downloaded GJP v1.0 files
    :param snapshot_days: snapshot window length in calendar days after opening
    :return: tuple of `(panel_df, audit_summary)`
    """
    manifest = verify_gjp_manifest(raw_dir)
    questions = _load_gjp_questions(raw_dir)
    binary_frames: List[pd.DataFrame] = []
    all_users: set = set()
    all_questions: set = set()
    by_year: Dict[str, Dict[str, int]] = {}
    for year in range(1, 5):
        binary, stats_yr = _load_gjp_year(raw_dir, year, questions)
        binary_frames.append(binary)
        all_users |= stats_yr["user_ids"]
        all_questions |= stats_yr["question_ids"]
        by_year[str(year)] = {
            "option_rows": stats_yr["option_rows"],
            "submissions": stats_yr["submissions"],
            "forecasters": stats_yr["forecasters"],
            "questions": stats_yr["questions"],
        }
    subs = pd.concat(binary_frames, ignore_index=True)
    subs["cutoff"] = subs["date_start"] + pd.Timedelta(days=snapshot_days)
    eligible = (
        subs["user_id"].notna()
        & subs["date_closed"].notna()
        & subs["cutoff"].lt(subs["forecast_end"])
        & subs["date_agrees"]
        & subs["fcast_date"].ge(subs["date_start"])
        & subs["fcast_date"].lt(subs["cutoff"])
    )
    cand = subs.loc[eligible].copy()
    key = ["ifp_id", "user_id"]
    latest_ts = cand.groupby(key)["timestamp"].transform("max")
    latest = cand.loc[cand["timestamp"].eq(latest_ts)]
    state_cols = [
        "p_a",
        "fcast_type",
        "condition",
        "team_id",
        "tournament_year",
        "valid_binary",
    ]
    distinct = latest.drop_duplicates(subset=[*key, *state_cols])
    conflict = distinct.duplicated(subset=key, keep=False)
    unique = distinct.loc[~conflict]
    withdrawn = unique["fcast_type"].eq("4")
    usable = unique["valid_binary"] & unique["fcast_type"].isin(
        ["0", "1", "2", "0/1"]
    )
    clean = unique.loc[usable].copy()
    clean["outcome"] = clean["outcome"].eq("a").astype(int)
    clean["condition_group"] = clean["condition"].str[0]
    panel = clean.rename(
        columns={
            "user_id": "forecaster_id",
            "ifp_id": "question_id",
            "p_a": "probability",
            "timestamp": "forecast_time",
            "date_start": "question_open_date",
            "date_closed": "resolution_date",
        }
    )
    output_cols = [
        "forecaster_id",
        "question_id",
        "probability",
        "outcome",
        "forecast_time",
        "question_open_date",
        "resolution_date",
        "tournament_year",
        "condition",
        "condition_group",
        "team_id",
    ]
    panel = panel[output_cols].sort_values(
        ["question_open_date", "question_id", "forecaster_id"]
    )
    panel = panel.reset_index(drop=True)
    summary: Dict[str, Any] = {
        "snapshot_days": snapshot_days,
        "verified_files": len(manifest),
        "all_survey_forecasters": len(all_users),
        "all_survey_questions": len(all_questions),
        "closed_unconditional_binary_questions": int(
            questions["is_binary_closed"].sum()
        ),
        "panel_pairs": int(len(panel)),
        "panel_forecasters": int(panel["forecaster_id"].nunique()),
        "panel_questions": int(panel["question_id"].nunique()),
        "dropped_withdrawn_pairs": int(withdrawn.sum()),
        "dropped_conflicting_pairs": int(
            distinct.loc[conflict, key].drop_duplicates().shape[0]
        ),
        "by_year": by_year,
    }
    return panel, summary


def load_or_build_panel(
    data_dir: str,
    *,
    snapshot_days: int = 7,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load a cached derived GJP panel or build it from `data/raw/`.

    :param data_dir: project `data/` directory containing `raw/` and `derived/`
    :param snapshot_days: snapshot window length in calendar days
    :param force_rebuild: rebuild from raw files even if cached CSV exists
    :return: tuple of `(panel_df, audit_summary)`
    """
    raw_dir = os.path.join(data_dir, "raw")
    derived_dir = os.path.join(data_dir, "derived")
    panel_path = os.path.join(derived_dir, f"panel_{snapshot_days}d.csv")
    summary_path = os.path.join(derived_dir, f"audit_{snapshot_days}d.json")
    if (
        not force_rebuild
        and os.path.exists(panel_path)
        and os.path.exists(summary_path)
    ):
        panel = pd.read_csv(
            panel_path,
            dtype={
                "forecaster_id": "str",
                "question_id": "str",
                "condition": "str",
                "condition_group": "str",
                "team_id": "str",
            },
            parse_dates=["forecast_time", "question_open_date", "resolution_date"],
        )
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        return panel, summary
    panel, summary = build_gjp_panel(raw_dir, snapshot_days=snapshot_days)
    os.makedirs(derived_dir, exist_ok=True)
    panel.to_csv(panel_path, index=False, lineterminator="\n")
    with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    return panel, summary


# #############################################################################
# 2. Proper Scoring and Exact Murphy (1973) Decomposition (Milestone 2)
# #############################################################################


def compute_brier_score(
    probabilities: Sequence[float], outcomes: Sequence[int]
) -> float:
    """
    Compute mean binary Brier loss `(p - y)^2` on the `[0, 1]` scale.

    :param probabilities: forecast probabilities in `[0, 1]`
    :param outcomes: binary outcomes in `{0, 1}`
    :return: mean Brier score (lower is better)
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def murphy_decomposition(
    probabilities: Sequence[float],
    outcomes: Sequence[int],
    *,
    n_bins: Optional[int] = 10,
) -> Dict[str, float]:
    """
    Compute the Murphy (1973) partition of the binary Brier score.

    When `n_bins` is an integer, probabilities are grouped into equal-width bins
    on `[0, 1]` and represented by each bin's mean probability `p_bar_k`, so the
    identity `brier_binned == reliability - resolution + uncertainty` holds
    exactly. When `n_bins` is `None`, each distinct probability forms its own
    group and `brier == reliability - resolution + uncertainty` holds exactly.

    :param probabilities: forecast probabilities in `[0, 1]`
    :param outcomes: binary outcomes in `{0, 1}`
    :param n_bins: number of uniform bins on `[0, 1]`, or `None` for exact values
    :return: dictionary with `brier`, `brier_binned`, `reliability`,
        `resolution`, `uncertainty`, `discretization_gap`, and `n_obs`
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    n = len(p)
    if n == 0:
        raise ValueError("Cannot decompose an empty forecast sequence")
    y_bar = float(np.mean(y))
    brier = float(np.mean((p - y) ** 2))
    uncertainty = y_bar * (1.0 - y_bar)
    if n_bins is None:
        _, bin_ids = np.unique(p, return_inverse=True)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    reliability = 0.0
    resolution = 0.0
    p_binned = np.empty_like(p)
    for b in np.unique(bin_ids):
        mask = bin_ids == b
        n_k = int(np.sum(mask))
        p_k = float(np.mean(p[mask]))
        y_k = float(np.mean(y[mask]))
        p_binned[mask] = p_k
        reliability += (n_k / n) * (p_k - y_k) ** 2
        resolution += (n_k / n) * (y_k - y_bar) ** 2
    brier_binned = float(np.mean((p_binned - y) ** 2))
    return {
        "n_obs": n,
        "brier": brier,
        "brier_binned": brier_binned,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "discretization_gap": float(brier - brier_binned),
    }


def compute_crowd_excess(
    panel: pd.DataFrame, *, min_crowd: int = 10
) -> pd.DataFrame:
    """
    Score each forecast against the leave-one-out equal-weight crowd.

    Computes `excess = L(crowd_-j, y) - L(p_j, y)` so positive values indicate
    beating the peer crowd on the exact same question.

    :param panel: DataFrame with `forecaster_id`, `question_id`, `probability`,
        `outcome`
    :param min_crowd: minimum number of other forecasters required per question
    :return: filtered DataFrame with `brier`, `crowd_prob`, `crowd_brier`,
        and `excess`
    """
    probs = panel.groupby("question_id")["probability"]
    counts = probs.transform("size")
    totals = probs.transform("sum")
    eligible = counts > min_crowd
    df = panel.loc[eligible].copy()
    df["crowd_prob"] = (totals[eligible] - df["probability"]) / (
        counts[eligible] - 1
    )
    df["brier"] = (df["probability"] - df["outcome"]) ** 2
    df["crowd_brier"] = (df["crowd_prob"] - df["outcome"]) ** 2
    df["excess"] = df["crowd_brier"] - df["brier"]
    return df


# #############################################################################
# 3. Empirical Bayes, Effective N_eff, and Selection Correction (Milestone 3)
# #############################################################################


def estimate_effective_candidates(
    paired: pd.DataFrame,
    candidate_ids: Sequence[str],
    *,
    value_col: str = "excess",
    min_overlap: int = 5,
) -> Dict[str, float]:
    """
    Estimate effective independent candidates `N_eff` with finite-sample debiasing.

    Computes pairwise Pearson correlations `r_ij` over overlapping questions and
    subtracts the finite-sample variance floor `(1 - r_ij^2)^2 / (m_ij - 1)` from
    each `r_ij^2` so high-dimensional regimes (`N > n_questions`) do not
    spuriously shrink `N_eff`. Returns `N / (1 + (N - 1) * mean_r2_debiased)`,
    which equals `N` under independence and `1` when all candidates are identical.

    :param paired: output of `compute_crowd_excess()`
    :param candidate_ids: forecaster IDs defining the searched candidate pool
    :param value_col: column to correlate across forecasters (`'excess'`,
        `'probability'`, or `'brier'`)
    :param min_overlap: minimum shared questions required for a pairwise corr
    :return: dictionary with `n_nominal`, `n_eff`, `mean_pairwise_corr`, and
        `rms_corr`
    """
    n_nominal = len(candidate_ids)
    if n_nominal <= 1:
        return {
            "n_nominal": float(n_nominal),
            "n_eff": float(n_nominal),
            "mean_pairwise_corr": 0.0,
            "rms_corr": 0.0,
        }
    sub = paired.loc[paired["forecaster_id"].isin(candidate_ids)]
    pivot = sub.pivot(index="question_id", columns="forecaster_id", values=value_col)
    pivot = pivot.reindex(columns=list(candidate_ids))
    vals = pivot.to_numpy(dtype=float)
    obs = (~np.isnan(vals)).astype(float)
    overlap = obs.T @ obs
    corr = pivot.corr(min_periods=min_overlap).to_numpy(dtype=float)
    triu = np.triu_indices(n_nominal, k=1)
    m = overlap[triu]
    r = corr[triu]
    valid = (m >= min_overlap) & np.isfinite(r)
    if not np.any(valid):
        return {
            "n_nominal": float(n_nominal),
            "n_eff": float(n_nominal),
            "mean_pairwise_corr": 0.0,
            "rms_corr": 0.0,
        }
    m_v = m[valid]
    r_v = r[valid]
    r2_unbiased = r_v ** 2 - ((1.0 - r_v ** 2) ** 2) / np.maximum(m_v - 1.0, 1.0)
    mean_r2 = max(0.0, float(np.mean(r2_unbiased)))
    n_eff = n_nominal / (1.0 + (n_nominal - 1.0) * mean_r2)
    return {
        "n_nominal": float(n_nominal),
        "n_eff": float(np.clip(n_eff, 1.0, n_nominal)),
        "mean_pairwise_corr": float(np.mean(r_v)),
        "rms_corr": float(np.sqrt(mean_r2)),
    }


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """
    Compute Benjamini-Hochberg FDR-adjusted q-values.

    :param p_values: one-dimensional array of raw p-values
    :return: array of monotone BH q-values in `[0, 1]`
    """
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    q_ranked = ranked * m / np.arange(1, m + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_values = np.empty(m, dtype=float)
    q_values[order] = q_ranked
    return q_values


def studentized_bootstrap_max_t(
    paired: pd.DataFrame,
    candidate_ids: Sequence[str],
    t_stats: np.ndarray,
    *,
    alpha: float = 0.05,
    n_boot: int = 2000,
    min_boot_obs: int = 5,
    seed: int = 605,
) -> Tuple[np.ndarray, float]:
    """
    Compute correlation-aware max-t p-values via studentized question bootstrap.

    Resamples whole questions with replacement across all forecasters
    simultaneously and recomputes both numerator and standard error in each
    draw (Romano-Wolf / Hansen SPA style), preserving cross-forecaster
    correlation, loss skewness, denominator variability, and sparse coverage.

    :param paired: output of `compute_crowd_excess()`
    :param candidate_ids: ordered list of candidate IDs matching `t_stats`
    :param t_stats: observed one-sided t-statistics for each candidate
    :param alpha: family-wise significance level for the critical value
    :param n_boot: number of question-level bootstrap draws
    :param min_boot_obs: minimum resampled questions needed to score a draw
    :param seed: random seed for reproducibility
    :return: tuple of `(p_maxt_array, critical_value_c_alpha)`
    """
    sub = paired.loc[paired["forecaster_id"].isin(candidate_ids)]
    pivot = sub.pivot(index="question_id", columns="forecaster_id", values="excess")
    pivot = pivot.reindex(columns=list(candidate_ids))
    vals = pivot.to_numpy(dtype=float)
    obs = (~np.isnan(vals)).astype(float)
    means = np.nanmean(vals, axis=0)
    xc = np.where(np.isnan(vals), 0.0, vals - means)
    xc2 = xc * xc
    n_q = vals.shape[0]
    rng = np.random.default_rng(seed)
    # Draw question multiplicities via Multinomial(n_q, 1/n_q) for exact pairs bootstrap.
    weights = rng.multinomial(n_q, np.full(n_q, 1.0 / n_q), size=n_boot).astype(
        float
    )
    n_b = weights @ obs
    sum1 = weights @ xc
    sum2 = weights @ xc2
    valid = n_b >= min_boot_obs
    n_safe = np.where(valid, n_b, 2.0)
    mean_b = np.where(valid, sum1 / n_safe, 0.0)
    var_b = np.maximum(0.0, (sum2 - n_safe * mean_b * mean_b) / (n_safe - 1.0))
    se_b = np.sqrt(var_b / n_safe)
    boot_t = np.where(valid & (se_b > 1e-12), mean_b / np.where(se_b > 1e-12, se_b, 1.0), 0.0)
    max_t = np.max(boot_t, axis=1)
    p_maxt = (1.0 + np.sum(max_t[:, None] >= t_stats[None, :], axis=0)) / (
        1.0 + n_boot
    )
    crit = float(np.quantile(max_t, 1.0 - alpha))
    return p_maxt, crit


def fit_empirical_bayes_leaderboard(
    paired: pd.DataFrame,
    *,
    min_questions: int = 20,
    alpha: float = 0.05,
    n_boot: int = 2000,
    n_murphy_bins: int = 10,
    seed: int = 605,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Score candidates with Murphy decomposition, Empirical Bayes, and selection tests.

    Fits a DerSimonian-Laird random-effects model on paired excess performance
    (`d_bar_j ~ N(theta_j, s_j^2 / n_j)`, `theta_j ~ N(mu, tau^2)`) and computes
    selection-adjusted significance via nominal Bonferroni, `N_eff`-adjusted
    Bonferroni, BH-FDR, and studentized question-bootstrap max-t.

    :param paired: output of `compute_crowd_excess()`
    :param min_questions: minimum training questions per eligible candidate
    :param alpha: significance level for selection-adjusted tests
    :param n_boot: bootstrap draws for multiplier max-t inference
    :param n_murphy_bins: bin count for per-forecaster Murphy decomposition
    :param seed: random seed
    :return: tuple of `(leaderboard_df, meta_summary)`
    """
    rows = []
    for fid, grp in paired.groupby("forecaster_id", sort=True):
        n_q = len(grp)
        if n_q < min_questions:
            continue
        decomp = murphy_decomposition(
            grp["probability"].to_numpy(),
            grp["outcome"].to_numpy(),
            n_bins=n_murphy_bins,
        )
        ex = grp["excess"].to_numpy(dtype=float)
        mean_ex = float(np.mean(ex))
        sd_ex = float(np.std(ex, ddof=1)) if n_q > 1 else 0.0
        se_ex = sd_ex / np.sqrt(n_q)
        rows.append(
            {
                "forecaster_id": str(fid),
                "n_questions": n_q,
                "mean_brier": decomp["brier"],
                "reliability": decomp["reliability"],
                "resolution": decomp["resolution"],
                "uncertainty": decomp["uncertainty"],
                "mean_excess": mean_ex,
                "sd_excess": sd_ex,
                "se_excess": se_ex,
            }
        )
    lb = pd.DataFrame(rows)
    if lb.empty:
        return lb, {"candidate_count": 0}
    n_cand = len(lb)
    # DerSimonian-Laird random-effects variance decomposition.
    v_j = np.maximum(lb["se_excess"].to_numpy() ** 2, 1e-8)
    d_j = lb["mean_excess"].to_numpy()
    w0 = 1.0 / v_j
    mu_fe = float(np.sum(w0 * d_j) / np.sum(w0))
    q_stat = float(np.sum(w0 * (d_j - mu_fe) ** 2))
    df_q = max(n_cand - 1, 1)
    c_denom = float(np.sum(w0) - np.sum(w0 ** 2) / np.sum(w0))
    tau2 = max(0.0, (q_stat - df_q) / c_denom) if c_denom > 0.0 else 0.0
    i2 = max(0.0, (q_stat - df_q) / q_stat) if q_stat > 0.0 else 0.0
    w_re = 1.0 / (v_j + tau2)
    mu_hat = float(np.sum(w_re * d_j) / np.sum(w_re))
    shrink_w = tau2 / (tau2 + v_j)
    lb["eb_shrinkage_weight"] = shrink_w
    lb["eb_excess"] = shrink_w * d_j + (1.0 - shrink_w) * mu_hat
    lb["eb_se"] = np.sqrt(shrink_w * v_j)
    # One-sided paired t-test for H0: E[excess_j] <= 0 (no edge over crowd).
    se_safe = np.where(lb["se_excess"] > 0.0, lb["se_excess"], np.nan)
    t_stats = np.where(np.isfinite(se_safe), d_j / se_safe, 0.0)
    p_unadj = np.where(
        np.isfinite(se_safe),
        stats.t.sf(t_stats, df=lb["n_questions"].to_numpy() - 1),
        1.0,
    )
    eff = estimate_effective_candidates(
        paired, lb["forecaster_id"].tolist(), value_col="excess"
    )
    eff_prob = estimate_effective_candidates(
        paired, lb["forecaster_id"].tolist(), value_col="probability"
    )
    p_maxt, crit_maxt = studentized_bootstrap_max_t(
        paired, lb["forecaster_id"].tolist(), t_stats, alpha=alpha, n_boot=n_boot, seed=seed
    )
    lb["t_stat"] = t_stats
    lb["p_unadj"] = p_unadj
    lb["p_bonf"] = np.minimum(1.0, p_unadj * n_cand)
    lb["p_neff"] = np.minimum(1.0, p_unadj * eff["n_eff"])
    lb["q_bh"] = _benjamini_hochberg(p_unadj)
    lb["p_maxt"] = p_maxt
    lb["maxt_lower_bound"] = d_j - crit_maxt * lb["se_excess"].to_numpy()
    # Conservative Hoeffding union-bound penalty for paired loss in [-1, 1].
    lb["hoeffding_penalty"] = np.sqrt(
        2.0 * np.log(n_cand / alpha) / lb["n_questions"].to_numpy()
    )
    # Assign deterministic rankings.
    for col, score_col, asc in (
        ("raw_rank", "mean_brier", True),
        ("unpooled_rank", "mean_excess", False),
        ("eb_rank", "eb_excess", False),
    ):
        order = lb.sort_values(
            [score_col, "n_questions", "forecaster_id"],
            ascending=[asc, False, True],
        )
        lb.loc[order.index, col] = np.arange(1, n_cand + 1)
        lb[col] = lb[col].astype(int)
    lb = lb.sort_values("eb_rank").reset_index(drop=True)
    summary = {
        "candidate_count": n_cand,
        "n_eff": eff["n_eff"],
        "n_eff_prob": eff_prob["n_eff"],
        "mean_prob_corr": eff_prob["mean_pairwise_corr"],
        "mean_pairwise_corr": eff["mean_pairwise_corr"],
        "rms_excess_corr": eff["rms_corr"],
        "mu_hat": mu_hat,
        "tau": float(np.sqrt(tau2)),
        "tau2": float(tau2),
        "i2_skill_share": float(i2),
        "maxt_crit": crit_maxt,
        "n_sig_unadj": int((lb["p_unadj"] <= alpha).sum()),
        "n_sig_bh_fdr": int((lb["q_bh"] <= alpha).sum()),
        "n_sig_maxt": int((lb["p_maxt"] <= alpha).sum()),
        "n_sig_neff": int((lb["p_neff"] <= alpha).sum()),
        "n_sig_bonf": int((lb["p_bonf"] <= alpha).sum()),
    }
    return lb, summary


# #############################################################################
# 4. Condition-Stratified Chronological Evaluation & Persistence (Milestone 4)
# #############################################################################


def split_by_years(
    panel: pd.DataFrame,
    train_years: Sequence[int],
    test_years: Sequence[int],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a panel chronologically with zero question overlap or look-ahead.

    Retains training questions resolved strictly before the earliest opening
    date of the test years, and test questions opened on or after that date.

    :param panel: normalized forecast panel
    :param train_years: tournament years allowed in training
    :param test_years: tournament years allowed in testing
    :return: tuple of `(train_df, test_df)` with disjoint chronological questions
    """
    test_candidates = panel.loc[panel["tournament_year"].isin(test_years)]
    if test_candidates.empty:
        return panel.iloc[0:0].copy(), panel.iloc[0:0].copy()
    split_date = test_candidates["question_open_date"].min()
    train = panel.loc[
        panel["tournament_year"].isin(train_years)
        & panel["resolution_date"].lt(split_date)
    ].copy()
    test = test_candidates.loc[
        test_candidates["question_open_date"].ge(split_date)
    ].copy()
    # Explicitly guarantee zero question overlap across periods.
    overlap = set(train["question_id"]).intersection(set(test["question_id"]))
    if overlap:
        test = test.loc[~test["question_id"].isin(overlap)].copy()
    return train, test


def _bootstrap_mean_ci(
    values: np.ndarray, *, n_boot: int = 2000, seed: int = 605
) -> Tuple[float, float]:
    """
    Compute a two-sided 95% question-level percentile bootstrap CI for the mean.

    :param values: one-dimensional array of per-question paired differences
    :param n_boot: number of bootstrap resamples
    :param seed: random seed
    :return: `(ci_low, ci_high)`
    """
    if len(values) < 2:
        val = float(values[0]) if len(values) == 1 else np.nan
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = np.mean(values[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_chronological_split(
    panel: pd.DataFrame,
    train_years: Sequence[int],
    test_years: Sequence[int],
    *,
    condition_group: Optional[str] = None,
    min_questions: int = 20,
    min_crowd: int = 10,
    top_k_values: Sequence[int] = (1, 5, 10, 25),
    n_boot: int = 2000,
    seed: int = 605,
) -> Dict[str, Any]:
    """
    Run a condition-controlled chronological evaluation across Top-K cohorts.

    Trains raw, unpooled-excess, and Empirical Bayes rankings strictly on
    `train_years` and evaluates Top-K cohorts on `test_years` against a
    leave-cohort-out peer crowd from the same condition slice.

    :param panel: full normalized GJP panel
    :param train_years: training tournament years
    :param test_years: held-out test tournament years
    :param condition_group: optional GJP condition group (`'1'`, `'4'`, `'5'`)
    :param min_questions: minimum training questions to enter the candidate pool
    :param min_crowd: minimum peer crowd size per question
    :param top_k_values: cohort sizes `K` to evaluate out of sample
    :param n_boot: bootstrap resamples for uncertainty intervals
    :param seed: random seed
    :return: dictionary with `leaderboard`, `train_summary`, `policy_table`,
        and `persistence`
    """
    scoped = (
        panel.loc[panel["condition_group"].eq(condition_group)].copy()
        if condition_group is not None
        else panel.copy()
    )
    train_raw, test_raw = split_by_years(scoped, train_years, test_years)
    train_paired = compute_crowd_excess(train_raw, min_crowd=min_crowd)
    lb, train_summary = fit_empirical_bayes_leaderboard(
        train_paired,
        min_questions=min_questions,
        n_boot=n_boot,
        seed=seed,
    )
    test_q = (
        test_raw[["question_id", "outcome"]]
        .drop_duplicates("question_id")
        .set_index("question_id")
    )
    # Require peer crowd availability in test.
    q_counts = test_raw.groupby("question_id")["probability"].size()
    valid_q = q_counts[q_counts > min_crowd].index
    test_eval = test_raw.loc[test_raw["question_id"].isin(valid_q)].copy()
    test_q = test_q.loc[valid_q]
    n_test_q = len(test_q)
    # Evaluate all-peer crowd baseline.
    all_crowd_p = test_eval.groupby("question_id")["probability"].mean()
    all_crowd_brier = float(((all_crowd_p - test_q["outcome"]) ** 2).mean())
    policy_rows: List[Dict[str, Any]] = [
        {
            "method": "peer_crowd",
            "top_k": 0,
            "active_members": int(test_eval["forecaster_id"].nunique()),
            "covered_questions": n_test_q,
            "coverage_rate": 1.0,
            "cohort_brier": all_crowd_brier,
            "peer_crowd_brier": all_crowd_brier,
            "mean_excess_vs_crowd": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "policy_brier_with_fallback": all_crowd_brier,
        }
    ]
    for method, rank_col in (
        ("raw", "raw_rank"),
        ("unpooled", "unpooled_rank"),
        ("eb", "eb_rank"),
    ):
        ordered_ids = lb.sort_values(rank_col)["forecaster_id"].tolist()
        for k in top_k_values:
            selected = set(ordered_ids[:k])
            sel_df = test_eval.loc[test_eval["forecaster_id"].isin(selected)]
            peer_df = test_eval.loc[~test_eval["forecaster_id"].isin(selected)]
            peer_p = peer_df.groupby("question_id")["probability"].mean()
            sel_p = sel_df.groupby("question_id")["probability"].mean()
            covered = sel_p.index.intersection(peer_p.index)
            n_cov = len(covered)
            if n_cov > 0:
                y_cov = test_q.loc[covered, "outcome"]
                sel_loss = (sel_p.loc[covered] - y_cov) ** 2
                peer_loss = (peer_p.loc[covered] - y_cov) ** 2
                diffs = (peer_loss - sel_loss).to_numpy(dtype=float)
                ci_lo, ci_hi = _bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)
                cohort_brier = float(sel_loss.mean())
                peer_brier = float(peer_loss.mean())
                mean_ex = float(np.mean(diffs))
            else:
                cohort_brier = np.nan
                peer_brier = np.nan
                mean_ex = np.nan
                ci_lo, ci_hi = np.nan, np.nan
            # Policy Brier with peer-crowd fallback on uncovered questions.
            policy_p = sel_p.reindex(test_q.index).fillna(peer_p)
            policy_brier = float(((policy_p - test_q["outcome"]) ** 2).mean())
            policy_rows.append(
                {
                    "method": method,
                    "top_k": k,
                    "active_members": int(sel_df["forecaster_id"].nunique()),
                    "covered_questions": n_cov,
                    "coverage_rate": n_cov / n_test_q if n_test_q else 0.0,
                    "cohort_brier": cohort_brier,
                    "peer_crowd_brier": peer_brier,
                    "mean_excess_vs_crowd": mean_ex,
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "policy_brier_with_fallback": policy_brier,
                }
            )
    # Persistence and skill-prediction MSE on returners.
    test_paired = compute_crowd_excess(test_eval, min_crowd=min_crowd)
    test_agg = test_paired.groupby("forecaster_id").agg(
        test_questions=("question_id", "size"),
        test_brier=("brier", "mean"),
        test_excess=("excess", "mean"),
    )
    ret = lb.merge(test_agg, on="forecaster_id", how="inner")
    ret = ret.loc[ret["test_questions"] >= min_questions].copy()
    if len(ret) >= 3:
        rho, p_rho = stats.spearmanr(ret["mean_excess"], ret["test_excess"])
        rng = np.random.default_rng(seed)
        r_idx = rng.integers(0, len(ret), size=(n_boot, len(ret)))
        x_arr = ret["mean_excess"].to_numpy()
        y_arr = ret["test_excess"].to_numpy()
        boot_rhos = [
            stats.spearmanr(x_arr[row], y_arr[row]).statistic for row in r_idx
        ]
        rho_lo, rho_hi = np.nanpercentile(boot_rhos, [2.5, 97.5])
        mse_unpooled = float(np.mean((ret["mean_excess"] - ret["test_excess"]) ** 2))
        mse_eb = float(np.mean((ret["eb_excess"] - ret["test_excess"]) ** 2))
        mu_hat = train_summary["mu_hat"]
        mse_const = float(np.mean((mu_hat - ret["test_excess"]) ** 2))
    else:
        rho, p_rho, rho_lo, rho_hi = np.nan, np.nan, np.nan, np.nan
        mse_unpooled, mse_eb, mse_const = np.nan, np.nan, np.nan
    return {
        "train_years": list(train_years),
        "test_years": list(test_years),
        "condition_group": condition_group or "all",
        "n_train_questions": int(train_paired["question_id"].nunique()),
        "n_test_questions": n_test_q,
        "train_summary": train_summary,
        "leaderboard": lb,
        "policy_table": pd.DataFrame(policy_rows),
        "returners": ret,
        "persistence": {
            "n_returners": int(len(ret)),
            "spearman_rho": float(rho) if pd.notna(rho) else np.nan,
            "spearman_p": float(p_rho) if pd.notna(p_rho) else np.nan,
            "spearman_ci_low": float(rho_lo) if pd.notna(rho_lo) else np.nan,
            "spearman_ci_high": float(rho_hi) if pd.notna(rho_hi) else np.nan,
            "mse_unpooled_excess": mse_unpooled,
            "mse_eb_excess": mse_eb,
            "mse_constant_mean": mse_const,
        },
    }


def evaluate_persistence_by_condition(
    panel: pd.DataFrame,
    train_years: Sequence[int],
    test_years: Sequence[int],
    *,
    min_questions: int = 20,
    min_crowd: int = 10,
) -> pd.DataFrame:
    """
    Decompose returner rank persistence by Superforecaster (Cond 5) status.

    Exposes how much of the pooled persistence correlation comes from mixing
    facilitated Superteams with non-Superteam participants (Simpson's paradox).

    :param panel: full normalized GJP panel
    :param train_years: training tournament years
    :param test_years: held-out test tournament years
    :param min_questions: minimum questions per period for returners
    :param min_crowd: minimum peer crowd size per question
    :return: DataFrame summarizing persistence overall and within each stratum
    """
    train_raw, test_raw = split_by_years(panel, train_years, test_years)
    train_p = compute_crowd_excess(train_raw, min_crowd=min_crowd)
    test_p = compute_crowd_excess(test_raw, min_crowd=min_crowd)
    tr_agg = train_p.groupby("forecaster_id").agg(
        tr_n=("question_id", "size"),
        tr_excess=("excess", "mean"),
        tr_super=("condition_group", lambda s: "5" in set(s)),
    )
    te_agg = test_p.groupby("forecaster_id").agg(
        te_n=("question_id", "size"),
        te_excess=("excess", "mean"),
        te_super=("condition_group", lambda s: "5" in set(s)),
    )
    ret = tr_agg.join(te_agg, how="inner")
    ret = ret.loc[(ret["tr_n"] >= min_questions) & (ret["te_n"] >= min_questions)]
    strata = [
        ("All returners (pooled)", ret),
        ("Never Superteam", ret.loc[~ret["tr_super"] & ~ret["te_super"]]),
        ("Always Superteam (Cond 5)", ret.loc[ret["tr_super"] & ret["te_super"]]),
        ("Promoted to Superteam", ret.loc[~ret["tr_super"] & ret["te_super"]]),
    ]
    rows = []
    for label, grp in strata:
        if len(grp) >= 3:
            rho, p_val = stats.spearmanr(grp["tr_excess"], grp["te_excess"])
        else:
            rho, p_val = np.nan, np.nan
        rows.append(
            {
                "stratum": label,
                "n_returners": int(len(grp)),
                "spearman_rho": float(rho) if pd.notna(rho) else np.nan,
                "p_value": float(p_val) if pd.notna(p_val) else np.nan,
                "mean_train_excess": float(grp["tr_excess"].mean())
                if len(grp)
                else np.nan,
                "mean_test_excess": float(grp["te_excess"].mean())
                if len(grp)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


# #############################################################################
# 5. Synthetic Selection Optimism & Detection Power Simulator
# #############################################################################


def simulate_selection_and_power(
    pool_sizes: Sequence[int] = (1, 10, 100, 500),
    history_lengths: Sequence[int] = (20, 50, 100, 200),
    *,
    skill_sd: float = 0.0,
    shared_error_fraction: float = 0.0,
    base_noise_sd: float = 0.14,
    n_reps: int = 500,
    alpha: float = 0.05,
    n_boot: int = 250,
    seed: int = 605,
) -> pd.DataFrame:
    """
    Simulate selection optimism, paired-excess FPR, and skill-detection power.

    True event probabilities are drawn uniformly on `[0.30, 0.70]`. Candidate
    `j` has true expected Brier excess `delta_j ~ N(0, skill_sd^2)` relative to
    the baseline peer (`sigma_j^2 = clip(base_noise_sd^2 - delta_j, 0.001, 0.03)`),
    with symmetric zero-mean uniform forecast errors so `p_{j,i}` stays strictly
    in `(0, 1)` without clipping distortion. On a fraction `shared_error_fraction`
    of questions, all candidates share the same error direction.

    :param pool_sizes: candidate pool sizes `N` to sweep
    :param history_lengths: resolved training question counts `n` to sweep
    :param skill_sd: true between-forecaster skill SD on the 0-1 Brier scale
        (`0.0` = pure luck null)
    :param shared_error_fraction: fraction of questions with shared candidate
        error direction in `[0, 1]`
    :param base_noise_sd: baseline forecast error SD (controls noise level)
    :param n_reps: Monte Carlo repetitions per `(N, n)` cell
    :param alpha: significance level for unadjusted, Bonferroni, and max-t tests
    :param n_boot: question-bootstrap draws per repetition for max-t test
    :param seed: random seed
    :return: tidy DataFrame with optimism, true winner skill, and rejection rates
    """
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    max_pool = max(pool_sizes)
    base_var = base_noise_sd ** 2
    for n_q in history_lengths:
        train_gains = {n_c: np.empty(n_reps) for n_c in pool_sizes}
        true_gains = {n_c: np.empty(n_reps) for n_c in pool_sizes}
        rej_unadj = {n_c: np.empty(n_reps) for n_c in pool_sizes}
        rej_bonf = {n_c: np.empty(n_reps) for n_c in pool_sizes}
        rej_maxt = {n_c: np.empty(n_reps) for n_c in pool_sizes}
        for rep in range(n_reps):
            # Generate true skill profile delta_j (Brier advantage over baseline).
            if skill_sd > 0.0:
                delta = rng.normal(0.0, skill_sd, size=max_pool)
                sigma2 = np.clip(base_var - delta, 0.001, 0.030)
                true_adv = base_var - sigma2
            else:
                sigma2 = np.full(max_pool, base_var)
                true_adv = np.zeros(max_pool)
            half_width = np.sqrt(3.0 * sigma2)
            # Generate n_q events and shared/private forecast errors.
            q_true = rng.uniform(0.30, 0.70, size=(n_q, 1))
            y = rng.binomial(1, q_true).astype(float)
            u_priv = rng.uniform(-1.0, 1.0, size=(n_q, max_pool))
            if shared_error_fraction > 0.0:
                u_shared = rng.uniform(-1.0, 1.0, size=(n_q, 1))
                is_shared = rng.random((n_q, 1)) < shared_error_fraction
                u = np.where(is_shared, u_shared, u_priv)
            else:
                u = u_priv
            probs = q_true + u * half_width[None, :]
            losses = (probs - y) ** 2
            # Draw question multiplicities once per rep for nested pools.
            weights = rng.multinomial(
                n_q, np.full(n_q, 1.0 / n_q), size=n_boot
            ).astype(float)
            for n_c in pool_sizes:
                sub_loss = losses[:, :n_c]
                sub_adv = true_adv[:n_c]
                if n_c == 1:
                    # Compare against true Bayes optimal + base_var expectation.
                    excess = (q_true * (1.0 - q_true) + base_var) - sub_loss
                    mean_ex = excess.mean(axis=0)
                    se_ex = excess.std(axis=0, ddof=1) / np.sqrt(n_q)
                    winner = 0
                    true_rel = 0.0
                else:
                    # Paired excess over leave-one-out mean peer loss (exact 0 under H0).
                    row_sum = sub_loss.sum(axis=1, keepdims=True)
                    peer_mean_loss = (row_sum - sub_loss) / (n_c - 1)
                    excess = peer_mean_loss - sub_loss
                    mean_ex = excess.mean(axis=0)
                    se_ex = excess.std(axis=0, ddof=1) / np.sqrt(n_q)
                    winner = int(np.argmax(mean_ex))
                    peer_true_adv = (np.sum(sub_adv) - sub_adv[winner]) / (n_c - 1)
                    true_rel = float(sub_adv[winner] - peer_true_adv)
                train_gains[n_c][rep] = float(mean_ex[winner])
                true_gains[n_c][rep] = true_rel
                t_all = np.where(se_ex > 0.0, mean_ex / se_ex, 0.0)
                t_win = float(t_all[winner])
                p_win = float(stats.t.sf(t_win, df=n_q - 1))
                rej_unadj[n_c][rep] = float(p_win <= alpha)
                rej_bonf[n_c][rep] = float(p_win <= alpha / n_c)
                # Studentized question-level pairs bootstrap max-t test.
                xc = excess - mean_ex[None, :]
                mean_b = (weights @ xc) / n_q
                sum2_b = weights @ (xc * xc)
                var_b = np.maximum(0.0, (sum2_b - n_q * mean_b * mean_b) / (n_q - 1))
                se_b = np.sqrt(var_b / n_q)
                boot_t = np.where(
                    se_b > 1e-12, mean_b / np.where(se_b > 1e-12, se_b, 1.0), 0.0
                )
                max_t_boot = np.max(boot_t, axis=1)
                p_maxt = (1.0 + np.sum(max_t_boot >= t_win)) / (1.0 + n_boot)
                rej_maxt[n_c][rep] = float(p_maxt <= alpha)
        for n_c in pool_sizes:
            mean_train = float(np.mean(train_gains[n_c]))
            mean_true = float(np.mean(true_gains[n_c]))
            rows.append(
                {
                    "skill_sd": skill_sd,
                    "shared_error_fraction": shared_error_fraction,
                    "candidates": n_c,
                    "training_questions": n_q,
                    "mean_apparent_gain": mean_train,
                    "mean_true_winner_gain": mean_true,
                    "mean_selection_optimism": mean_train - mean_true,
                    "winner_beats_median_rate": float(
                        np.mean(true_gains[n_c] > 0.0)
                    ),
                    "unadj_reject_rate": float(np.mean(rej_unadj[n_c])),
                    "bonf_reject_rate": float(np.mean(rej_bonf[n_c])),
                    "maxt_reject_rate": float(np.mean(rej_maxt[n_c])),
                }
            )
    return pd.DataFrame(rows)


# #############################################################################
# 6. Clean Plotting Helpers
# #############################################################################


def plot_murphy_scatter(
    leaderboard: pd.DataFrame,
    *,
    title: str = "Murphy Decomposition: Resolution vs. Reliability",
    highlight_ids: Optional[Iterable[str]] = None,
) -> plt.Figure:
    """
    Plot forecaster resolution against reliability with Brier skill color.

    :param leaderboard: output DataFrame from `fit_empirical_bayes_leaderboard()`
    :param title: figure title
    :param highlight_ids: optional forecaster IDs to annotate
    :return: matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    sc = ax.scatter(
        leaderboard["reliability"],
        leaderboard["resolution"],
        c=leaderboard["eb_excess"],
        cmap="viridis",
        s=np.clip(leaderboard["n_questions"] * 0.9, 18, 140),
        alpha=0.75,
        edgecolors="white",
        linewidth=0.4,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Empirical Bayes excess vs. crowd")
    if highlight_ids:
        hi = leaderboard.loc[leaderboard["forecaster_id"].isin(list(highlight_ids))]
        x_mid = float(leaderboard["reliability"].max()) * 0.65
        for idx, (_, row) in enumerate(hi.iterrows()):
            dx, ha = (-8, "right") if row["reliability"] > x_mid else (8, "left")
            dy = 8 if idx % 2 == 0 else -12
            ax.annotate(
                f"ID {row['forecaster_id']} (n={int(row['n_questions'])})",
                (row["reliability"], row["resolution"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=8.5,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.7},
            )
    ax.set_xlabel("Reliability (calibration error, lower is better)")
    ax.set_ylabel("Resolution (discrimination, higher is better)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_selection_leaderboard(
    leaderboard: pd.DataFrame,
    summary: Dict[str, Any],
    *,
    top_n: int = 15,
    title: str = "Raw Excess vs. Empirical Bayes Shrinkage & Max-t Lower Bound",
) -> plt.Figure:
    """
    Compare unpooled excess, EB posterior mean, and max-t lower bound for top ranks.

    :param leaderboard: output DataFrame from `fit_empirical_bayes_leaderboard()`
    :param summary: summary dict from `fit_empirical_bayes_leaderboard()`
    :param top_n: number of top unpooled candidates to display
    :param title: figure title
    :return: matplotlib Figure
    """
    top = leaderboard.sort_values("unpooled_rank").head(top_n).iloc[::-1]
    y_pos = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.scatter(
        top["mean_excess"],
        y_pos,
        color="#d95f02",
        label="Unpooled excess (raw vs. crowd)",
        zorder=4,
        s=45,
    )
    ax.scatter(
        top["eb_excess"],
        y_pos,
        color="#1b9e77",
        marker="s",
        label="Empirical Bayes posterior mean",
        zorder=5,
        s=45,
    )
    ax.hlines(
        y_pos,
        top["maxt_lower_bound"],
        top["mean_excess"],
        color="#7570b3",
        alpha=0.7,
        linewidth=2.0,
        label="95% simultaneous max-t lower bound",
    )
    labels = [
        f"ID {r['forecaster_id']} (n={int(r['n_questions'])})"
        for _, r in top.iterrows()
    ]
    ax.set_yticks(y_pos, labels=labels)
    ax.set_xlabel("Paired Brier excess over peer crowd (positive = better)")
    ax.set_title(
        f"{title}\n"
        f"(N={summary['candidate_count']}, N_eff={summary['n_eff']:.1f}, "
        f"tau={summary['tau']:.4f}, max-t survivors={summary['n_sig_maxt']})"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_optimism_and_power(
    null_df: pd.DataFrame,
    power_df: pd.DataFrame,
    *,
    title: str = "Selection Optimism Under Null vs. Detection Power Under Real Skill",
) -> plt.Figure:
    """
    Plot winner optimism (left) and max-t detection power vs. history length (right).

    :param null_df: `simulate_selection_and_power()` output with `skill_sd == 0`
    :param power_df: `simulate_selection_and_power()` output with `skill_sd > 0`
    :param title: overall figure title
    :return: matplotlib Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    colors = ["#01665e", "#2166ac", "#b2182b", "#762a83"]
    # Panel 1: Winner optimism under equal ability.
    for color, n_q in zip(colors, sorted(null_df["training_questions"].unique())):
        sub = null_df.loc[null_df["training_questions"] == n_q].sort_values(
            "candidates"
        )
        axes[0].plot(
            sub["candidates"],
            sub["mean_selection_optimism"] * 100.0,
            marker="o",
            color=color,
            linewidth=1.8,
            label=f"n = {n_q} questions",
        )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Candidates searched (N)")
    axes[0].set_ylabel("Apparent Brier gain (Brier points, x100)")
    axes[0].set_title("Pure Luck (skill SD = 0): Winner Optimism")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].spines[["top", "right"]].set_visible(False)
    # Panel 2: Power of max-t test vs. resolved questions.
    skill_sd = float(power_df["skill_sd"].iloc[0])
    for color, n_c in zip(colors, sorted(power_df["candidates"].unique())):
        sub = power_df.loc[power_df["candidates"] == n_c].sort_values(
            "training_questions"
        )
        axes[1].plot(
            sub["training_questions"],
            sub["maxt_reject_rate"] * 100.0,
            marker="s",
            color=color,
            linewidth=1.8,
            label=f"N = {n_c} candidates",
        )
    axes[1].axhline(80.0, color="#444444", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("Resolved training questions (n)")
    axes[1].set_ylabel("Max-t detection power (%)")
    axes[1].set_title(f"Real Skill (tau = {skill_sd:.3f}): Power vs. Track Record")
    axes[1].set_ylim(0.0, 105.0)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig
