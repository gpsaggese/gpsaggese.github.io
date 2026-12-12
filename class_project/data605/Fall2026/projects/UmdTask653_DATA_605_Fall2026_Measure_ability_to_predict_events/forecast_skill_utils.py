"""Core utilities for measuring forecasting skill vs. luck and selection."""

import hashlib
import json
import logging
import os
import re
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.special as sp
import scipy.stats as stats

try:
    import helpers.hnotebook as hnotebo
except ImportError:
    hnotebo = None

_LOG = logging.getLogger(__name__)

_GJP_METADATA_URL = (
    "https://dataverse.harvard.edu/api/datasets/:persistentId/versions/1.0"
    "?persistentId=doi:10.7910/DVN/BPCDH5"
)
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
    """Wire a notebook logger into this module's logger."""
    if hnotebo is not None:
        hnotebo.init_loggers(notebook_log, utils_log=_LOG)
    else:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# ---------------------------------------------------------------------------
# 1. GJP v1.0 Ingestion, Verification, and Leak-Free Panel Builder
# ---------------------------------------------------------------------------


def _gjp_urls() -> Dict[str, str]:
    urls = {"dataverse-v1.0.json": _GJP_METADATA_URL}
    for fid, name in _GJP_SOURCE_FILES.items():
        suffix = "?format=original" if name.startswith("survey_fcasts.") else ""
        urls[name] = f"https://dataverse.harvard.edu/api/access/datafile/{fid}{suffix}"
    return urls


def download_gjp_raw(
    raw_dir: str, *, overwrite: bool = False, verify: bool = True
) -> Dict[str, Dict[str, Any]]:
    """Download missing GJP v1.0 files atomically and verify sizes/MD5s."""
    os.makedirs(raw_dir, exist_ok=True)
    for name, url in _gjp_urls().items():
        dst = os.path.join(raw_dir, name)
        if os.path.exists(dst) and not overwrite:
            continue
        _LOG.info("Downloading '%s' from Harvard Dataverse...", name)
        tmp = dst + ".part"
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
        except Exception:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
    return verify_gjp_manifest(raw_dir) if verify else {}


def verify_gjp_manifest(raw_dir: str) -> Dict[str, Dict[str, Any]]:
    """Validate GJP v1.0 raw files against Dataverse metadata sizes and MD5s."""
    with open(os.path.join(raw_dir, "dataverse-v1.0.json"), encoding="utf-8") as f:
        version = json.load(f)["data"]
    if (version["versionNumber"], version["versionMinorNumber"]) != (1, 0):
        raise ValueError("Expected Harvard Dataverse dataset version 1.0")
    manifest: Dict[str, Dict[str, Any]] = {}
    for entry in version["files"]:
        src = entry["dataFile"]
        fid = src["id"]
        if fid not in _GJP_SOURCE_FILES:
            continue
        name = _GJP_SOURCE_FILES[fid]
        size_key = "originalFileSize" if name.startswith("survey_fcasts.") else "filesize"
        path = os.path.join(raw_dir, name)
        with open(path, "rb") as f:
            md5 = hashlib.file_digest(f, "md5").hexdigest()
        size = os.path.getsize(path)
        if size != src[size_key] or md5 != src["checksum"]["value"].lower():
            raise ValueError(f"Checksum or size mismatch for {name}")
        manifest[name] = {"file_id": fid, "bytes": size, "md5": md5}
    if len(manifest) != len(_GJP_SOURCE_FILES):
        raise ValueError("Missing one or more required GJP v1.0 source files")
    return manifest


def _load_gjp_questions(raw_dir: str) -> pd.DataFrame:
    cols = [
        "ifp_id", "q_status", "q_type", "n_opts", "outcome",
        "date_start", "date_suspend", "date_to_close", "date_closed", "short_title",
    ]
    q = pd.read_csv(os.path.join(raw_dir, "ifps.csv"), usecols=cols, dtype="string", encoding="latin-1")
    if q["ifp_id"].isna().any() or not q["ifp_id"].is_unique:
        raise ValueError("Question IDs must be non-null and unique")
    for col in ("date_start", "date_suspend", "date_to_close", "date_closed"):
        q[col] = pd.to_datetime(q[col], format="mixed", errors="coerce").dt.normalize()
    q["forecast_end"] = q[["date_suspend", "date_to_close", "date_closed"]].min(axis=1)
    q["is_binary_closed"] = (
        q["q_status"].eq("closed") & q["q_type"].eq("0")
        & q["n_opts"].eq("2") & q["outcome"].isin(["a", "b"])
    )
    return q


def _load_gjp_year(raw_dir: str, year: int, questions: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    raw = pd.read_csv(
        os.path.join(raw_dir, f"survey_fcasts.yr{year}.csv"), dtype="string", encoding="latin-1"
    )
    raw["probability"] = pd.to_numeric(raw["value"], errors="coerce")
    raw["invalid_prob"] = ~raw["probability"].between(0.0, 1.0).fillna(False)
    raw["p_a"] = raw["probability"].where(raw["answer_option"].eq("a"))
    raw["p_b"] = raw["probability"].where(raw["answer_option"].eq("b"))
    raw["new_or_update"] = raw["fcast_type"].isin(["0", "1"])
    keys = ["forecast_id", "ifp_id", "user_id", "timestamp"]
    grp = raw.groupby(keys, sort=False, dropna=False)
    consistent = grp[["fcast_date", "ctt", "cond", "team"]].nunique(dropna=False).le(1).all(axis=1)
    type_n = grp["fcast_type"].nunique(dropna=False)
    subs = grp.agg(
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
    mixed = type_n.gt(1)
    subs.loc[mixed & subs["only_new_or_update"], "fcast_type"] = "0/1"
    subs.loc[mixed & ~subs["only_new_or_update"], "fcast_type"] = "mixed"
    subs["valid_metadata"] = consistent
    subs["tournament_year"] = year
    subs = subs.reset_index()
    subs["timestamp"] = pd.to_datetime(subs["timestamp"], errors="coerce")
    subs["fcast_date"] = pd.to_datetime(subs["fcast_date"], errors="coerce").dt.normalize()
    subs = subs.merge(questions, on="ifp_id", how="left", validate="many_to_one")
    subs["date_agrees"] = subs["timestamp"].dt.normalize().eq(subs["fcast_date"])
    subs["valid_binary"] = (
        subs["valid_metadata"] & ~subs["invalid_prob"]
        & subs["option_rows"].eq(2) & (subs["p_a"] + subs["p_b"] - 1.0).abs().le(1e-6)
    ).fillna(False)
    yr_stats = {
        "user_ids": set(subs["user_id"].dropna()),
        "question_ids": set(subs["ifp_id"].dropna()),
    }
    return subs.loc[subs["is_binary_closed"].fillna(False)].copy(), yr_stats


def build_gjp_panel(raw_dir: str, *, snapshot_days: int = 7) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Verify GJP v1.0 inputs and construct a leak-free binary forecast panel."""
    manifest = verify_gjp_manifest(raw_dir)
    questions = _load_gjp_questions(raw_dir)
    frames, all_users, all_qs = [], set(), set()
    for year in range(1, 5):
        binary, st = _load_gjp_year(raw_dir, year, questions)
        frames.append(binary)
        all_users |= st["user_ids"]
        all_qs |= st["question_ids"]
    subs = pd.concat(frames, ignore_index=True)
    subs["cutoff"] = subs["date_start"] + pd.Timedelta(days=snapshot_days)
    eligible = (
        subs["user_id"].notna() & subs["date_closed"].notna()
        & subs["cutoff"].lt(subs["forecast_end"]) & subs["date_agrees"]
        & subs["fcast_date"].ge(subs["date_start"]) & subs["fcast_date"].lt(subs["cutoff"])
    )
    cand = subs.loc[eligible]
    key = ["ifp_id", "user_id"]
    latest = cand.loc[cand["timestamp"].eq(cand.groupby(key)["timestamp"].transform("max"))]
    state_cols = ["p_a", "fcast_type", "condition", "team_id", "tournament_year", "valid_binary"]
    distinct = latest.drop_duplicates(subset=[*key, *state_cols])
    conflict = distinct.duplicated(subset=key, keep=False)
    unique = distinct.loc[~conflict]
    withdrawn = unique["fcast_type"].eq("4")
    clean = unique.loc[unique["valid_binary"] & unique["fcast_type"].isin(["0", "1", "2", "0/1"])].copy()
    clean["outcome"] = clean["outcome"].eq("a").astype(int)
    clean["condition_group"] = clean["condition"].str[0]
    panel = clean.rename(columns={
        "user_id": "forecaster_id", "ifp_id": "question_id", "p_a": "probability",
        "timestamp": "forecast_time", "date_start": "question_open_date", "date_closed": "resolution_date",
    })[[
        "forecaster_id", "question_id", "probability", "outcome", "forecast_time",
        "question_open_date", "resolution_date", "tournament_year", "condition",
        "condition_group", "team_id",
    ]].sort_values(["question_open_date", "question_id", "forecaster_id"]).reset_index(drop=True)
    audit = {
        "snapshot_days": snapshot_days,
        "verified_files": len(manifest),
        "all_survey_forecasters": len(all_users),
        "all_survey_questions": len(all_qs),
        "closed_unconditional_binary_questions": int(questions["is_binary_closed"].sum()),
        "panel_pairs": int(len(panel)),
        "panel_forecasters": int(panel["forecaster_id"].nunique()),
        "panel_questions": int(panel["question_id"].nunique()),
        "dropped_withdrawn_pairs": int(withdrawn.sum()),
        "dropped_conflicting_pairs": int(distinct.loc[conflict, key].drop_duplicates().shape[0]),
    }
    return panel, audit


def load_or_build_panel(
    data_dir: str, *, snapshot_days: int = 7, force_rebuild: bool = False, auto_download: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load cached derived GJP panel or auto-download, verify, and build it."""
    raw_dir, derived_dir = os.path.join(data_dir, "raw"), os.path.join(data_dir, "derived")
    panel_path = os.path.join(derived_dir, f"panel_{snapshot_days}d.csv")
    audit_path = os.path.join(derived_dir, f"audit_{snapshot_days}d.json")
    if not force_rebuild and os.path.exists(panel_path) and os.path.exists(audit_path):
        panel = pd.read_csv(
            panel_path,
            dtype={c: "str" for c in ("forecaster_id", "question_id", "condition", "condition_group", "team_id")},
            parse_dates=["forecast_time", "question_open_date", "resolution_date"],
        )
        with open(audit_path, encoding="utf-8") as f:
            return panel, json.load(f)
    missing = [n for n in _gjp_urls() if not os.path.exists(os.path.join(raw_dir, n))]
    if missing and auto_download:
        download_gjp_raw(raw_dir, overwrite=False, verify=True)
    panel, audit = build_gjp_panel(raw_dir, snapshot_days=snapshot_days)
    os.makedirs(derived_dir, exist_ok=True)
    panel.to_csv(panel_path, index=False, lineterminator="\n")
    with open(audit_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, indent=2)
        f.write("\n")
    return panel, audit


# ---------------------------------------------------------------------------
# 2. Proper Scoring, Murphy (1973) Decomposition, and Crowd Excess
# ---------------------------------------------------------------------------


def compute_brier_score(probabilities: Sequence[float], outcomes: Sequence[int]) -> float:
    """Compute mean binary Brier loss `(p - y)^2` on `[0, 1]`."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def murphy_decomposition(
    probabilities: Sequence[float], outcomes: Sequence[int], *, n_bins: Optional[int] = 10
) -> Dict[str, float]:
    """Compute exact Murphy (1973) partition: `brier_binned = rel - res + unc`."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    n = len(p)
    if n == 0:
        raise ValueError("Cannot decompose an empty forecast sequence")
    y_bar, brier = float(np.mean(y)), float(np.mean((p - y) ** 2))
    if n_bins is None:
        _, bin_ids = np.unique(p, return_inverse=True)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    rel = res = 0.0
    p_binned = np.empty_like(p)
    for b in np.unique(bin_ids):
        mask = bin_ids == b
        w = float(np.sum(mask)) / n
        p_k, y_k = float(np.mean(p[mask])), float(np.mean(y[mask]))
        p_binned[mask] = p_k
        rel += w * (p_k - y_k) ** 2
        res += w * (y_k - y_bar) ** 2
    brier_binned = float(np.mean((p_binned - y) ** 2))
    return {
        "n_obs": n,
        "brier": brier,
        "brier_binned": brier_binned,
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": y_bar * (1.0 - y_bar),
        "discretization_gap": float(brier - brier_binned),
    }


def compute_crowd_excess(panel: pd.DataFrame, *, min_crowd: int = 10) -> pd.DataFrame:
    """Compute leave-one-out peer crowd excess `L(crowd_-j, y) - L(p_j, y)`."""
    probs = panel.groupby("question_id")["probability"]
    counts, totals = probs.transform("size"), probs.transform("sum")
    eligible = counts > min_crowd
    df = panel.loc[eligible].copy()
    df["crowd_prob"] = (totals[eligible] - df["probability"]) / (counts[eligible] - 1)
    df["brier"] = (df["probability"] - df["outcome"]) ** 2
    df["crowd_brier"] = (df["crowd_prob"] - df["outcome"]) ** 2
    df["excess"] = df["crowd_brier"] - df["brier"]
    return df


# ---------------------------------------------------------------------------
# 3. Empirical Bayes, Debiased N_eff, and Studentized Max-t Selection Control
# ---------------------------------------------------------------------------


def estimate_effective_candidates(
    paired: pd.DataFrame,
    candidate_ids: Sequence[str],
    *,
    value_col: str = "excess",
    min_overlap: int = 5,
) -> Dict[str, float]:
    """Estimate finite-sample debiased effective candidate count `N_eff`."""
    n_nom = len(candidate_ids)
    empty = {"n_nominal": float(n_nom), "n_eff": float(n_nom), "mean_pairwise_corr": 0.0}
    if n_nom <= 1:
        return empty
    pivot = (
        paired.loc[paired["forecaster_id"].isin(candidate_ids)]
        .pivot(index="question_id", columns="forecaster_id", values=value_col)
        .reindex(columns=list(candidate_ids))
    )
    obs = (~np.isnan(pivot.to_numpy(dtype=float))).astype(float)
    overlap = obs.T @ obs
    corr = pivot.corr(min_periods=min_overlap).to_numpy(dtype=float)
    triu = np.triu_indices(n_nom, k=1)
    m, r = overlap[triu], corr[triu]
    valid = (m >= min_overlap) & np.isfinite(r)
    if not np.any(valid):
        return empty
    m_v, r_v = m[valid], r[valid]
    r2_deb = r_v ** 2 - ((1.0 - r_v ** 2) ** 2) / np.maximum(m_v - 1.0, 1.0)
    mean_r2 = max(0.0, float(np.mean(r2_deb)))
    n_eff = n_nom / (1.0 + (n_nom - 1.0) * mean_r2)
    return {
        "n_nominal": float(n_nom),
        "n_eff": float(np.clip(n_eff, 1.0, n_nom)),
        "mean_pairwise_corr": float(np.mean(r_v)),
    }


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
    """Compute correlation-aware max-t p-values via studentized question pairs bootstrap."""
    pivot = (
        paired.loc[paired["forecaster_id"].isin(candidate_ids)]
        .pivot(index="question_id", columns="forecaster_id", values="excess")
        .reindex(columns=list(candidate_ids))
    )
    vals = pivot.to_numpy(dtype=float)
    obs = (~np.isnan(vals)).astype(float)
    xc = np.where(np.isnan(vals), 0.0, vals - np.nanmean(vals, axis=0))
    n_q = vals.shape[0]
    w = np.random.default_rng(seed).multinomial(n_q, np.full(n_q, 1.0 / n_q), size=n_boot).astype(float)
    n_b, s1, s2 = w @ obs, w @ xc, w @ (xc * xc)
    valid = n_b >= min_boot_obs
    n_safe = np.where(valid, n_b, 2.0)
    mean_b = np.where(valid, s1 / n_safe, 0.0)
    se_b = np.sqrt(np.maximum(0.0, (s2 - n_safe * mean_b * mean_b) / (n_safe - 1.0)) / n_safe)
    boot_t = np.where(valid & (se_b > 1e-12), mean_b / np.where(se_b > 1e-12, se_b, 1.0), 0.0)
    max_t = np.max(boot_t, axis=1)
    p_maxt = (1.0 + np.sum(max_t[:, None] >= t_stats[None, :], axis=0)) / (1.0 + n_boot)
    return p_maxt, float(np.quantile(max_t, 1.0 - alpha))


def fit_empirical_bayes_leaderboard(
    paired: pd.DataFrame,
    *,
    min_questions: int = 20,
    alpha: float = 0.05,
    n_boot: int = 2000,
    n_murphy_bins: int = 10,
    seed: int = 605,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Score candidates via Murphy, DerSimonian-Laird EB, and selection-adjusted tests."""
    rows = []
    for fid, grp in paired.groupby("forecaster_id", sort=True):
        n_q = len(grp)
        if n_q < min_questions:
            continue
        dec = murphy_decomposition(grp["probability"].to_numpy(), grp["outcome"].to_numpy(), n_bins=n_murphy_bins)
        ex = grp["excess"].to_numpy(dtype=float)
        sd_ex = float(np.std(ex, ddof=1)) if n_q > 1 else 0.0
        rows.append({
            "forecaster_id": str(fid), "n_questions": n_q,
            "mean_brier": dec["brier"], "reliability": dec["reliability"],
            "resolution": dec["resolution"],
            "mean_excess": float(np.mean(ex)), "se_excess": sd_ex / np.sqrt(n_q),
        })
    lb = pd.DataFrame(rows)
    if lb.empty:
        return lb, {"candidate_count": 0}
    n_cand = len(lb)
    # DerSimonian-Laird random-effects model on paired excess.
    v_j = np.maximum(lb["se_excess"].to_numpy() ** 2, 1e-8)
    d_j = lb["mean_excess"].to_numpy()
    w0 = 1.0 / v_j
    mu_fe = float(np.sum(w0 * d_j) / np.sum(w0))
    q_stat = float(np.sum(w0 * (d_j - mu_fe) ** 2))
    df_q = max(n_cand - 1, 1)
    c_den = float(np.sum(w0) - np.sum(w0 ** 2) / np.sum(w0))
    tau2 = max(0.0, (q_stat - df_q) / c_den) if c_den > 0.0 else 0.0
    i2 = max(0.0, (q_stat - df_q) / q_stat) if q_stat > 0.0 else 0.0
    w_re = 1.0 / (v_j + tau2)
    mu_hat = float(np.sum(w_re * d_j) / np.sum(w_re))
    shrink = tau2 / (tau2 + v_j)
    lb["eb_shrinkage_weight"] = shrink
    lb["eb_excess"] = shrink * d_j + (1.0 - shrink) * mu_hat
    se_safe = np.where(lb["se_excess"] > 0.0, lb["se_excess"], np.nan)
    t_stats = np.where(np.isfinite(se_safe), d_j / se_safe, 0.0)
    p_unadj = np.where(np.isfinite(se_safe), stats.t.sf(t_stats, df=lb["n_questions"].to_numpy() - 1), 1.0)
    cids = lb["forecaster_id"].tolist()
    eff = estimate_effective_candidates(paired, cids, value_col="excess")
    eff_p = estimate_effective_candidates(paired, cids, value_col="probability")
    p_maxt, crit = studentized_bootstrap_max_t(paired, cids, t_stats, alpha=alpha, n_boot=n_boot, seed=seed)
    lb["t_stat"], lb["p_unadj"], lb["p_maxt"] = t_stats, p_unadj, p_maxt
    lb["maxt_lower_bound"] = d_j - crit * lb["se_excess"].to_numpy()
    for col, sc, asc in (("raw_rank", "mean_brier", True), ("unpooled_rank", "mean_excess", False), ("eb_rank", "eb_excess", False)):
        order = lb.sort_values([sc, "n_questions", "forecaster_id"], ascending=[asc, False, True])
        lb.loc[order.index, col] = np.arange(1, n_cand + 1)
        lb[col] = lb[col].astype(int)
    lb = lb.sort_values("eb_rank").reset_index(drop=True)
    summary = {
        "candidate_count": n_cand,
        "n_eff": eff["n_eff"],
        "n_eff_prob": eff_p["n_eff"],
        "mu_hat": mu_hat,
        "tau": float(np.sqrt(tau2)),
        "i2_skill_share": float(i2),
        "n_sig_unadj": int((lb["p_unadj"] <= alpha).sum()),
        "n_sig_maxt": int((lb["p_maxt"] <= alpha).sum()),
    }
    return lb, summary


# ---------------------------------------------------------------------------
# 4. Chronological Splits, 2PL Brier-IRT, Extremization & Domain Transfer
# ---------------------------------------------------------------------------


def split_by_years(
    panel: pd.DataFrame, train_years: Sequence[int], test_years: Sequence[int]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split with zero look-ahead or question overlap."""
    test_cand = panel.loc[panel["tournament_year"].isin(test_years)]
    if test_cand.empty:
        return panel.iloc[0:0].copy(), panel.iloc[0:0].copy()
    split_date = test_cand["question_open_date"].min()
    train = panel.loc[panel["tournament_year"].isin(train_years) & panel["resolution_date"].lt(split_date)].copy()
    test = test_cand.loc[test_cand["question_open_date"].ge(split_date)].copy()
    overlap = set(train["question_id"]).intersection(set(test["question_id"]))
    if overlap:
        test = test.loc[~test["question_id"].isin(overlap)].copy()
    return train, test


def _bootstrap_mean_ci(values: np.ndarray, *, n_boot: int = 2000, seed: int = 605) -> Tuple[float, float]:
    if len(values) < 2:
        val = float(values[0]) if len(values) == 1 else np.nan
        return val, val
    idx = np.random.default_rng(seed).integers(0, len(values), size=(n_boot, len(values)))
    lo, hi = np.percentile(np.mean(values[idx], axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def fit_brier_irt_2pl(
    panel: pd.DataFrame,
    *,
    min_questions: int = 20,
    min_q_forecasts: int = 10,
    min_u_forecasts: int = 5,
    l2_theta: float = 15.0,
    l2_b: float = 0.01,
    l2_log_a: float = 10.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Fit inverse-variance-weighted proper-Brier 2PL IRT via L-BFGS-B."""
    q_cnt = panel.groupby("question_id").size()
    sub = panel.loc[panel["question_id"].isin(q_cnt[q_cnt >= min_q_forecasts].index)]
    u_cnt = sub.groupby("forecaster_id").size()
    cand_ids = sorted(u_cnt[u_cnt >= min_questions].index.astype(str))
    sub = sub.loc[sub["forecaster_id"].isin(u_cnt[u_cnt >= min_u_forecasts].index)]
    if sub.empty or not cand_ids:
        return (
            pd.DataFrame(columns=["forecaster_id", "irt_theta"]),
            pd.DataFrame(columns=["question_id", "irt_difficulty", "irt_discrimination"]),
            {"converged": False, "n_iter": 0},
        )
    u_ids = sorted(sub["forecaster_id"].astype(str).unique())
    q_ids = sorted(sub["question_id"].astype(str).unique())
    ui = sub["forecaster_id"].astype(str).map({u: i for i, u in enumerate(u_ids)}).to_numpy()
    qi = sub["question_id"].astype(str).map({q: i for i, q in enumerate(q_ids)}).to_numpy()
    loss_obs = (sub["probability"].to_numpy(dtype=float) - sub["outcome"].to_numpy(dtype=float)) ** 2
    scale = float(np.std(loss_obs)) + 1e-8
    y_sc = loss_obs / scale
    n_u, n_q = len(u_ids), len(q_ids)
    q_n = np.maximum(np.bincount(qi, minlength=n_q), 1)
    q_mean = np.bincount(qi, weights=loss_obs, minlength=n_q) / q_n
    q_var = np.bincount(qi, weights=(loss_obs - q_mean[qi]) ** 2, minlength=n_q) / np.maximum(q_n - 1, 1)
    w_q = 1.0 / (np.maximum(np.sqrt(q_var), 0.05) ** 2)
    w_obs = w_q[qi] / float(np.mean(w_q[qi]))

    def _obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        theta, b, log_a = params[:n_u], params[n_u : n_u + n_q], params[n_u + n_q :]
        a = np.exp(np.clip(log_a, -1.5, 1.5))
        resid = (b[qi] - a[qi] * theta[ui]) - y_sc
        wr = w_obs * resid
        obj = 0.5 * (float(np.dot(resid, wr)) + l2_theta * float(np.dot(theta, theta))
                     + l2_b * float(np.dot(b, b)) + l2_log_a * float(np.dot(log_a, log_a)))
        g_t = -np.bincount(ui, weights=wr * a[qi], minlength=n_u) + l2_theta * theta
        g_b = np.bincount(qi, weights=wr, minlength=n_q) + l2_b * b
        g_a = -np.bincount(qi, weights=wr * a[qi] * theta[ui], minlength=n_q) + l2_log_a * log_a
        return obj, np.concatenate([g_t, g_b, g_a])

    b0 = np.bincount(qi, weights=y_sc, minlength=n_q) / q_n
    theta0 = np.bincount(ui, weights=b0[qi] - y_sc, minlength=n_u) / np.maximum(np.bincount(ui, minlength=n_u), 1)
    res = opt.minimize(_obj_and_grad, np.concatenate([theta0, b0, np.zeros(n_q)]), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    theta = res.x[:n_u] * scale
    if np.std(theta) > 0.0 and np.std(theta0) > 0.0 and float(np.corrcoef(theta, theta0)[0, 1]) < 0.0:
        theta = -theta
    u_df = pd.DataFrame({"forecaster_id": u_ids, "irt_theta": theta})
    u_df = u_df.loc[u_df["forecaster_id"].isin(cand_ids)].reset_index(drop=True)
    q_df = pd.DataFrame({
        "question_id": q_ids,
        "irt_difficulty": res.x[n_u : n_u + n_q] * scale,
        "irt_discrimination": np.exp(np.clip(res.x[n_u + n_q :], -1.5, 1.5)),
    })
    return u_df, q_df, {"converged": bool(res.success), "n_iter": int(res.nit)}


def fit_extremizer(
    probabilities: Sequence[float], outcomes: Sequence[int], *, bounds: Tuple[float, float] = (0.5, 4.0), eps: float = 1e-4
) -> float:
    """Fit Baron et al. (2014) log-odds extremizer `a` minimizing Brier loss."""
    lo = sp.logit(np.clip(np.asarray(probabilities, dtype=float), eps, 1.0 - eps))
    y = np.asarray(outcomes, dtype=float)
    res = opt.minimize_scalar(lambda a: float(np.mean((sp.expit(a * lo) - y) ** 2)), bounds=bounds, method="bounded")
    return float(res.x)


def apply_extremizer(probabilities: Sequence[float], a: float, *, eps: float = 1e-4) -> np.ndarray:
    """Apply log-odds extremization `sigmoid(a * logit(p))`."""
    p = np.clip(np.asarray(probabilities, dtype=float), eps, 1.0 - eps)
    return np.asarray(sp.expit(a * sp.logit(p)), dtype=float)


def evaluate_chronological_split(
    panel: pd.DataFrame,
    train_years: Sequence[int],
    test_years: Sequence[int],
    *,
    condition_group: Optional[str] = None,
    min_questions: int = 20,
    min_crowd: int = 10,
    top_k_values: Sequence[int] = (1, 5, 10, 25),
    include_irt: bool = True,
    n_boot: int = 2000,
    seed: int = 605,
) -> Dict[str, Any]:
    """Train Raw/Unpooled/EB/2PL-IRT and extremizer on train years; evaluate on test."""
    scoped = panel.loc[panel["condition_group"].eq(condition_group)] if condition_group is not None else panel
    train_raw, test_raw = split_by_years(scoped, train_years, test_years)
    train_paired = compute_crowd_excess(train_raw, min_crowd=min_crowd)
    lb, train_summary = fit_empirical_bayes_leaderboard(train_paired, min_questions=min_questions, n_boot=n_boot, seed=seed)
    if include_irt and not lb.empty:
        u_irt, _, _ = fit_brier_irt_2pl(train_raw, min_questions=min_questions, min_q_forecasts=min_crowd + 1)
        lb = lb.merge(u_irt, on="forecaster_id", how="left")
        order_irt = lb.sort_values(["irt_theta", "n_questions", "forecaster_id"], ascending=[False, False, True])
        lb.loc[order_irt.index, "irt_rank"] = np.arange(1, len(lb) + 1)
        lb["irt_rank"] = lb["irt_rank"].astype(int)
    q_counts = test_raw.groupby("question_id")["probability"].size()
    valid_q = q_counts[q_counts > min_crowd].index
    test_eval = test_raw.loc[test_raw["question_id"].isin(valid_q)]
    test_q = test_eval[["question_id", "outcome"]].drop_duplicates("question_id").set_index("question_id").loc[valid_q]
    n_test_q = len(test_q)
    # Plain & train-fitted extremized peer crowds.
    all_p = test_eval.groupby("question_id")["probability"].mean()
    all_loss = (all_p - test_q["outcome"]) ** 2
    tr_crowd = train_raw.groupby("question_id").agg(p=("probability", "mean"), y=("outcome", "first"))
    ext_a = fit_extremizer(tr_crowd["p"].to_numpy(), tr_crowd["y"].to_numpy())
    ext_p = pd.Series(apply_extremizer(all_p.to_numpy(), ext_a), index=all_p.index)
    ext_loss = (ext_p - test_q["outcome"]) ** 2
    ext_diffs = (all_loss - ext_loss).to_numpy(dtype=float)
    ext_lo, ext_hi = _bootstrap_mean_ci(ext_diffs, n_boot=n_boot, seed=seed)
    n_test_u = int(test_eval["forecaster_id"].nunique())
    policy_rows = [
        {"method": "peer_crowd", "top_k": 0, "active_members": n_test_u, "covered_questions": n_test_q,
         "cohort_brier": float(all_loss.mean()), "mean_excess_vs_crowd": 0.0, "ci_low": 0.0, "ci_high": 0.0},
        {"method": "extremized_crowd", "top_k": 0, "active_members": n_test_u, "covered_questions": n_test_q,
         "cohort_brier": float(ext_loss.mean()), "mean_excess_vs_crowd": float(np.mean(ext_diffs)),
         "ci_low": ext_lo, "ci_high": ext_hi},
    ]
    specs = [("raw", "raw_rank"), ("unpooled", "unpooled_rank"), ("eb", "eb_rank")]
    if include_irt and "irt_rank" in lb.columns:
        specs.append(("brier_irt", "irt_rank"))
    for method, rcol in specs:
        ordered = lb.sort_values(rcol)["forecaster_id"].tolist()
        for k in top_k_values:
            sel_ids = set(ordered[:k])
            sel_df = test_eval.loc[test_eval["forecaster_id"].isin(sel_ids)]
            peer_p = test_eval.loc[~test_eval["forecaster_id"].isin(sel_ids)].groupby("question_id")["probability"].mean()
            sel_p = sel_df.groupby("question_id")["probability"].mean()
            cov = sel_p.index.intersection(peer_p.index)
            if len(cov) > 0:
                y_c = test_q.loc[cov, "outcome"]
                sel_l, peer_l = (sel_p.loc[cov] - y_c) ** 2, (peer_p.loc[cov] - y_c) ** 2
                diffs = (peer_l - sel_l).to_numpy(dtype=float)
                ci_lo, ci_hi = _bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)
                cb, mex = float(sel_l.mean()), float(np.mean(diffs))
            else:
                cb = mex = ci_lo = ci_hi = np.nan
            policy_rows.append({
                "method": method, "top_k": k, "active_members": int(sel_df["forecaster_id"].nunique()),
                "covered_questions": len(cov), "cohort_brier": cb,
                "mean_excess_vs_crowd": mex, "ci_low": ci_lo, "ci_high": ci_hi,
            })
    # Returner rank persistence and skill-prediction MSE.
    test_agg = compute_crowd_excess(test_eval, min_crowd=min_crowd).groupby("forecaster_id").agg(
        test_questions=("question_id", "size"), test_excess=("excess", "mean")
    )
    ret = lb.merge(test_agg, on="forecaster_id", how="inner")
    ret = ret.loc[ret["test_questions"] >= min_questions].copy()
    rho = rho_irt = mse_unp = mse_eb = np.nan
    if len(ret) >= 3:
        rho = float(stats.spearmanr(ret["mean_excess"], ret["test_excess"]).statistic)
        if "irt_theta" in ret.columns and ret["irt_theta"].notna().sum() >= 3:
            v = ret.dropna(subset=["irt_theta"])
            rho_irt = float(stats.spearmanr(v["irt_theta"], v["test_excess"]).statistic)
        mse_unp = float(np.mean((ret["mean_excess"] - ret["test_excess"]) ** 2))
        mse_eb = float(np.mean((ret["eb_excess"] - ret["test_excess"]) ** 2))
    return {
        "n_train_questions": int(train_paired["question_id"].nunique()),
        "n_test_questions": n_test_q,
        "extremizer_a": ext_a,
        "crowd_murphy_plain": murphy_decomposition(all_p.to_numpy(), test_q["outcome"].to_numpy(), n_bins=10),
        "crowd_murphy_extremized": murphy_decomposition(ext_p.to_numpy(), test_q["outcome"].to_numpy(), n_bins=10),
        "train_summary": train_summary,
        "leaderboard": lb,
        "policy_table": pd.DataFrame(policy_rows),
        "returners": ret,
        "persistence": {
            "n_returners": int(len(ret)),
            "spearman_rho": rho,
            "spearman_irt": rho_irt,
            "mse_unpooled_excess": mse_unp,
            "mse_eb_excess": mse_eb,
        },
    }


def evaluate_persistence_by_condition(
    panel: pd.DataFrame, train_years: Sequence[int], test_years: Sequence[int],
    *, min_questions: int = 20, min_crowd: int = 10,
) -> pd.DataFrame:
    """Decompose returner rank persistence by Superteam (Cond 5) membership."""
    tr_raw, te_raw = split_by_years(panel, train_years, test_years)
    agg = lambda df, pfx: compute_crowd_excess(df, min_crowd=min_crowd).groupby("forecaster_id").agg(
        **{f"{pfx}_n": ("question_id", "size"), f"{pfx}_excess": ("excess", "mean"),
           f"{pfx}_super": ("condition_group", lambda s: "5" in set(s))}
    )
    ret = agg(tr_raw, "tr").join(agg(te_raw, "te"), how="inner")
    ret = ret.loc[(ret["tr_n"] >= min_questions) & (ret["te_n"] >= min_questions)]
    strata = [
        ("All returners (pooled)", ret),
        ("Never Superteam", ret.loc[~ret["tr_super"] & ~ret["te_super"]]),
        ("Always Superteam (Cond 5)", ret.loc[ret["tr_super"] & ret["te_super"]]),
        ("Promoted to Superteam", ret.loc[~ret["tr_super"] & ret["te_super"]]),
    ]
    rows = []
    for label, grp in strata:
        rho, pv = stats.spearmanr(grp["tr_excess"], grp["te_excess"]) if len(grp) >= 3 else (np.nan, np.nan)
        rows.append({
            "stratum": label, "n_returners": int(len(grp)),
            "spearman_rho": float(rho) if pd.notna(rho) else np.nan,
            "p_value": float(pv) if pd.notna(pv) else np.nan,
            "mean_train_excess": float(grp["tr_excess"].mean()) if len(grp) else np.nan,
            "mean_test_excess": float(grp["te_excess"].mean()) if len(grp) else np.nan,
        })
    return pd.DataFrame(rows)


_ECON_RE = re.compile(
    r"\b(gdp|oil|brent|crude|opec|gold|nikkei|s&p|standard\s*&\s*poor|moody|fitch|"
    r"credit rating|downgrade|default|debt|bailout|eurozone|euro\b|ecb|fed\b|currency|"
    r"swap|imf|wto|trade|tariff|inflation|recession|banks?\b|interest rate|stock|index|"
    r"yield|bond|wheat|copper|commodity|gas price|exports?|imports?|econom|fiscal|budget|"
    r"unemployment|employment|payroll|consumer confidence|market|yuan|yen|ruble|dollar|"
    r"bitcoin|swift|trans-pacific partnership|pipeline|south stream)", re.IGNORECASE,
)
_SEC_RE = re.compile(
    r"\b(war|military|coup|lethal|confrontation|attack|strike|airstrike|missile|nuclear|"
    r"uranium|reactor|iaea|weapon|troops?|army|navy|naval|invasion|invade|no-fly|terror|"
    r"isis|isil|taliban|boko haram|al-qaeda|hamas|hezbollah|insurgen|rebel|cease-?fire|"
    r"battle|combat|drone|cyber|bomb|detonate|clash|casualties|hostage|piracy|fighter jet|"
    r"f-16|jets?\b|arms\b|peacekeep|armed|security council|un-sc|nato|defense|forces?|"
    r"police|riot|protest|unrest|assassination|violen|chemical|blockade|seize|annex|"
    r"conflict|refugee|state of emergency|bilateral security|ttp\b)", re.IGNORECASE,
)
_POL_RE = re.compile(
    r"\b(election|presiden|prime minister|\bpm\b|vacate|resign|parliament|vote|voting|"
    r"referendum|party|coalition|seats?|run-?off|candidat|govern|minister|king|monarch|"
    r"office|impeach|cabinet|constitution|treaty|ambassador|high commissioner|embassy|"
    r"diplomat|talks|summit|recogni|membership|candidacy|\beu\b|european union|arab league|"
    r"sanction|prisoner|detained|release|trial|court|conviction|death sentence|icj|icc|"
    r"un-ga|unhrc|general assembly|leader|regime|head of state|travel ban|visa|extradit|"
    r"asylum|g8\b|g20\b|peace agreement|charges?)", re.IGNORECASE,
)
_ECON_OVERRIDE_RE = re.compile(r"\b(uranium|nuclear|sanction|embargo)\b", re.IGNORECASE)
_ECON_STRONG_RE = re.compile(r"\b(price|barrel|gdp|opec|crude|gold|nikkei|bond|debt|imf|downgrade|credit rating|payroll|swift|banks?)\b", re.IGNORECASE)


def classify_question_domain(short_title: str, q_text: str) -> str:
    """Deterministically classify a GJP question into a broad topic domain."""
    txt = f"{short_title} {q_text}"
    if _ECON_RE.search(txt):
        if _ECON_OVERRIDE_RE.search(txt) and not _ECON_STRONG_RE.search(txt):
            return "Security & Conflict" if _SEC_RE.search(txt) else "Politics & Diplomacy"
        return "Economics & Markets"
    if _SEC_RE.search(txt):
        return "Security & Conflict"
    if _POL_RE.search(txt):
        return "Politics & Diplomacy"
    return "Other (Health/Climate/Misc)"


def load_gjp_domain_map(raw_dir: str, question_ids: Optional[Iterable[str]] = None) -> Dict[str, str]:
    """Map GJP `question_id` -> broad domain from `ifps.csv`."""
    ifps = pd.read_csv(
        os.path.join(raw_dir, "ifps.csv"), usecols=["ifp_id", "short_title", "q_text"], dtype="string", encoding="latin-1"
    )
    if question_ids is not None:
        ifps = ifps.loc[ifps["ifp_id"].isin(set(question_ids))]
    return {str(r["ifp_id"]): classify_question_domain(str(r["short_title"]), str(r["q_text"])) for _, r in ifps.iterrows()}


def evaluate_cross_domain_transfer(
    panel: pd.DataFrame,
    domain_map: Dict[str, str],
    *,
    domains: Sequence[str] = ("Politics & Diplomacy", "Security & Conflict", "Economics & Markets"),
    min_per_domain: int = 10,
    min_crowd: int = 10,
) -> pd.DataFrame:
    """Compute pairwise cross-domain Spearman rank correlations of crowd excess."""
    paired = compute_crowd_excess(panel, min_crowd=min_crowd)
    paired["domain"] = paired["question_id"].map(domain_map)
    by_dom = paired.groupby(["forecaster_id", "domain"]).agg(n=("excess", "size"), excess=("excess", "mean")).reset_index()
    rows = []
    for i in range(len(domains)):
        for j in range(i + 1, len(domains)):
            d1, d2 = domains[i], domains[j]
            s1 = by_dom.loc[(by_dom["domain"] == d1) & (by_dom["n"] >= min_per_domain)].set_index("forecaster_id")
            s2 = by_dom.loc[(by_dom["domain"] == d2) & (by_dom["n"] >= min_per_domain)].set_index("forecaster_id")
            both = s1.join(s2, lsuffix="_1", rsuffix="_2", how="inner")
            rho, pv = stats.spearmanr(both["excess_1"], both["excess_2"]) if len(both) >= 5 else (np.nan, np.nan)
            rows.append({
                "domain_a": d1, "domain_b": d2, "n_forecasters": int(len(both)),
                "spearman_rho": float(rho) if pd.notna(rho) else np.nan,
                "p_value": float(pv) if pd.notna(pv) else np.nan,
            })
    return pd.DataFrame(rows)


def compute_regression_to_mean(returners: pd.DataFrame, *, n_bins: int = 5) -> pd.DataFrame:
    """Compare training excess, EB prediction, and test excess across quantiles."""
    df = returners.copy()
    labels = ["Q1 (Worst)", *[f"Q{i + 1}" for i in range(1, n_bins - 1)], f"Q{n_bins} (Best)"]
    df["quantile"] = pd.qcut(df["mean_excess"].rank(method="first"), n_bins, labels=labels)
    return df.groupby("quantile", observed=False).agg(
        n_forecasters=("forecaster_id", "size"),
        train_excess=("mean_excess", "mean"),
        eb_predicted=("eb_excess", "mean"),
        test_excess=("test_excess", "mean"),
    ).reset_index()


# ---------------------------------------------------------------------------
# 5. Synthetic Simulators (Selection Optimism, Power & Difficulty Confound)
# ---------------------------------------------------------------------------


def simulate_selection_and_power(
    pool_sizes: Sequence[int] = (1, 10, 100, 500),
    history_lengths: Sequence[int] = (20, 50, 100, 200),
    *,
    skill_sd: float = 0.0,
    base_noise_sd: float = 0.14,
    n_reps: int = 500,
    alpha: float = 0.05,
    n_boot: int = 250,
    seed: int = 605,
) -> pd.DataFrame:
    """Simulate winner optimism, null FPR calibration, and max-t detection power."""
    rng = np.random.default_rng(seed)
    rows, max_pool, base_var = [], max(pool_sizes), base_noise_sd ** 2
    for n_q in history_lengths:
        buf = {k: {n_c: np.empty(n_reps) for n_c in pool_sizes} for k in ("tr", "true", "unadj", "bonf", "maxt")}
        for rep in range(n_reps):
            if skill_sd > 0.0:
                sigma2 = np.clip(base_var - rng.normal(0.0, skill_sd, size=max_pool), 0.001, 0.030)
                true_adv = base_var - sigma2
            else:
                sigma2, true_adv = np.full(max_pool, base_var), np.zeros(max_pool)
            q_true = rng.uniform(0.30, 0.70, size=(n_q, 1))
            y = rng.binomial(1, q_true).astype(float)
            u = rng.uniform(-1.0, 1.0, size=(n_q, max_pool))
            losses = (q_true + u * np.sqrt(3.0 * sigma2)[None, :] - y) ** 2
            w = rng.multinomial(n_q, np.full(n_q, 1.0 / n_q), size=n_boot).astype(float)
            for n_c in pool_sizes:
                sub_l, sub_a = losses[:, :n_c], true_adv[:n_c]
                if n_c == 1:
                    excess, winner, true_rel = (q_true * (1.0 - q_true) + base_var) - sub_l, 0, 0.0
                else:
                    excess = (sub_l.sum(axis=1, keepdims=True) - sub_l) / (n_c - 1) - sub_l
                    winner = int(np.argmax(excess.mean(axis=0)))
                    true_rel = float(sub_a[winner] - (np.sum(sub_a) - sub_a[winner]) / (n_c - 1))
                mean_ex = excess.mean(axis=0)
                se_ex = excess.std(axis=0, ddof=1) / np.sqrt(n_q)
                t_win = float(mean_ex[winner] / se_ex[winner]) if se_ex[winner] > 0.0 else 0.0
                p_win = float(stats.t.sf(t_win, df=n_q - 1))
                buf["tr"][n_c][rep], buf["true"][n_c][rep] = float(mean_ex[winner]), true_rel
                buf["unadj"][n_c][rep] = float(p_win <= alpha)
                buf["bonf"][n_c][rep] = float(p_win <= alpha / n_c)
                xc = excess - mean_ex[None, :]
                mb = (w @ xc) / n_q
                sb = np.sqrt(np.maximum(0.0, (w @ (xc * xc) - n_q * mb * mb) / (n_q - 1)) / n_q)
                bt = np.where(sb > 1e-12, mb / np.where(sb > 1e-12, sb, 1.0), 0.0)
                buf["maxt"][n_c][rep] = float((1.0 + np.sum(np.max(bt, axis=1) >= t_win)) / (1.0 + n_boot) <= alpha)
        for n_c in pool_sizes:
            m_tr, m_tu = float(np.mean(buf["tr"][n_c])), float(np.mean(buf["true"][n_c]))
            rows.append({
                "skill_sd": skill_sd, "candidates": n_c, "training_questions": n_q,
                "mean_apparent_gain": m_tr, "mean_true_winner_gain": m_tu,
                "mean_selection_optimism": m_tr - m_tu,
                "winner_beats_median_rate": float(np.mean(buf["true"][n_c] > 0.0)),
                "unadj_reject_rate": float(np.mean(buf["unadj"][n_c])),
                "bonf_reject_rate": float(np.mean(buf["bonf"][n_c])),
                "maxt_reject_rate": float(np.mean(buf["maxt"][n_c])),
            })
    return pd.DataFrame(rows)


def simulate_difficulty_confound(
    *,
    n_forecasters: int = 100,
    n_questions: int = 160,
    skill_sd: float = 0.015,
    base_noise_sd: float = 0.14,
    cherry_pick_strength: float = 2.5,
    seed: int = 605,
) -> Dict[str, Any]:
    """Benchmark Raw, Unpooled, EB, and 2PL-IRT under easy-question cherry-picking."""
    rng = np.random.default_rng(seed)
    is_hard = np.arange(n_questions) >= (n_questions // 2)
    q_true = np.where(
        is_hard, rng.uniform(0.35, 0.65, size=n_questions),
        np.where(rng.random(n_questions) < 0.5, rng.uniform(0.06, 0.14, size=n_questions), rng.uniform(0.86, 0.94, size=n_questions)),
    )
    outcomes = rng.binomial(1, q_true)
    base_var = base_noise_sd ** 2
    sigma2 = np.clip(base_var - rng.normal(0.0, skill_sd, size=n_forecasters), 0.001, 0.032)
    true_skill, half_w = base_var - sigma2, np.sqrt(3.0 * sigma2)
    easy_pref = rng.normal(0.0, 1.0, size=n_forecasters)
    activity_n = rng.integers(25, min(140, n_questions), size=n_forecasters)
    rows = []
    for j in range(n_forecasters):
        probs_sel = sp.expit(np.where(is_hard, -cherry_pick_strength * easy_pref[j], cherry_pick_strength * easy_pref[j]))
        chosen = rng.choice(n_questions, size=int(activity_n[j]), replace=False, p=probs_sel / probs_sel.sum())
        p_hat = np.clip(q_true[chosen] + rng.uniform(-1.0, 1.0, size=len(chosen)) * half_w[j], 0.01, 0.99)
        rows.extend({"forecaster_id": f"f{j:03d}", "question_id": f"q{q:03d}", "probability": float(p), "outcome": int(outcomes[q])}
                    for q, p in zip(chosen, p_hat))
    panel_syn = pd.DataFrame(rows)
    lb, _ = fit_empirical_bayes_leaderboard(compute_crowd_excess(panel_syn, min_crowd=10), min_questions=20, n_boot=300, seed=seed)
    u_irt, q_irt, _ = fit_brier_irt_2pl(panel_syn, min_questions=20)
    truth = pd.DataFrame({"forecaster_id": [f"f{j:03d}" for j in range(n_forecasters)], "true_skill": true_skill, "easy_pref": easy_pref})
    merged = lb.merge(u_irt, on="forecaster_id").merge(truth, on="forecaster_id")
    true_top10 = set(merged.sort_values("true_skill", ascending=False)["forecaster_id"].head(10))
    comp = []
    for name, col, asc in (
        ("Raw Brier (unadjusted)", "mean_brier", True),
        ("Unpooled Crowd Excess", "mean_excess", False),
        ("Empirical Bayes Excess", "eb_excess", False),
        ("Proper Brier 2PL-IRT", "irt_theta", False),
    ):
        vals = -merged[col] if asc else merged[col]
        sel_top10 = set(merged.sort_values(col, ascending=asc)["forecaster_id"].head(10))
        comp.append({
            "method": name,
            "spearman_vs_true_skill": float(stats.spearmanr(vals, merged["true_skill"]).statistic),
            "spearman_vs_easy_cherry_pick": float(stats.spearmanr(vals, merged["easy_pref"]).statistic),
            "top10_overlap_with_truth": len(sel_top10 & true_top10),
        })
    q_truth = pd.DataFrame({"question_id": [f"q{q:03d}" for q in range(n_questions)], "true_unc": q_true * (1.0 - q_true)})
    q_cmp = q_irt.merge(q_truth, on="question_id")
    return {
        "comparison": pd.DataFrame(comp),
        "question_difficulty_spearman": float(stats.spearmanr(q_cmp["irt_difficulty"], q_cmp["true_unc"]).statistic),
    }


# ---------------------------------------------------------------------------
# 6. Plotting Helpers
# ---------------------------------------------------------------------------


def _style_ax(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def plot_murphy_scatter(
    leaderboard: pd.DataFrame, *, title: str = "Murphy Decomposition: Resolution vs. Reliability",
    highlight_ids: Optional[Iterable[str]] = None,
) -> plt.Figure:
    """Plot resolution vs. reliability colored by Empirical Bayes excess."""
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    sc = ax.scatter(
        leaderboard["reliability"], leaderboard["resolution"], c=leaderboard["eb_excess"],
        cmap="viridis", s=np.clip(leaderboard["n_questions"] * 0.9, 18, 140),
        alpha=0.75, edgecolors="white", linewidth=0.4,
    )
    fig.colorbar(sc, ax=ax).set_label("Empirical Bayes excess vs. crowd")
    if highlight_ids:
        hi = leaderboard.loc[leaderboard["forecaster_id"].isin(list(highlight_ids))]
        x_mid = float(leaderboard["reliability"].max()) * 0.65
        for idx, (_, r) in enumerate(hi.iterrows()):
            dx, ha = (-8, "right") if r["reliability"] > x_mid else (8, "left")
            ax.annotate(
                f"ID {r['forecaster_id']} (n={int(r['n_questions'])})",
                (r["reliability"], r["resolution"]), xytext=(dx, 8 if idx % 2 == 0 else -12),
                textcoords="offset points", ha=ha, fontsize=8.5, fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.7},
            )
    ax.set(xlabel="Reliability (calibration error, lower is better)", ylabel="Resolution (discrimination, higher is better)", title=title)
    _style_ax(ax, grid_axis="both")
    fig.tight_layout()
    return fig


def plot_selection_leaderboard(
    leaderboard: pd.DataFrame, summary: Dict[str, Any], *, top_n: int = 15,
    title: str = "Raw Excess vs. Empirical Bayes Shrinkage & Max-t Lower Bound",
) -> plt.Figure:
    """Compare unpooled excess, EB posterior mean, and 95% max-t lower bound."""
    top = leaderboard.sort_values("unpooled_rank").head(top_n).iloc[::-1]
    y = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.scatter(top["mean_excess"], y, color="#d95f02", label="Unpooled excess", zorder=4, s=45)
    ax.scatter(top["eb_excess"], y, color="#1b9e77", marker="s", label="EB posterior mean", zorder=5, s=45)
    ax.hlines(y, top["maxt_lower_bound"], top["mean_excess"], color="#7570b3", alpha=0.7, lw=2.0, label="95% max-t lower bound")
    ax.set_yticks(y, labels=[f"ID {r['forecaster_id']} (n={int(r['n_questions'])})" for _, r in top.iterrows()])
    ax.set_xlabel("Paired Brier excess over peer crowd (positive = better)")
    ax.set_title(f"{title}\n(N={summary['candidate_count']}, N_eff={summary['n_eff']:.1f}, tau={summary['tau']:.4f}, max-t survivors={summary['n_sig_maxt']})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8.5)
    _style_ax(ax, grid_axis="x")
    fig.tight_layout()
    return fig


def plot_optimism_and_power(
    null_df: pd.DataFrame, power_df: pd.DataFrame, *,
    title: str = "Selection Optimism Under Null vs. Detection Power Under Real Skill",
) -> plt.Figure:
    """Plot pure-luck winner optimism (left) and max-t power vs. history length (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    colors = ["#01665e", "#2166ac", "#b2182b", "#762a83"]
    for c, n_q in zip(colors, sorted(null_df["training_questions"].unique())):
        sub = null_df.loc[null_df["training_questions"] == n_q].sort_values("candidates")
        axes[0].plot(sub["candidates"], sub["mean_selection_optimism"] * 100.0, marker="o", color=c, lw=1.8, label=f"n = {n_q}")
    axes[0].set_xscale("log")
    axes[0].set(xlabel="Candidates searched (N)", ylabel="Apparent Brier gain (x100)", title="Pure Luck (skill SD = 0): Winner Optimism")
    axes[0].legend(frameon=False)
    _style_ax(axes[0])
    skill_sd = float(power_df["skill_sd"].iloc[0])
    for c, n_c in zip(colors, sorted(power_df["candidates"].unique())):
        sub = power_df.loc[power_df["candidates"] == n_c].sort_values("training_questions")
        axes[1].plot(sub["training_questions"], sub["maxt_reject_rate"] * 100.0, marker="s", color=c, lw=1.8, label=f"N = {n_c}")
    axes[1].axhline(80.0, color="#444444", linestyle="--", lw=1.0)
    axes[1].set(xlabel="Resolved training questions (n)", ylabel="Max-t detection power (%)", ylim=(0.0, 105.0), title=f"Real Skill (tau = {skill_sd:.3f}): Power vs. History")
    axes[1].legend(frameon=False)
    _style_ax(axes[1])
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig


def plot_regression_to_mean(
    rtm_by_split: Dict[str, pd.DataFrame], *,
    title: str = "Regression to the Mean: Training Quintile vs. Realized Test Excess",
) -> plt.Figure:
    """Plot training excess, EB prediction, and realized test excess across splits."""
    n = len(rtm_by_split)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.3), sharey=True)
    axes = [axes] if n == 1 else list(axes)
    for ax, (label, df) in zip(axes, rtm_by_split.items()):
        x = np.arange(len(df))
        ax.axhline(0.0, color="#444444", linestyle="--", lw=0.9)
        ax.plot(x, df["train_excess"], marker="o", color="#d95f02", lw=1.8, label="Training excess")
        ax.plot(x, df["eb_predicted"], marker="s", color="#1b9e77", lw=1.8, ls="--", label="EB predicted")
        ax.plot(x, df["test_excess"], marker="^", color="#2166ac", lw=2.0, label="Realized test excess")
        ax.set_xticks(x, labels=df["quantile"].tolist(), rotation=20, ha="right")
        ax.set_title(label, fontsize=10.5)
        _style_ax(ax)
    axes[0].set_ylabel("Mean paired excess vs. peer crowd")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.92))
    return fig


def plot_domain_transfer(
    transfer_by_scope: Dict[str, pd.DataFrame], *,
    title: str = "Cross-Domain Skill Transfer: Isolated Individuals vs. Superteams",
) -> plt.Figure:
    """Plot pairwise cross-domain Spearman correlations across condition scopes."""
    scopes = list(transfer_by_scope.keys())
    pair_labels = [f"{r['domain_a'].split(' ')[0]} <-> {r['domain_b'].split(' ')[0]}" for _, r in transfer_by_scope[scopes[0]].iterrows()]
    x, width, colors = np.arange(len(pair_labels)), 0.72 / len(scopes), ["#2166ac", "#1b9e77", "#d95f02"]
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.axhline(0.0, color="#333333", lw=0.9)
    for idx, (scope, df) in enumerate(transfer_by_scope.items()):
        bars = ax.bar(x + (idx - (len(scopes) - 1) / 2.0) * width, df["spearman_rho"], width=width * 0.92, color=colors[idx % len(colors)], label=scope)
        for bar, (_, r) in zip(bars, df.iterrows()):
            val = float(r["spearman_rho"])
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + (0.015 if val >= 0 else -0.015),
                    f"{val:+.2f}\n(n={int(r['n_forecasters'])})", ha="center", va="bottom" if val >= 0 else "top", fontsize=7.8)
    ax.set_xticks(x, labels=pair_labels)
    ax.set(ylabel="Cross-domain Spearman rank correlation", ylim=(-0.24, 0.68))
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(scopes), frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    return fig
