"""
Turn the stored forecasts into the answers to the research questions.

Import as:

import tsshift.analysis as tanalys
"""

import itertools
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats

import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.detect as tdetect
import tsshift.shifts as tshifts

_LOG = logging.getLogger(__name__)


# #############################################################################
# Errors
# #############################################################################


def scale_ratio(
    dataset: str, shift: str, severity: float, horizon: int
) -> float:
    """
    Return how much the shift makes the problem harder for any model.

    - Covariate: the known scale factor
    - Synthetic concept drift: ratio of the oracle errors
    - Otherwise it is 1 (temporal) or it is not known (real concept drift)
    """
    if shift == "covariate":
        return 1 + severity
    if shift == "concept" and dataset == "synthetic":
        config = tshifts.SynthConfig()
        return tshifts.oracle_mae(
            config, horizon, shift=shift, severity=severity
        ) / tshifts.oracle_mae(config, horizon)
    return 1.0


def _metrics(
    error: np.ndarray, target: np.ndarray, weights: Optional[np.ndarray] = None
) -> Dict[str, float]:
    if weights is None:
        weights = np.full(len(error), 1 / len(error))
    out = {
        "mae": float(weights @ np.abs(error).mean(axis=1)),
        "rmse": float(np.sqrt(weights @ (error**2).mean(axis=1))),
    }
    # MAPE has no meaning when some of the values are close to 0.
    if np.abs(target).min() > 0.05 * np.abs(target).mean():
        out["mape"] = float(100 * weights @ np.abs(error / target).mean(axis=1))
    else:
        out["mape"] = np.nan
    return out


def phase_slices(task: tbackte.Task) -> Dict[str, np.ndarray]:
    """
    Return the positions of the origins after the shift, from the shift.
    """
    n = task.end - task.t0
    return {
        "transition": np.arange(0, tconfig.TRANSITION),
        "settled": np.arange(tconfig.CONTEXT, n),
    }


def compute_errors(
    datasets: Sequence[str], models: Sequence[str], *, tag: str, t0_date: str
) -> pd.DataFrame:
    """
    Compute the error of each series, model, shift, phase, and horizon.
    """
    rows = []
    for dataset in datasets:
        tasks = tbackte.make_tasks(dataset, t0_date=t0_date)
        tasks = [task for task in tasks if not task.only_clean]
        period = tconfig.PERIOD[dataset]
        target_cache = {
            (task.uid, shift, severity): tbackte.targets(task, shift, severity)
            for task in tasks
            for shift, severity in task.recipes()
        }
        for model in models:
            forecasts = tbackte.load(dataset, model, tag)
            for task in tasks:
                train = task.train.to_numpy()
                mase_scale = np.abs(train[period:] - train[:-period]).mean()
                base = {"dataset": dataset, "uid": task.uid, "model": model}
                twin_target = target_cache[(task.uid, "none", 0.0)]
                twin_error = (
                    forecasts[tbackte._key(task.uid, "none", 0.0)] - twin_target
                )
                for horizon in tconfig.HORIZONS:
                    common = base | {
                        "horizon": horizon,
                        "mase_scale": mase_scale,
                    }
                    # In-distribution, with all of the targets before the shift.
                    clean = np.arange(0, tconfig.CLEAN - tconfig.HORIZON + 1)
                    error = twin_error[clean, :horizon]
                    target = twin_target[clean, :horizon]
                    metrics = _metrics(error, target)
                    rows.append(
                        common
                        | {"shift": "none", "severity": 0.0, "phase": "clean"}
                        | metrics
                    )
                    for severity in tconfig.LABEL_SEVERITIES:
                        weights = tshifts.label_weights(
                            target.mean(axis=1), severity
                        )
                        new = _metrics(error, target, weights)
                        rows.append(
                            common
                            | {
                                "shift": "label",
                                "severity": severity,
                                "phase": "label",
                            }
                            | new
                            | {f"{k}_twin": v for k, v in metrics.items()}
                            | {"ratio": 1.0}
                        )
                    for phase, positions in phase_slices(task).items():
                        twin = _metrics(
                            twin_error[tconfig.CLEAN + positions, :horizon],
                            twin_target[tconfig.CLEAN + positions, :horizon],
                        )
                        for shift, severity in task.recipes()[1:]:
                            target = target_cache[(task.uid, shift, severity)]
                            error = (
                                forecasts[
                                    tbackte._key(task.uid, shift, severity)
                                ]
                                - target
                            )
                            rows.append(
                                common
                                | {
                                    "shift": shift,
                                    "severity": severity,
                                    "phase": phase,
                                }
                                | _metrics(
                                    error[positions, :horizon],
                                    target[positions, :horizon],
                                )
                                | {f"{k}_twin": v for k, v in twin.items()}
                                | {
                                    "ratio": scale_ratio(
                                        dataset, shift, severity, horizon
                                    )
                                }
                            )
    return pd.DataFrame(rows)


# #############################################################################
# Degradation
# #############################################################################


def _rng() -> np.random.Generator:
    return np.random.default_rng(tconfig.SEED)


def degradation_table(errors: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the degradation with 95% bootstrap intervals over the series.

    The errors are scaled (MASE) and averaged over the series before the ratio.
    """
    rows = []
    keys = ["dataset", "shift", "severity", "phase", "horizon", "model"]
    df = errors[errors["shift"] != "none"]
    for key, group in df.groupby(keys):
        row = dict(zip(keys, key, strict=False))
        draws = _rng().integers(0, len(group), (tconfig.N_BOOT, len(group)))
        ratio = float(group["ratio"].iloc[0])
        for metric in ("mae", "rmse", "mape"):
            scale = 1.0 if metric == "mape" else group["mase_scale"].to_numpy()
            shifted = group[metric].to_numpy() / scale
            twin = group[f"{metric}_twin"].to_numpy() / scale
            if not (np.isfinite(shifted).all() and np.isfinite(twin).all()):
                row[f"delta_{metric}"] = np.nan
                continue
            row[f"delta_{metric}"] = shifted.mean() / twin.mean() - 1
            if metric == "mae":
                boot = shifted[draws].mean(1) / twin[draws].mean(1)
                row["mase_twin"], row["mase_shifted"] = (
                    twin.mean(),
                    shifted.mean(),
                )
                row["delta_adj"] = shifted.mean() / twin.mean() / ratio - 1
                row["adj_low"], row["adj_high"] = (
                    np.percentile(boot, [2.5, 97.5]) / ratio - 1
                )
        rows.append(row)
    return pd.DataFrame(rows)


def recovery_table(
    tag: str, t0_date: str, severity: float = 1.0
) -> pd.DataFrame:
    """
    Compute the adjusted error ratio by number of steps after the shift.
    """
    rows = []
    for dataset in tconfig.DATASETS:
        tasks = [
            t
            for t in tbackte.make_tasks(dataset, t0_date=t0_date)
            if not t.only_clean
        ]
        for model in tconfig.MODELS:
            forecasts = tbackte.load(dataset, model, tag)
            for shift in tconfig.SERIES_SHIFTS:
                num, den = [], []
                for task in tasks:
                    train = task.train.to_numpy()
                    period = tconfig.PERIOD[dataset]
                    scale = np.abs(train[period:] - train[:-period]).mean()
                    h = tconfig.MAIN_HORIZON
                    key = tbackte._key(task.uid, shift, severity)
                    error = forecasts[key] - tbackte.targets(
                        task, shift, severity
                    )
                    twin = forecasts[
                        tbackte._key(task.uid, "none", 0.0)
                    ] - tbackte.targets(task, "none", 0.0)
                    num.append(np.abs(error[:, :h]).mean(1) / scale)
                    den.append(np.abs(twin[tconfig.CLEAN :, :h]).mean(1) / scale)
                num, den = np.mean(num, axis=0), np.mean(den, axis=0)
                # Smooth, since one origin of few series is noisy.
                kernel = np.ones(7) / 7
                ratio = np.convolve(num, kernel, "valid") / np.convolve(
                    den, kernel, "valid"
                )
                ratio /= scale_ratio(dataset, shift, severity, h)
                for step, value in enumerate(ratio):
                    rows.append((dataset, model, shift, step, value))
    return pd.DataFrame(
        rows, columns=["dataset", "model", "shift", "step", "ratio"]
    )


def recovery_time(recovery: pd.DataFrame, limit: float = 1.10) -> pd.DataFrame:
    """
    Compute the first step after which the ratio stays below `limit`.
    """
    rows = []
    for key, group in recovery.groupby(["dataset", "shift", "model"]):
        ratio = group.sort_values("step")["ratio"].to_numpy()
        above = np.flatnonzero(ratio > limit)
        if len(above) == 0:
            steps: float = 0
        elif above[-1] == len(ratio) - 1:
            steps = np.inf
        else:
            steps = above[-1] + 1
        rows.append(key + (steps, ratio.max(), ratio[-30:].mean()))
    return pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "shift",
            "model",
            "recovery_steps",
            "peak",
            "final_ratio",
        ],
    )


# #############################################################################
# Question 1
# #############################################################################


def kendall_w(values: np.ndarray) -> float:
    """
    Compute the agreement of the rankings in the rows (1 = identical).
    """
    ranks = np.apply_along_axis(scipy.stats.rankdata, 1, values)
    n_rows, n_items = ranks.shape
    total = ranks.sum(axis=0)
    spread = ((total - total.mean()) ** 2).sum()
    return float(12 * spread / (n_rows**2 * (n_items**3 - n_items)))


def _delta_tensor(
    errors: pd.DataFrame,
    shift: str,
    phase: str,
    severity: float,
    models: Sequence[str] = tconfig.MODELS,
    *,
    horizon: int = tconfig.MAIN_HORIZON,
    metric: str = "mae",
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """
    Return scaled errors (shifted, twin) as (model, series) for each dataset.

    :param metric: `mae` or `rmse`, both divided by the MASE scale of the series
    """
    df = errors[
        (errors["shift"] == shift)
        & (errors["phase"] == phase)
        & (errors["severity"] == severity)
        & (errors["horizon"] == horizon)
    ]
    out = {}
    for dataset, group in df.groupby("dataset"):
        group = group.assign(
            s=group[metric] / group["mase_scale"],
            t=group[f"{metric}_twin"] / group["mase_scale"],
        )
        shifted = group.pivot(index="model", columns="uid", values="s")
        twin = group.pivot(index="model", columns="uid", values="t")
        order = list(models)
        out[str(dataset)] = (
            shifted.loc[order].to_numpy(),
            twin.loc[order].to_numpy(),
            float(group["ratio"].iloc[0]),
        )
    return out


def ranking_reliability(
    errors: pd.DataFrame, datasets: Sequence[str], *, n_splits: int = 500
) -> pd.DataFrame:
    """
    Compute the agreement of the rankings of two random halves of one dataset.

    If it is low, rankings can disagree across datasets only because of noise.
    """
    rows = []
    for shift in tconfig.SERIES_SHIFTS:
        for phase in ("transition", "settled"):
            tensors = _delta_tensor(errors, shift, phase, 1.0)
            for dataset in datasets:
                s, t, _ = tensors[dataset]
                rng = _rng()
                values = []
                for _ in range(n_splits):
                    order = rng.permutation(s.shape[1])
                    a, b = np.array_split(order, 2)
                    values.append(
                        scipy.stats.spearmanr(
                            s[:, a].mean(1) / t[:, a].mean(1),
                            s[:, b].mean(1) / t[:, b].mean(1),
                        ).statistic
                    )
                rows.append((dataset, shift, phase, np.mean(values)))
    return pd.DataFrame(
        rows, columns=["dataset", "shift", "phase", "split_half"]
    )


def _opposite_by_t_test(
    first: Tuple[np.ndarray, np.ndarray, float],
    second: Tuple[np.ndarray, np.ndarray, float],
    a: int,
    b: int,
    alpha: float,
) -> bool:
    """
    Check an opposite order of two models with t-tests paired by series.

    Percentile intervals of 12 series are too narrow in the tails. The test is on
    the difference of the log degradation of each series.
    """
    signs = []
    for s, t, _ in (first, second):
        log_ratio = np.log(s / t)
        test = scipy.stats.ttest_rel(log_ratio[a], log_ratio[b])
        if not test.pvalue < alpha:
            return False
        signs.append(np.sign(test.statistic))
    return bool(signs[0] != signs[1])


def question1(
    errors: pd.DataFrame, datasets: Sequence[str], severity: float = 1.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Test if the rankings of the models agree across the datasets.

    :return: agreement for each shift and phase, and pairs of models with a
        significant opposite order in two datasets
    """
    rows, flips = [], []
    cases = [
        (s, p) for s in tconfig.SERIES_SHIFTS for p in ("transition", "settled")
    ]
    cases.append(("label", "label"))
    pairs = list(itertools.combinations(range(len(tconfig.MODELS)), 2))
    for shift, phase in cases:
        tensors = _delta_tensor(errors, shift, phase, severity)
        tensors = {d: tensors[d] for d in datasets}
        rng = _rng()
        point = np.array(
            [s.mean(1) / t.mean(1) / r - 1 for s, t, r in tensors.values()]
        )
        boot = np.empty((tconfig.N_BOOT_FLIPS,) + point.shape)
        for d, (s, t, r) in enumerate(tensors.values()):
            draws = rng.integers(
                0, s.shape[1], (tconfig.N_BOOT_FLIPS, s.shape[1])
            )
            boot[:, d] = (s[:, draws].mean(2) / t[:, draws].mean(2) / r - 1).T
        w = kendall_w(point)
        w_boot = np.array([kendall_w(b) for b in boot[: tconfig.N_BOOT]])
        # Null distribution: the rankings are independent across datasets.
        null = np.array(
            [
                kendall_w(rng.permuted(point, axis=1))
                for _ in range(tconfig.N_BOOT)
            ]
        )
        spearman = [
            scipy.stats.spearmanr(a, b).statistic
            for a, b in itertools.combinations(point, 2)
        ]
        low, high = np.percentile(w_boot, [2.5, 97.5])
        # Bonferroni over the pairs of models and of datasets.
        dataset_pairs = list(itertools.combinations(range(len(tensors)), 2))
        alpha = 5 / (len(pairs) * len(tensors))
        n_flips = n_confirmed = 0
        for a, b in pairs:
            diff = boot[:, :, a] - boot[:, :, b]
            lows = np.percentile(diff, alpha / 2, axis=0)
            highs = np.percentile(diff, 100 - alpha / 2, axis=0)
            for d1, d2 in dataset_pairs:
                if (lows[d1] > 0 and highs[d2] < 0) or (
                    highs[d1] < 0 and lows[d2] > 0
                ):
                    n_flips += 1
                    names = list(tensors)
                    confirmed = _opposite_by_t_test(
                        tensors[names[d1]], tensors[names[d2]], a, b, alpha / 100
                    )
                    n_confirmed += confirmed
                    flips.append(
                        {
                            "shift": shift,
                            "phase": phase,
                            "model_a": tconfig.MODELS[a],
                            "model_b": tconfig.MODELS[b],
                            "dataset_1": names[d1],
                            "diff_1": point[d1, a] - point[d1, b],
                            "dataset_2": names[d2],
                            "diff_2": point[d2, a] - point[d2, b],
                            "t_test": confirmed,
                        }
                    )
        rows.append(
            {
                "shift": shift,
                "phase": phase,
                "kendall_w": w,
                "w_low": low,
                "w_high": high,
                "p_value": (1 + (null >= w).sum()) / (1 + len(null)),
                "mean_spearman": float(np.mean(spearman)),
                "n_flips": n_flips,
                "n_flips_t_test": n_confirmed,
                "best": tconfig.MODELS[int(point.mean(0).argmin())],
                "worst": tconfig.MODELS[int(point.mean(0).argmax())],
                "supported": bool(w >= tconfig.Q1_MIN_W and low > 0.5),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(flips)


# #############################################################################
# Question 2
# #############################################################################


def question2(
    errors: pd.DataFrame,
    datasets: Sequence[str],
    *,
    classical: Sequence[str] = tconfig.CLASSICAL,
    foundation: Sequence[str] = tconfig.FOUNDATION,
    severity: float = 1.0,
    horizon: int = tconfig.MAIN_HORIZON,
    metric: str = "mae",
) -> pd.DataFrame:
    """
    Compare the adjusted degradation of the two families, paired by series.

    The bootstrap resamples the series inside each dataset, and the datasets
    have the same weight.
    """
    used = tuple(dict.fromkeys(tuple(classical) + tuple(foundation)))
    index = {m: i for i, m in enumerate(used)}
    rows = []
    cases = [
        (s, p) for s in tconfig.SERIES_SHIFTS for p in ("transition", "settled")
    ]
    cases.append(("label", "label"))
    for shift, phase in cases:
        tensors = _delta_tensor(
            errors, shift, phase, severity, used, horizon=horizon, metric=metric
        )
        rng = _rng()
        stats: Dict[str, List[np.ndarray]] = {
            "c": [],
            "f": [],
            "ec": [],
            "ef": [],
        }
        for dataset in datasets:
            s, t, r = tensors[dataset]
            draws = rng.integers(0, s.shape[1], (tconfig.N_BOOT, s.shape[1]))
            # The first draw is the actual sample.
            draws[0] = np.arange(s.shape[1])
            delta = s[:, draws].mean(2) / t[:, draws].mean(2) / r - 1
            level = s[:, draws].mean(2) / r
            for name, models in (("c", classical), ("f", foundation)):
                rows_idx = [index[m] for m in models]
                stats[name].append(delta[rows_idx].mean(0))
                stats["e" + name].append(level[rows_idx].mean(0))
        mean = {k: np.mean(v, axis=0) for k, v in stats.items()}
        diff = mean["f"] - mean["c"]
        low, high = np.percentile(diff[1:], [2.5, 97.5])
        error_diff = mean["ef"] - mean["ec"]
        error_low, error_high = np.percentile(error_diff[1:], [2.5, 97.5])
        rows.append(
            {
                "shift": shift,
                "phase": phase,
                "delta_classical": mean["c"][0],
                "delta_foundation": mean["f"][0],
                "diff": diff[0],
                "diff_low": low,
                "diff_high": high,
                "mase_classical": mean["ec"][0],
                "mase_foundation": mean["ef"][0],
                "mase_diff": error_diff[0],
                "mase_diff_low": error_low,
                "mase_diff_high": error_high,
                "foundation_better": bool(high < 0),
                "equivalent": bool(
                    low > -tconfig.Q2_EQUIVALENCE
                    and high < tconfig.Q2_EQUIVALENCE
                ),
            }
        )
    return pd.DataFrame(rows)


def across_cells(
    errors_by_tag: Dict[str, pd.DataFrame], datasets: Sequence[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Repeat questions 1 and 2 on each (dataset, shift date) cell.

    The series of a cell share their dates, so they are not independent. Here the
    unit is the cell, with a t-interval over the cells. The cells of one dataset
    are related too, so a t-interval over the means of the datasets is also
    given.

    :return: difference between families over the cells, and agreement of the
        rankings across datasets (same date) and across dates (same dataset)
    """
    groups = {
        "all": tconfig.CLASSICAL,
        "arima": ("arima",),
        "scaled": tconfig.SCALED,
    }
    rows = []
    for tag, errors in errors_by_tag.items():
        for dataset in datasets:
            for name, classical in groups.items():
                q2 = question2(errors, [dataset], classical=classical)
                rows.append(
                    q2[["shift", "phase", "diff"]].assign(
                        tag=tag, dataset=dataset, classical=name
                    )
                )
    cells = pd.concat(rows)
    out = []
    for key, group in cells.groupby(["classical", "shift", "phase"]):
        x = group["diff"].to_numpy()
        half = (
            scipy.stats.t.ppf(0.975, len(x) - 1)
            * x.std(ddof=1)
            / np.sqrt(len(x))
        )
        means = group.groupby("dataset")["diff"].mean().to_numpy()
        n = len(means)
        half_d = scipy.stats.t.ppf(0.975, n - 1) * means.std(ddof=1) / np.sqrt(n)
        out.append(
            key
            + (len(x), x.mean(), x.mean() - half, x.mean() + half, (x < 0).sum())
            + (x.mean() - half_d, x.mean() + half_d, (means < 0).sum())
        )
    families = pd.DataFrame(
        out,
        columns=[
            "classical",
            "shift",
            "phase",
            "n_cells",
            "diff",
            "low",
            "high",
            "n_negative",
            "dataset_low",
            "dataset_high",
            "n_datasets_negative",
        ],
    )
    rows = []
    cases = [
        (s, p) for s in tconfig.SERIES_SHIFTS for p in ("transition", "settled")
    ]
    for shift, phase in cases + [("label", "label")]:
        delta = {}
        for tag, errors in errors_by_tag.items():
            for dataset, (s, t, r) in _delta_tensor(
                errors, shift, phase, 1.0
            ).items():
                if dataset in datasets:
                    delta[(tag, dataset)] = s.mean(1) / t.mean(1) / r - 1
        tags = list(errors_by_tag)
        by_date = [
            kendall_w(np.array([delta[(t, d)] for d in datasets])) for t in tags
        ]
        by_dataset = [
            kendall_w(np.array([delta[(t, d)] for t in tags])) for d in datasets
        ]
        rows.append(
            {
                "shift": shift,
                "phase": phase,
                "w_across_datasets": np.mean(by_date),
                "w_across_datasets_max": np.max(by_date),
                "w_across_dates": np.mean(by_dataset),
                "w_across_dates_min": np.min(by_dataset),
                "w_all_cells": kendall_w(np.array(list(delta.values()))),
            }
        )
    return families, pd.DataFrame(rows)


# #############################################################################
# Question 3
# #############################################################################


def question3(
    datasets: Sequence[str], *, tag: str, t0_date: str
) -> pd.DataFrame:
    """
    Compute the first alarm of each detector on each stream.

    The thresholds come from the clean streams of the other series, so a stream
    is never used to set its own threshold.

    :return: first alarm of each stream, detector, and false-alarm target
    """
    rows = []
    ref, mon = tconfig.REFERENCE, tconfig.MONITOR
    starts = range(0, tconfig.CLEAN - ref - mon + 1, mon)
    for dataset in datasets:
        tasks = tbackte.make_tasks(dataset, t0_date=t0_date)
        target_cache = {
            (task.uid,) + recipe: tbackte.targets(task, *recipe)[:, 0]
            for task in tasks
            for recipe in task.recipes()
        }
        for model in tconfig.MODELS:
            forecasts = tbackte.load(dataset, model, tag)
            error = {
                (task.uid,) + recipe: forecasts[tbackte._key(task.uid, *recipe)][
                    :, 0
                ]
                - target_cache[(task.uid,) + recipe]
                for task in tasks
                for recipe in task.recipes()
            }
            clean_max: Dict[str, Dict[str, List[float]]] = {
                d: {} for d in tdetect.DETECTORS
            }
            scores = {}
            for task in tasks:
                twin = error[(task.uid, "none", 0.0)]
                for detector, func in tdetect.DETECTORS.items():
                    values = []
                    for start in starts:
                        a, b = tdetect.standardize(
                            twin[start : start + ref],
                            twin[start + ref : start + ref + mon],
                        )
                        values.append(float(func(a, b).max()))
                    clean_max[detector][task.uid] = values
                for recipe in task.recipes():
                    e = error[(task.uid,) + recipe]
                    first = tconfig.CLEAN if recipe[0] == "none" else 0
                    a, b = tdetect.standardize(
                        twin[tconfig.CLEAN - ref : tconfig.CLEAN],
                        e[first : first + mon],
                    )
                    for detector, func in tdetect.DETECTORS.items():
                        scores[(task.uid, recipe, detector)] = func(a, b)
            for (uid, recipe, detector), score in scores.items():
                others = np.concatenate(
                    [v for k, v in clean_max[detector].items() if k != uid]
                )
                for fpr in (0.02, 0.05, 0.10, 0.20):
                    threshold = tdetect.calibrate(others, fpr)
                    alarm = tdetect.first_alarm(score, threshold)
                    rows.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "uid": uid,
                            "shift": recipe[0],
                            "severity": recipe[1],
                            "detector": detector,
                            "target_fpr": fpr,
                            "alarm": np.nan if alarm is None else alarm,
                        }
                    )
                # Published default thresholds, and a 1.5x rise of the error.
                default = {"adwin": 1.0, "ddm": 2.0, "visible": 1.5}.get(
                    detector
                )
                if default is not None:
                    alarm = tdetect.first_alarm(score, default)
                    rows.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "uid": uid,
                            "shift": recipe[0],
                            "severity": recipe[1],
                            "detector": detector + "_default",
                            "target_fpr": np.nan,
                            "alarm": np.nan if alarm is None else alarm,
                        }
                    )
    return pd.DataFrame(rows)


def summarize_alarms(
    alarms: pd.DataFrame,
    by: Sequence[str],
    *,
    reference: str = "visible",
    fpr: Optional[float] = tconfig.TARGET_FPR,
) -> pd.DataFrame:
    """
    Compute false alarms, misses, delay, and lead time.

    Steps are capped at the length of the stream, both for an alarm and for a
    visible rise that never come, so that both kinds of misses count.

    :param reference: detector that defines when the error rises visibly
    """
    mon = tconfig.MONITOR
    data = alarms[(alarms["target_fpr"] == fpr) | alarms["target_fpr"].isna()]
    keys = ["dataset", "model", "uid", "shift", "severity"]
    visible = data[data["detector"] == reference].set_index(keys)["alarm"]
    data = data.join(visible.rename("visible"), on=keys)
    clean = data[data["shift"] == "none"]
    by_clean = [b for b in by if b not in ("shift", "severity")]
    false_alarms = clean.groupby(by_clean)["alarm"].agg(
        fpr=lambda x: x.notna().mean(), n_clean="size"
    )
    shifted = data[data["shift"] != "none"].copy()
    shifted["lead"] = shifted["visible"].fillna(mon) - shifted["alarm"].fillna(
        mon
    )
    out = shifted.groupby(list(by)).agg(
        n=("alarm", "size"),
        miss=("alarm", lambda x: x.isna().mean()),
        median_delay=("alarm", "median"),
        median_lead=("lead", "median"),
        mean_lead=("lead", "mean"),
        share_earlier=("lead", lambda x: (x > 0).mean()),
        share_later=("lead", lambda x: (x < 0).mean()),
    )
    return out.join(false_alarms, on=by_clean).reset_index()


# #############################################################################
# Question 4a
# #############################################################################


def question4a(
    errors: pd.DataFrame,
    datasets: Sequence[str],
    severity: float = 1.0,
    *,
    shifts: Sequence[str] = tconfig.SERIES_SHIFTS,
    models: Sequence[str] = tconfig.MODELS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare ways to choose a model for a dataset before it shifts.

    - `accuracy`: lowest clean error on the dataset itself
    - `robustness`: lowest degradation on the other datasets
    - `combined`: lowest clean error x (1 + degradation on the other datasets)

    :return: error after the shift of each choice, and paired comparisons
    """
    clean = errors[
        (errors["phase"] == "clean")
        & (errors["horizon"] == tconfig.MAIN_HORIZON)
    ]
    clean = clean.assign(mase=clean["mae"] / clean["mase_scale"])
    clean_error = clean.groupby(["dataset", "model"])["mase"].mean().unstack()
    rows, samples = [], []
    for shift in shifts:
        for phase in ("transition", "settled"):
            tensors = _delta_tensor(errors, shift, phase, severity)
            keep = [tconfig.MODELS.index(m) for m in models]
            tensors = {
                d: (s[keep], t[keep], r) for d, (s, t, r) in tensors.items()
            }
            delta = {
                d: s.mean(1) / t.mean(1) / r - 1
                for d, (s, t, r) in tensors.items()
            }
            for dataset in datasets:
                others = np.mean(
                    [delta[d] for d in datasets if d != dataset], axis=0
                )
                accuracy = clean_error.loc[dataset, list(models)].to_numpy()
                choices = {
                    "accuracy": int(accuracy.argmin()),
                    "robustness": int(others.argmin()),
                    "combined": int((accuracy * (1 + others)).argmin()),
                }
                s, _, r = tensors[dataset]
                after = s / r
                best = int(after.mean(1).argmin())
                row = {"dataset": dataset, "shift": shift, "phase": phase}
                for name, choice in choices.items():
                    row[f"{name}_model"] = models[choice]
                    row[f"{name}_mase"] = after[choice].mean()
                row |= {
                    "best_model": models[best],
                    "best_mase": after[best].mean(),
                }
                rows.append(row)
                for name in ("robustness", "combined"):
                    ratio = np.log(
                        after[choices[name]] / after[choices["accuracy"]]
                    )
                    for i, value in enumerate(ratio):
                        samples.append((dataset, i, phase, name, value))
    table = pd.DataFrame(rows)
    df = pd.DataFrame(
        samples, columns=["dataset", "i", "phase", "rule", "log_ratio"]
    )
    out = []
    for (phase, rule), group in df.groupby(["phase", "rule"]):
        # A series is the unit: average its shifts first.
        unit = group.groupby(["dataset", "i"])["log_ratio"].mean()
        rng = _rng()
        boots = []
        for dataset in datasets:
            x = unit.loc[dataset].to_numpy()
            boots.append(
                x[rng.integers(0, len(x), (tconfig.N_BOOT, len(x)))].mean(1)
            )
        boot = np.mean(boots, axis=0)
        low, high = np.percentile(boot, [2.5, 97.5])
        point = np.mean([unit.loc[d].mean() for d in datasets])
        out.append(
            {
                "phase": phase,
                "rule": rule,
                "error_change_vs_accuracy": np.expm1(point),
                "low": np.expm1(low),
                "high": np.expm1(high),
                "supported": bool(high < 0),
            }
        )
    return table, pd.DataFrame(out)


# #############################################################################
# Question 4b
# #############################################################################


def _dataset_equal_boot(
    unit: pd.Series, datasets: Sequence[str], rng: np.random.Generator
) -> Tuple[float, float, float]:
    """
    Average the units of each dataset, then the datasets, with a bootstrap.

    :param unit: one value for each series, indexed by (dataset, uid)
    :return: point estimate and 95% interval
    """
    boots, means = [], []
    for dataset in datasets:
        x = unit.loc[dataset].to_numpy()
        means.append(x.mean())
        boots.append(
            x[rng.integers(0, len(x), (tconfig.N_BOOT, len(x)))].mean(1)
        )
    low, high = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
    return float(np.mean(means)), float(low), float(high)


def question4b(
    runs: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compare retraining on alarm with the fixed schedule.

    Each dataset has the same weight, as in the other questions. The unit is a
    series: its log ratios are averaged over the models and the shifts first.

    :param runs: output of `tsshift.retrain.run_all()`, with a `calibration`
        column
    :return: mean error and retrains of each policy, paired tests of alarm versus
        schedule (overall and for each dataset), and the share of the streams
        with
        at least one alarm retrain
    """
    keys = ["calibration", "dataset", "uid", "model", "shift"]
    by_dataset = runs.groupby(
        ["calibration", "dataset", "shift", "model", "policy"], as_index=False
    )[["mase", "retrains"]].mean()
    summary = by_dataset.groupby(
        ["calibration", "shift", "model", "policy"], as_index=False
    )[["mase", "retrains"]].mean()
    wide = runs.pivot_table(
        index=keys, columns="policy", values="mase"
    ).reset_index()
    count = runs.pivot_table(index=keys, columns="policy", values="retrains")
    wide["n_alarm"] = count["alarm"].to_numpy()
    wide["n_schedule"] = count["schedule"].to_numpy()
    wide["log_ratio"] = np.log(wide["alarm"] / wide["schedule"])
    wide["log_never"] = np.log(wide["never"] / wide["schedule"])
    rows = []
    cases = [("all shifts", None)] + [
        (x, x) for x in ("none",) + tconfig.SERIES_SHIFTS
    ]
    for calibration, part0 in wide.groupby("calibration"):
        datasets = sorted(part0["dataset"].unique())
        for name, shift in cases:
            if shift is None:
                part1 = part0[part0["shift"] != "none"]
            else:
                part1 = part0[part0["shift"] == shift]
            for model in ("all",) + tconfig.CLASSICAL:
                part2 = (
                    part1 if model == "all" else part1[part1["model"] == model]
                )
                for scope in ["all"] + datasets:
                    part = (
                        part2
                        if scope == "all"
                        else part2[part2["dataset"] == scope]
                    )
                    used = datasets if scope == "all" else [scope]
                    unit = part.groupby(["dataset", "uid"])[
                        ["log_ratio", "log_never"]
                    ].mean()
                    point, low, high = _dataset_equal_boot(
                        unit["log_ratio"], used, _rng()
                    )
                    never = np.mean(
                        [unit.loc[d, "log_never"].mean() for d in used]
                    )
                    n = part.groupby("dataset")[["n_alarm", "n_schedule"]].mean()
                    saving = 1 - n["n_alarm"].mean() / n["n_schedule"].mean()
                    rows.append(
                        {
                            "calibration": calibration,
                            "shift": name,
                            "model": model,
                            "dataset": scope,
                            "alarm_vs_schedule": np.expm1(point),
                            "low": np.expm1(low),
                            "high": np.expm1(high),
                            "never_vs_schedule": np.expm1(never),
                            "retrain_saving": saving,
                            "supported": bool(
                                np.expm1(high) < tconfig.Q4_MAX_ERROR_LOSS
                                and saving >= tconfig.Q4_MIN_RETRAIN_SAVING
                            ),
                        }
                    )
    alarm = runs[runs["policy"] == "alarm"].assign(
        any_retrain=lambda x: x["retrains"] > 0
    )
    rates = alarm.groupby(["calibration", "dataset", "shift"], as_index=False)[
        "any_retrain"
    ].mean()
    equal = rates.groupby(["calibration", "shift"], as_index=False)[
        "any_retrain"
    ].mean()
    rates = pd.concat([rates, equal.assign(dataset="all")], ignore_index=True)
    return summary, pd.DataFrame(rows), rates
