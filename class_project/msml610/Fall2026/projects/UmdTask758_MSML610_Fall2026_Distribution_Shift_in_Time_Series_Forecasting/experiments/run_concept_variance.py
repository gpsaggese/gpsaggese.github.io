"""
Measure what the concept shift does to real series, and repeat question 2 with a
version that keeps the variance of the residual.

The concept shift rescales the innovations as for an AR(1). Real residuals are
not
AR(1), so their variance changes too. This script:

- writes the lag-1 coefficient and the variance ratio of each shifted residual
  (`concept_shift_properties.csv`)
- forecasts a variant whose drifted residual is rescaled to the variance of the
  original one, and compares the families on it (`q2_concept_var.csv`). It is a
  sensitivity analysis: the main results keep the original shift

> python -m experiments.run_concept_variance
"""

import concurrent.futures
import logging
import os
import time
import warnings

for _name in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import tsshift.analysis as tanalys
import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.models as tmodels
import tsshift.shifts as tshifts

_LOG = logging.getLogger(__name__)

TAG = "concept_var"


def _save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(
        tconfig.TABLES_DIR / f"{name}.csv", index=False, float_format="%.5g"
    )
    _LOG.info("%s: %s rows", name, len(df))


def properties() -> pd.DataFrame:
    """
    Measure the lag-1 coefficient and the variance of each shifted residual.
    """
    rows = []
    for dataset in tconfig.REAL_DATASETS:
        for task in tbackte.make_tasks(dataset):
            y = task.series.to_numpy(dtype=float)
            z = np.log(y) if dataset == "finance" else y
            dates = pd.DatetimeIndex(task.series.index)
            span = slice(task.t0, task.t0 + tshifts.EVALUATED_SPAN)
            for severity in tconfig.SEVERITIES:
                for keep in (False, True):
                    _, residual, drifted = tshifts.concept_residuals(
                        z, dates, task.t0, dataset, severity, keep_variance=keep
                    )
                    coef = tshifts.ar_coef(residual[: task.t0])
                    rows.append(
                        {
                            "dataset": dataset,
                            "uid": task.uid,
                            "severity": severity,
                            "variant": "keep_variance" if keep else "original",
                            "coef_before": coef,
                            "coef_target": tshifts.drifted_coef(coef, severity),
                            "coef_twin_after": tshifts.ar_coef(residual[span]),
                            "coef_after": tshifts.ar_coef(drifted[span]),
                            "variance_ratio": drifted[span].var()
                            / residual[span].var(),
                        }
                    )
    return pd.DataFrame(rows)


def _values(task: tbackte.Task, severity: float) -> np.ndarray:
    return tshifts.inject_shift(
        task.series,
        task.t0,
        task.dataset,
        "concept",
        severity,
        keep_variance=True,
    )


def _forecast(args: Tuple[tbackte.Task, str]) -> Dict[str, np.ndarray]:
    task, model_name = args
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    model = tmodels.REGISTRY[model_name]()
    model.fit(task.train, tconfig.PERIOD[task.dataset])
    origins = task.origins("concept")
    dates = task.series.index.to_numpy()[
        origins[:, None] + np.arange(tconfig.HORIZON)
    ]
    out = {}
    for severity in tconfig.SEVERITIES:
        history, _ = tshifts.make_windows(
            _values(task, severity), origins, tconfig.CONTEXT, tconfig.HORIZON
        )
        forecast = model.predict(history, tconfig.HORIZON, dates)
        out[tbackte._key(task.uid, "concept", severity)] = forecast.astype(
            np.float32
        )
    return out


def run(dataset: str, model: str) -> None:
    """
    Forecast the variant of all the series of a dataset, unless already done.
    """
    path = tbackte.cache_path(dataset, model, TAG)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    args = [(task, model) for task in tbackte.make_tasks(dataset)]
    if model in tconfig.CLASSICAL:
        with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
            parts = list(pool.map(_forecast, args))
    else:
        parts = [_forecast(arg) for arg in args]
    np.savez_compressed(
        path, **{k: v for part in parts for k, v in part.items()}
    )
    logging.disable(logging.NOTSET)
    _LOG.info("%s %s %s: %.0fs", TAG, dataset, model, time.time() - start)


def errors() -> pd.DataFrame:
    """
    Compute the errors of the variant, with the twins of the main run.
    """
    rows: List[Dict] = []
    for dataset in tconfig.REAL_DATASETS:
        tasks = tbackte.make_tasks(dataset)
        period = tconfig.PERIOD[dataset]
        for model in tconfig.MODELS:
            main = tbackte.load(dataset, model)
            variant = tbackte.load(dataset, model, TAG)
            for task in tasks:
                train = task.train.to_numpy()
                mase_scale = np.abs(train[period:] - train[:-period]).mean()
                twin_target = tbackte.targets(task, "none", 0.0)
                twin_error = (
                    main[tbackte._key(task.uid, "none", 0.0)] - twin_target
                )
                for severity in tconfig.SEVERITIES:
                    target = tshifts.make_windows(
                        _values(task, severity),
                        task.origins("concept"),
                        tconfig.CONTEXT,
                        tconfig.HORIZON,
                    )[1]
                    error = (
                        variant[tbackte._key(task.uid, "concept", severity)]
                        - target
                    )
                    for horizon in tconfig.HORIZONS:
                        for phase, pos in tanalys.phase_slices(task).items():
                            twin = tanalys._metrics(
                                twin_error[tconfig.CLEAN + pos, :horizon],
                                twin_target[tconfig.CLEAN + pos, :horizon],
                            )
                            rows.append(
                                {
                                    "dataset": dataset,
                                    "uid": task.uid,
                                    "model": model,
                                    "horizon": horizon,
                                    "mase_scale": mase_scale,
                                    "shift": "concept",
                                    "severity": severity,
                                    "phase": phase,
                                }
                                | tanalys._metrics(
                                    error[pos, :horizon], target[pos, :horizon]
                                )
                                | {f"{k}_twin": v for k, v in twin.items()}
                                | {"ratio": 1.0}
                            )
    return pd.DataFrame(rows)


def main() -> None:
    _save(properties(), "concept_shift_properties")
    import torch

    torch.set_num_threads(os.cpu_count() or 1)
    for model in ("snaive", "esn", "arima", "prophet") + tconfig.FOUNDATION:
        for dataset in tconfig.REAL_DATASETS:
            run(dataset, model)
    variant = errors()
    _save(tanalys.degradation_table(variant), "degradation_concept_var")
    # The main errors, with the concept drift of the real data replaced.
    base = pd.read_parquet(tconfig.CACHE_DIR / "errors.parquet")
    keys = ["dataset", "uid", "model", "horizon", "shift", "severity", "phase"]
    replaced = base.set_index(keys).index.isin(variant.set_index(keys).index)
    combined = pd.concat([base[~replaced], variant], ignore_index=True)
    parts = []
    for severity in tconfig.SEVERITIES:
        for horizon in tconfig.HORIZONS:
            q2 = tanalys.question2(
                combined,
                list(tconfig.REAL_DATASETS),
                severity=severity,
                horizon=horizon,
            )
            parts.append(
                q2[q2["shift"] == "concept"].assign(
                    severity=severity, horizon=horizon
                )
            )
    _save(pd.concat(parts, ignore_index=True), "q2_concept_var")
    parts = []
    for dataset in tconfig.REAL_DATASETS:
        q2 = tanalys.question2(combined, [dataset])
        parts.append(q2[q2["shift"] == "concept"].assign(dataset=dataset))
    _save(pd.concat(parts, ignore_index=True), "q2_concept_var_by_dataset")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
