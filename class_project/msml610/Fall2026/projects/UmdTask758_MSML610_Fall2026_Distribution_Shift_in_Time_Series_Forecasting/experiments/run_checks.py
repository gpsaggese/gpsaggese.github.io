"""
Checks of the data and of the models that the report cites.

- `energy_raw_extremes.csv`: largest hourly demand of each balancing authority in
  the raw EIA files, before cleaning
- `energy_revisions.csv`: daily values of the stored energy data that a new
  download changes (EIA revises its data)
- `esn_seeds.csv`: settled degradation of the echo state network under covariate
  shift for seeds 0-5 of its random weights (the study uses seed 0)
- `detector_streams_ours.csv`: first alarm of our DDM and ADWIN (published
  thresholds) on 60 simulated streams, which `compare_river.py` compares with the
  `river` library
- `sine_check.csv`: error of each model on a noise-free weekly sine (amplitude
  10), which a good model forecasts almost exactly
- `repeated_values.csv`: days whose value repeats the one of the day before, in
  the clean period and after the shift date, for each real series
- `label_target_error.csv`: rank correlation between the level of the target and
  the error of the clean windows, which the label shift reweights

> python -m experiments.run_checks
"""

import io
import logging

import numpy as np
import pandas as pd
import scipy.stats

import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.data as tdata
import tsshift.shifts as tshifts

_LOG = logging.getLogger(__name__)


def _save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(
        tconfig.TABLES_DIR / f"{name}.csv", index=False, float_format="%.5g"
    )
    _LOG.info("%s: %s rows", name, len(df))


def energy_raw_extremes() -> pd.DataFrame:
    """
    Find the largest hourly demand of each balancing authority in the raw data.
    """
    frames = []
    for year in range(2019, 2027):
        for half in ("Jan_Jun", "Jul_Dec"):
            raw = tdata._get(tdata._EIA_URL.format(year=year, half=half))
            df = pd.read_csv(
                io.BytesIO(raw),
                usecols=["Balancing Authority", "Data Date", "Demand (MW)"],
                thousands=",",
            )
            df.columns = ["uid", "date", "mw"]
            df = df[df["uid"].isin(tconfig.BALANCING_AUTHORITIES)]
            df["mw"] = pd.to_numeric(df["mw"], errors="coerce")
            frames.append(df.dropna())
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for uid, group in df.groupby("uid"):
        top = group.loc[group["mw"].idxmax()]
        rows.append(
            {
                "uid": uid,
                "max_mw": int(top["mw"]),
                "date_of_max": pd.to_datetime(top["date"]).date(),
                "median_mw": int(group["mw"].median()),
                "hours_above_3x_median": int(
                    (group["mw"] > 3 * group["mw"].median()).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def label_target_error() -> pd.DataFrame:
    """
    Correlate the mean target of each clean window with its error.

    The label shift gives more weight to windows with a high target. If their
    error is larger only because the values are larger, the degradation measures
    a harder target, not a less robust model.
    """
    rows = []
    h = tconfig.MAIN_HORIZON
    clean = np.arange(0, tconfig.CLEAN - tconfig.HORIZON + 1)
    for dataset in tconfig.REAL_DATASETS:
        tasks = tbackte.make_tasks(dataset)
        for model in tconfig.MODELS:
            forecasts = tbackte.load(dataset, model)
            for task in tasks:
                target = tbackte.targets(task, "none", 0.0)[clean, :h]
                forecast = forecasts[tbackte._key(task.uid, "none", 0.0)][
                    clean, :h
                ]
                rho = scipy.stats.spearmanr(
                    target.mean(1), np.abs(forecast - target).mean(1)
                ).statistic
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "uid": task.uid,
                        "rho": rho,
                    }
                )
    return pd.DataFrame(rows)


def energy_revisions() -> pd.DataFrame:
    """
    Compare the stored energy data with a new download, on the common dates.
    """
    new, _ = tdata.clean(tdata.download_energy(), calendar="D")
    old = pd.read_parquet(tconfig.DATA_DIR / "energy.parquet")
    both = old.merge(new, on=["unique_id", "ds"], suffixes=("_stored", "_new"))
    both["relative_change"] = both["y_new"] / both["y_stored"] - 1
    changed = both[both["relative_change"].abs() > 1e-9]
    _LOG.info("Common days: %s, changed: %s", len(both), len(changed))
    return changed.assign(n_common=len(both))


def _esn_case(args: tuple) -> dict:
    task, name, seed = args
    import tsshift.models as tmodels

    cls = tmodels.ScaledEsn if name == "esn_scaled" else tmodels.EchoStateNetwork
    model = cls(seed=seed).fit(task.train, tconfig.PERIOD[task.dataset])
    h = tconfig.MAIN_HORIZON
    train = task.train.to_numpy()
    period = tconfig.PERIOD[task.dataset]
    # The MASE scale of the series, as in `compute_errors()`.
    scale = np.abs(train[period:] - train[:-period]).mean()
    out = {}
    settled = np.arange(tconfig.CONTEXT, task.end - task.t0)
    for shift, severity in (("none", 0.0), ("covariate", 1.0)):
        origins = task.origins(shift)
        y = task.values(shift, severity)
        history, target = tshifts.make_windows(y, origins, tconfig.CONTEXT, h)
        error = np.abs(model.predict(history, h, None) - target).mean(1)
        # The twin starts 400 steps earlier, at the end of the training data.
        first = tconfig.CLEAN if shift == "none" else 0
        out[shift] = error[first + settled].mean() / scale
    return {
        "dataset": task.dataset,
        "uid": task.uid,
        "model": name,
        "seed": seed,
    } | out


def esn_seeds() -> pd.DataFrame:
    """
    Measure the settled damage of covariate shift (severity 1) for other seeds.
    """
    import concurrent.futures
    import os

    args = [
        (task, name, seed)
        for dataset in ("energy", "weather")
        for task in tbackte.make_tasks(dataset)
        for name in ("esn", "esn_scaled")
        for seed in range(6)
    ]
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        rows = list(pool.map(_esn_case, args))
    df = pd.DataFrame(rows)
    # As in `degradation_table()`: errors over series, then the ratio, adjusted.
    out = df.groupby(["dataset", "model", "seed"]).agg(
        shifted=("covariate", "mean"), twin=("none", "mean")
    )
    out["delta_adj"] = out["shifted"] / out["twin"] / 2 - 1
    return out.reset_index()


STREAMS_PATH = tconfig.CACHE_DIR / "detector_streams.npy"


def detector_streams() -> pd.DataFrame:
    """
    Simulate 60 streams of errors and find the first alarm of our DDM and ADWIN.

    Each stream has 90 reference values and 60 monitored ones, whose scale grows
    by a factor of 1, 4, or 7 from step 10.
    """
    import tsshift.detect as tdetect

    rng = np.random.default_rng(tconfig.SEED)
    streams = []
    for k in range(60):
        reference = rng.normal(size=tconfig.REFERENCE)
        stream = rng.normal(size=tconfig.MONITOR)
        stream[10:] *= 1 + 3 * (k % 3)
        streams.append(np.r_[reference, stream])
    array = np.array(streams)
    STREAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(STREAMS_PATH, array)
    ref = tconfig.REFERENCE
    rows = []
    for row in array:
        ddm = tdetect.first_alarm(tdetect.ddm_score(row[:ref], row[ref:]), 2.0)
        adwin = tdetect.first_alarm(
            tdetect.adwin_score(row[:ref], row[ref:]), 1.0
        )
        rows.append({"ddm": ddm, "adwin": adwin})
    return pd.DataFrame(rows)


def sine_check() -> pd.DataFrame:
    """
    Forecast a noise-free weekly sine of amplitude 10 around 100 with each model.
    """
    import tsshift.models as tmodels

    t = np.arange(1600)
    y = 100 + 10 * np.sin(2 * np.pi * t / 7)
    series = pd.Series(y, index=pd.date_range("2018-01-01", periods=len(y)))
    origins = np.arange(1300, 1500, 10)
    history, target = tshifts.make_windows(y, origins, tconfig.CONTEXT, 7)
    dates = series.index.to_numpy()[origins[:, None] + np.arange(7)]
    rows = []
    for name in tconfig.MODELS:
        model = tmodels.REGISTRY[name]().fit(series[:1200], 7)
        error = np.abs(model.predict(history, 7, dates) - target).mean()
        rows.append({"model": name, "mae": error})
    return pd.DataFrame(rows)


def repeated_values() -> pd.DataFrame:
    """
    Count the days whose value repeats the one of the day before.

    A repeat can be a fill of the cleaning or a value repeated in the source.
    """
    rows = []
    for dataset in tconfig.REAL_DATASETS:
        for task in tbackte.make_tasks(dataset):
            y = task.series
            clean = y.iloc[task.train_end : task.t0]
            after = y.iloc[task.t0 : task.end + tconfig.HORIZON]
            rows.append(
                {
                    "dataset": dataset,
                    "uid": task.uid,
                    "clean": int((clean.diff() == 0).sum()),
                    "after_t0": int((after.diff() == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    _save(repeated_values(), "repeated_values")
    _save(sine_check(), "sine_check")
    _save(detector_streams(), "detector_streams_ours")
    _save(energy_revisions(), "energy_revisions")
    _save(label_target_error(), "label_target_error")
    if not (tconfig.TABLES_DIR / "energy_raw_extremes.csv").exists():
        _save(energy_raw_extremes(), "energy_raw_extremes")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
