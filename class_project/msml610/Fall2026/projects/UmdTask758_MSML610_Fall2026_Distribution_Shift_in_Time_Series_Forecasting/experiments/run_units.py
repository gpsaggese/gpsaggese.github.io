"""
Sensitivity: covariate shift of temperature in Fahrenheit and in Celsius.

A change of scale depends on where the zero of the unit is, unlike for demand and
volatility.

> python -m experiments.run_units
"""

import logging
import os

for _name in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import warnings

import numpy as np
import pandas as pd
import torch

import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.models as tmodels
import tsshift.shifts as tshifts

if __name__ == "__main__":
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    torch.set_num_threads(os.cpu_count() or 1)
    h = tconfig.MAIN_HORIZON
    rows = []
    for task in tbackte.make_tasks("weather"):
        for unit in ("fahrenheit", "celsius"):
            series = task.series
            if unit == "celsius":
                series = (series - 32) * 5 / 9
            train = series.iloc[: task.train_end]
            origins = np.arange(task.t0, task.t0 + tconfig.TRANSITION)
            dates = series.index.to_numpy()[origins[:, None] + np.arange(h)]
            for name in tconfig.MODELS:
                model = tmodels.REGISTRY[name]().fit(train, 7)
                mae = []
                for severity in (0.0, 1.0):
                    y = tshifts.inject_shift(
                        series, task.t0, "weather", "covariate", severity
                    )
                    history, target = tshifts.make_windows(
                        y, origins, tconfig.CONTEXT, h
                    )
                    forecast = model.predict(history, h, dates)
                    mae.append(np.abs(forecast - target).mean())
                rows.append((task.uid, unit, name, mae[0], mae[1]))
    df = pd.DataFrame(rows, columns=["uid", "unit", "model", "twin", "shifted"])
    out = df.groupby(["unit", "model"], as_index=False)[
        ["twin", "shifted"]
    ].mean()
    out["delta_adj"] = out["shifted"] / out["twin"] / 2 - 1
    out.to_csv(
        tconfig.TABLES_DIR / "units.csv", index=False, float_format="%.5g"
    )
