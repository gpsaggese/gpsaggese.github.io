"""
Ablation: effect of the context length of Chronos-Bolt on damage and recovery.

> python -m experiments.run_context
"""

import logging
import warnings

import numpy as np
import pandas as pd

import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.models as tmodels
import tsshift.shifts as tshifts

CONTEXTS = (32, 64, 128, 256)

if __name__ == "__main__":
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    rows = []
    h = tconfig.MAIN_HORIZON
    for dataset in tconfig.DATASETS:
        for task in tbackte.make_tasks(dataset):
            if task.only_clean:
                continue
            train = task.train.to_numpy()
            period = tconfig.PERIOD[dataset]
            scale = np.abs(train[period:] - train[:-period]).mean()
            model = tmodels.ChronosBolt().fit(task.train, period)
            origins = task.origins("covariate")
            for shift in ("none",) + tconfig.SERIES_SHIFTS:
                severity = 0.0 if shift == "none" else 1.0
                y = task.values(shift, severity)
                for context in CONTEXTS:
                    history, target = tshifts.make_windows(
                        y, origins, context, h
                    )
                    forecast = model.predict(history, h, None)
                    error = np.abs(forecast - target).mean(1) / scale
                    for step in range(0, len(error) - 6, 7):
                        rows.append(
                            (
                                dataset,
                                task.uid,
                                shift,
                                context,
                                step,
                                error[step : step + 7].mean(),
                            )
                        )
    df = pd.DataFrame(
        rows, columns=["dataset", "uid", "shift", "context", "step", "mase"]
    )
    df = df.groupby(["dataset", "shift", "context", "step"], as_index=False)[
        "mase"
    ].mean()
    df.to_csv(tconfig.TABLES_DIR / "context_ablation.csv", index=False)
