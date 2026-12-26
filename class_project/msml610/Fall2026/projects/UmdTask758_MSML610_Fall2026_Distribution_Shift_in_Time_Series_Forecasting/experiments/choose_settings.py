"""
Choose the Moirai patch size on data before any clean or shifted period.

> python -m experiments.choose_settings
"""

import time

import numpy as np
import pandas as pd

import tsshift.config as tconfig
import tsshift.data as tdata
import tsshift.models as tmodels
import tsshift.shifts as tshifts

if __name__ == "__main__":
    rows = []
    for dataset in tconfig.REAL_DATASETS:
        for uid, series in list(tdata.load(dataset).items())[:6]:
            t0 = series.index.searchsorted(pd.Timestamp(tconfig.T0_DATE))
            end = t0 - tconfig.CLEAN - tconfig.HORIZON
            origins = np.arange(end - 300, end, 10)
            y = series.to_numpy()
            history, target = tshifts.make_windows(
                y, origins, tconfig.CONTEXT, 7
            )
            scale = np.abs(y[7:end] - y[:end][:-7]).mean()
            for patch in (8, 16, 32):
                model = tmodels.Moirai(patch).fit(series[:end], 7)
                start = time.time()
                forecast = model.predict(history, 7, None)
                mase = np.abs(forecast - target).mean() / scale
                rows.append((dataset, uid, patch, mase, time.time() - start))
    df = pd.DataFrame(rows, columns=["dataset", "uid", "patch", "mase", "secs"])
    print(df.groupby("patch")[["mase", "secs"]].mean().round(3))
    print(
        df.pivot_table(index="dataset", columns="patch", values="mase").round(3)
    )
    df.drop(columns="secs").to_csv(
        tconfig.TABLES_DIR / "moirai_patch.csv", index=False
    )
