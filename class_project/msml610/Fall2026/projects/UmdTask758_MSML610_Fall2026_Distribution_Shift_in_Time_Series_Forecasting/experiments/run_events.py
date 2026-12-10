"""
Measure the errors around real events with known dates.

Four events are before the release of all three foundation models, which may have
seen them. The tariff shock (2025-04-02) is after the release of Moirai 1.1
(2024-06) and Chronos-Bolt (2024-11), and before TimesFM 2.5 (2025-09).

> python -m experiments.run_events
"""

import logging
import warnings

import numpy as np
import pandas as pd

import tsshift.config as tconfig
import tsshift.data as tdata
import tsshift.models as tmodels
import tsshift.shifts as tshifts

EVENTS = (
    ("energy", "COVID lockdowns", "2020-03-15", None),
    ("energy", "Winter Storm Uri", "2021-02-10", ("ERCO", "SWPP")),
    ("finance", "COVID crash", "2020-02-20", None),
    ("finance", "Tariff shock", "2025-04-02", None),
    ("weather", "Pacific Northwest heat dome", "2021-06-24", ("SEA",)),
)
BEFORE = 60

if __name__ == "__main__":
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    rows = []
    h = tconfig.MAIN_HORIZON
    for dataset, name, date, uids in EVENTS:
        for uid, series in tdata.load(dataset).items():
            if uids is not None and uid not in uids:
                continue
            event = int(series.index.searchsorted(pd.Timestamp(date)))
            train = series.iloc[: event - BEFORE]
            y = series.to_numpy()
            period = tconfig.PERIOD[dataset]
            t = train.to_numpy()
            scale = np.abs(t[period:] - t[:-period]).mean()
            # The targets of the first group end before the event.
            groups = {
                "before": np.arange(event - BEFORE, event - h + 1),
                "after": np.arange(event, event + tconfig.TRANSITION),
            }
            for model_name in tconfig.MODELS:
                model = tmodels.REGISTRY[model_name]().fit(train, period)
                for group, origins in groups.items():
                    history, target = tshifts.make_windows(
                        y, origins, tconfig.CONTEXT, h
                    )
                    dates = series.index.to_numpy()[
                        origins[:, None] + np.arange(h)
                    ]
                    forecast = model.predict(history, h, dates)
                    mase = np.abs(forecast - target).mean() / scale
                    rows.append((dataset, name, uid, model_name, group, mase))
    df = pd.DataFrame(
        rows, columns=["dataset", "event", "uid", "model", "group", "mase"]
    )
    df.to_csv(
        tconfig.TABLES_DIR / "events_runs.csv", index=False, float_format="%.5f"
    )
    print(
        df.groupby(["event", "model", "group"])["mase"].mean().unstack().round(2)
    )
