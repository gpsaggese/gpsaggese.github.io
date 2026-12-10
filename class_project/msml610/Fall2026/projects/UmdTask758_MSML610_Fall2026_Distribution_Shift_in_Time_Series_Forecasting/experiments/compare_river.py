"""
Compare our DDM and ADWIN with the ones of the `river` library.

`river` is not in `requirements.txt`, since it needs numpy 2 and the project pins
numpy 1.26 for Moirai. Run `run_checks` first, then this script in an environment
with numpy, pandas, and river:

> python -m experiments.run_checks
> pip install river==0.27.0 pandas
> python experiments/compare_river.py
"""

import pathlib

import numpy as np
import pandas as pd
from river import drift

ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE = 90


def _first(values: list, detector) -> "int | None":
    """
    Return the first step of the stream (after the reference) with a drift.
    """
    for i, value in enumerate(values):
        detector.update(value)
        if detector.drift_detected and i >= REFERENCE:
            return i - REFERENCE
    return None


def main() -> None:
    streams = np.load(ROOT / "results" / "cache" / "detector_streams.npy")
    ours = pd.read_csv(ROOT / "results" / "tables" / "detector_streams_ours.csv")
    rows = []
    for row, (_, mine) in zip(streams, ours.iterrows(), strict=False):
        # Same inputs as our versions: a binary error above the 95th percentile
        # of
        # the reference for DDM, and absolute errors clipped at 6 over 6 for
        # ADWIN.
        wrong = np.abs(row) > np.quantile(np.abs(row[:REFERENCE]), 0.95)
        ddm = _first(
            [bool(x) for x in wrong],
            drift.binary.DDM(warm_start=30, drift_threshold=3.0),
        )
        values = np.clip(np.abs(row), 0, 6) / 6
        adwin = _first(
            [float(x) for x in values],
            drift.ADWIN(
                delta=0.002, clock=1, min_window_length=5, grace_period=10
            ),
        )
        rows.append((mine["ddm"], ddm, mine["adwin"], adwin))
    df = pd.DataFrame(
        rows, columns=["ddm_ours", "ddm_river", "adwin_ours", "adwin_river"]
    )
    out = []
    for name in ("ddm", "adwin"):
        a, b = df[f"{name}_ours"], df[f"{name}_river"].astype(float)
        both = a.notna() & b.notna()
        out.append(
            {
                "detector": name,
                "n_streams": len(df),
                "alarms_ours": int(a.notna().sum()),
                "alarms_river": int(b.notna().sum()),
                "same_alarm_or_not": int((a.notna() == b.notna()).sum()),
                "same_step": int((both & (a == b)).sum()),
                "median_step_gap": float((a - b)[both].abs().median()),
            }
        )
    path = ROOT / "results" / "tables" / "detector_agreement_river.csv"
    pd.DataFrame(out).to_csv(path, index=False)
    print(pd.DataFrame(out))


if __name__ == "__main__":
    main()
