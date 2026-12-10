"""
Run the retraining policies.

> python -m experiments.run_retrain
> python -m experiments.run_retrain --calibration matched

The matched calibration changes only the alarm policy, so only that one runs.
"""

import argparse
import logging
import os

for _name in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import tsshift.config as tconfig
import tsshift.retrain as tretrai

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calibration", choices=["original", "matched"], default="original"
    )
    calibration = parser.parse_args().calibration
    logging.basicConfig(level=logging.INFO)
    if calibration == "original":
        df = tretrai.run_all(tconfig.DATASETS)
        name = "retrain_runs"
    else:
        df = tretrai.run_all(
            tconfig.DATASETS, calibration="matched", policies=("alarm",)
        )
        name = "retrain_runs_matched"
    df.to_csv(
        tconfig.TABLES_DIR / f"{name}.csv", index=False, float_format="%.5f"
    )
