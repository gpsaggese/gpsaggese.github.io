"""
Run all the backtests. The results are cached, so it can be restarted.

> python -m experiments.run_backtest
> python -m experiments.run_backtest --tag spring
"""

import argparse
import logging
import os

# Set before importing numpy: the workers use one thread each.
for _name in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import torch

import tsshift.backtest as tbackte
import tsshift.config as tconfig

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", choices=list(tconfig.DATES), default="main")
    tag = parser.parse_args().tag
    logging.basicConfig(level=logging.INFO)
    # The foundation models run in this process and use all the cores.
    torch.set_num_threads(os.cpu_count() or 1)
    datasets = tconfig.DATASETS if tag == "main" else tconfig.REAL_DATASETS
    # Run the cheap models first.
    models = ("snaive", "esn", "arima", "prophet") + tconfig.SCALED
    for model in models + ("chronos_bolt", "timesfm", "moirai"):
        for dataset in datasets:
            tbackte.run(dataset, model, tag=tag, t0_date=tconfig.DATES[tag])
