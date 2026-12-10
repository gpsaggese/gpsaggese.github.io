"""
Store a small set of forecasts, so that the dashboard runs from a fresh clone.

It keeps only the one-step forecasts (the dashboard uses no other horizon) of
two models on the synthetic data, which needs no download. The full forecasts are
in `results/cache` after `run_backtest`.

> python -m experiments.make_demo
"""

import logging

import numpy as np

import tsshift.backtest as tbackte
import tsshift.config as tconfig

_LOG = logging.getLogger(__name__)

DEMO_DIR = tconfig.RESULTS_DIR / "demo"
DEMO_MODELS = ("arima", "chronos_bolt")


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for model in DEMO_MODELS:
        forecasts = tbackte.load("synthetic", model)
        path = DEMO_DIR / f"synthetic__{model}.npz"
        np.savez_compressed(path, **{k: v[:, :1] for k, v in forecasts.items()})
        _LOG.info("%s: %.0f KB", path, path.stat().st_size / 1024)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
