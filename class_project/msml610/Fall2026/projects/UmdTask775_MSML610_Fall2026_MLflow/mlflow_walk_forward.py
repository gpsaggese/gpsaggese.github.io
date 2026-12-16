#!/usr/bin/env python
"""
Run the walk-forward validation of one volatility model and log it to MLflow.

This is the entry point of the `MLproject` file, so that the pipeline can be
run reproducibly with:

> mlflow run . -e main -P model=har -P data=synthetic --env-manager local

It can also be run directly:

> python mlflow_walk_forward.py --model har --data synthetic
"""

import argparse
import logging

import mlflow_utils as mlfutil

_LOG = logging.getLogger(__name__)


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="har",
        choices=["persistence", "har", "gbr", "garch"],
        help="Volatility model to evaluate",
    )
    parser.add_argument(
        "--data",
        default="synthetic",
        choices=["synthetic", "sp500"],
        help="Synthetic GARCH market or real S&P 500 and VIX data from FRED",
    )
    parser.add_argument(
        "--n_splits", type=float, default=5, help="Number of walk-forward folds"
    )
    return parser


def _main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO)
    if args.data == "synthetic":
        prices, vix = mlfutil.simulate_vol_market()
    else:
        prices = mlfutil.load_fred_series("SP500")
        vix = mlfutil.load_fred_series("VIXCLS")
    df = mlfutil.build_vol_dataset(prices, vix)
    # `mlflow run` creates the run and passes its id in the environment, so
    # `log_walk_forward()` logs into that run.
    run_id = mlfutil.log_walk_forward(
        args.model, df, n_splits=int(args.n_splits), data_name=args.data
    )
    _LOG.info("Logged the walk-forward of '%s' in run '%s'", args.model, run_id)


if __name__ == "__main__":
    _main(_parse().parse_args())
