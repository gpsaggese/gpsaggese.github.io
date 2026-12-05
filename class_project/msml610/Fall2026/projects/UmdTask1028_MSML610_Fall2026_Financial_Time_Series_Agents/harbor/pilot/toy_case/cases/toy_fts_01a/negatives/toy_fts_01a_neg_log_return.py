"""
Wrong toy solution: log returns `ln(P_t / P_{t-1})` instead of simple returns.

The verifier must reject it in `T3` and `T5`.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import os

import numpy as np
import pandas as pd


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    df = pd.read_csv(os.path.join(args.input_dir, "prices.csv"))
    df["simple_return"] = np.log(df["close"] / df["close"].shift(1))
    os.makedirs(args.output_dir, exist_ok=True)
    df[["date", "simple_return"]].to_csv(
        os.path.join(args.output_dir, "returns.csv"),
        index=False,
        float_format="%.17g",
    )


if __name__ == "__main__":
    _main()
