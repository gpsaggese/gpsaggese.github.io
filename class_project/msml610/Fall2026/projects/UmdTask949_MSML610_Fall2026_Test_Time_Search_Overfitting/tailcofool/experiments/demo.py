"""Small offline CPU demonstration of the exact selection and overlap calculations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import bon, cofool, ranks
from . import common


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--file", type=Path, help="Canonical Weaver MATH-500 8B parquet"
    )
    args = ap.parse_args()
    if args.file:
        names = ["Skywork", "QRM", "QwenPRM_avg"]
        cols = ["s__" + name for name in names]
        table = pd.read_parquet(args.file)
        data = common.weaver.to_dense(table, cols)
        S, C = data["S"], data["correct"]
        print("Weaver data", args.file.name)
    else:
        rng = np.random.default_rng(949)
        C = rng.random((160, 100)) < 0.4
        err = rng.normal(size=C.shape)
        S = np.stack(
            [
                C + err,
                C + err + 0.35 * rng.normal(size=C.shape),
                C + rng.normal(size=C.shape),
            ],
            axis=2,
        )
        names = ["first", "shared noise", "independent noise"]
        print("Synthetic illustration with two error structures")
    if not np.isfinite(S).all():
        raise ValueError("Complete verifier scores required")
    ok = ranks.informative(C)
    U = ranks.wrong_only_percentiles(S[ok], C[ok])
    q = [0.90, 0.95]
    tail, joint = cofool.tail_counts(U, q)
    expected = cofool.independence_expectation(tail, cofool.cross_moments(U)[2])
    rows = []
    for k in (1, 2):
        lift = joint[:, 0, k].sum(axis=0) / expected[:, 0, k].sum(axis=0)
        aggregate = ranks.percentiles(S[:, :, [0, k]]).mean(axis=2)
        a = bon.bon_accuracy(aggregate, C, [1, 25]).mean(axis=0)
        rows.append([names[0], names[k], *lift, *a])
    print(
        "Wrong-tail lift versus independence and rank-mean accuracy using full-pool ranks"
    )
    print(
        pd.DataFrame(
            rows, columns=["first", "second", "top 10%", "top 5%", "N=1", "N=25"]
        ).to_markdown(index=False, floatfmt=".4f")
    )


if __name__ == "__main__":
    main()
