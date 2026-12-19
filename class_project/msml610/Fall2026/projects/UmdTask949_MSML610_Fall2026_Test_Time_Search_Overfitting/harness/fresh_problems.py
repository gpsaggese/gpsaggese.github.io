#!/usr/bin/env python
"""
Fresh problems for a replication run: MATH test problems that are not in MATH-500.

The first run used the 500 problems of HuggingFaceH4/MATH-500. This stage writes the
problems.parquet of a new run from the other problems of the MATH test set, so that the stages
`generate`, `grade`, ... of harness.py run on problems that no earlier analysis has seen.

Source: nlile/hendrycks-MATH-benchmark at a fixed revision. Its `test` split is MATH-500, and its
`train` split holds the rest of MATH with the same fields: the rows whose `unique_id` starts with
"test/" are the other problems of the MATH test set. A problem is dropped when its id or its text
(after whitespace is normalized) is in MATH-500, when its text occurs twice, or when it has no
answer. The sample is drawn with a fixed seed.

The `dataset` column is "math500", so that `harness.py grade` grades these problems exactly as it
graded the first run. The problem ids start with "mathfresh-".

    python fresh_problems.py --out runs/fresh_math_llama8b --n-problems 500 --seed 0

Needs: pandas pyarrow datasets.
"""

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

SOURCE = "nlile/hendrycks-MATH-benchmark"
REVISION = "465bcdb36f5962aa3512891498966df785fc3c18"
COLUMNS = [
    "problem_id",
    "question",
    "gold",
    "level",
    "subject",
    "unique_id",
    "dataset",
]


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def select(pool, used, n, seed):
    """`n` problems of `pool` (the split with the rest of MATH) that are in the MATH test set and
    not among the `used` problems, as the problems table of a run."""
    fresh = pool[pool.unique_id.str.startswith("test/")].copy()
    fresh["text"] = fresh.problem.map(normalize)
    taken = set(used.problem.map(normalize))
    fresh = fresh[
        ~fresh.unique_id.isin(set(used.unique_id)) & ~fresh.text.isin(taken)
    ]
    fresh = fresh[fresh.answer.astype(str).str.strip() != ""]
    fresh = fresh[~fresh.text.duplicated(keep=False)]
    fresh = fresh.drop_duplicates("unique_id").sort_values("unique_id")
    if len(fresh) < n:
        raise ValueError(f"Only {len(fresh)} fresh problems for a sample of {n}")
    fresh = fresh.sample(n=n, random_state=seed).sort_values("unique_id")
    out = pd.DataFrame(
        {
            "problem_id": [f"mathfresh-{i:04d}" for i in range(n)],
            "question": fresh.problem.to_numpy(),
            "gold": fresh.answer.astype(str).to_numpy(),
            "level": fresh.level.to_numpy(),
            "subject": fresh.subject.to_numpy(),
            "unique_id": fresh.unique_id.to_numpy(),
            "dataset": "math500",
        }
    )
    return out[COLUMNS]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True, help="new run directory")
    ap.add_argument("--n-problems", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "problems.parquet").exists():
        raise SystemExit(
            f"{out} already has its problems: choose a new run directory"
        )
    from datasets import load_dataset

    pool = load_dataset(SOURCE, split="train", revision=REVISION).to_pandas()
    used = load_dataset(SOURCE, split="test", revision=REVISION).to_pandas()
    if len(used) != 500:
        raise SystemExit(
            "Expected the 500 problems of MATH-500 in the test split"
        )
    problems = select(pool, used, a.n_problems, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    problems.to_parquet(out / "problems.parquet", index=False)
    log = {
        "stage": "problems",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": {
            "cmd": "fresh_problems",
            "out": str(a.out),
            "dataset": "math_fresh",
            "n_problems": a.n_problems,
            "seed": a.seed,
            "source": SOURCE,
            "revision": REVISION,
        },
        "versions": {},
    }
    (out / "manifest.json").write_text(json.dumps([log], indent=1))
    print(
        f"wrote {len(problems)} problems to {out / 'problems.parquet'} | subjects: "
        + ", ".join(
            f"{k} {v}" for k, v in problems.subject.value_counts().items()
        )
    )


if __name__ == "__main__":
    main()
