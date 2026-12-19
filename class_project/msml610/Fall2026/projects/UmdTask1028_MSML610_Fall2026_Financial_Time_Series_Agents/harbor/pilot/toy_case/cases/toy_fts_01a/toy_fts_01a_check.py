"""
Independent check of the toy case, with a plain loop and no pandas.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import csv
import os


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    with open(
        os.path.join(args.input_dir, "prices.csv"), encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "returns.csv")
    with open(path, "w", encoding="utf-8") as file:
        file.write("date,simple_return\n")
        for i, row in enumerate(rows):
            value = ""
            if i > 0:
                curr = float(row["close"])
                prev = float(rows[i - 1]["close"])
                value = repr(curr / prev - 1)
            file.write(f"{row['date']},{value}\n")


if __name__ == "__main__":
    _main()
