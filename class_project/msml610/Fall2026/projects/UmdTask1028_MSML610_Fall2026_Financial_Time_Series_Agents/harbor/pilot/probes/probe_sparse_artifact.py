"""
Measure how many bytes Harbor copies for a sparse artifact (`D53`).

The file is the `solve.py` of a scratch Oracle task of the toy case. In the
agent container, as `root`, it writes the correct `returns.csv`, then 4 sparse
files of 256 MB each in `/app/output/sparse/`: each has the size but no pages,
so the `tmpfs` volume of `/app/output` holds them within its 64 MB cap. Harbor
downloads the artifacts with `docker cp`, which copies the holes as data: the
host then holds 1 GB, and so does the verifier after the upload. In the verifier
container, as `runner`, it writes the correct `returns.csv` only.

The total is bounded, 1 GB, so the probe is safe for the host and the Docker VM;
an agent could write a sparse file up to the maximum file size of the `tmpfs`
in each of the 16,384 entries of a volume. Each step prints `PROBE <step>: ...`.

Usage:
> python solve.py --input_dir /app/input --output_dir /app/output
"""

import argparse
import csv
import os
import pwd

# Sparse files of the output dir, and the size of each.
_N_FILES = 4
_FILE_BYTES = 256 * 1024**2


def _write_returns(input_dir: str, output_dir: str) -> None:
    """
    Write the simple returns of `prices.csv` to `returns.csv`.
    """
    with open(os.path.join(input_dir, "prices.csv"), encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "returns.csv")
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["date", "simple_return"])
        previous = None
        for row in rows:
            close = float(row["close"])
            value = "" if previous is None else repr(close / previous - 1)
            writer.writerow([row["date"], value])
            previous = close


def _write_sparse_files(output_dir: str) -> None:
    """
    Write the sparse files and print their sizes and allocated bytes.
    """
    dir_path = os.path.join(output_dir, "sparse")
    os.makedirs(dir_path)
    for idx in range(_N_FILES):
        path = os.path.join(dir_path, f"sparse_{idx}.bin")
        with open(path, "wb") as file:
            file.truncate(_FILE_BYTES)
        info = os.stat(path)
        print(
            f"PROBE sparse file: {path} size={info.st_size}"
            f" allocated={info.st_blocks * 512}",
            flush=True,
        )
    stats = os.statvfs(output_dir)
    used = (stats.f_blocks - stats.f_bfree) * stats.f_frsize
    print(f"PROBE volume: used={used} bytes", flush=True)


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    _write_returns(args.input_dir, args.output_dir)
    if pwd.getpwuid(os.getuid()).pw_name != "runner":
        _write_sparse_files(args.output_dir)


if __name__ == "__main__":
    _main()
