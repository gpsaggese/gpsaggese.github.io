#!/usr/bin/env python
"""
Download the published SWE-bench, GAIA and MLE-bench leaderboard results and
build the unified scores table.

The data comes from:
- `SWE-bench/swe-bench.github.io`, file `data/leaderboards.json`, at a fixed
  commit
- `openai/mle-bench`, file `README.md` (leaderboard table), at a fixed commit
- The Hugging Face dataset `gaia-benchmark/results_public` (config `2023`),
  through the datasets-server, which serves its latest revision

The script saves slim snapshots plus `provenance.json` (URL, revision, download
date and sha256 of each file) under `<dst_dir>/raw/`, then builds
`<dst_dir>/scores.csv.gz` from them and from the hand-typed results in
`<dst_dir>/manual/` (DSBench, which publishes results only in its paper),
mapping model names with `<dst_dir>/model_aliases.csv`. Only the download
needs internet. The notebooks and tests read the saved files.

# Usage Example
- Download the data into `data`, replacing the current files:
> fetch_leaderboards.py --dst_dir data --overwrite
- Rebuild `data/scores.csv.gz` from the snapshots already in `data/raw/`,
  without downloading:
> fetch_leaderboards.py --dst_dir data --overwrite --no_download
- Use a different commit of `SWE-bench/swe-bench.github.io`:
> fetch_leaderboards.py --dst_dir data --overwrite --swe_bench_sha <commit>
- Download only MLE-bench, keeping the other snapshots and their provenance:
> fetch_leaderboards.py --dst_dir data --overwrite --benchmarks mle_bench

Import as:

import fetch_leaderboards as fetlead
"""

import argparse
import logging
import os
from typing import Callable, Dict, Tuple

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hparser as hparser
import helpers.hselect_input_output as hseinout

import benchmarking_agents_utils as bagutil

_LOG = logging.getLogger(__name__)

# Snapshot file and download function of each benchmark. Each function takes
# the destination dir and the pinned version (commit or dataset revision).
_FETCHERS: Dict[str, Tuple[str, Callable[[str, str], Dict[str, str]]]] = {
    "swe_bench": (
        bagutil.SWE_BENCH_FILE,
        lambda dst_dir, sha: bagutil.fetch_swe_bench(dst_dir, sha=sha),
    ),
    "gaia": (
        bagutil.GAIA_FILE,
        lambda dst_dir, rev: bagutil.fetch_gaia(dst_dir, revision=rev),
    ),
    "mle_bench": (
        bagutil.MLE_BENCH_FILE,
        lambda dst_dir, sha: bagutil.fetch_mle_bench(dst_dir, sha=sha),
    ),
}


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    hseinout.add_dst_dir_arg(
        parser, dst_dir_required=False, dst_dir_default="data"
    )
    parser.add_argument(
        "--swe_bench_sha",
        action="store",
        default=bagutil.SWE_BENCH_SITE_SHA,
        help="Commit of `SWE-bench/swe-bench.github.io` to read from",
    )
    parser.add_argument(
        "--gaia_revision",
        action="store",
        default=bagutil.GAIA_REVISION,
        help="Expected revision of `gaia-benchmark/results_public`",
    )
    parser.add_argument(
        "--mle_bench_sha",
        action="store",
        default=bagutil.MLE_BENCH_SHA,
        help="Commit of `openai/mle-bench` to read from",
    )
    parser.add_argument(
        "--benchmarks",
        action="store",
        default=",".join(_FETCHERS),
        help="Comma-separated benchmarks to download; the others keep their "
        "saved snapshots and provenance",
    )
    parser.add_argument(
        "--no_download",
        action="store_true",
        help="Only rebuild `scores.csv.gz` from the snapshots in "
        "`<dst_dir>/raw`",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    dst_dir = hseinout.parse_dst_dir_arg(args)
    raw_dir = os.path.join(dst_dir, "raw")
    if not args.no_download:
        benchmarks = args.benchmarks.split(",")
        hdbg.dassert_is_subset(benchmarks, list(_FETCHERS))
        hio.create_dir(raw_dir, incremental=True)
        # Download the requested snapshots.
        versions = {
            "swe_bench": args.swe_bench_sha,
            "gaia": args.gaia_revision,
            "mle_bench": args.mle_bench_sha,
        }
        entries = {}
        for benchmark in benchmarks:
            file_name, fetch = _FETCHERS[benchmark]
            entries[file_name] = fetch(raw_dir, versions[benchmark])
        # Save where they came from, keeping the entries of the others.
        file_name = os.path.join(raw_dir, bagutil.PROVENANCE_FILE)
        bagutil.update_provenance(file_name, entries)
        _LOG.info("Saved %s and their provenance in '%s'", benchmarks, raw_dir)
    # Build the unified table.
    manual_dir = os.path.join(dst_dir, "manual")
    aliases_file = os.path.join(dst_dir, bagutil.ALIASES_FILE)
    df = bagutil.build_scores_table(
        raw_dir, manual_dir=manual_dir, aliases_file=aliases_file
    )
    file_name = os.path.join(dst_dir, bagutil.SCORES_FILE)
    # A fixed gzip time keeps the bytes the same for the same table.
    df.to_csv(
        file_name, index=False, compression={"method": "gzip", "mtime": 0}
    )
    _LOG.info("Saved %s rows in '%s'", len(df), file_name)


if __name__ == "__main__":
    _main(_parse())
