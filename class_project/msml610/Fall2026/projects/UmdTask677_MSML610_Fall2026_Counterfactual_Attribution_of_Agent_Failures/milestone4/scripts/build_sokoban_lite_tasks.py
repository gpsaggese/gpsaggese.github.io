#!/usr/bin/env python3
"""
Build a seeded set of short Sokoban tasks from the pinned Boxoban levels.

Reads  : `milestone3/sokoban/levels/<levels>` (fetch with
         `bash milestone3/sokoban/fetch_levels.sh`)
Writes : the `--out` JSON: kept levels, one task per level and slack, levels
         skipped and why, the seed, the band, the level file's sha256, the
         solver's time and the process's peak memory

Usage:
> .venv/bin/python scripts/build_sokoban_lite_tasks.py --n 8 --seed 31 \
      --min-optimal 30 --max-optimal 40 --slacks 10 20 \
      --out experiments/m4_sokoban_pilot_v1/tasks.json

No model calls, no network.
"""

import argparse
import hashlib
import json
import logging
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import sokoban.tasks as stasks  # noqa: E402
import sokoban_lite.tasks as soktas  # noqa: E402

_LOG = logging.getLogger(__name__)

# Pinned in `milestone3/sokoban/fetch_levels.sh`.
SOURCE = (
    "google-deepmind/boxoban-levels@78011d8c86ad423bfb2e1005012393b4c3c24409"
)


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--levels", default="medium/train/000.txt")
    ap.add_argument("--n", type=int, required=True, help="levels to keep")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--min-optimal", type=int, required=True)
    ap.add_argument("--max-optimal", type=int, required=True)
    ap.add_argument(
        "--slacks",
        type=int,
        nargs="+",
        required=True,
        help="spare moves beyond optimal; one task per level and slack",
    )
    ap.add_argument(
        "--exclude-from",
        type=pathlib.Path,
        nargs="*",
        default=[],
        help="earlier task files whose levels are never kept",
    )
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    return args


def main() -> int:
    """
    Build the task file and print a summary.

    :return: exit code
    """
    args = _parse()
    path = m4offl.M3_DIR / "sokoban" / "levels" / args.levels
    data = path.read_bytes()
    levels = stasks.parse_level_file(data.decode(), args.levels)
    exclude = sorted(
        {
            lev["level_id"]
            for f in args.exclude_from
            for lev in json.loads(f.read_text())["levels"]
        }
    )
    built = soktas.short_levels(
        levels,
        args.n,
        args.seed,
        min_optimal=args.min_optimal,
        max_optimal=args.max_optimal,
        exclude=exclude,
    )
    if len(built["levels"]) != args.n:
        raise RuntimeError(f"Only {len(built['levels'])} levels in the band")
    tasks = soktas.tasks_for_slacks(built["levels"], args.slacks)
    doc = {
        "schema": "caaf.m4.sokoban.tasks/1",
        "source": SOURCE,
        "levels_file": args.levels,
        "levels_sha256": hashlib.sha256(data).hexdigest(),
        "slacks": args.slacks,
        "excluded_from": [str(f) for f in args.exclude_from],
        "excluded_level_ids": exclude,
        **built,
        "tasks": tasks,
        "peak_rss_mb": round(soktas.peak_rss_mb()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    summary = {
        "levels": len(built["levels"]),
        "tasks": len(tasks),
        "optimal": [lev["optimal_moves"] for lev in built["levels"]],
        "skipped": len(built["skipped"]),
        "solver_seconds": built["solver_seconds"],
        "peak_rss_mb": doc["peak_rss_mb"],
        "levels_sha256": doc["levels_sha256"],
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
