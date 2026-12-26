#!/usr/bin/env python3
"""Build a seeded Sokoban task set from the pinned Boxoban levels.

Reads  : sokoban/levels/<split file> (fetch with bash sokoban/fetch_levels.sh)
Writes : the --out JSON: the tasks, the levels skipped and why, the seed, the
         slack and the level file's SHA-256

Usage:
  .venv/bin/python scripts/build_sokoban_tasks.py --n 20 --seed 1 --slack 20 \
      --out experiments/sokoban_tasks_v1/tasks.json

No model calls, no network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sokoban.tasks as stasks  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="medium/train/000.txt")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--slack", type=int, required=True, help="spare steps beyond optimal"
    )
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    path = ROOT / "sokoban" / "levels" / args.levels
    data = path.read_bytes()
    levels = stasks.parse_level_file(data.decode(), args.levels)
    built = stasks.start_tasks(levels, args.n, args.seed, args.slack)
    doc = {
        "schema": "caaf.sokoban.tasks/1",
        "source": "google-deepmind/boxoban-levels@78011d8c86ad423bfb2e1005012393b4c3c24409",
        "levels_file": args.levels,
        "levels_sha256": hashlib.sha256(data).hexdigest(),
        "slack_moves": args.slack,
        **built,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    opt = [t["optimal_moves"] for t in built["tasks"]]
    print(
        json.dumps(
            {
                "tasks": len(opt),
                "skipped": len(built["skipped"]),
                "optimal_min": min(opt, default=None),
                "optimal_max": max(opt, default=None),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
