#!/usr/bin/env python3
"""
Draw unseen KRvK start positions for the Phase 4 chess scaffold A/B test.

Reads  : the KRvK tablebase (M3 copy), `data/tasks.json`, the files given to
         `--exclude-from`
Writes : `--out` (JSON: the rule, seeds, exclusions and positions)

Usage:
> .venv/bin/python scripts/build_chess_positions.py --n-per-bin 1 \\
>     --seed-base 4677 --prefix m4a \\
>     --out experiments/m4_scaffold_pilot_v1/positions.json

No model calls, no network.
"""

import argparse
import json
import logging
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.generic as m4gene  # noqa: E402,F401  (sets the import paths)
import m4_runtime.chess_family as m4chfa  # noqa: E402
import m4_runtime.stage as m4stag  # noqa: E402

import chess_scaffold.positions as chpos  # noqa: E402

_LOG = logging.getLogger(__name__)


def main() -> int:
    """
    Draw the positions and write them.

    :return: exit code
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--n-per-bin", type=int, required=True)
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("--prefix", required=True, help="id prefix, e.g. m4a")
    ap.add_argument(
        "--exclude-from",
        type=pathlib.Path,
        nargs="*",
        default=[],
        help="earlier position files whose positions are never kept",
    )
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    exclude = chpos.m1_placements() | chpos.file_placements(args.exclude_from)
    positions = chpos.draw(args.n_per_bin, args.seed_base, args.prefix, exclude)
    doc = {
        "schema": "caaf.m4.chess_positions/1",
        "material": "KRvK",
        "rule": "caaf_chess.start_positions(seed=seed_base + bin index) per "
        "dtz bin, White to move, slack 8 half-moves; skipping every position "
        "M1 drew (5 per bin, seeds 677-681), every FEN in data/tasks.json and "
        "every position of the excluded files, by piece placement",
        "dtz_bins": list(chpos.DTZ_BINS),
        "slack_plies": chpos.SLACK_PLIES,
        "n_per_bin": args.n_per_bin,
        "seed_base": args.seed_base,
        "excluded_from": ["data/tasks.json (and M1's generator)"]
        + [str(p) for p in args.exclude_from],
        "excluded_placements": len(exclude),
        "tablebase_sha256": m4chfa.tablebase_sha256(),
        "positions": positions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    m4stag.save_json(args.out, doc)
    summary = [(p["id"], p["fen"], p["moves_left"]) for p in positions]
    print(json.dumps({"positions": summary, "excluded": len(exclude)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
