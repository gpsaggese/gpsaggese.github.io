#!/usr/bin/env python3
"""
Run a frozen M4 stage: `--preflight` (default), `--dry-run` or `--live`.

- `--preflight`: build and verify every job, then close it without a model
  call; zero API calls, no credential read, network blocked
- `--dry-run`: play every job to the end through the real transport and
  ledger code with a mocked provider; network blocked
- `--live`: the real provider. Refused unless the frozen design and code are
  unchanged, `authorization.authorized_usd` is set in the manifest,
  `ANTHROPIC_API_KEY` is in the environment (never read from a file here,
  never printed) and the ledger agrees with the records. Stops on the first
  transport failure; no retries. Resume is automatic.

Writes, in the stage folder: `results_<mode>.json`, `progress_<mode>.json`,
`attempts_<mode>.json`; live also `ledger.sqlite` and `store/`.

Usage:
> .venv/bin/python scripts/run_m4_stage.py --stage m4_sokoban_pilot_v1 --dry-run
> systemd-run --user --scope -p MemoryMax=3G \\
      .venv/bin/python scripts/run_m4_stage.py --stage m4_sokoban_pilot_v1 --live
"""

import socket

# Kept before any `m4_runtime` import blocks the network, so that an approved
# live stage, and only that, can undo the block.
_REAL_CONNECT = socket.socket.connect
_REAL_CREATE_CONNECTION = socket.create_connection

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

_LOG = logging.getLogger(__name__)


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--stage", help="experiments/<stage>")
    where.add_argument("--stage-dir", type=pathlib.Path, help="stage folder")
    ap.add_argument("--workers", type=int, help="default: the manifest's")
    ap.add_argument("--limit", type=int, default=0, help="first N pending jobs")
    args = ap.parse_args()
    return args


def _live_transport():
    """
    Undo the network block and return litellm's completion function.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise m4stag.StageRefused(
            "ANTHROPIC_API_KEY is not in the environment; refusing to run live"
        )
    socket.socket.connect = _REAL_CONNECT  # type: ignore[method-assign]
    socket.create_connection = _REAL_CREATE_CONNECTION  # type: ignore[assignment]
    import litellm

    litellm.drop_params = False
    return litellm.completion


def main() -> int:
    """
    Run the stage and print its progress summary.

    :return: 0 if every job finished cleanly, 2 if refused, 3 otherwise
    """
    args = _parse()
    stage_dir = args.stage_dir or m4offl.EXPERIMENTS / args.stage
    mode = "live" if args.live else "dryrun" if args.dry_run else "preflight"
    try:
        completion = None
        if mode == "live":
            # Every check that needs no network runs before the block is undone.
            manifest = m4stag.load_stage(stage_dir)
            m4stag.live_cap_usd(manifest)
            completion = _live_transport()
        summary = m4stag.run_stage(
            stage_dir,
            mode,
            workers=args.workers,
            limit=args.limit,
            completion=completion,
        )
    except m4stag.StageRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=1))
    clean = summary["errors"] == 0 and summary["interrupted_pending"] == 0
    return 0 if clean else 3


if __name__ == "__main__":
    raise SystemExit(main())
