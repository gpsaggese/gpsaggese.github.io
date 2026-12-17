#!/usr/bin/env python3
"""
Show a stage's progress without disturbing its run: everything is read-only.

Reads the files the runner replaces atomically (`progress_<mode>.json`,
`results_<mode>.json`, `attempts_<mode>.json`), the ledger opened read-only
(live), the last lines of `run_<mode>.log`, and asks tmux whether the stage's
session is running. Never opens the store, never writes. Standard library only.

Usage:
> .venv/bin/python scripts/stage_status.py --stage m4_sokoban_pilot_v1
> .venv/bin/python scripts/stage_status.py --stage m4_sokoban_pilot_v1 --mode dryrun
"""

import argparse
import json
import logging
import pathlib
import sqlite3
import subprocess
import time
from typing import Any, Dict, List

_LOG = logging.getLogger(__name__)

ROOT = pathlib.Path(__file__).resolve().parents[1]
NANO = 1_000_000_000


def _read_json(path: pathlib.Path, default: Any) -> Any:
    if not path.exists():
        return default
    value = json.loads(path.read_text())
    return value


def _tmux(stage: str) -> str:
    """Return `running`, `ended (exit N)` or `no session`."""
    try:
        r = subprocess.run(
            [
                "tmux",
                "list-panes",
                "-s",
                "-t",
                f"={stage}",
                "-F",
                "#{pane_dead} #{pane_dead_status}",
            ],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        # tmux is how a paid stage is launched detached, but reading a stage's
        # progress does not need it, and macOS does not ship it. With no
        # binary there is certainly no session, which is what a non-zero exit
        # from tmux itself means too.
        return "no session"
    if r.returncode != 0:
        state = "no session"
    else:
        dead, _, status = r.stdout.strip().partition(" ")
        state = f"ended (exit {status})" if dead == "1" else "running"
    return state


def _ledger(path: pathlib.Path) -> Dict[str, Any]:
    if not path.exists():
        return {"ledger": "none yet"}
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    try:
        cap = db.execute("select cap from budget_settings").fetchone()[0]
        rows = db.execute(
            "select status, count(*), coalesce(sum(liability), 0), max(created)"
            " from requests group by status"
        ).fetchall()
    finally:
        db.close()
    spent = sum(r[2] for r in rows if r[0] != "reserved")
    reserved = sum(r[2] for r in rows if r[0] == "reserved")
    last = max((r[3] for r in rows if r[3]), default=None)
    out = {
        "cap_usd": cap / NANO,
        "spent_usd": round(spent / NANO, 4),
        "reserved_now_usd": round(reserved / NANO, 3),
        "requests": {r[0]: r[1] for r in rows},
        "seconds_since_last_request": round(time.time() - last)
        if last
        else None,
    }
    return out


def status(stage_dir: pathlib.Path, mode: str) -> Dict[str, Any]:
    """
    Collect a stage's progress.

    :param stage_dir: stage folder
    :param mode: `live`, `dryrun` or `preflight`
    :return: tmux state, job counts, in-flight jobs, ledger and last log lines
    """
    manifest = _read_json(stage_dir / "experiment_manifest.json", {})
    results: List[Dict] = _read_json(stage_dir / f"results_{mode}.json", [])
    attempts: Dict = _read_json(stage_dir / f"attempts_{mode}.json", {})
    recorded = {r["job_id"] for r in results}
    in_flight = sorted(
        j
        for j, a in attempts.items()
        if j not in recorded and a and a[-1].get("ended") is None
    )
    done = [r for r in results if r["status"] == "completed"]
    log = stage_dir / f"run_{mode}.log"
    out = {
        "stage": stage_dir.name,
        "mode": mode,
        "tmux": _tmux(stage_dir.name),
        "jobs_total": len(manifest.get("jobs", [])),
        "recorded": len(results),
        "completed": len(done),
        "won": sum(bool(r["outcome"]["won"]) for r in done),
        "not_completed": sorted(
            f"{r['job_id']}: {r['status']}"
            for r in results
            if r["status"] != "completed"
        ),
        "in_flight": in_flight,
        "cost_usd_completed": round(
            sum(r["outcome"]["cost_usd"] for r in done), 4
        ),
        "ledger": _ledger(stage_dir / "ledger.sqlite")
        if mode == "live"
        else None,
        "log_tail": log.read_text().splitlines()[-3:] if log.exists() else [],
    }
    return out


def main() -> int:
    """
    Print the stage's progress as JSON.

    :return: exit code
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--stage", help="experiments/<stage>")
    where.add_argument("--stage-dir", type=pathlib.Path)
    ap.add_argument(
        "--mode", default="live", choices=["live", "dryrun", "preflight"]
    )
    args = ap.parse_args()
    stage_dir = args.stage_dir or ROOT / "experiments" / args.stage
    print(json.dumps(status(stage_dir, args.mode), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
