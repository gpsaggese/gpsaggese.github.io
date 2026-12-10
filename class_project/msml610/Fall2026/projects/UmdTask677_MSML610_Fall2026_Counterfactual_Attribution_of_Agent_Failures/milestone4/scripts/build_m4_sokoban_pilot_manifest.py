#!/usr/bin/env python3
"""
Freeze the stage 3.1 Sokoban pilot manifest, before any outcome.

Reads  : `experiments/m4_sokoban_pilot_v1/tasks.json` (from
         `scripts/build_sokoban_lite_tasks.py`), `config/sokoban_haiku_think.yaml`
Writes : `experiments/m4_sokoban_pilot_v1/experiment_manifest.json` and
         `freeze.json` (the design sha256), once

Usage:
> .venv/bin/python scripts/build_m4_sokoban_pilot_manifest.py

No model calls, no network. The cap is left empty: it is recorded only after
the approver sets it.
"""

import argparse
import json
import logging
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import m3_runtime.policies as m3poli  # noqa: E402
import sokoban_lite.family as sokfam  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_pilot_v1"
CONFIG = "config/sokoban_haiku_think.yaml"
TASKS = f"experiments/{STAGE}/tasks.json"
POLICY = m3poli.H5
# Measured in M3: Haiku 5.5 at default effort, 778 chess continuations.
M3_USD_PER_CALL = 0.00154


def _job_key(level_id: str) -> str:
    key = re.sub(r"[^0-9A-Za-z]+", "-", level_id.replace(".txt", ""))
    return key


def build_manifest(tasks_doc: dict, config: dict) -> dict:
    """
    Build the pilot manifest from the task file and the configuration.

    :param tasks_doc: task file content
    :param config: agent configuration
    :return: manifest, status `FROZEN_AWAITING_CAP`
    """
    tasks = tasks_doc["tasks"]
    levels = [lev["level_id"] for lev in tasks_doc["levels"]]
    slacks = tasks_doc["slacks"]
    by_key = {(t["level_id"], t["slack_moves"]): t for t in tasks}
    jobs = []
    # Level by level, both slacks together: an early stop leaves both slacks
    # with about as many games.
    for level_id in levels:
        for slack in slacks:
            task = by_key[(level_id, slack)]
            limit = sokfam.step_limit(task, config)
            jobs.append(
                {
                    "job_id": f"{_job_key(level_id)}:slack{slack:02d}:rep00",
                    "kind": "game",
                    "family": sokfam.NAME,
                    "config": config["name"],
                    "policy": POLICY.key,
                    "replicate": 0,
                    "labels": {
                        "level_id": level_id,
                        "slack_moves": slack,
                        "optimal_moves": task["optimal_moves"],
                        "move_limit": task["move_limit"],
                        "step_limit": limit,
                    },
                    "task": task,
                }
            )
    step_limits = [j["labels"]["step_limit"] for j in jobs]
    bound_calls = sum(step_limits)
    manifest = {
        "schema": m4stag.SCHEMA,
        "stage": STAGE,
        "status": "FROZEN_AWAITING_CAP",
        "frozen_before_any_outcome": True,
        "purpose": (
            "Stage 3.1: the cost per Sokoban game for Haiku 5.5 at default "
            "effort on short Boxoban levels, and the move slack at which a "
            "third to two-thirds of games fail, to set stage 3.2."
        ),
        "not_used_for": [
            "Failure labels or blame profiles: stage 3.3 uses new levels.",
            "Claims about Sokoban difficulty in general, other levels or "
            "other models.",
            "Tuning stages 3.2-3.5 on these outcomes beyond the frozen slack "
            "rule and the cost per game.",
        ],
        "family": sokfam.NAME,
        "configs": {
            config["name"]: {
                "path": CONFIG,
                "sha256": m4stag.file_sha256(m4offl.ROOT / CONFIG),
            }
        },
        "files": {
            "tasks": {
                "path": TASKS,
                "sha256": m4stag.file_sha256(m4offl.ROOT / TASKS),
            }
        },
        "policy": {
            "key": POLICY.key,
            "model": POLICY.model,
            "sampling": POLICY.sampling(),
            "fingerprint": POLICY.fingerprint,
            "registry_prices_checked": m3poli.PRICING_CHECKED,
            "pricing_source": m3poli.PRICING_SOURCE,
            "note": "The M3 policy unchanged: no effort sent (the model "
            "default, medium); thinking adaptive; max_tokens 16,000.",
        },
        "tasks": {
            "source": tasks_doc["source"],
            "levels_file": tasks_doc["levels_file"],
            "levels_sha256": tasks_doc["levels_sha256"],
            "seed": tasks_doc["seed"],
            "optimal_band": [tasks_doc["min_optimal"], tasks_doc["max_optimal"]],
            "levels": levels,
            "optimal_moves": [
                lev["optimal_moves"] for lev in tasks_doc["levels"]
            ],
            "slacks": slacks,
            "rule": "Levels drawn in a seeded order from the pinned Boxoban "
            "file; the first 8 whose exact optimal length is 30-40 moves are "
            "kept; each is played once at each slack (move budget = optimal "
            "+ slack).",
        },
        "jobs": jobs,
        "design": {
            "games": len(jobs),
            "levels": len(levels),
            "slacks": slacks,
            "replicates": 1,
            "step_limit_rule": "move budget + extra_steps (6): every `play "
            "move` uses at least one move, so the move budget is the clock",
            "step_limits": [min(step_limits), max(step_limits)],
            "order": "level by level, both slacks together",
            "workers": 2,
        },
        "analysis": {
            "cost": "Cost per game from the ledger and the tapes: mean, "
            "median, max, total; model calls per game.",
            "failures": "Per slack: games not solved / games completed, with "
            "a Wilson 95% interval; end reasons (solved, out_of_moves, "
            "box_on_dead_square, step limit, format errors); the referee's "
            "pivot command.",
            "slack_rule": "Frozen: choose the slack whose failure rate is in "
            "[1/3, 2/3] (3-5 failures of 8). If both are, choose the one "
            "closer to 1/2; on a tie, the larger slack. If neither is, or "
            "fewer than 6 games completed at a slack, run a second small "
            "pilot under a new manifest.",
            "precision": "With 8 games per slack, a failure rate is known only "
            "to about +/-30 pp: the rule picks an operating point, it does not "
            "estimate difficulty.",
            "next": "Stages 3.2-3.5 are re-estimated from the measured cost "
            "per game.",
        },
        "budget": {
            "proposed_cap_usd": 4.0,
            "ledger": f"experiments/{STAGE}/ledger.sqlite",
            "per_request_maximum_usd": POLICY.maximum / m3poli.NANO,
            "workers": 2,
            "estimate": {
                "m3_usd_per_call": M3_USD_PER_CALL,
                "typical_usd": "0.40-1.00: 16 games x 15-30 calls x "
                "$0.0015-0.002 per call",
                "bound_calls": bound_calls,
                "bound_usd": f"{bound_calls * M3_USD_PER_CALL:.2f}-"
                f"{bound_calls * 0.003:.2f}: every game runs to its step "
                "limit, at $0.0015-0.003 per call",
            },
            "cap_sizing": "A request starts only if the spend, the open "
            "reservations and its own $0.665 maximum fit under the cap; a "
            "failed request keeps its maximum. $4 = the bound at $0.003 per "
            "call ($2.65) + 2 workers' reservations ($1.33).",
        },
        "stopping_and_interruption": {
            "hard_stop": "Budget cap; no request starts that could exceed it.",
            "on_transport_failure": "Stop the run. No retries. The job is "
            "recorded as an error.",
            "resume": "Recorded jobs are skipped. Jobs whose last attempt was "
            "stopped by another job's failure rerun from the start.",
            "crash_safety": "Results, progress and the attempt log are fsynced "
            "after every job; before a run or resume, a ledger row for a job "
            "with no record (unless its last attempt ended as interrupted) or "
            "an unsettled reservation stops the run instead of paying again.",
            "no_outcome_driven_expansion": True,
        },
        "execution": {
            "launch": f"bash scripts/launch_m4_stage.sh {STAGE} --live",
            "detached": "tmux session named after the stage; it survives an "
            "SSH disconnect (on this VM linger is off, so systemd-run --user "
            "units would stop when the last session ends)",
            "memory_cap": "ulimit -v 4 GiB inside the session",
            "credentials": "the launcher checks milestone2/.env exists with "
            "mode 600; inside the session it loads the file for this run only "
            "(set -a; . .env; set +a); the key is never read or printed by "
            "the runner",
            "reattach": f"tmux attach -r -t {STAGE}",
            "progress": f".venv/bin/python scripts/stage_status.py --stage {STAGE}",
            "measured_offline": "Solver 0.22 s for 38 levels (38 MB peak); "
            "referee at most 6.6 s per game; mocked dry run of 16 games 52 s, "
            "222 MB peak.",
        },
        "sources_sha256": m4stag.sources_sha256(),
        "authorization": {
            "authorized_usd": None,
            "approved_by": m4stag.APPROVER,
            "authorized_on": None,
            "note": "Approves this 16-game Sokoban pilot only, up to "
            "authorized_usd; no allowance carries over to any other stage.",
        },
        "mid_run_amendments": [],
    }
    return manifest


def main() -> int:
    """
    Build and freeze the manifest; print its summary.

    :return: exit code
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument(
        "--replace-unrun",
        action="store_true",
        help="replace a frozen manifest that never ran live",
    )
    args = ap.parse_args()
    import m4_runtime.generic as m4gene

    tasks_doc = json.loads((m4offl.ROOT / TASKS).read_text())
    config = m4gene.load_config(m4offl.ROOT / CONFIG)
    manifest = build_manifest(tasks_doc, config)
    record = m4stag.freeze(
        m4offl.EXPERIMENTS / STAGE, manifest, replace_unrun=args.replace_unrun
    )
    print(
        json.dumps(
            {
                "stage": STAGE,
                "jobs": len(manifest["jobs"]),
                "design_sha256": record["design_sha256"],
                "budget": manifest["budget"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
