#!/usr/bin/env python3
"""
Build the second Sokoban pilot's manifest: a draft for review, or frozen.

The second pilot combines the two changes stage 3.1 called for: the policy
`H5_64K` (default effort, max_tokens 64,000) so no reply is cut off while
thinking, and at most 5 steps per `play move`, so a failed game has about as
many winnable decisions as a failed chess run. It tests slacks 2, 4 and 6 on 8
new levels.

Reads  : `experiments/m4_sokoban_pilot_v2/tasks.json` (from
         `scripts/build_sokoban_lite_tasks.py --seed 32 --exclude-from
         experiments/m4_sokoban_pilot_v1/tasks.json`),
         `config/sokoban_haiku_think_cap5.yaml`
Writes : `--draft` (default): `experiment_manifest.draft.json`, which no runner
         reads; `--freeze`: `experiment_manifest.json` and `freeze.json`, once,
         only after the approver accepts the draft

Usage:
> .venv/bin/python scripts/build_m4_sokoban_pilot2_manifest.py
> .venv/bin/python scripts/build_m4_sokoban_pilot2_manifest.py --freeze

No model calls, no network. The cap is left empty: it is recorded only after
the approver sets it.
"""

import argparse
import datetime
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
import m4_runtime.policies_m4 as m4poli  # noqa: E402
import sokoban_lite.capped as sokcap  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_pilot_v2"
PILOT1 = "m4_sokoban_pilot_v1"
CONFIG = "config/sokoban_haiku_think_cap5.yaml"
TASKS = f"experiments/{STAGE}/tasks.json"
MAX_STEPS = 5
POLICY = m4poli.H5_64K
WORKERS = 2
# Measured in stage 3.1: mean cost per request, and the estimate for a game
# under a 5-step cap if the agent played the same moves (pilot 1 report).
P1_USD_PER_REQUEST = 0.00192
P1_CAP5_USD_PER_GAME = 0.0241
# A reply that hit 16,000 tokens in pilot 1 could run 48,000 tokens longer.
P1_SHARE_AT_LIMIT = 10 / 158
EXTRA_USD_PER_LONG_REPLY = 48_000 * 500 / m3poli.NANO
P1_CAP5_CALLS_PER_GAME = 15.7


def _job_key(level_id: str) -> str:
    key = re.sub(r"[^0-9A-Za-z]+", "-", level_id.replace(".txt", ""))
    return key


def build_manifest(tasks_doc: dict, config: dict) -> dict:
    """
    Build the second pilot's manifest from the task file and configuration.

    :param tasks_doc: task file content
    :param config: agent configuration (with `max_steps_per_command`)
    :return: manifest, status `DRAFT_AWAITING_APPROVAL`
    """
    family = sokcap.family(MAX_STEPS)
    family.harness(config)
    tasks = tasks_doc["tasks"]
    levels = [lev["level_id"] for lev in tasks_doc["levels"]]
    slacks = tasks_doc["slacks"]
    by_key = {(t["level_id"], t["slack_moves"]): t for t in tasks}
    jobs = []
    # Level by level, all slacks together: an early stop leaves every slack
    # with about as many games.
    for level_id in levels:
        for slack in slacks:
            task = by_key[(level_id, slack)]
            limit = family.step_limit(task, config)
            jobs.append(
                {
                    "job_id": f"{_job_key(level_id)}:slack{slack:02d}:rep00",
                    "kind": "game",
                    "family": family.name,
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
    reservations = WORKERS * POLICY.maximum / m3poli.NANO
    calls = len(jobs) * P1_CAP5_CALLS_PER_GAME
    typical_low = len(jobs) * P1_CAP5_USD_PER_GAME
    typical_high = (
        typical_low + calls * P1_SHARE_AT_LIMIT * EXTRA_USD_PER_LONG_REPLY
    )
    manifest = {
        "schema": m4stag.SCHEMA,
        "stage": STAGE,
        "status": "DRAFT_AWAITING_APPROVAL",
        "frozen_before_any_outcome": True,
        "purpose": (
            "Second Sokoban pilot (stage 3.1b): the slack at which a third to "
            "two-thirds of games fail, and the cost per game, under the two "
            "changes stage 3.1 called for, to set stage 3.2."
        ),
        "changes_from_pilot_1": {
            "policy": "H5 (max_tokens 16,000) -> H5_64K (max_tokens 64,000; "
            "same model, default effort, adaptive thinking; 900 s timeout). "
            "In pilot 1, 10 of 158 replies spent all 16,000 tokens thinking "
            "and sent no command (5 of 16 games); in M1 chess 1 of 2,551 did. "
            "The prompt is unchanged.",
            "harness": "at most 5 steps per `play move` (sokoban_lite.capped); "
            "a longer command is refused with the board unchanged, like a "
            "blocked one. Pilot 1 games were mostly solved by one whole-"
            "solution command, so a failure's pivot was a 5-15 step command. "
            "With the cap, the failed games' winnable decisions would have "
            "been [3, 4, 2, 1] (pilot 1 estimate) against [2, 2, 5, 1, 5, 3, "
            "5] in M2 chess.",
            "config": "sokoban_haiku_think_cap5: the pilot 1 config plus "
            "`max_steps_per_command: 5` and the two task lines that state it.",
            "slacks": "10, 20 -> 2, 4, 6: in pilot 1 every failure was a dead "
            "position, not a live game out of moves; the clean failure rates "
            "were 1/5 (+10) and 1/6 (+20). Solved clean games used 0-18 moves "
            "over optimal ([0, 0, 1, 1, 4, 4, 5, 10, 18]); with the same moves "
            "the failure rate would be about 0.64 at +2, 0.45 at +4, 0.36 at "
            "+6.",
            "levels": "8 new levels (seed 32), excluding pilot 1's 8; stage "
            "3.2 excludes both pilots' 16.",
            "unchanged": "model, effort, thinking, prompt text otherwise, "
            "step limit rule, format-error rule, level band (30-40 moves), "
            "one game per level and slack, 2 workers.",
            "not_changed_on_purpose": "the game does not end when the "
            "position becomes unwinnable: chess also plays on after its pivot "
            "(in 5 of 7 M2 failed runs, until the fifty-move rule). Pilot 1's "
            "two step-limit games spent $0.15 of $0.30 on `play show` after "
            "their pivot; stage 3.3 decides whether to profile those calls.",
        },
        "not_used_for": [
            "Failure labels or blame profiles: stage 3.3 uses new levels.",
            "Claims about Sokoban difficulty in general, other levels or "
            "other models.",
            "Tuning stages 3.2-3.5 on these outcomes beyond the frozen slack "
            "rule and the cost per game.",
        ],
        "family": family.name,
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
            "note": "H5 with max_tokens 64,000: no effort sent (the model "
            "default, medium); thinking adaptive. Added in "
            "m4_runtime/policies_m4.py; M3's registry file is not edited.",
        },
        "tasks": {
            "source": tasks_doc["source"],
            "levels_file": tasks_doc["levels_file"],
            "levels_sha256": tasks_doc["levels_sha256"],
            "seed": tasks_doc["seed"],
            "excluded_level_ids": tasks_doc["excluded_level_ids"],
            "optimal_band": [tasks_doc["min_optimal"], tasks_doc["max_optimal"]],
            "levels": levels,
            "optimal_moves": [
                lev["optimal_moves"] for lev in tasks_doc["levels"]
            ],
            "slacks": slacks,
            "rule": "Levels drawn in a seeded order from the pinned Boxoban "
            "file, skipping pilot 1's; the first 8 whose exact optimal length "
            "is 30-40 moves are kept; each is played once at each slack (move "
            "budget = optimal + slack).",
        },
        "jobs": jobs,
        "design": {
            "games": len(jobs),
            "levels": len(levels),
            "slacks": slacks,
            "replicates": 1,
            "max_steps_per_command": MAX_STEPS,
            "step_limit_rule": "move budget + extra_steps (6), as in pilot 1",
            "step_limits": [min(step_limits), max(step_limits)],
            "order": "level by level, all slacks together",
            "workers": WORKERS,
        },
        "analysis": {
            "endings": "Every game: solved, dead square, move budget used up, "
            "step limit, truncated (ended by 3 format errors in a row, one of "
            "them a reply at the 64,000-token limit with no command), format "
            "errors, other. Truncated replies counted per game.",
            "clean_games": "A clean game completed with no truncated reply. "
            "Truncation is a harness limit, not an agent failure: the slack "
            "rule uses clean games only.",
            "cost": "Cost per game from the ledger: mean, median, max; calls "
            "per game; replies at the token limit; seconds per call.",
            "decisions": "Calls per game; refused over-long commands; "
            "winnable decisions per failed game (commands up to the "
            "referee's pivot).",
            "slack_rule": "Frozen: a slack counts only with at least 6 clean "
            "games. Choose the slack whose clean failure rate is in [1/3, "
            "2/3]; if several are, the one closer to 1/2; on a tie, the larger "
            "slack. If none is, no slack is chosen: the report gives each "
            "slack's rate and which side of the band it falls, and the "
            "approver sets stage 3.2's slack without a third pilot.",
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
            "workers": WORKERS,
            "estimate": {
                "typical_usd": f"{typical_low:.2f}-{typical_high:.2f}: "
                f"{len(jobs)} games x ${P1_CAP5_USD_PER_GAME} (pilot 1 games "
                "re-costed under the 5-step cap), plus every reply that hit "
                "16,000 tokens in pilot 1 (6.3%) running to 64,000",
                "bound_calls": bound_calls,
                "bound_usd": f"{bound_calls * 0.002:.2f}-"
                f"{bound_calls * 0.003:.2f}: every game runs to its step "
                "limit, at $0.002-0.003 per call (pilot 1: "
                f"${P1_USD_PER_REQUEST} per request)",
            },
            "cap_sizing": "A request starts only if the spend, the open "
            "reservations and its own "
            f"${POLICY.maximum / m3poli.NANO:.3f} maximum fit under the cap; a "
            "failed request keeps its maximum. $4 = the bound at $0.002 per "
            f"call (${bound_calls * 0.002:.2f}) + {WORKERS} workers' "
            f"reservations (${reservations:.2f}); a run that approached the "
            "bound at $0.003 per call would stop at the cap.",
        },
        "stopping_and_interruption": {
            "hard_stop": "Budget cap; no request starts that could exceed it.",
            "on_transport_failure": "Stop the run. No retries. The job is "
            "recorded as an error.",
            "resume": "Recorded jobs are skipped. Jobs whose last attempt was "
            "stopped by another job's failure rerun from the start.",
            "crash_safety": "As in pilot 1: results, progress and the attempt "
            "log are fsynced after every job; an unsettled reservation or a "
            "ledger row with no record stops the run instead of paying again.",
            "no_outcome_driven_expansion": True,
        },
        "execution": {
            "launch": f"bash scripts/launch_m4_stage.sh {STAGE} --live",
            "detached": "tmux session named after the stage",
            "memory_cap": "ulimit -v 4 GiB inside the session",
            "credentials": "the launcher checks milestone2/.env exists with "
            "mode 600 and loads it for this run only; the key is never read "
            "or printed",
            "reattach": f"tmux attach -r -t {STAGE}",
            "progress": f".venv/bin/python scripts/stage_status.py --stage {STAGE}",
        },
        "sources_sha256": None,
        "authorization": {
            "authorized_usd": None,
            "approved_by": m4stag.APPROVER,
            "authorized_on": None,
            "note": "Approves this 24-game Sokoban pilot only, up to "
            "authorized_usd; no allowance carries over to any other stage.",
        },
        "mid_run_amendments": [],
    }
    return manifest


def main() -> int:
    """
    Write the draft, or freeze the manifest; print its summary.

    :return: exit code
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument(
        "--freeze",
        action="store_true",
        help="freeze the approved design (otherwise only the draft is written)",
    )
    args = ap.parse_args()
    import m4_runtime.generic as m4gene

    tasks_doc = json.loads((m4offl.ROOT / TASKS).read_text())
    config = m4gene.load_config(m4offl.ROOT / CONFIG)
    manifest = build_manifest(tasks_doc, config)
    stage_dir = m4offl.EXPERIMENTS / STAGE
    if args.freeze:
        missing = [
            f
            for f in ("sokoban_lite/capped.py", "m4_runtime/policies_m4.py")
            if f"milestone4/{f}" not in m4stag.SOURCES
        ]
        if manifest["family"] not in m4stag.FAMILIES or missing:
            print(
                "Refused: the stage runner does not yet run "
                f"{manifest['family']} or pin {missing}",
                file=sys.stderr,
            )
            return 2
        manifest["status"] = "FROZEN_AWAITING_CAP"
        manifest["sources_sha256"] = m4stag.sources_sha256()
        # Unfrozen field: the approver accepted the draft as is.
        manifest["authorization"]["design_approved_on"] = (
            datetime.date.today().isoformat()
        )
        record = m4stag.freeze(stage_dir, manifest)
        design = record["design_sha256"]
    else:
        m4stag.save_json(stage_dir / "experiment_manifest.draft.json", manifest)
        design = None
    print(
        json.dumps(
            {
                "stage": STAGE,
                "status": manifest["status"],
                "jobs": len(manifest["jobs"]),
                "design_sha256": design,
                "step_limits": manifest["design"]["step_limits"],
                "budget": manifest["budget"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
