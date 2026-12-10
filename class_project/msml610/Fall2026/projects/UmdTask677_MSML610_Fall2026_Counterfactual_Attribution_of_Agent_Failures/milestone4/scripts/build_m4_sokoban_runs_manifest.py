#!/usr/bin/env python3
"""
Build stage 3.2's manifest (Sokoban natural runs): a draft, or frozen.

30 new levels, each played once at slack +6, the slack the second pilot's
frozen rule chose, with the policy `H5_64K` and at most 5 steps per command.
The manifest also freezes stage 3.3's selection rule (which failed games get
blame profiles, at which decisions, with how many continuations) before any
3.2 outcome; the rule's code, `sokoban_lite/blame_selection.py`, is pinned by
its hash.

Reads  : `experiments/m4_sokoban_runs_v1/tasks.json` (from
         `scripts/build_sokoban_lite_tasks.py --n 30 --seed 33 --slacks 6
         --exclude-from` both pilots' task files),
         `config/sokoban_haiku_think_cap5.yaml`
Writes : `--draft` (default): `experiment_manifest.draft.json`, which no runner
         reads; `--freeze`: `experiment_manifest.json` and `freeze.json`, once

Usage:
> .venv/bin/python scripts/build_m4_sokoban_runs_manifest.py
> .venv/bin/python scripts/build_m4_sokoban_runs_manifest.py --freeze

No model calls, no network. The cap is left empty: it is recorded only after
the approver sets it.
"""

import argparse
import datetime
import json
import logging
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import m3_runtime.policies as m3poli  # noqa: E402
import m4_runtime.policies_m4 as m4poli  # noqa: E402
import sokoban_lite.blame_selection as sokbls  # noqa: E402
import sokoban_lite.capped as sokcap  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_runs_v1"
CONFIG = "config/sokoban_haiku_think_cap5.yaml"
TASKS = f"experiments/{STAGE}/tasks.json"
SELECTION = "sokoban_lite/blame_selection.py"
MAX_STEPS = 5
SLACK = 6
POLICY = m4poli.H5_64K
WORKERS = 2
# Measured in the second pilot (same policy, cap, config and level band).
P2_USD_PER_GAME = 0.040
P2_USD_PER_GAME_BY_SLACK = {2: 0.0423, 4: 0.0449, 6: 0.0325}
P2_USD_PER_REQUEST = 0.00243
# Stage 3.3's rule applied to the second pilot's records (sizing only).
P2_RULE_CONTINUATIONS = 420
P2_USD_PER_CONTINUATION = 0.033


def _job_key(level_id: str) -> str:
    key = re.sub(r"[^0-9A-Za-z]+", "-", level_id.replace(".txt", ""))
    return key


def _selection_rule() -> dict:
    """Return stage 3.3's selection rule, frozen in this manifest."""
    rule = {
        "code": f"{SELECTION} (pinned in `files`); `select(game_rows(results, "
        "truncated), order)` with the results of this stage, the truncated "
        "replies per game from this stage's report, and `order` the job ids "
        "of this manifest",
        "run_order": "the order of the jobs in this manifest, fixed before the "
        "run; not the order in which workers finished",
        "eligible_game": "completed, not solved, no truncated reply (a reply "
        "at the 64,000-token limit with no command), winnable at the start, "
        f"and at least {sokbls.MIN_WINNABLE} winnable decisions",
        "decision": "a command the board accepted, numbered from 1 as the "
        "referee numbers them; refused (over the cap), blocked and `play "
        "show` commands are not decisions",
        "winnable_decisions": "commands 1 to the referee's pivot: sent while "
        "its solver still found a win in the moves left, the pivot included",
        "games": f"the first {sokbls.N_GAMES} eligible games in run order",
        "decisions_per_game": "every winnable decision if there are at most "
        f"{sokbls.MAX_DECISIONS}; otherwise the last {sokbls.MAX_DECISIONS} "
        "up to and including the pivot, so the referee's pivot is always "
        "profiled",
        "arms": list(sokbls.ARMS),
        "continuations_per_arm": sokbls.CONTINUATIONS_PER_ARM,
        "continuation": "forked at the checkpoint before the decision's model "
        "call; keep_original_reply forces the original reply once, "
        "redecide_reply samples a new one; both then play to the end of the "
        "game under this stage's policy, cap, move budget and step limit",
        "maximum": f"{sokbls.N_GAMES} games x {sokbls.MAX_DECISIONS} "
        f"decisions x {len(sokbls.ARMS)} arms x "
        f"{sokbls.CONTINUATIONS_PER_ARM} = "
        f"{sokbls.N_GAMES * sokbls.MAX_DECISIONS * len(sokbls.ARMS) * sokbls.CONTINUATIONS_PER_ARM}"
        " continuations",
        "too_few": f"with fewer than {sokbls.MIN_GAMES} eligible games, stage "
        "3.3 does not run and Sokoban is reported as far as it got, unless "
        "the approver decides otherwise",
        "analysis": "per decision: G = re-decide wins - keep wins (out of 10 "
        "each), Fisher exact p, Holm over all profiled decisions, Newcombe "
        "95% interval; a decision with both arms at 0/10 or both at 10/10 is "
        "uninformative, not no effect. At the pivot the keep arm cannot win "
        "(the referee found no win after it), so G there is the re-decide "
        "win rate",
        "sizing_on_pilot_2": f"applied to the second pilot's records the rule "
        f"selects 6 games, 21 decisions, {P2_RULE_CONTINUATIONS} "
        "continuations; the original games cost on average "
        f"${P2_USD_PER_CONTINUATION} from a selected decision to their end, "
        f"so about ${P2_RULE_CONTINUATIONS * P2_USD_PER_CONTINUATION:.0f} "
        f"(about ${600 * P2_USD_PER_CONTINUATION:.0f} at the maximum). "
        "Stage 3.3 gets its own manifest, preflight and cap",
        "limits": "10 per arm resolves only effects of about 45-50 pp; "
        "decisions after the pivot and in games beyond the first "
        f"{sokbls.N_GAMES} stay unmeasured",
    }
    return rule


def build_manifest(tasks_doc: dict, config: dict) -> dict:
    """
    Build stage 3.2's manifest from the task file and configuration.

    :param tasks_doc: task file content
    :param config: agent configuration (with `max_steps_per_command`)
    :return: manifest, status `DRAFT_AWAITING_APPROVAL`
    """
    family = sokcap.family(MAX_STEPS)
    family.harness(config)
    if tasks_doc["slacks"] != [SLACK]:
        raise ValueError(f"Task file slacks {tasks_doc['slacks']} != [{SLACK}]")
    levels = [lev["level_id"] for lev in tasks_doc["levels"]]
    by_level = {t["level_id"]: t for t in tasks_doc["tasks"]}
    jobs = []
    for level_id in levels:
        task = by_level[level_id]
        limit = family.step_limit(task, config)
        jobs.append(
            {
                "job_id": f"{_job_key(level_id)}:slack{SLACK:02d}:rep00",
                "kind": "game",
                "family": family.name,
                "config": config["name"],
                "policy": POLICY.key,
                "replicate": 0,
                "labels": {
                    "level_id": level_id,
                    "slack_moves": SLACK,
                    "optimal_moves": task["optimal_moves"],
                    "move_limit": task["move_limit"],
                    "step_limit": limit,
                },
                "task": task,
            }
        )
    step_limits = [j["labels"]["step_limit"] for j in jobs]
    bound_calls = sum(step_limits)
    bound_low = bound_calls * P2_USD_PER_REQUEST
    bound_high = bound_calls * 0.003
    reservations = WORKERS * POLICY.maximum / m3poli.NANO
    cap = float(math.ceil(bound_low + reservations))
    typical = len(jobs) * P2_USD_PER_GAME
    low = len(jobs) * min(P2_USD_PER_GAME_BY_SLACK.values())
    high = len(jobs) * max(P2_USD_PER_GAME_BY_SLACK.values())
    files = {
        "tasks": {
            "path": TASKS,
            "sha256": m4stag.file_sha256(m4offl.ROOT / TASKS),
        },
        "blame_selection_3_3": {
            "path": SELECTION,
            "sha256": m4stag.file_sha256(m4offl.ROOT / SELECTION),
        },
    }
    manifest = {
        "schema": m4stag.SCHEMA,
        "stage": STAGE,
        "status": "DRAFT_AWAITING_APPROVAL",
        "frozen_before_any_outcome": True,
        "purpose": (
            "Stage 3.2, Sokoban natural runs: collect natural failures (at "
            "least 4, aiming for 6) with their referee values, for stage "
            "3.3's blame profiles; and freeze stage 3.3's selection rule "
            "before any outcome."
        ),
        "design_basis": {
            "set_by_approver": "2026-12-05: slack +6 as the second pilot's "
            "frozen rule chose; a new seed, excluding both pilots' levels; "
            "about 30 games; H5_64K; at most 5 steps per command; re-cost at "
            "$0.040 per game; stage 3.3's rule frozen here (games, decisions, "
            "10 continuations per arm)",
            "from_the_second_pilot": "clean failure rates +2 7/8, +4 2/6, +6 "
            "4/8; the rule chose +6 (in the band, closer to 1/2). 3 of 394 "
            "replies reached 64,000 tokens; failed games had 1-6 winnable "
            "decisions (chess 1-5); $0.040 per game (+6: $0.0325)",
            "caveat": "+4 and +6 were both in the band and their 95% "
            "intervals overlap widely ([0.10, 0.70] and [0.21, 0.79]); +6 "
            "failing more often than +4 is within noise. +6 is an operating "
            "point, not a measured difficulty step: this stage's failure rate "
            "is reported with its interval beside the pilot's rates",
        },
        "not_used_for": [
            "Tuning stages 3.3-3.5 on these outcomes beyond the frozen "
            "selection rule and the cost per game.",
            "Claims about Sokoban difficulty in general, other levels or "
            "other models.",
        ],
        "family": family.name,
        "configs": {
            config["name"]: {
                "path": CONFIG,
                "sha256": m4stag.file_sha256(m4offl.ROOT / CONFIG),
            }
        },
        "files": files,
        "policy": {
            "key": POLICY.key,
            "model": POLICY.model,
            "sampling": POLICY.sampling(),
            "fingerprint": POLICY.fingerprint,
            "registry_prices_checked": m3poli.PRICING_CHECKED,
            "pricing_source": m3poli.PRICING_SOURCE,
            "note": "As in the second pilot: H5 with max_tokens 64,000 (D9).",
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
            "slacks": [SLACK],
            "rule": "Levels drawn in a seeded order (seed 33; the pilots used "
            "31 and 32) from the pinned Boxoban file, skipping both pilots' "
            "16; the first 30 whose exact optimal length is 30-40 moves are "
            "kept; each is played once at slack +6 (move budget = optimal + "
            "6).",
        },
        "jobs": jobs,
        "design": {
            "games": len(jobs),
            "levels": len(levels),
            "slacks": [SLACK],
            "replicates": 1,
            "max_steps_per_command": MAX_STEPS,
            "step_limit_rule": "move budget + extra_steps (6), as in the pilots",
            "step_limits": [min(step_limits), max(step_limits)],
            "order": "levels in their drawn order",
            "workers": WORKERS,
        },
        "analysis": {
            "per_game": "Referee values: winnable at the start, pivot "
            "command, ending (solved, dead square, move budget used up, step "
            "limit, truncated, format errors, other), commands, refused "
            "commands, truncated replies, cost.",
            "failures": "Every failed game listed with its pivot and its "
            "winnable decisions; the failure rate with its Wilson 95% "
            "interval, beside the second pilot's +4 and +6 rates (the "
            "caveat above).",
            "cost": "Cost per game from the ledger: mean, median, max; calls "
            "per game; replies at the token limit; seconds per call. Stages "
            "3.3-3.5 are re-costed from it.",
            "blame_selection_3_3": _selection_rule(),
        },
        "budget": {
            "proposed_cap_usd": cap,
            "ledger": f"experiments/{STAGE}/ledger.sqlite",
            "per_request_maximum_usd": POLICY.maximum / m3poli.NANO,
            "workers": WORKERS,
            "estimate": {
                "typical_usd": f"{typical:.2f}: {len(jobs)} games x "
                f"${P2_USD_PER_GAME} (the second pilot's mean); "
                f"{low:.2f}-{high:.2f} over its per-slack means (+6: "
                f"${P2_USD_PER_GAME_BY_SLACK[6]})",
                "bound_calls": bound_calls,
                "bound_usd": f"{bound_low:.2f}-{bound_high:.2f}: every game "
                f"runs to its step limit, at ${P2_USD_PER_REQUEST} (the "
                "second pilot's mean per request) to $0.003 per call",
            },
            "cap_sizing": "A request starts only if the spend, the open "
            "reservations and its own "
            f"${POLICY.maximum / m3poli.NANO:.3f} maximum fit under the cap; a "
            f"failed request keeps its maximum. ${cap:.0f} = the bound at "
            f"${P2_USD_PER_REQUEST} per call (${bound_low:.2f}) + {WORKERS} "
            f"workers' reservations (${reservations:.2f}), rounded up.",
        },
        "stopping_and_interruption": {
            "hard_stop": "Budget cap; no request starts that could exceed it.",
            "on_transport_failure": "Stop the run. No retries. The job is "
            "recorded as an error.",
            "resume": "Recorded jobs are skipped. Jobs whose last attempt was "
            "stopped by another job's failure rerun from the start.",
            "crash_safety": "As in the pilots: results, progress and the "
            "attempt log are fsynced after every job; an unsettled "
            "reservation or a ledger row with no record stops the run instead "
            "of paying again.",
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
            "note": "Approves this 30-game stage only, up to authorized_usd; "
            "no allowance carries over to stage 3.3 or any other stage.",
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
        help="freeze the design (otherwise only the draft is written)",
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
        # Unfrozen field: when the design (and 3.3's rule) was frozen.
        manifest["authorization"]["design_frozen_on"] = (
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
