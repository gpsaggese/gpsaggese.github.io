#!/usr/bin/env python3
"""
Build the Phase 4b chess scaffold A/B manifest: a draft, or frozen.

480 games, the size the frozen rule set from the 4a pilot's cost: 120 unseen
positions x 2 arms x 2 games. The baseline arm is the unchanged `ChessEnv`
with `chess_haiku_think_steps2`; the changed arm is the scaffold (F1 `play
replies`, F2 clock line) with `chess_haiku_think_scaffold_v2`, the config the
4a re-pilot used. The cost estimate comes from the re-pilot's report.

Reads  : `experiments/m4_scaffold_ab_v1/positions.json` (from
         `scripts/build_chess_positions.py --n-per-bin 24 --seed-base 5677
         --prefix m4b --exclude-from experiments/m4_scaffold_pilot_v1/
         positions.json`), both arms' configs,
         `experiments/m4_scaffold_pilot_v2/report.json` (cost per game)
Writes : `--draft` (default): `experiment_manifest.draft.json`, which no runner
         reads; `--freeze`: `experiment_manifest.json` and `freeze.json`, once

Usage:
> .venv/bin/python scripts/build_m4_scaffold_ab_manifest.py --workers 4
> .venv/bin/python scripts/build_m4_scaffold_ab_manifest.py --workers 4 --freeze

No model calls, no network. The cap is left empty: it is recorded only after
the approver sets it.
"""

import argparse
import datetime
import json
import logging
import math
import pathlib
import sys
from typing import Dict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import chess_scaffold.scaffold as chscaf  # noqa: E402
import m3_runtime.policies as m3poli  # noqa: E402
import m4_runtime.chess_family as m4chfa  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_scaffold_ab_v1"
POSITIONS = f"experiments/{STAGE}/positions.json"
PILOT = "m4_scaffold_pilot_v2"
ARMS = {
    "baseline": ("chess", "config/chess_haiku_think_steps2.yaml"),
    "scaffold": (chscaf.NAME, "config/chess_haiku_think_scaffold_v2.yaml"),
}
REPLICATES = 2
POLICY = m3poli.H5
# Frozen in the 4a pilot (v1): 480 games if its mean cost per game was at most
# $0.015; it was $0.0064.
SIZE_RULE = {"threshold_usd": 0.015, "v1_mean_usd": 0.0064, "games": 480}
# The cap covers this multiple of the expected spend, plus the reservations.
COST_MARGIN = 2.5


def build_manifest(
    positions_doc: Dict, configs: Dict[str, Dict], pilot: Dict, workers: int
) -> Dict:
    """
    Build the A/B manifest.

    :param positions_doc: positions file content
    :param configs: arm -> agent configuration
    :param pilot: the 4a re-pilot's `report.json`
    :param workers: parallel games
    :return: manifest, status `DRAFT_AWAITING_APPROVAL`
    """
    families = {"chess": m4chfa.family(), chscaf.NAME: chscaf.family()}
    for arm, (fam, _) in ARMS.items():
        families[fam].harness(configs[arm])
    jobs = []
    # Position by position, the arms interleaved: an early stop leaves both
    # arms with the same positions and replicates.
    for pos in positions_doc["positions"]:
        task = {"start_fen": pos["fen"]}
        for rep in range(REPLICATES):
            for arm, (fam, _) in ARMS.items():
                limit = families[fam].step_limit(task, configs[arm])
                if limit != 2 * pos["moves_left"] + 6:
                    raise ValueError(f"Step limit differs at {pos['id']}")
                jobs.append(
                    {
                        "job_id": f"{pos['id']}:{arm}:rep{rep:02d}",
                        "kind": "game",
                        "family": fam,
                        "config": configs[arm]["name"],
                        "policy": POLICY.key,
                        "replicate": rep,
                        "labels": {
                            "position_id": pos["id"],
                            "arm": arm,
                            "dtz": pos["dtz"],
                            "moves_left": pos["moves_left"],
                            "step_limit": limit,
                        },
                        "task": task,
                    }
                )
    if len(jobs) != SIZE_RULE["games"]:
        raise ValueError(f"{len(jobs)} jobs, the frozen rule set 480")
    step_limits = [j["labels"]["step_limit"] for j in jobs]
    per_game = {a: v["cost_per_game_usd"] for a, v in pilot["per_arm"].items()}
    calls = {a: v["calls_per_game"] for a, v in pilot["per_arm"].items()}
    n_arm = len(jobs) // 2
    typical = sum(n_arm * c for c in per_game.values())
    reservations = workers * POLICY.maximum / m3poli.NANO
    cap = float(math.ceil(COST_MARGIN * typical + reservations))
    bound_calls = sum(step_limits)
    total_calls = sum(n_arm * c for c in calls.values())
    manifest = {
        "schema": m4stag.SCHEMA,
        "stage": STAGE,
        "status": "DRAFT_AWAITING_APPROVAL",
        "frozen_before_any_outcome": True,
        "purpose": (
            "Phase 4b: does the changed scaffold (F1 `play replies` with its "
            "task line, F2 clock line) change the win rate on unseen KRvK "
            "positions? 240 games per arm, the same positions in both."
        ),
        "not_used_for": [
            "Saying which fix helped: both are in one arm (decided Thu, Dec 3).",
            "Claims beyond KRvK, Haiku 5.5 at default effort and these "
            "positions' difficulty bins.",
            "Tuning the scaffold on these outcomes.",
        ],
        "family": "chess",
        "arms": {
            "baseline": "caaf_chess.ChessEnv unchanged; config "
            "chess_haiku_think_steps2 (the Milestone 1 config with "
            "step_multiplier 2)",
            "scaffold": "chess_scaffold.scaffold.ScaffoldChessEnv (F1, F2); "
            "config chess_haiku_think_scaffold_v2: the baseline config plus "
            "the `play replies` help line and the task line asking the agent "
            "to check critical moves with it (as in the 4a re-pilot)",
            "difference": "Only the scaffold and its two prompt lines: same "
            "model, policy, positions and step limit. Neither fix reveals a "
            "tablebase value.",
        },
        "configs": {
            cfg["name"]: {
                "path": ARMS[arm][1],
                "sha256": m4stag.file_sha256(m4offl.ROOT / ARMS[arm][1]),
            }
            for arm, cfg in configs.items()
        },
        "files": {
            "positions": {
                "path": POSITIONS,
                "sha256": m4stag.file_sha256(m4offl.ROOT / POSITIONS),
            }
        },
        "policy": {
            "key": POLICY.key,
            "model": POLICY.model,
            "sampling": POLICY.sampling(),
            "fingerprint": POLICY.fingerprint,
            "registry_prices_checked": m3poli.PRICING_CHECKED,
            "pricing_source": m3poli.PRICING_SOURCE,
            "note": "The M3 chess policy unchanged (D9: chess stays at 16,000).",
        },
        "tasks": {
            "material": positions_doc["material"],
            "rule": positions_doc["rule"],
            "dtz_bins": positions_doc["dtz_bins"],
            "slack_plies": positions_doc["slack_plies"],
            "seed_base": positions_doc["seed_base"],
            "excluded_from": positions_doc["excluded_from"],
            "positions": [p["id"] for p in positions_doc["positions"]],
            "fens": [p["fen"] for p in positions_doc["positions"]],
            "tablebase_sha256": positions_doc["tablebase_sha256"],
        },
        "jobs": jobs,
        "design": {
            "games": len(jobs),
            "positions": len(positions_doc["positions"]),
            "per_bin": positions_doc["n_per_bin"],
            "arms": list(ARMS),
            "replicates": REPLICATES,
            "size_rule": SIZE_RULE,
            "step_limit_rule": "2 x White's moves left before the fifty-move "
            "rule + 6, in both arms; every command (`play show` and `play "
            "replies` included) uses one step",
            "step_limits": [min(step_limits), max(step_limits)],
            "order": "position by position; per position rep00 baseline, "
            "rep00 scaffold, rep01 baseline, rep01 scaffold",
            "workers": workers,
            "workers_basis": "Set from the rate-limit headers the 4a re-pilot "
            "recorded (account information, kept out of git): at 2 workers "
            "the 4a games used at most about 30,000 output tokens per minute "
            "(each reply's tokens spread over its duration), which leaves "
            "room for 4 workers. A rate-limit error stops the run like any "
            "transport failure.",
        },
        "analysis": {
            "primary": "Win rate per arm over its 240 games; the difference "
            "(scaffold - baseline) with a Newcombe 95% interval and a "
            "two-sided Fisher exact p. A floor or ceiling result is "
            "uninformative, not no effect.",
            "paired_check": "Per position, wins out of 2 in each arm; an "
            "exact sign test over positions whose arms differ (games share "
            "positions, so the primary test treats correlated games as "
            "independent; this check does not)",
            "secondary": "Per arm: endings (checkmate, fifty_move_rule, "
            "stalemate, insufficient_material i.e. rook lost, step limit, "
            "format errors), step-limit hits, calls and cost per game; per "
            "difficulty bin win rates (descriptive); in the changed arm, "
            "`play replies` per game and the share of games with at least one",
            "power": "With a baseline near 30%, 240 games per arm detect "
            "about 12 pp reliably; smaller effects may be missed",
        },
        "budget": {
            "proposed_cap_usd": cap,
            "ledger": f"experiments/{STAGE}/ledger.sqlite",
            "per_request_maximum_usd": POLICY.maximum / m3poli.NANO,
            "workers": workers,
            "estimate": {
                "pilot": PILOT,
                "cost_per_game_usd": per_game,
                "calls_per_game": calls,
                "typical_usd": round(typical, 2),
                "calls": round(total_calls),
                "bound_calls": bound_calls,
                "bound_usd": f"{bound_calls * 0.002:.2f}: every game runs to "
                "its step limit at $0.002 per call (not expected: no 4a game "
                "hit it)",
            },
            "cap_sizing": "A request starts only if the spend, the open "
            "reservations and its own "
            f"${POLICY.maximum / m3poli.NANO:.3f} maximum fit under the cap; a "
            f"failed request keeps its maximum. ${cap:.0f} = {COST_MARGIN} x "
            f"the expected ${typical:.2f} + {workers} workers' reservations "
            f"(${reservations:.2f}), rounded up. If the cap stops the run, "
            "the games recorded so far keep both arms balanced by position.",
        },
        "stopping_and_interruption": {
            "hard_stop": "Budget cap; no request starts that could exceed it.",
            "on_transport_failure": "Stop the run. No retries. The job is "
            "recorded as an error.",
            "resume": "Recorded jobs are skipped. Jobs whose last attempt was "
            "stopped by another job's failure rerun from the start.",
            "crash_safety": "Results, progress and the attempt log are fsynced "
            "after every job; an unsettled reservation or a ledger row with "
            "no record stops the run instead of paying again.",
            "no_outcome_driven_expansion": True,
        },
        "execution": {
            "launch": f"bash scripts/launch_m4_stage.sh {STAGE} --live",
            "detached": "tmux session named after the stage",
            "memory_cap": "ulimit -v 4 GiB inside the session",
            "credentials": "the launcher checks milestone2/.env exists with "
            "mode 600 and loads it for this run only; the key is never read "
            "or printed",
            "rate_limit_headers": "recorded per response in "
            "ratelimit_headers.jsonl, kept out of git",
            "reattach": f"tmux attach -r -t {STAGE}",
            "progress": f".venv/bin/python scripts/stage_status.py --stage {STAGE}",
        },
        "sources_sha256": None,
        "authorization": {
            "authorized_usd": None,
            "approved_by": m4stag.APPROVER,
            "authorized_on": None,
            "note": "Approves this 480-game A/B test only, up to "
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
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument(
        "--freeze",
        action="store_true",
        help="freeze the design (otherwise only the draft is written)",
    )
    args = ap.parse_args()
    import m4_runtime.generic as m4gene

    positions_doc = json.loads((m4offl.ROOT / POSITIONS).read_text())
    configs = {
        arm: m4gene.load_config(m4offl.ROOT / path)
        for arm, (_, path) in ARMS.items()
    }
    pilot = json.loads((m4offl.EXPERIMENTS / PILOT / "report.json").read_text())
    manifest = build_manifest(positions_doc, configs, pilot, args.workers)
    stage_dir = m4offl.EXPERIMENTS / STAGE
    if args.freeze:
        if "milestone4/m4_runtime/ratelimit_log.py" not in m4stag.SOURCES:
            print("Refused: the runner does not record headers", file=sys.stderr)
            return 2
        manifest["status"] = "FROZEN_AWAITING_CAP"
        manifest["sources_sha256"] = m4stag.sources_sha256()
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
