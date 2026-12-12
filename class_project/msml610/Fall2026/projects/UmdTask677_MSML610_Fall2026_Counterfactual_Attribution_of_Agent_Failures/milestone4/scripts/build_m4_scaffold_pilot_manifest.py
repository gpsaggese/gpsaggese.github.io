#!/usr/bin/env python3
"""
Build the Phase 4a chess scaffold pilot manifest: a draft, or frozen.

Version 1 (`m4_scaffold_pilot_v1`) is the first pilot. Version 2
(`m4_scaffold_pilot_v2`) re-pilots the same 5 positions with one added task
line in the changed arm asking the agent to check critical moves with `play
replies` (version 1's agent sent none in 36 commands); the baseline arm is
unchanged.

Reads  : `experiments/m4_scaffold_pilot_v1/positions.json` (from
         `scripts/build_chess_positions.py --n-per-bin 1 --seed-base 4677
         --prefix m4a`), `config/chess_haiku_think_steps2.yaml` (baseline arm)
         and `config/chess_haiku_think_scaffold.yaml` (changed arm; version 2:
         `config/chess_haiku_think_scaffold_v2.yaml`)
Writes : `--draft` (default): `experiment_manifest.draft.json`, which no runner
         reads; `--freeze`: `experiment_manifest.json` and `freeze.json`, once

Usage:
> .venv/bin/python scripts/build_m4_scaffold_pilot_manifest.py
> .venv/bin/python scripts/build_m4_scaffold_pilot_manifest.py --freeze
> .venv/bin/python scripts/build_m4_scaffold_pilot_manifest.py --version 2

No model calls, no network. The cap is left empty: it is recorded only after
the approver sets it.
"""

import argparse
import datetime
import json
import logging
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

STAGE = "m4_scaffold_pilot_v1"
POSITIONS = f"experiments/{STAGE}/positions.json"
# Arm -> (family, config path); the arms differ only in the scaffold.
ARMS = {
    "baseline": ("chess", "config/chess_haiku_think_steps2.yaml"),
    "scaffold": (chscaf.NAME, "config/chess_haiku_think_scaffold.yaml"),
}
# Version -> stage and changed-arm config; both versions use the same positions.
VERSIONS = {
    1: {
        "stage": "m4_scaffold_pilot_v1",
        "scaffold_config": "config/chess_haiku_think_scaffold.yaml",
    },
    2: {
        "stage": "m4_scaffold_pilot_v2",
        "scaffold_config": "config/chess_haiku_think_scaffold_v2.yaml",
    },
}
V2_LINE = (
    "When the position is critical, use play replies <move> to check Black's "
    "possible replies before playing it."
)
POLICY = m3poli.H5
WORKERS = 2
# Measured in M3: Haiku 5.5 at default effort, 778 chess continuations.
M3_USD_PER_CALL = 0.00154
# Phase 4b size rule (decided Thu, Dec 3; frozen in 4b's manifest).
SIZE_RULE_USD_PER_GAME = 0.015


def arms_for(version: int) -> Dict:
    """
    Return the arms of a pilot version.

    :param version: 1 or 2
    :return: arm -> (family, config path)
    """
    arms = {
        "baseline": ARMS["baseline"],
        "scaffold": (chscaf.NAME, VERSIONS[version]["scaffold_config"]),
    }
    return arms


def build_manifest(
    positions_doc: Dict, configs: Dict[str, Dict], version: int = 1
) -> Dict:
    """
    Build the pilot manifest from the positions and both arms' configs.

    :param positions_doc: positions file content
    :param configs: arm -> agent configuration
    :param version: 1 (first pilot) or 2 (re-pilot with the added line)
    :return: manifest, status `DRAFT_AWAITING_APPROVAL`
    """
    stage = VERSIONS[version]["stage"]
    arm_paths = arms_for(version)
    families = {"chess": m4chfa.family(), chscaf.NAME: chscaf.family()}
    for arm, (fam, _) in arm_paths.items():
        families[fam].harness(configs[arm])
    jobs = []
    # Position by position, both arms together: an early stop leaves both arms
    # with the same positions.
    for pos in positions_doc["positions"]:
        task = {"start_fen": pos["fen"]}
        limits = set()
        for arm, (fam, _) in arm_paths.items():
            limit = families[fam].step_limit(task, configs[arm])
            limits.add(limit)
            jobs.append(
                {
                    "job_id": f"{pos['id']}:{arm}:rep00",
                    "kind": "game",
                    "family": fam,
                    "config": configs[arm]["name"],
                    "policy": POLICY.key,
                    "replicate": 0,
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
        if limits != {2 * pos["moves_left"] + 6}:
            raise ValueError(f"Arms differ in step limit at {pos['id']}")
    step_limits = [j["labels"]["step_limit"] for j in jobs]
    bound_calls = sum(step_limits)
    reservations = WORKERS * POLICY.maximum / m3poli.NANO
    manifest = {
        "schema": m4stag.SCHEMA,
        "stage": stage,
        "status": "DRAFT_AWAITING_APPROVAL",
        "frozen_before_any_outcome": True,
        "purpose": (
            "Phase 4a: check that the changed scaffold works live (`play "
            "replies` is used and answered, the clock line is shown) and "
            "measure the cost and calls per game in each arm, to size the "
            "Phase 4b A/B test by its frozen rule."
        ),
        "not_used_for": [
            "Any claim about win rates: 5 positions per arm, no test.",
            "Phase 4b's positions: 4b draws new ones, excluding these.",
            "Tuning the scaffold on these outcomes.",
        ],
        "family": "chess",
        "arms": {
            "baseline": "caaf_chess.ChessEnv unchanged; config "
            "chess_haiku_think_steps2 = the Milestone 1 config with "
            "step_multiplier 2",
            "scaffold": "chess_scaffold.scaffold.ScaffoldChessEnv: F1 `play "
            "replies <move>` lists Black's legal replies to a candidate move "
            "without playing it (targets false attack or legal-reply claims, "
            "8-10 of 48 M3 decisions, all 7 failed runs); F2 a clock line "
            "under the board: the fifty-move count, and that only a capture "
            "or a pawn move resets it, which White cannot make here (targets "
            "clock-aware losses, 5 of 48). Config chess_haiku_think_scaffold "
            "= the baseline config plus the `play replies` help line",
            "difference": "Only the scaffold: same model, policy, prompt "
            "otherwise, positions and step limit. Neither fix reveals a "
            "tablebase value. With both fixes in one arm the test cannot say "
            "which fix helped (decided Thu, Dec 3).",
        },
        "configs": {
            cfg["name"]: {
                "path": arm_paths[arm][1],
                "sha256": m4stag.file_sha256(m4offl.ROOT / arm_paths[arm][1]),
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
            "note": "The M3 chess policy unchanged: no effort sent (default, "
            "medium); thinking adaptive; max_tokens 16,000 (decision D9: "
            "chess stays at 16,000).",
        },
        "tasks": {
            "material": positions_doc["material"],
            "rule": positions_doc["rule"],
            "dtz_bins": positions_doc["dtz_bins"],
            "slack_plies": positions_doc["slack_plies"],
            "seed_base": positions_doc["seed_base"],
            "positions": [p["id"] for p in positions_doc["positions"]],
            "fens": [p["fen"] for p in positions_doc["positions"]],
            "tablebase_sha256": positions_doc["tablebase_sha256"],
        },
        "jobs": jobs,
        "design": {
            "games": len(jobs),
            "positions": len(positions_doc["positions"]),
            "arms": list(arm_paths),
            "replicates": 1,
            "step_limit_rule": "2 x White's moves left before the fifty-move "
            "rule + 6, in both arms; every command (`play show` and `play "
            "replies` included) uses one step",
            "step_limits": [min(step_limits), max(step_limits)],
            "order": "position by position, both arms together",
            "workers": WORKERS,
        },
        "analysis": {
            "works_live": "Changed arm: number of `play replies` commands, "
            "their exit codes and any output not produced by the scaffold; "
            "the clock line present in every board shown",
            "per_arm": "Wins (descriptive only), endings (checkmate, "
            "fifty_move_rule, stalemate, insufficient_material, step limit, "
            "format errors), calls per game, cost per game from the ledger, "
            "replies at the 16,000-token limit with no command, step-limit "
            "hits",
            "size_rule_input": "Mean ledger cost per game over all 10 games. "
            f"Phase 4b runs 480 games if it is at most "
            f"${SIZE_RULE_USD_PER_GAME}, otherwise 240 (decided Thu, Dec 3; "
            "frozen in 4b's manifest before any 4b outcome).",
        },
        "budget": {
            "proposed_cap_usd": 2.0,
            "ledger": f"experiments/{stage}/ledger.sqlite",
            "per_request_maximum_usd": POLICY.maximum / m3poli.NANO,
            "workers": WORKERS,
            "estimate": {
                "m3_usd_per_call": M3_USD_PER_CALL,
                "typical_usd": "0.09-0.25: 10 games x 6-16 calls x $0.00154 "
                "(M1 games averaged 6.2 calls; the changed arm may use up to "
                "twice as many)",
                "bound_calls": bound_calls,
                "bound_usd": f"{bound_calls * 0.002:.2f}-"
                f"{bound_calls * 0.003:.2f}: every game runs to its step "
                "limit, at $0.002-0.003 per call",
            },
            "cap_sizing": "A request starts only if the spend, the open "
            "reservations and its own "
            f"${POLICY.maximum / m3poli.NANO:.3f} maximum fit under the cap; a "
            "failed request keeps its maximum. $2 = the bound at $0.002 per "
            f"call (${bound_calls * 0.002:.2f}) + {WORKERS} workers' "
            f"reservations (${reservations:.2f}), rounded up.",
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
            "launch": f"bash scripts/launch_m4_stage.sh {stage} --live",
            "detached": "tmux session named after the stage",
            "memory_cap": "ulimit -v 4 GiB inside the session",
            "credentials": "the launcher checks milestone2/.env exists with "
            "mode 600 and loads it for this run only; the key is never read "
            "or printed",
            "reattach": f"tmux attach -r -t {stage}",
            "progress": f".venv/bin/python scripts/stage_status.py --stage {stage}",
        },
        "sources_sha256": None,
        "authorization": {
            "authorized_usd": None,
            "approved_by": m4stag.APPROVER,
            "authorized_on": None,
            "note": "Approves this 10-game chess scaffold pilot only, up to "
            "authorized_usd; no allowance carries over to any other stage.",
        },
        "mid_run_amendments": [],
    }
    if version == 2:
        _as_version_2(manifest)
    return manifest


def _as_version_2(manifest: Dict) -> None:
    """Rewrite the parts of a pilot manifest that version 2 changes."""
    manifest["purpose"] = (
        "Phase 4a re-pilot (v2): the changed arm's task text gains one line "
        "asking the agent to check critical moves with `play replies`; "
        "measure how often F1 is used, check that the scaffold still works "
        "live, and recheck the cost per game in each arm, before 4b."
    )
    manifest["changes_from_v1"] = {
        "changed_arm": "config chess_haiku_think_scaffold_v2 = v1's changed-"
        f"arm config plus one task line under the commands: '{V2_LINE}' "
        "Neutral wording, no tablebase hint; the scaffold code is unchanged",
        "why": "In v1 the agent sent 0 `play replies` in 36 changed-arm "
        "commands, so 4b would have tested mainly F2 (decided Sat, Dec 5)",
        "baseline": "unchanged (same config and environment as v1)",
        "positions": "the same 5 positions as v1 (its positions file), so "
        "the changed arm differs from v1's only by the added line",
        "rate_limit_headers": "the runner records the provider's rate-limit "
        "headers per response (m4_runtime/ratelimit_log.py) in "
        "ratelimit_headers.jsonl, kept out of git; no extra calls. They set "
        "4b's worker count",
    }
    manifest["arms"]["scaffold"] += (
        f"; version 2 adds the task line '{V2_LINE}' (config "
        "chess_haiku_think_scaffold_v2)"
    )
    manifest["not_used_for"] = [
        "Any claim about win rates: 5 positions per arm, no test.",
        "Phase 4b's positions: 4b draws new ones, excluding these.",
        "Phase 4b's size: the frozen rule used v1's mean cost per game "
        "($0.0064, so 480 games); v2's cost is reported beside it.",
        "Tuning the scaffold on these outcomes.",
    ]
    manifest["analysis"]["works_live"] += (
        "; per game the number of `play replies` and the share of changed-arm "
        "games with at least one; v1's counts beside them"
    )
    manifest["authorization"]["note"] = (
        "Approves this 10-game chess scaffold re-pilot (v2) only, up to "
        "authorized_usd; no allowance carries over to any other stage."
    )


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
    ap.add_argument("--version", type=int, choices=sorted(VERSIONS), default=1)
    args = ap.parse_args()
    import m4_runtime.generic as m4gene

    positions_doc = json.loads((m4offl.ROOT / POSITIONS).read_text())
    configs = {
        arm: m4gene.load_config(m4offl.ROOT / path)
        for arm, (_, path) in arms_for(args.version).items()
    }
    manifest = build_manifest(positions_doc, configs, args.version)
    stage = VERSIONS[args.version]["stage"]
    stage_dir = m4offl.EXPERIMENTS / stage
    if args.freeze:
        missing = [
            f
            for f in (
                "chess_scaffold/scaffold.py",
                "chess_scaffold/positions.py",
            )
            + (("m4_runtime/ratelimit_log.py",) if args.version == 2 else ())
            if f"milestone4/{f}" not in m4stag.SOURCES
        ]
        if chscaf.NAME not in m4stag.FAMILIES or missing:
            print(
                f"Refused: the stage runner does not yet run {chscaf.NAME} "
                f"or pin {missing}",
                file=sys.stderr,
            )
            return 2
        manifest["status"] = "FROZEN_AWAITING_CAP"
        manifest["sources_sha256"] = m4stag.sources_sha256()
        # Unfrozen field: the design follows the plan the approver accepted.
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
                "stage": stage,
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
