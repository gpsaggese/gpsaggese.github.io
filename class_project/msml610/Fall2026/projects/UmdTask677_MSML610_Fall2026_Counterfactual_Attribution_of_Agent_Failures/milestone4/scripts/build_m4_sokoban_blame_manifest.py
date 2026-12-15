#!/usr/bin/env python3
"""
Build stage 3.3's manifest (Sokoban blame profiles): a draft, or frozen.

Applies the selection rule frozen in stage 3.2's manifest, with its pinned
code (`sokoban_lite/blame_selection.py`), to 3.2's records: 6 failed games, 20
decisions, 10 continuations per arm, 400 continuations. Each continuation forks
3.2's game at the checkpoint before the decision's model call; the keep arm
forces the original reply once, the re-decide arm samples a new one, and both
play to the end under 3.2's policy, cap, move budget and step limit.

Reads  : `experiments/m4_sokoban_runs_v1/`: the manifest and freeze record,
         `results_live.json`, `report.json` (truncated replies per game),
         `ledger.sqlite` (read-only, for the cost estimate) and `store/`
         (opened read-only and immutable, copied to a temporary folder),
         `config/sokoban_haiku_think_cap5.yaml`
Writes : `--draft` (default): `experiment_manifest.draft.json`, which no runner
         reads; `--freeze`: `experiment_manifest.json` and `freeze.json`, once

Usage:
> .venv/bin/python scripts/build_m4_sokoban_blame_manifest.py
> .venv/bin/python scripts/build_m4_sokoban_blame_manifest.py --freeze

No model calls, no network. The cap is left empty: it is recorded only after
the approver sets it.
"""

import argparse
import datetime
import gzip
import json
import logging
import math
import pathlib
import sqlite3
import statistics
import sys
import tempfile
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import m3_runtime.policies as m3poli  # noqa: E402
import m4_runtime.generic as m4gene  # noqa: E402
import m4_runtime.policies_m4 as m4poli  # noqa: E402
import sokoban_lite.blame_selection as sokbls  # noqa: E402
import sokoban_lite.capped as sokcap  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_blame_v1"
SOURCE = "m4_sokoban_runs_v1"
SOURCE_DIR = f"experiments/{SOURCE}"
CONFIG = "config/sokoban_haiku_think_cap5.yaml"
SELECTION = "sokoban_lite/blame_selection.py"
MAX_STEPS = 5
POLICY = m4poli.H5_64K
WORKERS = 4
# What the frozen rule gives on 3.2's records; the approver froze exactly this.
EXPECTED = {"games": 6, "decisions": 20, "continuations": 400}
# Applied to the high estimate (3.2's mean cost per call), which already
# allows for long replies; 4b's 2.5 scaled a 10-game pilot instead.
COST_MARGIN = 1.25
NANO = m3poli.NANO


# #############################################################################
# Selection and checkpoints
# #############################################################################


def select(source_dir: pathlib.Path) -> Dict[str, Any]:
    """
    Apply the frozen rule to stage 3.2's records.

    :param source_dir: stage 3.2's folder
    :return: `sokbls.select()` output, plus the truncated replies it used
    """
    manifest = json.loads((source_dir / "experiment_manifest.json").read_text())
    freeze = json.loads((source_dir / "freeze.json").read_text())
    if m4stag.design_sha256(manifest) != freeze["design_sha256"]:
        raise ValueError("Stage 3.2's manifest no longer matches its freeze")
    pinned = manifest["files"]["blame_selection_3_3"]
    if m4stag.file_sha256(ROOT / pinned["path"]) != pinned["sha256"]:
        raise ValueError("The selection code differs from the one 3.2 pinned")
    # Large stages ship their results gzipped, so read either form.
    _rp = source_dir / "results_live.json"
    _gz = _rp.with_name(_rp.name + ".gz")
    results = json.loads(
        _rp.read_text() if _rp.exists() else gzip.open(_gz, "rt").read()
    )
    report = json.loads((source_dir / "report.json").read_text())
    truncated = {g["job_id"]: g["truncated_replies"] for g in report["games"]}
    order = [j["job_id"] for j in manifest["jobs"]]
    out = sokbls.select(sokbls.game_rows(results, truncated), order)
    out["truncated_replies"] = truncated
    out["source_jobs"] = {j["job_id"]: j for j in manifest["jobs"]}
    out["model_calls"] = {r["job_id"]: r["model_calls"] for r in results}
    return out


def decision_checkpoints(
    store: Any, family: Any, branch_id: str, decisions: List[int]
) -> Dict[int, Dict[str, Any]]:
    """
    Map each decision to the checkpoint before its model call.

    A decision is the k-th command the board accepted. Checkpoint `s` holds
    the board after model call `s`, so decision k's call is the first `s`
    whose board has k accepted commands, and the fork starts from checkpoint
    `s - 1`, whose board has k - 1.

    :param store: store holding the branch
    :param family: task family (restores the board)
    :param branch_id: original game's branch
    :param decisions: decision numbers
    :return: decision -> `snapshot_id`, `model_call_step`
    """
    snaps = store.snapshots(branch_id)
    accepted = []
    for snap in snaps:
        state = store.get_blob("env", snap["env_hash"])
        env = family.env_from_state(state)
        env.restore(state, snap["env_hash"])
        accepted.append(len(env.game["commands"]))
    steps = [s["step"] for s in snaps]
    if steps != list(range(len(snaps))):
        raise ValueError(f"{branch_id}: checkpoints are not one per call")
    out = {}
    for k in decisions:
        step = accepted.index(k)
        if step == 0 or accepted[step - 1] != k - 1:
            raise ValueError(f"{branch_id}: decision {k} has no clean boundary")
        out[k] = {"snapshot_id": snaps[step - 1]["id"], "model_call_step": step}
    return out


# #############################################################################
# Cost and time
# #############################################################################


def _ledger_rows(path: pathlib.Path) -> Dict[str, List[Dict]]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows: Dict[str, List[Dict]] = {}
        for r in db.execute(
            "select job_id, liability, created, settled from requests order "
            "by created"
        ):
            rows.setdefault(r[0], []).append(
                {"usd": r[1] / NANO, "seconds": r[3] - r[2]}
            )
    finally:
        db.close()
    return rows


def estimate(
    source_dir: pathlib.Path, jobs: List[Dict], selection: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Estimate cost, calls and time from the original games' remaining calls.

    The re-decide arm pays for the decision's call and every later one; the
    keep arm's first reply is forced (free), so it pays for the later ones.

    :param source_dir: stage 3.2's folder
    :param jobs: this stage's jobs
    :param selection: output of `select()`
    :return: estimate
    """
    ledger = _ledger_rows(source_dir / "ledger.sqlite")
    rows = {g["job_id"]: ledger[g["job_id"]] for g in selection["selected"]}
    for job_id, r in rows.items():
        # One ledger row per model call, in call order.
        if len(r) != selection["model_calls"][job_id]:
            raise ValueError(f"{job_id}: ledger rows and calls differ")
    usd, calls, secs = 0.0, 0, 0.0
    bound_calls = 0
    for job in jobs:
        lab = job["labels"]
        # Row i is model call i + 1; the keep arm's decision call is forced.
        redecide = job["arm"] == "redecide_reply"
        first = lab["model_call_step"] - (1 if redecide else 0)
        rest = rows[lab["source_job_id"]][first:]
        usd += sum(r["usd"] for r in rest)
        calls += len(rest)
        secs += sum(r["seconds"] for r in rest)
        bound_calls += lab["step_limit"] - first
    every = [r for v in ledger.values() for r in v]
    usd_32 = statistics.mean(r["usd"] for r in every)
    secs_32 = statistics.mean(r["seconds"] for r in every)
    out = {
        "calls": calls,
        "low_usd": round(usd, 2),
        "low_usd_per_call": round(usd / calls, 5),
        "high_usd": round(calls * usd_32, 2),
        "high_usd_per_call": round(usd_32, 5),
        "low_hours": round(secs / 3600 / WORKERS, 1),
        "high_hours": round(calls * secs_32 / 3600 / WORKERS, 1),
        "seconds_per_call": [round(secs / calls, 1), round(secs_32, 1)],
        "bound_calls": bound_calls,
        "bound_usd": round(bound_calls * usd_32, 2),
        "basis": "calls: the original games' calls from each decision to "
        "their end, per arm (the keep arm's decision call is forced and "
        "free). Low: those calls' own cost and time in 3.2's ledger. High: "
        "the same calls at 3.2's mean cost and time per request over all 30 "
        "games, which include the long replies these 6 games did not have. "
        f"Hours at {WORKERS} workers",
        "bound": "every continuation runs to its step limit at 3.2's mean "
        "cost per request (not expected: failed 3.2 games ended by the move "
        "budget or a dead square)",
    }
    return out


# #############################################################################
# Manifest
# #############################################################################


def build_manifest(
    selection: Dict[str, Any],
    checkpoints: Dict[str, Dict[int, Dict]],
    config: Dict,
    source_dir: pathlib.Path,
) -> Dict:
    """
    Build stage 3.3's manifest.

    :param selection: output of `select()`
    :param checkpoints: source job id -> output of `decision_checkpoints()`
    :param config: agent configuration (3.2's)
    :param source_dir: stage 3.2's folder
    :return: manifest, status `DRAFT_AWAITING_APPROVAL`
    """
    got = {
        "games": len(selection["selected"]),
        "decisions": selection["decisions"],
        "continuations": selection["continuations"],
    }
    if got != EXPECTED:
        raise ValueError(f"The frozen rule gives {got}, not {EXPECTED}")
    family = sokcap.family(MAX_STEPS)
    family.harness(config)
    jobs = []
    # Replicate by replicate: a stop leaves every decision with the same
    # replicates in both arms (give or take the jobs in flight).
    for rep in range(sokbls.CONTINUATIONS_PER_ARM):
        for g in selection["selected"]:
            src = selection["source_jobs"][g["job_id"]]
            key = g["job_id"].split(":")[0]
            for k in g["decisions"]:
                cp = checkpoints[g["job_id"]][k]
                for arm in sokbls.ARMS:
                    jobs.append(
                        {
                            "job_id": f"{key}:d{k:02d}:{arm}:rep{rep:02d}",
                            "kind": "fork",
                            "family": family.name,
                            "config": config["name"],
                            "policy": POLICY.key,
                            "replicate": rep,
                            "arm": arm,
                            "decision_id": f"{key}:d{k:02d}",
                            "before_checkpoint": cp["snapshot_id"],
                            "source_branch_id": g["branch_id"],
                            "labels": {
                                "source_job_id": g["job_id"],
                                "level_id": src["labels"]["level_id"],
                                "decision": k,
                                "model_call_step": cp["model_call_step"],
                                "pivot_command": g["pivot_command"],
                                "at_pivot": k == g["pivot_command"],
                                "winnable_decisions": g["winnable_decisions"],
                                "move_limit": src["labels"]["move_limit"],
                                "step_limit": src["labels"]["step_limit"],
                            },
                        }
                    )
    est = estimate(source_dir, jobs, selection)
    reservations = WORKERS * POLICY.maximum / NANO
    cap = float(math.ceil(COST_MARGIN * est["high_usd"] + reservations))
    store = source_dir / "store"
    files = {
        "blame_selection_3_3": {
            "path": SELECTION,
            "sha256": m4stag.file_sha256(ROOT / SELECTION),
        },
        "source_results": {
            "path": f"{SOURCE_DIR}/results_live.json.gz",
            "sha256": m4stag.file_sha256(
                ROOT / SOURCE_DIR / "results_live.json.gz"
            ),
        },
        "source_store_manifest": {
            "path": f"{SOURCE_DIR}/store/manifest.sqlite",
            "sha256": m4stag.file_sha256(store / "manifest.sqlite"),
        },
    }
    for g in selection["selected"]:
        tape = f"{SOURCE_DIR}/store/tapes/{g['branch_id']}.jsonl"
        files[f"source_tape:{g['branch_id']}"] = {
            "path": tape,
            "sha256": m4stag.file_sha256(ROOT / tape),
        }
    frozen_rule = json.loads(
        (source_dir / "experiment_manifest.json").read_text()
    )["analysis"]["blame_selection_3_3"]
    manifest = {
        "schema": m4stag.SCHEMA,
        "stage": STAGE,
        "status": "DRAFT_AWAITING_APPROVAL",
        "frozen_before_any_outcome": True,
        "purpose": (
            "Stage 3.3, Sokoban blame profiles: at each selected decision of "
            "6 failed 3.2 games, compare keeping the original reply with "
            "re-deciding it (10 continuations each), by the rule frozen in "
            "3.2's manifest before any 3.2 outcome."
        ),
        "design_basis": {
            "set_by_approver": "2026-12-05: after reviewing 3.2, freeze 3.3 "
            "exactly per the frozen rule (6 games, 20 decisions, 10 per arm, "
            "400 continuations) with 4 workers",
            "frozen_rule": "stage 3.2's manifest (design d4d8c6cc), "
            "analysis.blame_selection_3_3, copied below unchanged",
            "selection_inputs": "3.2's live results (pinned gzipped in "
            "`files`), the truncated replies per game from 3.2's report "
            "(recorded below), and 3.2's job order",
        },
        "not_used_for": [
            "Choosing other games or decisions after seeing any 3.3 outcome.",
            "Claims beyond these 20 decisions of these 6 games, this model "
            "and this harness.",
        ],
        "family": family.name,
        "configs": {
            config["name"]: {
                "path": CONFIG,
                "sha256": m4stag.file_sha256(ROOT / CONFIG),
            }
        },
        "files": files,
        "store_seed": {
            "source": str(store.relative_to(m4offl.PROJECT)),
            "branches": sorted(g["branch_id"] for g in selection["selected"]),
        },
        "policy": {
            "key": POLICY.key,
            "model": POLICY.model,
            "sampling": POLICY.sampling(),
            "fingerprint": POLICY.fingerprint,
            "registry_prices_checked": m3poli.PRICING_CHECKED,
            "pricing_source": m3poli.PRICING_SOURCE,
            "note": "3.2's policy: H5 with max_tokens 64,000 (D9).",
        },
        "selection": {
            "eligible_games": selection["eligible_games"],
            "selected": selection["selected"],
            "skipped": selection["skipped"],
            "truncated_replies": selection["truncated_replies"],
            "decision_checkpoints": {
                g["job_id"]: {
                    str(k): v for k, v in checkpoints[g["job_id"]].items()
                }
                for g in selection["selected"]
            },
            "boundary_rule": "checkpoint s holds the board after model call "
            "s; decision k's call is the first s whose board has k accepted "
            "commands, and the fork starts from checkpoint s - 1 (k - 1 "
            "accepted)",
        },
        "jobs": jobs,
        "design": {
            "continuations": len(jobs),
            "games": len(selection["selected"]),
            "decisions": selection["decisions"],
            "arms": list(sokbls.ARMS),
            "continuations_per_arm": sokbls.CONTINUATIONS_PER_ARM,
            "max_steps_per_command": MAX_STEPS,
            "order": "replicate by replicate; within one, games in 3.2's run "
            "order, decisions in order, keep then re-decide",
            "workers": WORKERS,
            "workers_basis": "Set by the approver. 4 workers ran 4b's chess "
            "games without a rate-limit error; Sokoban replies are longer, "
            "and a rate-limit error stops the run like any transport failure",
        },
        "analysis": {
            "frozen_in_3_2": frozen_rule,
            "per_decision": "keep wins and re-decide wins (each out of the "
            "continuations recorded, 10 if the run completes), G = re-decide "
            "win rate - keep win rate, its Newcombe 95% interval, the "
            "two-sided Fisher exact p, and the Holm-adjusted p over all 20 "
            "decisions; a decision with both arms at 0 wins or both at every "
            "win is uninformative, not no effect",
            "pivot": "at the pivot the keep arm cannot win (the referee "
            "found no win after it), so G there is the re-decide win rate",
            "won": "a continuation is won if it solves the level; one ended "
            "by a truncated reply (a harness limit) counts as not won, and "
            "truncated continuations are listed per decision and arm",
            "secondary": "Descriptive: endings, calls, cost and truncated "
            "replies per arm; per game, G across its decisions",
            "limits": "10 per arm resolves only effects of about 45-50 pp; "
            "decisions after the pivot, decisions before the last 5 in a "
            "game, and games beyond the first 6 stay unmeasured",
        },
        "budget": {
            "proposed_cap_usd": cap,
            "ledger": f"experiments/{STAGE}/ledger.sqlite",
            "per_request_maximum_usd": POLICY.maximum / NANO,
            "workers": WORKERS,
            "estimate": est,
            "cap_sizing": "A request starts only if the spend, the open "
            "reservations and its own "
            f"${POLICY.maximum / NANO:.3f} maximum fit under the cap; a "
            f"failed request keeps its maximum. ${cap:.0f} = {COST_MARGIN} x "
            f"the high estimate ${est['high_usd']:.2f} + {WORKERS} workers' "
            f"reservations (${reservations:.2f}), rounded up. If the cap "
            "stops the run, the replicate order leaves both arms with the "
            "same replicates at every decision.",
        },
        "stopping_and_interruption": {
            "hard_stop": "Budget cap; no request starts that could exceed it.",
            "on_transport_failure": "Stop the run. No retries. The job is "
            "recorded as an error.",
            "resume": "Recorded jobs are skipped. Jobs whose last attempt was "
            "stopped by another job's failure rerun from the start.",
            "crash_safety": "As in 3.2: results, progress and the attempt "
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
            "note": "Approves this 400-continuation stage only, up to "
            "authorized_usd; no allowance carries over to any other stage.",
        },
        "mid_run_amendments": [],
    }
    return manifest


def build(source_dir: pathlib.Path) -> Dict:
    """
    Select, map the checkpoints on a temporary copy of 3.2's store, build.

    :param source_dir: stage 3.2's folder
    :return: manifest draft
    """
    config = m4gene.load_config(ROOT / CONFIG)
    selection = select(source_dir)
    family = m4stag.FAMILIES[sokcap.family(MAX_STEPS).name]()
    branches = [g["branch_id"] for g in selection["selected"]]
    with tempfile.TemporaryDirectory(prefix="m4-blame-") as tmp:
        copy = pathlib.Path(tmp) / "store"
        m4stag.seed_store(source_dir / "store", copy, branches)
        store = m4stag.open_store(copy)
        checkpoints = {
            g["job_id"]: decision_checkpoints(
                store, family, g["branch_id"], g["decisions"]
            )
            for g in selection["selected"]
        }
    manifest = build_manifest(selection, checkpoints, config, source_dir)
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
    manifest = build(m4offl.EXPERIMENTS / SOURCE)
    stage_dir = m4offl.EXPERIMENTS / STAGE
    if args.freeze:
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
                "budget": manifest["budget"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
