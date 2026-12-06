#!/usr/bin/env python3
"""Freeze the M3 effort-transfer confirmation manifest, before any outcome.

Writes experiments/m3_effort_confirm_v1/experiment_manifest.json: Haiku 5.5 at
effort "high" with max_tokens 64,000 continuing Haiku 5.5's own saved games
(default effort, "medium") at the 8 transfer decisions, keep and re-decide
arms, 30 fresh continuations per arm.

The comparison is with the fresh default-effort estimates at the same 8
decisions in experiments/m3_confirm_v1 (30 per arm). The decisions are the
ones fixed by M2 statistics before any M3 outcome; the effort screen's
outcomes are not labels here. Refuses to overwrite a manifest once results
exist. No model calls, no network.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from m3_runtime.policies import H5, H5_HIGH, H5_HIGH_64K  # noqa: E402

OUT = ROOT / "experiments" / "m3_effort_confirm_v1"
CONFIRM = ROOT / "experiments" / "m3_confirm_v1" / "experiment_manifest.json"
SCREEN = (
    ROOT / "experiments" / "m3_effort_screen_v1" / "experiment_manifest.json"
)
ARMS = ("keep_original_reply", "redecide_reply")
PER_ARM = 30
CAP_USD = 15
POLICY = H5_HIGH_64K


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    if any((OUT / n).exists() for n in ("results_live.json", "results.json")):
        print(
            "results exist: refusing to rewrite a frozen design", file=sys.stderr
        )
        return 1
    confirm = json.loads(CONFIRM.read_text())
    selected = confirm["selection"]["transfer_decisions"]
    by_id = {d["decision_id"]: d for d in confirm["decisions"]}
    decisions = [
        {k: v for k, v in by_id[did].items() if k != "models"}
        for did in selected
    ]
    jobs = [
        {
            "job_id": f"{d['decision_id']}:{POLICY.key}:{arm}:{rep:02d}",
            "decision_id": d["decision_id"],
            "arm": arm,
            "replicate": rep,
            "target_model": POLICY.model,
            "target_policy": POLICY.key,
            "before_checkpoint": d["before_checkpoint"],
            "source_branch_id": d["source_branch_id"],
        }
        for d in decisions
        for arm in ARMS
        for rep in range(PER_ARM)
    ]
    # Interleave decisions and arms so an interruption leaves no block unsampled.
    jobs.sort(key=lambda j: (j["replicate"], j["decision_id"], j["arm"]))

    manifest = {
        "schema": "caaf.m3.live_stage/1",
        "stage": "m3_effort_confirm_v1",
        "status": "FROZEN_PENDING_AUTHORIZATION",
        "frozen_before_any_outcome": True,
        "follows": "experiments/m3_effort_screen_v1 (passed its go rule; its outcomes are not "
        "labels here)",
        "purpose": "Fresh estimates of the repair gain G at the 8 transfer decisions for Haiku 5.5 "
        "at effort 'high' continuing Haiku 5.5's identical prefixes, and a comparison with the "
        "default-effort G at the same decisions: does the M2 blame profile transfer to a "
        "different setting of the same model?",
        "not_used_for": [
            "Claims about other models: only the effort and the max_tokens backstop change.",
            "The high-effort policy's own failure taxonomy (its own fresh failures are not sampled).",
            "Population or benchmark frequencies.",
        ],
        "selection": {
            "transfer_decisions": selected,
            "rule": "The 8 pilot decisions, fixed by M2 statistics before any M3 outcome.",
        },
        "decisions": decisions,
        "jobs": jobs,
        "design": {
            "source_policy": {
                "key": H5.key,
                "sampling": H5.sampling(),
                "note": "No effort sent: the model default, 'medium'.",
            },
            "target_policy": {
                "key": POLICY.key,
                "sampling": POLICY.sampling(),
                "fingerprint": POLICY.fingerprint,
            },
            "changes_from_screen": [
                f"max_tokens 64,000 instead of 32,000 ({H5_HIGH.key}): the screen cut off 24 "
                "of 729 replies at 32,000, and those games won 2 of 17.",
            ],
            "arms": list(ARMS),
            "arm_definitions": {
                "keep_original_reply": "Restore the checkpoint, force the complete original reply "
                "once, then every later call uses the high-effort policy.",
                "redecide_reply": "Restore the checkpoint; the high-effort policy decides immediately.",
            },
            "continuations_per_arm": PER_ARM,
            "continuations": len(jobs),
        },
        "analysis": {
            "metric": "G = P(win | redecide) - P(win | keep original reply), per decision.",
            "uncertainty": "Wilson 95% per arm; Newcombe hybrid 95% interval for G.",
            "tests": "Two-sided Fisher exact test of keep vs redecide per decision.",
            "multiplicity": "Holm over the 8 high-effort tests.",
            "cross_setting": {
                "reference": "The fresh default-effort Haiku 5.5 estimates at the same 8 decisions "
                "from experiments/m3_confirm_v1/report.json (30 per arm).",
                "per_decision": "D = G(high) - G(medium), Wald 95% interval from the four arm "
                "proportions; descriptive, no correction.",
                "summary": "Sign agreement of G among decisions informative in both settings; "
                "Spearman rank correlation of G across the 8 decisions; mean |D|.",
                "rule": "Significance in one setting and non-significance in the other is not "
                "evidence of a difference. Only an interval for D that excludes 0 is reported as "
                "a measured difference.",
            },
            "inconclusive": "A decision with 0 wins in both arms (floor) or all wins in both "
            "(ceiling) for a setting is uninformative for that setting and kept in the tables as "
            "such.",
            "whole_task_dependence": "Decisions from the same run share a prefix; the 8 decisions "
            "are not 8 independent tasks.",
        },
        "budget": {
            "ceiling_usd": CAP_USD,
            "ledger": "experiments/m3_effort_confirm_v1/ledger.sqlite",
            "estimate_usd": "7-10: the screen cost $0.014 per continuation at 32,000 tokens; the "
            "longer cap adds cost only for the about 3% of replies that reached it.",
            "per_request_maximum_usd": POLICY.maximum / 1e9,
        },
        "stopping_and_interruption": {
            "hard_stop": "Budget cap; no call starts that could exceed it.",
            "on_transport_failure": "Stop the run. No retries.",
            "resume": "Job IDs already recorded in results_live.json are skipped; jobs "
            "interrupted by another job's stop are left pending.",
            "no_outcome_driven_expansion": True,
        },
        "provenance": {
            "confirm_manifest_sha256": sha256_file(CONFIRM),
            "screen_manifest_sha256": sha256_file(SCREEN),
            "store": "inputs/m1_original/runs/m1_think (read-only seed)",
        },
        "authorization": {
            "authorized_usd": 0,
            "authorized_by": None,
            "authorized_on": None,
            "note": "No paid call may run until authorized_usd is set to the approved figure.",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "decisions": len(decisions),
                "jobs": len(jobs),
                "policy": POLICY.key,
                "ceiling_usd": CAP_USD,
                "authorized_usd": 0,
                "api_calls": 0,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
