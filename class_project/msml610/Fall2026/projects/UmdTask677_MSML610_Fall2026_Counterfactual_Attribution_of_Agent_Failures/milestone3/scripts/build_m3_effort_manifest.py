#!/usr/bin/env python3
"""Freeze the M3 effort screen manifest, before any outcome of it.

Writes experiments/m3_effort_screen_v1/experiment_manifest.json: Haiku 5.5 at
effort "high" continuing Haiku 5.5's own saved games (default effort, "medium")
at the 8 pilot decisions, keep and re-decide arms, 10 continuations per arm.

The transfer is a change of settings on the same model, the "different
settings" option of the M3 plan. The screen asks only whether this policy wins
KRvK some of the time, so a later confirmation can measure transfer; its
outcomes are descriptive and are not labels for that confirmation.

Authorization starts at 0: no paid call runs until it is set to the approved
figure. Refuses to overwrite a manifest once results exist. No model calls.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from m3_runtime.policies import H5, H5_HIGH  # noqa: E402

OUT = ROOT / "experiments" / "m3_effort_screen_v1"
CONFIRM = ROOT / "experiments" / "m3_confirm_v1" / "experiment_manifest.json"
ARMS = ("keep_original_reply", "redecide_reply")
PER_ARM = 10
CAP_USD = 5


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
            "job_id": f"{d['decision_id']}:{H5_HIGH.key}:{arm}:{rep:02d}",
            "decision_id": d["decision_id"],
            "arm": arm,
            "replicate": rep,
            "target_model": H5_HIGH.model,
            "target_policy": H5_HIGH.key,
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
        "stage": "m3_effort_screen_v1",
        "status": "FROZEN_PENDING_AUTHORIZATION",
        "frozen_before_any_outcome": True,
        "follows": "experiments/m3_confirm_v1 (Haiku 4.5 was at the floor: 1 win in 478)",
        "purpose": "Screen a second policy for the transfer test: Haiku 5.5 at effort 'high' "
        "continuing the identical Haiku 5.5 prefixes. Checks that it wins KRvK some of the "
        "time from these checkpoints, and measures its cost.",
        "not_used_for": [
            "Confirmation labels: a later confirmation samples fresh continuations.",
            "Claims about model weights: the model is the same, only the effort changes.",
            "Population or benchmark frequencies.",
        ],
        "selection": {
            "decisions": selected,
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
                "key": H5_HIGH.key,
                "sampling": H5_HIGH.sampling(),
                "fingerprint": H5_HIGH.fingerprint,
            },
            "changes": [
                "output_config.effort 'high' is sent (the source sent none).",
                "max_tokens 32,000 instead of 16,000: the source's longest reply in "
                "m3_confirm_v1 used 12,694 tokens, and higher effort thinks longer. "
                "max_tokens is a backstop the model does not see.",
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
            "label": "Descriptive screen, no multiplicity correction, no claim.",
            "per_decision": "Wins per arm with Wilson 95% intervals; G = P(win | redecide) - "
            "P(win | keep) with a Newcombe 95% interval.",
            "reference": "The fresh default-effort G at the same 8 decisions from m3_confirm_v1 "
            "(30 per arm), shown side by side, descriptive.",
            "go_rule": "A decision is informative for the high-effort policy unless both arms are "
            "0/10 (floor) or both 10/10 (ceiling). The policy goes to a confirmation of the "
            "transfer if at least 4 of the 8 decisions are informative.",
        },
        "budget": {
            "ceiling_usd": CAP_USD,
            "ledger": "experiments/m3_effort_screen_v1/ledger.sqlite",
            "estimate_usd": "0.8-2.4: the default-effort policy cost $0.005 per continuation at "
            "these decisions in m3_confirm_v1; high effort is assumed to cost 1-3 times that.",
            "per_request_maximum_usd": H5_HIGH.maximum / 1e9,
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
                "policy": H5_HIGH.key,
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
