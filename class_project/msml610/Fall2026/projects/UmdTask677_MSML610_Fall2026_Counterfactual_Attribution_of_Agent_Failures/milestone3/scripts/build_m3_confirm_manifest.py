#!/usr/bin/env python3
"""Freeze the M3 confirmation stage manifest, before any confirmation outcome.

Writes experiments/m3_confirm_v1/experiment_manifest.json:
  * Haiku 5.5 fresh reference: 13 decisions (the 8 pilot decisions plus every
    decision of the two krk-m4-1 failures), 30 continuations per arm
  * Haiku 4.5 confirmation: the 8 pilot decisions, 30 continuations per arm
  * the comparison metric, uncertainty, multiplicity and inconclusive rules

Pilot outcomes (experiments/m3_live_v1) are not used as labels here. Refuses to
overwrite a manifest once results exist. No model calls, no network.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "m3_confirm_v1"
TAX = ROOT / "experiments" / "m3_offline_v1" / "taxonomy.json"
FORECAST = ROOT / "experiments" / "m3_plan_v1" / "cost_forecast.json"
PILOT = ROOT / "experiments" / "m3_live_v1" / "experiment_manifest.json"

H45 = "anthropic/claude-haiku-4-5-20251001"
H55 = "anthropic/claude-haiku-5-5"
ARMS = ("keep_original_reply", "redecide_reply")
PER_ARM = 30
CAP_USD = 45


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    if any((OUT / n).exists() for n in ("results_live.json", "results.json")):
        print(
            "results exist: refusing to rewrite a frozen design", file=sys.stderr
        )
        return 1
    forecast = json.loads(FORECAST.read_text())
    tax = {d["decision_id"]: d for d in json.loads(TAX.read_text())["decisions"]}
    transfer = list(forecast["selected_decisions"])
    m4 = sorted(k for k in tax if k.startswith("krk-m4-1_"))
    reference = transfer + [k for k in m4 if k not in transfer]
    assert (
        len(transfer) == 8
        and len(reference) == forecast["reference_union_decisions"] == 13
    )

    decisions, jobs = [], []
    for did in reference:
        d = tax[did]
        stats = d["m2_primary_statistics"]
        models = [H55] + ([H45] if did in transfer else [])
        decisions.append(
            {
                "decision_id": did,
                "task_id": d["task_id"],
                "trial": d["trial"],
                "step": d["step"],
                "before_checkpoint": d["before_checkpoint"],
                "source_branch_id": d["branch_id"],
                "original_reply_sha256": d["reply_sha256"],
                "models": models,
                "m2_repair_gain": stats["repair_gain"],
                "m2_holm_p": stats["holm_p"],
                "m2_keep": [stats["keep_wins"], stats["keep_n"]],
                "m2_redecide": [stats["redecide_wins"], stats["redecide_n"]],
                "causal_status": d["causal_status"],
            }
        )
        for model in models:
            for arm in ARMS:
                for rep in range(PER_ARM):
                    jobs.append(
                        {
                            "job_id": f"{did}:{model}:{arm}:{rep:02d}",
                            "decision_id": did,
                            "arm": arm,
                            "replicate": rep,
                            "target_model": model,
                            "before_checkpoint": d["before_checkpoint"],
                            "source_branch_id": d["branch_id"],
                        }
                    )
    # Interleave models, decisions and arms so an interruption leaves no block unsampled.
    jobs.sort(
        key=lambda j: (
            j["replicate"],
            j["decision_id"],
            j["target_model"],
            j["arm"],
        )
    )

    manifest = {
        "schema": "caaf.m3.live_stage/1",
        "stage": "m3_confirm_v1",
        "status": "FROZEN_AUTHORIZED",
        "frozen_before_any_outcome": True,
        "follows": "experiments/m3_live_v1 (technical/cost pilot; its outcomes are not labels here)",
        "purpose": "Fresh, independent estimates of the repair gain G at selected decisions for "
        "Haiku 5.5 (the M2 model) and for Haiku 4.5 continuing Haiku 5.5's identical "
        "prefixes, and a comparison of the two.",
        "not_used_for": [
            "Haiku 4.5's own failure taxonomy (its own fresh failures are not sampled).",
            "Population or benchmark frequencies.",
            "Any other task family.",
        ],
        "selection": {
            "transfer_decisions": transfer,
            "reference_decisions": reference,
            "rule": "The 8 pilot decisions (fixed by M2 statistics) plus every decision of the two "
            "krk-m4-1 failures, as proposed in experiments/m3_plan_v1 before the pilot.",
        },
        "decisions": decisions,
        "jobs": jobs,
        "design": {
            "arms": list(ARMS),
            "arm_definitions": {
                "keep_original_reply": "Restore the checkpoint, force the complete original Haiku 5.5 "
                "reply once, then every later call uses the arm's model.",
                "redecide_reply": "Restore the checkpoint; the arm's model decides immediately.",
            },
            "continuations_per_arm": PER_ARM,
            "continuations": {
                "haiku_5_5": 13 * 2 * PER_ARM,
                "haiku_4_5": 8 * 2 * PER_ARM,
                "total": 21 * 2 * PER_ARM,
            },
            "path": "Both models run through m3_runtime.transfer.fork_transfer with the declared "
            "policy of m3_runtime.policies. For Haiku 5.5 this is the M2 policy except "
            "drop_params=False (M2 recorded True) and service_tier is not sent (M2's was "
            "silently dropped); the wire request is otherwise the same.",
        },
        "analysis": {
            "metric": "G = P(win | redecide) - P(win | keep original reply), per decision and model.",
            "uncertainty": "Wilson 95% per arm; Newcombe hybrid 95% interval for G.",
            "tests": "Two-sided Fisher exact test of keep vs redecide per decision and model.",
            "multiplicity": "Holm within each model family: 13 Haiku 5.5 tests, 8 Haiku 4.5 tests.",
            "cross_model": {
                "per_decision": "D = G(4.5) - G(5.5) at the 8 transfer decisions, Wald 95% interval "
                "from the four arm proportions; descriptive, no correction.",
                "summary": "Sign agreement of G among decisions informative in both models; Spearman "
                "rank correlation of G across the 8 decisions; mean |D|.",
                "rule": "Significance in one model and non-significance in the other is not evidence "
                "of a model difference. Only an interval for D that excludes 0 is reported as "
                "a measured difference.",
            },
            "inconclusive": "A decision with 0 wins in both arms (floor) or 30 in both (ceiling) for a "
            "model is uninformative for that model and kept in the tables as such.",
            "replication": "Haiku 5.5 reference G is compared with the frozen M2 G at the same 13 "
            "decisions (agreement of sign and interval overlap, descriptive).",
            "whole_task_dependence": "Decisions from the same run share a prefix; the 13 decisions are "
            "not 13 independent tasks.",
        },
        "budget": {
            "ceiling_usd": CAP_USD,
            "ledger": "experiments/m3_confirm_v1/ledger.sqlite",
            "estimate_usd": "about 20-30 from the pilot's measured cost per continuation",
        },
        "stopping_and_interruption": {
            "hard_stop": "Budget cap; no call starts that could exceed it.",
            "on_transport_failure": "Stop the run. No retries.",
            "resume": "Job IDs already recorded in results_live.json are skipped.",
            "no_outcome_driven_expansion": True,
        },
        "provenance": {
            "taxonomy_sha256": sha256_file(TAX),
            "forecast_sha256": sha256_file(FORECAST),
            "pilot_manifest_sha256": sha256_file(PILOT),
            "store": "inputs/m1_original/runs/m1_think (read-only seed)",
        },
        "authorization": {
            "authorized_usd": CAP_USD,
            "authorized_by": "Linu (project owner), approved in the working session",
            "authorized_on": "2026-11-22",
            "note": "Approves this confirmation stage only, up to the $45 ceiling.",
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
                "haiku_5_5_jobs": sum(j["target_model"] == H55 for j in jobs),
                "haiku_4_5_jobs": sum(j["target_model"] == H45 for j in jobs),
                "ceiling_usd": CAP_USD,
                "api_calls": 0,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
