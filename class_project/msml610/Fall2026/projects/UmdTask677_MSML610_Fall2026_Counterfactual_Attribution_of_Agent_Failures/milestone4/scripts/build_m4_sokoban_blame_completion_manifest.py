#!/usr/bin/env python3
"""
Build stage 3.3b's manifest: the 78 continuations stage 3.3 did not complete.

Stage 3.3 (design 35e357f0) ended after four stops with 322 of its 400
continuations completed: 15 failed in flight (network and provider errors, not
retried) and 63 were never run. This stage runs exactly those 78 jobs, copied
unchanged from 3.3's frozen manifest (same forks, arms, replicates, policy,
harness and order), with 4 workers. It was added at the approver's review on
2026-12-09, after 3.3's per-decision results had been seen.

The report (`scripts/report_m4_sokoban_blame_completion.py`) shows 3.3 as
frozen and, side by side, the same per-decision analysis on the completed
3.3 + 3.3b continuations; 3.3 as frozen stays the primary record.

Reads  : `experiments/m4_sokoban_blame_v1/` (manifest, freeze record, live
         results; read only) and, for the cost estimate, what 3.3's builder
         reads from stage 3.2
Writes : `--draft` (default): `experiment_manifest.draft.json`, which no runner
         reads; `--freeze`: `experiment_manifest.json` and `freeze.json`, once

Usage:
> .venv/bin/python scripts/build_m4_sokoban_blame_completion_manifest.py
> .venv/bin/python scripts/build_m4_sokoban_blame_completion_manifest.py --freeze

No model calls, no network. The cap is left empty: it is recorded only after
the approver sets it.
"""

import argparse
import collections
import copy
import datetime
import gzip
import importlib.util
import json
import logging
import math
import pathlib
import sys
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_blame_v1b"
BASE = "m4_sokoban_blame_v1"
BASE_DIR = f"experiments/{BASE}"
WORKERS = 4
# 3.3's records fix these counts before this stage: any other number means
# the records changed, and the build stops.
EXPECTED = {"errors": 15, "not_run": 63, "jobs": 78}
REVIEW_DATE = "2026-12-09"


def _script(name: str) -> Any:
    """
    Load a sibling script as a module (the scripts folder is not a package).

    :param name: script name without `.py`
    :return: module
    """
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 3.3's builder: its selection rule and cost estimate, reused unchanged.
_B33 = _script("build_m4_sokoban_blame_manifest")


# #############################################################################
# Selection
# #############################################################################


def missing_jobs(base: Dict, results: List[Dict]) -> Dict[str, Any]:
    """
    Return 3.3's jobs that have no completed record, in 3.3's frozen order.

    :param base: 3.3's manifest
    :param results: 3.3's live records
    :return: the jobs, the errored and never-run job ids, counts per decision
    """
    ids = [r["job_id"] for r in results]
    # Resume skips recorded jobs, so each job has at most one record.
    if len(ids) != len(set(ids)):
        raise ValueError("3.3 has more than one record for a job")
    done = {r["job_id"] for r in results if r["status"] == "completed"}
    errors = sorted(r["job_id"] for r in results if r["status"] != "completed")
    jobs = [j for j in base["jobs"] if j["job_id"] not in done]
    not_run = [j["job_id"] for j in base["jobs"] if j["job_id"] not in set(ids)]
    per_decision: Dict[str, Dict[str, int]] = collections.defaultdict(
        lambda: collections.Counter()
    )
    for j in jobs:
        per_decision[j["decision_id"]][j["arm"]] += 1
    out = {
        "jobs": jobs,
        "errors": errors,
        "not_run": not_run,
        "per_decision": {k: dict(v) for k, v in per_decision.items()},
    }
    return out


def _observed_cost(base_dir: pathlib.Path) -> Dict[str, float]:
    """
    Return 3.3's settled cost per completed continuation, per arm.

    :param base_dir: 3.3's folder
    :return: dollars per continuation, from 3.3's report
    """
    report = json.loads((base_dir / "report.json").read_text())
    per_arm = report["secondary"]["per_arm"]
    out = {arm: v["cost_per_continuation_usd"] for arm, v in per_arm.items()}
    return out


# #############################################################################
# Manifest
# #############################################################################


def build_manifest(
    base: Dict,
    base_record: Dict,
    missing: Dict[str, Any],
    est: Dict[str, Any],
    observed: Dict[str, float],
) -> Dict:
    """
    Build stage 3.3b's manifest from 3.3's.

    :param base: 3.3's frozen manifest
    :param base_record: 3.3's freeze record
    :param missing: output of `missing_jobs()`
    :param est: 3.3's estimate applied to these jobs
    :param observed: output of `_observed_cost()`
    :return: manifest, status `DRAFT_AWAITING_APPROVAL`
    """
    got = {
        "errors": len(missing["errors"]),
        "not_run": len(missing["not_run"]),
        "jobs": len(missing["jobs"]),
    }
    if got != EXPECTED:
        raise ValueError(f"3.3's records give {got}, not {EXPECTED}")
    maximum = base["budget"]["per_request_maximum_usd"]
    reservations = WORKERS * maximum
    cap = float(math.ceil(_B33.COST_MARGIN * est["high_usd"] + reservations))
    files = copy.deepcopy(base["files"])
    # 3.3's design hash and records fix which jobs are missing.
    for name, rel in (
        ("base_freeze_3_3", f"{BASE_DIR}/freeze.json"),
        ("base_results_3_3", f"{BASE_DIR}/results_live.json.gz"),
    ):
        files[name] = {"path": rel, "sha256": m4stag.file_sha256(ROOT / rel)}
    design = copy.deepcopy(base["design"])
    design.update(
        {
            "continuations": len(missing["jobs"]),
            "completes": missing["per_decision"],
            "order": "3.3's frozen order restricted to these jobs: replicate "
            "by replicate; within one, games in 3.2's run order, decisions in "
            "order, keep then re-decide",
            "workers": WORKERS,
            "workers_basis": "Set by the approver, as in 3.3",
        }
    )
    manifest = {
        "schema": m4stag.SCHEMA,
        "stage": STAGE,
        "status": "DRAFT_AWAITING_APPROVAL",
        # This stage's own outcomes are unseen; 3.3's were seen.
        "frozen_before_any_outcome": False,
        "outcomes_seen_before_freeze": {
            "3.3": "every per-decision result (report.json of 2026-12-05) and "
            "the review of it",
            "3.3b": "none",
        },
        "purpose": (
            "Stage 3.3b: run the 78 continuations of stage 3.3 that did not "
            "complete (15 failed in flight, 63 never run), unchanged, so "
            "that every 3.3 decision can be shown at up to 10 continuations "
            "per arm next to 3.3 as frozen."
        ),
        "design_basis": {
            "set_by_approver": f"{REVIEW_DATE}: after the PR review, run only "
            "the 78 missing 3.3 continuations (15 errored, 63 never run), same "
            "design as 3.3 otherwise, 4 workers. Added after 3.3's "
            "per-decision results were seen; the report shows 3.3 as frozen "
            "and the completed 3.3 + 3.3b counts side by side",
            "base_stage": BASE,
            "base_design_sha256": base_record["design_sha256"],
            "jobs": "copied unchanged from 3.3's manifest: every job with no "
            "completed 3.3 record, fixed by 3.3's records before this stage",
            "errored_3_3": missing["errors"],
            "never_run_3_3": len(missing["not_run"]),
        },
        "not_used_for": [
            "Choosing continuations by outcome: the 78 are every job 3.3 did "
            "not complete.",
            "Replacing 3.3 as frozen, which stays the primary record.",
            "Claims beyond these 20 decisions of these 6 games, this model "
            "and this harness.",
        ],
        "family": base["family"],
        "configs": base["configs"],
        "files": files,
        "store_seed": base["store_seed"],
        "policy": base["policy"],
        "selection": base["selection"],
        "jobs": missing["jobs"],
        "design": design,
        "analysis": {
            "frozen_3_3": "3.3's report as frozen (design "
            f"{base_record['design_sha256'][:8]}), shown unchanged",
            "completed_3_3_plus_3_3b": "the same per-decision analysis as "
            "3.3 on every completed 3.3 and 3.3b continuation: per decision, "
            "both arms at n = the smaller completed count, each arm's "
            "lowest-numbered replicates; keep and re-decide wins, G, its "
            "Newcombe 95% interval, the two-sided Fisher exact p and the "
            "Holm-adjusted p over all 20 decisions; both arms at 0 wins or "
            "both at every win is uninformative, not no effect",
            "timing": "Specified before any 3.3b outcome but after 3.3's "
            "per-decision results were seen, so the completed analysis is not "
            "pre-specified in 3.3's sense; it is reported next to 3.3 as "
            "frozen, never instead of it",
            "exploratory": "3.3's amendment 6 summary (pivots pooled, no "
            "p-value) recomputed on the completed counts, labelled exploratory",
            "base": base["analysis"],
        },
        "budget": {
            "proposed_cap_usd": cap,
            "ledger": f"experiments/{STAGE}/ledger.sqlite",
            "per_request_maximum_usd": maximum,
            "workers": WORKERS,
            "estimate": est,
            "observed_3_3_usd_per_continuation": observed,
            "cap_sizing": "As in 3.3: a request starts only if the spend, the "
            f"open reservations and its own ${maximum:.3f} maximum fit under "
            f"the cap; a failed request keeps its maximum. ${cap:.0f} = "
            f"{_B33.COST_MARGIN} x the high estimate ${est['high_usd']:.2f} + "
            f"{WORKERS} workers' reservations (${reservations:.2f}), rounded "
            "up",
        },
        "stopping_and_interruption": base["stopping_and_interruption"],
        "execution": {
            **base["execution"],
            "launch": f"bash scripts/launch_m4_stage.sh {STAGE} --live",
            "reattach": f"tmux attach -r -t {STAGE}",
            "progress": ".venv/bin/python scripts/stage_status.py --stage "
            f"{STAGE}",
        },
        "sources_sha256": None,
        "authorization": {
            "authorized_usd": None,
            "approved_by": m4stag.APPROVER,
            "authorized_on": None,
            "note": "Approves this 78-continuation completion stage only, up "
            "to authorized_usd; no allowance carries over to any other stage.",
        },
        "mid_run_amendments": [],
    }
    return manifest


def build(base_dir: pathlib.Path, source_dir: pathlib.Path) -> Dict:
    """
    Find 3.3's missing jobs, estimate them with 3.3's method, build.

    :param base_dir: 3.3's folder
    :param source_dir: 3.2's folder
    :return: manifest draft
    """
    base = m4stag.load_stage(base_dir)
    base_record = json.loads((base_dir / "freeze.json").read_text())
    with gzip.open(base_dir / "results_live.json.gz", "rt") as fh:
        results = json.load(fh)
    missing = missing_jobs(base, results)
    selection = _B33.select(source_dir)
    est = _B33.estimate(source_dir, missing["jobs"], selection)
    manifest = build_manifest(
        base, base_record, missing, est, _observed_cost(base_dir)
    )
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
    manifest = build(m4offl.EXPERIMENTS / BASE, m4offl.EXPERIMENTS / _B33.SOURCE)
    stage_dir = m4offl.EXPERIMENTS / STAGE
    stage_dir.mkdir(exist_ok=True)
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
                "completes": manifest["design"]["completes"],
                "design_sha256": design,
                "budget": manifest["budget"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
