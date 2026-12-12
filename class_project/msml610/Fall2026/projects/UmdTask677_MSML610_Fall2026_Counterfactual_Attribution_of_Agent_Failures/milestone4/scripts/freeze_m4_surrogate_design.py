#!/usr/bin/env python3
"""
Freeze the M4 surrogate design before any model is fitted.

Writes `experiments/m4_surrogate_v1/design.json` once, with the sha256 of every
input and of the runtime modules that implement the design. Refuses to
overwrite an existing design; later changes go under `mid_run_amendments`.
No model calls and no fitting; the network stays blocked.

# Usage Example

> .venv/bin/python scripts/freeze_m4_surrogate_design.py
"""

import argparse
import datetime
import hashlib
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.recorded as m4reco  # noqa: E402
import m4_runtime.reply_features as m4repf  # noqa: E402
import m4_runtime.surrogate as m4surr  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = m4offl.EXPERIMENTS / "m4_surrogate_v1"
# Inputs, relative to the project folder.
INPUTS = [
    "milestone2/experiments/m2_direct_v2/m4_dataset_schema.json",
    "milestone2/experiments/m2_direct_v2/m4_predecision_features.csv",
    "milestone2/experiments/m2_direct_v2/m4_primary_labels.csv",
    "milestone2/experiments/m2_direct_v2/experiment_manifest.json",
    "milestone2/experiments/m2_direct_v2/stability_profiles.csv",
    "milestone2/inputs/m1_original/runs/m1_think/manifest.sqlite",
    "milestone3/experiments/m3_confirm_v1/report.json",
    "milestone3/experiments/m3_effort_confirm_v1/report.json",
]
# Runtime modules whose hash the report checks before fitting.
SOURCES = [
    "milestone4/m4_runtime/offline.py",
    "milestone4/m4_runtime/recorded.py",
    "milestone4/m4_runtime/reply_features.py",
    "milestone4/m4_runtime/surrogate.py",
]


def _sha256(path: pathlib.Path) -> str:
    """
    Hash a file.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_design() -> dict:
    """
    Build the frozen design.

    :return: design as a JSON-ready dict
    """
    for rel in INPUTS:
        m4surr.guarded_path(m4offl.PROJECT / rel)
    design = {
        "schema": "caaf.m4.surrogate_design/1",
        "experiment_id": "m4_surrogate_v1",
        "status": "frozen",
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "frozen_before_any_fit": True,
        "api_calls": 0,
        "api_cost_usd": 0,
        "purpose": (
            "A cheap screen for where to spend continuations: rank decisions by "
            "predicted repair gain G from features available before the "
            "decision (set A) or after the reply is generated and before it "
            "runs (set B). A feasibility check on 48 decisions from 4 starting "
            "positions, not a replacement for the estimate and not a "
            "generalization claim."
        ),
        "disclosed_prior_knowledge": [
            "The 48 labels, the 3 Holm-resolved decisions and the M3 taxonomy "
            "of the same 48 decisions were known before this design",
            "The claim patterns of feature set B were written after reading "
            "the 48 original replies and the M3 claim annotations "
            "(milestone3/m3_runtime/annotations.py). A development run before "
            "this freeze flagged exactly the 8 replies that M3 flagged as false "
            "claims. Set B is therefore optimistic in sample",
            "All 3 resolved decisions are in krk-m4-1, so the fold that scores "
            "them trains on positions with no resolved decision",
        ],
        "inputs_sha256": {rel: _sha256(m4offl.PROJECT / rel) for rel in INPUTS},
        "fields_read_from_m2_manifest": m4reco.IDENTITY_FIELDS,
        "never_read": [
            "decision_diagnostics_NOT_FEATURES.csv",
            "m4_input_timing_audit_NOT_FEATURES.json",
            "M2 manifest oracle fields (oracle_before_win, oracle_after_win, "
            "after_status)",
            "any tablebase value",
        ],
        "sources_sha256": {rel: _sha256(m4offl.PROJECT / rel) for rel in SOURCES},
        "data": {
            "rows": 48,
            "join_key": "decision_id",
            "label": "repair_gain (G = P(win | redecide) - P(win | keep), 30 per "
            "arm, Haiku 5.5 at default effort)",
            "resolved_definition": "holm_p < 0.05 and repair_gain > 0 (M2 "
            "primary Holm family of 48)",
            "informative_definition": "not 0 wins in both arms and not all wins "
            "in both arms",
        },
        "feature_sets": {
            "A": {
                "timing": "before the original reply is generated",
                "features": "the 28 allowlisted columns of "
                "m4_dataset_schema.json, in schema order",
            },
            "B": {
                "timing": "after the reply is generated, before its command "
                "runs; inputs are the recorded reply text and the board before "
                "the move; python-chess geometry only",
                "features": "A plus " + ", ".join(m4repf.FEATURE_NAMES),
                "definitions": {
                    "reply_move_is_rook": "1 if the reply's move moves the rook",
                    "reply_move_gives_check": "1 if the move gives check",
                    "reply_claim_made": "1 if the prose has at least one claim "
                    "matched by the patterns",
                    "reply_claim_false": "1 if python-chess contradicts at "
                    "least one matched claim",
                },
                "claim_patterns": [
                    {"kind": kind, "regex": pattern}
                    for kind, pattern in m4repf.PATTERNS
                ],
                "claim_rules": m4repf.__doc__.split("Claim kinds")[1]
                .split("Import as")[0]
                .strip(),
            },
        },
        "split": "Leave one starting position (task_id) out: 4 outer folds. "
        "All trials and decisions of a position stay on one side.",
        "models": {
            "zero": "predict 0",
            "train_mean": "predict the mean G of the training positions",
            "step_line": "least-squares line in step_before, fit on the "
            "training positions",
            "ridge_A": {
                "features": "A",
                "standardize": "training mean and population sd; zero-variance "
                "columns dropped",
                "intercept": "training mean of G, unpenalized",
                "alpha_grid": [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000],
                "alpha_selection": "inner leave-one-position-out over the 3 "
                "training positions; pooled inner MSE; ties within 1e-12 go "
                "to the larger alpha",
            },
            "tree_A": {
                "features": "A",
                "max_depth": 2,
                "min_leaf": 4,
                "criterion": "largest SSE reduction; midpoints between distinct "
                "values; ties to the first feature, then the lowest threshold",
            },
            "ridge_B": "as ridge_A, on feature set B",
            "tree_B": "as tree_A, on feature set B",
        },
        "primary_models": ["ridge_A", "ridge_B"],
        "metrics": {
            "spearman_pooled": "Spearman (average ranks for ties) between the "
            "48 held-out predictions and G; undefined for zero and train_mean "
            "(constant within each fold)",
            "spearman_per_position": "Spearman within each held-out position",
            "spearman_informative": "pooled Spearman on informative decisions",
            "mae": "mean absolute error over the 48 held-out predictions",
            "resolved_ranks": "rank of each resolved decision by predicted G "
            "(1 = highest; ties averaged), within krk-m4-1 (9 decisions) and "
            "among all 48; count of resolved decisions in the top 12 of 48",
        },
        "intervals": {
            "method": "percentile bootstrap over the 7 source runs (resample "
            "runs with replacement, keep all decisions of each); predictions "
            "held fixed, so the interval covers evaluation noise, not refit "
            "noise",
            "resamples": 10000,
            "seed": 677,
            "level": 0.95,
            "quantile_method": "numpy.quantile default (linear)",
            "undefined_resamples": "skipped and counted",
            "paired_differences": [
                "spearman(ridge_A) - spearman(step_line)",
                "spearman(ridge_B) - spearman(ridge_A)",
                "spearman(tree_B) - spearman(tree_A)",
                "mae(model) - mae(train_mean), every model",
            ],
        },
        "decision_rules": [
            "A model ranks decisions better than chance only if the interval "
            "of its pooled Spearman excludes 0",
            "One model beats another only if the interval of the paired "
            "difference excludes 0",
            "Otherwise the comparison is reported as unresolved, not as no "
            "difference",
            "Result framing: a cheap screen for where to spend continuations, "
            "never generalization",
        ],
        "label_checks": {
            "stability_m3_confirm": "M2 primary G against fresh M3 "
            "m3_confirm_v1 Haiku 5.5 G on the 13 shared decisions: Spearman, "
            "mean |difference|, same sign among decisions informative in both; "
            "plus each model's Spearman against the fresh labels",
            "stability_m2_repeat": "M2 primary G against the M2 independent "
            "repeat (stability_profiles.csv, 17 decisions): same statistics",
            "cross_policy": "each model's held-out predictions against "
            "m3_effort_confirm_v1 G at effort high on its 8 decisions, as a "
            "ranking check only; with the medium-effort G of the same 8 for "
            "comparison",
            "note": "No intervals for these small checks; descriptive only",
        },
        "outputs": [
            "reply_features.csv",
            "predictions.csv",
            "report.json",
            "REPORT.md",
            "lopo_scatter.png",
            "resolved_ranks.png",
        ],
        "mid_run_amendments": [],
    }
    return design


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-v",
        dest="log_level",
        default="INFO",
        help="Logging level",
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level)
    path = STAGE / "design.json"
    if path.exists():
        raise FileExistsError(f"'{path}' is frozen; add an amendment instead")
    STAGE.mkdir(parents=True, exist_ok=True)
    design = build_design()
    path.write_text(json.dumps(design, indent=2, sort_keys=True) + "\n")
    _LOG.info("Wrote '%s' sha256=%s", path, _sha256(path))


if __name__ == "__main__":
    _main(_parse())
