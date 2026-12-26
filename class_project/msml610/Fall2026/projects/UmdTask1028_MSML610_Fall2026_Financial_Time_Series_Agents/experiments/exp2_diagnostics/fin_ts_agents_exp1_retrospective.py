#!/usr/bin/env python
"""
Apply the diagnostic metrics post hoc to the 12 formal trials of Experiment 1.

The analysis is post hoc: it changes no formal reward and reads only saved
evidence; it never runs a submitted script.
- The trial records of `experiments/followup_trials/results.json`
- The regrade of `experiments/followup_regrade/results.json`
- The saved submissions of `experiments/followup_release/submissions/`
- From the private follow-up dir: the per-test verifier results of each trial
  and, per task, `contract.json`, `tolerances.json`, and the expected outputs
  of the visible input (public since `D75`, through the released seed)

It writes `exp1_retrospective.json` next to itself, with counts and rates only.

Usage, from the project dir:
> python3 experiments/exp2_diagnostics/fin_ts_agents_exp1_retrospective.py \
    --private_dir ~/.local/share/fin_ts_agents/followup_private

Import as:

import experiments.exp2_diagnostics.fin_ts_agents_exp1_retrospective as eedfaer
"""

import argparse
import glob
import json
import logging
import os
import sys
from typing import Any, Dict, List

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, _PROJECT_DIR)

import fin_ts_agents_diagnostics as fitadiag  # noqa: E402

_LOG = logging.getLogger(__name__)

# Re-run status of the trial records -> status of the evaluator.
_RERUN = {
    "reproduced": "reproduced",
    "ran": "ran",
    "exited with an error": "error",
    "no script": "no_script",
}


def _load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _get_tests(private_dir: str, trial: Dict[str, Any]) -> Any:
    """
    Return the verifier tests of a trial without their messages, or `None`.
    """
    pattern = os.path.join(
        private_dir,
        "trials",
        "jobs",
        trial["trial"],
        trial["harbor_trial_name"],
        "verifier",
        "test_results.json",
    )
    paths = glob.glob(pattern)
    tests = None
    if paths:
        tests = [
            {k: t[k] for k in ("name", "group", "tag", "outcome")}
            for t in _load_json(paths[0])
        ]
    return tests


def build_records(private_dir: str) -> List[Dict[str, Any]]:
    """
    Build the evaluator records of the 12 trials.
    """
    trials = _load_json(
        os.path.join(_PROJECT_DIR, "experiments/followup_trials/results.json")
    )["trials"]
    regrade = {
        s["trial"]: s
        for s in _load_json(
            os.path.join(
                _PROJECT_DIR, "experiments/followup_regrade/results.json"
            )
        )["slots"]
    }
    records = []
    for t in trials:
        case_dir = os.path.join(private_dir, "bundles", t["case"].lower())
        tests_dir = os.path.join(case_dir, "tests")
        sub = t["submission"]
        output_dir = os.path.join(
            _PROJECT_DIR,
            "experiments/followup_release/submissions",
            t["trial"],
            "output",
        )
        numerical = fitadiag.compare_outputs(
            output_dir,
            os.path.join(tests_dir, "expected", "visible"),
            _load_json(os.path.join(tests_dir, "contract.json")),
            _load_json(os.path.join(tests_dir, "tolerances.json")),
        )
        slot = regrade.get(t["trial"])
        regrade_reward = None
        if slot is not None and slot["same"]["reward"]:
            regrade_reward = t["reward"]
        elif slot is not None:
            regrade_reward = 1 - t["reward"]
        records.append(
            {
                "trial": t["trial"],
                "config": t["config"],
                "case_id": t["case"],
                "instance": "followup",
                "attempt": 1,
                "scored": t["scored"],
                "reward": t["reward"],
                "regrade_reward": regrade_reward,
                "agent_timeout": t["agent_timeout"],
                "script_present": sub["script_present_at_collection"],
                "required_outputs": sub["required_outputs"],
                "outputs_present": sub["required_outputs_present_at_collection"],
                "rerun": _RERUN.get(sub["final_script_rerun_on_visible_input"]),
                "tests": _get_tests(private_dir, t),
                "runtime_s": {
                    "agent": t["runtime_s"]["agent_execution"],
                    "harbor_trial": t["runtime_s"]["harbor_trial"],
                    "launcher": t["runtime_s"]["launcher_elapsed"],
                },
                "numerical": numerical,
                "tool_events": None,
            }
        )
    return records


def _strip(numerical: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep the counts of each file and field, never a value.
    """
    files = {}
    for name, result in numerical["files"].items():
        files[name] = {
            k: v
            for k, v in result.items()
            if k
            in (
                "alignment",
                "rows_expected",
                "rows_submitted",
                "columns_missing",
                "columns_extra",
                "keys_missing",
                "keys_duplicate",
                "keys_extra",
                "fields",
            )
        }
    return {"files": files, "total": numerical["total"]}


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--private_dir", required=True, help="Follow-up private dir"
    )
    parser.add_argument(
        "--out_file", default=os.path.join(_THIS_DIR, "exp1_retrospective.json")
    )
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    records = build_records(os.path.expanduser(args.private_dir))
    metrics = fitadiag.compute_metrics(records)
    report = {
        "label": "post hoc diagnostic analysis of Experiment 1; the formal rewards are unchanged",
        "inputs": [
            "experiments/followup_trials/results.json",
            "experiments/followup_regrade/results.json",
            "experiments/followup_release/submissions/",
            "<PRIVATE>/followup_private: verifier test results, contracts, tolerances, expected visible outputs",
        ],
        "not_available": {
            "error_recovery_rate": "the Experiment 1 summaries do not record executed tool calls",
            "consistency_rate": "Experiment 1 ran one attempt per configuration and task",
        },
        "trials": {
            r["trial"]: {
                "config": r["config"],
                "case_id": r["case_id"],
                "reward": r["reward"],
                "groups": fitadiag.get_group_results(r["tests"]),
                "failure": metrics["failures"][r["trial"]],
                "numerical": _strip(r["numerical"]),
            }
            for r in records
        },
        "configs": metrics["configs"],
        "first_failure_counts": metrics["first_failure_counts"],
    }
    with open(args.out_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=1, sort_keys=True)
        file.write("\n")
    _LOG.info("Wrote '%s'", args.out_file)
    return 0


if __name__ == "__main__":
    sys.exit(_main(_parse()))
