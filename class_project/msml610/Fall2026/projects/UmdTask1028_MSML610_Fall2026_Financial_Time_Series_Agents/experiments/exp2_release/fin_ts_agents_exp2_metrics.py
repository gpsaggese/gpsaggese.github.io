#!/usr/bin/env python
"""
Recompute the Experiment 2 metrics from the public release and a regrade.

Inputs, all public:
- the 8 bundles rebuilt from `master_seed.txt` (README.md of this dir): the
  contract, the tolerances, and the expected outputs of the visible input
- the saved submissions of `submissions/` and `submissions/manifest.json`
- the regrade work dir of `regrade.sh run`: the verifier results of each slot
- `evidence/tool_events.json`: the tool-call outcomes of each trial
- `experiments/exp2_trials/results.json`: the facts of the original runs that
  no regrade can reproduce (the reward, the agent timeout, the runtimes)

It never runs a submitted file: it reads the saved outputs as data.

It builds the evaluator record of each trial as the collector
`experiments/exp2_trials/fin_ts_agents_exp2_results.py` does from the private
evidence, computes the metrics with the same function, and compares each
metric with the committed `experiments/exp2_trials/metrics.json`.

Usage, from the project dir:
> python3 experiments/exp2_release/fin_ts_agents_exp2_metrics.py \
    --bundles_dir <BUNDLES_DIR> --work_dir <WORK_DIR> \
    --output <WORK_DIR>/metrics_recomputed.json

Import as:

import experiments.exp2_release.fin_ts_agents_exp2_metrics as eerfaemet
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from typing import Any, Dict, List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, _PROJECT_DIR)
sys.path.insert(0, os.path.join(_PROJECT_DIR, "experiments", "exp2_trials"))

import fin_ts_agents_diagnostics as fitadiag  # noqa: E402
import fin_ts_agents_exp2_results as fitaer  # noqa: E402

_LOG = logging.getLogger(__name__)

# How each metric is obtained from the public release.
# - `recomputed`: from the saved files, the rebuilt bundles, and the regrade
# - `original_run`: from facts of the original runs, published in
#   `results.json`, which no regrade can reproduce
# - `derived_evidence`: from the released tool-call outcomes, which the
#   collector derived from the private session stores (`D95`)
METRIC_SOURCES = {
    "verified_task_success_rate": "original_run",
    "code_generation_rate": "recomputed",
    "execution_success_rate": "recomputed",
    "artifact_completion_rate": "recomputed",
    "schema_compliance_rate": "recomputed",
    "numerical_accuracy": "recomputed",
    "hidden_test_success_rate": "recomputed",
    "temporal_correctness": "recomputed",
    "timeout_rate": "original_run",
    "error_recovery_rate": "derived_evidence",
    "runtime": "original_run",
    "reproducibility_agreement": "recomputed",
    "consistency_rate": "original_run",
}


def _load(path: str) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _regrade_trial_dir(work_dir: str, slot: str) -> str:
    """
    Return the single Harbor trial dir of the regrade of a slot.
    """
    job = os.path.join(work_dir, "jobs", "rg." + slot)
    dirs = [d for d in os.listdir(job) if os.path.isdir(os.path.join(job, d))]
    if len(dirs) != 1:
        raise ValueError(f"Expected 1 trial dir in '{job}', found {len(dirs)}")
    return os.path.join(job, dirs[0])


def build_records(
    bundles_dir: str, work_dir: str, scratch_dir: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Return the result rows and the evaluator records rebuilt from public data.

    :param bundles_dir: the dir of the 8 rebuilt bundles
    :param work_dir: the regrade work dir of `regrade.sh`
    :param scratch_dir: an empty dir for the empty output dirs
    :return: the rows for the primary counts and the evaluator records
    """
    manifest = _load(os.path.join(_THIS_DIR, "submissions", "manifest.json"))
    events = _load(os.path.join(_THIS_DIR, "evidence", "tool_events.json"))
    original = {
        t["slot"]: t
        for t in _load(
            os.path.join(
                _PROJECT_DIR, "experiments", "exp2_trials", "results.json"
            )
        )["trials"]
    }
    empty_dir = os.path.join(scratch_dir, "empty_output")
    os.makedirs(empty_dir)
    rows, records = [], []
    for slot in manifest["slots"]:
        name = slot["slot"]
        run = original[name]
        bundle = os.path.join(bundles_dir, slot["task"])
        contract = _load(os.path.join(bundle, "tests", "contract.json"))
        tolerances = _load(os.path.join(bundle, "tests", "tolerances.json"))
        required = [o["file"] for o in contract["outputs"]]
        tdir = _regrade_trial_dir(work_dir, name)
        tests = [
            {k: t[k] for k in ("name", "group", "tag", "outcome")}
            for t in _load(os.path.join(tdir, "verifier", "test_results.json"))
        ]
        regrade_reward = _load(os.path.join(tdir, "verifier", "reward.json"))[
            "reward"
        ]
        # Only a regular solve.py counts as a script: a link is not a file
        # (`D39`, `D93`).
        script = "solve.py" in slot["solution_files"]
        rerun, _ = fitaer._rerun_status(
            os.path.join(tdir, "verifier", "junit.xml")
        )
        if not script:
            rerun = "no_script"
        present = [f for f in required if f in slot["output_files"]]
        output_dir = os.path.join(_THIS_DIR, "submissions", name, "output")
        if not os.path.isdir(output_dir):
            output_dir = empty_dir
        numerical = fitadiag.compare_outputs(
            output_dir,
            os.path.join(bundle, "tests", "expected", "visible"),
            contract,
            tolerances,
        )
        ev = events["slots"][name]
        tool_events = (
            None if ev is None else [{"ok": c == "1"} for c in ev["outcomes"]]
        )
        times = run["runtime_s"]
        rows.append(
            {
                "config": slot["config"],
                "scored": run["scored"],
                "reward": run["reward"],
            }
        )
        records.append(
            {
                "trial": name,
                "config": slot["config"],
                "case_id": slot["case"],
                "instance": "synthetic",
                "attempt": slot["attempt"],
                "scored": run["scored"],
                "reward": run["reward"] if run["scored"] else None,
                "regrade_reward": regrade_reward,
                "regrade_method": "public release",
                "agent_timeout": run["agent_timeout"],
                "script_present": script,
                "required_outputs": required,
                "outputs_present": present,
                "rerun": rerun,
                "tests": tests,
                "runtime_s": {
                    "agent": times["agent_execution"],
                    "harbor_trial": times["harbor_trial"],
                    "launcher": times["launcher"],
                },
                "numerical": numerical,
                "tool_events": tool_events,
            }
        )
    return rows, records


def compare(
    recomputed: Dict[str, Any], committed: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compare each metric of each group with the committed metrics.

    :return: per table and group, the metrics that agree and those that differ
    """
    out: Dict[str, Any] = {"tables": {}, "n_agree": 0, "n_differ": 0}
    for table, value in committed.items():
        if table in ("label", "family_names"):
            continue
        if table in ("primary", "consistency_by_config"):
            same = recomputed.get(table) == value
            out["tables"][table] = {"agree": same}
            out["n_agree" if same else "n_differ"] += 1
            continue
        groups = value["configs"] if table == "by_config" else value
        if table == "overall":
            groups = {"all": value}
        rec_groups = recomputed[table]
        if table == "by_config":
            rec_groups = rec_groups["configs"]
        if table == "overall":
            rec_groups = {"all": rec_groups}
        res: Dict[str, Any] = {}
        for gname, gmetrics in groups.items():
            for metric, mval in gmetrics.items():
                same = rec_groups.get(gname, {}).get(metric) == mval
                res.setdefault(metric, {"agree": 0, "differ": []})
                if same:
                    res[metric]["agree"] += 1
                else:
                    res[metric]["differ"].append(gname)
                out["n_agree" if same else "n_differ"] += 1
        if table == "by_config":
            for key in ("failures", "first_failure_counts"):
                same = recomputed["by_config"].get(key) == value.get(key)
                res[key] = {"agree": int(same), "differ": [] if same else [key]}
                out["n_agree" if same else "n_differ"] += 1
        out["tables"][table] = res
    return out


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--bundles_dir", required=True)
    parser.add_argument("--work_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    with tempfile.TemporaryDirectory() as scratch:
        rows, records = build_records(args.bundles_dir, args.work_dir, scratch)
    recomputed = json.loads(
        json.dumps(fitaer.compute_metric_tables(rows, records), default=str)
    )
    committed = _load(
        os.path.join(_PROJECT_DIR, "experiments", "exp2_trials", "metrics.json")
    )
    result = compare(recomputed, committed)
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(
            {
                "metric_sources": METRIC_SOURCES,
                "comparison": result,
                "metrics": recomputed,
            },
            file,
            indent=1,
        )
        file.write("\n")
    for metric, source in METRIC_SOURCES.items():
        groups = result["tables"]["by_config"].get(metric, {})
        _LOG.info(
            "%-27s %-16s by_config agree %s differ %s",
            metric,
            source,
            groups.get("agree"),
            groups.get("differ"),
        )
    _LOG.info(
        "%d metric values agree with metrics.json, %d differ",
        result["n_agree"],
        result["n_differ"],
    )
    return 0 if result["n_differ"] == 0 else 1


if __name__ == "__main__":
    sys.exit(_main(_parse()))
