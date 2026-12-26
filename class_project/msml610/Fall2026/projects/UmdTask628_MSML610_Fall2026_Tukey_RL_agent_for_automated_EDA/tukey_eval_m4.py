#!/usr/bin/env python

"""
Evaluate Tukey policies on the Milestone 4 suites and on real data.

Split from `tukey_eval.py` (Milestone 3), which provides the matched
budgets, the policy loader and the freeze check. Runs inside the project's
Docker image (normally through `run_job.sh`, so the outputs carry
provenance).

# Usage Example

- Play a policy on M4 validation suites (checkpoint relative to the project
  dir), run a method on them, and combine the outputs:
> tukey_eval_m4.py m4_policy --checkpoint runs/r/src/out/policy_after_D.pt \
    --agent curriculum --suites V_m4_main V_m4_size_10 --out c.json
> tukey_eval_m4.py m4_methods --method pc --suites V_m4_main --out pc.json
> tukey_eval_m4.py m4_report --inputs c.json pc.json --out m4_dev.json

- Choose among the M4 policy arms on the Sachs calibration file (label-free)
  and play the validation graphs of the Sachs data's size:
> tukey_eval_m4.py real_data --mode calibration --project_root . \
    --out real_calibration.json --n_workers 4

- Run the final real-data evaluation and the sim-to-real gap (only inside
  `run_job.sh --confirmatory m4`):
> tukey_eval_m4.py real_data --mode final --freeze_name m4 \
    --out results/m4/real_final.json --n_workers 4

- Log the action and the output file, without running or writing anything:
> tukey_eval_m4.py m4_methods --method pc --suites V_m4_main --out pc.json \
    --dry_run
"""

import argparse
import concurrent.futures
import json
import logging
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

import helpers.hdbg as hdbg
import helpers.hparser as hparser
import tukey_baselines as tbasel
import tukey_env as tenv
import tukey_eval as teval
import tukey_m4 as tm4
import tukey_policy as tpolic
import tukey_real_data as treal
import tukey_scoring as tscore
import tukey_scripted as tscrip
import tukey_sets as tsets

_LOG = logging.getLogger(__name__)


# #############################################################################
# Actions
# #############################################################################


# Score keys summarized per suite and agent in the M4 report.
_M4_KEYS = [
    "score",
    "shd_target",
    "shd_dag",
    "shd_cpdag",
    "skeleton_f1_emitted",
    "orientation_accuracy_definite",
    "orientation_coverage",
    "pred_frac",
    "calls",
    "pag_adj_precision",
    "pag_adj_recall",
    "pag_contradictions",
    "shd_pag",
    "confounded_adjacent",
    "confounded_directed",
    "tested_t1_t2_given_u",
    "t1_t2_adjacent",
]


def _m4_instances(
    suites: List[str], manifest_dir: str, sealed: bool
) -> Iterator[Tuple[str, List[tenv.Instance]]]:
    """
    Sample the instances of M4 suites one suite at a time.

    Every instance is checked against its manifest. Suites are yielded one at
    a time because all 22 suites together hold about 2.5 GB of data.

    :param suites: set names (all `V_m4_*` or, in a confirmatory run, `T_m4_*`)
    :param manifest_dir: directory of the manifests
    :param sealed: allow sealed sets (confirmatory run only)
    :return: suite name and its instances, suite by suite
    """
    for suite in suites:
        items = tsets.load_set(suite, manifest_dir, allow_sealed=sealed)
        instances = [
            tsets.sample_checked(seed, cfg, sha256)
            for seed, cfg, sha256 in items
        ]
        yield suite, instances


def _m4_access(
    suites: List[str],
    inputs: List[str],
    manifest_dir: str,
    b_match_path: str,
    freeze_name: str,
    project_root: str,
) -> Tuple[bool, str]:
    """
    Decide whether M4 suites may be loaded, checking the freeze for sealed ones.

    :param suites: set names
    :param inputs: other inputs (checkpoints), relative to the project dir
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets
    :param freeze_name: freeze record name ("" for development)
    :param project_root: project directory
    :return: whether sealed sets are allowed and the run id
    """
    sealed = [tsets.EVAL_SETS[suite].sealed for suite in suites]
    hdbg.dassert(all(sealed) or not any(sealed), "Mixed sealed and open sets")
    if not any(sealed):
        return False, "development"
    hdbg.dassert_ne(freeze_name, "", "Sealed sets need --freeze_name")
    record, run_id = teval.check_freeze(freeze_name, project_root)
    manifests = [
        os.path.normpath(tsets.manifest_path(manifest_dir, suite))
        for suite in suites
    ]
    hdbg.dassert_is_subset(
        manifests + inputs + [os.path.normpath(b_match_path)],
        record["files"],
        "Every input of the confirmatory evaluation must be frozen",
    )
    return True, run_id


def _m4_policy(
    checkpoint: str,
    agent: str,
    suites: List[str],
    budget_frac: float,
    masked_kinds: List[str],
    manifest_dir: str,
    b_match_path: str,
    freeze_name: str,
    project_root: str,
    out: str,
) -> None:
    """
    Play one saved policy on M4 suites and save its per-graph records.

    :param checkpoint: saved policy, relative to the project dir
    :param agent: label of the policy's arm in the report
    :param suites: set names
    :param budget_frac: fraction of the matched budget
    :param masked_kinds: tools the policy may not call
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets
    :param freeze_name: freeze record name ("" for development)
    :param project_root: project directory
    :param out: output JSON path
    """
    sealed, run_id = _m4_access(
        suites,
        [checkpoint],
        manifest_dir,
        b_match_path,
        freeze_name,
        project_root,
    )
    policy, config = teval.load_policy(os.path.join(project_root, checkpoint))
    b_match = teval.load_b_match(b_match_path)
    output: Dict[str, Any] = {
        "agent": agent,
        "checkpoint": checkpoint,
        "budget_frac": budget_frac,
        "masked_kinds": masked_kinds,
        "run_id": run_id,
        "suites": {},
    }
    for suite, instances in _m4_instances(suites, manifest_dir, sealed):
        output["suites"][suite] = tm4.play_policy(
            policy,
            config,
            instances,
            b_match,
            budget_frac,
            masked_kinds=tuple(masked_kinds),
        )
        _LOG.info("%s on %s: done", agent, suite)
    with open(out, "w") as file:
        json.dump(output, file)
        file.write("\n")


def _m4_method_task(
    task: Tuple[str, Dict[str, Any], tenv.Instance, Optional[int]],
) -> Dict:
    """
    Run one method on one instance in a worker process.

    :param task: method, parameters, instance, tool budget (None: unlimited)
    :return: record
    """
    method, params, inst, budget = task
    return tm4.run_method(method, params, inst, budget=budget)


def _m4_methods(
    method: str,
    params: Dict[str, Any],
    suites: List[str],
    manifest_dir: str,
    b_match_path: str,
    freeze_name: str,
    project_root: str,
    out: str,
    n_workers: int,
    method_budget_frac: Optional[float] = None,
) -> None:
    """
    Run one non-learned method on M4 suites and save its per-graph records.

    :param method: method name (see `tukey_m4.run_method()`)
    :param params: method parameters
    :param suites: set names
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets (checked for frozen runs only)
    :param freeze_name: freeze record name ("" for development)
    :param project_root: project directory
    :param out: output JSON path
    :param n_workers: worker processes
    :param method_budget_frac: a scripted agent's tool budget as a fraction
        of the matched budget; None (every M2-M4 run) leaves it unlimited
    """
    sealed, run_id = _m4_access(
        suites, [], manifest_dir, b_match_path, freeze_name, project_root
    )
    output: Dict[str, Any] = {
        "agent": method,
        "params": params,
        "run_id": run_id,
        "suites": {},
    }
    b_match: Dict[int, float] = {}
    if method_budget_frac is not None:
        output["method_budget_frac"] = method_budget_frac
        b_match = teval.load_b_match(b_match_path)
    for suite, instances in _m4_instances(suites, manifest_dir, sealed):
        tasks = [
            (
                method,
                params,
                inst,
                None
                if method_budget_frac is None
                else int(round(method_budget_frac * b_match[inst.cfg.n_nodes])),
            )
            for inst in instances
        ]
        with concurrent.futures.ProcessPoolExecutor(n_workers) as pool:
            output["suites"][suite] = list(
                pool.map(_m4_method_task, tasks, chunksize=4)
            )
        _LOG.info("%s on %s: done", method, suite)
    with open(out, "w") as file:
        json.dump(output, file)
        file.write("\n")


def _m4_report(
    inputs: List[str],
    manifest_dir: str,
    out: str,
    *,
    freeze_name: str = "",
    project_root: str = "../../..",
    b_match_path: str = "configs/b_match.json",
) -> Dict[str, Any]:
    """
    Combine M4 records and run the analyses of the frozen plan.

    The plan is `configs/m4_plan.json`.

    Agents are named by role: policy arms "m3", "curriculum",
    "no_curriculum", "eqvar_raw" (trained on raw equal-variance data) and
    "eqvar_raw_masked" (the same with `variance` masked); methods by name,
    with "rel_sort_regress" as the relatives reference.

    :param inputs: outputs of `m4_policy` and `m4_methods`
    :param manifest_dir: directory of the manifests (instances for the
        relatives analysis)
    :param out: output JSON path
    :param freeze_name: freeze record name; required when the inputs come
        from the sealed `T_m4_*` suites, whose instances this report reloads
    :param project_root: project directory
    :param b_match_path: matched budgets (checked for frozen runs only)
    :return: report
    """
    results: Dict[str, Dict[str, List[tm4.Records]]] = {}
    prefixes = set()
    for path in inputs:
        with open(path) as file:
            output = json.load(file)
        for suite_name, records in output["suites"].items():
            prefix, suite = suite_name[:5], suite_name[5:]
            prefixes.add(prefix)
            results.setdefault(suite, {}).setdefault(output["agent"], []).append(
                records
            )
    hdbg.dassert_eq(len(prefixes), 1, "Mixed development and test inputs")
    prefix = prefixes.pop()
    if prefix == "T_m4_":
        _m4_access(
            [prefix + "gauss_std"],
            [],
            manifest_dir,
            b_match_path,
            freeze_name,
            project_root,
        )
    report: Dict[str, Any] = {"sets": prefix + "*", "tables": {}}
    for suite, by_agent in sorted(results.items()):
        report["tables"][suite] = {
            agent: tm4.suite_summary(runs, _M4_KEYS)
            for agent, runs in sorted(by_agent.items())
        }
    # Curriculum vs none, every suite where both ran.
    comparisons = {}
    for suite, by_agent in results.items():
        if "curriculum" in by_agent and "no_curriculum" in by_agent:
            tm4.dassert_same_graphs(
                by_agent["curriculum"], by_agent["no_curriculum"]
            )
            comparisons[suite] = {}
            for key in ("score", "shd_target", "confounded_adjacent"):
                a = tm4.graph_means(by_agent["curriculum"], key)
                b = tm4.graph_means(by_agent["no_curriculum"], key)
                if np.isfinite(a).any() and np.isfinite(b).any():
                    comparisons[suite][key] = tm4.paired_difference(a, b)
    report["curriculum_vs_none"] = comparisons
    # Transfer: each suite's mean score minus the main-suite mean.
    report["transfer"] = tm4.transfer_drops(report["tables"])
    # Variance shortcut.
    needed = ("eqvar_raw", "eqvar_rescaled")
    have = all(
        {"eqvar_raw", "no_curriculum"} <= set(results.get(suite, {}))
        for suite in needed
    )
    if have and "eqvar_raw_masked" in results["eqvar_raw"]:
        report["variance_shortcut"] = tm4.variance_shortcut(
            {suite: results[suite]["eqvar_raw"] for suite in needed},
            {suite: results[suite]["no_curriculum"] for suite in needed},
            results["eqvar_raw"]["eqvar_raw_masked"],
        )
    # Relatives shortcut on Gaussian standardized graphs.
    gauss = results.get("gauss_std", {})
    if "rel_sort_regress" in gauss:
        _, instances = next(
            _m4_instances(
                [prefix + "gauss_std"], manifest_dir, prefix == "T_m4_"
            )
        )
        report["relatives"] = {
            agent: tm4.relatives_agreement(
                runs, gauss["rel_sort_regress"][0], instances
            )
            for agent, runs in gauss.items()
            if agent in ("m3", "curriculum", "no_curriculum")
        }
    # Tool patterns and prediction vs structure on the main suite.
    main = results.get("main", {})
    report["tool_patterns"] = {
        agent: tm4.tool_patterns(runs)
        for agent, runs in main.items()
        if agent in ("m3", "curriculum", "no_curriculum")
    }
    report["right_answer_wrong_graph"] = {
        agent: tm4.right_answer_wrong_graph(runs) for agent, runs in main.items()
    }
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    return report


def _reversible_orientation(
    inputs: List[str], suite: str, manifest_dir: str, out: str
) -> Dict[str, Any]:
    """
    Report each agent's orientation accuracy on unidentifiable edges.

    An exploratory analysis, not pre-registered: it runs on development data
    only (validation suites; sealed suites are refused).

    :param inputs: outputs of `m4_policy` and `m4_methods`
    :param suite: validation suite, e.g. `V_m4_gauss_std`
    :param manifest_dir: directory of the manifests
    :param out: output JSON path
    :return: per agent, `tukey_m4.reversible_orientation()`
    """
    hdbg.dassert(
        not tsets.EVAL_SETS[suite].sealed,
        "Exploratory analysis on validation suites only, not '%s'",
        suite,
    )
    by_agent: Dict[str, List[tm4.Records]] = {}
    for path in inputs:
        with open(path) as file:
            output = json.load(file)
        if suite in output["suites"]:
            by_agent.setdefault(output["agent"], []).append(
                output["suites"][suite]
            )
    _, instances = next(_m4_instances([suite], manifest_dir, False))
    report = {
        "suite": suite,
        "agents": {
            agent: tm4.reversible_orientation(runs, instances)
            for agent, runs in sorted(by_agent.items())
        },
    }
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    return report


def _tool_shares(inputs: List[str], out: str) -> Dict[str, Any]:
    """
    Report each agent's tool calls by tool, over every suite of its outputs.

    :param inputs: outputs of `m4_policy` and `m4_methods`
    :param out: output JSON path
    :return: per agent, `tukey_m4.tool_shares()`
    """
    by_agent: Dict[str, List[tm4.Records]] = {}
    for path in inputs:
        with open(path) as file:
            output = json.load(file)
        for records in output["suites"].values():
            by_agent.setdefault(output["agent"], []).append(records)
    report = {
        agent: tm4.tool_shares(runs) for agent, runs in sorted(by_agent.items())
    }
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    return report


# Methods run on the real data, with their parameters.
_REAL_METHODS = {
    "proto_scripted": {},
    "scripted_plus": {"ad_threshold": 0.576},
    "pc": {"alpha": 0.05},
    "ges": {},
    "direct_lingam": {},
    "rel_sort_regress": {"alpha": 0.05},
}


def _real_method_graph(
    method: str, params: Dict[str, Any], x_train: np.ndarray
) -> Tuple[np.ndarray, Optional[np.ndarray], int, Optional[np.ndarray]]:
    """
    Run a non-learned method on real training rows.

    :param method: key of `_REAL_METHODS`
    :param params: parameters
    :param x_train: training rows
    :return: output adjacency (a PDAG for PC and GES), a DAG for the
        likelihood (None when a PDAG has no DAG extension), the calls, and
        the pairs marked bidirected (None for a DAG output)
    """
    if method in ("proto_scripted", "scripted_plus"):
        agent: Any = (
            tscrip.ScriptedPlus(**params)
            if method == "scripted_plus"
            else tscrip.ScriptedExpert(**params)
        )
        B, calls = tm4.play_on_data(agent, x_train, teval.UNLIMITED_BUDGET)
        return B, B, calls, None
    output = tbasel.run_baseline(method, x_train, params=params)
    dag: Optional[np.ndarray] = output.adjacency
    if output.kind == "pdag":
        extension, extendable = tscore.dag_extension(output.adjacency)
        dag = extension if extendable else None
    return output.adjacency, dag, output.n_ci_tests, output.bidirected


def _real_agents(
    plan: Dict[str, Any], project_root: str
) -> Dict[str, List[Tuple[tpolic.TukeyPolicy, Dict[str, Any]]]]:
    """
    Load the policy arms of the M4 plan that play on real data.

    :param plan: `configs/m4_plan.json`
    :param project_root: project directory
    :return: loaded policies per arm
    """
    agents = {}
    for arm in ("m3", "curriculum", "no_curriculum"):
        agents[arm] = [
            teval.load_policy(os.path.join(project_root, path))
            for path in plan["arms"][arm]["checkpoints"]
        ]
    return agents


def _real_split(
    x_train: np.ndarray,
    x_test: np.ndarray,
    agents: Dict[str, List[Tuple[tpolic.TukeyPolicy, Dict[str, Any]]]],
) -> Dict[str, Tuple[np.ndarray, Optional[float], int, Optional[np.ndarray]]]:
    """
    Run every method and policy on one train/test split of one dataset.

    Each policy gets the prototype rule's number of calls on the same rows (the
    matched budget, which needs no labels).

    :param x_train: training rows
    :param x_test: held-out rows
    :param agents: policies per arm
    :return: per agent: output graph, held-out gain (None when a PDAG has no
        DAG extension), calls and the pairs marked bidirected (None for a DAG)
    """
    results: Dict[
        str, Tuple[np.ndarray, Optional[float], int, Optional[np.ndarray]]
    ] = {}
    for method, params in _REAL_METHODS.items():
        A, dag, n_calls, bidirected = _real_method_graph(method, params, x_train)
        gain = None if dag is None else tm4.heldout_gain(dag, x_train, x_test)
        results[method] = (A, gain, n_calls, bidirected)
    # The matched budget: the prototype rule's calls on these rows.
    budget = int(results["proto_scripted"][2])
    for arm, policies in agents.items():
        for k, (policy, _) in enumerate(policies):
            agent = tpolic.PolicyAgent(policy, greedy=True)
            B, n_calls = tm4.play_on_data(
                agent, x_train, budget, toolset=policy.toolset
            )
            gain = tm4.heldout_gain(B, x_train, x_test)
            results[f"{arm}_s{k}"] = (B, gain, n_calls, None)
    return results


def _real_dataset(
    x: np.ndarray,
    agents: Dict[str, List[Tuple[tpolic.TukeyPolicy, Dict[str, Any]]]],
    n_splits: int,
) -> Dict[str, Any]:
    """
    Run every agent on random splits of one dataset (label-free metrics).

    :param x: preprocessed data
    :param agents: policies per arm
    :param n_splits: random train/test splits
    :return: per agent: graph of split 0 (adjacency and the edges with their
        marks), held-out gains and stability
    """
    graphs: Dict[str, List[np.ndarray]] = {}
    marks0: Dict[str, List[List[Any]]] = {}
    gains: Dict[str, List[float]] = {}
    calls: Dict[str, List[float]] = {}
    for split in range(n_splits):
        x_train, x_test = treal.split_rows(x, split)
        results = _real_split(x_train, x_test, agents)
        for name, (A, gain, n_calls, bidirected) in results.items():
            graphs.setdefault(name, []).append(A)
            if split == 0:
                marks0[name] = tscore.edge_marks(A, bidirected)
            calls.setdefault(name, []).append(n_calls)
            if gain is not None:
                gains.setdefault(name, []).append(gain)
    report = {}
    for name, splits in graphs.items():
        report[name] = {
            "graph_split0": splits[0].tolist(),
            "edge_marks_split0": marks0[name],
            "gain_mean": float(np.mean(gains[name])) if name in gains else None,
            "gain_sd": float(np.std(gains[name])) if name in gains else None,
            "calls_mean": float(np.mean(calls[name])),
            "stability": tm4.split_stability(splits),
        }
    return report


# Simulated graphs of the Sachs data's size, by real-data mode.
_SIM_MATCHED = {"calibration": "V_sachs_matched", "final": "T_sachs_matched"}

# Measures compared between the simulated graphs and the Sachs data.
_GAP_MEASURES = ("skeleton_f1", "orientation_accuracy", "shd")

# Policies of a process playing simulated graphs (set by `_init_sim_worker()`).
_SIM_AGENTS: Dict[str, List[Tuple[tpolic.TukeyPolicy, Dict[str, Any]]]] = {}


def _init_sim_worker(plan: Dict[str, Any], project_root: str) -> None:
    """
    Load the plan's policies once in a process that plays simulated graphs.

    :param plan: `configs/m4_plan.json`
    :param project_root: project directory
    """
    torch.set_num_threads(1)
    _SIM_AGENTS.clear()
    _SIM_AGENTS.update(_real_agents(plan, project_root))


def _sim_graph_task(
    item: Tuple[int, tenv.GraphConfig, str],
) -> Dict[str, Dict[str, Optional[float]]]:
    """
    Play every agent on one simulated graph as on real data.

    :param item: seed, settings and hash of a manifest instance
    :return: per agent: agreement with the true DAG, held-out gain and calls
    """
    inst = tsets.sample_checked(*item)
    x_train, x_test = inst.d_train.to_numpy(), inst.d_test.to_numpy()
    results = _real_split(x_train, x_test, _SIM_AGENTS)
    record = {
        name: {
            **tm4.reference_agreement(A, inst.truth.B),
            "gain": gain,
            "calls": float(n_calls),
        }
        for name, (A, gain, n_calls, _) in results.items()
    }
    return record


def _sim_matched(
    set_name: str,
    manifest_dir: str,
    plan: Dict[str, Any],
    project_root: str,
    *,
    allow_sealed: bool,
    n_graphs: int,
    n_workers: int,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, List[Optional[float]]]]]:
    """
    Play every agent on simulated graphs of the Sachs data's size.

    The simulated side of the sim-to-real gap (the plan's addendum): each
    graph's training rows go through the real-data pipeline unchanged (same
    methods, the prototype rule's calls as the budget), and the output is
    compared with the true DAG by the measures used against the Sachs
    references.

    :param set_name: `V_sachs_matched` or `T_sachs_matched`
    :param manifest_dir: directory of the manifests
    :param plan: `configs/m4_plan.json`
    :param project_root: project directory
    :param allow_sealed: True only in the frozen final evaluation
    :param n_graphs: first graphs of the set only (0: all)
    :param n_workers: worker processes (1: this process)
    :return: per agent the mean of each measure over the graphs (None when
        no graph defines it), and the per-graph values
    """
    items = tsets.load_set(set_name, manifest_dir, allow_sealed=allow_sealed)
    if n_graphs:
        items = items[:n_graphs]
    if n_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(
            n_workers,
            initializer=_init_sim_worker,
            initargs=(plan, project_root),
        ) as pool:
            records = list(pool.map(_sim_graph_task, items))
    else:
        _init_sim_worker(plan, project_root)
        records = [_sim_graph_task(item) for item in items]
    values: Dict[str, Dict[str, List[Optional[float]]]] = {}
    summary: Dict[str, Any] = {
        "set": set_name,
        "n_graphs": len(items),
        "agents": {},
    }
    for name, first in records[0].items():
        values[name] = {
            key: [record[name][key] for record in records] for key in first
        }
        means = {}
        for key, per_graph in values[name].items():
            present = [value for value in per_graph if value is not None]
            means[key] = float(np.mean(present)) if present else None
        summary["agents"][name] = means
    return summary, values


def _sim_to_real_gap(
    values: Dict[str, Dict[str, List[Optional[float]]]], sachs: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compare each agent's agreement on Sachs with its simulated graphs.

    :param values: per-graph values of `_sim_matched()`
    :param sachs: final Sachs report, with the agreement per reference
    :return: per agent, reference and measure: the simulated mean, the Sachs
        value, the difference (Sachs minus simulated) and the share of
        simulated graphs at or below the Sachs value
    """
    gap: Dict[str, Any] = {}
    for name, per_measure in values.items():
        gap[name] = {}
        for source, agreement in sachs[name]["agreement"].items():
            measures = {}
            for key in _GAP_MEASURES:
                present = np.array(
                    [value for value in per_measure[key] if value is not None]
                )
                if agreement[key] is None or present.size == 0:
                    continue
                sim_mean = float(present.mean())
                measures[key] = {
                    "sim_mean": sim_mean,
                    "sachs": agreement[key],
                    "difference": agreement[key] - sim_mean,
                    "share_sim_at_or_below": float(
                        np.mean(present <= agreement[key])
                    ),
                }
            gap[name][source] = measures
    return gap


def _real_data(
    mode: str,
    plan_path: str,
    freeze_name: str,
    project_root: str,
    out: str,
    n_splits: int,
    *,
    manifest_dir: str = "configs/sets",
    calibration_path: str = "results/m4/real_calibration.json",
    n_graphs: int = 0,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """
    Evaluate on real data: label-free calibration or the final evaluation.

    - "calibration" (development): only the Sachs calibration file
      (`cd3cd28_icam2.csv`); label-free metrics; the policy arm with the
      highest mean held-out gain is the calibrated choice; the validation
      graphs of the Sachs data's size are played the same way
    - "final" (only in a frozen M4 run): the Sachs evaluation file
      (`cd3cd28.csv`) against both references, diabetes with its domain
      constraints, the sealed graphs of the Sachs data's size and the
      sim-to-real gap; references are loaded here and nowhere else

    :param mode: "calibration" or "final"
    :param plan_path: M4 plan with the policy checkpoints
    :param freeze_name: freeze record name (final mode)
    :param project_root: project directory
    :param out: output JSON path
    :param n_splits: random splits for the label-free metrics
    :param manifest_dir: directory of the manifests
    :param calibration_path: calibration output naming the calibrated arm
        (final mode, frozen)
    :param n_graphs: simulated graphs played (0: all)
    :param n_workers: processes playing the simulated graphs
    :return: report
    """
    hdbg.dassert_in(mode, ("calibration", "final"), "Unknown real-data mode")
    with open(plan_path) as file:
        plan = json.load(file)
    report: Dict[str, Any] = {"mode": mode, "n_splits": n_splits}
    if mode == "final":
        checkpoints = [
            path
            for arm in ("m3", "curriculum", "no_curriculum")
            for path in plan["arms"][arm]["checkpoints"]
        ]
        record, run_id = teval.check_freeze(freeze_name, project_root)
        frozen = checkpoints + [
            os.path.normpath(plan_path),
            os.path.normpath(
                tsets.manifest_path(manifest_dir, _SIM_MATCHED[mode])
            ),
            os.path.normpath(calibration_path),
        ]
        hdbg.dassert_is_subset(
            frozen,
            record["files"],
            "Every input of the final evaluation must be frozen",
        )
        report["run_id"] = run_id
        with open(calibration_path) as file:
            report["calibrated_choice"] = json.load(file)["calibrated_choice"]
    # The simulated graphs come first: their worker processes start before
    # this process runs any policy.
    sim_summary, sim_values = _sim_matched(
        _SIM_MATCHED[mode],
        manifest_dir,
        plan,
        project_root,
        allow_sealed=mode == "final",
        n_graphs=n_graphs,
        n_workers=n_workers,
    )
    report["sim_matched"] = sim_summary
    agents = _real_agents(plan, project_root)
    if mode == "calibration":
        values = treal.load_sachs("cd3cd28_icam2").to_numpy()
        x, at_limit = treal.preprocess_sachs(values)
        report["sachs_calibration"] = _real_dataset(x, agents, n_splits)
        report["sachs_calibration"]["share_at_detector_limit"] = at_limit
        arm_gain = {
            arm: float(
                np.mean(
                    [
                        report["sachs_calibration"][f"{arm}_s{k}"]["gain_mean"]
                        for k in range(len(policies))
                    ]
                )
            )
            for arm, policies in agents.items()
        }
        report["arm_gain"] = arm_gain
        report["calibrated_choice"] = max(arm_gain, key=arm_gain.get)
    else:
        values = treal.load_sachs("cd3cd28").to_numpy()
        x, at_limit = treal.preprocess_sachs(values)
        sachs = _real_dataset(x, agents, n_splits)
        references = {
            source: treal.load_sachs_reference(source, allow=True)
            for source in ("bnlearn", "zenodo")
        }
        for name, entry in sachs.items():
            A = np.array(entry["graph_split0"])
            entry["agreement"] = {
                source: tm4.reference_agreement(A, B_ref)
                for source, B_ref in references.items()
            }
        report["sim_to_real"] = _sim_to_real_gap(sim_values, sachs)
        empty = np.zeros_like(references["bnlearn"])
        sachs["empty"] = {
            "agreement": {
                source: tm4.reference_agreement(empty, B_ref)
                for source, B_ref in references.items()
            }
        }
        sachs["share_at_detector_limit"] = at_limit
        report["sachs"] = sachs
        diabetes = treal.load_diabetes_data().to_numpy()
        report["diabetes"] = _real_dataset(diabetes, agents, n_splits)
        for name, entry in report["diabetes"].items():
            entry["violations"] = treal.diabetes_violations(
                np.array(entry["graph_split0"])
            )
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    return report


# #############################################################################
# CLI
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    parser.add_argument(
        "action",
        choices=[
            "m4_policy",
            "m4_methods",
            "m4_report",
            "real_data",
            "reversible_orientation",
            "tool_shares",
        ],
        help="What to do",
    )
    parser.add_argument(
        "--checkpoint", action="store", default="", help="Saved policy"
    )
    parser.add_argument(
        "--n_workers", action="store", type=int, default=8, help="Processes"
    )
    parser.add_argument(
        "--method", action="store", default="", help="Benchmark method"
    )
    parser.add_argument(
        "--set_name", action="store", default="V_main", help="Evaluation set"
    )
    parser.add_argument(
        "--budget_frac",
        action="store",
        type=float,
        default=1.0,
        help="Fraction of the matched budget",
    )
    parser.add_argument(
        "--method_budget_frac",
        action="store",
        type=float,
        default=None,
        help="`m4_methods`: cap a scripted agent at this fraction of the "
        "matched budget (default: unlimited)",
    )
    parser.add_argument(
        "--b_match_path",
        action="store",
        default="configs/b_match.json",
        help="Matched budgets",
    )
    parser.add_argument(
        "--manifest_dir",
        action="store",
        default="configs/sets",
        help="Directory of the set manifests",
    )
    parser.add_argument(
        "--freeze_name", action="store", default="", help="Freeze record name"
    )
    parser.add_argument(
        "--agent", action="store", default="", help="Arm label (M4)"
    )
    parser.add_argument(
        "--suites", action="store", nargs="*", default=[], help="M4 set names"
    )
    parser.add_argument(
        "--masked_kinds",
        action="store",
        nargs="*",
        default=[],
        help="Tools a policy may not call (M4)",
    )
    parser.add_argument(
        "--params", action="store", default="{}", help="Method params (JSON)"
    )
    parser.add_argument(
        "--inputs", action="store", nargs="*", default=[], help="M4 outputs"
    )
    parser.add_argument(
        "--mode", action="store", default="", help="calibration or final"
    )
    parser.add_argument(
        "--plan", action="store", default="configs/m4_plan.json", help="M4 plan"
    )
    parser.add_argument(
        "--n_splits", action="store", type=int, default=20, help="Data splits"
    )
    parser.add_argument(
        "--calibration",
        action="store",
        default="results/m4/real_calibration.json",
        help="Real-data calibration output (final mode)",
    )
    parser.add_argument(
        "--n_graphs",
        action="store",
        type=int,
        default=0,
        help="`real_data`: simulated graphs of the Sachs data's size to play "
        "(0: all)",
    )
    parser.add_argument(
        "--project_root",
        action="store",
        default="../../..",
        help="Project dir seen from a run's source snapshot",
    )
    parser.add_argument(
        "--out", action="store", default="", help="Output JSON path"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Log the action and the output path without running or writing",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    if args.dry_run:
        _LOG.warning(
            "[DRY_RUN] Would run '%s' and write '%s'", args.action, args.out
        )
        return
    if args.action == "tool_shares":
        hdbg.dassert_ne(args.out, "", "Pass --out")
        _tool_shares(args.inputs, args.out)
    elif args.action == "reversible_orientation":
        hdbg.dassert_ne(args.out, "", "Pass --out")
        _reversible_orientation(
            args.inputs, args.set_name, args.manifest_dir, args.out
        )
    elif args.action == "m4_policy":
        hdbg.dassert_ne(args.out, "", "Pass --out")
        _m4_policy(
            args.checkpoint,
            args.agent,
            args.suites,
            args.budget_frac,
            args.masked_kinds,
            args.manifest_dir,
            args.b_match_path,
            args.freeze_name,
            args.project_root,
            args.out,
        )
    elif args.action == "m4_methods":
        hdbg.dassert_ne(args.out, "", "Pass --out")
        _m4_methods(
            args.method,
            json.loads(args.params),
            args.suites,
            args.manifest_dir,
            args.b_match_path,
            args.freeze_name,
            args.project_root,
            args.out,
            args.n_workers,
            args.method_budget_frac,
        )
    elif args.action == "m4_report":
        hdbg.dassert_ne(args.out, "", "Pass --out")
        _m4_report(
            args.inputs,
            args.manifest_dir,
            args.out,
            freeze_name=args.freeze_name,
            project_root=args.project_root,
            b_match_path=args.b_match_path,
        )
    elif args.action == "real_data":
        hdbg.dassert_ne(args.out, "", "Pass --out")
        _real_data(
            args.mode,
            args.plan,
            args.freeze_name,
            args.project_root,
            args.out,
            args.n_splits,
            manifest_dir=args.manifest_dir,
            calibration_path=args.calibration,
            n_graphs=args.n_graphs,
            n_workers=args.n_workers,
        )
    else:
        raise ValueError(f"Unknown action '{args.action}'")


if __name__ == "__main__":
    _main(_parse())
