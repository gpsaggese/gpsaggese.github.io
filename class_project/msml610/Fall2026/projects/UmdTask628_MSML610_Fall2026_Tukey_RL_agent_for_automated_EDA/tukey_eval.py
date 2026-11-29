#!/usr/bin/env python

"""
Evaluate Tukey policies (Milestone 3): matched budgets, development criteria,
the confirmatory comparison and training diagnostics.

Runs inside the project's Docker image (normally through `run_job.sh`, so the
outputs carry provenance). The Milestone 1-2 manifests and results come from
`tukey_results.py`. With `--dry_run` an action logs what it would run and
write and returns before reading or writing anything; only the script's own
log file (`tukey_eval.py.log`) is written.

`G7` and `G8` in the names below are two development checks. `G7`: a smoke run
shows a learning signal, and a run with a null reward does not. `G8`: a trained
policy's graph depends on the data it is given.

# Usage Example

- Measure the matched budget B_match(d) on the validation size sets, after
  writing their manifests (`tukey_results.py write_manifests --names V_size_4
  ... V_size_15`):
> tukey_eval.py b_match --manifest_dir configs/sets --out configs/b_match.json

- Collect the validation learning curves of training runs by arm, and
  compare the shaped and unshaped tool-gradient estimators at fixed policies:
> tukey_eval.py m3_curves --run_dirs ../../m3_main_s0/src/out \
    ../../m3_lam1_s0/src/out --out curves.json
> tukey_eval.py grad_variance --checkpoints out/policy_after_B.pt \
    out/policy_after_C.pt --n_reps 50 --out grad_variance.json

- Run a non-learned method on every graph of a validation set:
> tukey_eval.py method_on_set --method proto_scripted --set_name V_main \
    --out results/m3/proto_v_main.json

- Evaluate a saved policy on a validation set at half the matched budget:
> tukey_eval.py policy_on_set --checkpoint out/policy_after_D.pt \
    --set_name V_main --budget_frac 0.5 --out budget_0.5.json

- Apply the M3 development criterion to five seeds against a reference:
> tukey_eval.py m3_dev --run_dirs s0/out s1/out s2/out s3/out s4/out \
    --reference results/m3/proto_v_main.json --out results/m3/dev_main.json

- Run the single confirmatory evaluation of a frozen pipeline (only inside
  `run_job.sh --confirmatory m3`):
> tukey_eval.py confirmatory --freeze_name m3 --out results/m3/confirmatory.json

- Rehearse the same pipeline on the validation twins of the sealed sets:
> tukey_eval.py confirmatory --freeze_name m3 --validation_twins \
    --out rehearsal.json

- Write the half-precision copy of a policy that the notebooks load, and
  compare it with the original on 100 validation graphs. The copy is not
  committed: upload it to the team's Drive folder and update
  `DEMO_CHECKPOINT_URL` and `DEMO_CHECKPOINT_SHA256` in `tukey_policy.py`
  (remove a downloaded copy first: the command does not overwrite):
> tukey_eval.py demo_checkpoint --checkpoint out/policy_after_D.pt \
    --out checkpoints/m3_main_s0_fp16.pt

- Check that a trained policy's graph depends on the data (gate G8):
> tukey_eval.py data_dependence --checkpoint out/policy_after_C.pt --out g8.json

- Break a BC policy's agreement with its teacher down by decision type:
> tukey_eval.py bc_diagnostics --checkpoint out/policy_after_A.pt --out d.json

- Apply the learning-signal criteria of gate G7 to a training run:
> tukey_eval.py g7_report --bc_run_dir bc --rl_run_dir rl --null_run_dir null \
    --out g7.json

- Log what an action would write, without reading or writing anything:
> tukey_eval.py b_match --out configs/b_match.json --dry_run
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shlex
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import helpers.hdbg as hdbg
import helpers.hparser as hparser
import tukey_benchmark as tbench
import tukey_env as tenv
import tukey_features as tfeat
import tukey_policy as tpolic
import tukey_results as tresul
import tukey_rl as trl
import tukey_rollout as troll
import tukey_scoring as tscore
import tukey_scripted as tscrip
import tukey_sets as tsets
import tukey_tools as ttools
import tukey_train as ttrain

_LOG = logging.getLogger(__name__)

# Budget large enough never to bind (all tool calls on 15 nodes).
_UNLIMITED_BUDGET = 1_000_000


# #############################################################################
# Actions
# #############################################################################


def _measure_b_match(manifest_dir: str, out: str) -> Dict[str, Any]:
    """
    Count the scripted expert's calls on the validation size sets.

    B_match(d) is the median number of calls the unbudgeted prototype rule
    makes on validation graphs with d nodes.

    :param manifest_dir: directory of the manifests
    :param out: output JSON path
    :return: statistics per d
    """
    expert = tscrip.ScriptedExpert()
    stats: Dict[str, Any] = {}
    for name in sorted(tsets.EVAL_SETS):
        if not name.startswith("V_size_"):
            continue
        calls = []
        shd = []
        for seed, cfg, sha256 in tsets.load_set(name, manifest_dir):
            tsets.sample_checked(seed, cfg, sha256)
            env = tenv.TukeyEnv(cfg, budget=_UNLIMITED_BUDGET)
            scores, history = tscrip.run_episode(env, expert, seed=seed)
            calls.append(len(history))
            shd.append(scores["shd_target"])
        n_nodes = int(name.split("_")[-1])
        stats[str(n_nodes)] = {
            "set": name,
            "n_graphs": len(calls),
            "b_match": float(np.median(calls)),
            "calls_q25": float(np.percentile(calls, 25)),
            "calls_q75": float(np.percentile(calls, 75)),
            "calls_max": int(np.max(calls)),
            "expert_shd_target_mean": float(np.mean(shd)),
        }
        _LOG.info("d=%s: %s", n_nodes, stats[str(n_nodes)])
    with open(out, "w") as file:
        json.dump(stats, file, indent=1)
        file.write("\n")
    return stats


def _play_and_decode(
    policy: tpolic.TukeyPolicy, x_train: np.ndarray, budget: int
) -> np.ndarray:
    """
    Play the greedy policy on training rows and decode its greedy graph.

    :param policy: policy
    :param x_train: training rows
    :param budget: tool budget
    :return: emitted DAG adjacency
    """
    agent = tpolic.PolicyAgent(policy, greedy=True)
    evidence = ttools.Evidence(
        ttools.ToolCache(x_train), budget=budget, toolset=policy.toolset
    )
    while evidence.budget_left > 0:
        action = agent.next_action(evidence)
        if action.kind == ttools.STOP:
            break
        evidence.record(action)
    B, _ = tscore.edges_to_adjacency(
        agent.emit_graph(evidence), x_train.shape[1]
    )
    return B


def _method_on_set(
    method: str, set_name: str, manifest_dir: str, out: str, n_workers: int
) -> Dict[str, Any]:
    """
    Run one non-learned method on every graph of an unsealed set.

    :param method: `tukey_benchmark` method name, run with default parameters
    :param set_name: evaluation set (refuses sealed sets)
    :param manifest_dir: directory of the manifests
    :param out: output JSON path
    :param n_workers: worker processes
    :return: per-graph scores in set order
    """
    params = tbench.FIXED.get(method, {})
    # The workers check every instance against the manifest.
    tasks = tbench.make_tasks(set_name, method, params, manifest_dir)
    results = tbench.run_tasks(tasks, n_workers=n_workers)
    report = {
        "method": method,
        "set": set_name,
        "seeds": [r["seed"] for r in results],
        "score": [r["score"] for r in results],
        "shd_target": [int(r["shd_target"]) for r in results],
        "calls": [r["calls"] for r in results],
    }
    with open(out, "w") as file:
        json.dump(report, file)
        file.write("\n")
    _LOG.info(
        "%s on %s: score %.4f, shd_target %.3f",
        method,
        set_name,
        np.mean(report["score"]),
        np.mean(report["shd_target"]),
    )
    return report


def _load_policy(checkpoint: str) -> Tuple[tpolic.TukeyPolicy, Dict[str, Any]]:
    """
    Load a saved policy and check its feature schema.

    :param checkpoint: file written by `tukey_train.py`
    :return: policy in evaluation mode and its training configuration
    """
    policy, config = tpolic.load_checkpoint(checkpoint)
    return policy, config


def _load_b_match(b_match_path: str) -> Dict[int, float]:
    """
    Load the matched budget of each number of variables.

    :param b_match_path: file written by the `b_match` action
    :return: B_match(d) per d
    """
    with open(b_match_path) as file:
        b_match = {int(d): v["b_match"] for d, v in json.load(file).items()}
    return b_match


def _evaluate_policy(
    policy: tpolic.TukeyPolicy,
    config: Dict[str, Any],
    items: List[Tuple[int, tenv.GraphConfig, str]],
    b_match: Dict[int, float],
    budget_frac: float,
) -> Dict[str, Any]:
    """
    Play a policy greedily on set instances and score its greedy graphs.

    The tool budget of a graph with d variables is `budget_frac * B_match(d)`;
    the policy may stop earlier. A policy trained with random tools is
    evaluated with random tools.

    :param policy: policy in evaluation mode
    :param config: the policy's training configuration
    :param items: `(seed, settings, sha256)` per instance, from `load_set`
    :param b_match: matched budget per number of variables
    :param budget_frac: fraction of the matched budget
    :return: per-graph results and tool-call counts by type
    """
    tasks = []
    for seed, cfg, _ in items:
        budget = int(round(budget_frac * b_match[cfg.n_nodes]))
        tasks.append(troll.Task(cfg, seed, budget))
    random_tools = bool(config.get("random_tools", False))
    episodes = troll.run_policy_episodes(
        policy,
        tasks,
        greedy=True,
        generator=torch.Generator().manual_seed(0),
        random_tools=random_tools,
        keep_states=False,
    )
    tool_counts: Dict[str, int] = {}
    groups = troll.group_by_nodes(episodes, lambda e: e.task.cfg.n_nodes)
    by_position: Dict[int, Dict[str, Any]] = {}
    for n_nodes, positions in groups.items():
        actions, _ = policy.candidates(n_nodes)
        batch = tpolic.stack_observations(
            [episodes[k].final_obs for k in positions], dtype=policy.dtype
        )
        with torch.no_grad():
            u, logits = policy.decoder_params_batch(batch)
        for row, k in enumerate(positions):
            B = tpolic.greedy_graph(u[row], logits[row])
            edges = [(int(i), int(j)) for i, j in np.argwhere(B == 1)]
            by_position[k] = episodes[k].env.submit_graph(edges)
            for decision in episodes[k].decisions:
                kind = actions[decision.action_index].kind
                tool_counts[kind] = tool_counts.get(kind, 0) + 1
    results = [by_position[k] for k in range(len(episodes))]
    report = {
        "budget_frac": budget_frac,
        "random_tools": random_tools,
        "seeds": [task.seed for task in tasks],
        "budgets": [task.budget for task in tasks],
        "score": [r["score"] for r in results],
        "shd_target": [int(r["shd_target"]) for r in results],
        "calls": [int(r["calls_used"]) for r in results],
        "tool_counts": tool_counts,
    }
    return report


def _policy_on_set(
    checkpoint: str,
    set_name: str,
    manifest_dir: str,
    b_match_path: str,
    budget_frac: float,
    out: str,
) -> Dict[str, Any]:
    """
    Evaluate a saved policy greedily on every graph of an unsealed set.

    :param checkpoint: saved policy
    :param set_name: evaluation set (refuses sealed sets)
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets
    :param budget_frac: fraction of the matched budget
    :param out: output JSON path
    :return: per-graph results and tool-call counts by type
    """
    policy, config = _load_policy(checkpoint)
    items = tsets.load_set(set_name, manifest_dir)
    for seed, cfg, sha256 in items:
        tsets.sample_checked(seed, cfg, sha256)
    report: Dict[str, Any] = {"checkpoint": checkpoint, "set": set_name}
    report.update(
        _evaluate_policy(
            policy, config, items, _load_b_match(b_match_path), budget_frac
        )
    )
    with open(out, "w") as file:
        json.dump(report, file)
        file.write("\n")
    _LOG.info(
        "Policy on %s at %.2f x B_match: score %.4f, shd_target %.3f",
        set_name,
        budget_frac,
        np.mean(report["score"]),
        np.mean(report["shd_target"]),
    )
    return report


def _seed_graph_bootstrap(
    diff: np.ndarray, *, n_boot: int = 10_000, seed: int = 0
) -> Tuple[float, float]:
    """
    Bootstrap the mean of a seeds-by-graphs matrix, resampling seeds then graphs.

    :param diff: per-seed, per-graph differences
    :param n_boot: resamples
    :param seed: random seed
    :return: 95% interval of the mean
    """
    rng = np.random.default_rng(seed)
    n_seeds, n_graphs = diff.shape
    means = np.empty(n_boot)
    for b in range(n_boot):
        seeds = rng.integers(n_seeds, size=n_seeds)
        graphs = rng.integers(n_graphs, size=n_graphs)
        means[b] = diff[np.ix_(seeds, graphs)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _criterion(
    scores: List[List[float]],
    shds: List[List[float]],
    calls: List[List[float]],
    reference: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare a policy's seeds with a reference graph by graph.

    The criterion is met when the seed-averaged paired difference favours the
    policy on both the combined score and `shd_target` (95% interval from a
    bootstrap over seeds then graphs) and at least 4 seeds favour it on both.
    The rule was written for 5 seeds: with fewer than 4 seeds it cannot be
    met, whatever the seeds show.

    The Wilcoxon p-values are computed on the per-graph differences averaged
    over the seeds: they hold the trained policies fixed, and they test the
    sign and rank of the differences, not their mean.

    :param scores: per-seed, per-graph combined scores of the policy
    :param shds: per-seed, per-graph `shd_target` of the policy
    :param calls: per-seed, per-graph tool calls of the policy
    :param reference: `method` and per-graph `score`, `shd_target` and `calls`
        of the reference on the same graphs in the same order (a longer
        reference is truncated to the policy's graphs); either one list per
        metric, shared by every seed, or one list per seed, paired with the
        policy's seeds in order, so a resampled seed keeps its pair
    :return: report
    """
    n_graphs = len(scores[0])
    ref_score = np.array(reference["score"], dtype=float)[..., :n_graphs]
    ref_shd = np.array(reference["shd_target"], dtype=float)[..., :n_graphs]
    ref_calls = np.array(reference["calls"], dtype=float)[..., :n_graphs]
    if ref_score.ndim == 2:
        hdbg.dassert_eq(
            ref_score.shape[0], len(scores), "Pair one reference per seed"
        )
    score_diff = np.array(scores, dtype=float) - ref_score
    shd_diff = np.array(shds, dtype=float) - ref_shd
    report: Dict[str, Any] = {
        "n_seeds": len(scores),
        "n_graphs": n_graphs,
        "reference": reference["method"],
        "policy_score": float(np.mean(scores)),
        "reference_score": float(ref_score.mean()),
        "policy_shd_target": float(np.mean(shds)),
        "reference_shd_target": float(ref_shd.mean()),
        "policy_calls": float(np.mean(calls)),
        "reference_calls": float(ref_calls.mean()),
        "score_diff": float(score_diff.mean()),
        "score_diff_ci": _seed_graph_bootstrap(score_diff),
        "shd_diff": float(shd_diff.mean()),
        "shd_diff_ci": _seed_graph_bootstrap(shd_diff),
        "per_seed_score_diff": [float(d.mean()) for d in score_diff],
        "per_seed_shd_diff": [float(d.mean()) for d in shd_diff],
        "wilcoxon_p_score": tresul.wilcoxon_p(score_diff.mean(axis=0)),
        "wilcoxon_p_shd": tresul.wilcoxon_p(shd_diff.mean(axis=0)),
    }
    favourable = [
        sc > 0 and sh < 0
        for sc, sh in zip(
            report["per_seed_score_diff"], report["per_seed_shd_diff"]
        )
    ]
    report["seeds_favourable_on_both"] = int(sum(favourable))
    report["criterion_met"] = bool(
        report["score_diff_ci"][0] > 0
        and report["shd_diff_ci"][1] < 0
        and sum(favourable) >= 4
    )
    return report


def _training_seed(run_dir: str, final: Dict[str, Any]) -> int:
    """
    Read the training seed of the policy a run directory evaluated.

    A training run's output holds its `config.json`. An evaluation of a saved
    policy (`policy_on_set`) records the checkpoint instead, relative to the
    run's source snapshot (the parent of `run_dir`), and the config is next
    to the checkpoint.

    :param run_dir: output directory holding `final_eval.json`
    :param final: content of that `final_eval.json`
    :return: training seed
    """
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(config_path) and "checkpoint" in final:
        src_dir = os.path.dirname(os.path.abspath(run_dir))
        checkpoint = os.path.join(src_dir, final["checkpoint"])
        config_path = os.path.join(os.path.dirname(checkpoint), "config.json")
    hdbg.dassert_file_exists(
        config_path, "No training config for run '%s'", run_dir
    )
    with open(config_path) as file:
        seed = int(json.load(file)["seed"])
    return seed


def _m3_dev(
    run_dirs: List[str], reference_path: str, out: str
) -> Dict[str, Any]:
    """
    Apply the Milestone 3 development criterion on validation graphs.

    :param run_dirs: output directories of the policy's seeds, one per
        training seed; each holds `final_eval.json`, written either by the
        training run (next to its `config.json`) or by `policy_on_set` for a
        saved policy (which records the checkpoint)
    :param reference_path: per-graph results of the reference method
        (`method_on_set`) on the same set
    :param out: output JSON path
    :return: report of `_criterion`
    """
    hdbg.dassert_lte(1, len(run_dirs), "Pass at least one run directory")
    # A seed listed twice would count twice in the criterion: compare real
    # paths (a link to a listed folder is the same run) and training seeds (a
    # copied folder or a rerun of a seed is the same seed).
    hdbg.dassert_no_duplicates(
        [os.path.realpath(run_dir) for run_dir in run_dirs],
        "A run directory is listed twice",
    )
    with open(reference_path) as file:
        reference = json.load(file)
    scores, shds, calls, training_seeds = [], [], [], []
    for run_dir in run_dirs:
        final_path = os.path.join(run_dir, "final_eval.json")
        hdbg.dassert_file_exists(
            final_path,
            "Run '%s' has no final evaluation (`final_eval_graphs` > 0)",
            run_dir,
        )
        with open(final_path) as file:
            final = json.load(file)
        hdbg.dassert_eq(
            final["seeds"],
            reference["seeds"][: len(final["seeds"])],
            "Run '%s' must be evaluated on the reference's graphs",
            run_dir,
        )
        training_seeds.append(_training_seed(run_dir, final))
        scores.append(final["score"])
        shds.append(final["shd_target"])
        calls.append(final["calls"])
    hdbg.dassert_no_duplicates(
        training_seeds, "A training seed is listed twice: %s", training_seeds
    )
    _LOG.info("Training seeds: %s", training_seeds)
    report = _criterion(scores, shds, calls, reference)
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    _LOG.info("M3 development criterion: %s", report)
    return report


def _arm_of_run(run_dir: str) -> str:
    """
    Name the training arm of a run from its output directory.

    :param run_dir: e.g., `../../m3_lam1_s0_r2/src/out`
    :return: e.g., "m3_lam1" (seed and rerun suffixes removed)
    """
    run_id = os.path.basename(
        os.path.dirname(os.path.dirname(os.path.normpath(run_dir)))
    )
    arm = re.sub(r"_s\d+$", "", re.sub(r"_r\d+$", "", run_id))
    # Runs of other layouts would all be pooled under an empty name.
    hdbg.dassert_ne(
        arm,
        "",
        "Run directory '%s' must be '<run id>/src/out'",
        run_dir,
    )
    return arm


def _m3_curves(run_dirs: List[str], out: str) -> Dict[str, Any]:
    """
    Collect the validation learning curves of training runs, by arm.

    Every run scores its greedy policy on the same 100 validation graphs at
    the start, every 100 iterations and after each phase, so arms can be
    compared at equal updates (the no-shaping ablation is judged on learning
    speed and gradient variance, not on a different optimum).

    :param run_dirs: run output directories (`<run id>/src/out`) with
        `train_log.jsonl`
    :param out: output JSON path
    :return: per arm and evaluation tag: seeds, mean score and target SHD,
        and the per-seed scores
    """
    curves: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for run_dir in run_dirs:
        arm = _arm_of_run(run_dir)
        with open(os.path.join(run_dir, "train_log.jsonl")) as file:
            records = [json.loads(line) for line in file]
        for record in records:
            if record.get("event") != "eval":
                continue
            entry = curves.setdefault(arm, {}).setdefault(
                record["tag"], {"score": [], "shd_target": []}
            )
            entry["score"].append(record["score"])
            entry["shd_target"].append(record["shd_target"])
    report = {
        arm: {
            tag: {
                "n_seeds": len(entry["score"]),
                "score": float(np.mean(entry["score"])),
                "shd_target": float(np.mean(entry["shd_target"])),
                "per_seed_score": entry["score"],
            }
            for tag, entry in by_tag.items()
        }
        for arm, by_tag in curves.items()
    }
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    return report


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    """
    Divide, or return None when the denominator is 0.

    :param numerator: numerator
    :param denominator: denominator
    :return: the ratio, or None (written as `null`) when it is undefined
    """
    ratio = None if denominator == 0 else numerator / denominator
    return ratio


def _grad_variance(
    checkpoints: List[str],
    b_match_path: str,
    n_graphs: int,
    n_reps: int,
    out: str,
) -> Dict[str, Any]:
    """
    Compare the variance of the shaped and unshaped tool-gradient estimators.

    Both estimate the gradient of the same objective, so they are compared at
    a fixed policy: one batch of training graphs, fresh rollouts
    in every repetition, and both gradients computed from the same rollouts
    and decoder samples.

    :param checkpoints: policies to measure at (e.g., after phases B and C)
    :param b_match_path: matched budgets; budgets are drawn as in training
    :param n_graphs: training graphs per batch (0: as in training)
    :param n_reps: repetitions (at least 2)
    :param out: output JSON path
    :return: per checkpoint: total variance of each estimator over the
        repetitions, their ratio, signal-to-noise ratios, the cosine of the
        two mean gradients, and the squared gap between them divided by the
        gap expected from sampling error alone (about 1 when they agree); a
        ratio whose denominator is 0 is None
    """
    # A variance needs at least 2 repetitions.
    hdbg.dassert_lte(2, n_reps, "Pass at least 2 repetitions")
    cfg = ttrain.TrainConfig()
    n_graphs = n_graphs or cfg.tool_graphs
    b_match = _load_b_match(b_match_path)
    # One fixed batch from the training distribution (training seeds).
    rng = np.random.default_rng(0)
    tasks = []
    for _ in range(n_graphs):
        seed = int(rng.integers(tsets.TRAIN_SEED_END))
        graph_cfg = tsets.TASKS["main"](seed)
        budget = int(round(rng.uniform() * b_match[graph_cfg.n_nodes]))
        tasks.append(troll.Task(graph_cfg, seed, budget))
    k_rollouts = cfg.tool_rollouts
    flat = [task for task in tasks for _ in range(k_rollouts)]
    report: Dict[str, Any] = {
        "n_graphs": n_graphs,
        "n_rollouts": k_rollouts,
        "n_reps": n_reps,
        "checkpoints": {},
    }
    for checkpoint in checkpoints:
        policy, _ = _load_policy(checkpoint)
        grads: Dict[bool, List[np.ndarray]] = {True: [], False: []}
        for rep in range(n_reps):
            episodes = troll.run_policy_episodes(
                policy,
                flat,
                greedy=False,
                generator=torch.Generator().manual_seed(rep),
            )
            groups = [
                episodes[k * k_rollouts : (k + 1) * k_rollouts]
                for k in range(n_graphs)
            ]
            for shaping in (True, False):
                grads[shaping].append(
                    trl.tool_gradient(
                        policy,
                        groups,
                        cost=cfg.cost,
                        shaping=shaping,
                        n_phi_samples=cfg.tool_samples,
                        generator=torch.Generator().manual_seed(10**6 + rep),
                    )
                )
        shaped, plain = np.array(grads[True]), np.array(grads[False])
        var_shaped = float(shaped.var(axis=0, ddof=1).sum())
        var_plain = float(plain.var(axis=0, ddof=1).sum())
        mean_shaped, mean_plain = shaped.mean(axis=0), plain.mean(axis=0)
        # With equal means, |mean(diff)|^2 has expectation tr Cov(diff) / R.
        diff = shaped - plain
        gap = float(np.sum(diff.mean(axis=0) ** 2))
        expected_gap = float(diff.var(axis=0, ddof=1).sum() / n_reps)
        norms = float(np.linalg.norm(mean_shaped) * np.linalg.norm(mean_plain))
        report["checkpoints"][checkpoint] = {
            "variance_shaped": var_shaped,
            "variance_unshaped": var_plain,
            "variance_ratio_unshaped_to_shaped": _ratio(var_plain, var_shaped),
            "snr_shaped": _ratio(float(np.sum(mean_shaped**2)), var_shaped),
            "snr_unshaped": _ratio(float(np.sum(mean_plain**2)), var_plain),
            "cosine_of_means": _ratio(float(mean_shaped @ mean_plain), norms),
            "mean_gap_ratio": _ratio(gap, expected_gap),
        }
        _LOG.info("%s: %s", checkpoint, report["checkpoints"][checkpoint])
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    return report


def _sha256_file(path: str) -> str:
    """
    Compute the SHA256 digest of a file.

    :param path: file to hash
    :return: hex digest
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean_over_seeds(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Average per-seed results graph by graph.

    :param results: per-seed results on the same graphs
    :return: `seeds` and per-graph means of `score`, `shd_target`, `calls`
    """
    for result in results[1:]:
        hdbg.dassert_eq(
            result["seeds"],
            results[0]["seeds"],
            "Seeds can be averaged only over the same graphs",
        )
    mean = {"seeds": results[0]["seeds"]}
    for key in ("score", "shd_target", "calls"):
        values = np.mean([r[key] for r in results], axis=0)
        mean[key] = [float(v) for v in values]
    return mean


def _comparator(method: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Build the reference of a secondary comparison from its per-seed results.

    A method has one result. A trained arm has one per training seed, kept
    per seed so that the bootstrap resamples both arms' seeds together. The
    seeds are paired in order: seed k of every arm is trained with seed k,
    and the main recipe's seed k starts from the behaviour-cloned policy of
    seed k. Averaging the comparator's seeds first would hold its policies
    fixed: the interval is then too narrow when the two arms' seeds vary
    independently, and too wide when they share a seed effect.

    :param method: comparator name
    :param results: per-seed results on the same graphs in the same order
    :return: `method` and the per-graph or per-seed `score`, `shd_target` and
        `calls`
    """
    if len(results) == 1:
        comparator = _mean_over_seeds(results)
    else:
        for result in results:
            hdbg.dassert_eq(
                result["seeds"],
                results[0]["seeds"],
                "The seeds of '%s' must play the same graphs",
                method,
            )
        comparator = {
            metric: [result[metric] for result in results]
            for metric in ("score", "shd_target", "calls")
        }
        comparator["seeds"] = results[0]["seeds"]
    comparator["method"] = method
    return comparator


def _compare_seeds(
    results: List[Dict[str, Any]], comparator: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Apply `_criterion` to per-seed policy results against a comparator.

    :param results: per-seed results of a policy arm on one set
    :param comparator: `method` and per-graph results on the same graphs
    :return: report of `_criterion`
    """
    report = _criterion(
        [r["score"] for r in results],
        [r["shd_target"] for r in results],
        [r["calls"] for r in results],
        comparator,
    )
    return report


def _primary_inputs(
    per_graph: Dict[str, Dict[str, List[Dict[str, Any]]]],
    primary: Dict[str, str],
) -> Dict[str, Any]:
    """
    Collect what the primary comparison reads, per seed.

    :param per_graph: per set and arm or method, the per-seed results
    :param primary: `set`, `arm` and `reference` of the primary comparison
    :return: the graphs' `seeds`, the arm's per-seed `policy` results (with
        their checkpoints) and the `reference`'s per-graph results, the
        arguments of `_compare_seeds()`
    """
    metrics = ("score", "shd_target", "calls")
    arm = per_graph[primary["set"]][primary["arm"]]
    reference = _mean_over_seeds(per_graph[primary["set"]][primary["reference"]])
    inputs = {
        "set": primary["set"],
        "arm": primary["arm"],
        "seeds": reference["seeds"],
        "policy": [
            {"checkpoint": r["checkpoint"], **{m: r[m] for m in metrics}}
            for r in arm
        ],
        "reference": {
            "method": primary["reference"],
            **{m: reference[m] for m in metrics},
        },
    }
    return inputs


def _per_family(
    diff: np.ndarray, families: List[str]
) -> Dict[str, Dict[str, Any]]:
    """
    Break per-graph differences down by noise family, Holm-adjusted.

    The differences are averaged over the training seeds before they reach
    this function, so its intervals and p-values hold the trained policies
    fixed (the intervals of `_criterion()` resample the seeds; its Wilcoxon
    p-values hold them fixed too).

    :param diff: per-graph differences
    :param families: noise family of each graph
    :return: per family: graphs, mean, 95% interval, Wilcoxon and Holm p
    """
    labels = np.array(families)
    report = {}
    for family in sorted(set(families)):
        values = diff[labels == family]
        low, high = tbench.bootstrap_ci(values)
        report[family] = {
            "n_graphs": int(values.size),
            "mean": float(values.mean()),
            "ci": [low, high],
            "wilcoxon_p": tresul.wilcoxon_p(values),
        }
    holm = tresul.holm({family: r["wilcoxon_p"] for family, r in report.items()})
    for family, p_value in holm.items():
        report[family]["holm_p"] = p_value
    return report


def _validation_twin(set_name: str) -> str:
    """
    Name the validation set drawn from the same task as a sealed set.

    :param set_name: sealed set (e.g., "T_main", "T_m4_size_10")
    :return: unsealed set on the same task (e.g., "V_main", "V_m4_size_10")
    """
    twin = "V_" + set_name.removeprefix("T_")
    hdbg.dassert(set_name.startswith("T_"), "Not a test set: '%s'", set_name)
    hdbg.dassert_eq(
        tsets.EVAL_SETS[twin].task,
        tsets.EVAL_SETS[set_name].task,
        "The twin of '%s' must be drawn from the same task",
        set_name,
    )
    hdbg.dassert(
        not tsets.EVAL_SETS[twin].sealed,
        "The twin '%s' must be a validation set",
        twin,
    )
    return twin


def _check_freeze(
    freeze_name: str, project_root: str
) -> Tuple[Dict[str, Any], str]:
    """
    Check that this run was prepared for a freeze whose files are unchanged.

    Two things are checked here: the run's `provenance.json` (one level above
    the source snapshot) names this freeze, and every file the freeze record
    lists has its recorded hash under `project_root`. The commit, the image
    and the clean tree are checked on the host by `tukey_runs.py`, before the
    run starts. This guards against loading a sealed set by accident; it is
    not a lock, since both files can be written by hand.

    :param freeze_name: freeze record name (e.g., "m3")
    :param project_root: project directory, against which frozen paths
        resolve
    :return: freeze record and run id
    """
    # Only a run prepared for this freeze may load sealed sets.
    with open(os.path.join("..", "provenance.json")) as file:
        provenance = json.load(file)
    hdbg.dassert_eq(
        provenance.get("confirmatory"),
        freeze_name,
        "Run through `run_job.sh --confirmatory %s`",
        freeze_name,
    )
    with open(os.path.join("results", freeze_name, "FREEZE.json")) as file:
        record = json.load(file)
    for rel_path, digest in record["files"].items():
        actual = _sha256_file(os.path.join(project_root, rel_path))
        hdbg.dassert_eq(
            actual, digest, "File '%s' changed since the freeze", rel_path
        )
    return record, provenance["run_id"]


def _load_frozen_plan(
    freeze_name: str, project_root: str, manifest_dir: str, b_match_path: str
) -> Tuple[Dict[str, Any], str, str]:
    """
    Check that this is a confirmatory run of a freeze and load its plan.

    :param freeze_name: freeze record name (e.g., "m3")
    :param project_root: project directory, against which frozen paths
        resolve
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets
    :return: plan, frozen commit and run id
    """
    record, run_id = _check_freeze(freeze_name, project_root)
    plan_path = os.path.join("configs", f"{freeze_name}_confirmatory.json")
    hdbg.dassert_in(
        plan_path, record["files"], "The freeze record must pin the plan"
    )
    with open(os.path.join(project_root, plan_path)) as file:
        plan = json.load(file)
    manifests = [
        os.path.normpath(tsets.manifest_path(manifest_dir, name))
        for name in plan["sets"]
    ]
    checkpoints = [
        path for arm in plan["arms"].values() for path in arm["checkpoints"]
    ]
    hdbg.dassert_is_subset(
        manifests + checkpoints + [os.path.normpath(b_match_path)],
        record["files"],
        "Every input of the confirmatory evaluation must be frozen",
    )
    return plan, record["commit"], run_id


def _confirmatory(
    freeze_name: str,
    project_root: str,
    manifest_dir: str,
    b_match_path: str,
    out: str,
    n_workers: int,
    *,
    validation_twins: bool = False,
    twin_graphs: int = 0,
) -> Dict[str, Any]:
    """
    Run the single confirmatory evaluation of a frozen pipeline.

    Meant for a run prepared with `run_job.sh --confirmatory <freeze_name>`,
    whose host-side check matched the code and image to the freeze record;
    what is checked here is in `_check_freeze()`. The frozen plan
    `configs/<freeze_name>_confirmatory.json` names the sealed sets, the
    policy arms (checkpoints, budget fraction), the non-learned methods with
    their parameters, the primary comparison and the budget curve; every
    input the evaluation reads must be listed in the freeze record. The plan
    and the checkpoints are read from `project_root`, where their hashes were
    checked; the manifests and the matched budgets are read from the run's
    snapshot, which the host-side check made equal to the committed files.

    Every other arm and method is compared with the primary arm as a
    secondary comparison, with no decision; a trained arm is paired with it
    seed by seed (`_comparator()`).

    A rehearsal (`validation_twins`) follows the same plan on the validation
    twin of every sealed set, without any check: it exercises the whole
    pipeline before the confirmatory run, and its numbers are development
    numbers.

    :param freeze_name: freeze record name (e.g., "m3")
    :param project_root: project directory, against which frozen paths
        resolve (`../../..` from a run's source snapshot)
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets
    :param out: output JSON path of the summary; per-graph results are
        written next to it with the suffix `.per_graph.json`; two files small
        enough to commit hold the primary comparison: its per-graph means
        (`.primary.json`) and its inputs per seed (`.primary_per_seed.json`,
        from which `_compare_seeds()` gives the summary's `primary` again)
    :param n_workers: processes for the non-learned methods
    :param validation_twins: rehearse on the validation twins instead of the
        sealed sets
    :param twin_graphs: in a rehearsal, keep only the first graphs of each set
        (0 keeps all)
    :return: summary
    """
    # The per-graph and primary files are named by replacing the `.json` of
    # `out`.
    hdbg.dassert(out.endswith(".json"), "--out '%s' must end in '.json'", out)
    hdbg.dassert(
        validation_twins or not twin_graphs, "Only a rehearsal is truncated"
    )
    if validation_twins:
        plan_path = os.path.join("configs", f"{freeze_name}_confirmatory.json")
        with open(plan_path) as file:
            plan = json.load(file)
        twins = {name: _validation_twin(name) for name in plan["sets"]}
        plan["sets"] = [twins[name] for name in plan["sets"]]
        plan["primary"]["set"] = twins[plan["primary"]["set"]]
        plan["budget_curve"]["set"] = twins[plan["budget_curve"]["set"]]
        frozen_commit, run_id = "dry run", "dry run"
    else:
        plan, frozen_commit, run_id = _load_frozen_plan(
            freeze_name, project_root, manifest_dir, b_match_path
        )
    hdbg.dassert_not_intersection(
        plan["arms"], plan["methods"], "An agent is either an arm or a method"
    )
    # Load the sets and label each graph by its noise family.
    b_match = _load_b_match(b_match_path)
    items: Dict[str, List[Tuple[int, tenv.GraphConfig, str]]] = {}
    families: Dict[str, List[str]] = {}
    for name in plan["sets"]:
        # A rehearsal plays the validation twins: it can never load a sealed set.
        items[name] = tsets.load_set(
            name, manifest_dir, allow_sealed=not validation_twins
        )
        if twin_graphs:
            items[name] = items[name][:twin_graphs]
        families[name] = []
        for seed, cfg, sha256 in items[name]:
            kinds = set(tsets.sample_checked(seed, cfg, sha256).noise_families)
            families[name].append(
                kinds.pop() if len(kinds) == 1 else "mixed_node"
            )
    # Per-graph results: set -> arm or method -> one result per seed.
    per_graph: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        name: {} for name in plan["sets"]
    }
    for arm_name, arm in plan["arms"].items():
        for checkpoint in arm["checkpoints"]:
            policy, config = _load_policy(os.path.join(project_root, checkpoint))
            for name in plan["sets"]:
                result = _evaluate_policy(
                    policy, config, items[name], b_match, arm["budget_frac"]
                )
                result["checkpoint"] = checkpoint
                per_graph[name].setdefault(arm_name, []).append(result)
        _LOG.info("Evaluated arm '%s'", arm_name)
    for method, params in plan["methods"].items():
        for name in plan["sets"]:
            tasks = [
                (name, method, params, seed, sha256)
                for seed, _, sha256 in items[name]
            ]
            results = tbench.run_tasks(tasks, n_workers=n_workers)
            per_graph[name][method] = [
                {
                    "seeds": [r["seed"] for r in results],
                    "score": [r["score"] for r in results],
                    "shd_target": [int(r["shd_target"]) for r in results],
                    "calls": [r["calls"] for r in results],
                }
            ]
        _LOG.info("Evaluated method '%s'", method)
    # Primary comparison: the criterion fixed in the frozen plan.
    primary = plan["primary"]
    arm_results = per_graph[primary["set"]][primary["arm"]]
    reference = _mean_over_seeds(per_graph[primary["set"]][primary["reference"]])
    hdbg.dassert_eq(
        arm_results[0]["seeds"],
        reference["seeds"],
        "The primary arm and its reference must play the same graphs",
    )
    reference["method"] = primary["reference"]
    summary: Dict[str, Any] = {
        "freeze_name": freeze_name,
        "freeze_commit": frozen_commit,
        "run_id": run_id,
        # The key keeps its old name: `results/m3/confirmatory.json` holds it.
        "dry_run": validation_twins,
        "set_manifests": {
            name: _sha256_file(tsets.manifest_path(manifest_dir, name))
            for name in plan["sets"]
        },
        "plan": plan,
        "primary": _compare_seeds(arm_results, reference),
    }
    # Secondary comparisons, reported whatever the primary outcome.
    secondary = {}
    for name in plan["sets"]:
        for key, results in per_graph[name].items():
            if key == primary["arm"] or (
                name == primary["set"] and key == primary["reference"]
            ):
                continue
            report = _compare_seeds(
                per_graph[name][primary["arm"]], _comparator(key, results)
            )
            # Only the primary comparison has a decision fixed in the plan.
            del report["criterion_met"]
            report["comparator_seeds"] = (
                "paired" if len(results) > 1 else "single"
            )
            secondary[f"{name}/{key}"] = report
    summary["secondary"] = secondary
    arm_mean = _mean_over_seeds(arm_results)
    summary["per_family"] = {
        metric: _per_family(
            np.array(arm_mean[metric]) - np.array(reference[metric]),
            families[primary["set"]],
        )
        for metric in ("score", "shd_target")
    }
    tool_counts: Dict[str, float] = {}
    for result in arm_results:
        for kind, count in result["tool_counts"].items():
            tool_counts[kind] = tool_counts.get(kind, 0.0) + count
    n_episodes = len(arm_results) * len(reference["seeds"])
    summary["calls_per_graph_by_tool"] = {
        kind: count / n_episodes for kind, count in sorted(tool_counts.items())
    }
    # Budget curve of one arm on one set.
    curve = plan["budget_curve"]
    curve_rows = []
    for budget_frac in curve["fractions"]:
        results = []
        for checkpoint in plan["arms"][curve["arm"]]["checkpoints"]:
            policy, config = _load_policy(os.path.join(project_root, checkpoint))
            results.append(
                _evaluate_policy(
                    policy, config, items[curve["set"]], b_match, budget_frac
                )
            )
        mean = _mean_over_seeds(results)
        curve_rows.append(
            {
                "budget_frac": budget_frac,
                "score": float(np.mean(mean["score"])),
                "shd_target": float(np.mean(mean["shd_target"])),
                "calls": float(np.mean(mean["calls"])),
            }
        )
        per_graph[curve["set"]][f"{curve['arm']}@{budget_frac}"] = results
    summary["budget_curve"] = curve_rows
    with open(out, "w") as file:
        json.dump(summary, file, indent=1)
        file.write("\n")
    stem = out[: -len(".json")]
    with open(stem + ".per_graph.json", "w") as file:
        json.dump({"families": families, "per_graph": per_graph}, file)
        file.write("\n")
    with open(stem + ".primary_per_seed.json", "w") as file:
        json.dump(_primary_inputs(per_graph, primary), file)
        file.write("\n")
    primary_graphs = {
        "set": primary["set"],
        "seeds": reference["seeds"],
        "families": families[primary["set"]],
        "policy_score": arm_mean["score"],
        "policy_shd_target": arm_mean["shd_target"],
        "reference_score": reference["score"],
        "reference_shd_target": reference["shd_target"],
    }
    with open(stem + ".primary.json", "w") as file:
        json.dump(primary_graphs, file)
        file.write("\n")
    _LOG.info("Confirmatory primary comparison: %s", summary["primary"])
    return summary


def _demo_checkpoint(
    checkpoint: str,
    out: str,
    manifest_dir: str,
    b_match_path: str,
    n_graphs: int,
) -> Dict[str, Any]:
    """
    Write a half-precision copy of a checkpoint and measure what it changes.

    The notebooks load a float16 copy of one trained policy, half the size of
    the original; the copy and the original are played on the first
    validation graphs and compared. The copy is not committed (the
    repository stores no binary files): `tukey_policy.fetch_checkpoint()`
    downloads it from the team's Drive folder.

    :param checkpoint: saved policy
    :param out: path of the copy (`.pt`, a new file, not the checkpoint);
        the comparison goes next to it as `.json`
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets
    :param n_graphs: validation graphs compared
    :return: comparison
    """
    # The comparison is named by replacing the `.pt` of `out` with `.json`.
    hdbg.dassert(out.endswith(".pt"), "--out '%s' must end in '.pt'", out)
    # Writing over the input would compare the copy with itself.
    hdbg.dassert_ne(
        os.path.realpath(out),
        os.path.realpath(checkpoint),
        "--out must not be the checkpoint itself",
    )
    hdbg.dassert_path_not_exists(out, "The copy '%s' already exists", out)
    state = torch.load(checkpoint, weights_only=True)
    state["state_dict"] = {
        key: value.half() if value.is_floating_point() else value
        for key, value in state["state_dict"].items()
    }
    torch.save(state, out)
    items = tsets.load_set("V_main", manifest_dir)[:n_graphs]
    for seed, cfg, sha256 in items:
        tsets.sample_checked(seed, cfg, sha256)
    b_match = _load_b_match(b_match_path)
    results = {}
    for name, path in (("float32", checkpoint), ("float16", out)):
        policy, config = _load_policy(path)
        results[name] = _evaluate_policy(policy, config, items, b_match, 1.0)
    full, half = results["float32"], results["float16"]
    diff = np.abs(np.array(full["score"]) - np.array(half["score"]))
    report = {
        "checkpoint": checkpoint,
        "n_graphs": len(items),
        "score_float32": float(np.mean(full["score"])),
        "score_float16": float(np.mean(half["score"])),
        "share_identical_scores": float(np.mean(diff == 0)),
        "max_abs_score_diff": float(diff.max()),
        "bytes": os.path.getsize(out),
    }
    with open(out[: -len(".pt")] + ".json", "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    _LOG.info("Demo checkpoint: %s", report)
    return report


def _data_dependence(
    checkpoint: str, manifest_dir: str, b_match_path: str, out: str
) -> Dict[str, Any]:
    """
    Check that a trained policy's graph depends on the data (gate G8).

    On the first 50 `V_main` graphs at the matched budget, the greedy graph is
    compared with the graph emitted (a) on another validation instance with
    the same number of variables, and
    (b) on this instance's rows with every column shuffled independently,
    which removes every dependence between variables.

    :param checkpoint: saved policy
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets
    :param out: output JSON path
    :return: share of graphs that change and edge counts
    """
    policy, _ = _load_policy(checkpoint)
    b_match = _load_b_match(b_match_path)
    items = tsets.load_set("V_main", manifest_dir)[:50]
    instances = [
        tsets.sample_checked(seed, cfg, sha) for seed, cfg, sha in items
    ]
    rng = np.random.default_rng(0)
    changed_foreign, changed_shuffled = [], []
    edges_original, edges_shuffled = [], []
    for k, inst in enumerate(instances):
        n_nodes = inst.cfg.n_nodes
        budget = int(round(b_match[n_nodes]))
        x = inst.d_train.to_numpy()
        B = _play_and_decode(policy, x, budget)
        others = [
            o for o in instances if o is not inst and o.cfg.n_nodes == n_nodes
        ]
        hdbg.dassert_lt(
            0,
            len(others),
            "Graph %s is the only graph with %s variables: no other evidence "
            "of its size to compare with",
            k,
            n_nodes,
        )
        foreign = _play_and_decode(
            policy, others[k % len(others)].d_train.to_numpy(), budget
        )
        shuffled_x = np.column_stack([rng.permutation(col) for col in x.T])
        shuffled = _play_and_decode(policy, shuffled_x, budget)
        changed_foreign.append(bool(np.any(B != foreign)))
        changed_shuffled.append(bool(np.any(B != shuffled)))
        edges_original.append(int(B.sum()))
        edges_shuffled.append(int(shuffled.sum()))
    report = {
        "checkpoint": checkpoint,
        "n_graphs": len(instances),
        "frac_changed_foreign_evidence": float(np.mean(changed_foreign)),
        "frac_changed_shuffled_columns": float(np.mean(changed_shuffled)),
        "mean_edges_original": float(np.mean(edges_original)),
        "mean_edges_shuffled_columns": float(np.mean(edges_shuffled)),
    }
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    _LOG.info("Data dependence: %s", report)
    return report


def _bc_diagnostics(
    checkpoint: str, manifest_dir: str, b_match_path: str, out: str
) -> Dict[str, Any]:
    """
    Break the policy's next-action agreement with its teacher down by type.

    Replays the teacher on the first 100 `V_main` graphs with the budgets of
    `tukey_train.py`'s accuracy check and classifies each teacher decision:
    `ci_start` (first CI test of a pair), `ci_continue` (another conditioning
    variable for a pair already tested), `regress` (orientation) or `stop`.
    For mistakes it records what the policy chose instead and, when both
    choices are CI tests, how close they were on the teacher's own ordering
    score (`|r|` of the pair, or `max(|r_ik|, |r_jk|)` of the conditioning
    variable; of the first one when a test conditions on two).

    :param checkpoint: saved policy (`tukey_train.py`)
    :param manifest_dir: directory of the manifests
    :param b_match_path: matched budgets
    :param out: output JSON path
    :return: diagnostics
    """
    policy, config = _load_policy(checkpoint)
    # Configurations saved before the field existed used the index order.
    teacher = tscrip.ScriptedExpert(order=config.get("teacher_order", "index"))
    b_match = _load_b_match(b_match_path)
    rng = np.random.default_rng(12345)
    tasks = []
    for seed, cfg, sha256 in tsets.load_set("V_main", manifest_dir)[:100]:
        tsets.sample_checked(seed, cfg, sha256)
        budget = int(round(rng.uniform() * b_match[cfg.n_nodes]))
        tasks.append(troll.Task(cfg, seed, budget))
    episodes = troll.run_expert_episodes(teacher, policy, tasks)
    abs_r = tfeat.PAIR_FEATURES.index("abs_r")
    ci_mask = tfeat.PAIR_FEATURES.index("ci_mask")
    stats: Dict[str, Dict[str, Any]] = {}
    for episode in episodes:
        actions, _ = policy.candidates(episode.task.cfg.n_nodes)
        for decision in episode.decisions:
            with torch.no_grad():
                log_probs = policy.tool_log_probs(decision.obs, decision.legal)
            chosen = actions[int(torch.argmax(log_probs))]
            target = actions[decision.action_index]
            pair = decision.obs.pair
            if target.kind == ttools.CI_TEST:
                i, j = target.args[:2]
                kind = "ci_continue" if pair[i, j, ci_mask] > 0 else "ci_start"
            else:
                kind = target.kind
            entry = stats.setdefault(
                kind, {"n": 0, "correct": 0, "chose": {}, "score_gaps": []}
            )
            entry["n"] += 1
            if chosen == target:
                entry["correct"] += 1
                continue
            if chosen.kind == ttools.CI_TEST and target.kind == ttools.CI_TEST:
                same_pair = chosen.args[:2] == target.args[:2]
                label = "ci_same_pair" if same_pair else "ci_other_pair"
                if same_pair:
                    i, j = target.args[:2]
                    k_t, k_c = target.args[2:], chosen.args[2:]
                    gap = max(
                        pair[i, k_t[0], abs_r], pair[j, k_t[0], abs_r]
                    ) - max(pair[i, k_c[0], abs_r], pair[j, k_c[0], abs_r])
                else:
                    gap = (
                        pair[target.args[0], target.args[1], abs_r]
                        - pair[chosen.args[0], chosen.args[1], abs_r]
                    )
                entry["score_gaps"].append(float(gap))
            else:
                label = chosen.kind
            entry["chose"][label] = entry["chose"].get(label, 0) + 1
    report: Dict[str, Any] = {}
    for kind, entry in sorted(stats.items()):
        gaps = np.abs(entry["score_gaps"])
        report[kind] = {
            "n": entry["n"],
            "accuracy": round(entry["correct"] / entry["n"], 4),
            "mistakes_chose": entry["chose"],
            "median_abs_score_gap": float(np.median(gaps))
            if len(gaps)
            else None,
            "frac_gap_below_0.02": float(np.mean(gaps < 0.02))
            if len(gaps)
            else None,
        }
    n_total = sum(e["n"] for e in stats.values())
    report["overall_accuracy"] = round(
        sum(e["correct"] for e in stats.values()) / n_total, 4
    )
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    _LOG.info("BC diagnostics: %s", report)
    return report


def _read_evals(run_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Read the evaluation records of a training run by tag.

    :param run_dir: output directory of `tukey_train.py`
    :return: records by tag (`eval` and `eval_bc` events)
    """
    evals: Dict[str, Dict[str, Any]] = {}
    with open(os.path.join(run_dir, "train_log.jsonl")) as file:
        for line in file:
            record = json.loads(line)
            if record["event"] == "eval":
                evals[record["tag"]] = record
            elif record["event"] == "eval_bc":
                evals["bc_" + record["tag"]] = record
    return evals


# Settings that shape decoder RL (phase B): a null-reward control must share
# them with the run it controls.
_PHASE_B_KEYS = (
    "seed",
    "hidden",
    "toolset",
    "train_task",
    "budget_frac_max",
    "lam",
    "cost",
    "random_tools",
    "lr_schedule",
    "dec_iters",
    "dec_graphs",
    "dec_samples",
    "dec_lr",
    "dec_eps_random",
    "rng_streams",
)
# Settings that fix the validation graphs and budgets of every evaluation.
_EVAL_KEYS = ("eval_set", "eval_graphs", "eval_budget_frac", "b_match_path")


def _training_run_identity(run_dir: str) -> Dict[str, Any]:
    """
    Read how a training run was configured, started and ended.

    The start checkpoint and its hash come from the run's `init` log event
    (hashed when the run started), or, for runs that predate it, from the
    `--init_checkpoint` of the command recorded in the run's
    `provenance.json` (paths relative to the run's source snapshot), hashed
    now.

    :param run_dir: output directory of `tukey_train.py` (e.g.,
        `runs/<run_id>/src/out`)
    :return: configuration, start checkpoint path and SHA-256 (None when
        none is known), SHA-256 of the evaluation set's manifest and of the
        matched budgets in the run's snapshot (None when missing), and the exit
        code (None without a provenance record)
    """
    with open(os.path.join(run_dir, "config.json")) as file:
        config = json.load(file)
    src_dir = os.path.dirname(os.path.abspath(run_dir))
    init_path: Optional[str] = None
    init_sha256: Optional[str] = None
    with open(os.path.join(run_dir, "train_log.jsonl")) as file:
        for line in file:
            record = json.loads(line)
            if record["event"] == "init":
                init_path = record["checkpoint"]
                init_sha256 = record["sha256"]
                break
    provenance_path = os.path.join(src_dir, os.pardir, "provenance.json")
    exit_code = None
    if os.path.exists(provenance_path):
        with open(provenance_path) as file:
            provenance = json.load(file)
        exit_code = provenance.get("exit_code")
        words = shlex.split(provenance.get("command", ""))
        if init_path is None and "--init_checkpoint" in words:
            init_path = words[words.index("--init_checkpoint") + 1]
    if init_path and init_sha256 is None:
        if not os.path.isabs(init_path):
            init_path = os.path.normpath(os.path.join(src_dir, init_path))
        init_sha256 = _sha256_file(init_path)
    manifest = os.path.join(
        src_dir,
        config.get("manifest_dir", "configs/sets"),
        config["eval_set"] + ".json",
    )
    # The budgets bound both the training episodes and the evaluations.
    b_match = os.path.join(
        src_dir, config.get("b_match_path", "configs/b_match.json")
    )
    identity = {
        "config": config,
        "init_checkpoint": init_path,
        "init_sha256": init_sha256,
        "eval_manifest_sha256": (
            _sha256_file(manifest) if os.path.exists(manifest) else None
        ),
        "b_match_sha256": (
            _sha256_file(b_match) if os.path.exists(b_match) else None
        ),
        "exit_code": exit_code,
    }
    return identity


def _g7_contract(
    bc_run_dir: str, rl_run_dir: str, null_run_dir: str
) -> Dict[str, Any]:
    """
    Check that the three runs of gate G7 are comparable.

    - The decoder-RL run and the null control start from the BC run's
      `policy_after_A.pt`
    - They share every phase-B setting (`_PHASE_B_KEYS`); `null_reward` and
      `phases` differ by design and are not compared, and phase C is checked
      inside the RL run (same run, same evaluation graphs)
    - Every evaluation compared uses the same validation graphs: the same
      settings (`_EVAL_KEYS`), the same manifest and equal-length arrays
    - Every evaluation compared uses the manifest each run's own source
      snapshot holds, and the three are identical (a missing one fails)
    - The matched-budget files of the three snapshots hold the same budgets
      (a missing one fails)
    - Every run has a provenance record with exit code 0

    Whether the two arms drew the same training graphs is reported, not
    required: with legacy random streams the null rewards are drawn from the
    task stream, so the arms' graphs diverge after the first null reward.

    :param bc_run_dir: behaviour-cloning run (phase A)
    :param rl_run_dir: run with phases B then C from the BC checkpoint
    :param null_run_dir: null-reward phase-B run from the same checkpoint
    :return: each check's result and `valid` (all required checks pass)
    """
    runs = {
        "bc": _training_run_identity(bc_run_dir),
        "rl": _training_run_identity(rl_run_dir),
        "null": _training_run_identity(null_run_dir),
    }
    evals = {
        "bc": _read_evals(bc_run_dir),
        "rl": _read_evals(rl_run_dir),
        "null": _read_evals(null_run_dir),
    }
    rl_cfg, null_cfg = runs["rl"]["config"], runs["null"]["config"]
    bc_checkpoint = _sha256_file(os.path.join(bc_run_dir, "policy_after_A.pt"))
    checks: Dict[str, Any] = {}
    checks["same_start"] = (
        runs["rl"]["init_sha256"] == bc_checkpoint
        and runs["null"]["init_sha256"] == bc_checkpoint
    )
    differing = [
        key for key in _PHASE_B_KEYS if rl_cfg.get(key) != null_cfg.get(key)
    ]
    checks["phase_b_settings_differing"] = differing
    checks["same_phase_b_settings"] = not differing
    checks["arms_as_designed"] = (
        bool(null_cfg.get("null_reward"))
        and null_cfg.get("phases") == "B"
        and not rl_cfg.get("null_reward")
        and str(rl_cfg.get("phases", "")).startswith("BC")
    )
    eval_settings = {
        name: tuple(run["config"].get(key) for key in _EVAL_KEYS)
        + (run["eval_manifest_sha256"],)
        for name, run in runs.items()
    }
    lengths = {
        f"{name}:{tag}": len(evals[name][tag]["per_graph_score"])
        for name, tags in (
            ("bc", ("after_A", "expert_strength_matched_budget")),
            ("rl", ("start", "after_B", "after_C")),
            ("null", ("start", "after_B")),
        )
        for tag in tags
    }
    manifests = {name: run["eval_manifest_sha256"] for name, run in runs.items()}
    # A missing manifest would make the comparison vacuous: require all three.
    checks["evaluation_manifests"] = manifests
    checks["same_evaluation_graphs"] = (
        None not in manifests.values()
        and len(set(eval_settings.values())) == 1
        and len(set(lengths.values())) == 1
    )
    checks["evaluation_lengths"] = lengths
    # `b_match_path` names a file: compare what the three files hold.
    budgets = {name: run["b_match_sha256"] for name, run in runs.items()}
    checks["matched_budgets"] = budgets
    checks["same_budgets"] = (
        None not in budgets.values() and len(set(budgets.values())) == 1
    )
    exit_codes = {name: run["exit_code"] for name, run in runs.items()}
    checks["exit_codes"] = exit_codes
    checks["exit_ok"] = all(code == 0 for code in exit_codes.values())
    checks["same_task_stream"] = (
        rl_cfg.get("rng_streams", "legacy") == "independent"
        and null_cfg.get("rng_streams", "legacy") == "independent"
    )
    checks["valid"] = all(
        checks[key]
        for key in (
            "same_start",
            "same_phase_b_settings",
            "arms_as_designed",
            "same_evaluation_graphs",
            "same_budgets",
            "exit_ok",
        )
    )
    return checks


def _g7_report(
    bc_run_dir: str, rl_run_dir: str, null_run_dir: str, out: str
) -> Dict[str, Any]:
    """
    Apply the spike's learning-signal criteria (gate G7) on validation graphs.

    Criteria: BC next-action accuracy >= 0.9; BC closed-loop SHD
    within +0.3 of the teacher at the same budget; decoder RL improves the
    validation score over the BC decoder (paired 95% CI above 0); tool RL does
    not lower it by more than 0.1; decoder RL with a null reward does not
    improve it (CI not above 0). All runs evaluate the same validation graphs.

    :param bc_run_dir: behaviour-cloning run (phase A)
    :param rl_run_dir: run with phases B then C started from the BC checkpoint
        (its "start" evaluation is the BC policy)
    :param null_run_dir: null-reward phase-B run from the same checkpoint
    :param out: output JSON path
    :return: report, with the comparability checks of `_g7_contract()`
        (the report is refused when they fail)
    """
    contract = _g7_contract(bc_run_dir, rl_run_dir, null_run_dir)
    hdbg.dassert(contract["valid"], "G7 runs are not comparable: %s", contract)
    bc = _read_evals(bc_run_dir)
    rl = _read_evals(rl_run_dir)

    def _scores(evals: Dict[str, Dict[str, Any]], tag: str) -> np.ndarray:
        return np.array(evals[tag]["per_graph_score"])

    report: Dict[str, Any] = {}
    accuracy = bc["bc_after_A"]["accuracy"]
    report["bc_accuracy"] = {"value": accuracy, "pass": accuracy >= 0.9}
    shd_gap = float(
        np.mean(bc["after_A"]["per_graph_shd"])
        - np.mean(bc["expert_strength_matched_budget"]["per_graph_shd"])
    )
    report["bc_shd_gap"] = {"value": shd_gap, "pass": shd_gap <= 0.3}
    dec = tresul.paired_bootstrap(_scores(rl, "after_B") - _scores(rl, "start"))
    report["decoder_rl_gain"] = {**dec, "pass": dec["ci_low"] > 0}
    tool = tresul.paired_bootstrap(
        _scores(rl, "after_C") - _scores(rl, "after_B")
    )
    report["tool_rl_change"] = {**tool, "pass": tool["mean"] >= -0.1}
    null_evals = _read_evals(null_run_dir)
    null = tresul.paired_bootstrap(
        _scores(null_evals, "after_B") - _scores(null_evals, "start")
    )
    report["null_reward_change"] = {**null, "pass": null["ci_low"] <= 0}
    report["all_pass"] = all(
        v["pass"] for v in report.values() if isinstance(v, dict)
    )
    report["contract"] = contract
    with open(out, "w") as file:
        json.dump(report, file, indent=1)
        file.write("\n")
    _LOG.info("G7 report: %s", report)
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
            "b_match",
            "g7_report",
            "bc_diagnostics",
            "data_dependence",
            "method_on_set",
            "m3_dev",
            "policy_on_set",
            "confirmatory",
            "demo_checkpoint",
            "m3_curves",
            "grad_variance",
        ],
        help="What to do",
    )
    parser.add_argument(
        "--bc_run_dir", action="store", default="", help="BC run output"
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
        "--run_dirs", action="store", nargs="*", default=[], help="Seed runs"
    )
    parser.add_argument(
        "--reference", action="store", default="", help="Reference results"
    )
    parser.add_argument(
        "--budget_frac",
        action="store",
        type=float,
        default=1.0,
        help="Fraction of the matched budget",
    )
    parser.add_argument(
        "--b_match_path",
        action="store",
        default="configs/b_match.json",
        help="Matched budgets",
    )
    parser.add_argument(
        "--rl_run_dir",
        action="store",
        default="",
        help="Decoder and tool RL run output",
    )
    parser.add_argument(
        "--null_run_dir",
        action="store",
        default="",
        help="Null-reward training run output",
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
        "--n_graphs",
        action="store",
        type=int,
        default=0,
        help="Graphs per training batch (grad_variance, 0: as in training)",
    )
    parser.add_argument(
        "--checkpoints",
        action="store",
        nargs="*",
        default=[],
        help="Saved policies (grad_variance)",
    )
    parser.add_argument(
        "--n_reps", action="store", type=int, default=50, help="Repetitions"
    )
    parser.add_argument(
        "--validation_twins",
        action="store_true",
        help="Confirmatory pipeline on the validation twins of sealed sets",
    )
    parser.add_argument(
        "--twin_graphs",
        action="store",
        type=int,
        default=0,
        help="With --validation_twins, the first graphs of each set only "
        "(0: all)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Log the action and its output without reading or writing",
    )
    parser.add_argument(
        "--project_root",
        action="store",
        default="../../..",
        help="Project dir seen from a run's source snapshot",
    )
    parser.add_argument(
        "-o", "--out", action="store", default="", help="Output JSON path"
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    # Every action writes `--out`.
    hdbg.dassert_ne(args.out, "", "Pass --out")
    if args.dry_run:
        _LOG.warning(
            "[DRY_RUN] Would run '%s' and write '%s'", args.action, args.out
        )
        return
    if args.action == "b_match":
        _measure_b_match(args.manifest_dir, args.out)
    elif args.action == "method_on_set":
        _method_on_set(
            args.method,
            args.set_name,
            args.manifest_dir,
            args.out,
            args.n_workers,
        )
    elif args.action == "policy_on_set":
        _policy_on_set(
            args.checkpoint,
            args.set_name,
            args.manifest_dir,
            args.b_match_path,
            args.budget_frac,
            args.out,
        )
    elif args.action == "m3_dev":
        _m3_dev(args.run_dirs, args.reference, args.out)
    elif args.action == "m3_curves":
        _m3_curves(args.run_dirs, args.out)
    elif args.action == "grad_variance":
        _grad_variance(
            args.checkpoints,
            args.b_match_path,
            args.n_graphs,
            args.n_reps,
            args.out,
        )
    elif args.action == "demo_checkpoint":
        _demo_checkpoint(
            args.checkpoint, args.out, args.manifest_dir, args.b_match_path, 100
        )
    elif args.action == "confirmatory":
        hdbg.dassert_ne(args.freeze_name, "", "Pass --freeze_name")
        _confirmatory(
            args.freeze_name,
            args.project_root,
            args.manifest_dir,
            args.b_match_path,
            args.out,
            args.n_workers,
            validation_twins=args.validation_twins,
            twin_graphs=args.twin_graphs,
        )
    elif args.action == "data_dependence":
        _data_dependence(
            args.checkpoint, args.manifest_dir, args.b_match_path, args.out
        )
    elif args.action == "bc_diagnostics":
        _bc_diagnostics(
            args.checkpoint, args.manifest_dir, args.b_match_path, args.out
        )
    elif args.action == "g7_report":
        _g7_report(args.bc_run_dir, args.rl_run_dir, args.null_run_dir, args.out)
    else:
        raise ValueError(f"Unknown action '{args.action}'")


if __name__ == "__main__":
    _main(_parse())
