"""
Milestone 4: play policies and methods on the M4 suites, then analyse them.

- `play_policy()` and `run_method()` return one record per graph: every
  scalar score key, the emitted edges, the tool-call sequence (one letter per
  call) and, on the observed-confounder suite, whether T1 and T2 were tested
  given U and whether they ended up adjacent (None where a method makes no
  tool calls or its output has no edge list)
- The analyses follow the frozen plan (`configs/m4_plan.json`): curriculum
  vs none per suite, transfer to other sizes, families and shapes, the
  variance and relatives shortcuts, tool-pattern overfitting, confounding,
  and prediction vs structure

Results are organised as `runs[seed][graph]` lists of records, one list per
seed of a policy arm (methods have one "seed").

Import as:

import tukey_m4 as tm4
"""

import collections
import logging
import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import helpers.hdbg as hdbg
import tukey_baselines as tbasel
import tukey_benchmark as tbench
import tukey_env as tenv
import tukey_policy as tpolic
import tukey_rollout as troll
import tukey_scoring as tscore
import tukey_scripted as tscrip
import tukey_tools as ttools

_LOG = logging.getLogger(__name__)

# Budget large enough never to bind a scripted agent.
_UNLIMITED_BUDGET = 1_000_000
# One letter per tool in a call sequence.
_LETTER = {
    ttools.CI_TEST: "c",
    ttools.REGRESS: "r",
    ttools.LINGAM_DIR: "l",
    ttools.NONGAUSS: "n",
    ttools.VARIANCE: "v",
    ttools.MUTUAL_INFO: "m",
}
Records = List[Dict[str, Any]]


# #############################################################################
# Records
# #############################################################################


def _scalars(scores: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep the scalar entries of a score dictionary, with NaN as None.

    :param scores: score dictionary
    :return: JSON-ready scalars
    """
    out: Dict[str, Any] = {}
    for key, value in scores.items():
        if isinstance(value, (bool, np.bool_)):
            out[key] = bool(value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            number = float(value)
            out[key] = None if math.isnan(number) else number
        elif isinstance(value, str):
            out[key] = value
    return out


def _observed_confounder_info(
    inst: tenv.Instance, history: List[ttools.Action], edges: List[List[int]]
) -> Dict[str, bool]:
    """
    Describe how an agent handled an observed common cause U of T1 and T2.

    :param inst: instance of the `sklearn_confounder` family
    :param history: tool calls made
    :param edges: emitted edges
    :return: `tested_t1_t2_given_u` and `t1_t2_adjacent`
    """
    B = inst.truth.B
    sources = [k for k in range(B.shape[0]) if B[k].sum() == 2]
    hdbg.dassert_eq(
        len(sources), 1, "A confounder instance has exactly one confounder U"
    )
    u = sources[0]
    t1, t2 = (int(k) for k in np.flatnonzero(B[u]))
    tested = any(
        a.kind == ttools.CI_TEST and a.args[:2] == (t1, t2) and u in a.args[2:]
        for a in history
    )
    adjacent = any(sorted(edge) == [t1, t2] for edge in edges)
    info = {"tested_t1_t2_given_u": tested, "t1_t2_adjacent": adjacent}
    return info


def _record(
    scores: Dict[str, Any],
    edges: List[List[int]],
    history: List[ttools.Action],
    inst: tenv.Instance,
) -> Dict[str, Any]:
    """
    Build the record of one graph.

    :param scores: score dictionary
    :param edges: emitted edges `[parent, child]` (for a PDAG, both orders of
        an undirected pair)
    :param history: tool calls made
    :param inst: instance
    :return: record
    """
    record = _scalars(scores)
    record["seed"] = int(inst.seed)
    record["edges"] = [list(edge) for edge in edges]
    record["calls_seq"] = "".join(_LETTER[a.kind] for a in history)
    record["calls"] = float(len(history))
    if inst.cfg.family == "sklearn_confounder":
        record.update(_observed_confounder_info(inst, history, record["edges"]))
    return record


def play_policy(
    policy: tpolic.TukeyPolicy,
    config: Dict[str, Any],
    instances: List[tenv.Instance],
    b_match: Dict[int, float],
    budget_frac: float,
    *,
    masked_kinds: Tuple[str, ...] = (),
) -> Records:
    """
    Play a policy greedily on instances and score its greedy graphs.

    :param policy: policy in evaluation mode
    :param config: the policy's training configuration
    :param instances: instances (checked against their manifest)
    :param b_match: matched budget per number of variables
    :param budget_frac: fraction of the matched budget
    :param masked_kinds: tools the policy may not call
    :return: one record per instance
    """
    tasks = [
        troll.Task(
            inst.cfg,
            inst.seed,
            int(round(budget_frac * b_match[inst.cfg.n_nodes])),
        )
        for inst in instances
    ]
    episodes = troll.run_policy_episodes(
        policy,
        tasks,
        greedy=True,
        generator=torch.Generator().manual_seed(0),
        random_tools=bool(config.get("random_tools", False)),
        masked_kinds=masked_kinds,
        keep_states=False,
    )
    records: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
    groups = troll.group_by_nodes(episodes, lambda e: e.task.cfg.n_nodes)
    for positions in groups.values():
        batch = tpolic.stack_observations(
            [episodes[k].final_obs for k in positions], dtype=policy.dtype
        )
        with torch.no_grad():
            u, logits = policy.decoder_params_batch(batch)
        for row, k in enumerate(positions):
            B = tpolic.greedy_graph(u[row], logits[row])
            edges = [[int(i), int(j)] for i, j in np.argwhere(B == 1)]
            scores = episodes[k].env.submit_graph([tuple(e) for e in edges])
            records[k] = _record(
                scores, edges, episodes[k].final_evidence.history, instances[k]
            )
    return records  # type: ignore[return-value]


def run_method(
    method: str,
    params: Dict[str, Any],
    inst: tenv.Instance,
    *,
    budget: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run one non-learned method on one instance and build its record.

    :param method: `proto_scripted`, `scripted_tuned`, `scripted_plus` or a
        `tukey_baselines.BASELINES` name (a `_tuned` suffix is dropped)
    :param params: method parameters
    :param inst: instance
    :param budget: tool-call budget of a scripted agent (the episode ends
        when it is spent); None leaves it unlimited, as in every run of
        Milestones 2-4; classical methods have no tool budget
    :return: record (with `calls`: tool calls or CI tests run)
    """
    if method in ("proto_scripted", "scripted_tuned", "scripted_plus"):
        if method == "scripted_plus":
            agent = tscrip.ScriptedPlus(**params)
        else:
            agent = tscrip.ScriptedExpert(**params)
        env = tenv.TukeyEnv(
            inst.cfg, budget=_UNLIMITED_BUDGET if budget is None else budget
        )
        evidence, _ = env.reset(seed=inst.seed)
        while True:
            action = agent.next_action(evidence)
            evidence, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        edges = [list(edge) for edge in agent.emit_graph(evidence)]
        scores = env.submit_graph([tuple(e) for e in edges])
        record = _record(scores, edges, list(evidence.history), inst)
        if budget is not None:
            record["budget"] = budget
    else:
        output = tbasel.run_baseline(
            method.removesuffix("_tuned"),
            inst.d_train.to_numpy(),
            seed=inst.seed,
            params=params,
        )
        scores = tbasel.score_output(output, inst.truth)
        edges = []
        if output.kind != "pag":
            edges = [
                [int(i), int(j)] for i, j in np.argwhere(output.adjacency == 1)
            ]
        record = _record(scores, edges, [], inst)
        if "tested_t1_t2_given_u" in record:
            # A classical method makes no tool calls, and a PAG output has no
            # edge list here: the flags built from them were not measured.
            record["tested_t1_t2_given_u"] = None
            if output.kind == "pag":
                record["t1_t2_adjacent"] = None
        if output.kind == "pdag":
            # `edges` lists an undirected edge and a bidirected conflict alike
            # (both orders); the marks keep them apart.
            record["edge_marks"] = tscore.edge_marks(
                output.adjacency, output.bidirected
            )
        record["calls"] = float(scores["n_ci_tests"])
    return record


# #############################################################################
# Summaries
# #############################################################################


def graph_ids(runs: List[Records]) -> List[int]:
    """
    Return the graphs (instance seeds) that every run lists, in order.

    :param runs: `runs[seed][graph]` records
    :return: instance seeds, checked equal across runs
    """
    ids = [int(r["seed"]) for r in runs[0]] if runs else []
    for run in runs[1:]:
        hdbg.dassert_eq(
            [int(r["seed"]) for r in run], ids, "Runs list different graphs"
        )
    return ids


def dassert_same_graphs(*groups: List[Records]) -> None:
    """
    Check that paired results cover the same graphs in the same order.

    Called before records become arrays that are compared position by
    position.

    :param groups: `runs[seed][graph]` records of each side of a comparison
    """
    ids = [graph_ids(runs) for runs in groups]
    for other in ids[1:]:
        hdbg.dassert_eq(other, ids[0], "Paired results cover different graphs")


def graph_means(runs: List[Records], key: str) -> np.ndarray:
    """
    Average one key over seeds, graph by graph.

    :param runs: `runs[seed][graph]` records (all seeds on the same graphs)
    :param key: record key
    :return: per-graph means (NaN where every seed lacks the key)
    """
    graph_ids(runs)
    matrix = np.array(
        [
            [np.nan if r.get(key) is None else float(r[key]) for r in run]
            for run in runs
        ]
    )
    # A graph that no seed scored has a NaN mean; numpy warns about it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.nanmean(matrix, axis=0) if matrix.size else matrix
    return means


def paired_difference(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """
    Summarize per-graph differences `a - b` with a 95% bootstrap interval.

    :param a: per-graph values
    :param b: per-graph values on the same graphs (callers check the graphs
        with `dassert_same_graphs()` before building the arrays)
    :return: mean, interval and number of graphs with both values
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[np.isfinite(diff)]
    hdbg.dassert_lt(0, diff.size, "No graph has both values")
    low, high = tbench.bootstrap_ci(diff)
    summary = {
        "mean": float(diff.mean()),
        "ci": [low, high],
        "n_graphs": int(diff.size),
    }
    return summary


def suite_summary(runs: List[Records], keys: List[str]) -> Dict[str, Any]:
    """
    Average keys over seeds and graphs, and report each seed's mean.

    :param runs: `runs[seed][graph]` records
    :param keys: record keys
    :return: mean and per-seed means of each key present
    """
    summary: Dict[str, Any] = {"n_seeds": len(runs), "n_graphs": len(runs[0])}
    for key in keys:
        means = graph_means(runs, key)
        if np.all(np.isnan(means)):
            continue
        per_seed = []
        for run in runs:
            values = [float(r[key]) for r in run if r.get(key) is not None]
            per_seed.append(float(np.mean(values)) if values else None)
        summary[key] = {
            "mean": float(np.nanmean(means)),
            "per_seed": per_seed,
        }
    return summary


# #############################################################################
# Analyses of the frozen plan
# #############################################################################


def variance_shortcut(
    arm: Dict[str, List[Records]],
    reference: Dict[str, List[Records]],
    arm_masked: List[Records],
) -> Dict[str, Any]:
    """
    Test whether a policy trained on raw equal-variance data relies on variance.

    Criterion `variance_shortcut` of the frozen plan: a shortcut is reported
    when the policy calls `variance` routinely (in at least half of the
    raw-scale episodes) and its DAG-SHD rises from the raw to the randomly
    rescaled copies of the same graphs by at least 0.5 more than the
    reference policy's (trained on standardized data), with the 95% interval
    of that difference above 0.

    :param arm: `eqvar_raw` and `eqvar_rescaled` runs of the trained arm
    :param reference: the same suites for the reference policy
    :param arm_masked: the arm's `eqvar_raw` runs with `variance` masked
    :return: use rate, drops, their difference, masking effect and verdict
    """
    # The raw, rescaled and masked suites share their graphs by design.
    dassert_same_graphs(
        arm["eqvar_raw"],
        arm["eqvar_rescaled"],
        reference["eqvar_raw"],
        reference["eqvar_rescaled"],
        arm_masked,
    )
    raw = [r for run in arm["eqvar_raw"] for r in run]
    use_rate = float(np.mean(["v" in r["calls_seq"] for r in raw]))
    drop_arm = graph_means(arm["eqvar_rescaled"], "shd_dag") - graph_means(
        arm["eqvar_raw"], "shd_dag"
    )
    drop_ref = graph_means(reference["eqvar_rescaled"], "shd_dag") - graph_means(
        reference["eqvar_raw"], "shd_dag"
    )
    difference = paired_difference(drop_arm, drop_ref)
    report = {
        "variance_use_rate": use_rate,
        "routine_use": use_rate >= 0.5,
        "drop_arm": paired_difference(drop_arm, np.zeros_like(drop_arm)),
        "drop_reference": paired_difference(drop_ref, np.zeros_like(drop_ref)),
        "drop_difference": difference,
        "masking_effect": paired_difference(
            graph_means(arm_masked, "shd_dag"),
            graph_means(arm["eqvar_raw"], "shd_dag"),
        ),
    }
    report["shortcut"] = bool(
        report["routine_use"]
        and difference["mean"] >= 0.5
        and difference["ci"][0] > 0
    )
    return report


def relatives_agreement(
    runs: List[Records], relatives: Records, instances: List[tenv.Instance]
) -> Dict[str, Any]:
    """
    Measure how often a policy orients like sort-by-relatives where nothing can.

    On Gaussian standardized data only the equivalence class is identifiable,
    so on the edges left undirected in the true CPDAG an orientation agreeing
    with sort-by-relatives beyond chance (0.5) signals the relatives shortcut.

    :param runs: the policy's `runs[seed][graph]` records
    :param relatives: `rel_sort_regress` records on the same graphs
    :param instances: the graphs
    :return: agreement with sort-by-relatives and with the true DAG on
        reversible edges, each pooled over seeds with a bootstrap interval
    """
    ids = [int(inst.seed) for inst in instances]
    dassert_same_graphs(runs, [relatives])
    hdbg.dassert_eq(graph_ids(runs), ids, "Records and instances differ")
    agree, correct, counts = [], [], []
    for k, inst in enumerate(instances):
        cpdag = tscore.cpdag_from_dag(inst.truth.B)
        reversible = [
            (i, j)
            for i, j in np.argwhere(np.triu(cpdag, 1) & np.triu(cpdag.T, 1))
        ]
        rel_edges = {tuple(edge) for edge in relatives[k]["edges"]}
        n_agree = n_correct = n_shared = 0
        for run in runs:
            edges = {tuple(edge) for edge in run[k]["edges"]}
            for i, j in reversible:
                policy_dir = (i, j) in edges or (j, i) in edges
                rel_dir = (i, j) in rel_edges or (j, i) in rel_edges
                if not (policy_dir and rel_dir):
                    continue
                n_shared += 1
                n_agree += ((i, j) in edges) == ((i, j) in rel_edges)
                n_correct += ((i, j) in edges) == bool(inst.truth.B[i, j])
        agree.append(n_agree)
        correct.append(n_correct)
        counts.append(n_shared)
    agree_arr = np.array(agree, dtype=float)
    correct_arr = np.array(correct, dtype=float)
    counts_arr = np.array(counts, dtype=float)
    rng = np.random.default_rng(0)
    boot_agree, boot_correct = [], []
    for _ in range(10_000):
        idx = rng.integers(len(counts_arr), size=len(counts_arr))
        total = counts_arr[idx].sum()
        if total > 0:
            boot_agree.append(agree_arr[idx].sum() / total)
            boot_correct.append(correct_arr[idx].sum() / total)
    total = counts_arr.sum()
    report = {
        "n_edges": int(total),
        "agreement": float(agree_arr.sum() / total) if total else None,
        "agreement_ci": [
            float(np.percentile(boot_agree, 2.5)),
            float(np.percentile(boot_agree, 97.5)),
        ]
        if boot_agree
        else None,
        "accuracy_vs_truth": float(correct_arr.sum() / total) if total else None,
        "accuracy_ci": [
            float(np.percentile(boot_correct, 2.5)),
            float(np.percentile(boot_correct, 97.5)),
        ]
        if boot_correct
        else None,
    }
    report["shortcut"] = bool(
        report["agreement_ci"] is not None and report["agreement_ci"][0] > 0.5
    )
    return report


def reversible_orientation(
    runs: List[Records], instances: List[tenv.Instance]
) -> Dict[str, Any]:
    """
    Measure how often an agent orients unidentifiable edges like the truth.

    On edges left undirected in the true CPDAG the data cannot tell the two
    directions apart, so accuracy above 0.5 means the agent uses a regularity
    of the generator rather than of the data's distribution. Only edges the
    agent emits in one direction count (an undirected PDAG edge is not an
    orientation).

    :param runs: the agent's `runs[seed][graph]` records
    :param instances: the graphs
    :return: oriented edges pooled over seeds, accuracy and its bootstrap
        interval over graphs
    """
    hdbg.dassert_eq(
        graph_ids(runs),
        [int(inst.seed) for inst in instances],
        "Records and instances differ",
    )
    correct, counts = [], []
    for k, inst in enumerate(instances):
        cpdag = tscore.cpdag_from_dag(inst.truth.B)
        reversible = np.argwhere(np.triu(cpdag, 1) & np.triu(cpdag.T, 1))
        n_correct = n_oriented = 0
        for run in runs:
            edges = {tuple(edge) for edge in run[k]["edges"]}
            for i, j in reversible:
                forward, backward = (i, j) in edges, (j, i) in edges
                if forward == backward:
                    continue
                n_oriented += 1
                n_correct += forward == bool(inst.truth.B[i, j])
        correct.append(n_correct)
        counts.append(n_oriented)
    correct_arr = np.array(correct, dtype=float)
    counts_arr = np.array(counts, dtype=float)
    total = counts_arr.sum()
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(10_000):
        idx = rng.integers(len(counts_arr), size=len(counts_arr))
        if counts_arr[idx].sum() > 0:
            boot.append(correct_arr[idx].sum() / counts_arr[idx].sum())
    report = {
        "n_oriented": int(total),
        "accuracy": float(correct_arr.sum() / total) if total else None,
        "accuracy_ci": [
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)),
        ]
        if boot
        else None,
    }
    return report


def tool_shares(runs: List[Records]) -> Dict[str, Any]:
    """
    Count an agent's tool calls by tool.

    :param runs: `runs[seed][graph]` records (with `calls_seq`)
    :return: total calls and the share of each tool (letters of `_LETTER`)
    """
    counts: collections.Counter = collections.Counter()
    for run in runs:
        for record in run:
            counts.update(record["calls_seq"])
    total = sum(counts.values())
    names = {letter: kind for kind, letter in _LETTER.items()}
    report = {
        "n_calls": int(total),
        "shares": {
            names[letter]: count / total
            for letter, count in sorted(counts.items())
        }
        if total
        else {},
    }
    return report


def tool_patterns(runs: List[Records]) -> Dict[str, Any]:
    """
    Check whether a policy calls tools in a fixed order (Key Example 3).

    A predictor that knows only the step index guesses the most common tool at
    that step; accuracy of 0.9 or more marks a fixed sequence (criterion
    `fixed_sequence` of the frozen plan).

    :param runs: `runs[seed][graph]` records
    :return: step-only accuracy, distinct sequences and the verdict
    """
    sequences = [r["calls_seq"] for run in runs for r in run]
    by_step: Dict[int, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for sequence in sequences:
        for step, letter in enumerate(sequence):
            by_step[step][letter] += 1
    n_steps = sum(sum(counter.values()) for counter in by_step.values())
    n_hits = sum(counter.most_common(1)[0][1] for counter in by_step.values())
    accuracy = n_hits / n_steps if n_steps else None
    report = {
        "step_only_accuracy": accuracy,
        "distinct_sequences": len(set(sequences)) / max(1, len(sequences)),
        "mean_calls": float(np.mean([len(s) for s in sequences])),
        "fixed_sequence": bool(accuracy is not None and accuracy >= 0.9),
    }
    return report


def right_answer_wrong_graph(runs: List[Records]) -> Dict[str, Any]:
    """
    Count graphs that predict well but are structurally wrong.

    :param runs: `runs[seed][graph]` records
    :return: share with `pred_frac >= 0.95` and DAG-SHD of 3 or more, and the
        correlation of `pred_frac` with DAG-SHD
    """
    pairs = [
        (r["pred_frac"], r["shd_dag"])
        for run in runs
        for r in run
        if r.get("pred_frac") is not None and r.get("shd_dag") is not None
    ]
    hdbg.dassert_lt(0, len(pairs), "No record has both pred_frac and shd_dag")
    pred, shd = np.array(pairs).T
    report = {
        "n": len(pairs),
        "share": float(np.mean((pred >= 0.95) & (shd >= 3))),
        "corr_pred_frac_shd": float(np.corrcoef(pred, shd)[0, 1])
        if np.std(pred) > 0 and np.std(shd) > 0
        else None,
    }
    return report


# #############################################################################
# Real data
# #############################################################################


def play_on_data(
    agent: Any, x_train: np.ndarray, budget: int, *, toolset: str = "m3"
) -> Tuple[np.ndarray, int]:
    """
    Play an agent on training rows and return its graph and number of calls.

    :param agent: object with `next_action(evidence)` and `emit_graph(evidence)`
        (scripted agents and `tukey_policy.PolicyAgent`)
    :param x_train: training rows
    :param budget: tool budget
    :param toolset: the agent's tool set
    :return: emitted DAG adjacency and number of calls
    """
    evidence = ttools.Evidence(
        ttools.ToolCache(x_train), budget=budget, toolset=toolset
    )
    while evidence.budget_left > 0:
        action = agent.next_action(evidence)
        if action.kind == ttools.STOP:
            break
        evidence.record(action)
    B, _ = tscore.edges_to_adjacency(
        agent.emit_graph(evidence), x_train.shape[1]
    )
    return B, evidence.calls_used


def reference_agreement(
    A_hat: np.ndarray, B_ref: np.ndarray
) -> Dict[str, Optional[float]]:
    """
    Compare an output graph with a reference graph, which may be cyclic.

    Skeletons are compared as unordered pairs. An output edge i -> j on a
    reference pair is correctly oriented when the reference has i -> j (a
    reference 2-cycle accepts both directions); undirected output edges are
    not counted as oriented. The structural Hamming distance is reported only
    against an acyclic reference.

    :param A_hat: output adjacency (an undirected PDAG edge has both entries)
    :param B_ref: reference adjacency
    :return: edges, skeleton precision, recall and F1, shared adjacencies,
        oriented shared edges, orientation accuracy (correct / oriented),
        orientation coverage (oriented / shared) and SHD
    """
    skel_hat = np.triu((A_hat + A_hat.T) > 0, 1)
    skel_ref = np.triu((B_ref + B_ref.T) > 0, 1)
    tp = int((skel_hat & skel_ref).sum())
    n_hat, n_ref = int(skel_hat.sum()), int(skel_ref.sum())
    directed = (A_hat == 1) & (A_hat.T == 0)
    shared = directed & ((B_ref + B_ref.T) > 0)
    n_oriented = int(shared.sum())
    n_correct = int((shared & (B_ref == 1)).sum())
    shd = None
    if tscore.is_dag(B_ref):
        shd = float(
            tscore.shd_marks(
                tscore.marks_from_pdag(A_hat), tscore.marks_from_pdag(B_ref)
            )
        )
    report = {
        "n_edges": float(n_hat),
        "skeleton_precision": tp / n_hat if n_hat else None,
        "skeleton_recall": tp / n_ref if n_ref else None,
        "skeleton_f1": 2 * tp / (n_hat + n_ref) if n_hat + n_ref else None,
        "n_shared": float(tp),
        "n_oriented_shared": float(n_oriented),
        "orientation_accuracy": n_correct / n_oriented if n_oriented else None,
        "orientation_coverage": n_oriented / tp if tp else None,
        "shd": shd,
    }
    return report


def heldout_gain(
    B: np.ndarray, x_train: np.ndarray, x_test: np.ndarray
) -> float:
    """
    Compute the held-out log-likelihood gain of a DAG over the empty graph.

    :param B: DAG adjacency
    :param x_train: training rows
    :param x_test: test rows
    :return: gain in nats per sample (label-free)
    """
    m_train, m_test = tscore.get_moments(x_train), tscore.get_moments(x_test)
    ll, _ = tscore.pred_ll(B, m_train, m_test)
    ll_empty, _ = tscore.pred_ll(np.zeros_like(B), m_train, m_test)
    return float(ll - ll_empty)


def split_stability(graphs: List[np.ndarray]) -> Dict[str, float]:
    """
    Summarize how stable an agent's edges are across data splits.

    :param graphs: one adjacency per split
    :return: mean edge count, edges present in at least 80% of the splits
        (as adjacencies) and the mean frequency of the adjacencies found
    """
    skeletons = np.array(
        [np.triu((B + B.T) > 0, 1) for B in graphs], dtype=float
    )
    frequency = skeletons.mean(axis=0)
    found = frequency > 0
    report = {
        "mean_edges": float(skeletons.sum(axis=(1, 2)).mean()),
        "stable_edges": float((frequency >= 0.8).sum()),
        "mean_frequency": float(frequency[found].mean()) if found.any() else 0.0,
    }
    return report


def transfer_drops(
    tables: Dict[str, Dict[str, Dict[str, Any]]], *, base_suite: str = "main"
) -> Dict[str, Dict[str, float]]:
    """
    Compute each agent's mean score on every suite minus its main-suite mean.

    The suites hold different graphs, so these are differences of independent
    means, not paired differences: no graph matching applies.

    :param tables: `tables[suite][agent]` from `suite_summary()`
    :param base_suite: suite the drops are measured from
    :return: `drops[agent][suite]` for the suites with a combined score
    """
    drops: Dict[str, Dict[str, float]] = {}
    for agent, base in tables.get(base_suite, {}).items():
        if "score" not in base:
            continue
        for suite, by_agent in tables.items():
            summary = by_agent.get(agent, {})
            if suite == base_suite or "score" not in summary:
                continue
            drops.setdefault(agent, {})[suite] = (
                summary["score"]["mean"] - base["score"]["mean"]
            )
    return drops
