"""
Notebook helpers for `tukey.API.ipynb` and `tukey.example.ipynb`
(Milestones 1-4).

The notebooks call these functions instead of holding logic inline, so each
notebook cell stays one task with one visible outcome. Functions of the API
notebook are named `cell<part>_<id>_*`, those of the example notebook
`example_cell<part>_<id>_*`.

Import as:

import tukey_utils as utils
"""

import collections
import hashlib
import importlib.metadata
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import torch

import helpers.hdbg as hdbg
import helpers.hgraphviz as hgraphv
import helpers.hnotebook as hnotebo
import tukey_baselines as tbasel
import tukey_env as tenv
import tukey_features as tfeat
import tukey_m4 as tm4
import tukey_policy as tpolic
import tukey_real_data as treal
import tukey_scoring as tscore
import tukey_scripted as tscrip
import tukey_sets as tsets
import tukey_tools as ttools

_LOG = logging.getLogger(__name__)

# Resolution of the notebook figures: small enough for the repository's file
# size limit (500 KB) with every figure embedded.
_DPI = 60
# The generator gallery uses less, to keep the example notebook under 500 KB.
_GALLERY_DPI = 52


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Cell 1.1: Environment check
# #############################################################################


# Packages whose versions the notebooks report, in display order.
_REPORTED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "networkx",
    "causal-learn",
    "lingam",
    "CausalDisco",
    "pgmpy",
    "torch",
)


def cell1_1_get_package_versions(
    *, packages: Tuple[str, ...] = _REPORTED_PACKAGES
) -> pd.DataFrame:
    """
    Report the installed version of each package the project depends on.

    :param packages: distribution names to look up
        - Default: the project's pinned scientific stack
    :return: one row per package with columns `package` and `version`
    """
    rows = []
    for package in packages:
        # Read the version from the installed distribution metadata.
        version = importlib.metadata.version(package)
        rows.append({"package": package, "version": version})
    versions = pd.DataFrame(rows)
    return versions


# #############################################################################
# Cell 2.1: Configure and sample an instance
# #############################################################################


def cell2_1_describe_instance(inst: tenv.Instance) -> pd.DataFrame:
    """
    Summarize an instance's settings and identifiable target.

    :param inst: sampled instance
    :return: one row: size, family, noise, mechanism, target class and reason
    """
    row = {
        "n_nodes": inst.cfg.n_nodes,
        "n_edges": int(inst.truth.B.sum()),
        "family": inst.cfg.family,
        "noise": inst.noise_families[0],
        "mechanism": inst.mechanism,
        "target_class": inst.truth.target_class,
        "target_reason": inst.target_reason,
        "n_train": len(inst.d_train),
        "n_test": len(inst.d_test),
    }
    return pd.DataFrame([row])


# #############################################################################
# Cell 2.2: Plot the hidden graph
# #############################################################################


def _to_digraph(B: np.ndarray) -> nx.DiGraph:
    """
    Convert an adjacency matrix to a graph with nodes `x0`, `x1`, ...

    :param B: adjacency, `B[i, j] = 1` for x_i -> x_j
    :return: directed graph
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(f"x{k}" for k in range(B.shape[0]))
    graph.add_edges_from((f"x{i}", f"x{j}") for i, j in np.argwhere(B != 0))
    return graph


def cell2_2_plot_graph(
    B: np.ndarray, title: str, *, figsize: Tuple[int, int] = (4, 4)
) -> None:
    """
    Plot a DAG with the course's causal-DAG style.

    :param B: adjacency, `B[i, j] = 1` for x_i -> x_j
    :param title: plot title
    :param figsize: figure size in inches
    """
    hgraphv.plot_causal_dag(_to_digraph(B), title, figsize=figsize)
    plt.show()


# #############################################################################
# Cell 2.3: Score candidate graphs
# #############################################################################


def _reverse_edge(B: np.ndarray, *, covered: bool) -> np.ndarray:
    """
    Reverse the first edge of the requested kind, keeping the graph acyclic.

    Edge i -> j is covered when the parents of j are the parents of i plus i;
    reversing a covered edge keeps the Markov equivalence class (Chickering
    1995), reversing any other edge changes it.

    :param B: DAG adjacency
    :param covered: reverse a covered edge (True) or an uncovered one (False)
    :return: DAG with one edge reversed
    """
    for i, j in np.argwhere(B != 0):
        parents_i = set(np.flatnonzero(B[:, i]))
        parents_j = set(np.flatnonzero(B[:, j]))
        if (parents_j == parents_i | {i}) != covered:
            continue
        candidate = B.copy()
        candidate[i, j], candidate[j, i] = 0, 1
        if tscore.is_dag(candidate):
            return candidate
    # Returning `B` unchanged would mislabel the true graph as a reversal.
    kind = "covered" if covered else "uncovered"
    raise ValueError(f"No {kind} edge of this graph can be reversed")


def cell2_3_score_candidates(inst: tenv.Instance) -> pd.DataFrame:
    """
    Score G*, the empty graph and a few edits of G* against the instance.

    :param inst: sampled instance
    :return: one row per candidate with the main score keys
    """
    B = inst.truth.B
    B_true_reversed = B.T.copy()
    candidates = {
        "G* (the answer)": B,
        "empty graph": np.zeros_like(B),
        "covered edge reversed": _reverse_edge(B, covered=True),
        "uncovered edge reversed": _reverse_edge(B, covered=False),
        "all edges reversed": B_true_reversed,
        "complete order": np.triu(np.ones_like(B), 1),
    }
    rows = []
    for name, B_hat in candidates.items():
        scores = tscore.score_graph(B_hat, inst.truth, legacy=False)
        rows.append(
            {
                "candidate": name,
                "score": round(scores["score"], 3) + 0.0,
                "shd_target": scores["shd_target"],
                "shd_dag": scores["shd_dag"],
                "shd_cpdag": scores["shd_cpdag"],
                "pred_frac": round(scores["pred_frac"], 3),
            }
        )
    return pd.DataFrame(rows)


# #############################################################################
# Cell 3.1: Call each tool once
# #############################################################################


def cell3_1_call_each_tool(
    evidence: ttools.Evidence, i: int, j: int, k: int
) -> pd.DataFrame:
    """
    Call every tool once on variables i, j (and k as conditioning variable).

    :param evidence: evidence of a reset environment, with budget for 5 calls
    :param i: first variable
    :param j: second variable
    :param k: conditioning variable of the CI test
    :return: one row per call with its result
    """
    actions = [
        ttools.ci_test_action(i, j, (k,)),
        ttools.regress_action(j, (i,)),
        ttools.Action(ttools.LINGAM_DIR, (min(i, j), max(i, j))),
        ttools.Action(ttools.NONGAUSS, (i,)),
        ttools.Action(ttools.VARIANCE, (i,)),
    ]
    rows = []
    for action in actions:
        result = evidence.record(action)
        summary = ", ".join(
            f"{key}={value:.3g}" for key, value in result.items()
        )
        rows.append(
            {"tool": action.kind, "args": action.args, "result": summary}
        )
    return pd.DataFrame(rows)


# #############################################################################
# Cell 3.3: Compare baselines on one instance
# #############################################################################


def cell3_3_compare_baselines(inst: tenv.Instance) -> pd.DataFrame:
    """
    Run every baseline on one instance and score it.

    :param inst: sampled instance
    :return: one row per baseline
    """
    rows = []
    # FCI outputs a PAG, which has no combined score; it is the reference for
    # hidden confounders (Milestone 4), not for this instance.
    for name in [name for name in tbasel.BASELINES if name != "fci"]:
        output = tbasel.run_baseline(name, inst.d_train.to_numpy(), seed=0)
        scores = tbasel.score_output(output, inst.truth)
        rows.append(
            {
                "baseline": name,
                "output": output.kind,
                "score": round(scores["score"], 3) + 0.0,
                "shd_target": scores["shd_target"],
                "seconds": round(output.seconds, 3),
            }
        )
    return pd.DataFrame(rows)


# #############################################################################
# Cell 4.1: What a policy reads and can do
# #############################################################################


def cell4_1_describe_policy(
    policy: tpolic.TukeyPolicy, n_nodes: int
) -> pd.DataFrame:
    """
    Count a policy's input features, candidate calls and parameters.

    :param policy: policy
    :param n_nodes: number of variables
    :return: one row per quantity
    """
    actions, _ = policy.candidates(n_nodes)
    counts = collections.Counter(action.kind for action in actions)
    rows: List[Tuple[str, Any]] = [
        ("tool set", policy.toolset),
        ("node features", len(tfeat.NODE_FEATURES)),
        ("pair features", len(tfeat.pair_features(policy.toolset))),
        ("global features", len(tfeat.GLOBAL_FEATURES)),
    ]
    rows += [
        (f"candidates: {kind}", count) for kind, count in sorted(counts.items())
    ]
    rows.append(("parameters", sum(p.numel() for p in policy.parameters())))
    return pd.DataFrame(rows, columns=["quantity", "value"])


# #############################################################################
# Cell 4.2: Play a trained policy on one instance
# #############################################################################


def _play_greedy(
    policy: tpolic.TukeyPolicy, inst: tenv.Instance, budget: int
) -> Tuple[tpolic.PolicyAgent, ttools.Evidence]:
    """
    Play a policy's greedy tool calls on an instance's training rows.

    :param policy: policy
    :param inst: instance
    :param budget: tool budget
    :return: the agent and the final evidence
    """
    agent = tpolic.PolicyAgent(policy, greedy=True)
    evidence = ttools.Evidence(
        ttools.ToolCache(inst.d_train.to_numpy()),
        budget=budget,
        toolset=policy.toolset,
    )
    while evidence.budget_left > 0:
        action = agent.next_action(evidence)
        if action.kind == ttools.STOP:
            break
        evidence.record(action)
    return agent, evidence


def _play_and_score(
    policy: tpolic.TukeyPolicy, inst: tenv.Instance, budget: int
) -> Tuple[ttools.Evidence, Dict[str, Any]]:
    """
    Play a policy greedily on one instance and score its greedy graph.

    :param policy: policy
    :param inst: instance
    :param budget: tool budget
    :return: the final evidence and the scores of the emitted graph
    """
    agent, evidence = _play_greedy(policy, inst, budget)
    B, _ = tscore.edges_to_adjacency(
        agent.emit_graph(evidence), inst.cfg.n_nodes
    )
    scores = tscore.score_graph(B, inst.truth, legacy=False)
    return evidence, scores


def cell4_2_play_policy(
    policy: tpolic.TukeyPolicy, inst: tenv.Instance, budget: int
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Play a policy greedily on one instance and score its greedy graph.

    :param policy: policy
    :param inst: instance
    :param budget: tool budget
    :return: the calls in order, and the scores of the emitted graph
    """
    evidence, scores = _play_and_score(policy, inst, budget)
    calls = pd.DataFrame(
        [
            {"step": k + 1, "tool": action.kind, "args": action.args}
            for k, action in enumerate(evidence.history)
        ]
    )
    return calls, scores


# #############################################################################
# Cell 4.3: Sample graphs from the decoder
# #############################################################################


def cell4_3_sample_graphs(
    policy: tpolic.TukeyPolicy,
    inst: tenv.Instance,
    budget: int,
    *,
    n_samples: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Sample graphs from the decoder at the end of a greedy episode.

    Each sample draws a causal order, then edges along it, so every graph is
    acyclic and the joint log-probability of the order and the graph is exact
    (not the graph's marginal probability, which would sum over orders).

    :param policy: policy
    :param inst: instance
    :param budget: tool budget
    :param n_samples: graphs to sample
    :param seed: seed of the sampler
    :return: one row per sampled graph and one for the greedy graph
    """
    _, evidence = _play_greedy(policy, inst, budget)
    with torch.no_grad():
        u, logits = policy.decoder_params(tfeat.featurize(evidence))
        orders, graphs = tpolic.sample_graphs(
            u, logits, n_samples, torch.Generator().manual_seed(seed)
        )
        log_probs = tpolic.order_edge_log_prob(u, logits, orders, graphs)
    candidates = [(f"sample {k}", graphs[k].numpy()) for k in range(n_samples)]
    candidates.append(("greedy", tpolic.greedy_graph(u, logits)))
    rows = []
    for k, (name, B) in enumerate(candidates):
        scores = tscore.score_graph(B, inst.truth, legacy=False)
        rows.append(
            {
                "graph": name,
                "edges": int(B.sum()),
                "acyclic": tscore.is_dag(B),
                "log_prob": round(float(log_probs[k]), 2)
                if k < n_samples
                else None,
                "score": round(scores["score"], 3) + 0.0,
                "shd_target": scores["shd_target"],
            }
        )
    return pd.DataFrame(rows)


# #############################################################################
# Cell 4.4: The tool budget on one instance
# #############################################################################


def cell4_4_budget_curve(
    policy: tpolic.TukeyPolicy,
    inst: tenv.Instance,
    b_match: float,
    fractions: List[float],
) -> pd.DataFrame:
    """
    Play a policy on one instance at several fractions of the matched budget.

    :param policy: policy
    :param inst: instance
    :param b_match: matched budget for the instance's size
    :param fractions: fractions of the matched budget
    :return: one row per fraction with the calls used and the scores
    """
    rows = []
    for fraction in fractions:
        budget = int(round(fraction * b_match))
        evidence, scores = _play_and_score(policy, inst, budget)
        rows.append(
            {
                "budget_fraction": fraction,
                "budget": budget,
                "calls_used": evidence.calls_used,
                "score": round(scores["score"], 3) + 0.0,
                "shd_target": scores["shd_target"],
            }
        )
    return pd.DataFrame(rows)


# #############################################################################
# Cell 5.1: The mutual-information tool
# #############################################################################


def _independent_pairs(B: np.ndarray) -> List[Tuple[int, int]]:
    """
    List the pairs a DAG makes independent: no common ancestor.

    :param B: DAG adjacency
    :return: pairs `(a, b)`, `a < b`, where neither is an ancestor of the other
        and no node is an ancestor of both
    """
    n_nodes = B.shape[0]
    # `reach[c, v]`: c is an ancestor of v, or c is v.
    reach = np.eye(n_nodes, dtype=bool) | (B == 1)
    for _ in range(n_nodes):
        reach = reach | ((reach.astype(int) @ reach.astype(int)) > 0)
    pairs = [
        (a, b)
        for a in range(n_nodes)
        for b in range(a + 1, n_nodes)
        if not (reach[:, a] & reach[:, b]).any()
    ]
    return pairs


def cell5_1_mutual_info_example(*, max_seed: int = 100) -> pd.DataFrame:
    """
    Compare correlation and mutual information on a quadratic edge.

    Samples `nonlinear` graphs until one uses the bounded quadratic mechanism,
    then calls `mutual_info` (Milestone 4 tool set) on one of its edges and on
    a pair the graph makes independent.

    :param max_seed: seeds tried
    :return: one row per pair: |r|, mutual information and its excess over a
        Gaussian pair with the same correlation (nats)
    """
    cfg = tenv.GraphConfig(n_nodes=6, n_edges=5, family="nonlinear")
    inst = None
    for seed in range(max_seed):
        candidate = tenv.sample_instance(cfg, seed)
        if candidate.mechanism == "quadratic":
            inst = candidate
            break
    assert inst is not None, "No quadratic graph among the seeds tried"
    evidence = ttools.Evidence(
        ttools.ToolCache(inst.d_train.to_numpy()), budget=10, toolset="m4"
    )
    edge = tuple(int(v) for v in np.argwhere(inst.truth.B == 1)[0])
    pairs = [("edge (quadratic)", edge)]
    independent = _independent_pairs(inst.truth.B)
    if independent:
        pairs.append(("independent pair", independent[0]))
    rows = []
    for kind, (a, b) in pairs:
        action = ttools.Action(ttools.MUTUAL_INFO, (min(a, b), max(a, b)))
        result = evidence.record(action)
        rows.append(
            {
                "pair": kind,
                "variables": (a, b),
                "abs_r": abs(float(evidence.corr[a, b])),
                "mi": result["mi"],
                "mi_excess": result["mi_excess"],
            }
        )
    return pd.DataFrame(rows).round(3)


# #############################################################################
# Cell 5.2: A hidden confounder and its PAG
# #############################################################################


# PAG-compatible measures shown for each answer.
_PAG_KEYS = (
    "confounded_adjacent",
    "confounded_directed",
    "pag_adj_precision",
    "pag_adj_recall",
    "pag_contradictions",
    "shd_pag",
)


def cell5_2_hidden_confounder(*, seed: int = 0) -> Tuple[str, pd.DataFrame]:
    """
    Score three answers on a hidden-confounder instance.

    U causes T1 and T2 and is not observed, so the observed data identify a
    PAG with `T1 o-o T2` (variant a): keeping the pair adjacent is correct,
    directing it claims more than the data show, and dropping it is wrong.

    :param seed: instance seed
    :return: the true marks of the confounded pair, and one row per answer
        (a DAG with T1 -> T2, the empty graph, FCI's PAG) with the measures
        defined for it
    """
    cfg = tsets.TASKS["confounder_hidden_a_6"](seed)
    inst = tenv.sample_instance(cfg, seed)
    t1, t2 = inst.truth.confounded[0]
    symbol = {
        tscore.PAG_TAIL: "-",
        tscore.PAG_ARROW: ">",
        tscore.PAG_CIRCLE: "o",
    }
    left = {"-": "-", ">": "<", "o": "o"}[symbol[int(inst.truth.pag[t1, t2])]]
    right = symbol[int(inst.truth.pag[t2, t1])]
    marks = f"x{t1} {left}-{right} x{t2}"
    n_nodes = cfg.n_nodes
    directed = np.zeros((n_nodes, n_nodes), dtype=int)
    directed[t1, t2] = 1
    answers = [
        ("DAG with T1 -> T2", tscore.score_graph(directed, inst.truth)),
        (
            "empty graph",
            tscore.score_graph(np.zeros_like(directed), inst.truth),
        ),
        (
            "FCI (a PAG)",
            tbasel.score_output(
                tbasel.run_baseline("fci", inst.d_train.to_numpy()), inst.truth
            ),
        ),
    ]
    rows = [
        {"answer": name, **{k: scores[k] for k in _PAG_KEYS if k in scores}}
        for name, scores in answers
    ]
    return marks, pd.DataFrame(rows).round(3)


# #############################################################################
# Example notebook, Cell 1.2: Gallery of hidden graphs
# #############################################################################


def example_cell1_2_plot_gallery(
    *, seed: int = 0, figsize: Tuple[float, float] = (14.0, 3.5)
) -> None:
    """
    Plot one hidden graph per topology, with its identifiable target.

    :param seed: instance seed shared by the panels
    :param figsize: figure size in inches
    """
    configs = {
        "Erdos-Renyi": tenv.GraphConfig(n_nodes=8, n_edges=10),
        "scale-free": tenv.GraphConfig(
            n_nodes=8, n_edges=10, topology="scale_free"
        ),
        "star": tenv.GraphConfig(n_nodes=5, n_edges=4, topology="star"),
        "layered": tenv.GraphConfig(n_nodes=9, n_edges=10, topology="layered"),
    }
    _, axes = plt.subplots(1, len(configs), figsize=figsize, dpi=_GALLERY_DPI)
    for ax, (name, cfg) in zip(axes, configs.items()):
        inst = tenv.sample_instance(cfg, seed)
        title = f"{name}\ntarget: {inst.truth.target_class}"
        hgraphv.plot_causal_dag(_to_digraph(inst.truth.B), title, ax=ax)
    plt.tight_layout()
    plt.show()


# #############################################################################
# Example notebook, Cell 1.3: Sortability per family
# #############################################################################


def example_cell1_3_load_sortability(
    path: str = "results/m1/sortability.json",
) -> pd.DataFrame:
    """
    Load the M1 sortability report as one row per family.

    :param path: committed result file
    :return: edge-definition sortabilities on raw and standardized data, and
        the var-sort-regress minus random-order SHD on standardized data
    """
    report = _load_json(path)
    rows = []
    for family, values in report.items():
        test = values["var_minus_random_shd"]
        rows.append(
            {
                "family": family,
                "var_raw": values["raw_var_edges"]["mean"],
                "var_std": values["std_var_edges"]["mean"],
                "r2": values["raw_r2_edges"]["mean"],
                "rel_oracle": values["raw_rel_oracle_edges"]["mean"],
                "rel_empirical": values["raw_rel_emp_edges"]["mean"],
                "var_sort_minus_random_shd": test["mean"],
                "holm_p": test["holm_p"],
            }
        )
    return pd.DataFrame(rows).round(3)


def example_cell1_3_plot_sortability(
    table: pd.DataFrame, *, figsize: Tuple[float, float] = (11.0, 3.5)
) -> None:
    """
    Plot raw and standardized variance and relatives sortability per family.

    :param table: output of `example_cell1_3_load_sortability()`
    :param figsize: figure size in inches
    """
    columns = {
        "var_raw": "variance, raw",
        "var_std": "variance, standardized",
        "rel_oracle": "relatives (oracle)",
    }
    long = table.melt(
        id_vars="family", value_vars=list(columns), var_name="score"
    )
    long["score"] = long["score"].map(columns)
    _, ax = plt.subplots(figsize=figsize, dpi=_DPI)
    sns.barplot(data=long, x="family", y="value", hue="score", ax=ax)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_ylabel("sortability (edges)")
    ax.set_xlabel("")
    ax.set_title("1 = the score reveals the causal order, 0.5 = random guess")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), title="score")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()


def _load_json(path: str) -> Dict[str, Any]:
    """
    Read a JSON result file.

    :param path: file path
    :return: its content
    """
    with open(path) as file:
        content = json.load(file)
    return content


# #############################################################################
# Example notebook, Cell 2.1: The M2 baseline table
# #############################################################################


def _corrected_pc_calls(
    path: str, *, corrections: str = "results/post_audit/pc_ci_counts.json"
) -> Dict[str, float]:
    """
    Read the corrected PC test counts of one result file.

    The audited files stored counts that include 3 metadata entries of
    causal-learn's p-value cache (field `definitions` of the corrections
    file). A correction applies only to a file whose SHA-256 the corrections
    record (field `sources`), whatever the spelling of its path; any other
    file keeps its own counts.

    :param path: result file
    :param corrections: post-audit corrections of the PC counts
    :return: corrected count by JSON path (e.g., "/table/D/pc/calls"); empty
        for a file the audit did not correct
    """
    content = _load_json(corrections)
    with open(path, "rb") as file:
        sha256 = hashlib.sha256(file.read()).hexdigest()
    sources = [s["path"] for s in content["sources"] if s["sha256"] == sha256]
    if sources:
        corrected = {
            v["path"]: v["new"]
            for v in content["values"]
            if v["file"] == sources[0]
        }
        hdbg.dassert(corrected, "No PC-count correction recorded for '%s'", path)
    else:
        # `tukey_benchmark.run_method()` stores the distinct CI tests, so a
        # table regenerated by `tukey_results.py` needs no correction.
        _LOG.warning(
            "'%s' is not a file the PC-count audit corrected: its PC counts "
            "are shown as stored (tables written by the current code count "
            "distinct CI tests only)",
            path,
        )
        corrected = {}
    return corrected


def example_cell2_1_load_m2_table(
    setting: str, path: str = "results/m2/table_summary.json"
) -> pd.DataFrame:
    """
    Load one setting of the M2 table, best mean score first.

    PC's `calls` are its distinct CI tests; in the audited file they are
    corrected (`_corrected_pc_calls()`).

    :param setting: M2 setting (`A0`, ..., `H`)
    :param path: committed result file
    :return: one row per method
    """
    table = _load_json(path)["table"][setting]
    corrected = _corrected_pc_calls(path)
    rows = []
    for method, summary in table.items():
        low, high = summary["score_ci"]
        calls_path = f"/table/{setting}/{method}/calls"
        rows.append(
            {
                "method": method,
                "score": summary["score"],
                "score_ci": f"[{low:.3f}, {high:.3f}]",
                "shd_target": summary["shd_target"],
                "exact_recovery": summary["exact_recovery"],
                "calls": corrected.get(calls_path, summary["calls"]),
            }
        )
    frame = pd.DataFrame(rows).sort_values("score", ascending=False)
    return frame.round(3).reset_index(drop=True)


def example_cell2_2_plot_m2_heatmap(
    path: str = "results/m2/table_summary.json",
    *,
    figsize: Tuple[float, float] = (9.0, 5.0),
) -> None:
    """
    Plot the mean combined score of every method with a combined score, in
    every setting.

    :param path: committed result file
    :param figsize: figure size in inches
    """
    table = _load_json(path)["table"]
    scores = pd.DataFrame(
        {
            setting: {method: s["score"] for method, s in methods.items()}
            for setting, methods in table.items()
        }
    )
    scores = scores.loc[scores.mean(axis=1).sort_values(ascending=False).index]
    _, ax = plt.subplots(figsize=figsize, dpi=_DPI)
    sns.heatmap(
        scores, annot=True, fmt=".2f", cmap="viridis", vmin=-1, vmax=0, ax=ax
    )
    ax.set_title(
        "Mean combined score (0 = G*, -1 = empty graph), 200 graphs each"
    )
    ax.set_xlabel("setting")
    plt.tight_layout()
    plt.show()


# #############################################################################
# Example notebook, Part 3: Milestone 3 results
# #############################################################################


def example_cell3_1_load_m3_comparisons(path: str) -> pd.DataFrame:
    """
    Tabulate the main policy against every comparator of a confirmatory report.

    PC's calls are its distinct CI tests; in the audited file they are
    corrected (`_corrected_pc_calls()`).

    :param path: summary written by `tukey_eval.py confirmatory`
    :return: one row per comparator and set: both means, the paired
        difference with its interval, and the favourable seeds
    """
    with open(path) as file:
        summary = json.load(file)
    corrected = _corrected_pc_calls(path)
    reports = {
        f"{summary['plan']['primary']['set']}/primary": summary["primary"]
    }
    reports.update(summary["secondary"])
    rows = []
    for name, report in reports.items():
        set_name, comparator = name.split("/")
        if comparator == "primary":
            comparator = report["reference"] + " (primary)"
        low, high = report["score_diff_ci"]
        rows.append(
            {
                "set": set_name,
                "comparator": comparator,
                "comparator_score": report["reference_score"],
                "policy_score": report["policy_score"],
                "score_diff": report["score_diff"],
                "score_diff_ci": f"[{low:.3f}, {high:.3f}]",
                "shd_diff": report["shd_diff"],
                "seeds_favourable": report["seeds_favourable_on_both"],
                "comparator_calls": corrected.get(
                    f"/secondary/{name}/reference_calls",
                    report["reference_calls"],
                ),
                "policy_calls": report["policy_calls"],
            }
        )
    return pd.DataFrame(rows).round(3)


def example_cell3_2_plot_m3_differences(
    table: pd.DataFrame, *, figsize: Optional[Tuple[float, float]] = None
) -> None:
    """
    Plot the policy's score difference to each comparator with its interval.

    :param table: output of `example_cell3_1_load_m3_comparisons()`
    :param figsize: figure size in inches; by default 8 wide and 0.4 per
        comparator high
    """
    if figsize is None:
        figsize = (8.0, 0.4 * len(table) + 1.5)
    bounds = table["score_diff_ci"].str.strip("[]").str.split(", ", expand=True)
    low = bounds[0].astype(float)
    high = bounds[1].astype(float)
    labels = table["set"] + " / " + table["comparator"]
    _, ax = plt.subplots(figsize=figsize, dpi=_DPI)
    y = np.arange(len(table))
    ax.errorbar(
        table["score_diff"],
        y,
        xerr=[table["score_diff"] - low, high - table["score_diff"]],
        fmt="o",
        capsize=3,
    )
    ax.axvline(0.0, color="grey", linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("policy minus comparator, combined score (95% interval)")
    plt.tight_layout()
    plt.show()


def example_cell3_3_plot_budget_curve(
    path: str, *, figsize: Tuple[float, float] = (10.0, 3.5)
) -> None:
    """
    Plot the main policy's score and calls against the budget fraction.

    :param path: summary written by `tukey_eval.py confirmatory`
    :param figsize: figure size in inches
    """
    with open(path) as file:
        summary = json.load(file)
    curve = pd.DataFrame(summary["budget_curve"])
    reference = summary["primary"]["reference_score"]
    _, axes = plt.subplots(1, 2, figsize=figsize, dpi=_DPI)
    axes[0].plot(
        curve["budget_frac"], curve["score"], marker="o", label="policy"
    )
    axes[0].axhline(
        reference, color="grey", linestyle="--", label="prototype rule"
    )
    axes[0].set_xlabel("fraction of the matched budget")
    axes[0].set_ylabel("mean combined score")
    axes[0].legend()
    axes[1].plot(curve["budget_frac"], curve["calls"], marker="o")
    axes[1].set_xlabel("fraction of the matched budget")
    axes[1].set_ylabel("mean tool calls")
    plt.tight_layout()
    plt.show()


def example_cell3_4_load_m3_ablations(paths: Dict[str, str]) -> pd.DataFrame:
    """
    Tabulate development comparisons of training variants on validation graphs.

    :param paths: variant name to a report of `tukey_eval.py m3_dev`
    :return: one row per variant: its score and the difference to the
        prototype's rule with the interval
    """
    rows = []
    for name, path in paths.items():
        with open(path) as file:
            report = json.load(file)
        low, high = report["score_diff_ci"]
        rows.append(
            {
                "variant": name,
                "seeds": report["n_seeds"],
                "score": report["policy_score"],
                "rule_score": report["reference_score"],
                "score_diff": report["score_diff"],
                "score_diff_ci": f"[{low:.3f}, {high:.3f}]",
                "shd_diff": report["shd_diff"],
                "calls": report["policy_calls"],
            }
        )
    return pd.DataFrame(rows).round(3)


def example_cell3_5_load_curves(
    path: str, arms: Dict[str, str], tags: List[str]
) -> pd.DataFrame:
    """
    Tabulate validation learning curves of training arms at equal updates.

    :param path: report written by `tukey_eval.py m3_curves`
    :param arms: arm name in the report to the label shown
    :param tags: evaluation tags to show, in order (e.g., "after_B", "C_100")
    :return: one row per tag, one column per arm: the mean score over seeds
    """
    with open(path) as file:
        curves = json.load(file)
    table = pd.DataFrame(
        {
            label: [curves[arm][tag]["score"] for tag in tags]
            for arm, label in arms.items()
        },
        index=tags,
    )
    return table.round(3)


# #############################################################################
# Example notebook, Part 4: Milestone 4 results (shared helpers)
# #############################################################################


# Agents of the M4 reports in display order: policy arms, then methods.
_M4_AGENTS = (
    "m3",
    "curriculum",
    "no_curriculum",
    "eqvar_raw",
    "eqvar_raw_masked",
    "proto_scripted",
    "scripted_plus",
    "pc",
    "ges",
    "direct_lingam",
    "rel_sort_regress",
    "fci",
)
# Agents that call tools (the policy arms and the scripted rules).
_TOOL_AGENTS = (
    "m3",
    "curriculum",
    "no_curriculum",
    "eqvar_raw",
    "eqvar_raw_masked",
    "proto_scripted",
    "scripted_plus",
)
# Confounder suites and the measures reported on them.
_CONFOUNDER_SUITES = (
    "conf_observed",
    "conf_hidden_a",
    "conf_hidden_b",
    "conf_hidden_c",
)
_CONFOUNDER_KEYS = (
    "t1_t2_adjacent",
    "tested_t1_t2_given_u",
    "shd_cpdag",
    "confounded_adjacent",
    "confounded_directed",
    "pag_adj_precision",
    "pag_adj_recall",
    "pag_contradictions",
    "shd_pag",
)


def _format_ci(ci: List[float]) -> str:
    """
    Format a 95% interval for a table.

    :param ci: lower and upper bound
    :return: "[low, high]" with 3 decimals
    """
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _arm_of(name: str) -> str:
    """
    Map a seeded policy name to its arm, leaving method names unchanged.

    :param name: e.g., "curriculum_s2" or "pc"
    :return: e.g., "curriculum" or "pc"
    """
    base, _, seed = name.rpartition("_s")
    arm = base if base and seed.isdigit() else name
    return arm


def _agent_columns(columns: List[str]) -> List[str]:
    """
    Order agent names as in `_M4_AGENTS`, unknown names last.

    :param columns: agent names
    :return: ordered names
    """
    known = [agent for agent in _M4_AGENTS if agent in columns]
    ordered = known + [agent for agent in columns if agent not in known]
    return ordered


# #############################################################################
# Example notebook, Cells 4.1-4.5: generalization and curriculum
# #############################################################################


def example_cell4_1_load_m4_table(
    path: str, *, key: str = "score"
) -> pd.DataFrame:
    """
    Tabulate one measure's mean per suite and agent from an M4 report.

    :param path: report written by `tukey_eval_m4.py m4_report`
    :param key: measure, e.g., "score" or "shd_target"
    :return: one row per suite (plan order), one column per agent; NaN where
        an agent did not run or the measure is undefined (e.g., the combined
        score on PAG targets)
    """
    report = _load_json(path)
    rows = {
        suite: {
            agent: summary[key]["mean"]
            for agent, summary in by_agent.items()
            if key in summary
        }
        for suite, by_agent in report["tables"].items()
    }
    table = pd.DataFrame.from_dict(rows, orient="index")
    suites = [suite for suite in tsets.M4_SUITES if suite in table.index]
    table = table.loc[suites, _agent_columns(list(table.columns))]
    return table.round(3)


def example_cell4_2_load_curriculum(path: str) -> pd.DataFrame:
    """
    Tabulate curriculum minus no curriculum per suite (the frozen plan's test).

    :param path: report written by `tukey_eval_m4.py m4_report`
    :return: one row per suite and measure: the mean per-graph difference of
        seed-averaged values, its 95% interval, and the arm the interval
        favours ("neither" when it contains 0)
    """
    report = _load_json(path)
    rows = []
    for suite in tsets.M4_SUITES:
        for key, diff in report["curriculum_vs_none"].get(suite, {}).items():
            low, high = diff["ci"]
            # A higher score and keeping the confounded pair adjacent are
            # better; a lower SHD is better.
            higher_is_better = key != "shd_target"
            favours = "neither"
            if low > 0:
                favours = "curriculum" if higher_is_better else "no curriculum"
            elif high < 0:
                favours = "no curriculum" if higher_is_better else "curriculum"
            rows.append(
                {
                    "suite": suite,
                    "measure": key,
                    "difference": diff["mean"],
                    "ci_low": low,
                    "ci_high": high,
                    "n_graphs": diff["n_graphs"],
                    "favours": favours,
                }
            )
    return pd.DataFrame(rows).round(3)


def example_cell4_2_plot_curriculum(
    table: pd.DataFrame, *, figsize: Optional[Tuple[float, float]] = None
) -> None:
    """
    Plot the curriculum's score difference per suite with its interval.

    :param table: output of `example_cell4_2_load_curriculum()`
    :param figsize: figure size in inches; by default 6 wide and 0.22 per
        suite high
    """
    score = table[table["measure"] == "score"]
    if figsize is None:
        figsize = (6.0, 0.22 * len(score) + 1.0)
    y = np.arange(len(score))
    _, ax = plt.subplots(figsize=figsize, dpi=_DPI)
    ax.errorbar(
        score["difference"],
        y,
        xerr=[
            score["difference"] - score["ci_low"],
            score["ci_high"] - score["difference"],
        ],
        fmt="o",
        capsize=3,
    )
    ax.axvline(0.0, color="grey", linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(score["suite"])
    ax.invert_yaxis()
    ax.set_xlabel(
        "curriculum minus no curriculum, combined score (95% interval)"
    )
    plt.tight_layout()
    plt.show()


def example_cell4_3_load_shortcuts(
    path: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tabulate the two shortcut tests: raw-scale variance and relatives.

    :param path: report written by `tukey_eval_m4.py m4_report`
    :return: the variance test (one row per quantity, DAG-SHD changes with
        their intervals) and the relatives test (one row per policy arm)
    """
    report = _load_json(path)
    variance = report["variance_shortcut"]
    rows = [
        {
            "quantity": "share of raw-scale episodes calling variance",
            "mean": variance["variance_use_rate"],
            "ci": "",
        }
    ]
    labels = {
        "drop_arm": "DAG-SHD rise, raw to rescaled: raw-trained policy",
        "drop_reference": "DAG-SHD rise, raw to rescaled: standardized-trained",
        "drop_difference": "difference of the two rises",
        "masking_effect": "DAG-SHD change on raw data with variance masked",
    }
    for name, label in labels.items():
        entry = variance[name]
        rows.append(
            {
                "quantity": label,
                "mean": entry["mean"],
                "ci": _format_ci(entry["ci"]),
            }
        )
    rows.append(
        {
            "quantity": "shortcut by the frozen plan's rule",
            "mean": float(variance["shortcut"]),
            "ci": "",
        }
    )
    variance_table = pd.DataFrame(rows).round(3)
    relatives_rows = [
        {
            "arm": arm,
            "edges": entry["n_edges"],
            "agreement": entry["agreement"],
            "agreement_ci": _format_ci(entry["agreement_ci"]),
            "accuracy_vs_truth": entry["accuracy_vs_truth"],
            "shortcut": entry["shortcut"],
        }
        for arm, entry in report["relatives"].items()
    ]
    relatives_table = pd.DataFrame(relatives_rows).round(3)
    return variance_table, relatives_table


def example_cell4_4_load_patterns(path: str) -> pd.DataFrame:
    """
    Tabulate tool-order regularity and "right answer, wrong graph" cases.

    :param path: report written by `tukey_eval_m4.py m4_report`
    :return: one row per agent on the main suite: the share of graphs with
        `pred_frac >= 0.95` and DAG-SHD of 3 or more; for policies, the
        accuracy of a step-index-only predictor of the next tool and the share
        of distinct call sequences
    """
    report = _load_json(path)
    rows = []
    for agent in _agent_columns(list(report["right_answer_wrong_graph"])):
        entry = report["right_answer_wrong_graph"][agent]
        row: Dict[str, Any] = {
            "agent": agent,
            "right_answer_wrong_graph": entry["share"],
            "corr_pred_frac_shd": entry["corr_pred_frac_shd"],
        }
        patterns = report["tool_patterns"].get(agent)
        if patterns is not None:
            row["step_only_accuracy"] = patterns["step_only_accuracy"]
            row["distinct_sequences"] = patterns["distinct_sequences"]
            row["fixed_sequence"] = patterns["fixed_sequence"]
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def example_cell4_5_load_confounding(path: str) -> pd.DataFrame:
    """
    Tabulate the confounder suites with the measures each target allows.

    :param path: report written by `tukey_eval_m4.py m4_report`
    :return: one row per suite and agent; the observed suite has a CPDAG
        target, the hidden suites PAG-compatible measures only
    """
    report = _load_json(path)
    rows = []
    for suite in _CONFOUNDER_SUITES:
        by_agent = report["tables"].get(suite, {})
        for agent in _agent_columns(list(by_agent)):
            row: Dict[str, Any] = {"suite": suite, "agent": agent}
            for key in _CONFOUNDER_KEYS:
                if key in by_agent[agent]:
                    row[key] = by_agent[agent][key]["mean"]
            # Only agents that call tools can test T1 and T2 given U; for the
            # other methods the record holds 0 by construction.
            if agent not in _TOOL_AGENTS:
                row.pop("tested_t1_t2_given_u", None)
            # FCI's records hold no edge list, so its T1-T2 adjacency was not
            # measured: the stored report's 0 is a placeholder.
            if agent == "fci":
                row.pop("t1_t2_adjacent", None)
            rows.append(row)
    return pd.DataFrame(rows).round(3)


# #############################################################################
# Real data: example notebook, Cells 4.6-4.7, and API notebook, Cell 5.3
# #############################################################################


def cell5_3_real_data(
    policy: tpolic.TukeyPolicy,
) -> Tuple[pd.DataFrame, float]:
    """
    Run the prototype's rule and a policy on one split of each real dataset.

    Uses the Sachs calibration file (the evaluation file and the reference
    graphs are read once, by the final evaluation) and the diabetes data, which
    have no reference graph; every measure is label-free. The policy gets the
    rule's number of calls on the same rows.

    :param policy: trained policy
    :return: one row per dataset and agent (calls, edges, held-out
        log-likelihood gain over the empty graph, how often a diabetes edge
        breaks a rule of domain knowledge), and the Sachs share of values at
        the detector limit
    """
    sachs, at_limit = treal.preprocess_sachs(
        treal.load_sachs("cd3cd28_icam2").to_numpy()
    )
    datasets = [
        ("Sachs, calibration file", sachs),
        ("diabetes", treal.load_diabetes_data().to_numpy()),
    ]
    rows = []
    for name, x in datasets:
        x_train, x_test = treal.split_rows(x, 0)
        rule_B, rule_calls = tm4.play_on_data(
            tscrip.ScriptedExpert(), x_train, 10**6
        )
        policy_B, policy_calls = tm4.play_on_data(
            tpolic.PolicyAgent(policy, greedy=True),
            x_train,
            rule_calls,
            toolset=policy.toolset,
        )
        for agent, B, calls in (
            ("prototype rule", rule_B, rule_calls),
            ("policy", policy_B, policy_calls),
        ):
            row: Dict[str, Any] = {
                "data": name,
                "rows": x.shape[0],
                "variables": x.shape[1],
                "agent": agent,
                "calls": calls,
                "edges": int(B.sum()),
                "heldout_gain": tm4.heldout_gain(B, x_train, x_test),
            }
            if name == "diabetes":
                row["rule_violations"] = treal.diabetes_violations(B)["total"]
            rows.append(row)
    return pd.DataFrame(rows).round(3), at_limit


def example_cell4_6_load_real(
    path: str,
    *,
    violations_path: str = "results/post_audit/diabetes_violations.json",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tabulate the final real-data evaluation, averaging each arm's seeds.

    The diabetes violations and PC's test counts are the post-audit
    corrections (`results/post_audit/`): a violation is definite only for a
    directed edge; an undirected PDAG edge is a possible one.

    :param path: report written by `tukey_eval_m4.py real_data --mode final`
    :param violations_path: corrected diabetes violations
    :return: Sachs (agreement with each reference on split 0, held-out gain,
        calls, stable edges) and diabetes (held-out gain, definite and
        possible violations on split 0, edges, stable edges), one row per arm
        or method
    """
    report = _load_json(path)
    corrected_calls = _corrected_pc_calls(path)
    violations = _load_json(violations_path)["agents"]
    sachs_rows = []
    for name, entry in report["sachs"].items():
        if not isinstance(entry, dict):
            continue
        row: Dict[str, Any] = {"agent": _arm_of(name)}
        for source in ("bnlearn", "zenodo"):
            agreement = entry["agreement"][source]
            keys = ["skeleton_f1", "orientation_accuracy", "shd"]
            if source == "bnlearn":
                keys = ["skeleton_precision", "skeleton_recall"] + keys
            for key in keys:
                if agreement[key] is not None:
                    row[f"{key}_{source}"] = agreement[key]
        if "gain_mean" in entry:
            row["gain"] = entry["gain_mean"]
            row["calls"] = corrected_calls.get(
                f"/sachs/{name}/calls_mean", entry["calls_mean"]
            )
            row["stable_edges"] = entry["stability"]["stable_edges"]
        sachs_rows.append(row)
    diabetes_rows = [
        {
            "agent": _arm_of(name),
            "gain": entry["gain_mean"],
            "definite_violations": violations[name]["definite_total"],
            "possible_violations": violations[name]["possible_total"],
            "edges": entry["stability"]["mean_edges"],
            "stable_edges": entry["stability"]["stable_edges"],
        }
        for name, entry in report["diabetes"].items()
    ]
    tables = []
    for rows in (sachs_rows, diabetes_rows):
        table = pd.DataFrame(rows).groupby("agent", sort=False).mean()
        table = table.loc[_agent_columns(list(table.index))]
        tables.append(table.round(3))
    return tables[0], tables[1]


def example_cell4_7_load_gap(
    path: str, *, source: str = "bnlearn"
) -> pd.DataFrame:
    """
    Tabulate the sim-to-real gap per arm against one Sachs reference.

    :param path: report written by `tukey_eval_m4.py real_data --mode final`
    :param source: "bnlearn" or "zenodo" (no SHD: it has a 2-cycle)
    :return: one row per arm and measure: the mean over graphs of the Sachs
        data's size, the Sachs value, their difference and the share of
        simulated graphs at or below the Sachs value (seeds averaged)
    """
    report = _load_json(path)
    rows = [
        {
            "agent": _arm_of(name),
            "measure": key,
            "simulated": entry["sim_mean"],
            "sachs": entry["sachs"],
            "difference": entry["difference"],
            "share_sim_at_or_below": entry["share_sim_at_or_below"],
        }
        for name, by_source in report["sim_to_real"].items()
        for key, entry in by_source[source].items()
    ]
    table = (
        pd.DataFrame(rows)
        .groupby(["agent", "measure"], sort=False)
        .mean()
        .reset_index()
    )
    return table.round(3)


def example_cell4_7_plot_gap(
    table: pd.DataFrame, *, figsize: Tuple[float, float] = (7.0, 2.8)
) -> None:
    """
    Plot skeleton F1 on graphs of the Sachs data's size next to Sachs itself.

    :param table: output of `example_cell4_7_load_gap()`
    :param figsize: figure size in inches
    """
    f1 = table[table["measure"] == "skeleton_f1"]
    x = np.arange(len(f1))
    width = 0.4
    _, ax = plt.subplots(figsize=figsize, dpi=_DPI)
    ax.bar(x - width / 2, f1["simulated"], width, label="simulated, same size")
    ax.bar(x + width / 2, f1["sachs"], width, label="Sachs, split 0")
    ax.set_xticks(x)
    ax.set_xticklabels(f1["agent"], rotation=30, ha="right")
    ax.set_ylabel("skeleton F1")
    ax.legend()
    plt.tight_layout()
    plt.show()
