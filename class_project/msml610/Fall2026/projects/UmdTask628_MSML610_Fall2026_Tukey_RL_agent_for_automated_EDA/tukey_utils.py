"""
Notebook helpers for `tukey.API.ipynb` and `tukey.example.ipynb`
(Milestones 1-3).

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
import tukey_policy as tpolic
import tukey_scoring as tscore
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
