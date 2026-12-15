"""
Recompute the Sachs agreement numbers from the stored graphs and the two
reference graphs, independently of the project's own analysis code.

What it checks:
- The two references (`data/sachs/bnlearn_arcs.csv`,
  `data/sachs/zenodo_ground_truth.csv`): edges, pairs, the pairs they share,
  the pairs only one has, the 2-cycle, and shared pairs joined in opposite
  directions
- For each of the 17 agents of `results/m4/real_final.json` (6 methods, the
  policy seeds `m3_s0`-`m3_s4`, `curriculum_s0`-`_s2`,
  `no_curriculum_s0`-`_s2`) and the empty graph, from
  `sachs[<agent>]["graph_split0"]` against bnlearn: the pairs found,
  skeleton precision (found pairs in the reference / found pairs), recall
  (/ 17) and F1, the directed edges on shared pairs and how many point the
  reference's way, and, for a graph with no undirected edge, the structural
  distance (missing pairs + extra pairs + reversed edges)
- Every recomputed value against the stored `agreement["bnlearn"]`, and the
  same values against the stored `agreement["zenodo"]`
- The sim-to-real gap as stored in `sim_to_real[<agent>]["bnlearn"]`
- For the trace table `checks/real_data_trace.md`: the other values it
  traces, and the diabetes violations of split 0 recounted from the stored
  graphs against `results/post_audit/diabetes_violations.json`
- The Sachs skeleton F1 and orientation accuracy ranges, over all agents and
  seeds and over the arm means (each method alone; `m3` over its 5 seeds,
  `curriculum` and `no_curriculum` over 3 each), which explain the two
  ranges of `docs/05-sim-to-real.md` and of Cell 4.7 of the example notebook

`graph_split0[i][j] == 1` is an edge from variable i to variable j; an
undirected edge has both entries set. Variables are numbered in the column
order of `data/sachs/cd3cd28.csv`.

The two reference graphs are read only to re-check the stored results: no
agent is run and nothing is tuned. Only `csv`, `json` and `os` are used;
nothing is imported from the project.

Run from the project folder, inside the project container:
> ./docker_cmd.sh "cd /git_root/$(git rev-parse --show-prefix) && \
    python checks/check_sachs.py"

The expected values are numbers recomputed from the same files on Nov 21
and 22, 2026: the agreement values of single agents, the sim-to-real gap and
the Sachs ranges, which the report and Cell 4.7 state rounded. The last line
says how many of them were not reproduced.
"""

import csv
import json
import os

# The project folder is the parent of `checks/`.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_FINAL = "results/m4/real_final.json"
METHODS = [
    "proto_scripted",
    "scripted_plus",
    "pc",
    "ges",
    "direct_lingam",
    "rel_sort_regress",
]
# Number of trained seeds per policy arm.
SEEDS = {"m3": 5, "curriculum": 3, "no_curriculum": 3}
AGENTS = METHODS + [f"{arm}_s{i}" for arm, n in SEEDS.items() for i in range(n)]
# Stored floats against a recomputation from the same graph.
TOL_EXACT = 1e-9
# The stated values are rounded to 2 decimals (F1, precision) or 3 (gap).
TOL_2 = 0.005
TOL_3 = 0.0005

# (group, passed) of every check, for the summary at the end.
_RESULTS = []


# #############################################################################
# Helpers
# #############################################################################


def _path(rel):
    return os.path.join(PROJECT_DIR, rel)


def _record(group, what, ok, detail=""):
    """
    Remember a check whose outcome is true or false, and print it.
    """
    _RESULTS.append((group, bool(ok)))
    tag = "ok" if ok else "MISMATCH"
    suffix = f": {detail}" if detail else ""
    print(f"  [{tag}] {what}{suffix}")
    return ok


def _close(a, b, tol):
    """
    Return whether two values agree; two missing values (None) agree.
    """
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def _fmt(x, nd=3):
    return "None" if x is None else f"{x:.{nd}f}"


def _pair_txt(pairs):
    return ", ".join(" - ".join(sorted(p)) for p in sorted(pairs, key=sorted))


# #############################################################################
# Inputs
# #############################################################################


def _read_variables():
    with open(_path("data/sachs/cd3cd28.csv"), newline="") as f:
        return next(csv.reader(f))


def _read_edges(rel):
    """
    Read an edge list with the columns `from` and `to`.

    :return: list of (from, to) names, in file order
    """
    with open(_path(rel), newline="") as f:
        return [(row["from"], row["to"]) for row in csv.DictReader(f)]


def _pairs_of(edges):
    return {frozenset(e) for e in edges}


def _matrix_to_edges(matrix, names):
    """
    Split an adjacency matrix into its directed and undirected edges.

    :param matrix: list of rows; `matrix[i][j] == 1` is an edge i -> j
    :param names: variable names in matrix order
    :return: (set of directed (from, to), set of undirected pairs)
    """
    directed, undirected = set(), set()
    n = len(matrix)
    assert n == len(names), (n, len(names))
    assert all(len(row) == n for row in matrix), "matrix is not square"
    for i in range(n):
        assert matrix[i][i] == 0, f"self-loop on {names[i]}"
        for j in range(n):
            if i == j or not matrix[i][j]:
                continue
            if matrix[j][i]:
                undirected.add(frozenset((names[i], names[j])))
            else:
                directed.add((names[i], names[j]))
    return directed, undirected


# #############################################################################
# Agreement with one reference
# #############################################################################


def _agreement(directed, undirected, ref_edges):
    """
    Compare one agent's graph with one reference graph.

    :param directed: set of (from, to) of the agent
    :param undirected: set of pairs of the agent
    :param ref_edges: list of (from, to) of the reference
    :return: dict of the counts and rates
    """
    ref_pairs = _pairs_of(ref_edges)
    ref_set = set(ref_edges)
    found = {frozenset(e) for e in directed} | set(undirected)
    hits = found & ref_pairs
    precision = len(hits) / len(found) if found else None
    recall = len(hits) / len(ref_pairs)
    if precision is None or precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    # Directed edges on pairs the reference has; "the reference's way" means
    # the reference contains that directed edge (a 2-cycle contains both).
    on_shared = [e for e in directed if frozenset(e) in ref_pairs]
    right_way = [e for e in on_shared if e in ref_set]
    reversed_ = [e for e in on_shared if e not in ref_set]
    accuracy = len(right_way) / len(on_shared) if on_shared else None
    out = {
        "n_pairs": len(found),
        "n_undirected": len(undirected),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_oriented_shared": len(on_shared),
        "n_right_way": len(right_way),
        "orientation_accuracy": accuracy,
        "missing": len(ref_pairs - found),
        "extra": len(found - ref_pairs),
        "reversed": len(reversed_),
        "undirected_on_shared": len(set(undirected) & ref_pairs),
    }
    errors = out["missing"] + out["extra"] + out["reversed"]
    # The structural distance is defined here only for a graph with no
    # undirected edge: missing pairs + extra pairs + reversed edges.
    out["shd"] = None if undirected else errors
    # Not asked: the same count with each undirected edge on a reference pair
    # as one more error; used only to see which convention the stored value
    # of PC and GES follows.
    out["shd_undirected_as_error"] = errors + out["undirected_on_shared"]
    return out


# #############################################################################
# Checks
# #############################################################################


def _check_references(names, bn, ze):
    print("References")
    bn_pairs, ze_pairs = _pairs_of(bn), _pairs_of(ze)
    bn_set, ze_set = set(bn), set(ze)

    def _cycles(pairs, edges):
        return [p for p in pairs if {tuple(p), tuple(p)[::-1]} <= edges]

    two_cycles = _cycles(ze_pairs, ze_set)
    two_cycles_bn = _cycles(bn_pairs, bn_set)
    shared = bn_pairs & ze_pairs
    only_bn, only_ze = bn_pairs - ze_pairs, ze_pairs - bn_pairs
    # A shared pair is "opposite" when the two files have no direction of it
    # in common.
    opposite = [
        p for p in shared if not (bn_set & ze_set & {tuple(p), tuple(p)[::-1]})
    ]
    all_names = {v for e in bn + ze for v in e}
    print(f"  variables (cd3cd28.csv): {', '.join(names)}")
    print(
        f"  bnlearn: {len(bn)} arcs, {len(bn_pairs)} pairs, "
        f"{len(two_cycles_bn)} 2-cycles"
    )
    cycle_txt = ", ".join(" <-> ".join(sorted(p)) for p in two_cycles)
    print(
        f"  Zenodo: {len(ze)} directed edges, {len(ze_pairs)} pairs, "
        f"2-cycles: {cycle_txt}"
    )
    print(f"  shared pairs: {len(shared)}")
    print(f"  only in bnlearn ({len(only_bn)}): {_pair_txt(only_bn)}")
    print(f"  only in Zenodo ({len(only_ze)}): {_pair_txt(only_ze)}")
    for p in opposite:
        a, b = tuple(p)
        bn_dir = (a, b) if (a, b) in bn_set else (b, a)
        ze_dir = (a, b) if (a, b) in ze_set else (b, a)
        print(
            "  opposite directions on a shared pair: "
            f"bnlearn {bn_dir[0]} -> {bn_dir[1]}, "
            f"Zenodo {ze_dir[0]} -> {ze_dir[1]}"
        )
    g = "expected"
    _record(
        g,
        "every reference variable is a column of cd3cd28.csv",
        all_names <= set(names),
    )
    _record(g, "11 variables", len(names) == 11, str(len(names)))
    _record(g, "bnlearn has 17 arcs", len(bn) == 17, str(len(bn)))
    _record(
        g,
        "bnlearn has 17 pairs, no 2-cycle",
        len(bn_pairs) == 17 and not two_cycles_bn,
        str(len(bn_pairs)),
    )
    _record(g, "Zenodo has 20 edges", len(ze) == 20, str(len(ze)))
    _record(g, "Zenodo has 19 pairs", len(ze_pairs) == 19, str(len(ze_pairs)))
    _record(
        g,
        "the one 2-cycle is PIP3 and PKA",
        two_cycles == [frozenset(("PIP3", "PKA"))],
        cycle_txt,
    )
    _record(g, "15 shared pairs", len(shared) == 15, str(len(shared)))
    _record(g, "2 pairs only in bnlearn", len(only_bn) == 2, str(len(only_bn)))
    _record(g, "4 pairs only in Zenodo", len(only_ze) == 4, str(len(only_ze)))
    _record(
        g,
        "the only opposite pair is Plcg and PIP3",
        opposite == [frozenset(("Plcg", "PIP3"))],
        _pair_txt(opposite),
    )


def _agent_line(agent, a):
    """
    Format one agent's agreement with bnlearn on one line.
    """
    shd = "-" if a["shd"] is None else str(a["shd"])
    if a["shd"] is None:
        shd += f" ({a['shd_undirected_as_error']} if undirected = error)"
    return (
        f"  {agent:17s} {a['n_pairs']:2d} pairs, "
        f"{a['n_undirected']} undirected, P {_fmt(a['precision'], 2)}, "
        f"R {a['recall']:.2f}, F1 {a['f1']:.2f}, "
        f"{a['n_right_way']}/{a['n_oriented_shared']} right way, SHD {shd}"
    )


def _check_agents(names, bn, ze, real):
    print()
    print(
        "Agents against bnlearn (pairs, undirected, precision, recall, F1, "
        "right way / directed on shared pairs, SHD)"
    )
    sachs = real["sachs"]
    missing = set(AGENTS) - set(sachs)
    assert not missing, f"agents missing from {REAL_FINAL}: {missing}"
    mine = {}
    for agent in AGENTS + ["empty"]:
        graph = sachs[agent].get("graph_split0")
        if graph is None:
            # The empty graph is stored without a matrix.
            graph = [[0] * len(names) for _ in names]
        directed, undirected = _matrix_to_edges(graph, names)
        a_bn = _agreement(directed, undirected, bn)
        a_ze = _agreement(directed, undirected, ze)
        mine[agent] = (a_bn, a_ze)
        print(_agent_line(agent, a_bn))
    # Values recomputed from the same files on Nov 21, 2026.
    print(" Against the expected values (recomputed Nov 21, 2026)")
    g = "expected"

    def _expect(agent, key, value, tol=0):
        got = mine[agent][0][key]
        ok = _close(got, value, tol)
        _record(g, f"{agent} {key} = {value}", ok, f"mine {_fmt(got)}")

    _expect("proto_scripted", "n_pairs", 6)
    _expect("proto_scripted", "precision", 1.00, TOL_2)
    _expect("proto_scripted", "recall", 0.35, TOL_2)
    _expect("proto_scripted", "f1", 0.52, TOL_2)
    _expect("proto_scripted", "n_right_way", 1)
    _expect("proto_scripted", "n_oriented_shared", 6)
    _expect("proto_scripted", "shd", 16)
    _expect("pc", "n_pairs", 7)
    _expect("pc", "n_undirected", 3)
    _expect("pc", "f1", 0.58, TOL_2)
    _expect("ges", "n_pairs", 6)
    _expect("ges", "n_undirected", 6)
    _expect("ges", "f1", 0.52, TOL_2)
    _expect("m3_s2", "n_pairs", 7)
    _expect("m3_s2", "f1", 0.58, TOL_2)
    _expect("m3_s2", "shd", 15)
    _expect("no_curriculum_s1", "n_pairs", 5)
    _expect("no_curriculum_s1", "f1", 0.45, TOL_2)
    _expect("no_curriculum_s1", "shd", 16)
    f1s = [mine[a][0]["f1"] for a in AGENTS]
    in_range = _close(min(f1s), 0.45, TOL_2) and _close(max(f1s), 0.58, TOL_2)
    _record(
        g,
        "F1 over the 17 agents from 0.45 to 0.58",
        in_range,
        f"mine {min(f1s):.3f} to {max(f1s):.3f}",
    )
    _expect("empty", "shd", 17)
    return mine


def _check_stored(mine, real):
    """
    Compare every recomputed value with the stored `agreement`.

    :return: number of agents with at least one difference
    """
    print()
    print("Recomputed against the stored `agreement` (every difference listed)")
    sachs = real["sachs"]
    # Stored key -> my key; the stored `n_edges` counts pairs (an undirected
    # edge counts once).
    keys = {
        "n_edges": "n_pairs",
        "skeleton_precision": "precision",
        "skeleton_recall": "recall",
        "skeleton_f1": "f1",
        "n_oriented_shared": "n_oriented_shared",
        "orientation_accuracy": "orientation_accuracy",
        "shd": "shd",
    }
    n_diff = {"bnlearn": 0, "zenodo": 0}
    agents_diff = {"bnlearn": set(), "zenodo": set()}
    n_checked = {"bnlearn": 0, "zenodo": 0}
    for agent in AGENTS + ["empty"]:
        for ref_name, idx in (("bnlearn", 0), ("zenodo", 1)):
            stored = sachs[agent]["agreement"][ref_name]
            ours = mine[agent][idx]
            for s_key, m_key in keys.items():
                s_val, m_val = stored[s_key], ours[m_key]
                if s_key == "shd" and ref_name == "zenodo":
                    # Zenodo is not a DAG; no SHD is stored against it.
                    n_checked[ref_name] += 1
                    if s_val is not None:
                        n_diff[ref_name] += 1
                        agents_diff[ref_name].add(agent)
                        print(f"  DIFFERENCE {agent} zenodo shd: {s_val}")
                    continue
                note = ""
                if s_key == "shd" and m_val is None:
                    # A graph with undirected edges: compare with the count
                    # that treats each undirected edge as an error.
                    m_val = ours["shd_undirected_as_error"]
                    note = " (undirected edges counted as errors)"
                n_checked[ref_name] += 1
                if not _close(s_val, m_val, TOL_EXACT):
                    n_diff[ref_name] += 1
                    agents_diff[ref_name].add(agent)
                    print(
                        f"  DIFFERENCE {agent} {ref_name} {s_key}: "
                        f"mine {_fmt(m_val, 4)}{note}, stored {_fmt(s_val, 4)}"
                    )
                elif note:
                    print(
                        f"  note: {agent} {ref_name} shd {s_val} is "
                        f"reproduced only{note}"
                    )
    g = "stored"
    for ref_name in ("bnlearn", "zenodo"):
        _record(
            g,
            f"{ref_name}: every stored value reproduced",
            n_diff[ref_name] == 0,
            f"{n_diff[ref_name]} of {n_checked[ref_name]} values differ, "
            f"{len(agents_diff[ref_name])} agents",
        )
    # The sim-to-real part repeats each agent's Sachs value; it must be the
    # same number as the agreement part.
    n_same = 0
    for agent in AGENTS:
        gap = real["sim_to_real"][agent]["bnlearn"]
        # An agent with no directed edge on Sachs (GES) has no orientation
        # entry in the gap.
        gap_orient = gap.get("orientation_accuracy", {}).get("sachs")
        gap_f1 = gap["skeleton_f1"]["sachs"]
        same_f1 = _close(gap_f1, mine[agent][0]["f1"], TOL_EXACT)
        my_orient = mine[agent][0]["orientation_accuracy"]
        same = same_f1 and _close(gap_orient, my_orient, TOL_EXACT)
        n_same += same
        if not same:
            print(f"  DIFFERENCE {agent}: sim_to_real Sachs value differs")
    _record(
        g,
        "sim_to_real 'sachs' values equal my F1 and orientation accuracy",
        n_same == len(AGENTS),
        f"{n_same} of {len(AGENTS)} agents",
    )
    return len(agents_diff["bnlearn"] | agents_diff["zenodo"])


def _check_gap(real):
    print()
    print("Sim-to-real gap (sim_to_real[<agent>]['bnlearn']['skeleton_f1'])")
    shares = {}
    for agent in AGENTS:
        f1 = real["sim_to_real"][agent]["bnlearn"]["skeleton_f1"]
        shares[agent] = f1["share_sim_at_or_below"]
        print(
            f"  {agent:17s} sim {f1['sim_mean']:.3f}, Sachs {f1['sachs']:.3f}, "
            f"share of simulated graphs at or below {shares[agent]:.3f}"
        )
    g = "expected"
    ges = real["sim_to_real"]["ges"]["bnlearn"]["skeleton_f1"]
    sim, sachs = ges["sim_mean"], ges["sachs"]
    _record(g, "ges sim_mean 0.864", _close(sim, 0.864, TOL_3), f"{sim:.4f}")
    _record(g, "ges Sachs 0.522", _close(sachs, 0.522, TOL_3), f"{sachs:.4f}")
    max_share = max(shares.values())
    at_max = ", ".join(a for a, s in shares.items() if s == max_share)
    _record(
        g,
        "largest share_sim_at_or_below 0.02",
        _close(max_share, 0.02, TOL_3),
        f"{max_share:.4f} ({at_max})",
    )


def _print_trace_values(real, mine):
    """
    Print the other values that `checks/real_data_trace.md` traces.
    """
    print()
    print("Values for the trace table (checks/real_data_trace.md)")
    sachs, gap = real["sachs"], real["sim_to_real"]
    at_limit = sachs["share_at_detector_limit"]
    print(f"  Sachs values at the detector limit: {at_limit:.4f}")
    six = [a for a in AGENTS if mine[a][0]["n_pairs"] == 6]
    six_exact = [a for a in six if mine[a][0]["precision"] == 1]
    six_one = [a for a in six if mine[a][0]["n_right_way"] == 1]
    print(
        f"  agents with 6 pairs: {len(six)} of {len(AGENTS)}, "
        f"precision 1.0: {len(six_exact)}, "
        f"1 edge the reference's way: {len(six_one)}"
    )
    gains = [sachs[a]["gain_mean"] for a in AGENTS]
    print(
        f"  Sachs held-out gain (gain_mean): {min(gains):.3f} to "
        f"{max(gains):.3f}"
    )
    sim_matched = real["sim_matched"]
    print(
        f"  simulated graphs: {sim_matched['n_graphs']} of {sim_matched['set']}"
    )
    for key in ("skeleton_f1", "orientation_accuracy"):
        rows = [
            gap[a]["bnlearn"][key] for a in AGENTS if key in gap[a]["bnlearn"]
        ]
        sim = [r["sim_mean"] for r in rows]
        on_sachs = [r["sachs"] for r in rows if r["sachs"] is not None]
        print(
            f"  {key}: simulated {min(sim):.3f} to {max(sim):.3f}, Sachs "
            f"{min(on_sachs):.3f} to {max(on_sachs):.3f} ({len(rows)} agents)"
        )
    losses = []
    for a in AGENTS:
        f1 = gap[a]["bnlearn"]["skeleton_f1"]
        losses.append((f1["sim_mean"] - f1["sachs"], a))
    losses.sort(reverse=True)
    loss_txt = ", ".join(f"{a} {d:.3f}" for d, a in losses[:3])
    print(f"  largest F1 losses: {loss_txt}")


# #############################################################################
# Diabetes
# #############################################################################


# The diabetes column order: `data/README.md` ("Diabetes") and
# `DIABETES_VARIABLES` in `tukey_real_data.py`.
DIABETES = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6", "y"]
RULES = ("into_age_or_sex", "out_of_y", "s4_into_s1_or_s3")


def _broken_rules(src, dst):
    """
    Return the domain rules that the directed edge src -> dst breaks.

    The rules of `data/README.md`: no edge into age or sex, none out of `y`,
    none from `s4` into `s1` or `s3`.
    """
    out = []
    if dst in ("age", "sex"):
        out.append("into_age_or_sex")
    if src == "y":
        out.append("out_of_y")
    if src == "s4" and dst in ("s1", "s3"):
        out.append("s4_into_s1_or_s3")
    return out


def _count_violations(directed, undirected):
    """
    Count the definite and possible violations of one graph.

    Definitions from `definitions` of
    `results/post_audit/diabetes_violations.json`: a directed edge counts
    once per rule it breaks (definite); an undirected pair counts once per
    rule one of its directions would break (possible), except age - sex,
    which is definite and counts once.

    :return: (definite per rule, possible per rule, edges breaking a rule)
    """
    definite = dict.fromkeys(RULES, 0)
    possible = dict.fromkeys(RULES, 0)
    n_edges = 0
    for src, dst in directed:
        broken = _broken_rules(src, dst)
        n_edges += bool(broken)
        for rule in broken:
            definite[rule] += 1
    for pair in undirected:
        if pair == frozenset(("age", "sex")):
            definite["into_age_or_sex"] += 1
            n_edges += 1
            continue
        u, v = sorted(pair)
        broken = set(_broken_rules(u, v)) | set(_broken_rules(v, u))
        n_edges += bool(broken)
        for rule in broken:
            possible[rule] += 1
    return definite, possible, n_edges


def _check_diabetes(real):
    """
    Recount the split-0 diabetes violations; compare with the post-audit file.
    """
    print()
    print("Diabetes: violations on split 0, recounted")
    with open(_path("results/post_audit/diabetes_violations.json")) as f:
        dv = json.load(f)
    diabetes = real["diabetes"]
    n_ok = 0
    for agent in AGENTS:
        graph = diabetes[agent]["graph_split0"]
        directed, undirected = _matrix_to_edges(graph, DIABETES)
        definite, possible, n_edges = _count_violations(directed, undirected)
        stored = dv["agents"][agent]
        same = definite == stored["definite"] and possible == stored["possible"]
        n_ok += same
        n_pairs = len(directed) + len(undirected)
        line = (
            f"  {agent:17s} {n_pairs:2d} pairs ({len(undirected)} undirected), "
            f"definite {sum(definite.values())}, "
            f"possible {sum(possible.values())}, edges breaking a rule {n_edges}"
        )
        if ("y", "age") in directed:
            line += "; has y -> age"
        if not same:
            line += f"; DIFFERENCE, stored {stored['definite']}"
            line += f" {stored['possible']}"
        print(line)
    _record(
        "stored",
        "diabetes violations equal the post-audit counts",
        n_ok == len(AGENTS),
        f"{n_ok} of {len(AGENTS)} agents",
    )
    gains = {a: diabetes[a]["gain_mean"] for a in AGENTS}
    arm_means = {
        arm: sum(gains[f"{arm}_s{i}"] for i in range(n)) / n
        for arm, n in SEEDS.items()
    }
    gain_txt = ", ".join(f"{a} {gains[a]:.3f}" for a in METHODS)
    arm_txt = ", ".join(f"{a} {v:.3f}" for a, v in arm_means.items())
    print(f"  held-out gain (gain_mean): {gain_txt}")
    print(f"  held-out gain, arm means: {arm_txt}")
    edges = {a: diabetes[a]["stability"]["mean_edges"] for a in AGENTS}
    seed_edges = [edges[a] for a in AGENTS if a not in METHODS]
    edge_txt = ", ".join(f"{a} {edges[a]:.2f}" for a in METHODS)
    print(f"  mean edges over the splits: {edge_txt}")
    print(
        f"  mean edges, policy seeds: {min(seed_edges):.2f} to "
        f"{max(seed_edges):.2f}"
    )
    print(f"  splits: {real['n_splits']}")


# #############################################################################
# Ranges per seed and per arm
# #############################################################################


def _value_range(values):
    """
    Return (min, max) of the values that are not None.
    """
    present = [v for v in values if v is not None]
    return min(present), max(present)


def _check_ranges(real):
    """
    Print the Sachs ranges over all agents and seeds and over the arm means.

    An arm is one of the 6 methods alone, or a policy arm averaged over its
    seeds (`m3` over 5, `curriculum` and `no_curriculum` over 3 each). Uses
    the stored `agreement["bnlearn"]` values; an agent with no directed edge
    has no orientation accuracy and is left out of that range.
    """
    print()
    print("Sachs ranges against bnlearn: per agent and seed, and per arm mean")
    sachs = real["sachs"]
    arms = {m: [m] for m in METHODS}
    for arm, n in SEEDS.items():
        arms[arm] = [f"{arm}_s{i}" for i in range(n)]
    expected = {
        # key: ((low, high) over agents and seeds, (low, high) over arm means)
        "skeleton_f1": ((0.45, 0.58), (0.48, 0.58)),
        "orientation_accuracy": ((0.00, 0.29), (0.00, 0.25)),
    }
    for key, (exp_seed, exp_arm) in expected.items():
        per_agent = {a: sachs[a]["agreement"]["bnlearn"][key] for a in AGENTS}
        arm_means = {}
        for arm, members in arms.items():
            values = [per_agent[a] for a in members]
            if all(v is not None for v in values):
                arm_means[arm] = sum(values) / len(values)
            else:
                arm_means[arm] = None
        lo_s, hi_s = _value_range(per_agent.values())
        lo_a, hi_a = _value_range(arm_means.values())
        no_value = [a for a, v in per_agent.items() if v is None]
        mean_txt = ", ".join(
            f"{a} {_fmt(v)}" for a, v in arm_means.items() if v is not None
        )
        print(f"  {key}: agents and seeds {lo_s:.3f} to {hi_s:.3f}")
        print(f"  {key}: arm means {lo_a:.3f} to {hi_a:.3f} ({mean_txt})")
        if no_value:
            print(f"  {key}: no value for {', '.join(no_value)}")
        for label, (lo, hi), (e_lo, e_hi) in (
            ("agents and seeds", (lo_s, hi_s), exp_seed),
            ("arm means", (lo_a, hi_a), exp_arm),
        ):
            ok = _close(lo, e_lo, TOL_2) and _close(hi, e_hi, TOL_2)
            _record(
                "expected",
                f"{key} over {label} from {e_lo:.2f} to {e_hi:.2f}",
                ok,
                f"mine {lo:.3f} to {hi:.3f}",
            )
    no_orient = [
        a
        for a in AGENTS
        if sachs[a]["agreement"]["bnlearn"]["orientation_accuracy"] is None
    ]
    _record(
        "expected",
        "GES is the only agent with no orientation accuracy",
        no_orient == ["ges"],
        ", ".join(no_orient),
    )


# #############################################################################
# Main
# #############################################################################


def _main():
    names = _read_variables()
    bn = _read_edges("data/sachs/bnlearn_arcs.csv")
    ze = _read_edges("data/sachs/zenodo_ground_truth.csv")
    with open(_path(REAL_FINAL)) as f:
        real = json.load(f)
    _check_references(names, bn, ze)
    mine = _check_agents(names, bn, ze, real)
    n_agents_diff = _check_stored(mine, real)
    _check_gap(real)
    _print_trace_values(real, mine)
    _check_diabetes(real)
    _check_ranges(real)
    print()
    groups = (
        ("expected", "expected values (recomputed Nov 21 and 22, 2026)"),
        ("stored", "checks against the stored values"),
    )
    for key, label in groups:
        outcomes = [ok for grp, ok in _RESULTS if grp == key]
        n_bad = outcomes.count(False)
        print(f"{label}: {n_bad} of {len(outcomes)} not reproduced")
    print(f"Agents whose stored agreement differs from mine: {n_agents_diff}")
    expected = [ok for grp, ok in _RESULTS if grp == "expected"]
    n_bad = expected.count(False)
    print(f"Expected values not reproduced: {n_bad} of {len(expected)}")


if __name__ == "__main__":
    _main()
