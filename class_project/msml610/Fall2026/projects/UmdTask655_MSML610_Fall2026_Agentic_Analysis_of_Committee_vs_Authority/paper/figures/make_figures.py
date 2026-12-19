"""
Generate the figures and tables referenced from `paper.md`.

Every number in the paper comes from this script, which calls the project's
simulation code in `../../src` (`agent.py`, `committee.py`, `degroot.py`).
It writes `figures/*.png` for the figures and `figures/*.csv` for the tables
and for the numbers quoted in the text. Figures marked as extra back numbers
in the text but are not included in the paper.

Run from the paper directory with:
> python3 figures/make_figures.py
"""

import csv
import itertools
import logging
import math
import os
import sys
from typing import Callable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sstats

_FIG_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_FIG_DIR, "..", "..", "src")
sys.path.insert(0, os.path.abspath(_SRC_DIR))

import agent as agnt  # noqa: E402
import committee as cmte  # noqa: E402
import degroot as dgrt  # noqa: E402

_LOG = logging.getLogger(__name__)

# Default parameters shared by the experiments.
_MEMBER_P = 0.7
_EXPERT_P = 0.9
# 15 agents make the hierarchical topology a complete binary tree of depth 3.
_GROUP_N = 15
_SOCIAL_WEIGHT = 0.3
_NUM_ROUNDS = 5

# Ink and colors. Topologies use fixed categorical hues (Okabe-Ito, safe for
# color-blind readers); ordered series use one blue ramp, light to dark.
_TEXT = "#333333"
_GRID = "#e6e6e6"
_REF = "#555555"
_TOPOLOGY_ORDER = ("fully connected", "hierarchical", "hub-and-spoke")
_TOPOLOGY_COLOR = {
    "fully connected": "#0072B2",
    "hierarchical": "#E69F00",
    "hub-and-spoke": "#009E73",
}
_TOPOLOGY_STYLE = {
    "fully connected": "-",
    "hierarchical": "--",
    "hub-and-spoke": "-.",
}
_RAMP = ("#4a98c9", "#2171b5", "#08519c", "#08306b")
_MARKERS = ("o", "s", "^", "D")

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "text.color": _TEXT,
        "axes.labelcolor": _TEXT,
        "axes.edgecolor": "#999999",
        "xtick.color": _TEXT,
        "ytick.color": _TEXT,
        "lines.linewidth": 1.5,
        "figure.dpi": 200,
    }
)


# #############################################################################
# Helper functions
# #############################################################################


def _new_axes(
    width: float = 3.4, height: float = 2.3
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a single-column figure with recessive axes and a light grid.

    :param width: figure width in inches (one IEEE column is ~3.4 in)
    :param height: figure height in inches
    :return: figure and axes
    """
    fig, ax = plt.subplots(figsize=(width, height))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig: plt.Figure, name: str) -> None:
    """
    Save a figure under `figures/` and close it.

    :param fig: figure to save
    :param name: file name, e.g., `condorcet.png`
    """
    fig.tight_layout()
    path = os.path.join(_FIG_DIR, name)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    _LOG.info("Wrote %s", path)


def _write_csv(name: str, header: Sequence[str], rows: List[Sequence]) -> None:
    """
    Write a table under `figures/` as CSV.

    :param name: file name, e.g., `break_even_rho.csv`
    :param header: column names
    :param rows: table rows
    """
    path = os.path.join(_FIG_DIR, name)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    _LOG.info("Wrote %s", path)


def _odd_log_grid(max_n: int, num: int) -> List[int]:
    """
    Return roughly log-spaced odd committee sizes from 1 to `max_n`.

    :param max_n: largest size
    :param num: number of log-spaced points before rounding
    :return: sorted unique odd sizes
    """
    grid = np.geomspace(1, max_n, num)
    sizes = sorted({int(2 * round((x - 1) / 2) + 1) for x in grid})
    return sizes


def _large_n_accuracy(p: float, rho: float) -> float:
    """
    Return the limit of a majority committee's accuracy as `n -> infinity`.

    :param p: accuracy of each member
    :param rho: pairwise correlation of the members' signal noise, positive
    :return: `Phi(Phi^{-1}(p) / sqrt(rho))`
    """
    acc = float(sstats.norm.cdf(sstats.norm.ppf(p) / math.sqrt(rho)))
    return acc


def _large_n_break_even_rho(member_p: float, expert_p: float) -> float:
    """
    Return the large-committee break-even correlation in closed form.

    :param member_p: accuracy of each member
    :param expert_p: accuracy of the solo expert
    :return: `(Phi^{-1}(member_p) / Phi^{-1}(expert_p))^2`
    """
    ratio = sstats.norm.ppf(member_p) / sstats.norm.ppf(expert_p)
    rho_star = float(ratio**2)
    return rho_star


def _exact_weighted_accuracy(ps: Sequence[float], ws: Sequence[float]) -> float:
    """
    Compute a weighted vote's accuracy for independent members by enumeration.

    A tied tally counts as half a correct decision (a fair coin).

    :param ps: accuracy of each member
    :param ws: voting weight of each member
    :return: probability that the weighted vote is correct
    """
    acc = 0.0
    for votes in itertools.product([1, -1], repeat=len(ps)):
        prob = float(
            np.prod([p if v == 1 else 1.0 - p for p, v in zip(ps, votes)])
        )
        tally = sum(w * v for w, v in zip(ws, votes))
        if abs(tally) < 1e-12:
            acc += 0.5 * prob
        elif tally > 0:
            acc += prob
    return acc


def _log_odds(p: float) -> float:
    """
    Return the log-odds weight `log(p / (1 - p))` of a member with accuracy `p`.
    """
    return math.log(p / (1.0 - p))


def _calls_to_match(
    member_p: float, expert_p: float, rho: float, *, max_n: int = 1_000_001
) -> Optional[int]:
    """
    Find the smallest odd committee whose majority beats an expert.

    The search doubles the size until the committee beats the expert, then
    bisects, assuming that the accuracy grows with the committee size.

    :param member_p: accuracy of each member
    :param expert_p: accuracy of the expert to beat
    :param rho: pairwise correlation of the members' signal noise
    :param max_n: largest size to consider
    :return: smallest odd size that beats the expert, or `None` if no size up
        to `max_n` does
    """

    def _beats(n: int) -> bool:
        return cmte.majority_accuracy(n, member_p, rho) > expert_p

    # Double the size until the committee beats the expert.
    lo, hi = -1, 1
    while not _beats(hi):
        if hi >= max_n:
            return None
        lo, hi = hi, min(2 * hi + 1, max_n)
    # Bisect over odd sizes, keeping `lo` losing and `hi` winning. Both are odd,
    # so the odd size nearest their midpoint lies strictly between them.
    while hi - lo > 2:
        mid = (lo + hi) // 2
        if mid % 2 == 0:
            mid += 1
        if _beats(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _homogeneous_group(topology: str) -> dgrt.DiscussionGroup:
    """
    Build the default group of identical agents used for the network results.

    :param topology: one of `dgrt.TOPOLOGIES`
    :return: discussion group of `_GROUP_N` agents with accuracy `_MEMBER_P`
    """
    group = dgrt.make_group(
        _GROUP_N,
        _MEMBER_P,
        leader_p=_MEMBER_P,
        topology=topology,
        social_weight=_SOCIAL_WEIGHT,
        rho=0.0,
    )
    return group


# #############################################################################
# Figures and tables
# #############################################################################


def _condorcet() -> None:
    """
    Condorcet baseline (extra figure) and the validation of Section V.
    """
    sizes = list(range(1, 102, 2))
    fig, ax = _new_axes()
    for i, p in enumerate((0.55, 0.6, 0.7, 0.8)):
        acc = [cmte.majority_accuracy(n, p, 0.0) for n in sizes]
        ax.plot(sizes, acc, color=_RAMP[i], label=f"$p = {p}$")
    # Overlay the simulated accuracy of the default member accuracy.
    check_sizes = [1, 5, 11, 25, 51, 101]
    sim = [
        cmte.compare(_EXPERT_P, _MEMBER_P, 0.0, n, num_trials=100_000, seed=n)[
            "committee_sim"
        ]
        for n in check_sizes
    ]
    ax.plot(
        check_sizes,
        sim,
        linestyle="none",
        marker="o",
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor=_RAMP[2],
        label="simulated, $p = 0.7$",
    )
    ax.axhline(_EXPERT_P, color=_REF, linestyle=":", linewidth=1.0)
    ax.text(101, _EXPERT_P - 0.012, "solo expert, 0.9", ha="right", va="top")
    ax.set_xlabel("Committee size $n$")
    ax.set_ylabel("P(majority is correct)")
    ax.set_ylim(0.5, 1.01)
    ax.legend(loc="lower right", frameon=False, ncol=2)
    _save(fig, "condorcet.png")
    # Check the exact formula against simulation, including correlated cases.
    rows = []
    for n, p, rho in [
        (5, 0.7, 0.0),
        (5, 0.7, 0.3),
        (11, 0.7, 0.2),
        (25, 0.6, 0.1),
        (51, 0.7, 0.5),
        (101, 0.55, 0.05),
    ]:
        res = cmte.compare(_EXPERT_P, p, rho, n, num_trials=200_000, seed=1)
        z = (res["committee_sim"] - res["committee_exact"]) / res["stderr"]
        rows.append(
            [
                n,
                p,
                rho,
                f"{res['committee_exact']:.4f}",
                f"{res['committee_sim']:.4f}",
                f"{z:.2f}",
            ]
        )
    _write_csv(
        "validation.csv", ["n", "p", "rho", "exact", "simulated", "z"], rows
    )


def _correlation() -> None:
    """
    Accuracy vs. committee size by correlation (extra figure, Section VI-A).
    """
    sizes = _odd_log_grid(1001, 60)
    fig, ax = _new_axes()
    for i, rho in enumerate((0.0, 0.05, 0.2, 0.5)):
        acc = [cmte.majority_accuracy(n, _MEMBER_P, rho) for n in sizes]
        ax.plot(sizes, acc, color=_RAMP[i], label=rf"$\rho = {rho}$")
        if rho > 0:
            limit = _large_n_accuracy(_MEMBER_P, rho)
            ax.axhline(limit, color=_RAMP[i], linestyle=(0, (1, 2)), lw=1.0)
    ax.axhline(_EXPERT_P, color=_REF, linestyle=":", linewidth=1.0)
    ax.text(
        1000, _EXPERT_P + 0.006, "solo expert, 0.9", ha="right", va="bottom"
    )
    ax.set_xscale("log")
    ax.set_xlabel("Committee size $n$ (log scale)")
    ax.set_ylabel("P(majority is correct)")
    ax.set_ylim(0.65, 1.01)
    ax.legend(loc="lower right", frameon=False, ncol=2)
    _save(fig, "correlation.png")


def _break_even() -> None:
    """
    Break-even correlation and its large-n limit (extra figure, Section IV-A).
    """
    pairs = ((0.55, 0.7), (0.6, 0.8), (0.7, 0.9), (0.8, 0.95))
    sizes = _odd_log_grid(2001, 40)
    fig, ax = _new_axes()
    for i, (p, pe) in enumerate(pairs):
        points = [(n, cmte.break_even_rho(n, p, pe)) for n in sizes]
        points = [(n, r) for n, r in points if r is not None]
        ax.plot(
            [n for n, _ in points],
            [r for _, r in points],
            color=_RAMP[i],
            marker=_MARKERS[i],
            markersize=2.5,
            label=f"({p}, {pe})",
        )
        ax.axhline(
            _large_n_break_even_rho(p, pe),
            color=_RAMP[i],
            linestyle=(0, (1, 2)),
            linewidth=1.0,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Committee size $n$ (log scale)")
    ax.set_ylabel(r"Break-even correlation $\rho^*(n)$")
    ax.set_ylim(0, 0.4)
    ax.legend(
        loc="upper left",
        ncol=2,
        frameon=False,
        title=r"$(p,\ p_e)$",
        title_fontsize=7,
        columnspacing=0.8,
        handlelength=1.5,
    )
    _save(fig, "break_even_rho.png")
    # Tabulate the threshold at a few sizes.
    table_sizes = [9, 11, 15, 25, 51, 101, 1001]
    rows = []
    for p, pe in pairs:
        row: List = [p, pe]
        for n in table_sizes:
            rho_star = cmte.break_even_rho(n, p, pe)
            row.append("" if rho_star is None else f"{rho_star:.3f}")
        row.append(f"{_large_n_break_even_rho(p, pe):.3f}")
        rows.append(row)
    header = ["p", "p_e"] + [f"n={n}" for n in table_sizes] + ["n=inf"]
    _write_csv("break_even_rho.csv", header, rows)
    # Record the smallest independent committee that beats the expert.
    smallest_n = next(
        n
        for n in range(1, 101, 2)
        if cmte.majority_accuracy(n, _MEMBER_P, 0.0) > _EXPERT_P
    )
    _LOG.info("Smallest odd n beating the expert: %s", smallest_n)


def _quality_per_time() -> None:
    """
    Quality per unit time and the best pool size (extra figure, Section VI-B).
    """
    sizes = list(range(1, 62, 2))
    fig, ax = _new_axes()
    for i, tau in enumerate((0.001, 0.003, 0.01, 0.03)):
        kwargs = {"time_per_member": tau}
        qpt = [cmte.quality_per_time(n, _MEMBER_P, 0.0, **kwargs) for n in sizes]
        n_star, q_star = cmte.optimal_committee_size(_MEMBER_P, 0.0, **kwargs)
        ax.plot(sizes, qpt, color=_RAMP[i], label=rf"$\tau = {tau}$")
        ax.plot(
            [n_star],
            [q_star],
            marker="o",
            markersize=5,
            color=_RAMP[i],
            markeredgecolor="white",
            markeredgewidth=1.0,
        )
    ax.set_xlabel("Committee size $n$")
    ax.set_ylabel("Accuracy per unit time")
    ax.legend(loc="lower left", frameon=False, ncol=2)
    _save(fig, "quality_per_time.png")
    # Tabulate the best size and the expert accuracy that ties it.
    rows = []
    for rho in (0.0, 0.05, 0.2):
        for tau in (0.001, 0.003, 0.01, 0.03, 0.1):
            n_star, q_star = cmte.optimal_committee_size(
                _MEMBER_P, rho, time_per_member=tau
            )
            acc = cmte.majority_accuracy(n_star, _MEMBER_P, rho)
            # The solo expert takes `T(1) = 1 + tau`.
            expert_tie = q_star * (1.0 + tau)
            rows.append(
                [
                    rho,
                    tau,
                    n_star,
                    f"{acc:.4f}",
                    f"{q_star:.4f}",
                    f"{expert_tie:.4f}",
                ]
            )
    _write_csv(
        "quality_per_time.csv",
        ["rho", "tau", "n_star", "accuracy", "qpt", "expert_p_to_tie"],
        rows,
    )


def _weighted() -> None:
    """
    Majority vs. competence-weighted votes, and the loud fool (Section VI-B).
    """
    num_trials = 400_000
    rng = np.random.default_rng(0)
    expert_group = [_EXPERT_P] + [_MEMBER_P] * 4
    fool_group = [_MEMBER_P] * 4 + [0.55]
    cases: List[Tuple[str, str, List[float], Callable[[float], float]]] = [
        ("expert + 4 members", "majority", expert_group, lambda p: 1.0),
        ("expert + 4 members", "log-odds", expert_group, _log_odds),
        ("4 members + fool", "majority", fool_group, lambda p: 1.0),
        ("4 members + fool", "log-odds", fool_group, _log_odds),
        (
            "4 members + fool",
            "fool weighs 4",
            fool_group,
            lambda p: 4.0 if p < 0.6 else 1.0,
        ),
    ]
    rows = []
    for group_name, rule, ps, weight_fn in cases:
        weights = [weight_fn(p) for p in ps]
        exact = _exact_weighted_accuracy(ps, weights)
        row: List = [group_name, rule, f"{exact:.4f}"]
        for rho in (0.0, 0.3):
            members = [
                agnt.Agent.from_accuracy(p, weight=w)
                for p, w in zip(ps, weights)
            ]
            committee = cmte.Committee(members, rho=rho, aggregation="weighted")
            sim = cmte.simulate_accuracy(committee, num_trials, rng)
            row.append(f"{sim:.4f}")
        rows.append(row)
    # Show how the decision degrades as the fool gets louder.
    for fool_weight in (1, 2, 3, 4, 5):
        weights = [1.0] * 4 + [float(fool_weight)]
        exact = _exact_weighted_accuracy(fool_group, weights)
        _LOG.info("Fool weight %s: accuracy %.4f", fool_weight, exact)
    _write_csv(
        "weighted.csv",
        ["group", "rule", "exact_rho0", "sim_rho0", "sim_rho0.3"],
        rows,
    )


def _degroot() -> None:
    """
    Fig. 2: deliberation in the three topologies (Section VI-C).
    """
    num_rounds = 40
    num_trials = 100_000
    rounds = np.arange(num_rounds + 1)
    fig, ax = _new_axes()
    acc_by_topology = {}
    for topology in _TOPOLOGY_ORDER:
        group = _homogeneous_group(topology)
        acc = group.accuracy_by_round(
            num_rounds, num_trials, np.random.default_rng(1)
        )
        acc_by_topology[topology] = acc
        color = _TOPOLOGY_COLOR[topology]
        ax.plot(
            rounds,
            acc,
            color=color,
            linestyle=_TOPOLOGY_STYLE[topology],
            label=topology,
        )
        ax.axhline(
            group.consensus_accuracy(),
            color=color,
            linestyle=(0, (1, 2)),
            linewidth=1.0,
        )
    ax.set_xlabel("Discussion rounds $R$")
    ax.set_ylabel("P(majority is correct)")
    ax.set_ylim(0.8, 1.0)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.62), frameon=False)
    _save(fig, "degroot_rounds.png")
    # Save the plotted values, which the text quotes.
    _write_csv(
        "degroot_rounds.csv",
        ["rounds"] + list(_TOPOLOGY_ORDER),
        [
            [num_round]
            + [f"{acc_by_topology[t][num_round]:.4f}" for t in _TOPOLOGY_ORDER]
            for num_round in rounds
        ],
    )
    # Tabulate influence and accuracy for a typical and an expert leader.
    rows = []
    for leader_p in (_MEMBER_P, _EXPERT_P):
        for trust in dgrt.TRUST_RULES:
            for topology in _TOPOLOGY_ORDER:
                group = dgrt.make_group(
                    _GROUP_N,
                    _MEMBER_P,
                    leader_p=leader_p,
                    topology=topology,
                    social_weight=_SOCIAL_WEIGHT,
                    rho=0.0,
                    trust=trust,
                )
                acc = group.accuracy_by_round(
                    _NUM_ROUNDS, num_trials, np.random.default_rng(1)
                )
                rows.append(
                    [
                        leader_p,
                        trust,
                        topology,
                        f"{group.effective_voices():.2f}",
                        f"{group.influence()[0]:.3f}",
                        f"{acc[0]:.4f}",
                        f"{acc[_NUM_ROUNDS]:.4f}",
                        f"{group.consensus_accuracy():.4f}",
                        f"{group.optimal_pooling_accuracy():.4f}",
                    ]
                )
    _write_csv(
        "degroot.csv",
        [
            "leader_p",
            "trust",
            "topology",
            "n_eff",
            "leader_influence",
            "vote_R0",
            "vote_R5",
            "consensus",
            "optimal_pooling",
        ],
        rows,
    )
    # Show how correlation shrinks the gaps between topologies.
    for rho in (0.1, 0.3):
        for topology in _TOPOLOGY_ORDER:
            group = dgrt.make_group(
                _GROUP_N,
                _MEMBER_P,
                leader_p=_MEMBER_P,
                topology=topology,
                social_weight=_SOCIAL_WEIGHT,
                rho=rho,
            )
            _LOG.info(
                "rho=%s %s: consensus accuracy %.4f",
                rho,
                topology,
                group.consensus_accuracy(),
            )


def _adversaries() -> None:
    """
    Fig. 3: stubborn adversaries and their worst placement (Section VI-D).
    """
    search_trials = 20_000
    eval_trials = 200_000
    rows = []
    rounds_rows = []
    fig, ax = _new_axes()
    rounds_grid = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40]
    for topology in _TOPOLOGY_ORDER:
        group = _homogeneous_group(topology)
        # Search placements on one sample and score the result on another, so
        # that the worst case is not biased by picking the luckiest noise.
        search = group.draw_signals(search_trials, np.random.default_rng(1))
        evaluation = group.draw_signals(eval_trials, np.random.default_rng(2))
        base, _ = dgrt.accuracy_with_adversaries(
            group, [], evaluation, _NUM_ROUNDS
        )
        for k in (1, 2, 3):
            placement, _ = dgrt.worst_adversaries(group, k, search, _NUM_ROUNDS)
            worst, _ = dgrt.accuracy_with_adversaries(
                group, placement, evaluation, _NUM_ROUNDS
            )
            # Score every placement to get the average and the mildest one.
            all_acc = [
                dgrt.accuracy_with_adversaries(
                    group, other, evaluation[:50_000], _NUM_ROUNDS
                )[0]
                for other in itertools.combinations(range(_GROUP_N), k)
            ]
            rows.append(
                [
                    topology,
                    k,
                    f"{base:.4f}",
                    " ".join(str(i) for i in placement),
                    f"{worst:.4f}",
                    f"{np.mean(all_acc):.4f}",
                    f"{np.max(all_acc):.4f}",
                ]
            )
        # Plot the worst case with two adversaries vs. discussion length.
        worst_by_rounds = []
        for num_rounds in rounds_grid:
            placement, _ = dgrt.worst_adversaries(group, 2, search, num_rounds)
            acc, _ = dgrt.accuracy_with_adversaries(
                group, placement, evaluation, num_rounds
            )
            worst_by_rounds.append(acc)
            rounds_rows.append(
                [
                    topology,
                    num_rounds,
                    " ".join(str(i) for i in placement),
                    f"{acc:.4f}",
                ]
            )
            _LOG.info(
                "%s R=%s worst=%s acc=%.4f", topology, num_rounds, placement, acc
            )
        ax.plot(
            rounds_grid,
            worst_by_rounds,
            color=_TOPOLOGY_COLOR[topology],
            linestyle=_TOPOLOGY_STYLE[topology],
            marker="o",
            markersize=3,
            label=topology,
        )
    ax.set_xlabel("Discussion rounds $R$")
    ax.set_ylabel("P(correct decision)")
    ax.set_ylim(-0.02, 1.0)
    ax.legend(loc="upper right", frameon=False)
    _save(fig, "adversaries_rounds.png")
    _write_csv(
        "adversaries_rounds.csv",
        ["topology", "rounds", "worst_placement", "worst"],
        rounds_rows,
    )
    _write_csv(
        "adversaries.csv",
        [
            "topology",
            "k",
            "honest",
            "worst_placement",
            "worst",
            "mean_placement",
            "mildest_placement",
        ],
        rows,
    )


def _rounds_until_wrong(
    group: dgrt.DiscussionGroup,
    adversaries: Sequence[int],
    signals: np.ndarray,
    max_rounds: int,
) -> Optional[int]:
    """
    Find how many discussion rounds adversaries need to flip the decision.

    Same model as `dgrt.accuracy_with_adversaries()`, but the opinions are
    updated one round at a time, and the search stops at the first length
    after which the group decides wrongly more often than not.

    :param group: discussion group
    :param adversaries: indices of the adversarial agents
    :param signals: `num_trials x n` initial opinions from `draw_signals()`
    :param max_rounds: largest number of rounds to try
    :return: smallest number of rounds after which the accuracy is below 1/2,
        or `None` if it stays above for `max_rounds` rounds
    """
    idx = list(adversaries)
    opinions = signals.copy()
    opinions[:, idx] = dgrt.ADVERSARY_OPINION
    trust_matrix = dgrt.adversarial_trust_matrix(group, idx)
    rounds_until_wrong = None
    for num_rounds in range(max_rounds + 1):
        if num_rounds > 0:
            opinions = opinions @ trust_matrix.T
        # Tally the votes, a tie counting as half a correct decision.
        num_correct = (opinions > 0).sum(axis=1)
        decisions = np.where(
            2 * num_correct == group.n, 0.5, 2 * num_correct > group.n
        )
        if decisions.mean() < 0.5:
            rounds_until_wrong = num_rounds
            break
    return rounds_until_wrong


def _role(topology: str, agent: int) -> str:
    """
    Name the position of an agent in a topology of `_GROUP_N` agents.

    :param topology: one of `dgrt.TOPOLOGIES`
    :param agent: index of the agent; agent 0 is the leader
    :return: role, e.g., `hub`, `worker`, `root`, or `leaf`
    """
    if topology == "fully connected":
        role = "any agent"
    elif topology == "hub-and-spoke":
        role = "hub" if agent == 0 else "worker"
    elif agent == 0:
        role = "root"
    elif 2 * agent + 1 >= _GROUP_N:
        # In the binary tree, agent `i` has children `2i + 1` and `2i + 2`.
        role = "leaf"
    elif agent <= 2:
        role = "upper orchestrator"
    else:
        role = "lower orchestrator"
    return role


def _topology_tradeoffs() -> None:
    """
    Table III: how each topology handles one adversary, by position (VI-E).
    """
    eval_trials = 200_000
    # A round count is coarse, so a smaller sample suffices to find it.
    rounds_trials = 50_000
    # Long enough for the slowest takeovers we report.
    max_rounds = 150
    rows = []
    for topology in _TOPOLOGY_ORDER:
        group = _homogeneous_group(topology)
        evaluation = group.draw_signals(eval_trials, np.random.default_rng(2))
        honest, _ = dgrt.accuracy_with_adversaries(
            group, [], evaluation, _NUM_ROUNDS
        )
        for agent in range(_GROUP_N):
            one_adversary, _ = dgrt.accuracy_with_adversaries(
                group, [agent], evaluation, _NUM_ROUNDS
            )
            rounds_until_wrong = _rounds_until_wrong(
                group, [agent], evaluation[:rounds_trials], max_rounds
            )
            rows.append(
                [
                    topology,
                    dgrt.num_links(_GROUP_N, topology),
                    agent,
                    _role(topology, agent),
                    f"{honest:.4f}",
                    f"{one_adversary:.4f}",
                    "" if rounds_until_wrong is None else rounds_until_wrong,
                ]
            )
    _write_csv(
        "topology_tradeoffs.csv",
        [
            "topology",
            "links_per_round",
            "adversary",
            "role",
            "honest",
            "one_adversary",
            "rounds_until_wrong",
        ],
        rows,
    )


def _delegation() -> None:
    """
    Fig. 1 and Table II: when sub-agents can replace a strong agent (VI-A).
    """
    fig, ax = _new_axes()
    for i, expert_p in enumerate((0.8, 0.9, 0.95, 0.99)):
        member_ps = np.linspace(0.51, expert_p - 0.005, 120)
        rho_star = [_large_n_break_even_rho(p, expert_p) for p in member_ps]
        ax.plot(member_ps, rho_star, color=_RAMP[i], label=f"$p_e = {expert_p}$")
    # Mark the default pair used throughout the paper.
    example = _large_n_break_even_rho(_MEMBER_P, _EXPERT_P)
    ax.plot(
        [_MEMBER_P],
        [example],
        marker="o",
        markersize=4.5,
        color=_RAMP[1],
        markeredgecolor="white",
    )
    ax.set_xlabel("Sub-agent accuracy $p$")
    ax.set_ylabel(r"Largest error correlation $\rho^*_\infty$")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper left", frameon=False)
    _save(fig, "delegation_frontier.png")
    # Count the weak calls that match a strong agent, for several correlations.
    rhos = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2)
    rows = []
    for member_p, expert_p in ((0.7, 0.9), (0.8, 0.95), (0.9, 0.99)):
        row: List = [member_p, expert_p]
        for rho in rhos:
            n_match = _calls_to_match(member_p, expert_p, rho)
            row.append("" if n_match is None else n_match)
        row.append(f"{_large_n_break_even_rho(member_p, expert_p):.3f}")
        rows.append(row)
    header = ["p", "p_e"] + [f"rho={rho}" for rho in rhos] + ["rho_star_inf"]
    _write_csv("calls_to_match.csv", header, rows)


# #############################################################################


def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _condorcet()
    _correlation()
    _break_even()
    _quality_per_time()
    _weighted()
    _degroot()
    _adversaries()
    _topology_tradeoffs()
    _delegation()


if __name__ == "__main__":
    _main()
