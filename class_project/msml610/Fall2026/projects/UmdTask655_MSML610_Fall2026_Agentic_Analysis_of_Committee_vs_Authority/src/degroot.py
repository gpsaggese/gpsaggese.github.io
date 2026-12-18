"""
DeGroot opinion dynamics for a group deciding a binary question.

Each agent starts from its noisy signal `x_i(0) = s_i = theta + sigma_i * eps_i`
(see `agent.py`), with noises correlated by `rho` as in `committee.py`. Every
round, agents replace their opinion with a weighted average of the opinions
they listen to: `x(t+1) = W x(t)`, where the trust matrix `W` is row-stochastic.

The trust matrix is `W = (1 - lambda) I + lambda A`, where `A` spreads trust
over an agent's neighbors in the communication topology and `lambda` is the
social influence (how far an agent moves toward others each round). Opinions
converge to the consensus `pi . s`, where `pi` is the left eigenvector of `W`
for eigenvalue 1: `pi_i` is agent `i`'s influence on the final consensus.

Import as:

import degroot as dgrt
"""

import itertools
import logging
import math
from typing import Iterable, List, Tuple

import numpy as np
import scipy.stats as sstats

import agent as agnt

_LOG = logging.getLogger(__name__)

# Communication topologies supported by `build_adjacency()`.
TOPOLOGIES = ("fully connected", "hub-and-spoke", "hierarchical")

# Ways an agent can split its trust among its neighbors.
TRUST_RULES = ("equal", "competence")


# #############################################################################
# Network
# #############################################################################


def build_adjacency(n: int, topology: str) -> np.ndarray:
    """
    Build who-listens-to-whom for a communication topology.

    Agent 0 is the leader: the hub of `hub-and-spoke` and the root of
    `hierarchical`.

    :param n: number of agents, at least 2
    :param topology: one of `TOPOLOGIES`
        - `fully connected`: everyone listens to everyone
        - `hub-and-spoke`: members listen only to the leader, who listens to
          all members
        - `hierarchical`: a binary tree; each agent listens to its parent and
          its children
    :return: `n x n` 0/1 matrix with `adj[i, j] = 1` if `i` listens to `j`, and
        a zero diagonal
    """
    if n < 2:
        raise ValueError(f"A discussion needs n='{n}' >= 2 agents")
    adj = np.zeros((n, n))
    if topology == "fully connected":
        adj[:, :] = 1.0
    elif topology == "hub-and-spoke":
        adj[0, 1:] = 1.0
        adj[1:, 0] = 1.0
    elif topology == "hierarchical":
        for child in range(1, n):
            parent = (child - 1) // 2
            adj[child, parent] = 1.0
            adj[parent, child] = 1.0
    else:
        raise ValueError(f"topology='{topology}' must be one of {TOPOLOGIES}")
    np.fill_diagonal(adj, 0.0)
    return adj


def num_links(n: int, topology: str) -> int:
    """
    Count the communication links of a topology.

    :param n: number of agents, at least 2
    :param topology: one of `TOPOLOGIES`
    :return: number of pairs of agents that talk to each other:
        `n (n - 1) / 2` when fully connected, `n - 1` for a tree or a star
    """
    adj = build_adjacency(n, topology)
    links = int(np.triu(adj).sum())
    return links


def discussion_time(
    n: int,
    topology: str,
    num_rounds: int,
    *,
    time_per_link: float,
    fixed_time: float = 1.0,
) -> float:
    """
    Compute the time a discussion takes, linear in the messages exchanged.

    `time = fixed_time + time_per_link * L * R`: every decision costs
    `fixed_time` (gathering information, acting), and in each of the `R`
    rounds every one of the `L` links carries one exchange that takes
    `time_per_link`. A solo expert has no links and takes `fixed_time`.

    :param n: number of agents, at least 2
    :param topology: one of `TOPOLOGIES`
    :param num_rounds: number of discussion rounds `R`
    :param time_per_link: time one link takes in one round
    :param fixed_time: time any decision takes regardless of the discussion
    :return: decision time
    """
    if num_rounds < 0:
        raise ValueError(f"num_rounds='{num_rounds}' must be non-negative")
    if time_per_link < 0 or fixed_time < 0:
        raise ValueError(
            f"Times must be non-negative: time_per_link='{time_per_link}' "
            f"fixed_time='{fixed_time}'"
        )
    links = num_links(n, topology)
    time = fixed_time + time_per_link * links * num_rounds
    return time


# #############################################################################
# DiscussionGroup
# #############################################################################


class DiscussionGroup:
    """
    Agents who discuss by repeatedly averaging the opinions they trust.
    """

    def __init__(
        self,
        members: List[agnt.Agent],
        *,
        topology: str = "fully connected",
        social_weight: float = 0.5,
        rho: float = 0.0,
        trust: str = "equal",
    ) -> None:
        """
        Initialize the group.

        :param members: agents; `members[0]` is the leader
        :param topology: one of `TOPOLOGIES`
        :param social_weight: `lambda` in (0, 1), the weight an agent puts on
            its neighbors each round (the rest stays on its own opinion)
        :param rho: pairwise correlation of the members' signal noise, in
            [0, 1)
        :param trust: how an agent splits trust among its neighbors
            - `equal`: equally
            - `competence`: in proportion to each neighbor's precision
              `1 / sigma^2`
        """
        if not 0.0 < social_weight < 1.0:
            raise ValueError(
                f"social_weight='{social_weight}' must be in (0, 1)"
            )
        if not 0.0 <= rho < 1.0:
            raise ValueError(f"rho='{rho}' must be in [0, 1)")
        if trust not in TRUST_RULES:
            raise ValueError(f"trust='{trust}' must be one of {TRUST_RULES}")
        self.members = list(members)
        self.topology = topology
        self.social_weight = social_weight
        self.rho = rho
        self.trust = trust
        self.sigmas = np.array([agent.sigma for agent in self.members])
        self.trust_matrix = self._build_trust_matrix()

    def __repr__(self) -> str:
        return (
            f"DiscussionGroup(n={self.n}, topology='{self.topology}', "
            f"social_weight={self.social_weight}, rho={self.rho}, "
            f"trust='{self.trust}')"
        )

    @property
    def n(self) -> int:
        """
        Return the group size.
        """
        return len(self.members)

    def noise_covariance(self) -> np.ndarray:
        """
        Return the covariance of the members' signal noise `sigma_i * eps_i`.
        """
        corr = np.full((self.n, self.n), self.rho)
        np.fill_diagonal(corr, 1.0)
        cov = np.outer(self.sigmas, self.sigmas) * corr
        return cov

    def influence(self) -> np.ndarray:
        """
        Return each agent's weight in the final consensus.

        :return: `pi`, the left eigenvector of the trust matrix for eigenvalue
            1, normalized to sum to 1
        """
        eigvals, eigvecs = np.linalg.eig(self.trust_matrix.T)
        idx = int(np.argmin(np.abs(eigvals - 1.0)))
        pi = np.real(eigvecs[:, idx])
        pi = pi / pi.sum()
        return pi

    def effective_voices(self) -> float:
        """
        Return the effective number of equally influential agents.

        :return: `1 / sum pi^2`, from 1 (one agent decides) to `n` (equal say)
        """
        pi = self.influence()
        n_eff = 1.0 / float(np.sum(pi**2))
        return n_eff

    def consensus_accuracy(self) -> float:
        """
        Compute the exact accuracy of the consensus the discussion converges to.

        The consensus is `pi . s = theta + pi . (sigma * eps)`, a Gaussian with
        mean `theta`, so it picks the right sign with probability
        `Phi(1 / sd)`.

        :return: probability that the consensus is correct
        """
        pi = self.influence()
        sd = math.sqrt(float(pi @ self.noise_covariance() @ pi))
        acc = float(sstats.norm.cdf(1.0 / sd))
        return acc

    def optimal_pooling_accuracy(self) -> float:
        """
        Compute the accuracy of the best linear pooling of the signals.

        This is the benchmark for any aggregation: weights proportional to
        `Sigma^{-1} 1` give an estimate of `theta` with variance
        `1 / (1' Sigma^{-1} 1)`.

        :return: probability that the optimally pooled signal is correct
        """
        cov = self.noise_covariance()
        ones = np.ones(self.n)
        precision = float(ones @ np.linalg.solve(cov, ones))
        acc = float(sstats.norm.cdf(math.sqrt(precision)))
        return acc

    def draw_signals(
        self, num_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Draw the members' initial opinions when the true state is `+1`.

        The model is symmetric in `theta`, so fixing `theta = +1` loses nothing:
        an opinion is correct when it is positive.

        :param num_trials: number of independent discussions
        :param rng: random generator
        :return: `num_trials x n` initial opinions
        """
        z = rng.standard_normal((num_trials, 1))
        eta = rng.standard_normal((num_trials, self.n))
        eps = math.sqrt(self.rho) * z + math.sqrt(1.0 - self.rho) * eta
        signals = 1.0 + eps * self.sigmas
        return signals

    def discuss(self, opinions: np.ndarray, num_rounds: int) -> np.ndarray:
        """
        Run `num_rounds` rounds of DeGroot updating.

        :param opinions: `num_trials x n` initial opinions
        :param num_rounds: number of rounds
        :return: `(num_rounds + 1) x num_trials x n` opinions, round 0 first
        """
        path = [opinions]
        for _ in range(num_rounds):
            path.append(path[-1] @ self.trust_matrix.T)
        path_out = np.stack(path)
        return path_out

    def accuracy_by_round(
        self, num_rounds: int, num_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Estimate the accuracy of a majority vote after each round by simulation.

        Round 0 is simultaneous voting on the raw signals. Ties are broken by a
        fair coin.

        :param num_rounds: number of rounds
        :param num_trials: number of simulated discussions
        :param rng: random generator
        :return: accuracies for rounds `0, ..., num_rounds`
        """
        path = self.discuss(self.draw_signals(num_trials, rng), num_rounds)
        num_correct = (path > 0).sum(axis=2)
        coin = rng.random((num_rounds + 1, num_trials)) < 0.5
        correct = np.where(
            2 * num_correct == self.n, coin, 2 * num_correct > self.n
        )
        acc = correct.mean(axis=1)
        return acc

    def _build_trust_matrix(self) -> np.ndarray:
        """
        Build the row-stochastic trust matrix `W = (1 - lambda) I + lambda A`.
        """
        adj = build_adjacency(self.n, self.topology)
        if self.trust == "competence":
            adj = adj * (1.0 / self.sigmas**2)[np.newaxis, :]
        neighbor_trust = adj / adj.sum(axis=1, keepdims=True)
        trust_matrix = (1.0 - self.social_weight) * np.eye(
            self.n
        ) + self.social_weight * neighbor_trust
        return trust_matrix


# #############################################################################
# Constructors
# #############################################################################


def make_group(
    n: int,
    member_p: float,
    *,
    leader_p: float,
    topology: str,
    social_weight: float,
    rho: float,
    trust: str = "equal",
) -> DiscussionGroup:
    """
    Build a group of `n` agents whose leader (agent 0) may differ in accuracy.

    :param n: group size
    :param member_p: accuracy of each non-leader agent
    :param leader_p: accuracy of agent 0
    :param topology: one of `TOPOLOGIES`
    :param social_weight: `lambda` in (0, 1)
    :param rho: pairwise correlation of the signal noise, in [0, 1)
    :param trust: one of `TRUST_RULES`
    :return: discussion group
    """
    members = [agnt.Agent.from_accuracy(leader_p)] + [
        agnt.Agent.from_accuracy(member_p) for _ in range(n - 1)
    ]
    group = DiscussionGroup(
        members,
        topology=topology,
        social_weight=social_weight,
        rho=rho,
        trust=trust,
    )
    return group


# #############################################################################
# Adversaries
# #############################################################################


# Opinion an adversary holds throughout: the wrong state `-1`, as far below the
# decision boundary as an average honest signal is above it.
ADVERSARY_OPINION = -1.0


def adversarial_trust_matrix(
    group: DiscussionGroup, adversaries: Iterable[int]
) -> np.ndarray:
    """
    Build the trust matrix of a group in which some agents are adversaries.

    An adversary is stubborn: it listens to no one, so its row of `W` is the
    identity row. Honest agents do not know who the adversaries are and keep
    trusting them as before.

    :param group: discussion group
    :param adversaries: indices of the adversarial agents
    :return: `n x n` row-stochastic trust matrix
    """
    idx = list(adversaries)
    trust_matrix = group.trust_matrix.copy()
    trust_matrix[idx, :] = 0.0
    trust_matrix[idx, idx] = 1.0
    return trust_matrix


def accuracy_with_adversaries(
    group: DiscussionGroup,
    adversaries: Iterable[int],
    signals: np.ndarray,
    num_rounds: int,
) -> Tuple[float, np.ndarray]:
    """
    Estimate the accuracy of a majority vote after discussing with adversaries.

    Adversaries hold `ADVERSARY_OPINION` from the start and never move, so they
    always vote wrong; honest agents start from their signals. After
    `num_rounds` rounds all `n` agents vote, adversaries included. A tie counts
    as half a correct decision (the expected value of a fair coin), so that
    placements scored on the same signals differ only through the discussion.

    :param group: discussion group
    :param adversaries: indices of the adversarial agents
    :param signals: `num_trials x n` initial opinions from `draw_signals()`;
        the adversaries' columns are ignored
    :param num_rounds: number of discussion rounds
    :return: probability that the group decides correctly, and each agent's
        probability of voting correctly
    """
    idx = list(adversaries)
    opinions = signals.copy()
    opinions[:, idx] = ADVERSARY_OPINION
    # Run all the rounds at once: `x(T) = W^T x(0)`, with `W^T` the `T`-th
    # power of the trust matrix.
    trust_matrix = adversarial_trust_matrix(group, idx)
    rounds_matrix = np.linalg.matrix_power(trust_matrix, num_rounds)
    final = opinions @ rounds_matrix.T
    # Tally the votes.
    correct_votes = final > 0
    num_correct = correct_votes.sum(axis=1)
    decisions = np.where(
        2 * num_correct == group.n, 0.5, 2 * num_correct > group.n
    )
    acc = float(decisions.mean())
    vote_acc = correct_votes.mean(axis=0)
    return acc, vote_acc


def worst_adversaries(
    group: DiscussionGroup,
    num_adversaries: int,
    signals: np.ndarray,
    num_rounds: int,
) -> Tuple[Tuple[int, ...], float]:
    """
    Find where adversaries minimize the chance of a correct decision.

    Search every placement exhaustively, scoring all of them on the same
    signals so that they differ by placement and not by sampling noise. This
    takes `C(n, k)` simulations: a few hundred for groups of up to 15 agents.

    :param group: discussion group
    :param num_adversaries: number of adversaries `k`, in [1, n)
    :param signals: `num_trials x n` initial opinions from `draw_signals()`
    :param num_rounds: number of discussion rounds
    :return: indices of the adversaries in the worst placement, and the
        group's accuracy with them
    """
    if not 1 <= num_adversaries < group.n:
        raise ValueError(
            f"num_adversaries='{num_adversaries}' must be in [1, {group.n})"
        )
    worst_placement: Tuple[int, ...] = ()
    worst_acc = math.inf
    for placement in itertools.combinations(range(group.n), num_adversaries):
        acc, _ = accuracy_with_adversaries(
            group, placement, signals, num_rounds
        )
        # Keep the first placement among equally bad ones.
        if acc < worst_acc:
            worst_placement, worst_acc = placement, acc
    _LOG.debug(
        "Worst placement='%s' with accuracy='%s'", worst_placement, worst_acc
    )
    return worst_placement, worst_acc
