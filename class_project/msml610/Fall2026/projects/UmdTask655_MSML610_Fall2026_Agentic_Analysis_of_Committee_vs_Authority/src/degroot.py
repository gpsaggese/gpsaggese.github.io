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

import logging
import math
from typing import List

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
