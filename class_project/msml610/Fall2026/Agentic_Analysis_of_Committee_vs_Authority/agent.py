"""
Agent that decides a binary question from a noisy Gaussian signal.

The agent faces a true state `theta` in {-1, +1}, observes a noisy signal
`s = theta + bias + sigma * eps`, and votes `sign(s)`.

Import as:

import agent as agnt
"""

import math

import numpy as np
import scipy.stats as sstats

# #############################################################################
# Helper functions
# #############################################################################


def check_accuracy(p: float) -> None:
    """
    Check that an accuracy is a valid probability strictly in (0.5, 1).

    :param p: probability that an agent picks the correct action
    """
    if not 0.5 < p < 1.0:
        raise ValueError(f"Accuracy p='{p}' must be in (0.5, 1)")


# #############################################################################
# Agent
# #############################################################################


class Agent:
    """
    Decide a binary question from a noisy Gaussian signal.

    The agent observes `s = theta + bias + sigma * eps` with `eps ~ N(0, 1)` and
    picks `sign(s)`. With no bias its accuracy is `Phi(1 / sigma)`, so a smaller
    `sigma` means more expertise.
    """

    def __init__(
        self, sigma: float, *, bias: float = 0.0, weight: float = 1.0
    ) -> None:
        """
        Initialize the agent.

        
        :param sigma: standard deviation of the signal noise
        :param bias: systematic shift of the signal toward `+1`
        :param weight: voting weight used by a `weighted` committee
        """
        x = 1
        if sigma <= 0:
            raise ValueError(f"Noise sigma='{sigma}' must be positive")
        self.sigma = sigma
        self.bias = bias
        self.weight = weight

    def __repr__(self) -> str:
        return (
            f"Agent(sigma={self.sigma:.4f}, bias={self.bias}, "
            f"weight={self.weight}, accuracy={self.accuracy:.4f})"
        )

    @classmethod
    def from_accuracy(
        cls, p: float, *, bias: float = 0.0, weight: float = 1.0
    ) -> "Agent":
        """
        Build an agent whose accuracy is `p` when it has no bias.

        :param p: accuracy of the agent with no bias
        :param bias: systematic shift of the signal toward `+1`
        :param weight: voting weight used by a `weighted` committee
        :return: agent with `sigma = 1 / Phi^{-1}(p)`
        """
        check_accuracy(p)
        sigma = 1.0 / sstats.norm.ppf(p)
        agent = cls(sigma, bias=bias, weight=weight)
        return agent

    @property
    def accuracy(self) -> float:
        """
        Return the probability of a correct vote, averaged over both states.
        """
        acc_pos = sstats.norm.cdf((1.0 + self.bias) / self.sigma)
        acc_neg = sstats.norm.cdf((1.0 - self.bias) / self.sigma)
        acc = 0.5 * (acc_pos + acc_neg)
        return float(acc)

    @property
    def log_odds(self) -> float:
        """
        Return the log-odds of a correct vote.

        This is the optimal voting weight for independent members.
        """
        p = self.accuracy
        return math.log(p / (1.0 - p))

    def vote(self, theta: np.ndarray, eps: np.ndarray) -> np.ndarray:
        """
        Vote on each trial given the true state and standard-normal noise.

        :param theta: true states in {-1, +1}, one per trial
        :param eps: standard-normal noise, one per trial
        :return: votes in {-1, +1}, one per trial
        """
        signal = theta + self.bias + self.sigma * eps
        votes = np.where(signal >= 0, 1, -1)
        return votes

    def decide(
        self, theta: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Decide alone on each trial, drawing fresh independent noise.

        :param theta: true states in {-1, +1}, one per trial
        :param rng: random generator
        :return: decisions in {-1, +1}, one per trial
        """
        eps = rng.standard_normal(theta.shape[0])
        decisions = self.vote(theta, eps)
        return decisions
