#!/usr/bin/env python

"""
Generate the static figures used by the Lesson09.3 slides.

The script writes into `msml610/lectures_source/figures`:
- `L09.3.beta_posteriors.png`: evolution of Thompson Sampling posteriors
- `L09.3.regret_curves.png`: mean cumulative regret of bandit algorithms

Run from any directory:
> L09_03_generate_slide_figures.py

Import as:

import msml610.tutorials.L09_multi_armed_bandits.L09_03_generate_slide_figures as mtlmabl0gsf
"""

import argparse
import logging
import os
from typing import List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import helpers.hdbg as hdbg
import helpers.hparser as hparser

_LOG = logging.getLogger(__name__)

# Directory storing the figures referenced by the slides.
_FIGURES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "lectures_source",
    "figures",
)


def _beta_pdf(x: np.ndarray, alpha: int, beta: int) -> np.ndarray:
    """
    Compute the Beta(alpha, beta) PDF for integer parameters.

    Use log-space arithmetic to avoid overflow for large parameters.

    :param x: points in (0, 1)
    :param alpha: first shape parameter
    :param beta: second shape parameter
    :return: PDF values at `x`
    """
    # For integers, lgamma(n) is the sum of log(k) for k in 1..n-1.
    log_gamma = lambda n: np.sum(np.log(np.arange(1, n)))
    log_const = log_gamma(alpha + beta) - log_gamma(alpha) - log_gamma(beta)
    pdf = np.exp(
        log_const + (alpha - 1) * np.log(x) + (beta - 1) * np.log(1 - x)
    )
    return pdf


def _plot_beta_posteriors(file_name: str) -> None:
    """
    Plot Thompson Sampling posteriors after 0, 10, 100, and 1000 pulls.

    :param file_name: path of the PNG file to write
    """
    true_means = np.array([0.30, 0.50, 0.55])
    checkpoints = [0, 10, 100, 1000]
    # The plot shows a single run. The seed is chosen so that the run matches
    # the narrative of the slide, which is not the typical behavior.
    rng = np.random.RandomState(207)
    successes = np.zeros(len(true_means), dtype=int)
    failures = np.zeros(len(true_means), dtype=int)
    x = np.linspace(0.001, 0.999, 1000)
    fig, axes = plt.subplots(1, len(checkpoints), figsize=(13, 3))
    num_pulls = 0
    for ax, checkpoint in zip(axes, checkpoints):
        while num_pulls < checkpoint:
            arm = int(rng.beta(1 + successes, 1 + failures).argmax())
            reward = rng.rand() < true_means[arm]
            successes[arm] += reward
            failures[arm] += not reward
            num_pulls += 1
        for arm, mu in enumerate(true_means):
            pdf = _beta_pdf(x, 1 + successes[arm], 1 + failures[arm])
            label = rf"Arm {arm + 1} ($\mu$={mu:.2f})"
            ax.plot(x, pdf, linewidth=2, label=label)
        counts = ", ".join(str(n) for n in successes + failures)
        ax.set_title(f"{checkpoint} pulls: N = ({counts})")
        ax.set_xlabel(r"$\mu$")
        ax.set_yticks([])
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 2)
    axes[0].set_ylabel("Posterior density")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(file_name, dpi=200)
    plt.close(fig)


def _simulate_regret(
    algorithm: str,
    true_means: List[float],
    *,
    num_rounds: int,
    num_runs: int,
    seed: int,
) -> np.ndarray:
    """
    Compute the mean cumulative regret of a Bernoulli bandit algorithm.

    All the runs are simulated together, one round at a time.

    :param algorithm: one of "greedy", "eps_fixed", "eps_decay", "ucb1",
        "thompson"
    :param true_means: success probability of each arm
    :param num_rounds: time horizon T
    :param num_runs: number of independent runs to average
    :param seed: random seed
    :return: mean cumulative regret for each round
    """
    hdbg.dassert_in(
        algorithm, ["greedy", "eps_fixed", "eps_decay", "ucb1", "thompson"]
    )
    rng = np.random.RandomState(seed)
    mu = np.array(true_means)
    num_arms = len(mu)
    runs = np.arange(num_runs)
    pulls = np.zeros((num_runs, num_arms))
    successes = np.zeros((num_runs, num_arms))
    regret = np.zeros((num_runs, num_rounds))
    for t in range(1, num_rounds + 1):
        if algorithm == "thompson":
            arms = rng.beta(1 + successes, 1 + pulls - successes).argmax(axis=1)
        elif t <= num_arms:
            # Initialization: pull each arm once.
            arms = np.full(num_runs, t - 1)
        else:
            means = successes / pulls
            if algorithm == "ucb1":
                arms = (means + np.sqrt(2 * np.log(t) / pulls)).argmax(axis=1)
            else:
                arms = means.argmax(axis=1)
                if algorithm != "greedy":
                    # The decaying schedule is min(1, cK / (d^2 t)), with gap
                    # d = 0.2 and c = 0.2.
                    epsilon = (
                        0.1
                        if algorithm == "eps_fixed"
                        else min(1.0, 5 * num_arms / t)
                    )
                    explore = rng.rand(num_runs) < epsilon
                    random_arms = rng.randint(num_arms, size=num_runs)
                    arms = np.where(explore, random_arms, arms)
        rewards = rng.rand(num_runs) < mu[arms]
        pulls[runs, arms] += 1
        successes[runs, arms] += rewards
        regret[:, t - 1] = mu.max() - mu[arms]
    mean_regret = regret.cumsum(axis=1).mean(axis=0)
    return mean_regret


def _plot_regret_curves(file_name: str) -> None:
    """
    Plot the mean cumulative regret on a linear and on a log-t axis.

    :param file_name: path of the PNG file to write
    """
    true_means = [0.9, 0.7, 0.5, 0.3, 0.1]
    num_rounds = 10000
    num_runs = 150
    # Algorithm name -> (label, color).
    styles = {
        "greedy": ("Greedy", "tab:red"),
        "eps_fixed": (r"$\epsilon$-greedy ($\epsilon$=0.1)", "tab:orange"),
        "eps_decay": (r"Decaying $\epsilon_t$-greedy", "tab:green"),
        "ucb1": ("UCB1", "tab:blue"),
        "thompson": ("Thompson Sampling", "tab:purple"),
    }
    rounds = np.arange(1, num_rounds + 1)
    fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(13, 3.5))
    for algorithm, (label, color) in styles.items():
        _LOG.info("Simulating '%s'", algorithm)
        regret = _simulate_regret(
            algorithm,
            true_means,
            num_rounds=num_rounds,
            num_runs=num_runs,
            seed=42,
        )
        ax_linear.plot(rounds, regret, color=color, linewidth=2, label=label)
        if algorithm in ("eps_decay", "ucb1", "thompson"):
            ax_log.plot(rounds, regret, color=color, linewidth=2, label=label)
    ax_log.set_xscale("log")
    ax_log.set_xlim(10, num_rounds)
    ax_linear.set_title("Linear t axis")
    ax_log.set_title("Log t axis")
    for ax in (ax_linear, ax_log):
        ax.set_xlabel("Round t")
        ax.set_ylabel(r"Mean cumulative regret $L_t$")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(file_name, dpi=200)
    plt.close(fig)


# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    hdbg.dassert_dir_exists(_FIGURES_DIR)
    _plot_beta_posteriors(
        os.path.join(_FIGURES_DIR, "L09.3.beta_posteriors.png")
    )
    _plot_regret_curves(os.path.join(_FIGURES_DIR, "L09.3.regret_curves.png"))


if __name__ == "__main__":
    _main(_parse())
