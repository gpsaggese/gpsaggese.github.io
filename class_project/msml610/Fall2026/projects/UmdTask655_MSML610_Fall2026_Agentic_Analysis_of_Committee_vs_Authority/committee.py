"""
Agent-based model of a solo expert vs. a voting committee.

Each agent faces a binary decision with true state `theta` in {-1, +1} and
observes a noisy signal `s = theta + bias + sigma * eps`, voting `sign(s)`.
Committee members' noises `eps` are standard normal with pairwise correlation
`rho` (one-factor model: `eps_i = sqrt(rho) * Z + sqrt(1 - rho) * eta_i`), which
captures shared training, shared bias, and information cascades.

Import as:

import committee as cmte
"""

import logging
import math
from typing import Dict, List, Optional, Tuple, Union
from typing import Dict, List, Optional, Union

import numpy as np
import scipy.integrate as sintegrate
import scipy.optimize as soptimize
import scipy.special as sspecial
import scipy.stats as sstats

import agent as agnt

_LOG = logging.getLogger(__name__)

# Aggregation rules supported by `Committee`.
_AGGREGATIONS = ("majority", "weighted")


# #############################################################################
# Helper functions
# #############################################################################


def _check_rho(rho: float) -> None:
    """
    Check that an error correlation is in [0, 1].

    :param rho: pairwise correlation of the members' signal noise
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"Correlation rho='{rho}' must be in [0, 1]")


def _binomial_majority(
    n: int, q: Union[float, np.ndarray]
) -> Union[float, np.ndarray]:
    """
    Compute the accuracy of a majority vote of `n` independent members.

    A tie (only possible for even `n`) is broken by a fair coin, so it counts as
    half a correct decision.

    :param n: number of members
    :param q: accuracy of each member
    :return: probability that the majority vote is correct
    """
    # `P(Binomial(n, q) >= k)` is the regularized incomplete beta
    # `I_q(k, n-k+1)`, which stays finite at `q = 0` and `q = 1`.
    # `P(Binomial(n, q) >= k)` is the regularized incomplete beta `I_q(k, n-k+1)`,
    # which stays finite at `q = 0` and `q = 1`.
    def _at_least(k: int) -> Union[float, np.ndarray]:
        return sspecial.betainc(k, n - k + 1, q)

    acc = _at_least(n // 2 + 1)
    if n % 2 == 0:
        # Add half the probability of a tie.
        acc = acc + 0.5 * (_at_least(n // 2) - acc)
    return acc


# #############################################################################
# Committee
# #############################################################################


class Committee:
    """
    Aggregate the votes of several agents whose signal noise is correlated.

    Members' noises have pairwise correlation `rho`: at `rho = 0` the committee
    is the Condorcet jury of independent voters, at `rho = 1` every member sees
    the same noise and the committee is no better than one member.
    """

    def __init__(
        self,
        members: List[agnt.Agent],
        *,
        rho: float = 0.0,
        aggregation: str = "majority",
    ) -> None:
        """
        Initialize the committee.

        :param members: agents that vote
        :param rho: pairwise correlation of the members' signal noise
        :param aggregation: how votes are combined
            - `majority`: one member, one vote
            - `weighted`: each vote counts `agnt.Agent.weight` (e.g., `log_odds`
              for Bayesian pooling of independent members)
        """
        if not members:
            raise ValueError("A committee needs at least one member")
        _check_rho(rho)
        if aggregation not in _AGGREGATIONS:
            raise ValueError(
                f"aggregation='{aggregation}' must be one of {_AGGREGATIONS}"
            )
        self.members = list(members)
        self.rho = rho
        self.aggregation = aggregation

    def __repr__(self) -> str:
        return (
            f"Committee(n={self.n}, rho={self.rho}, "
            f"aggregation='{self.aggregation}')"
        )

    @classmethod
    def homogeneous(
        cls, n: int, p: float, *, rho: float = 0.0, aggregation: str = "majority"
    ) -> "Committee":
        """
        Build a committee of `n` identical unbiased agents with accuracy `p`.

        :param n: number of members
        :param p: accuracy of each member
        :param rho: pairwise correlation of the members' signal noise
        :param aggregation: how votes are combined (see `__init__`)
        :return: committee
        """
        if n < 1:
            raise ValueError(f"Committee size n='{n}' must be at least 1")
        members = [agnt.Agent.from_accuracy(p) for _ in range(n)]
        committee = cls(members, rho=rho, aggregation=aggregation)
        return committee

    @property
    def n(self) -> int:
        """
        Return the committee size.
        """
        return len(self.members)

    def decide(
        self, theta: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Decide on each trial by aggregating the members' votes.

        Ties are broken by a fair coin.

        :param theta: true states in {-1, +1}, one per trial
        :param rng: random generator
        :return: decisions in {-1, +1}, one per trial
        """
        num_trials = theta.shape[0]
        # Draw correlated noise from a one-factor model: a shared shock `z`
        # plus an idiosyncratic shock per member.
        z = rng.standard_normal((num_trials, 1))
        eta = rng.standard_normal((num_trials, self.n))
        eps = math.sqrt(self.rho) * z + math.sqrt(1.0 - self.rho) * eta
        # Collect the votes, one column per member.
        votes = np.column_stack(
            [
                agent.vote(theta, eps[:, i])
                for i, agent in enumerate(self.members)
            ]
            [agent.vote(theta, eps[:, i]) for i, agent in enumerate(self.members)]
        )
        # Tally the votes.
        if self.aggregation == "majority":
            weights = np.ones(self.n)
        else:
            weights = np.array([agent.weight for agent in self.members])
        tally = votes @ weights
        # Break ties at random.
        coin = rng.choice([-1, 1], size=num_trials)
        decisions = np.where(tally > 0, 1, np.where(tally < 0, -1, coin))
        return decisions

    def exact_accuracy(self) -> float:
        """
        Compute the exact accuracy of a homogeneous unbiased majority committee.

        :return: probability that the committee decides correctly
        """
        sigmas = {agent.sigma for agent in self.members}
        is_homogeneous = len(sigmas) == 1 and all(
            agent.bias == 0 for agent in self.members
        )
        if self.aggregation != "majority" or not is_homogeneous:
            raise ValueError(
                "Exact accuracy needs identical unbiased members and majority "
                "vote: use `simulate_accuracy()` instead"
            )
        p = self.members[0].accuracy
        acc = majority_accuracy(self.n, p, self.rho)
        return acc


# #############################################################################
# Analysis
# #############################################################################


def simulate_accuracy(
    decider: Union[agnt.Agent, Committee],
    num_trials: int,
    rng: np.random.Generator,
) -> float:
    """
    Estimate the accuracy of an agent or committee by Monte Carlo.

    :param decider: agent or committee to evaluate
    :param num_trials: number of independent decisions to simulate
    :param rng: random generator
    :return: fraction of correct decisions
    """
    theta = rng.choice([-1, 1], size=num_trials)
    decisions = decider.decide(theta, rng)
    acc = float(np.mean(decisions == theta))
    return acc


def majority_accuracy(n: int, p: float, rho: float) -> float:
    """
    Compute the exact accuracy of a majority vote with correlated errors.

    Conditional on the shared shock `Z = z`, members vote independently with
    accuracy `q(z) = Phi((c + sqrt(rho) * z) / sqrt(1 - rho))` where
    `c = Phi^{-1}(p)`, so the accuracy is `E_Z[P(Binomial(n, q(Z)) > n / 2)]`.

    Examples:
    - `majority_accuracy(5, 0.7, 0.0)` -> 0.837 (Condorcet, independent)
    - `majority_accuracy(5, 0.7, 1.0)` -> 0.7 (one member's accuracy)

    :param n: committee size
    :param p: accuracy of each member
    :param rho: pairwise correlation of the members' signal noise
    :return: probability that the majority is correct
    """
    agnt.check_accuracy(p)
    _check_rho(rho)
    if n < 1:
        raise ValueError(f"Committee size n='{n}' must be at least 1")
    # Handle the closed-form cases.
    if n == 1 or rho == 1.0:
        return p
    if rho == 0.0:
        return float(_binomial_majority(n, p))
    # Integrate over the shared shock.
    c = sstats.norm.ppf(p)
    sqrt_rho = math.sqrt(rho)
    sqrt_one_minus_rho = math.sqrt(1.0 - rho)

    # Use raw special functions: the `scipy.stats` wrappers are ~10x slower.
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def _integrand(z: float) -> float:
        q = sspecial.ndtr((c + sqrt_rho * z) / sqrt_one_minus_rho)
        density = inv_sqrt_2pi * math.exp(-0.5 * z * z)
        val = float(_binomial_majority(n, q)) * density
        return val

    # The integrand steps from 0 to 1 around `z0 = -c / sqrt(rho)`, where
    # `q(z) = 1/2`. The step's width is about the binomial noise
    # `1 / (2 sqrt(n))` divided by the slope `q'(z0)`, which is tiny for large
    # `n` or `rho -> 1`: put breakpoints across it so the integrator resolves
    # it.
    lo, hi = -12.0, 12.0
    z0 = -c / sqrt_rho
    width = sqrt_one_minus_rho / (2.0 * sqrt_rho * math.sqrt(n)) / inv_sqrt_2pi
    offsets = np.array([-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16])
    points = [z for z in z0 + width * offsets if lo < z < hi] or None
    acc, _ = sintegrate.quad(_integrand, lo, hi, points=points, limit=500)
    # As `rho -> 1`, `q(z)` becomes a step at `z0 = -c / sqrt(rho)`: tell the
    # integrator where it is.
    lo, hi = -12.0, 12.0
    z0 = -c / sqrt_rho
    points = [z0] if lo < z0 < hi else None
    acc, _ = sintegrate.quad(_integrand, lo, hi, points=points, limit=200)
    return float(acc)


def break_even_rho(n: int, member_p: float, expert_p: float) -> Optional[float]:
    """
    Find the error correlation at which the committee ties the expert.

    The committee's accuracy falls from its Condorcet value at `rho = 0` to
    `member_p` at `rho = 1`, so a crossing exists only when the independent
    committee beats the expert and a single member does not.

    :param n: committee size
    :param member_p: accuracy of each member
    :param expert_p: accuracy of the solo expert
    :return: `rho*` such that the committee wins only for `rho < rho*`, or
        `None` when there is no crossing in (0, 1)
    """
    agnt.check_accuracy(expert_p)

    def _gap(rho: float) -> float:
        return majority_accuracy(n, member_p, rho) - expert_p

    if _gap(0.0) <= 0 or _gap(1.0) >= 0:
        return None
    rho_star = soptimize.brentq(_gap, 0.0, 1.0, xtol=1e-6)
    return float(rho_star)


def compare(
    expert_p: float,
    member_p: float,
    rho: float,
    n: int,
    *,
    num_trials: int = 20_000,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Compare a solo expert with a majority committee, exactly and by simulation.

    :param expert_p: accuracy of the solo expert
    :param member_p: accuracy of each committee member
    :param rho: pairwise correlation of the members' signal noise
    :param n: committee size
    :param num_trials: number of simulated decisions per decision-maker
    :param seed: seed of the random generator
    :return: dictionary with
        - `expert_exact`, `committee_exact`: exact accuracies
        - `expert_sim`, `committee_sim`: simulated accuracies
        - `stderr`: largest standard error of the two simulated accuracies
    """
    _LOG.debug(
        "expert_p='%s' member_p='%s' rho='%s' n='%s' num_trials='%s'",
        expert_p,
        member_p,
        rho,
        n,
        num_trials,
    )
    rng = np.random.default_rng(seed)
    expert = agnt.Agent.from_accuracy(expert_p)
    committee = Committee.homogeneous(n, member_p, rho=rho)
    expert_sim = simulate_accuracy(expert, num_trials, rng)
    committee_sim = simulate_accuracy(committee, num_trials, rng)
    stderr = max(
        math.sqrt(acc * (1.0 - acc) / num_trials)
        for acc in (expert_sim, committee_sim)
    )
    res = {
        "expert_exact": expert.accuracy,
        "expert_sim": expert_sim,
        "committee_exact": committee.exact_accuracy(),
        "committee_sim": committee_sim,
        "stderr": stderr,
    }
    _LOG.debug("res='%s'", res)
    return res


# #############################################################################
# Coordination cost
# #############################################################################


def decision_time(
    n: int, *, time_per_member: float, fixed_time: float = 1.0
) -> float:
    """
    Compute the time a group of `n` deciders takes, linear in `n`.

    `T(n) = fixed_time + time_per_member * n`: every decision costs
    `fixed_time` (gathering information, acting), and each member adds
    `time_per_member` of deliberation. A solo expert takes `T(1)`.

    :param n: number of deciders
    :param time_per_member: deliberation time each member adds
    :param fixed_time: time any decision takes regardless of group size
    :return: decision time
    """
    if n < 1:
        raise ValueError(f"Committee size n='{n}' must be at least 1")
    if time_per_member < 0 or fixed_time < 0:
        raise ValueError(
            f"Times must be non-negative: time_per_member='{time_per_member}' "
            f"fixed_time='{fixed_time}'"
        )
    t = fixed_time + time_per_member * n
    return t


def quality_per_time(
    n: int,
    p: float,
    rho: float,
    *,
    time_per_member: float,
    fixed_time: float = 1.0,
) -> float:
    """
    Compute a majority committee's accuracy per unit of decision time.

    :param n: committee size
    :param p: accuracy of each member
    :param rho: pairwise correlation of the members' signal noise
    :param time_per_member: deliberation time each member adds
    :param fixed_time: time any decision takes regardless of group size
    :return: `majority_accuracy(n, p, rho) / T(n)`
    """
    acc = majority_accuracy(n, p, rho)
    t = decision_time(n, time_per_member=time_per_member, fixed_time=fixed_time)
    qpt = acc / t
    return qpt


def optimal_committee_size(
    p: float,
    rho: float,
    *,
    time_per_member: float,
    fixed_time: float = 1.0,
    max_n: int = 100_001,
) -> Tuple[int, float]:
    """
    Find the odd committee size with the highest quality per unit time.

    The search stops once even a perfect committee (accuracy 1) could not
    beat the best size so far, i.e., once `1 / T(n)` drops below it.

    :param p: accuracy of each member
    :param rho: pairwise correlation of the members' signal noise
    :param time_per_member: deliberation time each member adds, positive
    :param fixed_time: time any decision takes regardless of group size
    :param max_n: largest size to consider
    :return: best odd size and its quality per unit time
    """
    if time_per_member <= 0:
        raise ValueError(
            f"time_per_member='{time_per_member}' must be positive, or the "
            "best committee is infinitely large"
        )
    kwargs = {"time_per_member": time_per_member, "fixed_time": fixed_time}
    best_n = 1
    best_qpt = quality_per_time(1, p, rho, **kwargs)
    for n in range(3, max_n + 1, 2):
        # No larger committee can beat `best_qpt` once `1 / T(n)` cannot.
        if 1.0 / decision_time(n, **kwargs) <= best_qpt:
            break
        qpt = quality_per_time(n, p, rho, **kwargs)
        if qpt > best_qpt:
            best_n, best_qpt = n, qpt
    return best_n, best_qpt
