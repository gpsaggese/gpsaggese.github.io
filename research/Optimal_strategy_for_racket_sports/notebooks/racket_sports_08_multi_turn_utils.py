"""
Utilities for the `racket_sports_08_multi_turn` notebook.

The best target over several shots (#1232): a rally of at most `H` shots,
solved exactly by backward induction on the Milestone 2 model. The landing
points, the flight times, and the reach are the functions of the notebook 01
utils, with no copied math.

- State: the cell the hitter hits from, and the position of the opponent
- Action: the target cell, at a fixed ball speed
- Transition, for each sampled landing point:
  - Out: the hitter loses the point
  - In and not reached: the hitter wins the point, the Milestone 2 winner
  - In and reached: the opponent hits next from the cell of the landing point,
    while the hitter recovers toward the center of their baseline
- Value: `V_H(s) = max_a E[win now + reached * (1 - V_{H-1}(s'))]`, with
  `V_0 = 1`, so a ball reached after the last shot is lost by the hitter, and
  `V_1` is the Milestone 2 map
- Reach: a `ReachRule`, passed to `build_rally_model()`; the only one so far is
  `NO_BOUNCE_RULE`, the rule of Milestone 2, where the point ends at the first
  bounce unless the opponent is already there, so all the current results are
  results of the no-bounce model
- Bounds: an odd `H` gives a lower bound and an even `H` an upper bound of the
  value of a rally with no limit on the shots

Every shot is seen from the hitter: they hit from `y > 0` toward `y < 0`, as
player 2 in Milestone 2. After each shot the court turns by 180 degrees, `(x,
y) -> (-x, -y)`, which keeps the deuce side on the deuce side.

Import as:

import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_08_multi_turn_utils as rosfrsnrs0mtu
"""

import dataclasses
import logging
from typing import Any, Callable, Dict, List, Tuple

import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebo
import helpers.hprint as hprint
import matplotlib.collections as mcollections
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from tqdm.autonotebook import tqdm

import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_01_shot_probability_utils as rosfrsnrs0spu
import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_05_variable_sensitivity_utils as rosfrsnrs0vsu
from research.Optimal_strategy_for_racket_sports import (
    racket_params,
    racket_scoring,
    racket_strategy_utils,
)

_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    _LOG.debug(hprint.to_str("notebook_log"))
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Settings
# #############################################################################

_SPORTS = {
    sport.name: sport
    for sport in (racket_params.TENNIS, racket_params.PICKLEBALL)
}

# What each scenario changes from the defaults of notebook 05. The ball speed
# is fixed in both: it is not an action.
# - "defaults": the Milestone 2 defaults, with the ball at `v0`
# - "slow_ball_corner": the slow ball and the fast player of the corner runs of
#   notebook 05, the 2 slider ends; a corner case, not a realistic setting
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "defaults": {},
    "slow_ball_corner": {
        "ball_speed": rosfrsnrs0vsu.BALL_SPEED_MIN_MPS,
        "v_p": rosfrsnrs0vsu.V_P_MAX_MPS,
    },
}


# #############################################################################
# ExperimentConfig
# #############################################################################


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    """
    How much the notebook runs, and when the backward induction stops.
    """

    # Sports to run.
    sports: Tuple[str, ...]
    # Grid `(n_x, n_y)` of the targets and of the hitter, per sport.
    grid_size: Dict[str, Tuple[int, int]]
    # Monte Carlo samples per target, per scenario of `SCENARIOS`.
    n_samples: Dict[str, int]
    # Stop at the first odd `H` where the 2 bounds are closer than `gap_tol` in
    # every state, or at `H = max_h`.
    gap_tol: float
    max_h: int
    # Random states of the check of the interpolation.
    n_check_points: int


_FULL_CONFIG = ExperimentConfig(
    sports=("Tennis", "Pickleball"),
    grid_size=rosfrsnrs0spu.HEATMAP_GRID_SIZE,
    # The corner keeps almost every ball in play, so it costs about 10 times
    # more per sample than the defaults.
    n_samples={"defaults": 5000, "slow_ball_corner": 2000},
    gap_tol=0.01,
    max_h=20,
    n_check_points=200,
)
# Coarser cells, so a reduced result does not compare cell by cell with a full
# one, unlike in notebooks 05 and 07: the cost is the states times the targets
# times the samples, and the first 2 grow much faster with the grid.
_REDUCED_CONFIG = dataclasses.replace(
    _FULL_CONFIG,
    grid_size={"Tennis": (4, 8), "Pickleball": (4, 5)},
    # More than 1,000, since fewer is slower (see `HEATMAP_N_SAMPLES`).
    n_samples={"defaults": 1100, "slow_ball_corner": 1100},
    n_check_points=50,
)


def get_experiment_config(run_full: bool) -> ExperimentConfig:
    """
    Get how much of the experiment to run.

    :param run_full: True for the full run, on the Milestone 2 grids; False
        for the reduced run of about a minute, on coarse grids
    :return: the configuration
    """
    _LOG.debug(hprint.to_str("run_full"))
    hdbg.dassert_isinstance(run_full, bool, "run_full must be a bool")
    config = _FULL_CONFIG if run_full else _REDUCED_CONFIG
    return config


def get_rally_settings(
    sport_name: str, scenario: str, config: ExperimentConfig
) -> Dict[str, Any]:
    """
    Get the settings of a rally: a scenario on the default deuce serve.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: a scenario of `SCENARIOS`
    :param config: how much to run
    :return: settings with the keys of `get_default_settings()` of notebook 05,
        so that `settings_to_string()` rebuilds them (P6)
    """
    _LOG.debug(hprint.to_str("sport_name scenario"))
    hdbg.dassert_in(scenario, SCENARIOS, "Unknown scenario")
    n_x, n_y = config.grid_size[sport_name]
    settings: Dict[str, Any] = rosfrsnrs0vsu.get_default_settings(
        sport_name, n_samples=config.n_samples[scenario]
    )
    settings.update(SCENARIOS[scenario], n_x=n_x, n_y=n_y)
    return settings


# #############################################################################
# ReachRule
# #############################################################################


@dataclasses.dataclass(frozen=True)
class ReachRule:
    """
    When the opponent reaches a ball, so that the rally goes on.

    The rest of the module does not depend on the rule: to change it, pass
    another one to `build_rally_model()` or `run_rally()`.
    """

    # Name in the tables and in the titles of the figures.
    name: str
    # `is_reached(hitter_xy, opponent_x, opponent_y, x, y, flight_time_s,
    # settings)`: whether the opponent reaches each landing point `(x, y)`. All
    # the arrays have one entry per pair of an opponent and a landing point.
    is_reached: Callable[..., np.ndarray]
    # `get_farthest_run_m(court, settings)`: a distance from the opponent beyond
    # which no landing point is ever reached, from any hitter. The solver skips
    # those pairs, so a value that is too small drops reached balls; `np.inf` is
    # always right, only slower.
    get_farthest_run_m: Callable[
        [racket_params.CourtGeometry, Dict[str, Any]], float
    ]


def _is_reached_no_bounce(
    hitter_xy: Tuple[float, float],
    opponent_x: np.ndarray,
    opponent_y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    flight_time_s: np.ndarray,
    settings: Dict[str, Any],
) -> np.ndarray:
    """
    Apply `compute_is_reached()` of Milestone 2: the opponent must be at the
    landing point when the ball lands.

    :param hitter_xy: where the shot is hit; this rule does not use it
    :param opponent_x: `x` of the opponent of each pair
    :param opponent_y: `y` of the opponent of each pair
    :param x: landing `x` of each pair
    :param y: landing `y` of each pair
    :param flight_time_s: flight time of each pair
    :param settings: the settings, for `t_r` and `v_p`
    :return: True where the opponent reaches the ball
    """
    _ = hitter_xy
    # The landing points seen from the opponent, who is then at (0, 0), so one
    # call covers many positions of the opponent.
    is_reached: np.ndarray = rosfrsnrs0spu.compute_is_reached(
        (0.0, 0.0),
        x - opponent_x,
        y - opponent_y,
        flight_time_s,
        settings["t_r"],
        settings["v_p"],
    )
    return is_reached


def _get_farthest_run_no_bounce(
    court: racket_params.CourtGeometry, settings: Dict[str, Any]
) -> float:
    """
    Get the run of the opponent during the longest flight, corner to corner.

    :param court: court geometry
    :param settings: the settings, for `ball_speed`, `t_r`, and `v_p`
    :return: the distance in meters
    """
    half_width, half_length = court.width_m / 2, court.length_m / 2
    longest_flight_s = rosfrsnrs0spu.compute_flight_time(
        (-half_width, half_length),
        np.array([half_width]),
        np.array([-half_length]),
        settings["ball_speed"],
    )[0]
    farthest_run_m = settings["v_p"] * max(
        0.0, float(longest_flight_s) - settings["t_r"]
    )
    return float(farthest_run_m)


# The rule of Milestone 2. It ends the point at the first bounce, so with the
# defaults almost no rally gets to a second shot.
NO_BOUNCE_RULE = ReachRule(
    name="no-bounce model",
    is_reached=_is_reached_no_bounce,
    get_farthest_run_m=_get_farthest_run_no_bounce,
)


# #############################################################################
# RallyModel
# #############################################################################


@dataclasses.dataclass(frozen=True)
class RallyModel:
    """
    The states, the targets, and the sampled landing points of a rally.

    The landing points do not depend on the state, only on the target, so they
    are drawn once and shared by every state and every `H`. Only the ones that
    land in are kept: a ball that is out loses the point in every state.
    """

    # Settings, from `get_rally_settings()`.
    settings: Dict[str, Any]
    # When the opponent reaches a ball.
    reach_rule: ReachRule
    court: racket_params.CourtGeometry
    # The targets, from `make_target_grid()`, over the opponent's half.
    targets: pd.DataFrame
    # Where the hitter hits from, shape `(n_cells, 2)`: row `j` is the center of
    # target cell `j` after the court turns, `(x, y) -> (-x, -y)`.
    hitters_xy: np.ndarray
    # Positions of the opponent: the nodes of a grid over their half.
    node_x: np.ndarray
    node_y: np.ndarray
    # Landing points that are in, sorted by target: the coordinates, the index
    # of the target, and the cell they land in.
    x: np.ndarray
    y: np.ndarray
    action: np.ndarray
    cell: np.ndarray
    # Number of landing points that are in, per target.
    n_in: np.ndarray

    @property
    def nodes_xy(self) -> np.ndarray:
        """
        Get the positions of the opponent, one row per node, `y` outer.
        """
        grid_x: np.ndarray
        grid_y: np.ndarray
        grid_x, grid_y = np.meshgrid(self.node_x, self.node_y)
        nodes_xy: np.ndarray = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        return nodes_xy

    @property
    def value_shape(self) -> Tuple[int, int]:
        """
        Get the shape of a table of values: hitter cells x opponent nodes.
        """
        shape = (len(self.hitters_xy), len(self.node_x) * len(self.node_y))
        return shape


def make_opponent_nodes(
    court: racket_params.CourtGeometry, n_x: int, n_y: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Make the grid of the positions of the opponent, over their half.

    The nodes are the corners of the target cells, not their centers: a player
    at the center of the baseline, where they start and recover to, is half a
    cell away from any center, about 0.4 m, and they reach only about 0.6 m.
    With an odd `n_x` no corner is at `x = 0`, so the nodes get one more column,
    evenly spaced.

    :param court: court geometry
    :param n_x: number of columns of the target grid
    :param n_y: number of rows of the target grid
    :return: the node coordinates along `x` and along `y`, e.g., 11 x 16 nodes
        for 10 x 15 cells, and 11 x 11 for 9 x 10
    """
    _LOG.debug(hprint.to_str("n_x n_y"))
    region = rosfrsnrs0spu.get_striker_half_region(court)
    n_node_x = n_x + 1 if n_x % 2 == 0 else n_x + 2
    node_x = np.linspace(region.x_min, region.x_max, n_node_x)
    node_y = np.linspace(region.y_min, region.y_max, n_y + 1)
    _LOG.debug("return: %d x %d nodes", len(node_x), len(node_y))
    return node_x, node_y


def build_rally_model(
    settings: Dict[str, Any], *, reach_rule: ReachRule = NO_BOUNCE_RULE
) -> RallyModel:
    """
    Build the states and draw the landing points of every target.

    Each target draws from a new generator with the same seed, as in
    `compute_winner_heatmap()`: common random numbers (P7), and the same draws
    as the Milestone 2 map of the same settings.

    :param settings: settings, e.g., from `get_rally_settings()`
    :param reach_rule: when the opponent reaches a ball
    :return: the model
    """
    _LOG.debug(hprint.to_str("settings"))
    court = _SPORTS[settings["sport"]].court
    n_x, n_y = settings["n_x"], settings["n_y"]
    region = rosfrsnrs0spu.get_striker_half_region(court)
    targets = racket_scoring.make_target_grid(region, n_x, n_y)
    targets_xy = targets[["x_m", "y_m"]].to_numpy()
    # Same draws as Milestone 2, target by target.
    landings = [
        rosfrsnrs0spu.sample_landings(
            (float(x2), float(y2)),
            (settings["std_x2"], settings["std_y2"]),
            settings["n_samples"],
            np.random.default_rng(settings["seed"]),
        )
        for x2, y2 in targets_xy
    ]
    x = np.concatenate([landing[0] for landing in landings])
    y = np.concatenate([landing[1] for landing in landings])
    action: np.ndarray = np.repeat(
        np.arange(len(targets)), settings["n_samples"]
    )
    # Keep the landing points that are in, with the rule of Milestone 2.
    is_in = region.contains(x, y)
    x, y, action = x[is_in], y[is_in], action[is_in]
    # Cell of each landing point; a point on the last edge is in the last cell.
    cell_width = (region.x_max - region.x_min) / n_x
    cell_depth = (region.y_max - region.y_min) / n_y
    i_x = ((x - region.x_min) / cell_width).astype(int).clip(0, n_x - 1)
    i_y = ((y - region.y_min) / cell_depth).astype(int).clip(0, n_y - 1)
    node_x, node_y = make_opponent_nodes(court, n_x, n_y)
    model = RallyModel(
        settings=settings,
        reach_rule=reach_rule,
        court=court,
        targets=targets,
        hitters_xy=-targets_xy,
        node_x=node_x,
        node_y=node_y,
        x=x,
        y=y,
        action=action,
        # `cell_id` of `make_target_grid()` runs `y` outer, `x` inner.
        cell=i_y * n_x + i_x,
        n_in=np.bincount(action, minlength=len(targets)),
    )
    _LOG.debug("return: %d landing points in", len(x))
    return model


def get_terminal_values(model: RallyModel) -> np.ndarray:
    """
    Get `V_0`, the value when no shot is left: 1 in every state.

    `V_0` belongs to the player who just reached the ball after the last shot,
    so `V_0 = 1` means that the last hitter did not win the point. Then `H = 1`
    counts only the balls that are in and not reached, the Milestone 2 winner;
    `V_0 = 0` would count the reached balls as won, and give `P(in)`.

    :param model: the rally
    :return: ones, one per hitter cell and opponent node
    """
    values: np.ndarray = np.ones(model.value_shape)
    return values


# #############################################################################
# Transition
# #############################################################################


def compute_recovery_xy(
    hitter_xy: Tuple[float, float],
    flight_time_s: np.ndarray,
    move_speed_mps: float,
    court: racket_params.CourtGeometry,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute where the hitter is when the ball lands, seen from the next shot.

    The hitter runs in a straight line at `v_p` toward the center of their
    baseline, for the whole flight of the ball, and stops there. This is an
    assumption for GP (#1232): they know where they go, so they start with no
    reaction time.

    :param hitter_xy: where the shot was hit, with `y > 0`
    :param flight_time_s: flight time of each landing point in seconds
    :param move_speed_mps: running speed `v_p` in m/s
    :param court: court geometry
    :return: `x` and `y` of the old hitter, who is the opponent of the next
        shot, so with `y < 0`; e.g., a hitter at (2, 6) of a court with the
        baseline at 12 has 6.3 m to run: at 1 m/s for 1 s they are at (1.7,
        6.9), returned as (-1.7, -6.9)
    """
    # `get_player1_xy()` is the center of the baseline at `y < 0`, so turn the
    # hitter first.
    home_x, home_y = rosfrsnrs0spu.get_player1_xy(court)
    start_x, start_y = -hitter_xy[0], -hitter_xy[1]
    dist_m = np.hypot(home_x - start_x, home_y - start_y)
    run_m = move_speed_mps * flight_time_s
    # A hitter who is already there, or who has the time to arrive, stops there.
    share = np.minimum(run_m, dist_m) / max(dist_m, np.finfo(float).tiny)
    x = start_x + share * (home_x - start_x)
    y = start_y + share * (home_y - start_y)
    return x, y


def interpolate_values(
    model: RallyModel,
    values: np.ndarray,
    cell: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """
    Interpolate a table of values at positions of the opponent off the nodes.

    Bilinear between the 4 nodes around each position. The 4 weights are
    positive and sum to 1, so this is the same as moving the opponent to one of
    the 4 nodes at random: the rally stays a game on the grid, its values stay
    in [0, 1], and the bounds of `solve_rally()` hold.

    :param model: the rally
    :param values: values per hitter cell and opponent node
    :param cell: hitter cell of each position
    :param x: `x` of the opponent, inside their half
    :param y: `y` of the opponent, inside their half
    :return: the value at each position
    """
    n_x = len(model.node_x)
    n_y = len(model.node_y)
    # Position in units of nodes, then the node below it on each axis.
    col = (x - model.node_x[0]) / (model.node_x[1] - model.node_x[0])
    row = (y - model.node_y[0]) / (model.node_y[1] - model.node_y[0])
    i_col = col.astype(int).clip(0, n_x - 2)
    i_row = row.astype(int).clip(0, n_y - 2)
    u = (col - i_col).clip(0.0, 1.0)
    v = (row - i_row).clip(0.0, 1.0)
    flat = values.ravel()
    base = cell * values.shape[1] + i_row * n_x + i_col
    # `a + u * (b - a)` returns `a` exactly when the 2 nodes are equal, so
    # `V_0 = 1` gives the same counts as Milestone 2, with no rounding.
    low = flat[base]
    low = low + u * (flat[base + 1] - low)
    high = flat[base + n_x]
    high = high + u * (flat[base + n_x + 1] - high)
    interpolated: np.ndarray = low + v * (high - low)
    return interpolated


def _compute_next_values(
    model: RallyModel, hitter_xy: Tuple[float, float], next_values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the flight time of each landing point, and what the opponent gets
    there if they reach it.

    :param model: the rally
    :param hitter_xy: where the shot is hit
    :param next_values: `V_{H-1}`, per hitter cell and opponent node
    :return: the flight times, and `V_{H-1}` of the next state of each landing
        point: the opponent in its cell, and the old hitter recovering
    """
    settings = model.settings
    flight_time_s = rosfrsnrs0spu.compute_flight_time(
        hitter_xy, model.x, model.y, settings["ball_speed"]
    )
    x, y = compute_recovery_xy(
        hitter_xy, flight_time_s, settings["v_p"], model.court
    )
    opponent_values = interpolate_values(model, next_values, model.cell, x, y)
    return flight_time_s, opponent_values


def _finalize_target_values(
    lost: np.ndarray, lost_sq: np.ndarray, n_in: np.ndarray, n_samples: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Turn sums over the reached landing points into values and standard errors.

    A landing point that is in is worth `1 - reached * v` to the hitter, with
    `v` the value of the next state for the opponent; one that is out is worth
    0. So the sum of the payoffs is `n_in - sum(reached * v)`, and the sum of
    their squares is `n_in - sum(reached * (2 v - v^2))`.

    :param lost: sum of `reached * v` per target
    :param lost_sq: sum of `reached * (2 v - v^2)` per target
    :param n_in: number of landing points that are in per target
    :param n_samples: number of landing points per target
    :return: the mean payoff and its standard error per target; with `v = 1`
        they are the `P(winner)` and the standard error of Milestone 2
    """
    mean = (n_in - lost) / n_samples
    mean_sq = (n_in - lost_sq) / n_samples
    # Rounding can take a variance of 0 a little below it.
    variance = np.maximum(mean_sq - mean**2, 0.0)
    se = np.sqrt(variance / n_samples)
    return mean, se


def compute_state_map(
    model: RallyModel,
    hitter_xy: Tuple[float, float],
    opponent_xy: Tuple[float, float],
    next_values: np.ndarray,
) -> pd.DataFrame:
    """
    Compute the value of every target from one state, at its exact positions.

    :param model: the rally
    :param hitter_xy: where the hitter hits from, with `y > 0`, e.g., the serve
        landing point `(x1, y1)`
    :param opponent_xy: where the opponent stands, with `y < 0`, e.g.,
        `get_player1_xy()`
    :param next_values: `V_{H-1}`, per hitter cell and opponent node, e.g.,
        `get_terminal_values()` for `H = 1`
    :return: the target grid, with the columns `p_winner`, the probability that
        the hitter wins the point within `H` shots, and `p_winner_se`; the names
        of `compute_winner_heatmap()`, so that `find_best_region()`,
        `find_best_target()`, and `plot_winner_heatmap()` apply
    """
    _LOG.debug(hprint.to_str("hitter_xy opponent_xy"))
    settings = model.settings
    flight_time_s, opponent_values = _compute_next_values(
        model, hitter_xy, next_values
    )
    is_reached = model.reach_rule.is_reached(
        hitter_xy,
        np.full(len(model.x), opponent_xy[0]),
        np.full(len(model.y), opponent_xy[1]),
        model.x,
        model.y,
        flight_time_s,
        settings,
    )
    # Sum over the reached landing points of each target.
    action = model.action[is_reached]
    v = opponent_values[is_reached]
    n_targets = len(model.targets)
    lost = np.bincount(action, weights=v, minlength=n_targets)
    lost_sq = np.bincount(action, weights=2 * v - v**2, minlength=n_targets)
    p_winner, p_winner_se = _finalize_target_values(
        lost, lost_sq, model.n_in, settings["n_samples"]
    )
    state_map = model.targets.assign(p_winner=p_winner, p_winner_se=p_winner_se)
    return state_map


# #############################################################################
# ReachChunk
# #############################################################################


@dataclasses.dataclass(frozen=True)
class ReachChunk:
    """
    Which landing points the opponent reaches, for a range of nodes.

    It holds pairs of an opponent node and a landing point, sorted by node and
    then by target; the pairs that no hitter position makes reachable are left
    out. The reach of each pair is one bit per hitter cell.
    """

    # Index of the landing point of each pair.
    sample: np.ndarray
    # Start of each run of pairs with the same node and target, and the index
    # `node * n_targets + target` of the run.
    run_starts: np.ndarray
    run_index: np.ndarray
    # Reach of each pair, packed 8 per byte, shape `(n_cells, n_pairs / 8)`.
    reached_bits: np.ndarray

    def get_is_reached(self, i_hitter: int) -> np.ndarray:
        """
        Get the reach of each pair for one hitter cell.

        :param i_hitter: index of the hitter cell
        :return: 1 where the opponent reaches the landing point, else 0
        """
        is_reached: np.ndarray = np.unpackbits(
            self.reached_bits[i_hitter], count=len(self.sample)
        )
        return is_reached


def _find_reach_pairs(model: RallyModel) -> List[np.ndarray]:
    """
    Find the landing points close enough to each node to be ever reached.

    :param model: the rally
    :return: per node, the indices of the landing points within the farthest
        run of the opponent, from the reach rule
    """
    farthest_run_m = model.reach_rule.get_farthest_run_m(
        model.court, model.settings
    )
    pairs = [
        np.flatnonzero(np.hypot(model.x - x, model.y - y) <= farthest_run_m)
        for x, y in model.nodes_xy
    ]
    return pairs


def precompute_reach(
    model: RallyModel, *, max_chunk_pairs: int = 4_000_000
) -> List[ReachChunk]:
    """
    Compute once which landing points the opponent reaches, for every state.

    The reach does not depend on `H`, so every step of the backward induction
    reuses it. The rule is `model.reach_rule`.

    :param model: the rally
    :param max_chunk_pairs: pairs per chunk, which bounds the memory of a step
    :return: the chunks, which cover the nodes in order
    """
    _LOG.debug(hprint.to_str("model.value_shape max_chunk_pairs"))
    settings = model.settings
    n_targets = len(model.targets)
    nodes_xy = model.nodes_xy
    pairs = _find_reach_pairs(model)
    # Split the nodes into ranges of at most `max_chunk_pairs` pairs; a node
    # with more pairs gets a chunk of its own.
    sizes = [len(sample) for sample in pairs]
    node_ranges: List[List[int]] = [[]]
    chunk_size = 0
    for node, size in enumerate(sizes):
        if node_ranges[-1] and chunk_size + size > max_chunk_pairs:
            node_ranges.append([])
            chunk_size = 0
        node_ranges[-1].append(node)
        chunk_size += size
    chunks = []
    for nodes in tqdm(node_ranges, desc="reach"):
        sample = np.concatenate([pairs[node] for node in nodes])
        if len(sample) == 0:
            # No landing point is ever reached from these nodes.
            continue
        pair_node: np.ndarray = np.repeat(nodes, [sizes[node] for node in nodes])
        run = pair_node * n_targets + model.action[sample]
        run_starts = np.flatnonzero(np.diff(run, prepend=-1))
        opponent_x = nodes_xy[pair_node, 0]
        opponent_y = nodes_xy[pair_node, 1]
        x, y = model.x[sample], model.y[sample]
        reached_bits = []
        for hitter_xy in model.hitters_xy:
            flight_time_s = rosfrsnrs0spu.compute_flight_time(
                hitter_xy, model.x, model.y, settings["ball_speed"]
            )
            is_reached = model.reach_rule.is_reached(
                tuple(hitter_xy),
                opponent_x,
                opponent_y,
                x,
                y,
                flight_time_s[sample],
                settings,
            )
            reached_bits.append(np.packbits(is_reached))
        chunk = ReachChunk(
            sample=sample.astype(np.int32),
            run_starts=run_starts,
            run_index=run[run_starts],
            reached_bits=np.stack(reached_bits),
        )
        chunks.append(chunk)
    _LOG.debug("return: %d chunks", len(chunks))
    return chunks


def _sum_over_reached(
    model: RallyModel,
    chunks: List[ReachChunk],
    i_hitter: int,
    weights: np.ndarray,
) -> np.ndarray:
    """
    Sum a weight over the landing points that the opponent reaches.

    :param model: the rally
    :param chunks: the reach, from `precompute_reach()`
    :param i_hitter: index of the hitter cell
    :param weights: weight of each landing point
    :return: the sum per node and target, shape `(n_nodes, n_targets)`
    """
    shape = (model.value_shape[1], len(model.targets))
    sums = np.zeros(shape[0] * shape[1])
    for chunk in chunks:
        reached_weights = weights[chunk.sample] * chunk.get_is_reached(i_hitter)
        sums[chunk.run_index] = np.add.reduceat(
            reached_weights, chunk.run_starts
        )
    return sums.reshape(shape)


def compute_target_values(
    model: RallyModel,
    chunks: List[ReachChunk],
    i_hitter: int,
    next_values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the value of every target from one hitter cell, for every node.

    The same numbers as `compute_state_map()` with the opponent on each node,
    from the precomputed reach.

    :param model: the rally
    :param chunks: the reach, from `precompute_reach()`
    :param i_hitter: index of the hitter cell
    :param next_values: `V_{H-1}`, per hitter cell and opponent node
    :return: the values and their standard errors, shape `(n_nodes, n_targets)`
    """
    _, v = _compute_next_values(
        model, tuple(model.hitters_xy[i_hitter]), next_values
    )
    target_values, target_values_se = _finalize_target_values(
        _sum_over_reached(model, chunks, i_hitter, v),
        _sum_over_reached(model, chunks, i_hitter, v * (2.0 - v)),
        model.n_in,
        model.settings["n_samples"],
    )
    return target_values, target_values_se


def compute_highest_values(
    model: RallyModel, chunks: List[ReachChunk], next_values: np.ndarray
) -> np.ndarray:
    """
    Compute `V_H` from `V_{H-1}`: the value of the best target of every state.

    One step of the backward induction, which needs no standard errors.

    :param model: the rally
    :param chunks: the reach, from `precompute_reach()`
    :param next_values: `V_{H-1}`, per hitter cell and opponent node
    :return: `V_H`, same shape
    """
    rows = []
    for i_hitter, hitter_xy in enumerate(model.hitters_xy):
        _, v = _compute_next_values(model, tuple(hitter_xy), next_values)
        lost = _sum_over_reached(model, chunks, i_hitter, v)
        rows.append((model.n_in - lost).max(axis=1))
    values: np.ndarray = np.stack(rows) / model.settings["n_samples"]
    return values


# #############################################################################
# RallySolution
# #############################################################################


@dataclasses.dataclass(frozen=True)
class RallySolution:
    """
    The values of the backward induction, and how close the 2 bounds are.
    """

    # `values[H]` is `V_H`, per hitter cell and opponent node, from `V_0`.
    values: List[np.ndarray]
    # `max_gaps[H - 1]` is the largest `|V_H - V_{H-1}|` over the states.
    max_gaps: List[float]
    # Whether the bounds got closer than the tolerance before the cap.
    is_converged: bool

    @property
    def h_reached(self) -> int:
        """
        Get the last `H` solved.
        """
        return len(self.values) - 1

    @property
    def h_lower(self) -> int:
        """
        Get the last odd `H`, whose value is the lower bound.
        """
        h = self.h_reached
        return h if h % 2 == 1 else h - 1

    @property
    def h_upper(self) -> int:
        """
        Get the last even `H`, whose value is the upper bound.
        """
        h = self.h_reached
        return h if h % 2 == 0 else h - 1


def solve_rally(
    model: RallyModel,
    chunks: List[ReachChunk],
    *,
    gap_tol: float = 0.01,
    max_h: int = 20,
) -> RallySolution:
    """
    Solve the rally by backward induction, until its 2 bounds meet.

    `V_H` decreases when `V_{H-1}` increases, and `V_0 = 1` is above every
    value, so `V_1 <= V_3 <= ... <= V <= ... <= V_4 <= V_2` in every state, with
    `V` the value of the rally with no limit on the shots.

    :param model: the rally
    :param chunks: the reach, from `precompute_reach()`
    :param gap_tol: stop at the first odd `H >= 3` with `V_{H-1} - V_H <
        gap_tol` in every state
    :param max_h: largest `H`, at least 3
    :return: the values of every `H` solved
    """
    _LOG.debug(hprint.to_str("gap_tol max_h"))
    hdbg.dassert_lte(3, max_h, "The first lower and upper bounds need H = 3")
    values = [get_terminal_values(model)]
    max_gaps: List[float] = []
    is_converged = False
    progress = tqdm(total=max_h, desc="H")
    while not is_converged and len(values) <= max_h:
        values.append(compute_highest_values(model, chunks, values[-1]))
        max_gaps.append(float(np.abs(values[-1] - values[-2]).max()))
        h = len(values) - 1
        is_converged = h >= 3 and h % 2 == 1 and max_gaps[-1] < gap_tol
        progress.update()
    progress.close()
    solution = RallySolution(
        values=values, max_gaps=max_gaps, is_converged=is_converged
    )
    _LOG.debug(
        "return: h_reached=%s is_converged=%s", solution.h_reached, is_converged
    )
    return solution


# #############################################################################
# Best targets of every state
# #############################################################################


def find_best_regions(
    target_values: np.ndarray, target_values_se: np.ndarray
) -> np.ndarray:
    """
    Find the best region of many states at once.

    The rule of `find_best_region()` of notebook 01: the targets within 2
    standard errors of the highest, row by row. The tolerance of 1e-12 only
    absorbs the rounding of ties whose standard errors are 0.

    :param target_values: values of the targets, shape `(n_states, n_targets)`
    :param target_values_se: their standard errors, same shape
    :return: True for the targets of the best region, same shape
    """
    rows = np.arange(len(target_values))
    i_max = target_values.argmax(axis=1)
    gap = target_values[rows, i_max][:, None] - target_values
    gap_se = np.hypot(target_values_se[rows, i_max][:, None], target_values_se)
    n_se = rosfrsnrs0spu._BEST_REGION_N_SE
    in_region: np.ndarray = gap <= n_se * gap_se + 1e-12
    return in_region


def find_region_middles(
    in_region: np.ndarray, targets: pd.DataFrame
) -> np.ndarray:
    """
    Find the target in the middle of each region, the star of the maps.

    The rule of `find_best_target()` of notebook 01: the target of the region
    closest to its centroid. In a symmetric region a few targets are equally
    close and the rounding picks one, so the centroid is the same `mean()` as
    there, to mark the same target.

    :param in_region: True for the targets of each region, shape `(n_states,
        n_targets)`
    :param targets: the target grid
    :return: index of the target per state, or -1 for an empty region
    """
    x = targets["x_m"].to_numpy()
    y = targets["y_m"].to_numpy()
    middles = np.full(len(in_region), -1)
    for i, region in enumerate(in_region):
        if region.any():
            dist_m = np.hypot(x - x[region].mean(), y - y[region].mean())
            middles[i] = np.where(region, dist_m, np.inf).argmin()
    return middles


# Distance from the net, in meters, below which a target is flagged: the model
# has no net, so it does not see the balls that would hit it (#1233).
NEAR_NET_M = 3.0


def _find_max_in_region(values: np.ndarray, in_region: np.ndarray) -> np.ndarray:
    """
    Find the highest value of the targets of each region.

    :param values: values of the targets, shape `(n_states, n_targets)`
    :param in_region: True for the targets of the region, same shape
    :return: the highest value per state
    """
    highest: np.ndarray = np.where(in_region, values, -np.inf).max(axis=1)
    return highest


def summarize_states(
    model: RallyModel, chunks: List[ReachChunk], solution: RallySolution
) -> pd.DataFrame:
    """
    Compare the best target of one shot with the best target of the rally, in
    every state.

    - The one-shot target is the middle of the best region of `H = 1`
    - A target is robustly best if it is in the best region under both bounds,
      the last odd and the last even `H`
    - The loss of a target is what the hitter gives up by aiming there now, and
      then playing the rally as well as possible, in percentage points of the
      probability of winning the point; it is the smaller of the losses under
      the 2 bounds
    - With ties at `H = 1`, the one-shot target is one of many: the columns
      `tie_*` give the one-shot player the best of their tied targets

    :param model: the rally
    :param chunks: the reach, from `precompute_reach()`
    :param solution: the values, from `solve_rally()`
    :return: one row per state, with the columns
        - `hitter_cell`, `node`, `hitter_x`, `hitter_y`, `opponent_x`,
          `opponent_y`: the state
        - `v_1`, `v_lower`, `v_upper`: the values
        - `one_shot_target`, `robust_target`: the middle of the best region of
          `H = 1`, and of the robust region, -1 if it is empty
        - `n_one_shot_region`, `n_robust_region`: the sizes of the 2 regions
        - `is_robust`, `is_tie_robust`: whether the one-shot target, or any
          target tied with it, is robustly best
        - `loss_lower_points`, `loss_upper_points`, `loss_points`: the loss of
          the one-shot target under each bound, and the smaller one
        - `tie_loss_points`: the same for the best of the tied targets
        - `move_m`: distance between the 2 targets, `nan` with no robust target
        - `is_near_net`, `is_one_shot_near_net`: whether the robust region has a
          target within `NEAR_NET_M` of the net, and whether the one-shot target
          is that close
    """
    _LOG.debug(hprint.to_str("model.value_shape solution.h_reached"))
    targets = model.targets
    targets_xy = targets[["x_m", "y_m"]].to_numpy()
    is_near = -targets_xy[:, 1] < NEAR_NET_M
    nodes_xy = model.nodes_xy
    n_nodes = len(nodes_xy)
    rows = np.arange(n_nodes)
    frames = []
    for i_hitter, hitter_xy in enumerate(
        tqdm(model.hitters_xy, desc="best targets")
    ):
        # The best region of one shot, and its middle.
        values_1, se_1 = compute_target_values(
            model, chunks, i_hitter, solution.values[0]
        )
        region_1 = find_best_regions(values_1, se_1)
        target_1 = find_region_middles(region_1, targets)
        # The best region under each bound, and what the one-shot target loses.
        in_robust = np.ones_like(region_1)
        losses = {}
        tie_losses = []
        for name, h in (
            ("lower", solution.h_lower),
            ("upper", solution.h_upper),
        ):
            values_h, se_h = compute_target_values(
                model, chunks, i_hitter, solution.values[h - 1]
            )
            in_robust &= find_best_regions(values_h, se_h)
            highest = values_h.max(axis=1)
            losses[name] = 100 * (highest - values_h[rows, target_1])
            tie_losses.append(
                100 * (highest - _find_max_in_region(values_h, region_1))
            )
        robust_target = find_region_middles(in_robust, targets)
        # How far the target moves, where there is a robust one.
        move_m = np.hypot(*(targets_xy[robust_target] - targets_xy[target_1]).T)
        move_m = np.where(robust_target >= 0, move_m, np.nan)
        frame = pd.DataFrame(
            {
                "hitter_cell": i_hitter,
                "node": rows,
                "hitter_x": hitter_xy[0],
                "hitter_y": hitter_xy[1],
                "opponent_x": nodes_xy[:, 0],
                "opponent_y": nodes_xy[:, 1],
                "v_1": solution.values[1][i_hitter],
                "v_lower": solution.values[solution.h_lower][i_hitter],
                "v_upper": solution.values[solution.h_upper][i_hitter],
                "one_shot_target": target_1,
                "robust_target": robust_target,
                "n_one_shot_region": region_1.sum(axis=1),
                "n_robust_region": in_robust.sum(axis=1),
                "is_robust": in_robust[rows, target_1],
                "is_tie_robust": (in_robust & region_1).any(axis=1),
                "loss_lower_points": losses["lower"],
                "loss_upper_points": losses["upper"],
                "loss_points": np.minimum(losses["lower"], losses["upper"]),
                "tie_loss_points": np.minimum(*tie_losses),
                "move_m": move_m,
                "is_near_net": in_robust[:, is_near].any(axis=1),
                "is_one_shot_near_net": is_near[target_1],
            }
        )
        frames.append(frame)
    states = pd.concat(frames, ignore_index=True)
    _LOG.debug("return: %d states", len(states))
    return states


# #############################################################################
# RallyResult
# #############################################################################


@dataclasses.dataclass(frozen=True)
class RallyResult:
    """
    One sport and scenario, solved.
    """

    model: RallyModel
    solution: RallySolution
    # One row per state, from `summarize_states()`.
    states: pd.DataFrame


def run_rally(
    settings: Dict[str, Any],
    *,
    reach_rule: ReachRule = NO_BOUNCE_RULE,
    gap_tol: float = 0.01,
    max_h: int = 20,
) -> RallyResult:
    """
    Solve the rally of one set of settings.

    :param settings: settings, e.g., from `get_rally_settings()`
    :param reach_rule: when the opponent reaches a ball
    :param gap_tol: tolerance between the 2 bounds, see `solve_rally()`
    :param max_h: largest `H`
    :return: the model, the values, and the summary of the states
    """
    _LOG.debug(hprint.to_str("settings gap_tol max_h"))
    model = build_rally_model(settings, reach_rule=reach_rule)
    chunks = precompute_reach(model)
    solution = solve_rally(model, chunks, gap_tol=gap_tol, max_h=max_h)
    states = summarize_states(model, chunks, solution)
    result = RallyResult(model=model, solution=solution, states=states)
    return result


def run_scenarios(
    config: ExperimentConfig, *, reach_rule: ReachRule = NO_BOUNCE_RULE
) -> Dict[Tuple[str, str], RallyResult]:
    """
    Solve every scenario for every sport.

    :param config: how much to run
    :param reach_rule: when the opponent reaches a ball
    :return: the results, by scenario and sport, e.g., `("defaults",
        "Tennis")`
    """
    _LOG.debug(hprint.to_str("config"))
    results = {}
    for scenario in SCENARIOS:
        for sport_name in config.sports:
            settings = get_rally_settings(sport_name, scenario, config)
            results[(scenario, sport_name)] = run_rally(
                settings,
                reach_rule=reach_rule,
                gap_tol=config.gap_tol,
                max_h=config.max_h,
            )
    return results


# #############################################################################
# Checks
# #############################################################################


def check_one_shot(config: ExperimentConfig) -> pd.DataFrame:
    """
    Check that `H = 1` is the Milestone 2 map, on the default deuce serve.

    Both use the Milestone 2 grid, whatever the grid of `config`, and the same
    seed, so the 2 maps must be equal, not only close. The reach rule is
    `NO_BOUNCE_RULE`, the one of Milestone 2.

    :param config: the sports to check
    :return: one row per sport: the settings string, and the largest absolute
        difference of `P(winner)` and of its standard error over the targets
    """
    _LOG.debug(hprint.to_str("config.sports"))
    rows = []
    for sport_name in config.sports:
        settings = rosfrsnrs0vsu.get_default_settings(sport_name)
        model = build_rally_model(settings)
        one_shot_map = compute_state_map(
            model,
            (settings["x1"], settings["y1"]),
            rosfrsnrs0spu.get_player1_xy(model.court),
            get_terminal_values(model),
        )
        _, m2_map = rosfrsnrs0vsu.compute_run(settings)
        max_abs_diff = {
            f"max_abs_diff_{column}": float(
                (one_shot_map[column] - m2_map[column]).abs().max()
            )
            for column in ("p_winner", "p_winner_se")
        }
        rows.append(
            {
                "reach_rule": model.reach_rule.name,
                "sport": sport_name,
                "n_targets": len(m2_map),
                **max_abs_diff,
                "settings": rosfrsnrs0vsu.settings_to_string(settings),
            }
        )
    checks = pd.DataFrame(rows)
    return checks


def check_interpolation(
    result: RallyResult, n_points: int, seed: int
) -> pd.DataFrame:
    """
    Compare the values read from the grid with a direct computation, at random
    states off the grid.

    Each state has a random hitter cell and an opponent anywhere on their half.
    The value from the grid is what the backward induction reads,
    `interpolate_values()`; the direct value is the highest one of
    `compute_state_map()` at the exact position.

    :param result: a solved rally
    :param n_points: number of random states
    :param seed: seed of the random states
    :return: one row per state, with the columns
        - `hitter_cell`, `opponent_x`, `opponent_y`: the state
        - `v_grid`, `v_direct`, `error`: the value from the grid, the direct
          one with the hitter at the center of the cell, and the absolute
          difference, which is the error of the interpolation
        - `v_exact`, `cell_error`: the direct value with the hitter at a random
          point of the cell, and its absolute difference from `v_grid`, which
          adds the error of hitting from the center of the cell
    """
    _LOG.debug(hprint.to_str("n_points seed"))
    model = result.model
    rng = np.random.default_rng(seed)
    region = rosfrsnrs0spu.get_striker_half_region(model.court)
    cells = rng.integers(len(model.targets), size=n_points)
    x = rng.uniform(region.x_min, region.x_max, n_points)
    y = rng.uniform(region.y_min, region.y_max, n_points)
    # The value of the last `H`, computed from the one before it.
    h = result.solution.h_reached
    v_grid = interpolate_values(model, result.solution.values[h], cells, x, y)
    rows = []
    for i, cell in enumerate(cells):
        opponent_xy = (float(x[i]), float(y[i]))
        # The hitter is at `(-x, -y)` of a point of target cell `cell`.
        target = model.targets.iloc[cell]
        point_xy = (
            -float(rng.uniform(target["x_min"], target["x_max"])),
            -float(rng.uniform(target["y_min"], target["y_max"])),
        )
        v_direct, v_exact = [
            compute_state_map(
                model, hitter_xy, opponent_xy, result.solution.values[h - 1]
            )["p_winner"].max()
            for hitter_xy in (tuple(model.hitters_xy[cell]), point_xy)
        ]
        rows.append(
            {
                "hitter_cell": cell,
                "opponent_x": opponent_xy[0],
                "opponent_y": opponent_xy[1],
                "v_grid": v_grid[i],
                "v_direct": v_direct,
                "error": abs(v_grid[i] - v_direct),
                "v_exact": v_exact,
                "cell_error": abs(v_grid[i] - v_exact),
            }
        )
    checks = pd.DataFrame(rows)
    return checks


# #############################################################################
# Tables
# #############################################################################


def get_after_serve_states(
    result: RallyResult,
) -> pd.DataFrame:
    """
    Get the states right after a deuce serve: the hitter in the deuce service
    box, and the opponent, who served, at the center of their baseline.

    The ad side is the mirror image, `x -> -x`, so it needs no run of its own.

    :param result: a solved rally
    :return: the rows of `result.states` of these states
    """
    states = result.states
    court = result.model.court
    box = racket_params.get_service_box_region(court, "deuce")
    in_box = box.contains(
        states["hitter_x"].to_numpy(), states["hitter_y"].to_numpy()
    )
    player1_xy = rosfrsnrs0spu.get_player1_xy(court)
    is_home = np.isclose(states["opponent_x"], player1_xy[0]) & np.isclose(
        states["opponent_y"], player1_xy[1]
    )
    after_serve = states[in_box & is_home]
    return after_serve


def summarize_convergence(
    results: Dict[Tuple[str, str], RallyResult],
) -> pd.DataFrame:
    """
    Summarize how far the backward induction went.

    :param results: from `run_scenarios()`
    :return: one row per scenario and sport: the number of states and targets,
        the `H` reached, whether the bounds met the tolerance, the largest gap
        between the 2 last bounds, the gap at `H = 3`, and the settings
    """
    rows = []
    for (scenario, sport_name), result in results.items():
        solution = result.solution
        n_cells, n_nodes = result.model.value_shape
        rows.append(
            {
                "reach_rule": result.model.reach_rule.name,
                "scenario": scenario,
                "sport": sport_name,
                "n_states": n_cells * n_nodes,
                "n_targets": len(result.model.targets),
                "h_reached": solution.h_reached,
                "is_converged": solution.is_converged,
                "max_gap": solution.max_gaps[-1],
                "max_gap_h3": solution.max_gaps[2],
                "settings": rosfrsnrs0vsu.settings_to_string(
                    result.model.settings
                ),
            }
        )
    convergence = pd.DataFrame(rows)
    return convergence


def summarize_results(
    results: Dict[Tuple[str, str], RallyResult],
) -> pd.DataFrame:
    """
    Summarize where and by how much the one-shot target is not the best.

    :param results: from `run_scenarios()`
    :return: 2 rows per scenario and sport, for all the states and for the ones
        after a deuce serve, with the columns
        - `n_states`, `median_v_1`: the number of states, and the median value
          of one shot
        - `pct_no_winner`: states where one shot never wins, so every target
          ties at `H = 1`
        - `pct_no_robust`: states with no robustly best target
        - `pct_not_robust`, `pct_tie_not_robust`: states where the one-shot
          target, or every target tied with it, is not robustly best
        - `max_loss_points`, `mean_loss_points`, `max_tie_loss_points`: the
          loss of the one-shot target, and of the best of the tied ones
        - `median_move_m`: the median move of the target, over the states where
          the one-shot target is not robustly best and there is a robust one
        - `pct_near_net`: states whose robust region has a target within
          `NEAR_NET_M` of the net
        - `pct_lost_near_net`: among the states of `pct_tie_not_robust`, the
          ones whose one-shot target is that close, `nan` if there are none
    """
    rows = []
    for (scenario, sport_name), result in results.items():
        for name, states in (
            ("all", result.states),
            ("after deuce serve", get_after_serve_states(result)),
        ):
            moved = states.loc[~states["is_robust"], "move_m"]
            lost = states.loc[~states["is_tie_robust"], "is_one_shot_near_net"]
            rows.append(
                {
                    "reach_rule": result.model.reach_rule.name,
                    "scenario": scenario,
                    "sport": sport_name,
                    "states": name,
                    "n_states": len(states),
                    "median_v_1": states["v_1"].median(),
                    "pct_no_winner": 100 * (states["v_1"] == 0).mean(),
                    "pct_no_robust": 100
                    * (states["n_robust_region"] == 0).mean(),
                    "pct_not_robust": 100 * (~states["is_robust"]).mean(),
                    "pct_tie_not_robust": 100
                    * (~states["is_tie_robust"]).mean(),
                    "max_loss_points": states["loss_points"].max(),
                    "mean_loss_points": states["loss_points"].mean(),
                    "max_tie_loss_points": states["tie_loss_points"].max(),
                    "median_move_m": moved.median(),
                    "pct_near_net": 100 * states["is_near_net"].mean(),
                    "pct_lost_near_net": 100 * lost.mean(),
                }
            )
    summary = pd.DataFrame(rows)
    return summary


# #############################################################################
# Plots
# #############################################################################


def _get_reach_rule_name(
    results: Dict[Tuple[str, str], RallyResult],
) -> str:
    """
    Get the name of the reach rule of the results, for the titles.

    :param results: from `run_scenarios()`, all with the same rule
    :return: the name, e.g., "no-bounce model"
    """
    names = {result.model.reach_rule.name for result in results.values()}
    hdbg.dassert_eq(len(names), 1, "The results mix reach rules")
    return names.pop()


def plot_convergence(
    results: Dict[Tuple[str, str], RallyResult],
    gap_tol: float,
    *,
    figsize: Tuple[float, float] = (8.0, 4.5),
) -> Figure:
    """
    Plot the largest gap between 2 consecutive bounds against `H`.

    :param results: from `run_scenarios()`
    :param gap_tol: the tolerance, drawn as a line
    :param figsize: figure size
    :return: the figure
    """
    _LOG.debug(hprint.to_str("gap_tol figsize"))
    # The color is the sport, and the line style the scenario.
    colors = {"Tennis": "#2a78d6", "Pickleball": "#eb6834"}
    styles = {"defaults": ("-", "o"), "slow_ball_corner": ("--", "s")}
    fig: Figure
    fig, ax = plt.subplots(figsize=figsize)
    for (scenario, sport_name), result in results.items():
        gaps = np.array(result.solution.max_gaps)
        h = np.arange(1, len(gaps) + 1)
        linestyle, marker = styles[scenario]
        # A gap of exactly 0 has no place on a log axis.
        ax.plot(
            h[gaps > 0],
            gaps[gaps > 0],
            color=colors[sport_name],
            linestyle=linestyle,
            marker=marker,
            markersize=6,
            linewidth=2,
            label=f"{sport_name}, {scenario}",
        )
    ax.axhline(gap_tol, color="gray", linewidth=1.0, linestyle=":")
    ax.text(
        0.99,
        gap_tol,
        f"tolerance {gap_tol:g}",
        fontsize=9,
        color="gray",
        horizontalalignment="right",
        verticalalignment="bottom",
        transform=ax.get_yaxis_transform(),
    )
    ax.set_yscale("log")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("H, shots of the rally")
    ax.set_ylabel("largest |V_H - V_(H-1)| over the states")
    ax.set_title(
        f"{_get_reach_rule_name(results)}: gap between the lower and the upper"
        " bound (gaps of 0 not drawn)",
        fontsize=11,
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    return fig


# Style of the best targets of one shot and of the rally. The 2 regions are
# often the same cells, so one is a fill and the other an outline, and the
# marker of the rally fits inside the star of one shot.
_ONE_SHOT_COLOR = "#8e5cc4"
_RALLY_COLOR = "#0f8a5f"


def _draw_region(
    ax: Axes,
    in_region: np.ndarray,
    targets: pd.DataFrame,
    label: str,
    *,
    is_rally: bool,
) -> None:
    """
    Draw a region of targets, and its middle.

    :param ax: axes to draw on
    :param in_region: True for the targets of the region
    :param targets: the target grid
    :param label: name of the region in the legend
    :param is_rally: True for the outline and the diamond of the rally, False
        for the fill and the star of one shot
    """
    x_edges: np.ndarray = np.append(
        np.unique(targets["x_min"]), targets["x_max"].max()
    )
    y_edges: np.ndarray = np.append(
        np.unique(targets["y_min"]), targets["y_max"].max()
    )
    mask = in_region.reshape(len(y_edges) - 1, len(x_edges) - 1)
    if is_rally:
        segments = rosfrsnrs0spu._get_region_outline(mask, x_edges, y_edges)
        outline = mcollections.LineCollection(
            segments, colors=_RALLY_COLOR, linewidths=2.5, zorder=3
        )
        ax.add_collection(outline)
    else:
        ax.pcolormesh(
            x_edges,
            y_edges,
            np.ma.masked_where(~mask, mask.astype(float)),
            cmap=mcolors.ListedColormap([_ONE_SHOT_COLOR]),
            alpha=0.3,
            shading="flat",
            zorder=0,
        )
    middle = find_region_middles(in_region[None, :], targets)[0]
    # An empty region has no middle to mark, only its line in the legend.
    middle_xy = (
        (targets["x_m"].iloc[middle], targets["y_m"].iloc[middle])
        if middle >= 0
        else (np.nan, np.nan)
    )
    n_cells = int(in_region.sum())
    unit = "cell" if n_cells == 1 else "cells"
    ax.plot(
        *middle_xy,
        "D" if is_rally else "*",
        color=_RALLY_COLOR if is_rally else _ONE_SHOT_COLOR,
        markeredgecolor="white",
        markersize=8 if is_rally else 24,
        linestyle="none",
        label=f"{label} ({n_cells} {unit})",
        zorder=5 if is_rally else 4,
    )


def find_largest_loss_state(
    result: RallyResult,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Find the state where the best of the tied one-shot targets loses the most,
    with the opponent at the center of their baseline.

    :param result: a solved rally
    :return: the positions of the hitter and of the opponent; the first state
        of a tie, e.g., when no state loses anything
    """
    home_xy = rosfrsnrs0spu.get_player1_xy(result.model.court)
    states = result.states
    is_home = np.isclose(states["opponent_x"], home_xy[0]) & np.isclose(
        states["opponent_y"], home_xy[1]
    )
    home_states = states[is_home].reset_index(drop=True)
    state = home_states.loc[home_states["tie_loss_points"].idxmax()]
    hitter_xy = (float(state["hitter_x"]), float(state["hitter_y"]))
    _LOG.debug("return: hitter_xy=%s", hitter_xy)
    return hitter_xy, home_xy


def plot_best_targets(
    results: Dict[Tuple[str, str], RallyResult],
    *,
    use_largest_loss: bool = False,
    figsize: Tuple[float, float] = (15.0, 8.0),
) -> Figure:
    """
    Plot the best targets of one shot and of the rally on the same court.

    One panel per scenario and sport, with the opponent at the center of their
    baseline. The region of the rally is the robust one: the best region under
    both bounds.

    :param results: from `run_scenarios()`, or some of them
    :param use_largest_loss:
        - If False, the hitter returns the default deuce serve
        - If True, the hitter is where the one-shot target loses the most, from
          `find_largest_loss_state()`
    :param figsize: figure size
    :return: the figure
    """
    _LOG.debug(hprint.to_str("use_largest_loss figsize"))
    fig: Figure
    fig, axes = plt.subplots(
        1, len(results), figsize=figsize, squeeze=False, layout="constrained"
    )
    for ax, ((scenario, sport_name), result) in zip(axes[0], results.items()):
        model, solution = result.model, result.solution
        settings, targets = model.settings, model.targets
        if use_largest_loss:
            hitter_xy, opponent_xy = find_largest_loss_state(result)
        else:
            hitter_xy = (settings["x1"], settings["y1"])
            opponent_xy = rosfrsnrs0spu.get_player1_xy(model.court)
        # The best region of one shot, and of each bound.
        regions = {}
        for h in (1, solution.h_lower, solution.h_upper):
            state_map = compute_state_map(
                model, hitter_xy, opponent_xy, solution.values[h - 1]
            )
            regions[h] = find_best_regions(
                state_map["p_winner"].to_numpy()[None, :],
                state_map["p_winner_se"].to_numpy()[None, :],
            )[0]
        robust = regions[solution.h_lower] & regions[solution.h_upper]
        racket_strategy_utils.draw_court(ax, model.court)
        rosfrsnrs0spu.draw_center_service_line(ax, model.court)
        _draw_region(ax, regions[1], targets, "best, H = 1", is_rally=False)
        h_low, h_high = sorted((solution.h_lower, solution.h_upper))
        label = f"best, H = {h_low} and {h_high}"
        _draw_region(ax, robust, targets, label, is_rally=True)
        ax.plot(*opponent_xy, "o", color="tab:blue", label="opponent")
        ax.plot(*hitter_xy, "o", color="tab:orange", label="hitter")
        # The model has no net, so flag the targets close to it in tennis.
        is_near = -targets["y_m"].to_numpy() < NEAR_NET_M
        title = f"{sport_name}, {scenario}"
        if sport_name == "Tennis" and (
            (robust & is_near).any() or (regions[1] & is_near).any()
        ):
            title += f"\nflag: best region within {NEAR_NET_M:g} m of the net"
        ax.set_title(title, fontsize=11)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.1),
            fontsize=9,
            frameon=False,
        )
    where = (
        "where the one-shot target loses the most"
        if use_largest_loss
        else "default deuce serve"
    )
    fig.suptitle(
        f"{_get_reach_rule_name(results)}: best targets of one shot and of the"
        f" rally, {where}",
        fontsize=12,
    )
    return fig


def plot_loss_maps(
    results: Dict[Tuple[str, str], RallyResult],
    scenario: str,
    *,
    column: str = "loss_points",
    figsize: Tuple[float, float] = (13.0, 8.0),
) -> Figure:
    """
    Plot what the one-shot target loses, over the positions of the 2 players.

    2 panels per sport:
    - By hitter position: the opponent at the center of their baseline
    - By opponent position: the hitter in the cell of the default deuce serve

    :param results: from `run_scenarios()`
    :param scenario: a scenario of `SCENARIOS`
    :param column: the loss, "loss_points" for the one-shot target, or
        "tie_loss_points" for the best of the targets tied with it
    :param figsize: figure size
    :return: the figure
    """
    _LOG.debug(hprint.to_str("scenario column figsize"))
    sport_names = [name for key, name in results if key == scenario]
    hdbg.dassert_lte(1, len(sport_names), "No result for scenario=%s", scenario)
    fig: Figure
    fig, axes = plt.subplots(
        1,
        2 * len(sport_names),
        figsize=figsize,
        squeeze=False,
        layout="constrained",
    )
    # One color scale per figure, of at least 1 point, so that a map with no
    # loss looks empty instead of showing its rounding.
    highest = max(
        results[(scenario, name)].states[column].max() for name in sport_names
    )
    v_max = max(1.0, float(highest))
    for i, sport_name in enumerate(sport_names):
        result = results[(scenario, sport_name)]
        model, settings = result.model, result.model.settings
        losses = result.states.pivot(
            index="hitter_cell", columns="node", values=column
        ).to_numpy()
        # The node of the center of the baseline, and the cell of the serve.
        home_xy = rosfrsnrs0spu.get_player1_xy(model.court)
        home = np.hypot(*(model.nodes_xy - home_xy).T).argmin()
        serve_xy = (settings["x1"], settings["y1"])
        serve_cell = np.hypot(*(model.hitters_xy - serve_xy).T).argmin()
        x_centers = np.unique(model.targets["x_m"])
        y_centers = np.unique(model.targets["y_m"])
        panels = [
            # The hitter cells are the target cells turned by 180 degrees, so
            # both axes run backward.
            (
                "by hitter position",
                -x_centers,
                -y_centers,
                losses[:, home].reshape(len(y_centers), len(x_centers)),
                "nearest",
                ("opponent", home_xy, "tab:blue"),
            ),
            # Linear between the nodes, as the backward induction reads them.
            (
                "by opponent position",
                model.node_x,
                model.node_y,
                losses[serve_cell].reshape(len(model.node_y), len(model.node_x)),
                "gouraud",
                (
                    "hitter",
                    tuple(model.hitters_xy[serve_cell]),
                    "tab:orange",
                ),
            ),
        ]
        for ax, (title, x, y, values, shading, (label, xy, color)) in zip(
            axes[0, 2 * i : 2 * i + 2], panels
        ):
            mesh = ax.pcolormesh(
                x,
                y,
                values,
                cmap="Blues",
                vmin=0.0,
                vmax=v_max,
                shading=shading,
                zorder=0,
            )
            racket_strategy_utils.draw_court(ax, model.court)
            rosfrsnrs0spu.draw_center_service_line(ax, model.court)
            ax.plot(*xy, "o", color=color, label=label)
            ax.set_title(
                f"{sport_name}, {title}\nmax {values.max():.1f} points",
                fontsize=11,
            )
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.1),
                fontsize=9,
                frameon=False,
            )
    names = {
        "loss_points": "the one-shot target",
        "tie_loss_points": "the best of the tied one-shot targets",
    }
    fig.suptitle(
        f"{_get_reach_rule_name(results)}: P(win) lost by {names[column]},"
        f" {scenario}",
        fontsize=12,
    )
    fig.colorbar(
        mesh, ax=axes[0].tolist(), label="points of P(win) lost", shrink=0.6
    )
    return fig
