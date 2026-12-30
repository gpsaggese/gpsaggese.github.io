"""
Utilities for the `racket_sports_09_bounce_sensitivity` notebook.

A sensitivity study of the Milestone 2 model (#1235): does "aim for the middle"
survive if player 1 can play the ball after the bounce, and if player 2 hits the
return from near the baseline? The default model does not change: every map
starts from the functions of `racket_sports_01_shot_probability_utils`, and the
2 additions are off by default.

- Player 1 after the bounce: the ball goes on in the same direction at
  `c * v_b`, and player 1 can meet it at any point of that path, for a time
  `t_b` after the landing: `compute_meeting_time()`
- Player 2's contact point: a point on the line of the serve, past its bounce:
  `compute_contact_point()`
- `t_b` is either fixed, for the sweeps, or computed for each sample from its
  own flight time, for the results: `compute_second_bounce_time()`

Names used for the targets, never to be mixed up:

- "center": the exact center of player 1's half, `(0, -L/4)`
- "middle": the 2 grid cells that touch the center
- "line": the best target on the center line (`x = 0`), at any depth

Import as:

import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_09_bounce_sensitivity_utils as rosfrsnrs0bsu
"""

import dataclasses
import functools
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebo
import helpers.hprint as hprint
import matplotlib.patches as mpatches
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
# The bounce
# #############################################################################


def compute_contact_point(
    serve_xy: Tuple[float, float],
    side: str,
    contact_y_m: Optional[float],
    court: racket_params.CourtGeometry,
) -> Tuple[float, float]:
    """
    Find where player 2 hits the return.

    The serve goes in a straight line from the server through its landing point
    `(x1, y1)`, and on past the bounce. Player 2 hits it on that line, at the
    distance `contact_y_m` from the net.

    :param serve_xy: where the serve lands, `(x1, y1)`, e.g., `(-2.1, 3.2)`
    :param side: "deuce" or "ad", the side the server serves from
    :param contact_y_m: distance of the contact point from the net in meters,
        at least `y1`; `None` for the current model, where player 2 hits from
        the landing point of the serve
    :param court: court geometry, e.g., `racket_params.TENNIS.court`
    :return: the contact point, e.g., `(-3.74, 12.9)` for the tennis default
        serve and a contact point about 1 m behind the baseline
    """
    _LOG.debug(hprint.to_str("serve_xy side contact_y_m court"))
    contact_xy = serve_xy
    if contact_y_m is not None:
        x1, y1 = serve_xy
        hdbg.dassert_lte(
            y1, contact_y_m, "Player 2 hits the serve after its bounce"
        )
        # The stance of the server of the notebook 01 widget, so that the line
        # of the serve is the one that the widget draws.
        server_x, server_y = rosfrsnrs0spu._get_server_xy(side, court)
        slope = (x1 - server_x) / (y1 - server_y)
        contact_xy = (x1 + slope * (contact_y_m - y1), contact_y_m)
    _LOG.debug("return=%s", contact_xy)
    return contact_xy


def compute_second_bounce_time(
    flight_time_s: np.ndarray, restitution: float, contact_height_m: float
) -> np.ndarray:
    """
    Compute the time from the landing of each return to its second bounce.

    A ball hit at the height `h` that lands after `T` seconds comes down at
    `g T / 2 + h / T`, with no drag and no spin. It leaves the court at `e`
    times that speed, so it bounces again after:
    ```
    t_b = e * (T + 2 h / (g T))
    ```
    This is never below `2 e sqrt(2 h / g)`, e.g., 0.68 s for `e = 0.75` and
    `h = 1` m. Player 1 loses the point at the second bounce, so it is the
    longest time they can have, an upper bound on their reach.

    :param flight_time_s: flight time `T` of each sample in seconds, positive
    :param restitution: vertical speed after the bounce over the one before,
        `e`, in `(0, 1]`, e.g., 0.75 for tennis on a hard court
    :param contact_height_m: height `h` where player 2 hits the ball, e.g., 1.0
    :return: `t_b` of each sample in seconds, same shape as `flight_time_s`
    """
    _LOG.debug(hprint.to_str("restitution contact_height_m"))
    hdbg.dassert_lt(0, restitution, "The restitution must be positive")
    hdbg.dassert_lte(restitution, 1, "The restitution is at most 1")
    hdbg.dassert_lte(0, contact_height_m, "The height must be non-negative")
    # A flight time of 0 would give an infinite time after the bounce.
    hdbg.dassert_lt(0, flight_time_s.min(), "Flight times must be positive")
    second_bounce_s: np.ndarray = restitution * (
        flight_time_s
        + 2 * contact_height_m / (racket_params.GRAVITY_MPS2 * flight_time_s)
    )
    return second_bounce_s


def compute_meeting_time(
    player_xy: Tuple[float, float],
    contact_xy: Tuple[float, float],
    x: np.ndarray,
    y: np.ndarray,
    flight_time_s: np.ndarray,
    reaction_time_s: float,
    move_speed_mps: float,
    bounce_speed_mps: float,
) -> np.ndarray:
    """
    Compute how long after the landing player 1 can first meet each return.

    After landing at `(X, Y)`, the ball goes on along its line at `w = c * v_b`,
    so `s` seconds later it is at `P(s) = (X, Y) + w s u`, with `u` the
    direction of the return. Player 1 can meet it there if:
    ```
    distance(player_xy, P(s)) <= v_p * max(0, T + s - t_r)
    ```
    The meeting time is the smallest `s >= 0` for which this holds. A return is
    then reached within a time `t_b` after the bounce if its meeting time is at
    most `t_b`, so one call covers every `t_b`.

    - `s = 0` is the rule of the current model, taken from
      `compute_is_reached()` itself: with `t_b = 0` the 2 agree exactly
    - Otherwise both sides are squared, which gives a quadratic equation in the
      time since player 1 started to run (or since the landing, if later)
    - `v_p` is constant from the end of the reaction, with no acceleration

    :param player_xy: where player 1 stands
    :param contact_xy: where player 2 hits the return
    :param x: landing `x` of each sample in meters, any shape
    :param y: landing `y` of each sample, same shape as `x`
    :param flight_time_s: flight time `T` of each sample in seconds
    :param reaction_time_s: reaction time `t_r` of player 1 in seconds
    :param move_speed_mps: running speed `v_p` of player 1 in m/s
    :param bounce_speed_mps: speed of the ball after the bounce, `c * v_b`
    :return: meeting time of each sample in seconds, same shape as `x`: 0 if
        player 1 is at the landing point in time, `inf` if they never meet the
        ball
    """
    _LOG.debug(
        hprint.to_str(
            "player_xy contact_xy reaction_time_s move_speed_mps"
            " bounce_speed_mps"
        )
    )
    hdbg.dassert_lte(0, bounce_speed_mps, "The ball does not go backward")
    # The rule of the current model; it also checks the inputs.
    is_reached = rosfrsnrs0spu.compute_is_reached(
        player_xy, x, y, flight_time_s, reaction_time_s, move_speed_mps
    )
    # Direction of the return, from player 2 to the landing point.
    dx = x - contact_xy[0]
    dy = y - contact_xy[1]
    dist_m = np.hypot(dx, dy)
    hdbg.dassert_lt(0, dist_m.min(), "A return cannot land where it is hit")
    # Player 1 cannot move before the reaction ends, so start the search there
    # if the ball has already landed: `start_s` seconds after the landing.
    start_s = np.maximum(0.0, reaction_time_s - flight_time_s)
    reach_m = move_speed_mps * np.maximum(0.0, flight_time_s - reaction_time_s)
    # Ball position at the start, relative to player 1, and its velocity.
    vel_x = bounce_speed_mps * dx / dist_m
    vel_y = bounce_speed_mps * dy / dist_m
    rel_x = x + vel_x * start_s - player_xy[0]
    rel_y = y + vel_y * start_s - player_xy[1]
    # `a tau^2 + b tau + d <= 0`, with `tau` the time since the start.
    a = bounce_speed_mps**2 - move_speed_mps**2
    b = 2 * (rel_x * vel_x + rel_y * vel_y - reach_m * move_speed_mps)
    d = rel_x**2 + rel_y**2 - reach_m**2
    discriminant = b**2 - 4 * a * d
    # Smallest positive root, in the form that also covers `a <= 0`: a ball
    # slower than player 1, or as fast.
    denominator = -b + np.sqrt(np.maximum(0.0, discriminant))
    has_root = (discriminant >= 0) & (denominator > 0)
    tau = np.full(x.shape, np.inf)
    np.divide(2 * d, denominator, out=tau, where=has_root)
    # Not reached at the landing means strictly later, even when rounding puts
    # the root at 0: `t_b = 0` stays the current model.
    tau = np.where(d <= 0, 0.0, tau)
    tiny = np.finfo(float).tiny
    meeting_time_s: np.ndarray = np.where(
        is_reached, 0.0, np.maximum(start_s + tau, tiny)
    )
    return meeting_time_s


# #############################################################################
# Settings
# #############################################################################


_SPORTS = {
    sport.name: sport
    for sport in (racket_params.TENNIS, racket_params.PICKLEBALL)
}

# Speeds of player 1 in m/s. 1.5 is the default of the model; 3 and 5 are
# assumptions, see the notebook for the peak speeds that bracket them.
V_P_VALUES = (1.5, 3.0, 5.0)

# Horizontal speed after the bounce over the one before, `c`: an assumption,
# since no source that we could open gives it. The sweep covers 0.4 to 0.9.
BOUNCE_SPEED_RATIO = 0.6
_BOUNCE_SPEED_RATIOS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

# Vertical speed after the bounce over the one before, `e`:
# - Tennis: about 0.75 on a hard court (Cross 2008)
# - Pickleball: an assumption, with no source that we could open
RESTITUTION = {"Tennis": 0.75, "Pickleball": 0.64}

# Fixed times after the bounce of the sweeps, in seconds.
_T_B_VALUES = tuple(step / 20 for step in range(21))

# Distance of player 2's contact point from the net, in meters. `None` is the
# current model. The baseline is at 11.885 m in tennis and 6.705 m in
# pickleball.
_CONTACT_Y_VALUES: Dict[str, Tuple[Optional[float], ...]] = {
    "Tennis": (None, 8.0, 10.9, 11.9, 12.9, 13.9, 14.9),
    "Pickleball": (None, 6.7, 7.3, 7.6, 7.9),
}
# The realistic contact points of the results:
# - Tennis: 1 m behind the baseline; most first serves are returned from 0 to 2
#   m behind it (Kovalchik and Albert 2022, hard court)
# - Pickleball: 0.9 m (3 feet) behind the baseline, from coaching advice only
REALISTIC_CONTACT_Y_M = {"Tennis": 12.9, "Pickleball": 7.6}

# The model has no net: targets closer to it than this are flagged.
NEAR_NET_M = 3.0

# The serve of the notebook 01 widget, shown when one serve is enough.
_DEFAULT_SERVE_NAME = "body-mid"


def get_bounce_settings(sport_name: str, **update: Any) -> Dict[str, Any]:
    """
    Get the settings of one run, by default the current model.

    :param sport_name: "Tennis" or "Pickleball"
    :param update: settings to change, e.g., `v_p=3.0`, `contact_y=12.9`
    :return: the settings of `get_default_settings()` of the notebook 05 utils,
        and:
        - `contact_y`: distance of the contact point from the net, or `None`
        - `c`: speed after the bounce over the one before
        - `e`: restitution of the bounce
        - `h`: height of player 2's contact point in meters
    """
    _LOG.debug(hprint.to_str("sport_name update"))
    settings: Dict[str, Any] = rosfrsnrs0vsu.get_default_settings(sport_name)
    settings["contact_y"] = None
    settings["c"] = BOUNCE_SPEED_RATIO
    settings["e"] = RESTITUTION[sport_name]
    settings["h"] = racket_params.DEFAULT_PLAYER.contact_height_m
    for name in update:
        hdbg.dassert_in(name, settings, "Unknown setting")
    settings.update(update)
    return settings


def get_serves(sport_name: str) -> List[Tuple[str, float, float]]:
    """
    Get the 9 deuce serves of notebook 05: wide, body, and T, at 3 depths.

    :param sport_name: "Tennis" or "Pickleball"
    :return: `(name, x1, y1)` per serve, e.g., `("body-mid", -2.1, 3.2)`
    """
    _LOG.debug(hprint.to_str("sport_name"))
    names = rosfrsnrs0vsu.get_experiment_config(True).serve_names
    serves: List[Tuple[str, float, float]] = rosfrsnrs0vsu.get_serves(
        sport_name, "deuce", names
    )
    return serves


# #############################################################################
# One map
# #############################################################################


@dataclasses.dataclass(frozen=True)
class ReturnSamples:
    """
    The simulated returns to every target, before choosing a time `t_b`.

    The arrays have one row per target and one column per sample.
    """

    # The settings of the run, from `get_bounce_settings()`.
    settings: Dict[str, Any]
    # One row per target, from `make_targets()`.
    targets: pd.DataFrame
    # Where player 2 hits the return.
    contact_xy: Tuple[float, float]
    # True where the return lands in.
    is_in: np.ndarray
    # Flight time of the return in seconds.
    flight_time_s: np.ndarray
    # Time after the landing when player 1 can first meet the ball, in seconds.
    meeting_time_s: np.ndarray


def make_targets(
    court: racket_params.CourtGeometry, n_x: int, n_y: int
) -> pd.DataFrame:
    """
    Make the targets of a map: the grid, the center line, and the center.

    :param court: court geometry
    :param n_x: grid columns, across the court
    :param n_y: grid rows, along the court
    :return: one row per target, with its `kind`:
        - "grid": the cells of `make_target_grid()`, in its order, with
          `is_middle` for the 2 cells that touch the center of the half, and
          `is_near_net` for the cells centered within `NEAR_NET_M` of the net
        - "line": `x = 0` at the depth of each grid row
        - "center": the exact center of the half, `(0, -L/4)`
    """
    _LOG.debug(hprint.to_str("court n_x n_y"))
    region = rosfrsnrs0spu.get_striker_half_region(court)
    grid = racket_scoring.make_target_grid(region, n_x, n_y)
    grid.insert(0, "kind", "grid")
    center_y = -court.length_m / 4
    # A cell touches the center if the center is inside it or on its edge.
    tol = 1e-9
    grid["is_middle"] = (
        (grid["x_min"] <= tol)
        & (grid["x_max"] >= -tol)
        & (grid["y_min"] <= center_y + tol)
        & (grid["y_max"] >= center_y - tol)
    )
    grid["is_near_net"] = grid["y_m"] > -NEAR_NET_M
    # The center line and the center are extra targets, never part of the best
    # region.
    line = pd.DataFrame(
        {"kind": "line", "x_m": 0.0, "y_m": grid["y_m"].unique()}
    )
    center = pd.DataFrame({"kind": ["center"], "x_m": [0.0], "y_m": [center_y]})
    targets = pd.concat([grid, line, center], ignore_index=True)
    for name in ("is_middle", "is_near_net"):
        targets[name] = targets[name].eq(True)
    return targets


@functools.lru_cache(maxsize=4)
def _sample_target_landings(
    sport_name: str,
    n_x: int,
    n_y: int,
    std_xy: Tuple[float, float],
    n_samples: int,
    seed: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Draw the landing points of every target with common random numbers.

    As in `compute_winner_heatmap()`, each target gets a new generator with the
    same seed, so 2 targets differ only because of where they aim. The landing
    points do not depend on the serve, the contact point, or player 1, so the
    runs of a sport share them: the cache makes a sweep several times faster.

    :param sport_name: "Tennis" or "Pickleball"
    :param n_x: grid columns, across the court
    :param n_y: grid rows, along the court
    :param std_xy: standard deviations `(std_x2, std_y2)` in meters
    :param n_samples: samples per target
    :param seed: seed of the generator of every target
    :return: the targets of `make_targets()`, and the read-only arrays `x`,
        `y`, and `is_in`, with one row per target
    """
    _LOG.debug(hprint.to_str("sport_name n_x n_y std_xy n_samples seed"))
    court = _SPORTS[sport_name].court
    targets = make_targets(court, n_x, n_y)
    points = [
        rosfrsnrs0spu.sample_landings(
            target_xy, std_xy, n_samples, np.random.default_rng(seed)
        )
        for target_xy in zip(targets["x_m"], targets["y_m"])
    ]
    x = np.stack([point[0] for point in points])
    y = np.stack([point[1] for point in points])
    is_in = rosfrsnrs0spu.get_striker_half_region(court).contains(x, y)
    # A run that changed a cached array would change every later run.
    for array in (x, y, is_in):
        array.setflags(write=False)
    return targets, x, y, is_in


def simulate_returns(settings: Dict[str, Any]) -> ReturnSamples:
    """
    Simulate the returns to every target of a map.

    :param settings: settings, from `get_bounce_settings()`, with a legal serve
    :return: the samples, from which `compute_bounce_map()` computes the map for
        any time after the bounce
    """
    _LOG.debug(hprint.to_str("settings"))
    court = _SPORTS[settings["sport"]].court
    serve_xy = (settings["x1"], settings["y1"])
    _, fault = rosfrsnrs0spu.check_serve(settings["side"], *serve_xy, court)
    hdbg.dassert_eq(fault, "", "The serve must be legal: %s", settings)
    targets, x, y, is_in = _sample_target_landings(
        settings["sport"],
        settings["n_x"],
        settings["n_y"],
        (settings["std_x2"], settings["std_y2"]),
        settings["n_samples"],
        settings["seed"],
    )
    # The flight starts where player 2 hits the ball.
    contact_xy = compute_contact_point(
        serve_xy, settings["side"], settings["contact_y"], court
    )
    flight_time_s = rosfrsnrs0spu.compute_flight_time(
        contact_xy, x, y, settings["ball_speed"]
    )
    meeting_time_s = compute_meeting_time(
        rosfrsnrs0spu.get_player1_xy(court),
        contact_xy,
        x,
        y,
        flight_time_s,
        settings["t_r"],
        settings["v_p"],
        settings["c"] * settings["ball_speed"],
    )
    samples = ReturnSamples(
        settings, targets, contact_xy, is_in, flight_time_s, meeting_time_s
    )
    return samples


def compute_bounce_map(
    samples: ReturnSamples, t_b: Union[float, np.ndarray]
) -> pd.DataFrame:
    """
    Compute `P(winner)` of every target, for a time after the bounce.

    :param samples: the samples, from `simulate_returns()`
    :param t_b: how long after the landing player 1 can still play the ball, in
        seconds: one number, or one per sample; 0 is the current model
    :return: the targets of `make_targets()`, with `p_winner`, `p_winner_se`,
        `p_in`, and `p_reached`, as in `compute_winner_heatmap()`
    """
    hdbg.dassert_lte(0, np.min(t_b), "t_b must be non-negative")
    is_reached = samples.meeting_time_s <= t_b
    # A winner is one event on each sample: in AND not reached (GP on #690).
    p_winner = (samples.is_in & ~is_reached).mean(axis=1)
    n_samples = samples.is_in.shape[1]
    bounce_map = samples.targets.assign(
        p_winner=p_winner,
        p_winner_se=np.sqrt(p_winner * (1 - p_winner) / n_samples),
        p_in=samples.is_in.mean(axis=1),
        p_reached=is_reached.mean(axis=1),
    )
    return bounce_map


def compute_sample_t_b(samples: ReturnSamples, share: float) -> np.ndarray:
    """
    Compute a realistic time after the bounce for each sample.

    :param samples: the samples, from `simulate_returns()`
    :param share: share of the time to the second bounce that player 1 can use:
        1.0 is the upper bound, 0.0 the current model
    :return: `t_b` of each sample in seconds
    """
    _LOG.debug(hprint.to_str("share"))
    hdbg.dassert_lte(0, share, "The share must be non-negative")
    hdbg.dassert_lte(share, 1, "Player 1 loses the point at the second bounce")
    t_b: np.ndarray = share * compute_second_bounce_time(
        samples.flight_time_s, samples.settings["e"], samples.settings["h"]
    )
    return t_b


def summarize_bounce_map(bounce_map: pd.DataFrame) -> Dict[str, Any]:
    """
    Summarize a map: its best region against the middle of the half.

    The best region is `find_best_region()`, within 2 SE of the highest cell.
    It can split into a left and a right part, whose centroid is in between, so
    the distances are to its cells and never to its centroid.

    :param bounce_map: the map, from `compute_bounce_map()`
    :return:
        - `best_x`, `best_y`, `best_p`: the highest cell of the grid, and
          `best_dist_m`, its distance from the center of the half
        - `region_dist_m`: distance from the center to the nearest cell of the
          best region; `n_region_cells`: its size
        - `is_middle_best`: whether a cell of the middle is in the best region
        - `center_p`: `P(winner)` at the exact center of the half
        - `loss_points`: `best_p - center_p`, in points of 0.01
        - `line_y`, `line_p`: the best target on the center line, at any depth
        - `is_near_net`: whether a cell of the best region is near the net
        - `far_*`: the same with the cells near the net left out
    """
    # Work on arrays: a sweep summarizes about 18,000 maps, and selecting rows of
    # a dataframe costs more than computing the map.
    kind = bounce_map["kind"].to_numpy()
    x = bounce_map["x_m"].to_numpy()
    y = bounce_map["y_m"].to_numpy()
    p_winner = bounce_map["p_winner"].to_numpy()
    p_winner_se = bounce_map["p_winner_se"].to_numpy()
    is_middle = bounce_map["is_middle"].to_numpy()
    is_near_net = bounce_map["is_near_net"].to_numpy()
    i_center = int(np.flatnonzero(kind == "center")[0])
    dist_m = np.hypot(x - x[i_center], y - y[i_center])
    # The best target on the center line, at any depth.
    i_lines = np.flatnonzero(kind == "line")
    i_line = i_lines[np.argmax(p_winner[i_lines])]
    summary: Dict[str, Any] = {
        "center_p": float(p_winner[i_center]),
        "line_y": float(y[i_line]),
        "line_p": float(p_winner[i_line]),
    }
    # The whole grid, then the grid without the cells near the net.
    is_grid = kind == "grid"
    for prefix, is_cell in (("", is_grid), ("far_", is_grid & ~is_near_net)):
        i_cells = np.flatnonzero(is_cell)
        cells = pd.DataFrame(
            {
                "x_m": x[i_cells],
                "y_m": y[i_cells],
                "p_winner": p_winner[i_cells],
                "p_winner_se": p_winner_se[i_cells],
            }
        )
        i_region = i_cells[rosfrsnrs0spu.find_best_region(cells)]
        i_best = i_cells[np.argmax(p_winner[i_cells])]
        summary[f"{prefix}best_x"] = float(x[i_best])
        summary[f"{prefix}best_y"] = float(y[i_best])
        summary[f"{prefix}best_p"] = float(p_winner[i_best])
        summary[f"{prefix}best_dist_m"] = float(dist_m[i_best])
        summary[f"{prefix}region_dist_m"] = float(dist_m[i_region].min())
        summary[f"{prefix}n_region_cells"] = len(i_region)
        summary[f"{prefix}is_middle_best"] = bool(is_middle[i_region].any())
        summary[f"{prefix}loss_points"] = 100 * float(
            p_winner[i_best] - p_winner[i_center]
        )
        if not prefix:
            summary["is_near_net"] = bool(is_near_net[i_region].any())
    return summary


# #############################################################################
# Part 1: The check against the current model
# #############################################################################


def check_current_model(**update: Any) -> pd.DataFrame:
    """
    Compare the maps with `t_b = 0` with the maps of notebook 01.

    :param update: settings to change, e.g., `n_samples=1100`
    :return: one row per sport, with the number of maps (9 serves and 3 speeds
        of player 1) and the largest absolute difference of `p_winner`,
        `p_winner_se`, `p_in`, and `p_reached` over all their cells
    """
    _LOG.debug(hprint.to_str("update"))
    rows = []
    for sport_name, sport in _SPORTS.items():
        max_diffs = []
        for _, x1, y1 in get_serves(sport_name):
            for v_p in V_P_VALUES:
                settings = get_bounce_settings(
                    sport_name, x1=x1, y1=y1, v_p=v_p, **update
                )
                current = rosfrsnrs0spu.compute_winner_heatmap(
                    (x1, y1),
                    (settings["std_x2"], settings["std_y2"]),
                    settings["ball_speed"],
                    settings["t_r"],
                    v_p,
                    sport.court,
                    settings["n_x"],
                    settings["n_y"],
                    settings["n_samples"],
                    settings["seed"],
                )
                bounce_map = compute_bounce_map(simulate_returns(settings), 0.0)
                grid = bounce_map[bounce_map["kind"] == "grid"]
                columns = ["p_winner", "p_winner_se", "p_in", "p_reached"]
                diff = grid[columns].to_numpy() - current[columns].to_numpy()
                max_diffs.append(float(np.abs(diff).max()))
        rows.append(
            {
                "sport": sport_name,
                "n_maps": len(max_diffs),
                "max_abs_diff": max(max_diffs),
            }
        )
    checks = pd.DataFrame(rows)
    return checks


# #############################################################################
# Part 2: Realistic values
# #############################################################################

# The cases of the results: whether player 2 hits from the realistic contact
# point, and the share of the time to the second bounce that player 1 can use.
CASES: Dict[str, Tuple[bool, float]] = {
    "today": (False, 0.0),
    "contact": (True, 0.0),
    "bounce_half": (False, 0.5),
    "bounce_full": (False, 1.0),
    "both_half": (True, 0.5),
    "both_full": (True, 1.0),
}
# The names of the cases in the tables and the plots.
_CASE_TITLES = {
    "today": "today: no bounce,\nhit at the serve landing",
    "contact": "contact alone:\nhit behind the baseline",
    "bounce_half": "bounce alone,\nhalf of the time",
    "bounce_full": "bounce alone,\nup to the second bounce",
    "both_half": "both, half of the time\nto the second bounce",
    "both_full": "both, up to\nthe second bounce",
}


def run_cases(
    v_ps: Sequence[float] = V_P_VALUES,
    case_names: Sequence[str] = tuple(CASES),
    **update: Any,
) -> pd.DataFrame:
    """
    Run the cases of `CASES` at realistic values, for every serve.

    :param v_ps: the speeds of player 1
    :param case_names: the cases to run, all by default
    :param update: settings to change, e.g., `c=0.9`, `seed=2`; a `contact_y`
        replaces the realistic contact point
    :return: one row per sport, serve, `v_p`, and case, with the median flight
        time and `t_b` of the returns to the center, and the summary of the map
    """
    _LOG.debug(hprint.to_str("v_ps case_names update"))
    contact_ys = dict(REALISTIC_CONTACT_Y_M)
    if "contact_y" in update:
        contact_ys = dict.fromkeys(_SPORTS, update.pop("contact_y"))
    rows = []
    for sport_name in _SPORTS:
        for serve_name, x1, y1 in get_serves(sport_name):
            for v_p in v_ps:
                for is_realistic in (False, True):
                    # The cases with this contact point share the samples.
                    shares = {
                        name: CASES[name][1]
                        for name in case_names
                        if CASES[name][0] == is_realistic
                    }
                    if not shares:
                        continue
                    contact_y = contact_ys[sport_name] if is_realistic else None
                    settings = get_bounce_settings(
                        sport_name, x1=x1, y1=y1, v_p=v_p, contact_y=contact_y
                    )
                    settings.update(update)
                    samples = simulate_returns(settings)
                    for case, share in shares.items():
                        t_b = compute_sample_t_b(samples, share)
                        bounce_map = compute_bounce_map(samples, t_b)
                        row = {
                            "sport": sport_name,
                            "serve": serve_name,
                            "v_p": v_p,
                            "case": case,
                            # The center is the last target.
                            "flight_s": float(
                                np.median(samples.flight_time_s[-1])
                            ),
                            "t_b_s": float(np.median(t_b[-1])),
                        }
                        row.update(summarize_bounce_map(bounce_map))
                        rows.append(row)
    cases = pd.DataFrame(rows)
    return cases


def summarize_cases(cases: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize the cases over the serves.

    :param cases: the rows of `run_cases()`
    :return: one row per sport, `v_p`, and case, with the medians over the
        serves of `t_b`, the distances, and the probabilities, the range of
        `center_p`, and the number of serves where:
        - `n_middle_best`: the middle is in the best region
        - `n_near_net`: the best region has a cell near the net
        - `n_far_middle_best`: the middle is in the best region of the cells
          that are not near the net
    """
    _LOG.debug(hprint.to_str("cases.shape"))
    groups = cases.groupby(["sport", "v_p", "case"], sort=False)
    summary = groups.agg(
        n_serves=("serve", "size"),
        t_b_s=("t_b_s", "median"),
        n_middle_best=("is_middle_best", "sum"),
        region_dist_m=("region_dist_m", "median"),
        best_dist_m=("best_dist_m", "median"),
        best_p=("best_p", "median"),
        center_p=("center_p", "median"),
        center_p_min=("center_p", "min"),
        center_p_max=("center_p", "max"),
        loss_points=("loss_points", "median"),
        line_p=("line_p", "median"),
        line_y=("line_y", "median"),
        n_near_net=("is_near_net", "sum"),
        n_far_middle_best=("far_is_middle_best", "sum"),
        far_best_p=("far_best_p", "median"),
        far_loss_points=("far_loss_points", "median"),
    )
    # The order of `CASES`, since the runs come contact point by contact point.
    summary = summary.reset_index()
    order = summary["case"].map({name: i for i, name in enumerate(CASES)})
    summary = (
        summary.assign(order=order)
        .sort_values(["sport", "v_p", "order"], ascending=[False, True, True])
        .drop(columns="order")
        .reset_index(drop=True)
    )
    return summary


def make_center_best_table(summary: pd.DataFrame, v_p: float) -> pd.DataFrame:
    """
    Compare the center with the best target, for one speed of player 1.

    :param summary: the rows of `summarize_cases()`
    :param v_p: the speed of player 1, e.g., 3.0
    :return: one row per case, and for each sport the median `P(winner)` over
        the serves of the exact center and of the highest cell of the grid
    """
    _LOG.debug(hprint.to_str("v_p"))
    rows = summary[summary["v_p"] == v_p]
    hdbg.dassert_lt(0, len(rows), "No case with v_p=%s", v_p)
    tables = {
        sport_name: grp.set_index("case")[["center_p", "best_p"]]
        for sport_name, grp in rows.groupby("sport", sort=False)
    }
    table = pd.concat(tables, axis=1)
    table = table.rename(columns={"center_p": "center", "best_p": "best"})
    table = table.rename(
        index={name: " ".join(_CASE_TITLES[name].split()) for name in CASES}
    )
    table.index.name = f"v_p = {v_p:g} m/s"
    return table


def summarize_best_targets(cases: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize where the best targets are, for the advice to player 2.

    The cells near the net are left out, since the model has no net. The serves
    are to the deuce box, so player 2 hits from `x < 0` and a target at `x > 0`
    is cross-court.

    :param cases: the rows of `run_cases()`
    :return: one row per sport, `v_p`, and case with both additions:
        - `best_p_min`, `best_p_max`: range over the serves of the highest
          `P(winner)`
        - `n_cross_court`: number of serves whose best target is cross-court
        - `from_center_line_m`: median distance of the best target from the
          center line; `inside_sideline_m`: the same from the sideline
        - `from_net_m`: median distance of the best target from the net
    """
    _LOG.debug(hprint.to_str("cases.shape"))
    cases = cases[cases["case"].isin(["both_half", "both_full"])]
    rows = []
    for (sport_name, v_p, case), grp in cases.groupby(
        ["sport", "v_p", "case"], sort=False
    ):
        from_center_line_m = float(grp["far_best_x"].abs().median())
        half_width_m = _SPORTS[sport_name].court.width_m / 2
        rows.append(
            {
                "sport": sport_name,
                "v_p": v_p,
                "case": case,
                "best_p_min": grp["far_best_p"].min(),
                "best_p_max": grp["far_best_p"].max(),
                "n_cross_court": int((grp["far_best_x"] > 0).sum()),
                "from_center_line_m": from_center_line_m,
                "inside_sideline_m": half_width_m - from_center_line_m,
                "from_net_m": float(-grp["far_best_y"].median()),
            }
        )
    best_targets = pd.DataFrame(rows)
    return best_targets


def summarize_effects(cases: pd.DataFrame, share_name: str) -> pd.DataFrame:
    """
    Split the change of `P(winner)` into the 2 additions to the model.

    For each serve, with the same samples in every case:
    - `contact`: the contact point alone
    - `bounce`: the time after the bounce alone
    - `both`: the 2 together
    - `interaction`: `both - contact - bounce`

    :param cases: the rows of `run_cases()`
    :param share_name: "full" or "half", the share of the time to the second
        bounce that player 1 can use
    :return: the changes from the current model in points of 0.01, medians over
        the serves, one row per sport, `v_p`, and metric (`center_p`, `best_p`)
    """
    _LOG.debug(hprint.to_str("share_name"))
    hdbg.dassert_in(share_name, ("full", "half"), "Unknown share")
    rows = []
    for metric in ("center_p", "best_p"):
        table = cases.pivot(
            index=["sport", "v_p", "serve"], columns="case", values=metric
        )
        changes = pd.DataFrame(
            {
                "contact": table["contact"] - table["today"],
                "bounce": table[f"bounce_{share_name}"] - table["today"],
                "both": table[f"both_{share_name}"] - table["today"],
            }
        )
        changes["interaction"] = (
            changes["both"] - changes["contact"] - changes["bounce"]
        )
        medians = 100 * changes.groupby(level=["sport", "v_p"]).median()
        rows.append(medians.assign(metric=metric).reset_index())
    effects = pd.concat(rows, ignore_index=True)
    effects = effects[
        ["metric", "sport", "v_p", "contact", "bounce", "both", "interaction"]
    ]
    # Tennis first, as in the other tables.
    effects = effects.sort_values(
        ["metric", "sport", "v_p"], ascending=[False, False, True]
    ).reset_index(drop=True)
    return effects


# Changes of one assumption at a time, around the realistic values:
# - `c`: the ends of the sweep
# - `e`: tennis covers grass to clay (0.6 to 0.85, Cross 2008); the same range
#   is an assumption for pickleball
# - `h`: a low and a high contact point, assumptions
# - `seed`: other random numbers
_VARIANTS: Dict[str, Dict[str, Any]] = {
    "base": {},
    "c=0.4": {"c": 0.4},
    "c=0.9": {"c": 0.9},
    "e=0.6": {"e": 0.6},
    "e=0.85": {"e": 0.85},
    "h=0.5": {"h": 0.5},
    "h=1.5": {"h": 1.5},
    "seed=2": {"seed": 2},
}


def run_variants(v_ps: Sequence[float] = V_P_VALUES) -> pd.DataFrame:
    """
    Repeat the cases with one assumption changed at a time.

    :param v_ps: the speeds of player 1
    :return: the rows of `run_cases()` with the case "both_half", the more
        cautious of the 2 with both additions, and the name of the `variant`
    """
    _LOG.debug(hprint.to_str("v_ps"))
    dfs = []
    for name, update in tqdm(_VARIANTS.items(), desc="variants"):
        cases = run_cases(v_ps, ["both_half"], **update)
        dfs.append(cases.assign(variant=name))
    variants = pd.concat(dfs, ignore_index=True)
    return variants


def summarize_variants(variants: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize the variants over the serves.

    :param variants: the rows of `run_variants()`
    :return: one row per variant and sport, one column per `v_p`: the median
        loss of the center in points, and in how many serves the middle is in
        the best region
    """
    _LOG.debug(hprint.to_str("variants.shape"))
    summary = variants.pivot_table(
        index=["sport", "variant"],
        columns="v_p",
        values=["loss_points", "is_middle_best"],
        aggfunc={"loss_points": "median", "is_middle_best": "sum"},
        sort=False,
    )
    summary = summary.rename(
        columns={"is_middle_best": "n_middle_best"}, level=0
    )
    return summary


# #############################################################################
# Part 3: Sweep of a fixed time after the bounce
# #############################################################################


def make_sweep_specs() -> List[Dict[str, Any]]:
    """
    List the runs of the sweep, each used for every `t_b`.

    - Every contact point at the base `c`
    - Every `c` at today's and at the realistic contact point

    :return: one set of settings per run, with the extra key `serve`
    """
    specs = []
    for sport_name in _SPORTS:
        realistic_y = REALISTIC_CONTACT_Y_M[sport_name]
        pairs = [
            (contact_y, BOUNCE_SPEED_RATIO)
            for contact_y in _CONTACT_Y_VALUES[sport_name]
        ]
        pairs += [
            (contact_y, c)
            for contact_y in (None, realistic_y)
            for c in _BOUNCE_SPEED_RATIOS
            if c != BOUNCE_SPEED_RATIO
        ]
        for serve_name, x1, y1 in get_serves(sport_name):
            for contact_y, c in pairs:
                for v_p in V_P_VALUES:
                    settings = get_bounce_settings(
                        sport_name,
                        x1=x1,
                        y1=y1,
                        contact_y=contact_y,
                        c=c,
                        v_p=v_p,
                    )
                    specs.append(dict(settings, serve=serve_name))
    return specs


def run_t_b_sweep(
    specs: Sequence[Dict[str, Any]],
    t_bs: Sequence[float] = _T_B_VALUES,
) -> pd.DataFrame:
    """
    Sweep a fixed time after the bounce.

    :param specs: the runs, from `make_sweep_specs()`
    :param t_bs: the times after the bounce in seconds, from 0
    :return: one row per run and `t_b`, with the summary of its map; today's
        contact point has a `contact_y` of 0
    """
    _LOG.debug(hprint.to_str("len(specs) t_bs"))
    rows = []
    for spec in tqdm(specs, desc="sweep"):
        settings = {name: spec[name] for name in spec if name != "serve"}
        samples = simulate_returns(settings)
        for t_b in t_bs:
            row = {
                "sport": spec["sport"],
                "serve": spec["serve"],
                "seed": spec["seed"],
                # `None` would be dropped by `groupby()`.
                "contact_y": spec["contact_y"] or 0.0,
                "c": spec["c"],
                "v_p": spec["v_p"],
                "t_b": t_b,
            }
            row.update(summarize_bounce_map(compute_bounce_map(samples, t_b)))
            rows.append(row)
    sweep = pd.DataFrame(rows)
    return sweep


# The middle also counts as lost, in practice, above this loss.
_LARGE_LOSS_POINTS = 5.0


def find_middle_thresholds(sweep: pd.DataFrame) -> pd.DataFrame:
    """
    Find the smallest time after the bounce at which the middle stops being
    among the best targets.

    :param sweep: the rows of `run_t_b_sweep()`
    :return: one row per run:
        - `t_b_leave`: the smallest `t_b` where no cell of the middle is in the
          best region; 0 if it is out in the current model, NaN if it never
          leaves
        - `comes_back`: whether the middle is best again at a larger `t_b`
        - `comes_back_best_p`: the highest `P(winner)` of the best cell where it
          is, NaN if it does not come back; near 0, every target ties because
          player 1 reaches everything
        - `t_b_leave_far`: the same as `t_b_leave`, without the cells near the
          net
        - `t_b_large_loss`: the smallest `t_b` where the center loses more than
          5 points to the best cell
    """
    _LOG.debug(hprint.to_str("sweep.shape"))
    keys = ["sport", "serve", "seed", "contact_y", "c", "v_p"]
    rows = []
    for key, grp in sweep.groupby(keys, sort=False):
        grp = grp.sort_values("t_b")
        t_b = grp["t_b"].to_numpy()
        is_best = grp["is_middle_best"].to_numpy()
        is_out = ~is_best
        is_far_out = ~grp["far_is_middle_best"].to_numpy()
        is_large = grp["loss_points"].to_numpy() > _LARGE_LOSS_POINTS
        row = dict(zip(keys, key))
        for name, flags in (
            ("t_b_leave", is_out),
            ("t_b_leave_far", is_far_out),
            ("t_b_large_loss", is_large),
        ):
            row[name] = t_b[np.argmax(flags)] if flags.any() else np.nan
        # Best again after having left.
        is_back = is_best & (np.cumsum(is_out) > 0)
        row["comes_back"] = bool(is_back.any())
        row["comes_back_best_p"] = (
            grp["best_p"].to_numpy()[is_back].max() if is_back.any() else np.nan
        )
        rows.append(row)
    thresholds = pd.DataFrame(rows)
    return thresholds


def compare_seeds(
    specs: Sequence[Dict[str, Any]], thresholds: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """
    Repeat the main runs of the sweep with other random numbers.

    :param specs: the runs, from `make_sweep_specs()`; only those with the base
        `c` and today's or the realistic contact point are repeated
    :param thresholds: the thresholds of `specs`, from
        `find_middle_thresholds()`
    :param seed: the other seed, e.g., 2
    :return: one row per repeated run, with `t_b_leave` and `t_b_leave_seed`,
        the thresholds with the 2 seeds
    """
    _LOG.debug(hprint.to_str("len(specs) seed"))
    seed_specs = [
        dict(spec, seed=seed)
        for spec in specs
        if spec["c"] == BOUNCE_SPEED_RATIO
        and spec["contact_y"] in (None, REALISTIC_CONTACT_Y_M[spec["sport"]])
    ]
    seed_thresholds = find_middle_thresholds(run_t_b_sweep(seed_specs))
    keys = ["sport", "serve", "contact_y", "c", "v_p"]
    comparison = seed_thresholds[keys + ["t_b_leave"]].merge(
        thresholds[keys + ["t_b_leave"]],
        on=keys,
        suffixes=("_seed", ""),
        validate="one_to_one",
    )
    hdbg.dassert_eq(len(comparison), len(seed_specs), "Missing thresholds")
    return comparison[keys + ["t_b_leave", "t_b_leave_seed"]]


def summarize_thresholds(
    thresholds: pd.DataFrame, column: str, by: str
) -> pd.DataFrame:
    """
    Summarize a threshold over the serves.

    :param thresholds: the rows of `find_middle_thresholds()`
    :param column: the threshold, e.g., "t_b_leave"
    :param by: the setting of the rows, "contact_y" or "c"
    :return: one row per sport and value of `by`, one column per `v_p`, with the
        range over the serves, e.g., "0.15 to 0.30"
    """
    _LOG.debug(hprint.to_str("column by"))
    hdbg.dassert_in(by, ("contact_y", "c"), "Unknown setting")

    def _format_range(values: pd.Series) -> str:
        """
        Format the range of the thresholds, "never" for a NaN.
        """
        low = values.min()
        high = values.max(skipna=False)
        texts = [
            "never" if np.isnan(value) else f"{value:.2f}"
            for value in (low, high)
        ]
        text = texts[0] if texts[0] == texts[1] else " to ".join(texts)
        return text

    summary = thresholds.pivot_table(
        index=["sport", by],
        columns="v_p",
        values=column,
        aggfunc=_format_range,
        dropna=False,
        sort=False,
    )
    summary = summary.dropna(how="all")
    summary = summary.sort_index(level=["sport", by], ascending=[False, True])
    if by == "contact_y":
        # The current model has no contact point of its own.
        summary = summary.rename(index={0.0: "today"}, level=by)
    return summary


# #############################################################################
# Plots
# #############################################################################


# Player 1's speed is ordered, so its colors are 3 steps of one blue ramp.
_V_P_COLORS = {1.5: "#84b9f3", 3.0: "#257de0", 5.0: "#0e3d7e"}


def _draw_bounce_map(
    ax: Axes,
    bounce_map: pd.DataFrame,
    court: racket_params.CourtGeometry,
) -> Any:
    """
    Draw a map on player 1's half, with its best region and the center.

    :param ax: axes to draw on
    :param bounce_map: the map, from `compute_bounce_map()`
    :param court: court geometry
    :return: the image, for the color bar
    """
    grid = bounce_map[bounce_map["kind"] == "grid"]
    summary = summarize_bounce_map(bounce_map)
    values = grid.pivot(index="y_m", columns="x_m", values="p_winner")
    half_width = court.width_m / 2
    image = ax.imshow(
        values.to_numpy(),
        origin="lower",
        extent=(-half_width, half_width, -court.length_m / 2, 0),
        cmap=rosfrsnrs0spu.HEATMAP_CMAP,
        vmin=0,
        vmax=1,
        aspect="equal",
        zorder=0,
    )
    racket_strategy_utils.draw_court(ax, court)
    # Each cell of the best region gets a black frame.
    for _, cell in grid[rosfrsnrs0spu.find_best_region(grid)].iterrows():
        ax.add_patch(
            mpatches.Rectangle(
                (cell["x_min"], cell["y_min"]),
                cell["x_max"] - cell["x_min"],
                cell["y_max"] - cell["y_min"],
                fill=False,
                edgecolor=rosfrsnrs0spu.HEATMAP_BEST_COLOR,
                linewidth=1.8,
                zorder=3,
            )
        )
    # The zone where the missing net matters.
    ax.axhline(-NEAR_NET_M, color="black", linestyle=":", linewidth=1.2)
    ax.plot(
        0,
        -court.length_m / 4,
        "X",
        color="black",
        markeredgecolor="white",
        markersize=11,
        zorder=4,
    )
    player1_xy = rosfrsnrs0spu.get_player1_xy(court)
    ax.plot(*player1_xy, "o", color="tab:blue", markersize=9, zorder=4)
    ax.set_xlim(-half_width - 0.3, half_width + 0.3)
    ax.set_ylim(-court.length_m / 2 - 0.6, 0.3)
    ax.set_xlabel(
        f"best {summary['best_p']:.2f}, center {summary['center_p']:.2f}"
    )
    return image


def plot_case_maps(sport_name: str, v_p: float) -> Figure:
    """
    Plot the maps of the cases side by side, for the default serve.

    :param sport_name: "Tennis" or "Pickleball"
    :param v_p: speed of player 1 in m/s
    :return: the figure
    """
    _LOG.debug(hprint.to_str("sport_name v_p"))
    court = _SPORTS[sport_name].court
    names = ("today", "contact", "bounce_full", "both_half", "both_full")
    fig: Figure
    fig, axes = plt.subplots(
        1, len(names), figsize=(3.1 * len(names), 5.6), layout="constrained"
    )
    for ax, name in zip(axes, names):
        is_realistic, share = CASES[name]
        contact_y = REALISTIC_CONTACT_Y_M[sport_name] if is_realistic else None
        settings = get_bounce_settings(sport_name, v_p=v_p, contact_y=contact_y)
        samples = simulate_returns(settings)
        t_b = compute_sample_t_b(samples, share)
        image = _draw_bounce_map(ax, compute_bounce_map(samples, t_b), court)
        ax.set_title(_CASE_TITLES[name], fontsize=10)
    fig.colorbar(image, ax=axes, label="P(winner)", shrink=0.8)
    fig.suptitle(
        f"{sport_name}, v_p = {v_p:g} m/s, serve {_DEFAULT_SERVE_NAME}: framed"
        " cells = best region, X = center of the half, blue = player 1,"
        f" dotted = {NEAR_NET_M:g} m from the net",
        fontsize=11,
    )
    return fig


def plot_t_b_sweep(sweep: pd.DataFrame, cases: pd.DataFrame) -> Figure:
    """
    Plot `P(winner)` of the best cell and of the center against `t_b`.

    One row per sport; the columns are today's and the realistic contact point.
    The lines are medians over the serves, at the base `c`. The gray band goes
    from half of the realistic `t_b` to all of it.

    :param sweep: the rows of `run_t_b_sweep()`
    :param cases: the rows of `run_cases()`, for the realistic `t_b`
    :return: the figure
    """
    _LOG.debug(hprint.to_str("sweep.shape cases.shape"))
    fig: Figure
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.5), sharex=True, sharey=True, layout="constrained"
    )
    sweep = sweep[sweep["c"] == BOUNCE_SPEED_RATIO]
    for i, sport_name in enumerate(_SPORTS):
        columns = (
            ("hit where the serve lands (today)", 0.0, "bounce"),
            (
                f"hit {REALISTIC_CONTACT_Y_M[sport_name]:g} m from the net",
                REALISTIC_CONTACT_Y_M[sport_name],
                "both",
            ),
        )
        for ax, (title, contact_y, case) in zip(axes[i], columns):
            is_sport = cases["sport"] == sport_name
            t_b_low, t_b_high = (
                cases.loc[is_sport & (cases["case"] == name), "t_b_s"].median()
                for name in (f"{case}_half", f"{case}_full")
            )
            ax.axvspan(t_b_low, t_b_high, color="#e7e7e7", zorder=0)
            runs = sweep[
                (sweep["sport"] == sport_name)
                & (sweep["contact_y"] == contact_y)
            ]
            for v_p, color in _V_P_COLORS.items():
                medians = runs[runs["v_p"] == v_p].groupby("t_b")[
                    ["best_p", "center_p"]
                ]
                lines = medians.median()
                ax.plot(
                    lines.index,
                    lines["best_p"],
                    "-",
                    color=color,
                    linewidth=2,
                    label=f"best cell, v_p = {v_p:g} m/s",
                )
                ax.plot(
                    lines.index,
                    lines["center_p"],
                    "--",
                    color=color,
                    linewidth=2,
                    label=f"center of the half, v_p = {v_p:g} m/s",
                )
            ax.set_title(f"{sport_name}: {title}", fontsize=11)
            ax.grid(color="#e7e7e7", linewidth=0.8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
        axes[i, 0].set_ylabel("P(winner), median of 9 serves")
    for ax in axes[1]:
        ax.set_xlabel("fixed time after the bounce, t_b (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=9)
    fig.suptitle(
        "Gray band: from half of the realistic time to the second bounce to all"
        " of it",
        fontsize=11,
    )
    return fig
