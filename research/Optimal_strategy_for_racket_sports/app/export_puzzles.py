#!/usr/bin/env python

"""
Export the puzzles of the racket sports puzzle app to a JSON file.

A puzzle is one return of serve: player 2 hits it from behind the baseline and
picks a target on player 1's half. The answer comes from the model of the
`racket_sports_01_shot_probability` notebook: the `P(winner)` map of
`compute_winner_heatmap()`, and its best region from `find_best_region()`. Player
1 can play the ball until its second bounce. The scenarios are a fixed list, so
the same code gives the same file.

# Usage Example

- Write `puzzles.json` next to this script, where the page reads it:
> export_puzzles.py

- Write the puzzles to another file:
> export_puzzles.py --output /tmp/puzzles.json

Import as:

import research.Optimal_strategy_for_racket_sports.app.export_puzzles as rosfrsaexpu
"""

import argparse
import dataclasses
import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hparser as hparser
import helpers.hprint as hprint
import numpy as np
import pandas as pd
from tqdm import tqdm

import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_01_shot_probability_utils as rosfrsnrs0spu
from research.Optimal_strategy_for_racket_sports import racket_params

_LOG = logging.getLogger(__name__)


# #############################################################################
# Scenarios
# #############################################################################


@dataclasses.dataclass(frozen=True)
class Scenario:
    """
    The settings of one puzzle, in the court frame of the notebooks: meters
    from the center of the net, player 1 at `y < 0`, player 2 at `y > 0`.
    """

    # "deuce" or "ad", the side player 1 served from.
    serve_side: str
    # Where the serve landed. Player 2 hits the return farther back, on the line of
    # the serve: `_get_player2_xy()`.
    serve_xy: Tuple[float, float]
    # Where player 1 waits, on the baseline; `None` is its center.
    player1_xy: Optional[Tuple[float, float]]
    # Spread `(std_x2, std_y2)` of the return, in meters.
    std_xy: Tuple[float, float]
    # Speed of the return, in m/s.
    ball_speed_mps: float
    # Running speed of player 1, in m/s.
    player1_speed_mps: float


# Aim points of the best region closer to the net than this are not used: the
# model has no net and no trajectory, so it overrates a shot just over the net.
MIN_NET_DISTANCE_M = 3.0

# The puzzles of each sport. The export sorts them from easy to hard; they are
# already in that order here, so the list reads as in the app.
# - Player 1 waits on the baseline: at its center, or 1.5 m to either side, an
#   extension beyond #624
# - Picked from a sweep of 1,296 settings in tennis and 972 in pickleball. A setting
#   could be a puzzle if:
#   - Its best region is at least `MIN_NET_DISTANCE_M` from the net, and at most 15%
#     of the cells
#   - The best `P(winner)` is between 0.15 and 0.97
# - Among the 162 and 177 settings left, the picks differ in the serve, the speeds,
#   the position of player 1, and the best target
#   - Pickleball has fewer puzzles, since any other setting with a best `P(winner)`
#     of 0.4 or more is too similar to one of these
# - The middle of the half is never a right guess, so "the middle" is not a safe one
SCENARIOS: Dict[str, List[Scenario]] = {
    "Tennis": [
        Scenario("deuce", (-2.1, 3.2), (-1.5, -11.885), (0.8, 1.6), 18.0, 3.0),
        Scenario("deuce", (-0.3, 6.1), (-1.5, -11.885), (0.8, 1.6), 25.0, 3.0),
        Scenario("ad", (3.8, 1.3), None, (0.8, 1.6), 32.0, 4.5),
        Scenario("deuce", (-3.8, 6.1), None, (0.8, 1.6), 25.0, 3.0),
        Scenario("ad", (3.8, 3.2), (1.5, -11.885), (0.8, 1.6), 18.0, 3.0),
        Scenario("ad", (0.3, 3.2), (-1.5, -11.885), (0.5, 1.0), 25.0, 4.5),
        Scenario("deuce", (-0.3, 6.1), (1.5, -11.885), (0.8, 1.6), 32.0, 4.5),
        Scenario("deuce", (-0.3, 6.1), (1.5, -11.885), (0.8, 1.6), 25.0, 3.0),
        Scenario("ad", (2.1, 6.1), None, (0.8, 1.6), 25.0, 3.0),
        Scenario("ad", (0.3, 1.3), (1.5, -11.885), (0.8, 1.6), 12.0, 1.5),
        Scenario("deuce", (-0.3, 3.2), (1.5, -11.885), (0.8, 1.6), 18.0, 1.5),
        Scenario("deuce", (-3.8, 1.3), None, (0.8, 1.6), 12.0, 1.5),
        Scenario("deuce", (-0.3, 1.3), None, (0.8, 1.6), 32.0, 3.0),
        Scenario("deuce", (-2.1, 6.1), (1.5, -11.885), (0.8, 1.6), 32.0, 3.0),
        Scenario("deuce", (-3.8, 6.1), (1.5, -11.885), (0.8, 1.6), 32.0, 3.0),
        Scenario("ad", (2.1, 3.2), (-1.5, -11.885), (0.8, 1.6), 25.0, 4.5),
        Scenario("ad", (2.1, 3.2), (-1.5, -11.885), (0.8, 1.6), 25.0, 1.5),
        Scenario("ad", (2.1, 6.1), (-1.5, -11.885), (0.5, 1.0), 18.0, 3.0),
        Scenario("ad", (0.3, 1.3), None, (0.8, 1.6), 25.0, 1.5),
        Scenario("ad", (2.1, 3.2), (-1.5, -11.885), (0.5, 1.0), 32.0, 4.5),
    ],
    "Pickleball": [
        Scenario("deuce", (-2.8, 6.4), (-1.5, -6.705), (0.8, 1.6), 16.0, 3.0),
        Scenario("deuce", (-0.3, 3.0), (1.5, -6.705), (0.5, 1.0), 16.0, 3.0),
        Scenario("ad", (0.3, 4.4), (1.5, -6.705), (0.8, 1.6), 12.0, 1.5),
        Scenario("ad", (1.5, 6.4), (-1.5, -6.705), (0.5, 1.0), 16.0, 4.5),
        Scenario("deuce", (-1.5, 6.4), (1.5, -6.705), (0.8, 1.6), 16.0, 3.0),
        Scenario("deuce", (-1.5, 6.4), (-1.5, -6.705), (0.8, 1.6), 8.0, 1.5),
        Scenario("deuce", (-0.3, 6.4), (1.5, -6.705), (0.8, 1.6), 16.0, 1.5),
        Scenario("ad", (1.5, 4.4), (-1.5, -6.705), (0.8, 1.6), 12.0, 1.5),
        Scenario("ad", (1.5, 3.0), (-1.5, -6.705), (0.5, 1.0), 12.0, 3.0),
        Scenario("deuce", (-1.5, 3.0), None, (0.8, 1.6), 16.0, 1.5),
        Scenario("ad", (2.8, 3.0), (1.5, -6.705), (0.8, 1.6), 16.0, 1.5),
        Scenario("ad", (2.8, 3.0), (-1.5, -6.705), (0.5, 1.0), 16.0, 3.0),
        Scenario("ad", (2.8, 3.0), (-1.5, -6.705), (0.5, 1.0), 12.0, 1.5),
    ],
}

_SPORTS = {
    sport.name: sport
    for sport in (racket_params.TENNIS, racket_params.PICKLEBALL)
}
# The model in `racket_config.yaml` where player 1 can play the ball until its
# second bounce. It is chosen by name, so the default model and `RACKET_MODEL` do
# not change the puzzles.
_MODEL = "pong_second_bounce"
_N_SAMPLES = rosfrsnrs0spu.HEATMAP_N_SAMPLES
_SEED = 1
_REACTION_TIME_S = racket_params.DEFAULT_PLAYER.reaction_time_s


# #############################################################################
# Map of a scenario
# #############################################################################


def _get_player1_xy(sport_name: str, scenario: Scenario) -> Tuple[float, float]:
    """
    Get where player 1 waits, with the default position filled in.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: settings of the puzzle, with player 1 on the baseline
    :return: position in meters, e.g., `(0.0, -11.885)`
    """
    _LOG.debug(hprint.to_str("sport_name scenario"))
    court = _SPORTS[sport_name].court
    center_xy = rosfrsnrs0spu.get_player1_xy(court)
    player1_xy = scenario.player1_xy
    if player1_xy is None:
        player1_xy = center_xy
    x, y = player1_xy
    is_on_baseline = y == center_xy[1] and abs(x) <= court.width_m / 2
    hdbg.dassert(
        is_on_baseline, "Player 1 must wait on the baseline: %s", scenario
    )
    return player1_xy


def _get_player2_xy(sport_name: str, scenario: Scenario) -> Tuple[float, float]:
    """
    Get where player 2 hits the return: on the line of the serve, behind the
    baseline.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: settings of the puzzle
    :return: position in meters, e.g., `(-3.74, 12.9)`
    """
    _LOG.debug(hprint.to_str("sport_name scenario"))
    params = rosfrsnrs0spu.get_return_params(sport_name, model=_MODEL)
    player2_xy: Tuple[float, float] = rosfrsnrs0spu.compute_contact_point(
        scenario.serve_xy,
        scenario.serve_side,
        params.contact_y_m,
        _SPORTS[sport_name].court,
    )
    return player2_xy


def compute_scenario_map(sport_name: str, scenario: Scenario) -> pd.DataFrame:
    """
    Compute the `P(winner)` map of a scenario with the notebook utils.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: settings of the puzzle, with a legal serve and player 1 on
        the baseline
    :return: the map of `compute_winner_heatmap()`, one row per target
    """
    _LOG.debug(hprint.to_str("sport_name scenario"))
    court = _SPORTS[sport_name].court
    x1, y1 = scenario.serve_xy
    _, fault = rosfrsnrs0spu.check_serve(scenario.serve_side, x1, y1, court)
    hdbg.dassert_eq(fault, "", "The serve must be legal: %s", scenario)
    params = rosfrsnrs0spu.get_return_params(sport_name, model=_MODEL)
    n_x, n_y = rosfrsnrs0spu.HEATMAP_GRID_SIZE[sport_name]
    heatmap = rosfrsnrs0spu.compute_winner_heatmap(
        _get_player2_xy(sport_name, scenario),
        scenario.std_xy,
        scenario.ball_speed_mps,
        _REACTION_TIME_S,
        scenario.player1_speed_mps,
        court,
        n_x,
        n_y,
        _N_SAMPLES,
        _SEED,
        t_b_s=params.t_b_s,
        bounce_speed_ratio=params.bounce_speed_ratio,
        player1_xy=_get_player1_xy(sport_name, scenario),
    )
    return heatmap


# #############################################################################
# Difficulty
# #############################################################################


# A puzzle is easy if the gap of `compute_side_gap()` is at least the first value,
# medium if it is at least the second one, and hard otherwise. Both are our choice.
MIN_EASY_GAP = 0.40
MIN_MEDIUM_GAP = 0.15


def compute_side_gap(heatmap: pd.DataFrame) -> float:
    """
    Compute what player 2 loses, at least, with a target on the wrong side.

    It is the highest `P(winner)` of the map, minus the highest one on the other
    side of the center line. A target on the center line is on neither side.

    :param heatmap: the output of `compute_scenario_map()`
    :return: gap between 0 and 1, e.g., 0.692
    """
    p_winner = heatmap["p_winner"].to_numpy()
    # Rounding takes a cell in the middle of the grid to exactly 0.
    sides = np.sign(heatmap["x_m"].to_numpy().round(6))
    best_side = sides[np.argmax(p_winner)]
    hdbg.dassert_ne(best_side, 0, "The best target is on the center line")
    gap = float(p_winner.max() - p_winner[sides == -best_side].max())
    _LOG.debug("return=%s", gap)
    return gap


def get_difficulty(side_gap: float) -> str:
    """
    Get the difficulty of a puzzle: the less the wrong side costs, the harder.

    :param side_gap: the output of `compute_side_gap()`
    :return: "easy", "medium", or "hard"
    """
    _LOG.debug(hprint.to_str("side_gap"))
    if side_gap >= MIN_EASY_GAP:
        difficulty = "easy"
    elif side_gap >= MIN_MEDIUM_GAP:
        difficulty = "medium"
    else:
        difficulty = "hard"
    return difficulty


# #############################################################################
# One puzzle
# #############################################################################


def _round_map(values: pd.Series) -> List[float]:
    """
    Round the probabilities of a map to 3 decimals, to keep the JSON small.

    :param values: one probability per cell, in the order of `cell_id`
    :return: e.g., `[0.0, 0.123, 1.0]`
    """
    rounded = [round(float(value), 3) for value in values]
    return rounded


def build_puzzle(
    sport_name: str, scenario: Scenario, heatmap: pd.DataFrame, puzzle_id: str
) -> Dict[str, Any]:
    """
    Build the JSON entry of one puzzle.

    The settings that hold for a whole rally are in the puzzle, and what changes
    with each shot is in `turns`. A puzzle has 1 turn for now; the multi-turn
    puzzles of #1232 add more entries to the same list.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: settings of the puzzle
    :param heatmap: the output of `compute_scenario_map()` for this scenario
    :param puzzle_id: unique name of the puzzle, e.g., "tennis_01"
    :return: the entry; its format is in `app/README.md`
    """
    _LOG.debug(hprint.to_str("sport_name scenario puzzle_id"))
    # The page finds a cell by its position in the lists.
    hdbg.dassert_eq(
        heatmap["cell_id"].tolist(),
        list(range(len(heatmap))),
        "The cells must be in the order of cell_id",
    )
    # The region uses the exact map, before any rounding.
    in_region = rosfrsnrs0spu.find_best_region(heatmap)
    net_distance_m = float(-heatmap["y_m"][in_region].max())
    hdbg.dassert_lte(
        MIN_NET_DISTANCE_M,
        net_distance_m,
        "The best region of %s is too close to the net",
        puzzle_id,
    )
    # The star of the notebooks: the cell in the middle of the region.
    middle = rosfrsnrs0spu.find_best_target(heatmap)
    is_middle = (heatmap["x_m"] == middle["x_m"]) & (
        heatmap["y_m"] == middle["y_m"]
    )
    turn = {
        # Player 2 hits the return, after the serve bounced.
        "hitter": "player2",
        "player1_xy": list(_get_player1_xy(sport_name, scenario)),
        "player2_xy": list(_get_player2_xy(sport_name, scenario)),
        "p_winner": _round_map(heatmap["p_winner"]),
        "p_in": _round_map(heatmap["p_in"]),
        "best_cell": int(np.argmax(heatmap["p_winner"])),
        "best_region": np.flatnonzero(in_region).tolist(),
        "region_middle_cell": int(np.flatnonzero(is_middle)[0]),
    }
    puzzle = {
        "id": puzzle_id,
        "sport": sport_name,
        "difficulty": get_difficulty(compute_side_gap(heatmap)),
        "serve_side": scenario.serve_side,
        "serve_xy": list(scenario.serve_xy),
        "std_xy": list(scenario.std_xy),
        "ball_speed_mps": scenario.ball_speed_mps,
        "player1_speed_mps": scenario.player1_speed_mps,
        "turns": [turn],
    }
    return puzzle


# #############################################################################
# Export
# #############################################################################


def _build_sport_entry(sport_name: str) -> Dict[str, Any]:
    """
    Build the JSON entry of a sport: the court lines and the grid of the maps.

    :param sport_name: "Tennis" or "Pickleball"
    :return: e.g., `{"court": {"length_m": 23.77, ...}, "grid": {"n_x": 10,
        "n_y": 15}}`
    """
    _LOG.debug(hprint.to_str("sport_name"))
    court = _SPORTS[sport_name].court
    n_x, n_y = rosfrsnrs0spu.HEATMAP_GRID_SIZE[sport_name]
    entry = {
        "court": {
            "length_m": court.length_m,
            "width_m": court.width_m,
            "service_line_m": court.service_line_m,
            "non_volley_zone_m": court.non_volley_zone_m,
        },
        "grid": {"n_x": n_x, "n_y": n_y},
    }
    return entry


def _build_model_entry(sport_names: Iterable[str]) -> Dict[str, Any]:
    """
    Build the JSON entry of the model: what is the same for every puzzle.

    :param sport_names: the sports of the puzzles, e.g., `["Tennis"]`
    :return: e.g., `{"name": "pong_second_bounce", ..., "bounce": {"Tennis":
        {"t_b_s": 0.79, "bounce_speed_ratio": 0.6}}}`
    """
    bounce = {}
    for sport_name in sport_names:
        params = rosfrsnrs0spu.get_return_params(sport_name, model=_MODEL)
        bounce[sport_name] = {
            "t_b_s": params.t_b_s,
            "bounce_speed_ratio": params.bounce_speed_ratio,
        }
    entry = {
        "name": _MODEL,
        "n_samples": _N_SAMPLES,
        "seed": _SEED,
        "reaction_time_s": _REACTION_TIME_S,
        "bounce": bounce,
    }
    return entry


def _build_sport_puzzles(
    sport_name: str, scenarios: List[Scenario]
) -> List[Dict[str, Any]]:
    """
    Build the JSON entries of the puzzles of a sport, from easy to hard.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenarios: settings of the puzzles, in any order
    :return: the entries, from the largest gap of `compute_side_gap()` to the
        smallest, numbered from 1 in that order
    """
    _LOG.debug(hprint.to_str("sport_name"))
    maps = [
        (compute_scenario_map(sport_name, scenario), scenario)
        for scenario in tqdm(scenarios, desc=sport_name)
    ]
    maps.sort(key=lambda item: compute_side_gap(item[0]), reverse=True)
    puzzles = [
        build_puzzle(
            sport_name, scenario, heatmap, f"{sport_name.lower()}_{i:02d}"
        )
        for i, (heatmap, scenario) in enumerate(maps, start=1)
    ]
    return puzzles


def build_puzzles(scenarios: Dict[str, List[Scenario]]) -> Dict[str, Any]:
    """
    Build the content of the JSON file.

    :param scenarios: the scenarios of each sport, e.g., `SCENARIOS`
    :return: the model settings, the rules, the sports, and the puzzles; the
        format is in `app/README.md`
    """
    puzzles: List[Dict[str, Any]] = []
    for sport_name, sport_scenarios in scenarios.items():
        puzzles += _build_sport_puzzles(sport_name, sport_scenarios)
    data = {
        "model": _build_model_entry(scenarios),
        "best_region_rule": (
            "A cell is in the best region if its P(winner) is within 2 standard"
            " errors of the best cell, the one with the highest P(winner):"
            " p_best - p <= 2 * sqrt(se_best^2 + se^2), where se ="
            " sqrt(p * (1 - p) / n_samples) comes from the same samples as p."
            " This is the rule of the paper. A guess is right if its cell is in"
            " the best region."
        ),
        "difficulty_rule": (
            "The gap of a puzzle is the highest P(winner) minus the highest one on"
            " the other side of the center line. A puzzle is easy if its gap is at"
            f" least {MIN_EASY_GAP:.2f}, medium if it is at least"
            f" {MIN_MEDIUM_GAP:.2f}, and hard otherwise. The puzzles of a sport go"
            " from the largest gap to the smallest."
        ),
        "sports": {name: _build_sport_entry(name) for name in scenarios},
        "puzzles": puzzles,
    }
    return data


def puzzles_to_str(data: Dict[str, Any]) -> str:
    """
    Convert the puzzles to JSON text with one line per puzzle.

    One line per puzzle keeps the file small, while a Git diff still shows which
    puzzles changed.

    :param data: the output of `build_puzzles()`
    :return: the text of the JSON file
    """
    lines = ["{"]
    for name, value in data.items():
        if name != "puzzles":
            lines.append(f'"{name}": {json.dumps(value)},')
    lines.append('"puzzles": [')
    puzzles = [json.dumps(p, separators=(",", ":")) for p in data["puzzles"]]
    lines.append(",\n".join(puzzles))
    lines.append("]")
    lines.append("}")
    txt = "\n".join(lines) + "\n"
    return txt


# #############################################################################
# CLI
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    parser.add_argument(
        "-o",
        "--output",
        action="store",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "puzzles.json"
        ),
        help="JSON file to write",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    data = build_puzzles(SCENARIOS)
    txt = puzzles_to_str(data)
    hio.to_file(args.output, txt)
    _LOG.info(
        "Wrote %d puzzles, %.1f KB, to '%s'",
        len(data["puzzles"]),
        len(txt) / 1024,
        args.output,
    )


if __name__ == "__main__":
    _main(_parse())
