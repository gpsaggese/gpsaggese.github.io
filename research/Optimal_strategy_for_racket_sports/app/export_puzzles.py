#!/usr/bin/env python

"""
Export the puzzles of the racket sports puzzle app to a JSON file.

A puzzle is one return of serve: player 2 has the ball and picks a target on
player 1's half. The answer comes from the model of the
`racket_sports_01_shot_probability` notebook: the `P(winner)` map of
`compute_winner_heatmap()`, and its best region from `find_best_region()`. The
scenarios are a fixed list, so the same code gives the same file.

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
from typing import Any, Dict, List, Optional, Tuple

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
    # Where the serve landed: player 2 hits from there, with the ball.
    player2_xy: Tuple[float, float]
    # Where player 1 waits; `None` is the center of the baseline.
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

# The puzzles of each sport, in the order of the app.
# - Half are deuce and half are ad; in half of them player 1 waits off the
#   center of the baseline, an extension beyond #624
# - Picked from a sweep of the settings so that the best region is small, at
#   least `MIN_NET_DISTANCE_M` from the net, and in different parts of the court
# - The middle of the half is in the best region in 4 of the 20 tennis puzzles
#   and in 7 of the 20 pickleball ones, so "the middle" is not a safe guess
SCENARIOS: Dict[str, List[Scenario]] = {
    "Tennis": [
        Scenario("deuce", (-3.8, 6.1), None, (0.5, 1.0), 12.0, 4.5),
        Scenario("deuce", (-3.8, 6.1), (-2.0, -5.0), (0.8, 1.6), 8.0, 1.5),
        Scenario("ad", (0.3, 6.1), None, (0.5, 1.0), 25.0, 6.0),
        Scenario("ad", (3.8, 6.1), (-2.5, -11.885), (0.8, 1.6), 12.0, 6.0),
        Scenario("deuce", (-3.8, 1.3), None, (0.8, 1.6), 8.0, 6.0),
        Scenario("deuce", (-3.8, 6.1), (0.0, -5.0), (0.5, 1.0), 25.0, 6.0),
        Scenario("ad", (0.3, 6.1), None, (0.5, 1.0), 8.0, 3.0),
        Scenario("ad", (0.3, 3.2), (2.0, -5.0), (0.5, 1.0), 25.0, 6.0),
        Scenario("deuce", (-3.8, 6.1), None, (0.8, 1.6), 18.0, 6.0),
        Scenario("ad", (0.3, 6.1), (2.0, -8.5), (0.8, 1.6), 18.0, 6.0),
        Scenario("ad", (3.8, 3.2), None, (0.8, 1.6), 8.0, 3.0),
        Scenario("deuce", (-0.3, 3.2), (0.0, -5.0), (0.5, 1.0), 25.0, 4.5),
        Scenario("deuce", (-3.8, 1.3), None, (0.8, 1.6), 25.0, 1.5),
        Scenario("ad", (3.8, 1.3), (-2.0, -5.0), (0.8, 1.6), 18.0, 6.0),
        Scenario("deuce", (-0.3, 1.3), None, (0.5, 1.0), 8.0, 6.0),
        Scenario("deuce", (-3.8, 6.1), (0.0, -5.0), (0.5, 1.0), 8.0, 1.5),
        Scenario("ad", (0.3, 6.1), None, (0.8, 1.6), 12.0, 4.5),
        Scenario("deuce", (-3.8, 1.3), (-2.5, -11.885), (0.8, 1.6), 25.0, 6.0),
        Scenario("ad", (0.3, 1.3), None, (0.8, 1.6), 12.0, 6.0),
        Scenario("ad", (0.3, 6.1), (0.0, -8.5), (0.8, 1.6), 25.0, 3.0),
    ],
    "Pickleball": [
        Scenario("deuce", (-1.5, 3.0), None, (0.5, 1.0), 8.0, 1.5),
        Scenario("ad", (0.3, 6.4), (0.0, -2.3), (0.2, 0.4), 16.0, 6.0),
        Scenario("deuce", (-2.8, 3.0), None, (0.8, 1.6), 16.0, 1.5),
        Scenario("deuce", (-0.3, 6.4), (1.8, -6.705), (0.8, 1.6), 8.0, 1.5),
        Scenario("ad", (1.5, 4.4), None, (0.8, 1.6), 16.0, 3.0),
        Scenario("ad", (2.8, 4.4), (0.0, -2.3), (0.3, 0.6), 6.0, 1.5),
        Scenario("deuce", (-0.3, 3.0), None, (0.8, 1.6), 16.0, 4.5),
        Scenario("deuce", (-2.8, 3.0), (-1.5, -2.3), (0.8, 1.6), 16.0, 3.0),
        Scenario("ad", (2.8, 3.0), None, (0.8, 1.6), 8.0, 1.5),
        Scenario("ad", (0.3, 6.4), (0.0, -2.3), (0.5, 1.0), 8.0, 1.5),
        Scenario("deuce", (-2.8, 4.4), None, (0.5, 1.0), 16.0, 3.0),
        Scenario("deuce", (-0.3, 4.4), (-1.8, -6.705), (0.5, 1.0), 6.0, 1.5),
        Scenario("ad", (0.3, 3.0), None, (0.8, 1.6), 16.0, 1.5),
        Scenario("ad", (1.5, 6.4), (1.8, -6.705), (0.8, 1.6), 12.0, 3.0),
        Scenario("deuce", (-1.5, 3.0), None, (0.8, 1.6), 12.0, 3.0),
        Scenario("deuce", (-0.3, 3.0), (1.5, -2.3), (0.8, 1.6), 6.0, 1.5),
        Scenario("ad", (0.3, 6.4), None, (0.8, 1.6), 12.0, 1.5),
        Scenario("deuce", (-2.8, 3.0), (1.8, -6.705), (0.5, 1.0), 12.0, 4.5),
        Scenario("ad", (0.3, 3.0), None, (0.5, 1.0), 8.0, 1.5),
        Scenario("ad", (0.3, 6.4), (-1.5, -2.3), (0.8, 1.6), 16.0, 6.0),
    ],
}

_SPORTS = {
    sport.name: sport
    for sport in (racket_params.TENNIS, racket_params.PICKLEBALL)
}
_N_SAMPLES = rosfrsnrs0spu.HEATMAP_N_SAMPLES
_SEED = 1
_REACTION_TIME_S = racket_params.DEFAULT_PLAYER.reaction_time_s


# #############################################################################
# One puzzle
# #############################################################################


def _get_player1_xy(sport_name: str, scenario: Scenario) -> Tuple[float, float]:
    """
    Get where player 1 waits, with the default position filled in.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: settings of the puzzle
    :return: position in meters, e.g., `(0.0, -11.885)`
    """
    _LOG.debug(hprint.to_str("sport_name scenario"))
    player1_xy = scenario.player1_xy
    if player1_xy is None:
        court = _SPORTS[sport_name].court
        player1_xy = rosfrsnrs0spu.get_player1_xy(court)
    return player1_xy


def compute_scenario_map(sport_name: str, scenario: Scenario) -> pd.DataFrame:
    """
    Compute the `P(winner)` map of a scenario with the notebook utils.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: settings of the puzzle, with a legal serve
    :return: the map of `compute_winner_heatmap()`, one row per target
    """
    _LOG.debug(hprint.to_str("sport_name scenario"))
    court = _SPORTS[sport_name].court
    x1, y1 = scenario.player2_xy
    _, fault = rosfrsnrs0spu.check_serve(scenario.serve_side, x1, y1, court)
    hdbg.dassert_eq(fault, "", "The serve must be legal: %s", scenario)
    n_x, n_y = rosfrsnrs0spu.HEATMAP_GRID_SIZE[sport_name]
    heatmap = rosfrsnrs0spu.compute_winner_heatmap(
        scenario.player2_xy,
        scenario.std_xy,
        scenario.ball_speed_mps,
        _REACTION_TIME_S,
        scenario.player1_speed_mps,
        court,
        n_x,
        n_y,
        _N_SAMPLES,
        _SEED,
        player1_xy=_get_player1_xy(sport_name, scenario),
    )
    return heatmap


def _round_map(values: pd.Series) -> List[float]:
    """
    Round the probabilities of a map to 3 decimals, to keep the JSON small.

    :param values: one probability per cell, in the order of `cell_id`
    :return: e.g., `[0.0, 0.123, 1.0]`
    """
    rounded = [round(float(value), 3) for value in values]
    return rounded


def build_puzzle(
    sport_name: str, scenario: Scenario, puzzle_id: str
) -> Dict[str, Any]:
    """
    Build the JSON entry of one puzzle.

    The settings that hold for a whole rally are in the puzzle, and what changes
    with each shot is in `turns`. A puzzle has 1 turn for now; the multi-turn
    puzzles of #1232 add more entries to the same list.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: settings of the puzzle
    :param puzzle_id: unique name of the puzzle, e.g., "tennis_01"
    :return: the entry; its format is in `app/README.md`
    """
    _LOG.debug(hprint.to_str("sport_name scenario puzzle_id"))
    heatmap = compute_scenario_map(sport_name, scenario)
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
        # Player 2 hits the return, from where the serve landed.
        "hitter": "player2",
        "player1_xy": list(_get_player1_xy(sport_name, scenario)),
        "player2_xy": list(scenario.player2_xy),
        "p_winner": _round_map(heatmap["p_winner"]),
        "p_in": _round_map(heatmap["p_in"]),
        "best_cell": int(np.argmax(heatmap["p_winner"])),
        "best_region": np.flatnonzero(in_region).tolist(),
        "region_middle_cell": int(np.flatnonzero(is_middle)[0]),
    }
    puzzle = {
        "id": puzzle_id,
        "sport": sport_name,
        "serve_side": scenario.serve_side,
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


def build_puzzles(scenarios: Dict[str, List[Scenario]]) -> Dict[str, Any]:
    """
    Build the content of the JSON file.

    :param scenarios: the scenarios of each sport, e.g., `SCENARIOS`
    :return: the model settings, the best region rule, the sports, and the
        puzzles; the format is in `app/README.md`
    """
    specs = [
        (sport_name, scenario, f"{sport_name.lower()}_{i:02d}")
        for sport_name in scenarios
        for i, scenario in enumerate(scenarios[sport_name], start=1)
    ]
    data = {
        "model": {
            "n_samples": _N_SAMPLES,
            "seed": _SEED,
            "reaction_time_s": _REACTION_TIME_S,
        },
        "best_region_rule": (
            "A cell is in the best region if its P(winner) is within 2 standard"
            " errors of the best cell, the one with the highest P(winner):"
            " p_best - p <= 2 * sqrt(se_best^2 + se^2), where se ="
            " sqrt(p * (1 - p) / n_samples) comes from the same samples as p."
            " This is the rule of the paper. A guess is right if its cell is in"
            " the best region."
        ),
        "sports": {name: _build_sport_entry(name) for name in scenarios},
        "puzzles": [build_puzzle(*spec) for spec in tqdm(specs, desc="Puzzles")],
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
