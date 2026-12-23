"""
Tests for export_puzzles module.

Import as:

import research.Optimal_strategy_for_racket_sports.test.test_export_puzzles as rosfrstexpu
"""

import json
import logging
import os
from typing import Any, Dict, List

import helpers.hio as hio
import helpers.hunit_test as hunitest
import numpy as np

from research.Optimal_strategy_for_racket_sports import racket_params
from research.Optimal_strategy_for_racket_sports.app import export_puzzles
from research.Optimal_strategy_for_racket_sports.notebooks import (
    racket_sports_01_shot_probability_utils,
)

_LOG = logging.getLogger(__name__)


def _load_puzzles_json() -> Dict[str, Any]:
    """
    Load the `puzzles.json` that is checked in for the page.

    :return: the content of the file
    """
    file_name = os.path.join(
        os.path.dirname(export_puzzles.__file__), "puzzles.json"
    )
    data: Dict[str, Any] = json.loads(hio.from_file(file_name))
    return data


# #############################################################################
# Test_build_puzzle
# #############################################################################


class Test_build_puzzle(hunitest.TestCase):
    """
    Test `export_puzzles.build_puzzle()`.
    """

    def helper(
        self,
        sport: racket_params.SportParams,
        scenario: export_puzzles.Scenario,
        expected_player1_xy: List[float],
    ) -> None:
        """
        Check a puzzle against the notebook utils called directly.

        :param sport: sport of the puzzle
        :param scenario: settings of the puzzle
        :param expected_player1_xy: where player 1 waits
        """
        # Prepare inputs.
        utils = racket_sports_01_shot_probability_utils
        n_x, n_y = utils.HEATMAP_GRID_SIZE[sport.name]
        n_samples = 5000
        # Prepare outputs.
        heatmap = utils.compute_winner_heatmap(
            scenario.player2_xy,
            scenario.std_xy,
            scenario.ball_speed_mps,
            0.2,
            scenario.player1_speed_mps,
            sport.court,
            n_x,
            n_y,
            n_samples,
            1,
            player1_xy=(expected_player1_xy[0], expected_player1_xy[1]),
        )
        p = heatmap["p_winner"].to_numpy()
        best_cell = int(np.argmax(p))
        # The rule in the JSON file and in the README, written out: within 2
        # standard errors of the best cell, from the same samples.
        se = np.sqrt(p * (1 - p) / n_samples)
        in_region = p[best_cell] - p <= 2 * np.sqrt(se[best_cell] ** 2 + se**2)
        star = utils.find_best_target(heatmap)
        expected = {
            "id": "puzzle_01",
            "sport": sport.name,
            "serve_side": scenario.serve_side,
            "std_xy": list(scenario.std_xy),
            "ball_speed_mps": scenario.ball_speed_mps,
            "player1_speed_mps": scenario.player1_speed_mps,
            "turns": [
                {
                    "hitter": "player2",
                    "player1_xy": expected_player1_xy,
                    "player2_xy": list(scenario.player2_xy),
                    "p_winner": [round(value, 3) for value in p.tolist()],
                    "p_in": [
                        round(value, 3) for value in heatmap["p_in"].tolist()
                    ],
                    "best_cell": best_cell,
                    "best_region": np.flatnonzero(in_region).tolist(),
                }
            ],
        }
        # Run test.
        actual = export_puzzles.build_puzzle(sport.name, scenario, "puzzle_01")
        # Check outputs.
        middle_cell = actual["turns"][0].pop("region_middle_cell")
        self.assertEqual(actual, expected)
        middle = heatmap.iloc[middle_cell]
        self.assertEqual(
            (middle["x_m"], middle["y_m"]), (star["x_m"], star["y_m"])
        )

    def test1(self) -> None:
        """
        Test a tennis puzzle with player 1 at the center of the baseline.
        """
        # Prepare inputs.
        sport = racket_params.TENNIS
        scenario = export_puzzles.Scenario(
            "deuce", (-3.8, 1.3), None, (0.8, 1.6), 8.0, 6.0
        )
        # Prepare outputs.
        expected_player1_xy = [0.0, -11.885]
        # Run test and check outputs.
        self.helper(sport, scenario, expected_player1_xy)

    def test2(self) -> None:
        """
        Test a pickleball puzzle with player 1 at the kitchen line.
        """
        # Prepare inputs.
        sport = racket_params.PICKLEBALL
        scenario = export_puzzles.Scenario(
            "ad", (2.8, 4.4), (0.0, -2.3), (0.3, 0.6), 6.0, 1.5
        )
        # Prepare outputs.
        expected_player1_xy = [0.0, -2.3]
        # Run test and check outputs.
        self.helper(sport, scenario, expected_player1_xy)

    def test3(self) -> None:
        """
        Test that a best region too close to the net and a serve that is a
        fault raise a clear error.
        """
        # Prepare inputs.
        sport_name = "Tennis"
        bad_inputs = [
            # A slow ball and a fast player 1: the best shot is a drop shot.
            ("deuce", (-3.8, 6.1), "too close to the net"),
            ("ad", (-3.8, 6.1), "The serve must be legal"),
        ]
        # Run test and check outputs.
        for serve_side, player2_xy, expected in bad_inputs:
            with self.subTest(expected=expected):
                scenario = export_puzzles.Scenario(
                    serve_side, player2_xy, None, (0.5, 1.0), 5.0, 6.0
                )
                with self.assertRaises(AssertionError) as cm:
                    export_puzzles.build_puzzle(sport_name, scenario, "bad_01")
                self.assertIn(expected, str(cm.exception))


# #############################################################################
# Test_build_puzzles
# #############################################################################


class Test_build_puzzles(hunitest.TestCase):
    """
    Test `export_puzzles.build_puzzles()` and the `puzzles.json` checked in.
    """

    def test1(self) -> None:
        """
        Test that `puzzles.json` is up to date, on the first puzzle of each
        sport and on everything that is not a puzzle.
        """
        # Prepare inputs.
        scenarios = {
            name: scenarios[:1]
            for name, scenarios in export_puzzles.SCENARIOS.items()
        }
        # Prepare outputs.
        expected = _load_puzzles_json()
        first_ids = ["tennis_01", "pickleball_01"]
        expected["puzzles"] = [
            puzzle for puzzle in expected["puzzles"] if puzzle["id"] in first_ids
        ]
        # Run test.
        actual = export_puzzles.build_puzzles(scenarios)
        # Check outputs.
        self.assertEqual(actual, expected)

    def test2(self) -> None:
        """
        Test that every puzzle of `puzzles.json` has the settings of its
        scenario, one turn, and a best region away from the net.
        """
        # Prepare inputs.
        data = _load_puzzles_json()
        specs = [
            (f"{sport_name.lower()}_{i:02d}", sport_name, scenario)
            for sport_name, scenarios in export_puzzles.SCENARIOS.items()
            for i, scenario in enumerate(scenarios, start=1)
        ]
        # Run test and check outputs.
        self.assertEqual(
            [puzzle["id"] for puzzle in data["puzzles"]],
            [puzzle_id for puzzle_id, _, _ in specs],
        )
        for puzzle, (puzzle_id, sport_name, scenario) in zip(
            data["puzzles"], specs
        ):
            with self.subTest(puzzle_id=puzzle_id):
                self.assertEqual(puzzle["sport"], sport_name)
                self.assertEqual(puzzle["serve_side"], scenario.serve_side)
                self.assertEqual(puzzle["std_xy"], list(scenario.std_xy))
                self.assertEqual(len(puzzle["turns"]), 1)
                turn = puzzle["turns"][0]
                self.assertEqual(turn["player2_xy"], list(scenario.player2_xy))
                # One value per cell of the grid.
                sport = data["sports"][sport_name]
                n_x, n_y = sport["grid"]["n_x"], sport["grid"]["n_y"]
                self.assertEqual(len(turn["p_winner"]), n_x * n_y)
                self.assertEqual(len(turn["p_in"]), n_x * n_y)
                # The region holds the best cell and is small enough to be a
                # puzzle.
                region = turn["best_region"]
                self.assertIn(turn["best_cell"], region)
                self.assertIn(turn["region_middle_cell"], region)
                self.assertLessEqual(len(region), n_x * n_y / 4)
                # Rows go from the baseline of player 1 to the net.
                row_m = sport["court"]["length_m"] / 2 / n_y
                net_distance_m = (n_y - max(region) // n_x - 0.5) * row_m
                self.assertGreaterEqual(net_distance_m, 3.0)


# #############################################################################
# Test_puzzles_to_str
# #############################################################################


class Test_puzzles_to_str(hunitest.TestCase):
    """
    Test `export_puzzles.puzzles_to_str()`.
    """

    def test1(self) -> None:
        """
        Test the layout: one line per puzzle, and valid JSON.
        """
        # Prepare inputs.
        data = {
            "model": {"seed": 1},
            "puzzles": [{"id": "a", "turns": [1, 2]}, {"id": "b", "turns": []}],
        }
        # Prepare outputs.
        expected = """
        {
        "model": {"seed": 1},
        "puzzles": [
        {"id":"a","turns":[1,2]},
        {"id":"b","turns":[]}
        ]
        }
        """
        # Run test.
        actual = export_puzzles.puzzles_to_str(data)
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)
        self.assertEqual(json.loads(actual), data)
