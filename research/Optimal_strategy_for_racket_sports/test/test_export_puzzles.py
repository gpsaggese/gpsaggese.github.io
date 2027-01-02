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
import pandas as pd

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


def _compute_map(
    sport: racket_params.SportParams,
    scenario: export_puzzles.Scenario,
    *,
    t_b_s: float,
) -> pd.DataFrame:
    """
    Compute the map of a scenario with the notebook utils called directly.

    The values of the model are typed here, so a change of the model that the
    export uses does not change this map.

    :param sport: sport of the puzzle
    :param scenario: settings of the puzzle
    :param t_b_s: how long after the landing player 1 can still meet the ball;
        0 if the point ends at the first bounce
    :return: the map, one row per target
    """
    utils = racket_sports_01_shot_probability_utils
    contact_y_m = {"Tennis": 12.9, "Pickleball": 7.6}[sport.name]
    player2_xy = utils.compute_contact_point(
        scenario.serve_xy, scenario.serve_side, contact_y_m, sport.court
    )
    n_x, n_y = utils.HEATMAP_GRID_SIZE[sport.name]
    heatmap: pd.DataFrame = utils.compute_winner_heatmap(
        player2_xy,
        scenario.std_xy,
        scenario.ball_speed_mps,
        0.2,
        scenario.player1_speed_mps,
        sport.court,
        n_x,
        n_y,
        5000,
        1,
        t_b_s=t_b_s,
        bounce_speed_ratio=0.6,
        player1_xy=scenario.player1_xy,
    )
    return heatmap


# Time between the 2 bounces of the return, in seconds.
_T_B_S = {"Tennis": 0.7930315772835324, "Pickleball": 0.6590913957031362}


# #############################################################################
# Test_compute_scenario_map
# #############################################################################


class Test_compute_scenario_map(hunitest.TestCase):
    """
    Test `export_puzzles.compute_scenario_map()`.
    """

    def helper(
        self, sport: racket_params.SportParams, scenario: export_puzzles.Scenario
    ) -> None:
        """
        Check that player 1 can play the ball until its second bounce.

        :param sport: sport of the puzzle
        :param scenario: settings of the puzzle
        """
        # Prepare outputs.
        expected = _compute_map(sport, scenario, t_b_s=_T_B_S[sport.name])
        first_bounce = _compute_map(sport, scenario, t_b_s=0.0)
        # Run test.
        actual = export_puzzles.compute_scenario_map(sport.name, scenario)
        # Check outputs.
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        # With the same samples, more time only helps player 1. The gain is large
        # somewhere, so the map of the first bounce cannot pass for this one.
        loss = first_bounce["p_winner"] - actual["p_winner"]
        self.assertGreaterEqual(loss.min(), 0)
        self.assertGreater(loss.max(), 0.5)

    def test1(self) -> None:
        """
        Test the second bounce in tennis.
        """
        scenario = export_puzzles.Scenario(
            "deuce", (-2.1, 3.2), (-1.5, -11.885), (0.8, 1.6), 18.0, 3.0
        )
        self.helper(racket_params.TENNIS, scenario)

    def test2(self) -> None:
        """
        Test the second bounce in pickleball.
        """
        scenario = export_puzzles.Scenario(
            "ad", (2.8, 3.0), (-1.5, -6.705), (0.5, 1.0), 16.0, 3.0
        )
        self.helper(racket_params.PICKLEBALL, scenario)

    def test3(self) -> None:
        """
        Test that a serve that is a fault, and a player 1 who is not on the
        baseline, raise a clear error.
        """
        # Prepare inputs.
        serve_xy = (-2.1, 3.2)
        bad_inputs = [
            ("ad", None, "The serve must be legal"),
            # Inside the court, and past the sideline.
            ("deuce", (0.0, -5.0), "Player 1 must wait on the baseline"),
            ("deuce", (4.2, -11.885), "Player 1 must wait on the baseline"),
        ]
        # Run test and check outputs.
        for serve_side, player1_xy, expected in bad_inputs:
            with self.subTest(serve_side=serve_side, player1_xy=player1_xy):
                scenario = export_puzzles.Scenario(
                    serve_side, serve_xy, player1_xy, (0.8, 1.6), 18.0, 3.0
                )
                with self.assertRaises(AssertionError) as cm:
                    export_puzzles.compute_scenario_map("Tennis", scenario)
                self.assertIn(expected, str(cm.exception))


# #############################################################################
# Test_compute_side_gap
# #############################################################################


class Test_compute_side_gap(hunitest.TestCase):
    """
    Test `export_puzzles.compute_side_gap()`.
    """

    def helper(
        self, x_m: List[float], p_winner: List[float], expected: float
    ) -> None:
        """
        Check the gap of a map with one row of cells.

        :param x_m: position of each cell across the court
        :param p_winner: `P(winner)` of each cell
        :param expected: the gap
        """
        # Prepare inputs.
        heatmap = pd.DataFrame({"x_m": x_m, "p_winner": p_winner})
        # Run test.
        actual = export_puzzles.compute_side_gap(heatmap)
        # Check outputs.
        self.assertAlmostEqual(actual, expected)

    def test1(self) -> None:
        """
        Test the best target on each side.
        """
        x_m = [-3.0, -1.0, 1.0, 3.0]
        self.helper(x_m, [0.9, 0.8, 0.3, 0.2], 0.6)
        self.helper(x_m, [0.1, 0.8, 0.3, 0.9], 0.1)

    def test2(self) -> None:
        """
        Test that a cell on the center line is on neither side, also if its
        position is not exactly 0.
        """
        self.helper([-2.0, 1e-16, 2.0], [0.9, 0.8, 0.3], 0.6)
        with self.assertRaises(AssertionError) as cm:
            self.helper([-2.0, 1e-16, 2.0], [0.8, 0.9, 0.3], 0.1)
        self.assertIn("on the center line", str(cm.exception))


# #############################################################################
# Test_get_difficulty
# #############################################################################


class Test_get_difficulty(hunitest.TestCase):
    """
    Test `export_puzzles.get_difficulty()`.
    """

    def test1(self) -> None:
        """
        Test the gaps at the limits, which are the easiest of their kind, and
        next to them.
        """
        # Prepare inputs.
        gaps = [1.0, 0.4, 0.399, 0.15, 0.149, 0.0]
        # Prepare outputs.
        expected = ["easy", "easy", "medium", "medium", "hard", "hard"]
        # Run test.
        actual = [export_puzzles.get_difficulty(gap) for gap in gaps]
        # Check outputs.
        self.assertEqual(actual, expected)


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
        expected_player2_xy: List[float],
        expected_difficulty: str,
    ) -> None:
        """
        Check a puzzle against the notebook utils called directly.

        :param sport: sport of the puzzle
        :param scenario: settings of the puzzle
        :param expected_player1_xy: where player 1 waits
        :param expected_player2_xy: where player 2 hits the return, rounded to 2
            decimals
        :param expected_difficulty: "easy", "medium", or "hard"
        """
        # Prepare inputs.
        heatmap = _compute_map(sport, scenario, t_b_s=_T_B_S[sport.name])
        # Prepare outputs.
        utils = racket_sports_01_shot_probability_utils
        p = heatmap["p_winner"].to_numpy()
        best_cell = int(np.argmax(p))
        # The rule in the JSON file and in the README, written out: within 2
        # standard errors of the best cell, from the same samples.
        se = np.sqrt(p * (1 - p) / 5000)
        in_region = p[best_cell] - p <= 2 * np.sqrt(se[best_cell] ** 2 + se**2)
        star = utils.find_best_target(heatmap)
        expected = {
            "id": "puzzle_01",
            "sport": sport.name,
            "difficulty": expected_difficulty,
            "serve_side": scenario.serve_side,
            "serve_xy": list(scenario.serve_xy),
            "std_xy": list(scenario.std_xy),
            "ball_speed_mps": scenario.ball_speed_mps,
            "player1_speed_mps": scenario.player1_speed_mps,
            "turns": [
                {
                    "hitter": "player2",
                    "player1_xy": expected_player1_xy,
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
        actual = export_puzzles.build_puzzle(
            sport.name, scenario, heatmap, "puzzle_01"
        )
        # Check outputs.
        middle_cell = actual["turns"][0].pop("region_middle_cell")
        player2_xy = actual["turns"][0].pop("player2_xy")
        self.assertEqual(actual, expected)
        self.assertEqual(
            [round(value, 2) for value in player2_xy], expected_player2_xy
        )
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
            "ad", (3.8, 1.3), None, (0.8, 1.6), 32.0, 4.5
        )
        # Prepare outputs: player 2 is past the sideline, at 4.115 m.
        player1_xy = [0.0, -11.885]
        player2_xy = [7.5, 12.9]
        # Run test and check outputs.
        self.helper(sport, scenario, player1_xy, player2_xy, "easy")

    def test2(self) -> None:
        """
        Test a pickleball puzzle with player 1 off the center of the baseline.
        """
        # Prepare inputs.
        sport = racket_params.PICKLEBALL
        scenario = export_puzzles.Scenario(
            "deuce", (-1.5, 6.4), (1.5, -6.705), (0.8, 1.6), 16.0, 3.0
        )
        # Prepare outputs.
        player1_xy = [1.5, -6.705]
        player2_xy = [-1.68, 7.6]
        # Run test and check outputs.
        self.helper(sport, scenario, player1_xy, player2_xy, "easy")

    def test3(self) -> None:
        """
        Test that a best region too close to the net raises a clear error.
        """
        # Prepare inputs: a slow ball and a fast player 1, so the best shot is a
        # drop shot.
        scenario = export_puzzles.Scenario(
            "deuce", (-3.8, 6.1), None, (0.5, 1.0), 12.0, 4.5
        )
        heatmap = export_puzzles.compute_scenario_map("Tennis", scenario)
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            export_puzzles.build_puzzle("Tennis", scenario, heatmap, "bad_01")
        # Check outputs.
        self.assertIn("too close to the net", str(cm.exception))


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
        scenario, one turn, player 1 on the baseline, player 2 behind the other
        one, and a small best region away from the net.
        """
        # Prepare inputs.
        data = _load_puzzles_json()
        # Distance from the net where each player is.
        player_y_m = {"Tennis": (-11.885, 12.9), "Pickleball": (-6.705, 7.6)}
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
                self.assertEqual(puzzle["serve_xy"], list(scenario.serve_xy))
                self.assertEqual(puzzle["std_xy"], list(scenario.std_xy))
                self.assertEqual(len(puzzle["turns"]), 1)
                turn = puzzle["turns"][0]
                self.assertEqual(
                    (turn["player1_xy"][1], turn["player2_xy"][1]),
                    player_y_m[sport_name],
                )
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
                self.assertLessEqual(len(region), 0.15 * n_x * n_y)
                # Rows go from the baseline of player 1 to the net.
                row_m = sport["court"]["length_m"] / 2 / n_y
                net_distance_m = (n_y - max(region) // n_x - 0.5) * row_m
                self.assertGreaterEqual(net_distance_m, 3.0)

    def test3(self) -> None:
        """
        Test that `puzzles.json` has the model with the second bounce, and the
        puzzles of each sport from easy to hard.
        """
        # Prepare inputs.
        data = _load_puzzles_json()
        # Prepare outputs.
        expected_bounce = {
            name: {"t_b_s": t_b_s, "bounce_speed_ratio": 0.6}
            for name, t_b_s in _T_B_S.items()
        }
        expected_difficulty = {
            "Tennis": ["easy"] * 7 + ["medium"] * 5 + ["hard"] * 8,
            "Pickleball": ["easy"] * 7 + ["medium"] * 4 + ["hard"] * 2,
        }
        # Run test.
        actual: Dict[str, List[str]] = {"Tennis": [], "Pickleball": []}
        for puzzle in data["puzzles"]:
            actual[puzzle["sport"]].append(puzzle["difficulty"])
        # Check outputs.
        self.assertEqual(data["model"]["name"], "pong_second_bounce")
        self.assertEqual(data["model"]["bounce"], expected_bounce)
        self.assertEqual(actual, expected_difficulty)

    def test4(self) -> None:
        """
        Test that the export sorts the puzzles from easy to hard.
        """
        # Prepare inputs: the hardest puzzle first.
        scenarios = export_puzzles.SCENARIOS["Pickleball"]
        hard_first = [scenarios[-1], scenarios[0]]
        # Run test.
        data = export_puzzles.build_puzzles({"Pickleball": hard_first})
        # Check outputs.
        actual = [
            (puzzle["id"], puzzle["difficulty"], tuple(puzzle["serve_xy"]))
            for puzzle in data["puzzles"]
        ]
        expected = [
            ("pickleball_01", "easy", scenarios[0].serve_xy),
            ("pickleball_02", "hard", scenarios[-1].serve_xy),
        ]
        self.assertEqual(actual, expected)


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
