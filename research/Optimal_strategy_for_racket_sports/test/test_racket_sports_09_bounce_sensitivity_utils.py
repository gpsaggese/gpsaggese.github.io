"""
Tests for racket_sports_09_bounce_sensitivity_utils module.

Import as:

import research.Optimal_strategy_for_racket_sports.test.test_racket_sports_09_bounce_sensitivity_utils as rosfrsttrs0bsu
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import helpers.hunit_test as hunitest
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.Optimal_strategy_for_racket_sports import racket_params
from research.Optimal_strategy_for_racket_sports.notebooks import (
    racket_sports_01_shot_probability_utils,
    racket_sports_09_bounce_sensitivity_utils,
)

_LOG = logging.getLogger(__name__)

# Use the non-interactive backend so the figures render without a display.
matplotlib.use("Agg")

# A small grid and few samples, for the tests that do not check the numbers.
# More than 1,000 samples, since fewer is slower (see `HEATMAP_N_SAMPLES`).
_TINY = {"n_x": 3, "n_y": 4, "n_samples": 1100}


def _make_map(rows: List[Tuple[str, float, float, float]]) -> pd.DataFrame:
    """
    Build a map by hand, with a standard error of 0.001 everywhere.

    :param rows: `(kind, x_m, y_m, p_winner)` per target; the middle is the
        cell at `(0, -5)`, and the cells above `y = -3` are near the net
    :return: the map, with the columns of `compute_bounce_map()`
    """
    bounce_map = pd.DataFrame(rows, columns=["kind", "x_m", "y_m", "p_winner"])
    bounce_map["p_winner_se"] = 0.001
    is_grid = bounce_map["kind"] == "grid"
    bounce_map["is_middle"] = (
        is_grid & (bounce_map["x_m"] == 0) & (bounce_map["y_m"] == -5)
    )
    bounce_map["is_near_net"] = is_grid & (bounce_map["y_m"] > -3)
    return bounce_map


def _make_sweep(is_middle_best: List[bool], best_p: List[float]) -> pd.DataFrame:
    """
    Build the rows of one run of `run_t_b_sweep()` by hand.

    :param is_middle_best: whether the middle is best, per `t_b` from 0 in
        steps of 0.1 s; without the cells near the net it is never best
    :param best_p: `P(winner)` of the best cell per `t_b`; the center has 0.9
    :return: one row per `t_b`
    """
    n_rows = len(is_middle_best)
    sweep = pd.DataFrame(
        {
            "sport": "Tennis",
            "serve": "body-mid",
            "seed": 1,
            "contact_y": 0.0,
            "c": 0.6,
            "v_p": 1.5,
            "t_b": [0.1 * i for i in range(n_rows)],
            "is_middle_best": is_middle_best,
            "far_is_middle_best": False,
            "best_p": best_p,
            "loss_points": [100 * (p - 0.9) for p in best_p],
        }
    )
    return sweep


def _make_cases() -> pd.DataFrame:
    """
    Build the rows of `run_cases()` for 1 sport, 1 speed, and 3 serves by hand.

    :return: one row per serve and case
    """
    center_ps = {
        "today": [1.0, 0.9, 0.8],
        "contact": [0.9, 0.9, 0.6],
        "bounce_half": [0.7, 0.8, 0.5],
        "bounce_full": [0.5, 0.6, 0.4],
        "both_half": [0.4, 0.4, 0.3],
        "both_full": [0.2, 0.1, 0.0],
    }
    rows = []
    for case, values in center_ps.items():
        for i, center_p in enumerate(values):
            rows.append(
                {
                    "sport": "Tennis",
                    "serve": f"serve{i}",
                    "v_p": 1.5,
                    "case": case,
                    "t_b_s": 0.1 * i,
                    "is_middle_best": case == "today" and i < 2,
                    "far_is_middle_best": case == "today",
                    "region_dist_m": 1.0 + i,
                    "best_dist_m": 2.0 + i,
                    "best_p": 1.0,
                    "center_p": center_p,
                    "loss_points": 100 * (1.0 - center_p),
                    "line_p": 0.95,
                    "line_y": -2.0,
                    "is_near_net": i == 0,
                    "far_best_x": [2.0, -3.0, 2.5][i],
                    "far_best_y": [-4.0, -5.0, -6.0][i],
                    "far_best_p": [0.7, 0.9, 0.8][i],
                    "far_loss_points": 10.0,
                }
            )
    # The runs come contact point by contact point, not in the order of `CASES`.
    cases = pd.DataFrame(rows[::-1])
    return cases


# #############################################################################
# Test_compute_contact_point
# #############################################################################


class Test_compute_contact_point(hunitest.TestCase):
    """
    Test the contact point of player 2 on the line of the serve.
    """

    def helper(
        self,
        serve_xy: Tuple[float, float],
        side: str,
        contact_y_m: Optional[float],
        expected: Tuple[float, float],
    ) -> None:
        """
        Test helper for `compute_contact_point()`, on the tennis court.

        :param serve_xy: landing point of the serve
        :param side: side of the server
        :param contact_y_m: distance of the contact point from the net
        :param expected: expected contact point
        """
        # Run test.
        actual = racket_sports_09_bounce_sensitivity_utils.compute_contact_point(
            serve_xy, side, contact_y_m, racket_params.TENNIS.court
        )
        # Check outputs.
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test1(self) -> None:
        """
        Test that the default is the landing point of the serve, unchanged.
        """
        serve_xy = (-2.1, 3.2)
        actual = racket_sports_09_bounce_sensitivity_utils.compute_contact_point(
            serve_xy, "deuce", None, racket_params.TENNIS.court
        )
        self.assertEqual(actual, serve_xy)

    def test2(self) -> None:
        """
        Test a point past the bounce, on the line from the server.

        The deuce server is at `(0.5, -12.185)`, so a serve to `(-1.5, 7.815)`
        moves by -2 in `x` over 20 m, and by -0.5 over 5 m more.
        """
        self.helper((-1.5, 7.815), "deuce", 12.815, (-2.0, 12.815))

    def test3(self) -> None:
        """
        Test that the ad side is the mirror image.
        """
        self.helper((1.5, 7.815), "ad", 12.815, (2.0, 12.815))

    def test4(self) -> None:
        """
        Test that a contact point at the landing point gives it back.
        """
        self.helper((-2.1, 3.2), "deuce", 3.2, (-2.1, 3.2))

    def test5(self) -> None:
        """
        Test that player 2 cannot hit the serve before its bounce.
        """
        with self.assertRaises(AssertionError) as cm:
            racket_sports_09_bounce_sensitivity_utils.compute_contact_point(
                (-2.1, 3.2), "deuce", 3.1, racket_params.TENNIS.court
            )
        self.assertIn("after its bounce", str(cm.exception))


# #############################################################################
# Test_compute_second_bounce_time
# #############################################################################


class Test_compute_second_bounce_time(hunitest.TestCase):
    """
    Test the time from the landing to the second bounce.
    """

    def test1(self) -> None:
        """
        Test by hand: `h = g / 2`, `e = 0.5`, flights of 1 and 2 s.

        `t_b = 0.5 * (T + 1 / T)`, so 1.0 s and 1.25 s.
        """
        # Prepare inputs.
        flight_time_s = np.array([[1.0], [2.0]])
        height_m = racket_params.GRAVITY_MPS2 / 2
        # Run test.
        actual = (
            racket_sports_09_bounce_sensitivity_utils.compute_second_bounce_time(
                flight_time_s, 0.5, height_m
            )
        )
        # Check outputs.
        np.testing.assert_allclose(actual, [[1.0], [1.25]], rtol=1e-14)

    def test2(self) -> None:
        """
        Test against the vertical motion of the ball, step by step.
        """
        # Prepare inputs.
        g = racket_params.GRAVITY_MPS2
        flight_s, restitution, height_m = 0.71, 0.75, 1.0
        # The vertical speed at the hit that brings the ball down after 0.71 s.
        up_mps = (g * flight_s**2 / 2 - height_m) / flight_s
        down_mps = g * flight_s - up_mps
        # The ball leaves at `e` times the speed, and falls back at `g`.
        expected = 2 * restitution * down_mps / g
        # Run test.
        actual = (
            racket_sports_09_bounce_sensitivity_utils.compute_second_bounce_time(
                np.array([flight_s]), restitution, height_m
            )
        )
        # Check outputs.
        np.testing.assert_allclose(actual, [expected], rtol=1e-12)

    def test3(self) -> None:
        """
        Test the lower bound of the docstring, `2 e sqrt(2 h / g)`.
        """
        # Prepare inputs.
        flight_time_s = np.linspace(0.05, 3.0, 2000)
        # Run test.
        t_b = (
            racket_sports_09_bounce_sensitivity_utils.compute_second_bounce_time(
                flight_time_s, 0.75, 1.0
            )
        )
        # Check outputs.
        bound = 2 * 0.75 * np.sqrt(2 / racket_params.GRAVITY_MPS2)
        self.assertGreaterEqual(t_b.min(), bound)
        self.assertAlmostEqual(t_b.min(), bound, places=5)

    def test4(self) -> None:
        """
        Test the inputs that must fail.
        """
        flight_time_s = np.array([0.5])
        for args, message in (
            ((np.array([0.5, 0.0]), 0.75, 1.0), "Flight times"),
            ((flight_time_s, 0.0, 1.0), "must be positive"),
            ((flight_time_s, 1.1, 1.0), "at most 1"),
            ((flight_time_s, 0.75, -0.1), "non-negative"),
        ):
            with self.subTest(message=message):
                with self.assertRaises(AssertionError) as cm:
                    racket_sports_09_bounce_sensitivity_utils.compute_second_bounce_time(
                        *args
                    )
                self.assertIn(message, str(cm.exception))


# #############################################################################
# Test_compute_meeting_time
# #############################################################################


class Test_compute_meeting_time(hunitest.TestCase):
    """
    Test when player 1 first meets the ball after its bounce.
    """

    def helper(
        self,
        player_xy: Tuple[float, float],
        flight_s: float,
        reaction_s: float,
        v_p: float,
        bounce_speed: float,
        expected: float,
    ) -> None:
        """
        Test helper: a ball hit at `(0, 10)` that lands at `(0, 0)`, so it goes
        on toward `y < 0`.

        :param player_xy: where player 1 stands
        :param flight_s: flight time in seconds
        :param reaction_s: reaction time in seconds
        :param v_p: speed of player 1
        :param bounce_speed: speed of the ball after the bounce
        :param expected: expected meeting time in seconds
        """
        # Run test.
        actual = racket_sports_09_bounce_sensitivity_utils.compute_meeting_time(
            player_xy,
            (0.0, 10.0),
            np.array([0.0]),
            np.array([0.0]),
            np.array([flight_s]),
            reaction_s,
            v_p,
            bounce_speed,
        )
        # Check outputs.
        np.testing.assert_allclose(actual, [expected], rtol=1e-12)

    def test1(self) -> None:
        """
        Test a landing point reached in time: 0, as in the current model.
        """
        self.helper((0.0, -1.0), 1.0, 0.2, 1.5, 15.0, 0.0)

    def test2(self) -> None:
        """
        Test a ball coming straight at player 1.

        They cover 1 m during the flight, so 10 - 4 s = 1 + s, and s = 1.8.
        """
        self.helper((0.0, -10.0), 1.0, 0.0, 1.0, 4.0, 1.8)

    def test3(self) -> None:
        """
        Test a ball that passes by too fast: player 1 never meets it.
        """
        self.helper((5.0, -1.0), 1.0, 1.0, 1.0, 10.0, np.inf)

    def test4(self) -> None:
        """
        Test a ball slower than player 1, who runs after it from behind.

        They start 7 m behind when it lands, so 7 + s = 2 s, and s = 7.
        """
        self.helper((0.0, 7.0), 1.0, 1.0, 2.0, 1.0, 7.0)

    def test5(self) -> None:
        """
        Test a ball as fast as player 1: 6 - s = s, so s = 3.
        """
        self.helper((0.0, -6.0), 1.0, 1.0, 1.0, 1.0, 3.0)

    def test6(self) -> None:
        """
        Test a ball that lands before the reaction ends.

        Player 1 starts 0.3 s after the landing, when the ball is 7 m away:
        7 - 10 u = u, so u = 7 / 11, and s = 0.3 + 7 / 11.
        """
        self.helper((0.0, -10.0), 0.2, 0.5, 1.0, 10.0, 0.3 + 7 / 11)

    def test7(self) -> None:
        """
        Test a ball that is on player 1 when their reaction ends.
        """
        self.helper((0.0, -2.5), 0.25, 0.5, 1.0, 10.0, 0.25)

    def test8(self) -> None:
        """
        Test a ball that stops where it lands: player 1 runs the 4 m left.
        """
        self.helper((3.0, -4.0), 1.2, 0.2, 1.0, 0.0, 4.0)

    def test9(self) -> None:
        """
        Test random returns against small time steps along the path.
        """
        # Prepare inputs.
        rng = np.random.default_rng(7)
        x = rng.uniform(-5, 5, 400)
        y = rng.uniform(-13, 1, 400)
        contact_xy = (-2.0, 5.0)
        player_xy = (0.0, -11.885)
        step_s = 2.5e-4
        times_s = np.arange(0, 1 + step_s / 2, step_s)
        dist_m = np.hypot(x - contact_xy[0], y - contact_xy[1])
        n_met = 0
        # A flight shorter and longer than the reaction, and a ball faster and
        # slower than player 1 after the bounce.
        for ball_speed, ratio, v_p in (
            (25.0, 0.6, 1.5),
            (25.0, 0.9, 5.0),
            (60.0, 0.4, 5.0),
            (7.0, 0.5, 5.0),
        ):
            flight_s = dist_m / ball_speed
            # Position of the ball at every step, and the reach of player 1.
            path_m = ratio * ball_speed * times_s
            ball_x = (
                x[:, None] + path_m * ((x - contact_xy[0]) / dist_m)[:, None]
            )
            ball_y = (
                y[:, None] + path_m * ((y - contact_xy[1]) / dist_m)[:, None]
            )
            gap_m = np.hypot(ball_x - player_xy[0], ball_y - player_xy[1])
            reach_m = v_p * np.maximum(0, flight_s[:, None] + times_s - 0.2)
            is_met = gap_m <= reach_m
            expected = np.where(
                is_met.any(axis=1), times_s[is_met.argmax(axis=1)], np.inf
            )
            # Run test.
            actual = (
                racket_sports_09_bounce_sensitivity_utils.compute_meeting_time(
                    player_xy, contact_xy, x, y, flight_s, 0.2, v_p, path_m[-1]
                )
            )
            # Check outputs: the first step after the meeting finds it.
            is_met_s = np.isfinite(expected)
            n_met += int(is_met_s.sum())
            late_s = expected[is_met_s] - actual[is_met_s]
            self.assertGreaterEqual(late_s.min(), -1e-9)
            self.assertLessEqual(late_s.max(), step_s + 1e-9)
            # What the steps never meet is met after 1 s, or grazed in between
            # 2 steps.
            is_missed = actual[~is_met_s] <= 1 - step_s
            self.assertLessEqual(is_missed.sum(), 1)
        self.assertGreater(n_met, 200)

    def test10(self) -> None:
        """
        Test points that player 1 misses at the landing by one rounding step.

        The squares of the 2 distances can round to the same number, which would
        put the meeting at 0 s, i.e., a point that the current model counts as
        not reached would be reached with `t_b = 0`.
        """
        # Prepare inputs: at 1 m/s, the time to run a distance is the distance.
        rng = np.random.default_rng(3)
        x = rng.uniform(-4, 4, 100000)
        y = rng.uniform(-10, -1, 100000)
        dist_m = np.hypot(x, y)
        flight_time_s = np.nextafter(dist_m, 0)
        # The rounding does happen, on about 1 point in 100.
        is_rounded = x**2 + y**2 - flight_time_s**2 <= 0
        self.assertGreater(is_rounded.sum(), 100)
        # Run test.
        actual = racket_sports_09_bounce_sensitivity_utils.compute_meeting_time(
            (0.0, 0.0), (0.0, 5.0), x, y, flight_time_s, 0.0, 1.0, 0.0
        )
        # Check outputs.
        self.assertGreater(actual.min(), 0)
        self.assertLess(actual.max(), 1e-9)

    def test11(self) -> None:
        """
        Test the inputs that must fail.
        """
        zeros = np.zeros(1)
        for args, message in (
            (((0.0, 10.0), 1.0, -1.0), "backward"),
            (((0.0, 0.0), 1.0, 1.0), "where it is hit"),
        ):
            contact_xy, v_p, bounce_speed = args
            with self.subTest(message=message):
                with self.assertRaises(AssertionError) as cm:
                    racket_sports_09_bounce_sensitivity_utils.compute_meeting_time(
                        (0.0, -10.0),
                        contact_xy,
                        zeros,
                        zeros,
                        np.ones(1),
                        0.2,
                        v_p,
                        bounce_speed,
                    )
                self.assertIn(message, str(cm.exception))


# #############################################################################
# Test_get_bounce_settings
# #############################################################################


class Test_get_bounce_settings(hunitest.TestCase):
    """
    Test the settings of a run.
    """

    def test1(self) -> None:
        """
        Test that the defaults keep the current model: no contact point.
        """
        # Run test.
        settings = racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
            "Tennis"
        )
        # Check outputs.
        self.assertIsNone(settings["contact_y"])
        actual = {
            name: settings[name]
            for name in ("x1", "y1", "ball_speed", "t_r", "v_p", "c", "e", "h")
        }
        expected = {
            "x1": -2.1,
            "y1": 3.2,
            "ball_speed": 25.0,
            "t_r": 0.2,
            "v_p": 1.5,
            "c": 0.6,
            "e": 0.75,
            "h": 1.0,
        }
        self.assertEqual(actual, expected)

    def test2(self) -> None:
        """
        Test an update, and a name that does not exist.
        """
        # Run test.
        settings = racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
            "Pickleball", v_p=5.0, contact_y=7.6
        )
        # Check outputs.
        self.assertEqual((settings["v_p"], settings["contact_y"]), (5.0, 7.6))
        with self.assertRaises(AssertionError) as cm:
            racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
                "Pickleball", contact=7.6
            )
        self.assertIn("Unknown setting", str(cm.exception))


# #############################################################################
# Test_make_targets
# #############################################################################


class Test_make_targets(hunitest.TestCase):
    """
    Test the targets of a map, and which cells are the middle.
    """

    def helper(
        self,
        sport: racket_params.SportParams,
        center_y: float,
        middle: List[Tuple[float, float]],
        n_near_net_rows: int,
    ) -> None:
        """
        Test helper for `make_targets()`, on the default grid of a sport.

        :param sport: the sport
        :param center_y: expected `y` of the center of the half
        :param middle: expected cells of the middle
        :param n_near_net_rows: expected grid rows within 3 m of the net
        """
        # Prepare inputs.
        n_x, n_y = racket_sports_01_shot_probability_utils.HEATMAP_GRID_SIZE[
            sport.name
        ]
        # Run test.
        targets = racket_sports_09_bounce_sensitivity_utils.make_targets(
            sport.court, n_x, n_y
        )
        # Check outputs.
        counts = targets["kind"].value_counts().to_dict()
        self.assertEqual(counts, {"grid": n_x * n_y, "line": n_y, "center": 1})
        center = targets[targets["kind"] == "center"][["x_m", "y_m"]]
        np.testing.assert_allclose(center, [[0.0, center_y]], atol=1e-12)
        cells = targets[targets["is_middle"]][["x_m", "y_m"]]
        np.testing.assert_allclose(cells, middle, atol=1e-9)
        near_net = targets[targets["is_near_net"]]
        self.assertEqual(len(near_net), n_x * n_near_net_rows)
        self.assertGreater(near_net["y_m"].min(), -3.0)
        # The extra targets are never part of the best region.
        flags = targets.loc[
            targets["kind"] != "grid", ["is_middle", "is_near_net"]
        ]
        self.assertFalse(flags.to_numpy().any())

    def test1(self) -> None:
        """
        Test tennis: 2 cells side by side, and 4 of 15 rows near the net.
        """
        middle = [(-0.4115, -5.9425), (0.4115, -5.9425)]
        self.helper(racket_params.TENNIS, -5.9425, middle, 4)

    def test2(self) -> None:
        """
        Test pickleball: 2 cells one above the other, and 4 of 10 rows near the
        net.
        """
        middle = [(0.0, -3.68775), (0.0, -3.01725)]
        self.helper(racket_params.PICKLEBALL, -3.3525, middle, 4)


# #############################################################################
# Test_compute_bounce_map
# #############################################################################


class Test_compute_bounce_map(hunitest.TestCase):
    """
    Test the maps, first of all against the current model.
    """

    def check_equal(
        self, settings: Dict[str, Any], hitter_xy: Tuple[float, float]
    ) -> None:
        """
        Check that a map with `t_b = 0` is exactly a map of notebook 01.

        :param settings: settings of the map
        :param hitter_xy: where player 2 hits, given to notebook 01
        """
        # Prepare outputs.
        court = racket_sports_09_bounce_sensitivity_utils._SPORTS[
            settings["sport"]
        ].court
        expected = (
            racket_sports_01_shot_probability_utils.compute_winner_heatmap(
                hitter_xy,
                (settings["std_x2"], settings["std_y2"]),
                settings["ball_speed"],
                settings["t_r"],
                settings["v_p"],
                court,
                settings["n_x"],
                settings["n_y"],
                settings["n_samples"],
                settings["seed"],
            )
        )
        # Run test.
        samples = racket_sports_09_bounce_sensitivity_utils.simulate_returns(
            settings
        )
        bounce_map = (
            racket_sports_09_bounce_sensitivity_utils.compute_bounce_map(
                samples, 0.0
            )
        )
        # Check outputs: every value is equal, with no tolerance.
        actual = bounce_map.loc[bounce_map["kind"] == "grid", expected.columns]
        pd.testing.assert_frame_equal(
            actual, expected, check_exact=True, check_dtype=False
        )

    def test1(self) -> None:
        """
        Test that `t_b = 0` gives the current maps exactly.

        Every serve of the 2 sports, with each speed of player 1 on 3 of them,
        on the default grid with the default 5000 samples.
        """
        for sport_name in ("Tennis", "Pickleball"):
            serves = racket_sports_09_bounce_sensitivity_utils.get_serves(
                sport_name
            )
            self.assertEqual(len(serves), 9)
            for i, (serve_name, x1, y1) in enumerate(serves):
                # One speed per serve, so that each speed gets 3 serves.
                v_p = racket_sports_09_bounce_sensitivity_utils.V_P_VALUES[i % 3]
                with self.subTest(sport=sport_name, serve=serve_name, v_p=v_p):
                    settings = racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
                        sport_name, x1=x1, y1=y1, v_p=v_p
                    )
                    self.check_equal(settings, (x1, y1))

    def test2(self) -> None:
        """
        Test that the contact point only moves player 2.

        With `t_b = 0`, it is a map of notebook 01 hit from the contact point.
        """
        # Prepare inputs.
        settings = racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
            "Tennis", v_p=5.0, contact_y=12.9, **_TINY
        )
        contact_xy = (
            racket_sports_09_bounce_sensitivity_utils.compute_contact_point(
                (-2.1, 3.2), "deuce", 12.9, racket_params.TENNIS.court
            )
        )
        # Run test.
        self.check_equal(settings, contact_xy)

    def test3(self) -> None:
        """
        Test that more time after the bounce never helps player 2.
        """
        for sport_name in ("Tennis", "Pickleball"):
            settings = (
                racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
                    sport_name, v_p=3.0, **_TINY
                )
            )
            samples = racket_sports_09_bounce_sensitivity_utils.simulate_returns(
                settings
            )
            p_winners = np.array(
                [
                    racket_sports_09_bounce_sensitivity_utils.compute_bounce_map(
                        samples, t_b
                    )["p_winner"]
                    for t_b in np.linspace(0, 1, 11)
                ]
            )
            self.assertLessEqual(np.diff(p_winners, axis=0).max(), 0)
            # The time after the bounce does change the map.
            self.assertLess(p_winners[-1].min(), p_winners[0].min() - 0.1)

    def test4(self) -> None:
        """
        Test a time per sample: each sample is compared with its own time.
        """
        # Prepare inputs: 1 target, 4 samples that land in, 1 that is out.
        targets = _make_map([("grid", 0.0, -5.0, 0.0)])
        targets = targets.drop(columns=["p_winner", "p_winner_se"])
        meeting_time_s = np.array([[0.0, 0.3, 0.3, np.inf, 0.9]])
        samples = racket_sports_09_bounce_sensitivity_utils.ReturnSamples(
            settings={},
            targets=targets,
            contact_xy=(0.0, 5.0),
            is_in=np.array([[True, True, True, True, False]]),
            flight_time_s=np.ones((1, 5)),
            meeting_time_s=meeting_time_s,
        )
        t_b = np.array([[0.0, 0.3, 0.2, 5.0, 0.1]])
        # Run test.
        actual = racket_sports_09_bounce_sensitivity_utils.compute_bounce_map(
            samples, t_b
        ).iloc[0]
        # Check outputs: the third and the fourth samples win.
        self.assertEqual(actual["p_winner"], 0.4)
        self.assertEqual(actual["p_in"], 0.8)
        self.assertEqual(actual["p_reached"], 0.4)
        self.assertAlmostEqual(actual["p_winner_se"], np.sqrt(0.4 * 0.6 / 5))

    def test5(self) -> None:
        """
        Test the inputs that must fail: a fault, and a negative time.
        """
        settings = racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
            "Tennis", **_TINY
        )
        with self.assertRaises(AssertionError) as cm:
            racket_sports_09_bounce_sensitivity_utils.simulate_returns(
                dict(settings, x1=2.1)
            )
        self.assertIn("The serve must be legal", str(cm.exception))
        samples = racket_sports_09_bounce_sensitivity_utils.simulate_returns(
            settings
        )
        with self.assertRaises(AssertionError) as cm:
            racket_sports_09_bounce_sensitivity_utils.compute_bounce_map(
                samples, -0.1
            )
        self.assertIn("non-negative", str(cm.exception))

    def test6(self) -> None:
        """
        Test that the runs of a sport share landing points no run can change.
        """
        # Prepare inputs.
        settings = racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
            "Pickleball", **_TINY
        )
        # Run test.
        first = racket_sports_09_bounce_sensitivity_utils.simulate_returns(
            settings
        )
        other_seed = racket_sports_09_bounce_sensitivity_utils.simulate_returns(
            dict(settings, seed=2)
        )
        # Check outputs.
        with self.assertRaises(ValueError):
            first.is_in[0, 0] = False
        self.assertFalse(np.array_equal(first.is_in, other_seed.is_in))


# #############################################################################
# Test_compute_sample_t_b
# #############################################################################


class Test_compute_sample_t_b(hunitest.TestCase):
    """
    Test the realistic time after the bounce of each sample.
    """

    def test1(self) -> None:
        """
        Test all, half, and none of the time to the second bounce.
        """
        # Prepare inputs.
        settings = racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
            "Pickleball", **_TINY
        )
        samples = racket_sports_09_bounce_sensitivity_utils.simulate_returns(
            settings
        )
        # Prepare outputs.
        expected = (
            racket_sports_09_bounce_sensitivity_utils.compute_second_bounce_time(
                samples.flight_time_s, 0.64, 1.0
            )
        )
        # Run test.
        for share in (1.0, 0.5, 0.0):
            actual = (
                racket_sports_09_bounce_sensitivity_utils.compute_sample_t_b(
                    samples, share
                )
            )
            # Check outputs.
            np.testing.assert_array_equal(actual, share * expected)
        with self.assertRaises(AssertionError) as cm:
            racket_sports_09_bounce_sensitivity_utils.compute_sample_t_b(
                samples, 1.1
            )
        self.assertIn("second bounce", str(cm.exception))


# #############################################################################
# Test_summarize_bounce_map
# #############################################################################


class Test_summarize_bounce_map(hunitest.TestCase):
    """
    Test the summary of a map, by hand.
    """

    def test1(self) -> None:
        """
        Test a best region split into 2 sides, one near the net.

        The centroid of the region is close to the center, but its cells are 3
        and 5 m away: the distances must be those of the cells.
        """
        # Prepare inputs.
        bounce_map = _make_map(
            [
                ("grid", -4.0, -2.0, 0.95),
                ("grid", 0.0, -5.0, 0.60),
                ("grid", 3.0, -5.0, 0.949),
                ("grid", 3.0, -9.0, 0.70),
                ("line", 0.0, -5.0, 0.60),
                ("line", 0.0, -1.0, 0.99),
                ("center", 0.0, -5.0, 0.55),
            ]
        )
        # Run test.
        actual = racket_sports_09_bounce_sensitivity_utils.summarize_bounce_map(
            bounce_map
        )
        # Check outputs.
        expected = {
            "center_p": 0.55,
            "line_y": -1.0,
            "line_p": 0.99,
            "best_x": -4.0,
            "best_y": -2.0,
            "best_p": 0.95,
            "best_dist_m": 5.0,
            "region_dist_m": 3.0,
            "n_region_cells": 2,
            "is_middle_best": False,
            "loss_points": 40.0,
            "is_near_net": True,
            "far_best_x": 3.0,
            "far_best_y": -5.0,
            "far_best_p": 0.949,
            "far_best_dist_m": 3.0,
            "far_region_dist_m": 3.0,
            "far_n_region_cells": 1,
            "far_is_middle_best": False,
            "far_loss_points": 39.9,
        }
        self.assertEqual(set(actual), set(expected))
        for name, value in expected.items():
            self.assertAlmostEqual(actual[name], value, msg=name)

    def test2(self) -> None:
        """
        Test a middle that is best only without the cells near the net.
        """
        # Prepare inputs.
        bounce_map = _make_map(
            [
                ("grid", 0.0, -2.0, 0.99),
                ("grid", 0.0, -5.0, 0.90),
                ("grid", 3.0, -5.0, 0.901),
                ("line", 0.0, -5.0, 0.90),
                ("center", 0.0, -5.0, 0.90),
            ]
        )
        # Run test.
        actual = racket_sports_09_bounce_sensitivity_utils.summarize_bounce_map(
            bounce_map
        )
        # Check outputs.
        self.assertFalse(actual["is_middle_best"])
        self.assertTrue(actual["is_near_net"])
        self.assertTrue(actual["far_is_middle_best"])
        self.assertEqual(actual["far_region_dist_m"], 0.0)


# #############################################################################
# Test_check_current_model
# #############################################################################


class Test_check_current_model(hunitest.TestCase):
    """
    Test the check of the notebook against the current model.
    """

    def test1(self) -> None:
        """
        Test that every tiny map is equal, for 9 serves and 3 speeds.
        """
        # Run test.
        checks = racket_sports_09_bounce_sensitivity_utils.check_current_model(
            **_TINY
        )
        # Check outputs.
        self.assertEqual(checks["sport"].tolist(), ["Tennis", "Pickleball"])
        self.assertEqual(checks["n_maps"].tolist(), [27, 27])
        self.assertEqual(checks["max_abs_diff"].tolist(), [0.0, 0.0])

    def test2(self) -> None:
        """
        Test that the check sees a difference: another contact point.
        """
        # Run test.
        checks = racket_sports_09_bounce_sensitivity_utils.check_current_model(
            contact_y=14.0, **_TINY
        )
        # Check outputs.
        self.assertGreater(checks["max_abs_diff"].min(), 0.01)


# #############################################################################
# Test_run_cases
# #############################################################################


class Test_run_cases(hunitest.TestCase):
    """
    Test the cases at realistic values, and their summaries.
    """

    def test1(self) -> None:
        """
        Test the rows of a tiny run, and what each case changes.
        """
        # Run test.
        cases = racket_sports_09_bounce_sensitivity_utils.run_cases(
            [3.0], **_TINY
        )
        # Check outputs: 2 sports, 9 serves, 1 speed, and 6 cases.
        self.assertEqual(len(cases), 2 * 9 * 6)
        medians = cases.groupby(["sport", "case"])[
            ["flight_s", "t_b_s"]
        ].median()
        for sport_name in ("Tennis", "Pickleball"):
            rows = medians.loc[sport_name]
            # Only the bounce gives time, and half of it is half.
            self.assertEqual(rows.loc["today", "t_b_s"], 0)
            self.assertEqual(rows.loc["contact", "t_b_s"], 0)
            self.assertAlmostEqual(
                rows.loc["both_full", "t_b_s"],
                2 * rows.loc["both_half", "t_b_s"],
            )
            # The contact point makes the flight longer, the bounce does not.
            self.assertGreater(
                rows.loc["contact", "flight_s"], rows.loc["today", "flight_s"]
            )
            self.assertEqual(
                rows.loc["bounce_full", "flight_s"],
                rows.loc["today", "flight_s"],
            )

    def test2(self) -> None:
        """
        Test the updates: a contact point for every sport, and a setting.
        """
        # Run test.
        cases = racket_sports_09_bounce_sensitivity_utils.run_cases(
            [3.0], contact_y=9.0, e=0.32, **_TINY
        )
        base = racket_sports_09_bounce_sensitivity_utils.run_cases(
            [3.0], contact_y=9.0, e=0.64, **_TINY
        )
        # Check outputs.
        np.testing.assert_allclose(2 * cases["t_b_s"], base["t_b_s"])
        np.testing.assert_array_equal(cases["flight_s"], base["flight_s"])
        # Running one case gives the same rows as running all of them.
        one = racket_sports_09_bounce_sensitivity_utils.run_cases(
            [3.0], ["both_half"], contact_y=9.0, e=0.64, **_TINY
        )
        expected = base[base["case"] == "both_half"].reset_index(drop=True)
        self.assertEqual(len(one), 18)
        pd.testing.assert_frame_equal(one, expected, check_exact=True)

    def test3(self) -> None:
        """
        Test `summarize_cases()`: medians, counts, and the order of the cases.
        """
        # Run test.
        summary = racket_sports_09_bounce_sensitivity_utils.summarize_cases(
            _make_cases()
        )
        # Check outputs.
        self.assertEqual(
            summary["case"].tolist(),
            list(racket_sports_09_bounce_sensitivity_utils.CASES),
        )
        today = summary.iloc[0]
        self.assertEqual(today["n_serves"], 3)
        self.assertEqual(today["n_middle_best"], 2)
        self.assertEqual(today["n_far_middle_best"], 3)
        self.assertEqual(today["n_near_net"], 1)
        self.assertEqual(today["center_p"], 0.9)
        self.assertEqual(today["center_p_min"], 0.8)
        self.assertEqual(today["center_p_max"], 1.0)
        self.assertEqual(today["region_dist_m"], 2.0)
        self.assertEqual(today["best_dist_m"], 3.0)

    def test4(self) -> None:
        """
        Test `summarize_effects()`, by hand.

        The changes of the 3 serves are, in points:
        - contact: -10, 0, -20; bounce: -50, -30, -40; both: -80, -80, -80
        - interaction: -20, -50, -20
        """
        # Run test.
        effects = racket_sports_09_bounce_sensitivity_utils.summarize_effects(
            _make_cases(), "full"
        )
        # Check outputs.
        columns = ["contact", "bounce", "both", "interaction"]
        self.assertEqual(effects["metric"].tolist(), ["center_p", "best_p"])
        np.testing.assert_allclose(
            effects[columns], [[-10, -40, -80, -20], [0, 0, 0, 0]], atol=1e-9
        )

    def test5(self) -> None:
        """
        Test `summarize_effects()` with half of the time.

        - bounce: -30, -10, -30; both: -60, -50, -50
        """
        # Run test.
        effects = racket_sports_09_bounce_sensitivity_utils.summarize_effects(
            _make_cases(), "half"
        )
        # Check outputs.
        np.testing.assert_allclose(
            effects.loc[0, ["bounce", "both"]].astype(float), [-30, -50]
        )

    def test6(self) -> None:
        """
        Test `summarize_best_targets()`: only the cases with both additions.
        """
        # Run test.
        actual = (
            racket_sports_09_bounce_sensitivity_utils.summarize_best_targets(
                _make_cases()
            )
        )
        # Check outputs: targets at x = 2, -3, and 2.5 m on a court of 8.23 m.
        self.assertEqual(set(actual["case"]), {"both_half", "both_full"})
        row = actual.iloc[0]
        self.assertEqual((row["best_p_min"], row["best_p_max"]), (0.7, 0.9))
        self.assertEqual(row["n_cross_court"], 2)
        self.assertEqual(row["from_center_line_m"], 2.5)
        self.assertAlmostEqual(row["inside_sideline_m"], 1.615)
        self.assertEqual(row["from_net_m"], 5.0)


# #############################################################################
# Test_make_center_best_table
# #############################################################################


class Test_make_center_best_table(hunitest.TestCase):
    """
    Test the table of the center against the best target.
    """

    def test1(self) -> None:
        """
        Test the values of one speed, with 2 sports and 2 speeds.
        """
        # Prepare inputs: pickleball has half of the values of tennis, and 3
        # m/s a tenth of those at 1.5 m/s.
        tennis = _make_cases()
        pickleball = tennis.assign(
            sport="Pickleball",
            center_p=tennis["center_p"] / 2,
            best_p=tennis["best_p"] / 2,
        )
        slow = pd.concat([tennis, pickleball])
        fast = slow.assign(
            v_p=3.0, center_p=slow["center_p"] / 10, best_p=slow["best_p"] / 10
        )
        summary = racket_sports_09_bounce_sensitivity_utils.summarize_cases(
            pd.concat([slow, fast])
        )
        # Run test.
        table = racket_sports_09_bounce_sensitivity_utils.make_center_best_table(
            summary, 3.0
        )
        # Check outputs: the medians of the center are 0.9, 0.9, 0.7, 0.5, 0.4,
        # and 0.1 in the order of the cases, and the best target has 1.
        self.assertEqual(table.index.name, "v_p = 3 m/s")
        self.assertEqual(
            table.index.tolist(),
            [
                "today: no bounce, hit at the serve landing",
                "contact alone: hit behind the baseline",
                "bounce alone, half of the time",
                "bounce alone, up to the second bounce",
                "both, half of the time to the second bounce",
                "both, up to the second bounce",
            ],
        )
        center = np.array([0.9, 0.9, 0.7, 0.5, 0.4, 0.1])
        for sport_name, factor in (("Tennis", 0.1), ("Pickleball", 0.05)):
            np.testing.assert_allclose(
                table[(sport_name, "center")], factor * center
            )
            np.testing.assert_allclose(table[(sport_name, "best")], factor)

    def test2(self) -> None:
        """
        Test a speed that was not run.
        """
        summary = racket_sports_09_bounce_sensitivity_utils.summarize_cases(
            _make_cases()
        )
        with self.assertRaises(AssertionError) as cm:
            racket_sports_09_bounce_sensitivity_utils.make_center_best_table(
                summary, 3.0
            )
        self.assertIn("No case with v_p=3.0", str(cm.exception))


# #############################################################################
# Test_run_variants
# #############################################################################


class Test_run_variants(hunitest.TestCase):
    """
    Test the runs with one assumption changed at a time.
    """

    def test1(self) -> None:
        """
        Test that each variant changes the setting of its name, and no other.
        """
        # Run test.
        variants = racket_sports_09_bounce_sensitivity_utils._VARIANTS
        # Check outputs.
        self.assertEqual(variants["base"], {})
        for name, update in variants.items():
            if name == "base":
                continue
            setting, value = name.split("=")
            self.assertEqual(update, {setting: float(value)})

    def test2(self) -> None:
        """
        Test `summarize_variants()`, by hand.
        """
        # Prepare inputs.
        variants = pd.DataFrame(
            {
                "sport": "Tennis",
                "variant": ["base"] * 3 + ["c=0.9"] * 3,
                "v_p": 1.5,
                "loss_points": [1.0, 5.0, 2.0, 10.0, 30.0, 20.0],
                "is_middle_best": [True, False, True, False, False, False],
            }
        )
        # Run test.
        actual = racket_sports_09_bounce_sensitivity_utils.summarize_variants(
            variants
        )
        # Check outputs.
        self.assertEqual(
            actual[("loss_points", 1.5)].tolist(),
            [2.0, 20.0],
        )
        self.assertEqual(actual[("n_middle_best", 1.5)].tolist(), [2, 0])


# #############################################################################
# Test_run_t_b_sweep
# #############################################################################


class Test_run_t_b_sweep(hunitest.TestCase):
    """
    Test the sweep of a fixed time after the bounce.
    """

    def test1(self) -> None:
        """
        Test the runs: every contact point at the base `c`, every `c` at 2
        contact points, and no run twice.
        """
        # Run test.
        specs = racket_sports_09_bounce_sensitivity_utils.make_sweep_specs()
        # Check outputs: 9 serves and 3 speeds, for 7 + 10 pairs of a contact
        # point and a `c` in tennis, and 5 + 10 in pickleball.
        self.assertEqual(len(specs), 27 * (17 + 15))
        keys = {
            (
                spec["sport"],
                spec["serve"],
                spec["contact_y"],
                spec["c"],
                spec["v_p"],
            )
            for spec in specs
        }
        self.assertEqual(len(keys), len(specs))
        self.assertEqual({spec["v_p"] for spec in specs}, {1.5, 3.0, 5.0})
        self.assertEqual({spec["n_samples"] for spec in specs}, {5000})

    def test2(self) -> None:
        """
        Test the rows of 2 tiny runs, against their maps.
        """
        # Prepare inputs.
        specs = [
            dict(spec, **_TINY)
            for spec in racket_sports_09_bounce_sensitivity_utils.make_sweep_specs()
            if spec["serve"] == "body-mid"
            and spec["sport"] == "Tennis"
            and spec["contact_y"] in (None, 12.9)
            and (spec["c"], spec["v_p"]) == (0.6, 5.0)
        ]
        # Run test.
        sweep = racket_sports_09_bounce_sensitivity_utils.run_t_b_sweep(
            specs, [0.0, 0.4]
        )
        # Check outputs.
        self.assertEqual(sweep["contact_y"].tolist(), [0.0, 0.0, 12.9, 12.9])
        self.assertEqual(sweep["t_b"].tolist(), [0.0, 0.4, 0.0, 0.4])
        settings = racket_sports_09_bounce_sensitivity_utils.get_bounce_settings(
            "Tennis", v_p=5.0, contact_y=12.9, **_TINY
        )
        samples = racket_sports_09_bounce_sensitivity_utils.simulate_returns(
            settings
        )
        expected = (
            racket_sports_09_bounce_sensitivity_utils.summarize_bounce_map(
                racket_sports_09_bounce_sensitivity_utils.compute_bounce_map(
                    samples, 0.4
                )
            )
        )
        self.assertEqual(sweep.iloc[3][list(expected)].to_dict(), expected)


# #############################################################################
# Test_find_middle_thresholds
# #############################################################################


class Test_find_middle_thresholds(hunitest.TestCase):
    """
    Test the smallest time at which the middle leaves the best region.
    """

    def helper(
        self, is_middle_best: List[bool], best_p: List[float]
    ) -> Dict[str, Any]:
        """
        Test helper: the thresholds of one run, with its rows shuffled.

        :param is_middle_best: whether the middle is best, per `t_b`
        :param best_p: `P(winner)` of the best cell, per `t_b`
        :return: the row of the run
        """
        sweep = _make_sweep(is_middle_best, best_p).iloc[::-1]
        thresholds = (
            racket_sports_09_bounce_sensitivity_utils.find_middle_thresholds(
                sweep
            )
        )
        self.assertEqual(len(thresholds), 1)
        row: Dict[str, Any] = thresholds.iloc[0].to_dict()
        return row

    def test1(self) -> None:
        """
        Test a middle that leaves for good.
        """
        row = self.helper([True, True, False, False], [0.9, 0.92, 0.94, 0.96])
        self.assertAlmostEqual(row["t_b_leave"], 0.2)
        self.assertAlmostEqual(row["t_b_large_loss"], 0.3)
        self.assertEqual(row["t_b_leave_far"], 0.0)
        self.assertFalse(row["comes_back"])
        self.assertTrue(np.isnan(row["comes_back_best_p"]))

    def test2(self) -> None:
        """
        Test a middle that never leaves.
        """
        row = self.helper([True, True], [0.9, 0.9])
        self.assertTrue(np.isnan(row["t_b_leave"]))
        self.assertTrue(np.isnan(row["t_b_large_loss"]))
        self.assertFalse(row["comes_back"])

    def test3(self) -> None:
        """
        Test a middle that is out at first, and back when nothing wins.
        """
        row = self.helper([False, True, True], [0.97, 0.002, 0.001])
        self.assertEqual(row["t_b_leave"], 0.0)
        self.assertTrue(row["comes_back"])
        self.assertEqual(row["comes_back_best_p"], 0.002)

    def test4(self) -> None:
        """
        Test `compare_seeds()`: only the main runs, and only the seed changes.
        """
        # Prepare inputs: 1 serve and speed, so 7 contact points and 10 more
        # pairs with another `c`.
        specs = [
            dict(spec, **_TINY)
            for spec in racket_sports_09_bounce_sensitivity_utils.make_sweep_specs()
            if (spec["sport"], spec["serve"], spec["v_p"])
            == ("Tennis", "body-deep", 1.5)
        ]
        self.assertEqual(len(specs), 17)
        thresholds = (
            racket_sports_09_bounce_sensitivity_utils.find_middle_thresholds(
                racket_sports_09_bounce_sensitivity_utils.run_t_b_sweep(specs)
            )
        )
        # Run test.
        same = racket_sports_09_bounce_sensitivity_utils.compare_seeds(
            specs, thresholds, 1
        )
        # Check outputs: the same seed gives the same thresholds.
        self.assertEqual(same["contact_y"].tolist(), [0.0, 12.9])
        self.assertEqual(same["c"].tolist(), [0.6, 0.6])
        self.assertTrue(same["t_b_leave"].notna().all())
        self.assertEqual(
            same["t_b_leave"].tolist(), same["t_b_leave_seed"].tolist()
        )
        # Another seed gives the thresholds of the sweep with that seed, which
        # are not the same with so few samples.
        other = racket_sports_09_bounce_sensitivity_utils.compare_seeds(
            specs, thresholds, 2
        )
        self.assertEqual(other["t_b_leave"].tolist(), same["t_b_leave"].tolist())
        self.assertNotEqual(
            other["t_b_leave_seed"].tolist(), same["t_b_leave_seed"].tolist()
        )

    def test5(self) -> None:
        """
        Test `summarize_thresholds()`: the range, "never", and "today".
        """
        # Prepare inputs.
        thresholds = pd.DataFrame(
            {
                "sport": ["Tennis"] * 5 + ["Pickleball"],
                "contact_y": [12.9, 0.0, 0.0, 0.0, 0.0, 0.0],
                "v_p": [1.5, 1.5, 1.5, 3.0, 3.0, 1.5],
                "t_b_leave": [0.15, 0.3, 0.2, 0.25, np.nan, np.nan],
            }
        )
        # Run test.
        actual = racket_sports_09_bounce_sensitivity_utils.summarize_thresholds(
            thresholds, "t_b_leave", "contact_y"
        )
        # Check outputs.
        self.assertEqual(
            actual.index.tolist(),
            [("Tennis", "today"), ("Tennis", 12.9), ("Pickleball", "today")],
        )
        self.assertEqual(actual[1.5].tolist(), ["0.20 to 0.30", "0.15", "never"])
        self.assertEqual(actual[3.0].iloc[0], "0.25 to never")


# #############################################################################
# Test_plots
# #############################################################################


class Test_plots(hunitest.TestCase):
    """
    Test that the plots draw what they are given.
    """

    def test1(self) -> None:
        """
        Test the maps of the cases: 5 maps and a color bar.
        """
        fig = racket_sports_09_bounce_sensitivity_utils.plot_case_maps(
            "Pickleball", 1.5
        )
        self.assertEqual(len(fig.axes), 6)
        # The current map keeps the middle, and both additions lose it.
        labels = [ax.get_xlabel() for ax in fig.axes[:5]]
        self.assertEqual(labels[0], "best 1.00, center 0.99")
        self.assertEqual(labels[4], "best 0.97, center 0.05")
        plt.close(fig)

    def test2(self) -> None:
        """
        Test the sweep plot: medians over the serves, 2 lines per speed.
        """
        # Prepare inputs.
        rows = []
        for sport_name, contact_y in (("Tennis", 12.9), ("Pickleball", 7.6)):
            for y in (0.0, contact_y):
                for v_p in (1.5, 3.0, 5.0):
                    for center_p in (0.2, 0.3, 0.7):
                        for t_b in (0.0, 1.0):
                            rows.append(
                                {
                                    "sport": sport_name,
                                    "contact_y": y,
                                    "c": 0.6,
                                    "v_p": v_p,
                                    "t_b": t_b,
                                    "best_p": 0.9,
                                    "center_p": center_p,
                                }
                            )
        cases = pd.DataFrame(
            [
                {"sport": sport_name, "case": case, "t_b_s": t_b}
                for sport_name in ("Tennis", "Pickleball")
                for case, t_b in (
                    ("bounce_half", 0.3),
                    ("bounce_full", 0.6),
                    ("both_half", 0.35),
                    ("both_full", 0.7),
                )
            ]
        )
        # Run test.
        fig = racket_sports_09_bounce_sensitivity_utils.plot_t_b_sweep(
            pd.DataFrame(rows), cases
        )
        # Check outputs.
        self.assertEqual(len(fig.axes), 4)
        for ax in fig.axes:
            lines = ax.get_lines()
            self.assertEqual(len(lines), 6)
            self.assertEqual(lines[0].get_ydata().tolist(), [0.9, 0.9])
            self.assertEqual(lines[1].get_ydata().tolist(), [0.3, 0.3])
        plt.close(fig)
