"""
Tests for racket_sports_08_multi_turn_utils module.

Import as:

import research.Optimal_strategy_for_racket_sports.test.test_racket_sports_08_multi_turn_utils as rosfrsttrs0mtu
"""

import dataclasses
import logging
import math
from typing import Any, Dict, List, Tuple

import helpers.hunit_test as hunitest
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.Optimal_strategy_for_racket_sports import racket_params
from research.Optimal_strategy_for_racket_sports.notebooks import (
    racket_sports_01_shot_probability_utils,
    racket_sports_05_variable_sensitivity_utils,
    racket_sports_08_multi_turn_utils,
)

_LOG = logging.getLogger(__name__)

# Use the non-interactive backend so the figures render without a display.
matplotlib.use("Agg")


def _get_tiny_config(
    **update: Any,
) -> racket_sports_08_multi_turn_utils.ExperimentConfig:
    """
    Get a configuration that runs in about a second.

    :param update: fields of the configuration to change
    :return: pickleball only, on a 4 x 4 grid, with 1100 samples; more than
        1,000, since fewer is slower (see `HEATMAP_N_SAMPLES`)
    """
    config = racket_sports_08_multi_turn_utils.get_experiment_config(False)
    config = dataclasses.replace(
        config,
        sports=("Pickleball",),
        grid_size={"Tennis": (4, 4), "Pickleball": (4, 4)},
        n_samples={"defaults": 1100, "slow_ball_corner": 1100},
    )
    config = dataclasses.replace(config, **update)
    return config


def _get_tiny_settings(
    *, sport_name: str = "Pickleball", scenario: str = "slow_ball_corner"
) -> Dict[str, Any]:
    """
    Get the settings of a rally on the grid of `_get_tiny_config()`.

    :param sport_name: "Tennis" or "Pickleball"
    :param scenario: the scenario; the slow ball by default, since the balls
        are reached and the later shots matter
    :return: the settings
    """
    settings: Dict[str, Any] = (
        racket_sports_08_multi_turn_utils.get_rally_settings(
            sport_name, scenario, _get_tiny_config()
        )
    )
    return settings


def _solve(
    settings: Dict[str, Any],
    *,
    reach_rule: racket_sports_08_multi_turn_utils.ReachRule = (
        racket_sports_08_multi_turn_utils.NO_BOUNCE_RULE
    ),
    **kwargs: Any,
) -> Tuple[
    racket_sports_08_multi_turn_utils.RallyModel,
    List[racket_sports_08_multi_turn_utils.ReachChunk],
    racket_sports_08_multi_turn_utils.RallySolution,
]:
    """
    Build and solve a rally.

    :param settings: the settings
    :param reach_rule: when the opponent reaches a ball
    :param kwargs: arguments of `solve_rally()`
    :return: the model, the reach, and the solution
    """
    model = racket_sports_08_multi_turn_utils.build_rally_model(
        settings, reach_rule=reach_rule
    )
    chunks = racket_sports_08_multi_turn_utils.precompute_reach(model)
    solution = racket_sports_08_multi_turn_utils.solve_rally(
        model, chunks, **kwargs
    )
    return model, chunks, solution


# #############################################################################
# Test_get_rally_settings
# #############################################################################


class Test_get_rally_settings(hunitest.TestCase):
    """
    Test `get_rally_settings()`.
    """

    def helper(
        self, sport_name: str, scenario: str, run_full: bool, expected: str
    ) -> None:
        """
        Check the settings string of a scenario.

        :param sport_name: the sport
        :param scenario: the scenario
        :param run_full: whether to use the full configuration
        :param expected: the settings string
        """
        # Prepare inputs.
        config = racket_sports_08_multi_turn_utils.get_experiment_config(
            run_full
        )
        # Run test.
        settings = racket_sports_08_multi_turn_utils.get_rally_settings(
            sport_name, scenario, config
        )
        actual = racket_sports_05_variable_sensitivity_utils.settings_to_string(
            settings
        )
        # Check outputs.
        self.assert_equal(actual, expected)

    def test1(self) -> None:
        """
        Test that the full defaults are the settings of Milestone 2.
        """
        # Prepare inputs.
        sport_name = "Tennis"
        scenario = "defaults"
        run_full = True
        # Prepare outputs.
        expected = (
            "sport=Tennis side=deuce x1=-2.1 y1=3.2 std_x2=0.5 std_y2=1.0"
            " ball_speed=25.0 t_r=0.2 v_p=1.5 seed=1 n_x=10 n_y=15"
            " n_samples=5000"
        )
        # Run test.
        self.helper(sport_name, scenario, run_full, expected)

    def test2(self) -> None:
        """
        Test that the corner changes only the 2 speeds and the size of the run.
        """
        # Prepare inputs.
        sport_name = "Pickleball"
        scenario = "slow_ball_corner"
        run_full = False
        # Prepare outputs.
        expected = (
            "sport=Pickleball side=deuce x1=-1.5 y1=4.4 std_x2=0.5 std_y2=1.0"
            " ball_speed=5.0 t_r=0.2 v_p=6.0 seed=1 n_x=4 n_y=5 n_samples=1100"
        )
        # Run test.
        self.helper(sport_name, scenario, run_full, expected)


# #############################################################################
# Test_ReachRule
# #############################################################################


def _is_on_the_side_of_the_hitter(
    hitter_xy: Tuple[float, float],
    opponent_x: np.ndarray,
    opponent_y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    flight_time_s: np.ndarray,
    settings: Dict[str, Any],
) -> np.ndarray:
    """
    Reach the balls that land on the side of the hitter, if the opponent stands
    behind them.

    Not a model of tennis: it uses the hitter and the opponent, and it reaches
    balls that the no-bounce rule does not, to check that nothing else in the
    solver assumes that rule.
    """
    _ = (opponent_x, flight_time_s, settings)
    is_reached: np.ndarray = (x * hitter_xy[0] > 0) & (opponent_y <= y)
    return is_reached


def _get_no_limit(court: Any, settings: Dict[str, Any]) -> float:
    """
    Put no limit on the run of the opponent.
    """
    _ = (court, settings)
    return float(np.inf)


class Test_ReachRule(hunitest.TestCase):
    """
    Test that the solver works with any `ReachRule`.
    """

    def test1(self) -> None:
        """
        Test that with a rule that reaches every ball, at the default speeds,
        the values follow `V_H = m * (1 - V_{H-1})`, with `m` the highest
        `P(in)`.
        """
        # Prepare inputs.
        settings = _get_tiny_settings(scenario="defaults")
        reach_rule = racket_sports_08_multi_turn_utils.ReachRule(
            name="all reached",
            is_reached=lambda hitter_xy, opponent_x, *args: np.ones(
                len(opponent_x), dtype=bool
            ),
            get_farthest_run_m=_get_no_limit,
        )
        # Run test.
        model, _, solution = _solve(settings, reach_rule=reach_rule, max_h=5)
        # Check outputs.
        p_in = model.n_in.max() / settings["n_samples"]
        expected = 1.0
        for values in solution.values[1:]:
            expected = p_in * (1 - expected)
            np.testing.assert_allclose(values, expected, atol=1e-12)

    def test2(self) -> None:
        """
        Test that the precomputed reach and `compute_state_map()` agree on a
        rule that depends on the hitter and on the opponent.
        """
        # Prepare inputs.
        settings = _get_tiny_settings(scenario="defaults")
        reach_rule = racket_sports_08_multi_turn_utils.ReachRule(
            name="side of the hitter",
            is_reached=_is_on_the_side_of_the_hitter,
            get_farthest_run_m=_get_no_limit,
        )
        # Run test.
        model, chunks, solution = _solve(
            settings, reach_rule=reach_rule, max_h=4
        )
        # Check outputs.
        next_values = solution.values[-2]
        for i_hitter in (0, 6, 15):
            values, _ = racket_sports_08_multi_turn_utils.compute_target_values(
                model, chunks, i_hitter, next_values
            )
            for node, opponent_xy in enumerate(model.nodes_xy):
                state_map = racket_sports_08_multi_turn_utils.compute_state_map(
                    model,
                    tuple(model.hitters_xy[i_hitter]),
                    tuple(opponent_xy),
                    next_values,
                )
                np.testing.assert_allclose(
                    values[node], state_map["p_winner"], atol=1e-12
                )
        # The rule changes the solution, but not by much, since the hitter can
        # aim at the other side.
        _, _, no_bounce = _solve(settings, max_h=4)
        gap = np.abs(solution.values[1] - no_bounce.values[1]).max()
        self.assertGreater(gap, 0.01)

    def test3(self) -> None:
        """
        Test that the farthest run of the no-bounce rule drops no reached ball.
        """
        # Prepare inputs.
        settings = _get_tiny_settings()
        settings["v_p"] = 3.0
        no_limit = dataclasses.replace(
            racket_sports_08_multi_turn_utils.NO_BOUNCE_RULE,
            get_farthest_run_m=_get_no_limit,
        )
        # Prepare outputs.
        _, _, expected = _solve(settings, reach_rule=no_limit)
        # Run test.
        _, _, actual = _solve(settings)
        # Check outputs.
        np.testing.assert_allclose(actual.values, expected.values, atol=1e-12)


# #############################################################################
# Test_make_opponent_nodes
# #############################################################################


class Test_make_opponent_nodes(hunitest.TestCase):
    """
    Test `make_opponent_nodes()`.
    """

    def helper(
        self,
        n_x: int,
        n_y: int,
        expected_x: List[float],
        expected_y: List[float],
    ) -> None:
        """
        Check the nodes on a court of 6 m x 12 m.

        :param n_x: number of target columns
        :param n_y: number of target rows
        :param expected_x: node coordinates along `x`
        :param expected_y: node coordinates along `y`
        """
        # Prepare inputs.
        court = dataclasses.replace(
            racket_params.PICKLEBALL.court, width_m=6.0, length_m=12.0
        )
        # Run test.
        node_x, node_y = racket_sports_08_multi_turn_utils.make_opponent_nodes(
            court, n_x, n_y
        )
        # Check outputs.
        self.assert_equal(str(node_x.tolist()), str(expected_x))
        self.assert_equal(str(node_y.tolist()), str(expected_y))

    def test1(self) -> None:
        """
        Test that with an even number of columns the nodes are the corners of
        the cells.
        """
        # Prepare inputs.
        n_x = 4
        n_y = 2
        # Prepare outputs.
        expected_x = [-3.0, -1.5, 0.0, 1.5, 3.0]
        expected_y = [-6.0, -3.0, 0.0]
        # Run test.
        self.helper(n_x, n_y, expected_x, expected_y)

    def test2(self) -> None:
        """
        Test that with an odd number of columns there is still a node at `x =
        0`, so the center of the baseline is a node.
        """
        # Prepare inputs.
        n_x = 3
        n_y = 3
        # Prepare outputs.
        expected_x = [-3.0, -1.5, 0.0, 1.5, 3.0]
        expected_y = [-6.0, -4.0, -2.0, 0.0]
        # Run test.
        self.helper(n_x, n_y, expected_x, expected_y)


# #############################################################################
# Test_build_rally_model
# #############################################################################


class Test_build_rally_model(hunitest.TestCase):
    """
    Test `build_rally_model()`.
    """

    def test1(self) -> None:
        """
        Test that each landing point is inside the cell it is assigned to, and
        that the hitter of that cell is its center turned by 180 degrees.
        """
        # Prepare inputs.
        settings = _get_tiny_settings()
        # Run test.
        model = racket_sports_08_multi_turn_utils.build_rally_model(settings)
        # Check outputs.
        cells = model.targets.iloc[model.cell]
        is_inside = (
            (model.x >= cells["x_min"].to_numpy())
            & (model.x <= cells["x_max"].to_numpy())
            & (model.y >= cells["y_min"].to_numpy())
            & (model.y <= cells["y_max"].to_numpy())
        )
        self.assertTrue(is_inside.all())
        centers = -model.targets[["x_m", "y_m"]].to_numpy()
        np.testing.assert_array_equal(model.hitters_xy, centers)


# #############################################################################
# Test_compute_recovery_xy
# #############################################################################


class Test_compute_recovery_xy(hunitest.TestCase):
    """
    Test `compute_recovery_xy()`.
    """

    def helper(
        self,
        hitter_xy: Tuple[float, float],
        flight_time_s: List[float],
        expected: List[Tuple[float, float]],
    ) -> None:
        """
        Check the recovery at 2 m/s on a court with the baselines at 6 m.

        :param hitter_xy: where the shot is hit
        :param flight_time_s: flight times
        :param expected: position at each time, seen from the next shot
        """
        # Prepare inputs.
        court = dataclasses.replace(
            racket_params.PICKLEBALL.court, width_m=6.0, length_m=12.0
        )
        move_speed_mps = 2.0
        # Run test.
        x, y = racket_sports_08_multi_turn_utils.compute_recovery_xy(
            hitter_xy, np.array(flight_time_s), move_speed_mps, court
        )
        # Check outputs.
        np.testing.assert_allclose(np.column_stack([x, y]), expected, atol=1e-12)

    def test1(self) -> None:
        """
        Test a hitter 5 m from the center of their baseline: they start at once,
        cover 2 m per second, and stop there.
        """
        # Prepare inputs.
        hitter_xy = (3.0, 2.0)
        flight_time_s = [0.0, 1.25, 2.5, 10.0]
        # Prepare outputs.
        expected = [(-3.0, -2.0), (-1.5, -4.0), (0.0, -6.0), (0.0, -6.0)]
        # Run test.
        self.helper(hitter_xy, flight_time_s, expected)

    def test2(self) -> None:
        """
        Test a hitter who is already at the center of their baseline.
        """
        # Prepare inputs.
        hitter_xy = (0.0, 6.0)
        flight_time_s = [0.0, 1.0]
        # Prepare outputs.
        expected = [(0.0, -6.0), (0.0, -6.0)]
        # Run test.
        self.helper(hitter_xy, flight_time_s, expected)


# #############################################################################
# Test_interpolate_values
# #############################################################################


class Test_interpolate_values(hunitest.TestCase):
    """
    Test `interpolate_values()`.
    """

    def test1(self) -> None:
        """
        Test that values linear in the position are interpolated exactly, up to
        the edges of the half, with the row of each cell.
        """
        # Prepare inputs.
        model = racket_sports_08_multi_turn_utils.build_rally_model(
            _get_tiny_settings()
        )
        n_cells, _ = model.value_shape
        nodes_xy = model.nodes_xy
        values = (
            np.arange(n_cells)[:, None]
            + 0.1 * nodes_xy[:, 0]
            - 0.2 * nodes_xy[:, 1]
        )
        cell = np.array([0, 3, 7, n_cells - 1])
        x = np.array([model.node_x[0], -0.7, 1.234, model.node_x[-1]])
        y = np.array([model.node_y[0], -5.1, -0.02, model.node_y[-1]])
        # Prepare outputs.
        expected = cell + 0.1 * x - 0.2 * y
        # Run test.
        actual = racket_sports_08_multi_turn_utils.interpolate_values(
            model, values, cell, x, y
        )
        # Check outputs.
        np.testing.assert_allclose(actual, expected, atol=1e-12)


# #############################################################################
# Test_compute_state_map
# #############################################################################


def _simulate_state_map(
    settings: Dict[str, Any],
    hitter_xy: Tuple[float, float],
    opponent_xy: Tuple[float, float],
) -> List[float]:
    """
    Compute the value of every target with a loop over the landing points,
    sharing no code with the utils but the draws.

    The next value is a formula, linear in the position of the opponent: `V =
    0.4 + 0.01 * cell + 0.03 * x + 0.02 * y`.

    :param settings: the settings
    :param hitter_xy: where the shot is hit
    :param opponent_xy: where the opponent stands
    :return: the value of each target, `y` outer, `x` inner
    """
    court = racket_params.PICKLEBALL.court
    half_width, half_length = court.width_m / 2, court.length_m / 2
    n_x, n_y = settings["n_x"], settings["n_y"]
    width, depth = court.width_m / n_x, half_length / n_y
    v_b, v_p, t_r = settings["ball_speed"], settings["v_p"], settings["t_r"]
    # The center of the hitter's own baseline.
    home_dist_m = math.dist(hitter_xy, (0.0, half_length))
    values = []
    for i_target in range(n_x * n_y):
        target_x = -half_width + (i_target % n_x + 0.5) * width
        target_y = -half_length + (i_target // n_x + 0.5) * depth
        rng = np.random.default_rng(settings["seed"])
        xs = rng.normal(target_x, settings["std_x2"], settings["n_samples"])
        ys = rng.normal(target_y, settings["std_y2"], settings["n_samples"])
        total = 0.0
        for x, y in zip(xs, ys):
            if abs(x) > half_width or not -half_length <= y <= 0:
                # Out: the hitter loses.
                continue
            time_s = math.dist(hitter_xy, (x, y)) / v_b
            if math.dist(opponent_xy, (x, y)) > v_p * max(0.0, time_s - t_r):
                # A winner.
                total += 1.0
                continue
            # The hitter runs home, then the court turns by 180 degrees.
            share = min(1.0, v_p * time_s / home_dist_m)
            next_x = -(hitter_xy[0] * (1 - share))
            next_y = -(hitter_xy[1] + share * (half_length - hitter_xy[1]))
            cell = n_x * int((y + half_length) // depth) + int(
                (x + half_width) // width
            )
            next_value = 0.4 + 0.01 * cell + 0.03 * next_x + 0.02 * next_y
            total += 1.0 - next_value
        values.append(total / settings["n_samples"])
    return values


def _mirror_columns(n_x: int, n_y: int) -> np.ndarray:
    """
    Get the index of the mirror image, `x -> -x`, of each point of a grid.

    :param n_x: number of columns
    :param n_y: number of rows
    :return: the indices, e.g., `[2, 1, 0]` for one row of 3
    """
    index: np.ndarray = np.arange(n_x * n_y).reshape(n_y, n_x)[:, ::-1].ravel()
    return index


class Test_compute_state_map(hunitest.TestCase):
    """
    Test `compute_state_map()`.
    """

    def helper(self, sport_name: str, scenario: str) -> None:
        """
        Check that `H = 1` is the map of Milestone 2, on a tiny grid.

        :param sport_name: the sport
        :param scenario: the scenario
        """
        # Prepare inputs.
        settings = _get_tiny_settings(sport_name=sport_name, scenario=scenario)
        model = racket_sports_08_multi_turn_utils.build_rally_model(settings)
        serve_xy = (settings["x1"], settings["y1"])
        player1_xy = racket_sports_01_shot_probability_utils.get_player1_xy(
            model.court
        )
        next_values = racket_sports_08_multi_turn_utils.get_terminal_values(
            model
        )
        # Prepare outputs.
        _, expected = racket_sports_05_variable_sensitivity_utils.compute_run(
            settings
        )
        # Run test.
        actual = racket_sports_08_multi_turn_utils.compute_state_map(
            model, serve_xy, player1_xy, next_values
        )
        # Check outputs.
        columns = ["cell_id", "x_m", "y_m", "p_winner", "p_winner_se"]
        np.testing.assert_allclose(
            actual[columns], expected[columns], rtol=0, atol=1e-12
        )

    def test1(self) -> None:
        """
        Test `H = 1` in tennis with the defaults.
        """
        # Prepare inputs.
        sport_name = "Tennis"
        scenario = "defaults"
        # Run test.
        self.helper(sport_name, scenario)

    def test2(self) -> None:
        """
        Test `H = 1` in pickleball with the slow ball, where most balls are
        reached.
        """
        # Prepare inputs.
        sport_name = "Pickleball"
        scenario = "slow_ball_corner"
        # Run test.
        self.helper(sport_name, scenario)

    def test3(self) -> None:
        """
        Test the transition against a loop over the landing points: the turn of
        the court, the recovery, the landing cell, and the payoff.
        """
        # Prepare inputs.
        settings = _get_tiny_settings()
        settings["v_p"] = 3.0
        model = racket_sports_08_multi_turn_utils.build_rally_model(settings)
        n_cells, _ = model.value_shape
        nodes_xy = model.nodes_xy
        next_values = (
            0.4
            + 0.01 * np.arange(n_cells)[:, None]
            + 0.03 * nodes_xy[:, 0]
            + 0.02 * nodes_xy[:, 1]
        )
        hitter_xy = (-2.0, 3.0)
        opponent_xy = (1.0, -4.0)
        # Prepare outputs.
        expected = _simulate_state_map(settings, hitter_xy, opponent_xy)
        # Run test.
        actual = racket_sports_08_multi_turn_utils.compute_state_map(
            model, hitter_xy, opponent_xy, next_values
        )
        # Check outputs.
        np.testing.assert_allclose(actual["p_winner"], expected, atol=1e-12)

    def test4(self) -> None:
        """
        Test that the ad side is the mirror image of the deuce side, exactly,
        when the draws are mirrored too.
        """
        # Prepare inputs.
        model, _, solution = _solve(_get_tiny_settings())
        next_values = solution.values[-2]
        settings = model.settings
        deuce_xy = (settings["x1"], settings["y1"])
        ad_xy = (-settings["x1"], settings["y1"])
        opponent_xy = (1.0, -5.0)
        mirror_opponent_xy = (-1.0, -5.0)
        # Mirror the draws, and the values of the next states.
        mirror_cell = _mirror_columns(settings["n_x"], settings["n_y"])
        mirror_node = _mirror_columns(len(model.node_x), len(model.node_y))
        mirror_model = dataclasses.replace(
            model,
            x=-model.x,
            action=mirror_cell[model.action],
            cell=mirror_cell[model.cell],
            n_in=model.n_in[mirror_cell],
        )
        mirror_next_values = next_values[mirror_cell][:, mirror_node]
        # Prepare outputs.
        deuce_map = racket_sports_08_multi_turn_utils.compute_state_map(
            model, deuce_xy, opponent_xy, next_values
        )
        expected = deuce_map["p_winner"].to_numpy()[mirror_cell]
        # Run test.
        ad_map = racket_sports_08_multi_turn_utils.compute_state_map(
            mirror_model, ad_xy, mirror_opponent_xy, mirror_next_values
        )
        # Check outputs.
        np.testing.assert_allclose(ad_map["p_winner"], expected, atol=1e-12)

    def test5(self) -> None:
        """
        Test that the ad side equals the mirrored deuce side within the sampling
        noise, with the same draws on both sides.
        """
        # Prepare inputs.
        settings = _get_tiny_settings()
        _, _, solution = _solve(settings)
        next_values = solution.values[-2]
        # More samples for the 2 maps only, since they are cheap.
        settings["n_samples"] = 5000
        model = racket_sports_08_multi_turn_utils.build_rally_model(settings)
        deuce_xy = (settings["x1"], settings["y1"])
        ad_xy = (-settings["x1"], settings["y1"])
        player1_xy = racket_sports_01_shot_probability_utils.get_player1_xy(
            model.court
        )
        mirror_cell = _mirror_columns(settings["n_x"], settings["n_y"])
        # Run test.
        deuce_map, ad_map = [
            racket_sports_08_multi_turn_utils.compute_state_map(
                model, hitter_xy, player1_xy, next_values
            )
            for hitter_xy in (deuce_xy, ad_xy)
        ]
        # Check outputs.
        mirrored = deuce_map.iloc[mirror_cell].reset_index(drop=True)
        gap = (ad_map["p_winner"] - mirrored["p_winner"]).abs()
        # The 2 estimates can move against each other, so their standard errors
        # add up; 1 sample covers the targets with a standard error of 0.
        noise = ad_map["p_winner_se"] + mirrored["p_winner_se"]
        self.assertTrue((gap <= 4 * noise + 1 / 5000).all())


# #############################################################################
# Test_compute_target_values
# #############################################################################


class Test_compute_target_values(hunitest.TestCase):
    """
    Test `precompute_reach()` with `compute_target_values()`.
    """

    def helper(self, scenario: str, max_chunk_pairs: int) -> None:
        """
        Check the values of a few states against `compute_state_map()`.

        :param scenario: the scenario
        :param max_chunk_pairs: pairs per chunk
        """
        # Prepare inputs.
        model = racket_sports_08_multi_turn_utils.build_rally_model(
            _get_tiny_settings(scenario=scenario)
        )
        chunks = racket_sports_08_multi_turn_utils.precompute_reach(
            model, max_chunk_pairs=max_chunk_pairs
        )
        # Any table of values works; this one differs in every state.
        rng = np.random.default_rng(0)
        next_values = rng.uniform(size=model.value_shape)
        for i_hitter in (0, 6, 15):
            # Run test.
            values, values_se = (
                racket_sports_08_multi_turn_utils.compute_target_values(
                    model, chunks, i_hitter, next_values
                )
            )
            # Check outputs.
            for node, opponent_xy in enumerate(model.nodes_xy):
                expected = racket_sports_08_multi_turn_utils.compute_state_map(
                    model,
                    tuple(model.hitters_xy[i_hitter]),
                    tuple(opponent_xy),
                    next_values,
                )
                np.testing.assert_allclose(
                    values[node], expected["p_winner"], atol=1e-12
                )
                np.testing.assert_allclose(
                    values_se[node], expected["p_winner_se"], atol=1e-9
                )

    def test1(self) -> None:
        """
        Test the defaults, where most pairs are never reached, in one chunk.
        """
        # Prepare inputs.
        scenario = "defaults"
        max_chunk_pairs = 10_000_000
        # Run test.
        self.helper(scenario, max_chunk_pairs)

    def test2(self) -> None:
        """
        Test the slow ball, where every pair can be reached, in many chunks.
        """
        # Prepare inputs.
        scenario = "slow_ball_corner"
        max_chunk_pairs = 40_000
        # Run test.
        self.helper(scenario, max_chunk_pairs)


# #############################################################################
# Test_compute_highest_values
# #############################################################################


class Test_compute_highest_values(hunitest.TestCase):
    """
    Test `compute_highest_values()`.
    """

    def test1(self) -> None:
        """
        Test that it is the highest of `compute_target_values()` in each state.
        """
        # Prepare inputs.
        model = racket_sports_08_multi_turn_utils.build_rally_model(
            _get_tiny_settings()
        )
        chunks = racket_sports_08_multi_turn_utils.precompute_reach(model)
        rng = np.random.default_rng(0)
        next_values = rng.uniform(size=model.value_shape)
        # Prepare outputs.
        expected = [
            racket_sports_08_multi_turn_utils.compute_target_values(
                model, chunks, i_hitter, next_values
            )[0].max(axis=1)
            for i_hitter in range(len(model.hitters_xy))
        ]
        # Run test.
        actual = racket_sports_08_multi_turn_utils.compute_highest_values(
            model, chunks, next_values
        )
        # Check outputs.
        np.testing.assert_allclose(actual, expected, atol=1e-12)


# #############################################################################
# Test_solve_rally
# #############################################################################


class Test_solve_rally(hunitest.TestCase):
    """
    Test `solve_rally()`.
    """

    def test1(self) -> None:
        """
        Test that the values are probabilities, that every odd `H` is below
        every even one, and that each kind of bound improves with `H`.
        """
        # Prepare inputs.
        settings = _get_tiny_settings()
        # Run test.
        _, _, solution = _solve(settings, gap_tol=0.01, max_h=20)
        # Check outputs.
        self.assertTrue(solution.is_converged)
        values = np.stack(solution.values)
        self.assertGreaterEqual(values.min(), 0.0)
        self.assertLessEqual(values.max(), 1.0)
        # The tolerance is for the rounding of the sums.
        lower, upper = values[1::2], values[0::2]
        self.assertGreaterEqual(np.diff(lower, axis=0).min(), -1e-12)
        self.assertLessEqual(np.diff(upper, axis=0).max(), 1e-12)
        self.assertLessEqual(
            (lower.max(axis=0) - upper.min(axis=0)).max(), 1e-12
        )
        # It stops at the first odd `H` where the bounds meet the tolerance.
        self.assertEqual(solution.h_reached % 2, 1)
        self.assertLess(solution.max_gaps[-1], 0.01)
        odd_gaps = solution.max_gaps[2:-1:2]
        self.assertTrue(all(gap >= 0.01 for gap in odd_gaps))

    def test2(self) -> None:
        """
        Test that with an opponent who never moves nothing is reached, so every
        `H` gives the highest `P(in)` in every state.
        """
        # Prepare inputs.
        settings = _get_tiny_settings()
        settings["v_p"] = 0.0
        # Run test.
        model, _, solution = _solve(settings)
        # Check outputs.
        self.assertEqual(solution.h_reached, 3)
        expected = np.full(
            model.value_shape, model.n_in.max() / settings["n_samples"]
        )
        for values in solution.values[1:]:
            np.testing.assert_allclose(values, expected, atol=1e-12)

    def test3(self) -> None:
        """
        Test that when every ball that is in is reached, the values follow `V_H
        = m * (1 - V_{H-1})` in every state, with `m` the highest `P(in)`.
        """
        # Prepare inputs.
        settings = _get_tiny_settings()
        settings.update(v_p=1000.0, t_r=0.0)
        gap_tol = 1e-9
        max_h = 6
        # Run test.
        model, _, solution = _solve(settings, gap_tol=gap_tol, max_h=max_h)
        # Check outputs.
        p_in = model.n_in.max() / settings["n_samples"]
        expected = 1.0
        for values in solution.values[1:]:
            expected = p_in * (1 - expected)
            np.testing.assert_allclose(values, expected, atol=1e-12)
        # The cap stops it, on an even `H`, and the bounds are the last 2.
        actual = (
            solution.is_converged,
            solution.h_reached,
            solution.h_lower,
            solution.h_upper,
        )
        self.assert_equal(str(actual), "(False, 6, 5, 6)")


# #############################################################################
# Test_find_best_regions
# #############################################################################


class Test_find_best_regions(hunitest.TestCase):
    """
    Test `find_best_regions()` and `find_region_middles()`.
    """

    def test1(self) -> None:
        """
        Test that they give the best region and the best target of notebook 01,
        for every position of the opponent.
        """
        # Prepare inputs.
        model, chunks, solution = _solve(_get_tiny_settings())
        i_hitter = 5
        values, values_se = (
            racket_sports_08_multi_turn_utils.compute_target_values(
                model, chunks, i_hitter, solution.values[-2]
            )
        )
        # Run test.
        in_region = racket_sports_08_multi_turn_utils.find_best_regions(
            values, values_se
        )
        middles = racket_sports_08_multi_turn_utils.find_region_middles(
            in_region, model.targets
        )
        # Check outputs.
        for node in range(len(values)):
            state_map = model.targets.assign(
                p_winner=values[node], p_winner_se=values_se[node]
            )
            expected = racket_sports_01_shot_probability_utils.find_best_region(
                state_map
            )
            np.testing.assert_array_equal(in_region[node], expected)
            best = racket_sports_01_shot_probability_utils.find_best_target(
                state_map
            )
            middle = model.targets.iloc[middles[node]]
            self.assertEqual(
                (middle["x_m"], middle["y_m"]), (best["x_m"], best["y_m"])
            )

    def test2(self) -> None:
        """
        Test that an empty region has no middle.
        """
        # Prepare inputs.
        model = racket_sports_08_multi_turn_utils.build_rally_model(
            _get_tiny_settings()
        )
        in_region: np.ndarray = np.zeros((2, 16), dtype=bool)
        in_region[1, 3] = True
        # Prepare outputs.
        expected = [-1, 3]
        # Run test.
        middles = racket_sports_08_multi_turn_utils.find_region_middles(
            in_region, model.targets
        )
        # Check outputs.
        self.assert_equal(str(middles.tolist()), str(expected))


# #############################################################################
# Test_summarize_states
# #############################################################################


class Test_summarize_states(hunitest.TestCase):
    """
    Test `summarize_states()`.
    """

    def test1(self) -> None:
        """
        Test that one shot is always enough with an opponent who never moves.
        """
        # Prepare inputs.
        settings = _get_tiny_settings()
        settings["v_p"] = 0.0
        model, chunks, solution = _solve(settings)
        # Run test.
        states = racket_sports_08_multi_turn_utils.summarize_states(
            model, chunks, solution
        )
        # Check outputs.
        self.assertEqual(
            len(states), model.value_shape[0] * model.value_shape[1]
        )
        self.assertTrue(states["is_robust"].all())
        self.assertEqual(states["tie_loss_points"].max(), 0.0)
        self.assertEqual(states["move_m"].max(), 0.0)

    def test2(self) -> None:
        """
        Test every state against the maps of `compute_state_map()` and the
        functions of notebook 01, for one hitter cell with the slow ball.
        """
        # Prepare inputs.
        model, chunks, solution = _solve(_get_tiny_settings())
        # A cell at the baseline, where one shot and the rally differ.
        i_hitter = 1
        hitter_xy = tuple(model.hitters_xy[i_hitter])
        # Run test.
        states = racket_sports_08_multi_turn_utils.summarize_states(
            model, chunks, solution
        )
        # Check outputs.
        states = states[states["hitter_cell"] == i_hitter]
        self.assertFalse(states["is_tie_robust"].all())
        for (_, state), opponent_xy in zip(states.iterrows(), model.nodes_xy):
            maps = {
                h: racket_sports_08_multi_turn_utils.compute_state_map(
                    model, hitter_xy, tuple(opponent_xy), solution.values[h - 1]
                )
                for h in (1, solution.h_lower, solution.h_upper)
            }
            regions = {
                h: racket_sports_01_shot_probability_utils.find_best_region(
                    state_map
                )
                for h, state_map in maps.items()
            }
            robust = regions[solution.h_lower] & regions[solution.h_upper]
            star = racket_sports_01_shot_probability_utils.find_best_target(
                maps[1]
            )
            is_star = (model.targets["x_m"] == star["x_m"]) & (
                model.targets["y_m"] == star["y_m"]
            )
            target = int(np.flatnonzero(is_star)[0])
            losses = []
            tie_losses = []
            for h in (solution.h_lower, solution.h_upper):
                p_winner = maps[h]["p_winner"].to_numpy()
                losses.append(100 * (p_winner.max() - p_winner[target]))
                tie_losses.append(
                    100 * (p_winner.max() - p_winner[regions[1]].max())
                )
            expected = pd.Series(
                {
                    "one_shot_target": target,
                    "n_one_shot_region": regions[1].sum(),
                    "n_robust_region": robust.sum(),
                    "is_robust": robust[target],
                    "is_tie_robust": (robust & regions[1]).any(),
                    "loss_points": min(losses),
                    "tie_loss_points": min(tie_losses),
                    "is_near_net": robust[
                        model.targets["y_m"].to_numpy() > -3.0
                    ].any(),
                    "is_one_shot_near_net": star["y_m"] > -3.0,
                }
            )
            actual = state[expected.index]
            np.testing.assert_allclose(
                actual.astype(float), expected.astype(float), atol=1e-9
            )


# #############################################################################
# Test_check_one_shot
# #############################################################################


class Test_check_one_shot(hunitest.TestCase):
    """
    Test `check_one_shot()`.
    """

    def test1(self) -> None:
        """
        Test that `H = 1` is the Milestone 2 map in both sports, on its own grid
        and samples, for the default deuce serve.
        """
        # Prepare inputs.
        config = racket_sports_08_multi_turn_utils.get_experiment_config(False)
        # Run test.
        checks = racket_sports_08_multi_turn_utils.check_one_shot(config)
        # Check outputs.
        actual = str(checks[["sport", "n_targets"]].to_numpy().tolist())
        self.assert_equal(actual, "[['Tennis', 150], ['Pickleball', 90]]")
        self.assertLess(checks["max_abs_diff_p_winner"].max(), 1e-12)
        self.assertLess(checks["max_abs_diff_p_winner_se"].max(), 1e-12)


# #############################################################################
# Test_check_interpolation
# #############################################################################


class Test_check_interpolation(hunitest.TestCase):
    """
    Test `check_interpolation()`.
    """

    def helper(self, scenario: str, max_error: float) -> None:
        """
        Compare the interpolated values with the direct ones at 20 states off
        the grid.

        :param scenario: the scenario
        :param max_error: bound of the largest error of the interpolation
        """
        # Prepare inputs.
        settings = _get_tiny_settings(scenario=scenario)
        n_points = 20
        seed = 1
        result = racket_sports_08_multi_turn_utils.run_rally(settings)
        # Run test.
        checks = racket_sports_08_multi_turn_utils.check_interpolation(
            result, n_points, seed
        )
        # Check outputs.
        _LOG.info("max error=%s", checks["error"].max())
        self.assertEqual(len(checks), n_points)
        self.assertLess(checks["error"].max(), max_error)

    def test1(self) -> None:
        """
        Test the defaults, where the value barely depends on the positions.
        """
        # Prepare inputs.
        scenario = "defaults"
        max_error = 0.02
        # Run test.
        self.helper(scenario, max_error)

    def test2(self) -> None:
        """
        Test the slow ball, where the value changes the most between nodes.
        """
        # Prepare inputs.
        scenario = "slow_ball_corner"
        max_error = 0.06
        # Run test.
        self.helper(scenario, max_error)


# #############################################################################
# Test_summarize_results
# #############################################################################


class Test_summarize_results(hunitest.TestCase):
    """
    Test `run_scenarios()` with `summarize_convergence()`,
    `get_after_serve_states()`, and `summarize_results()`.
    """

    def test1(self) -> None:
        """
        Test the 2 tables of a tiny run.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        # Run test.
        results = racket_sports_08_multi_turn_utils.run_scenarios(config)
        convergence = racket_sports_08_multi_turn_utils.summarize_convergence(
            results
        )
        summary = racket_sports_08_multi_turn_utils.summarize_results(results)
        # Check outputs.
        for table in (convergence, summary):
            self.assert_equal(
                str(table["reach_rule"].unique().tolist()), "['no-bounce model']"
            )
        columns = ["scenario", "sport", "n_states", "n_targets", "is_converged"]
        actual = convergence[columns].to_string(index=False)
        expected = """
                scenario      sport  n_states  n_targets  is_converged
                defaults Pickleball       400         16          True
        slow_ball_corner Pickleball       400         16          True
        """
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)
        # The deuce box holds 2 columns by 2 rows of the hitter cells: the ones
        # centered at 2.5 m and at 4.2 m and 5.9 m, past the kitchen at 2.13 m.
        columns = ["scenario", "states", "n_states"]
        actual = summary[columns].to_string(index=False)
        expected = """
                scenario             states  n_states
                defaults                all       400
                defaults after deuce serve         6
        slow_ball_corner                all       400
        slow_ball_corner after deuce serve         6
        """
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)
        # The best of the tied targets never loses more than the marked one.
        gap = summary["max_loss_points"] - summary["max_tie_loss_points"]
        self.assertGreaterEqual(gap.min(), 0.0)
        gap = summary["pct_not_robust"] - summary["pct_tie_not_robust"]
        self.assertGreaterEqual(gap.min(), 0.0)


# #############################################################################
# Test_plots
# #############################################################################


class Test_plots(hunitest.TestCase):
    """
    Test `plot_convergence()`, `plot_best_targets()`, and `plot_loss_maps()`.
    """

    def test1(self) -> None:
        """
        Test the panels of each figure, and the flag of the targets close to the
        net in tennis.
        """
        # Prepare inputs.
        config = _get_tiny_config(sports=("Tennis", "Pickleball"), max_h=5)
        results = racket_sports_08_multi_turn_utils.run_scenarios(config)
        # Run test.
        figures = [
            racket_sports_08_multi_turn_utils.plot_convergence(
                results, config.gap_tol
            ),
            racket_sports_08_multi_turn_utils.plot_best_targets(results),
            racket_sports_08_multi_turn_utils.plot_best_targets(
                results, use_largest_loss=True
            ),
            racket_sports_08_multi_turn_utils.plot_loss_maps(
                results, "slow_ball_corner"
            ),
            racket_sports_08_multi_turn_utils.plot_loss_maps(
                results, "defaults", column="tie_loss_points"
            ),
        ]
        # Check outputs.
        # The last axes of the loss maps are the color bar.
        actual = str([len(figure.axes) for figure in figures])
        self.assert_equal(actual, "[1, 4, 4, 5, 5]")
        actual = "\n".join(ax.get_title() for ax in figures[2].axes)
        expected = """
        Tennis, defaults
        Pickleball, defaults
        Tennis, slow_ball_corner
        flag: best region within 3 m of the net
        Pickleball, slow_ball_corner
        """
        self.assert_equal(actual, expected, dedent=True)
        # Every figure names the reach rule.
        titles = [figures[0].axes[0].get_title()]
        titles += [figure.get_suptitle() for figure in figures[1:]]
        self.assertTrue(
            all(title.startswith("no-bounce model: ") for title in titles)
        )
        for figure in figures:
            plt.close(figure)
