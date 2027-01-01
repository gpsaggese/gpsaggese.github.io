"""
Tests for racket_sports_05_variable_sensitivity_utils module.

Import as:

import research.Optimal_strategy_for_racket_sports.test.test_racket_sports_05_variable_sensitivity_utils as rosfrsttrs0vsu
"""

import contextlib
import dataclasses
import logging
import os
import unittest.mock as umock
from typing import Any, Dict, Iterator, Tuple

import helpers.hio as hio
import helpers.hunit_test as hunitest
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.Optimal_strategy_for_racket_sports import (
    racket_config,
    racket_params,
    racket_scoring,
)
from research.Optimal_strategy_for_racket_sports.notebooks import (
    racket_sports_01_shot_probability_utils,
    racket_sports_05_variable_sensitivity_utils,
)

_LOG = logging.getLogger(__name__)

# Use the non-interactive backend so the figures render without a display.
matplotlib.use("Agg")


@contextlib.contextmanager
def _use_model(model: str) -> Iterator[None]:
    """
    Make the defaults of the notebook 05 utils those of a model.

    :param model: name of the model, e.g., "serve_landing"
    """
    config = dataclasses.replace(racket_config.get_racket_config(), model=model)
    with (
        umock.patch.object(
            racket_sports_01_shot_probability_utils, "_CONFIG", config
        ),
        umock.patch.object(
            racket_sports_05_variable_sensitivity_utils, "_CONFIG", config
        ),
    ):
        yield


def _get_tiny_config(
    **update: Any,
) -> racket_sports_05_variable_sensitivity_utils.ExperimentConfig:
    """
    Get a configuration that runs in a fraction of a second per experiment.

    More than 1,000 samples, since fewer is slower (see `HEATMAP_N_SAMPLES`).

    :param update: fields of the configuration to change
    :return: one sport, a tiny grid, and a few samples
    """
    config = racket_sports_05_variable_sensitivity_utils.get_experiment_config(
        False
    )
    config = dataclasses.replace(
        config,
        sports=("Pickleball",),
        grid_size={"Pickleball": (3, 4)},
        n_samples=1100,
        serve_names=("wide-deep", "T-deep"),
        sweep_step=4,
        serve_map_step=4,
        n_random=2,
        r_values=(0.3, 0.6),
        error_factors=(1.0, 2.0),
        error_n_samples=1100,
        error_seeds=(1, 2),
    )
    config = dataclasses.replace(config, **update)
    return config


def _get_tiny_map_config(
    sport_name: str, **update: Any
) -> racket_sports_05_variable_sensitivity_utils.MapConfig:
    """
    Get the default settings of a sport, on a tiny map.

    :param sport_name: "Tennis" or "Pickleball"
    :param update: settings to change
    :return: the settings
    """
    map_config = (
        racket_sports_05_variable_sensitivity_utils.get_default_map_config(
            sport_name, n_samples=1100
        )
    )
    map_config = dataclasses.replace(map_config, n_x=3, n_y=4)
    map_config = dataclasses.replace(map_config, **update)
    return map_config


def _make_sweep_rows() -> pd.DataFrame:
    """
    Build the rows of 2 sweeps of `run_all_sweeps()`, by hand.

    :return: `v_p` moves the highest `P(winner)` by 10 points, `t_r` by 1
    """
    df = pd.DataFrame(
        {
            "experiment": ["sweep_defaults"] * 4,
            "sport": ["Tennis"] * 4,
            "sweep_var": ["t_r", "t_r", "v_p", "v_p"],
            "t_r": [0.0, 0.5, 0.2, 0.2],
            "v_p": [1.5, 1.5, 0.0, 6.0],
            "max_p_winner": [0.99, 1.0, 1.0, 0.9],
            "mean_p_winner": [0.7, 0.8, 0.8, 0.5],
        }
    )
    return df


def _make_corner_rows(p: Dict[str, float], se: float) -> pd.DataFrame:
    """
    Build the rows of one corner of `run_corners()`, by hand.

    :param p: the highest `P(winner)` per serve
    :param se: the standard error of each value
    :return: one row per serve, with a mean `P(winner)` of 0.5
    """
    corners = pd.DataFrame(
        {
            "sport": "Tennis",
            "side": "deuce",
            "group": "ball=min v_p=max",
            "serve_name": list(p),
            "max_p_winner": list(p.values()),
            "max_p_winner_se": se,
            "mean_p_winner": 0.5,
        }
    )
    return corners


# #############################################################################
# Test_get_experiment_config
# #############################################################################


class Test_get_experiment_config(hunitest.TestCase):
    """
    Test `get_experiment_config()`.
    """

    def test1(self) -> None:
        """
        Test that the full runs use the defaults of the widget.
        """
        # Run test.
        config = (
            racket_sports_05_variable_sensitivity_utils.get_experiment_config(
                True
            )
        )
        # Check outputs.
        self.assertEqual(config.n_samples, 5000)
        self.assertEqual(config.sides, ("deuce", "ad"))
        self.assertEqual(config.n_random, 500)
        self.assertEqual(len(config.serve_names), 9)
        self.assertEqual(len(config.r_values), 12)
        self.assertEqual(len(config.error_factors), 9)
        self.assertEqual(config.error_n_samples, 200000)

    def test2(self) -> None:
        """
        Test that the reduced runs keep the cells of the full ones.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        # Run test.
        full = module.get_experiment_config(True)
        reduced = module.get_experiment_config(False)
        # Check outputs.
        self.assertEqual(reduced.grid_size, full.grid_size)
        self.assertLess(reduced.n_samples, full.n_samples)
        self.assertLess(reduced.n_random, full.n_random)
        self.assertLess(reduced.error_n_samples, full.error_n_samples)
        self.assertLess(set(reduced.error_factors), set(full.error_factors))
        self.assertEqual(reduced.error_min_depth_m, full.error_min_depth_m)

    def test3(self) -> None:
        """
        Test that a value that is not a bool is rejected.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.get_experiment_config(1)


# #############################################################################
# TestMapConfig
# #############################################################################


class TestMapConfig(hunitest.TestCase):
    """
    Test `MapConfig`.
    """

    def test1(self) -> None:
        """
        Test that settings cannot change: a sweep needs a new one per map.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Tennis")
        # Run test and check outputs.
        with self.assertRaises(dataclasses.FrozenInstanceError):
            map_config.v_p = 6.0

    def test2(self) -> None:
        """
        Test that an unknown sport and an unknown side are rejected.
        """
        # Run test and check outputs.
        for update in ({"sport": "Squash"}, {"side": "left"}):
            with self.subTest(update=update), self.assertRaises(AssertionError):
                _get_tiny_map_config("Tennis", **update)


# #############################################################################
# Test_get_default_map_config
# #############################################################################


class Test_get_default_map_config(hunitest.TestCase):
    """
    Test `get_default_map_config()`.
    """

    def helper(self, sport_name: str, expected: str, *, model: str = "") -> None:
        """
        Test helper for `get_default_map_config()`.

        :param sport_name: name of the sport
        :param expected: expected settings string
        :param model: name of the model, or empty for the one that runs
        """
        # Run test.
        map_config = (
            racket_sports_05_variable_sensitivity_utils.get_default_map_config(
                sport_name, model=model
            )
        )
        actual = racket_sports_05_variable_sensitivity_utils.settings_to_string(
            map_config
        )
        # Check outputs.
        self.assert_equal(actual, expected)

    def test1(self) -> None:
        """
        Test that the tennis defaults of the model before #1251 give the settings
        string of the Gdoc.
        """
        # Prepare outputs.
        expected = (
            "sport=Tennis side=deuce x1=-2.1 y1=3.2 std_x2=0.5 std_y2=1.0"
            " ball_speed=25.0 t_r=0.2 v_p=1.5 seed=1 n_x=10 n_y=15"
            " n_samples=5000"
        )
        # Run test and check outputs.
        self.helper("Tennis", expected, model="serve_landing")

    def test2(self) -> None:
        """
        Test that the pickleball defaults of the model before #1251 give the
        settings string of the Gdoc.
        """
        # Prepare outputs.
        expected = (
            "sport=Pickleball side=deuce x1=-1.5 y1=4.4 std_x2=0.5 std_y2=1.0"
            " ball_speed=12.0 t_r=0.2 v_p=1.5 seed=1 n_x=9 n_y=10"
            " n_samples=5000"
        )
        # Run test and check outputs.
        self.helper("Pickleball", expected, model="serve_landing")

    def test3(self) -> None:
        """
        Test that an unknown sport is rejected.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.get_default_map_config(
                "Squash"
            )

    def test4(self) -> None:
        """
        Test the tennis defaults of the pong model.
        """
        # Prepare outputs.
        expected = (
            "sport=Tennis side=deuce x1=-2.1 y1=3.2 std_x2=0.5 std_y2=1.0"
            " ball_speed=25.0 t_r=0.2 v_p=3.0 seed=1 n_x=10 n_y=15"
            " n_samples=5000 contact_y=12.9 t_b=0.0 c=0.6"
        )
        # Run test and check outputs.
        self.helper("Tennis", expected, model="pong")

    def test5(self) -> None:
        """
        Test the pickleball defaults of the pong model.
        """
        # Prepare outputs.
        expected = (
            "sport=Pickleball side=deuce x1=-1.5 y1=4.4 std_x2=0.5 std_y2=1.0"
            " ball_speed=12.0 t_r=0.2 v_p=3.0 seed=1 n_x=9 n_y=10"
            " n_samples=5000 contact_y=7.6 t_b=0.0 c=0.6"
        )
        # Run test and check outputs.
        self.helper("Pickleball", expected, model="pong")


# #############################################################################
# Test_get_default_settings
# #############################################################################


class Test_get_default_settings(hunitest.TestCase):
    """
    Test `get_default_settings()`.
    """

    def test1(self) -> None:
        """
        Test that the dictionary has the default settings, and that a change of
        it does not change the next one.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        # Run test.
        actual = module.get_default_settings("Tennis", n_samples=1100)
        actual_copy = module.get_default_settings("Tennis", n_samples=1100)
        actual_copy.update(v_p=6.0)
        # Check outputs.
        expected = module.get_default_map_config("Tennis", n_samples=1100)
        self.assertEqual(module.MapConfig(**actual), expected)
        self.assertEqual(
            module.get_default_settings("Tennis", n_samples=1100), actual
        )


# #############################################################################
# Test_compute_winner_heatmap_defaults
# #############################################################################


class Test_compute_winner_heatmap_defaults(hunitest.TestCase):
    """
    Test the maps of `compute_run()` at the settings of
    `get_default_map_config()`, for both models.

    The expected maps are the output of older code, written with
    `DataFrame.to_csv(index=False)`. That format keeps every digit of a float, so
    equal text means equal numbers.
    - `serve_landing`: the code before the parameters moved to one config file
      (#1250)
    - `pong`: `compute_bounce_map()` of notebook 09 with `t_b = 0`, before the
      contact point was in the notebook 01 utils (#1251)
    """

    def helper(self, sport_name: str, model: str) -> None:
        """
        Test helper that compares the default map of a sport with the saved one.

        :param sport_name: sport of the map
        :param model: name of the model
        """
        # Prepare inputs.
        map_config = (
            racket_sports_05_variable_sensitivity_utils.get_default_map_config(
                sport_name, model=model
            )
        )
        # Prepare outputs.
        file_name = os.path.join(self.get_input_dir(), "heatmap.csv")
        expected = hio.from_file(file_name)
        # Run test.
        _, heatmap = racket_sports_05_variable_sensitivity_utils.compute_run(
            map_config
        )
        actual = heatmap.to_csv(index=False)
        # Check outputs.
        self.assert_equal(actual, expected)

    def test1(self) -> None:
        """
        Test that the tennis map of the model before #1251 is exactly the saved
        one.
        """
        # Run test and check outputs.
        self.helper("Tennis", "serve_landing")

    def test2(self) -> None:
        """
        Test that the pickleball map of the model before #1251 is exactly the
        saved one.
        """
        # Run test and check outputs.
        self.helper("Pickleball", "serve_landing")

    def test3(self) -> None:
        """
        Test that the tennis map of the pong model is exactly the saved one.
        """
        # Run test and check outputs.
        self.helper("Tennis", "pong")

    def test4(self) -> None:
        """
        Test that the pickleball map of the pong model is exactly the saved one.
        """
        # Run test and check outputs.
        self.helper("Pickleball", "pong")


# #############################################################################
# Test_settings_to_string
# #############################################################################


class Test_settings_to_string(hunitest.TestCase):
    """
    Test `settings_to_string()`.
    """

    def test1(self) -> None:
        """
        Test that the settings of a run are listed in the widget's order.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Pickleball", v_p=6.0)
        # Prepare outputs.
        expected = (
            "sport=Pickleball side=deuce x1=-1.5 y1=4.4 std_x2=0.5 std_y2=1.0"
            " ball_speed=12.0 t_r=0.2 v_p=6.0 seed=1 n_x=3 n_y=4"
            " n_samples=1100 contact_y=7.6 t_b=0.0 c=0.6"
        )
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.settings_to_string(
            map_config
        )
        # Check outputs.
        self.assert_equal(actual, expected)


# #############################################################################
# Test_parse_settings_string
# #############################################################################


class Test_parse_settings_string(hunitest.TestCase):
    """
    Test `parse_settings_string()`.
    """

    def test1(self) -> None:
        """
        Test that a settings string parses back to the same settings.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Tennis", x1=-0.3, ball_speed=73.14)
        text = racket_sports_05_variable_sensitivity_utils.settings_to_string(
            map_config
        )
        # Run test.
        actual = (
            racket_sports_05_variable_sensitivity_utils.parse_settings_string(
                text
            )
        )
        # Check outputs.
        self.assertEqual(actual, map_config)

    def test2(self) -> None:
        """
        Test that a missing and an unknown setting are rejected.
        """
        # Prepare inputs.
        text = racket_sports_05_variable_sensitivity_utils.settings_to_string(
            _get_tiny_map_config("Tennis")
        )
        # Run test and check outputs.
        for bad_text in (text.replace(" seed=1", ""), text + " v_x=1.0"):
            with self.subTest(text=bad_text), self.assertRaises(AssertionError):
                racket_sports_05_variable_sensitivity_utils.parse_settings_string(
                    bad_text
                )

    def test3(self) -> None:
        """
        Test the round trip of where player 2 hits and of the second bounce, also
        with the bounce and no contact point.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        updates = [
            {"contact_y": None, "t_b": 0.0, "c": 0.6},
            {"contact_y": 12.9, "t_b": 0.0, "c": 0.6},
            {"contact_y": 12.9, "t_b": 0.7930315772835324, "c": 0.6},
            {"contact_y": None, "t_b": 0.7930315772835324, "c": 0.6},
        ]
        # Prepare outputs.
        expected_names = [13, 16, 16, 16]
        # Run test and check outputs.
        for update, n_names in zip(updates, expected_names):
            with self.subTest(update=update):
                map_config = _get_tiny_map_config("Tennis", **update)
                text = module.settings_to_string(map_config)
                self.assertEqual(len(text.split()), n_names)
                self.assertEqual(module.parse_settings_string(text), map_config)

    def test4(self) -> None:
        """
        Test that a string of the Gdoc, from before #1251, is still the map where
        player 2 hits from the serve landing and the point ends at the bounce.
        """
        # Prepare inputs.
        text = (
            "sport=Tennis side=deuce x1=-2.1 y1=3.2 std_x2=0.5 std_y2=1.0"
            " ball_speed=25.0 t_r=0.2 v_p=1.5 seed=1 n_x=10 n_y=15"
            " n_samples=5000"
        )
        # Run test.
        module = racket_sports_05_variable_sensitivity_utils
        actual = module.parse_settings_string(text)
        # Check outputs.
        self.assertIsNone(actual.contact_y)
        self.assertEqual((actual.t_b, actual.c, actual.v_p), (0.0, 0.6, 1.5))
        self.assertEqual(module.settings_to_string(actual), text)

    def test5(self) -> None:
        """
        Test that a string with only some of the 3 names is rejected: it is
        neither an old string nor a complete one.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        map_config = _get_tiny_map_config("Tennis", contact_y=12.9)
        text = module.settings_to_string(map_config)
        # Run test and check outputs.
        for name in (" contact_y=12.9", " t_b=0.0", " c=0.6"):
            with self.subTest(name=name):
                self.assertIn(name, text)
                with self.assertRaises(AssertionError) as cm:
                    module.parse_settings_string(text.replace(name, ""))
                self.assertIn("Unexpected settings", str(cm.exception))


# #############################################################################
# Test_compute_run
# #############################################################################


class Test_compute_run(hunitest.TestCase):
    """
    Test `compute_run()`.
    """

    def test1(self) -> None:
        """
        Test that the summary agrees with the map, on a map where the marked
        target is not the highest cell.
        """
        # Prepare inputs.
        # From behind the baseline no return wins at these speeds, so player 2
        # hits from the serve landing.
        map_config = _get_tiny_map_config(
            "Tennis", v_p=6.0, ball_speed=5.0, contact_y=None
        )
        # Run test.
        summary, heatmap = (
            racket_sports_05_variable_sensitivity_utils.compute_run(map_config)
        )
        # Check outputs.
        self.assertEqual(summary["n_cells"], 12)
        self.assertEqual(len(heatmap), 12)
        self.assertEqual(summary["max_p_winner"], heatmap["p_winner"].max())
        self.assertEqual(summary["mean_p_winner"], heatmap["p_winner"].mean())
        self.assertLess(summary["best_p_winner"], summary["max_p_winner"])
        self.assertGreater(summary["n_region_cells"], 0)

    def test2(self) -> None:
        """
        Test that with `v_p = 0` the map is the `P(in)` map on the same
        samples.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Tennis", v_p=0.0)
        # Run test.
        _, heatmap = racket_sports_05_variable_sensitivity_utils.compute_run(
            map_config
        )
        # Check outputs.
        np.testing.assert_array_equal(heatmap["p_winner"], heatmap["p_in"])

    def test3(self) -> None:
        """
        Test that a fault is rejected: this serve lands past the service line.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Tennis", y1=8.0)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.compute_run(map_config)

    def test4(self) -> None:
        """
        Test that a run hits from its contact point, on its own side, and uses
        its time after the bounce.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        court = racket_params.TENNIS.court
        for side, x1 in (("deuce", -2.1), ("ad", 2.1)):
            map_config = _get_tiny_map_config(
                "Tennis",
                side=side,
                x1=x1,
                v_p=3.0,
                contact_y=12.9,
                t_b=0.2,
                c=0.5,
            )
            # Prepare outputs.
            contact_xy = (
                racket_sports_01_shot_probability_utils.compute_contact_point(
                    (x1, 3.2), side, 12.9, court
                )
            )
            expected = (
                racket_sports_01_shot_probability_utils.compute_winner_heatmap(
                    contact_xy,
                    (0.5, 1.0),
                    25.0,
                    0.2,
                    3.0,
                    court,
                    3,
                    4,
                    1100,
                    1,
                    t_b_s=0.2,
                    bounce_speed_ratio=0.5,
                )
            )
            # Run test.
            _, actual = module.compute_run(map_config)
            # Check outputs.
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)


# #############################################################################
# Test_get_sweep_values
# #############################################################################


class Test_get_sweep_values(hunitest.TestCase):
    """
    Test `get_sweep_values()`.
    """

    def test1(self) -> None:
        """
        Test that the ball speeds end at the fastest ball of the sport.
        """
        # Prepare outputs.
        expected = racket_params.TENNIS.max_ball_speed_mps
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.get_sweep_values(
            "Tennis"
        )
        # Check outputs.
        self.assertEqual(actual["ball_speed"][-1], expected)
        self.assertEqual(
            sorted(actual), ["ball_speed", "std_x2", "std_y2", "t_r", "v_p"]
        )

    def test2(self) -> None:
        """
        Test that thinning a sweep keeps both of its ends.
        """
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.get_sweep_values(
            "Tennis", sweep_step=2
        )
        # Check outputs.
        self.assertEqual(actual["v_p"], [0.0, 1.0, 2.0, 3.0, 5.0, 6.0])

    def test3(self) -> None:
        """
        Test that a step of 0 is rejected.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.get_sweep_values(
                "Tennis", sweep_step=0
            )


# #############################################################################
# Test_run_sweep
# #############################################################################


class Test_run_sweep(hunitest.TestCase):
    """
    Test `run_sweep()`.
    """

    def test1(self) -> None:
        """
        Test that a faster player 1 never raises `P(winner)` of the best cell,
        since they reach a superset of the same samples.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Pickleball", ball_speed=5.0)
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.run_sweep(
            map_config, "v_p", [0.0, 3.0, 6.0], "defaults"
        )
        # Check outputs.
        self.assertEqual(
            actual["run_id"].tolist(),
            [
                "sweep_defaults_pickleball_v_p_0",
                "sweep_defaults_pickleball_v_p_3",
                "sweep_defaults_pickleball_v_p_6",
            ],
        )
        p_winner = actual["max_p_winner"].to_numpy()
        self.assertTrue(np.all(np.diff(p_winner) <= 0))
        self.assertLess(p_winner[-1], p_winner[0])

    def test2(self) -> None:
        """
        Test that the setting of each run is the swept value, and the other
        settings do not move.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Tennis")
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.run_sweep(
            map_config, "std_x2", [0.2, 2.0], "fast_p1"
        )
        # Check outputs.
        self.assertEqual(actual["std_x2"].tolist(), [0.2, 2.0])
        self.assertEqual(actual["std_y2"].tolist(), [1.0, 1.0])
        self.assertEqual(
            actual["experiment"].unique().tolist(), ["sweep_fast_p1"]
        )

    def test3(self) -> None:
        """
        Test that an unknown setting is rejected.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Tennis")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.run_sweep(
                map_config, "v_x", [1.0], "defaults"
            )


# #############################################################################
# Test_run_all_sweeps
# #############################################################################


class Test_run_all_sweeps(hunitest.TestCase):
    """
    Test `run_all_sweeps()`.
    """

    def test1(self) -> None:
        """
        Test both bases, with the `v_p` sweep only around the defaults.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.run_all_sweeps(
            config
        )
        # Check outputs.
        vars_per_base = actual.groupby("experiment")["sweep_var"].nunique()
        self.assertEqual(vars_per_base["sweep_defaults"], 5)
        self.assertEqual(vars_per_base["sweep_fast_p1"], 4)
        is_fast = actual["experiment"] == "sweep_fast_p1"
        self.assertEqual(set(actual.loc[is_fast, "v_p"]), {6.0})
        self.assertEqual(actual["n_samples"].unique().tolist(), [1100])


# #############################################################################
# Test_find_middle_cells
# #############################################################################


class Test_find_middle_cells(hunitest.TestCase):
    """
    Test `find_middle_cells()`.
    """

    def helper(self, sport_name: str, n_x: int, n_y: int, expected: str) -> None:
        """
        Check the cells of the middle on a grid.

        :param sport_name: "Tennis" or "Pickleball"
        :param n_x: grid columns, across the court
        :param n_y: grid rows, along the court
        :param expected: the centers of the cells
        """
        # Prepare inputs.
        sport = {
            "Tennis": racket_params.TENNIS,
            "Pickleball": racket_params.PICKLEBALL,
        }[sport_name]
        region = racket_sports_01_shot_probability_utils.get_striker_half_region(
            sport.court
        )
        targets = racket_scoring.make_target_grid(region, n_x, n_y)
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.find_middle_cells(
            targets, sport.court
        )
        # Check outputs: adding 0.0 turns -0.0 into 0.0.
        cells = [
            (round(x, 2) + 0.0, round(y, 2))
            for x, y in targets.loc[actual, ["x_m", "y_m"]].to_numpy().tolist()
        ]
        self.assert_equal(str(cells), expected)

    def test1(self) -> None:
        """
        Test tennis: 2 cells side by side.
        """
        self.helper("Tennis", 10, 15, "[(-0.41, -5.94), (0.41, -5.94)]")

    def test2(self) -> None:
        """
        Test pickleball: 2 cells, one behind the other.
        """
        self.helper("Pickleball", 9, 10, "[(0.0, -3.69), (0.0, -3.02)]")

    def test3(self) -> None:
        """
        Test an odd grid: the center is inside 1 cell.
        """
        self.helper("Pickleball", 3, 5, "[(0.0, -3.35)]")

    def test4(self) -> None:
        """
        Test an even grid: the center is the corner of 4 cells.
        """
        self.helper(
            "Pickleball",
            2,
            2,
            "[(-1.52, -5.03), (1.52, -5.03), (-1.52, -1.68), (1.52, -1.68)]",
        )


# #############################################################################
# Test_compare_with_middle
# #############################################################################


class Test_compare_with_middle(hunitest.TestCase):
    """
    Test `_compare_with_middle()` on a map written by hand.
    """

    def helper(
        self, min_depth_m: float, *, p_winner: Tuple[float, ...] = ()
    ) -> Dict[str, Any]:
        """
        Compare on the pickleball half, 3 columns by 4 rows.

        The rows are at 5.87, 4.19, 2.51, and 0.84 m from the net, and the center
        of the half touches the 2 middle rows of the middle column.

        :param min_depth_m: smallest distance from the net
        :param p_winner: `P(winner)` of the 12 cells, from the baseline to the
            net and from left to right; empty for a map with a clear best cell
        :return: the output of `_compare_with_middle()`
        """
        court = racket_params.PICKLEBALL.court
        region = racket_sports_01_shot_probability_utils.get_striker_half_region(
            court
        )
        heatmap = racket_scoring.make_target_grid(region, 3, 4)
        heatmap["p_winner"] = p_winner or (
            *(0.10, 0.05, 0.10),
            *(0.40, 0.20, 0.30),
            *(0.70, 0.60, 0.65),
            *(0.80, 0.90, 0.50),
        )
        heatmap["p_winner_se"] = 0.01
        module = racket_sports_05_variable_sensitivity_utils
        actual = module._compare_with_middle(heatmap, court, min_depth_m)
        return actual

    def test1(self) -> None:
        """
        Test the whole half: the best target is on the center line.
        """
        # Run test.
        actual = self.helper(0.0)
        # Check outputs.
        self.assertEqual(actual["best_p_winner"], 0.90)
        self.assertAlmostEqual(actual["off_center_m"], 0.0)
        self.assertAlmostEqual(actual["depth_m"], 0.838, places=3)
        # The middle is the best of 0.20 and 0.60.
        self.assertAlmostEqual(actual["loss_points"], 30.0)
        self.assertAlmostEqual(actual["gain_points"], 0.0)
        self.assertFalse(actual["is_middle_best"])
        self.assertEqual(actual["n_region_cells"], 1)

    def test2(self) -> None:
        """
        Test that the targets near the net do not count.
        """
        # Run test.
        actual = self.helper(2.0)
        # Check outputs.
        self.assertEqual(actual["best_p_winner"], 0.70)
        self.assertAlmostEqual(actual["off_center_m"], 2.033, places=3)
        self.assertAlmostEqual(actual["loss_points"], 10.0)
        self.assertAlmostEqual(actual["gain_points"], 10.0)

    def test3(self) -> None:
        """
        Test that the middle has no loss when it is too close to the net.
        """
        # Run test.
        actual = self.helper(5.0)
        # Check outputs.
        self.assertTrue(np.isnan(actual["loss_points"]))
        self.assertAlmostEqual(actual["gain_points"], 5.0)
        self.assertFalse(actual["is_middle_best"])

    def test4(self) -> None:
        """
        Test a middle within 2 standard errors of the best target.
        """
        # Prepare inputs.
        p_winner = (0.1,) * 6 + (0.90, 0.88, 0.5) + (0.1,) * 3
        # Run test.
        actual = self.helper(0.0, p_winner=p_winner)
        # Check outputs.
        self.assertTrue(actual["is_middle_best"])
        self.assertAlmostEqual(actual["loss_points"], 2.0)
        self.assertEqual(actual["n_region_cells"], 2)

    def test5(self) -> None:
        """
        Test that a depth with no target is rejected.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as cm:
            self.helper(6.5)
        self.assertIn("No target is 6.5 m from the net", str(cm.exception))


# #############################################################################
# Test_run_middle_loss
# #############################################################################


class Test_run_middle_loss(hunitest.TestCase):
    """
    Test `run_middle_loss()`.
    """

    def helper(self) -> pd.DataFrame:
        """
        Run 2 speeds, 2 numbers of samples, and 2 seeds on a tiny grid.

        :return: the rows of `run_middle_loss()`
        """
        racket = racket_config.get_racket_config()
        middle_loss = racket_config.MiddleLossConfig(
            v_p_mps=(1.5, 3.0),
            min_depth_m=(0.0, 3.0),
            n_samples=(1100, 1200),
            seeds=(1, 2),
        )
        racket = dataclasses.replace(
            racket,
            notebook_05=dataclasses.replace(
                racket.notebook_05, middle_loss=middle_loss
            ),
        )
        module = racket_sports_05_variable_sensitivity_utils
        with umock.patch.object(module, "_CONFIG", racket):
            losses = module.run_middle_loss(_get_tiny_config())
        return losses

    def test1(self) -> None:
        """
        Test the runs: no map twice, 9 serves, and one row per depth.
        """
        # Run test.
        actual = self.helper()
        # Check outputs: 2 speeds, then the 3 other samples and seeds at 3 m/s.
        self.assertEqual(len(actual), (2 + 3) * 9 * 2)
        keys = ["v_p", "n_samples", "seed"]
        settings = actual[keys].drop_duplicates().to_numpy().tolist()
        expected = [
            [1.5, 1200, 1],
            [3.0, 1200, 1],
            [3.0, 1100, 1],
            [3.0, 1100, 2],
            [3.0, 1200, 2],
        ]
        self.assertEqual(settings, expected)
        self.assertEqual(actual["serve_name"].nunique(), 9)

    def test2(self) -> None:
        """
        Test one row against the map of its settings.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        x1, y1 = (
            racket_config.get_racket_config()
            .get_sport("Pickleball")
            .serve.get_xy("T-deep", "deuce")
        )
        map_config = _get_tiny_map_config(
            "Pickleball", x1=x1, y1=y1, v_p=1.5, n_samples=1200
        )
        _, heatmap = module.compute_run(map_config)
        # Run test.
        losses = self.helper()
        # Check outputs.
        is_row = (
            (losses["v_p"] == 1.5)
            & (losses["serve_name"] == "T-deep")
            & (losses["min_depth_m"] == 0.0)
        )
        actual = losses[is_row].iloc[0]
        self.assertEqual(actual["best_p_winner"], heatmap["p_winner"].max())
        is_middle = module.find_middle_cells(
            heatmap, racket_params.PICKLEBALL.court
        )
        expected = 100 * (
            heatmap["p_winner"].max() - heatmap["p_winner"][is_middle].max()
        )
        self.assertEqual(actual["loss_points"], expected)


# #############################################################################
# Test_summarize_middle_loss
# #############################################################################


class Test_summarize_middle_loss(hunitest.TestCase):
    """
    Test `summarize_middle_loss()`.
    """

    def test1(self) -> None:
        """
        Test the summary of 2 serves.
        """
        # Prepare inputs.
        keys = {
            "sport": "Tennis",
            "v_p": 3.0,
            "n_samples": 5000,
            "seed": 1,
            "min_depth_m": 0.0,
        }
        row1 = {
            "best_p_winner": 0.9,
            "off_center_m": 1.0,
            "depth_m": 3.0,
            "loss_points": 1.0,
            "gain_points": 0.5,
            "is_middle_best": True,
            "n_region_cells": 20,
        }
        row2 = {**row1, "loss_points": 4.0, "is_middle_best": False}
        losses = pd.DataFrame([{**keys, **row1}, {**keys, **row2}])
        # Run test.
        module = racket_sports_05_variable_sensitivity_utils
        actual = module.summarize_middle_loss(losses)
        # Check outputs.
        self.assertEqual(len(actual), 1)
        row = actual.iloc[0]
        self.assertEqual(row["n_serves"], 2)
        self.assertEqual(row["n_middle_best"], 1)
        self.assertEqual(row["loss_points_low"], 1.0)
        self.assertEqual(row["loss_points_high"], 4.0)
        self.assertEqual(row["n_region_cells_high"], 20)

    def test2(self) -> None:
        """
        Test that no run is rejected.
        """
        # Run test and check outputs.
        module = racket_sports_05_variable_sensitivity_utils
        with self.assertRaises(AssertionError):
            module.summarize_middle_loss(pd.DataFrame())


# #############################################################################
# Test_run_error_sweep
# #############################################################################


class Test_run_error_sweep(hunitest.TestCase):
    """
    Test `run_error_sweep()`.
    """

    def test1(self) -> None:
        """
        Test the runs: both spreads grow by the same factor, for every seed, serve,
        and depth.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        # Run test.
        actual = module.run_error_sweep(_get_tiny_config())
        # Check outputs: 2 factors, 2 seeds, 9 serves, and 2 depths.
        self.assertEqual(len(actual), 2 * 2 * 9 * 2)
        keys = ["factor", "std_x2", "std_y2", "seed"]
        settings = actual[keys].drop_duplicates().to_numpy().tolist()
        expected = [
            [1.0, 0.5, 1.0, 1],
            [1.0, 0.5, 1.0, 2],
            [2.0, 1.0, 2.0, 1],
            [2.0, 1.0, 2.0, 2],
        ]
        self.assertEqual(settings, expected)
        self.assertEqual(actual["serve_name"].nunique(), 9)
        self.assertEqual(actual["min_depth_m"].unique().tolist(), [0.0, 3.0])

    def test2(self) -> None:
        """
        Test one row against the map of its settings.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        x1, y1 = (
            racket_config.get_racket_config()
            .get_sport("Pickleball")
            .serve.get_xy("T-deep", "deuce")
        )
        map_config = _get_tiny_map_config(
            "Pickleball", x1=x1, y1=y1, std_x2=1.0, std_y2=2.0, seed=2
        )
        _, heatmap = module.compute_run(map_config)
        expected = module._compare_with_middle(
            heatmap, racket_params.PICKLEBALL.court, 3.0
        )
        # Run test.
        errors = module.run_error_sweep(_get_tiny_config())
        # Check outputs.
        is_row = (
            (errors["factor"] == 2.0)
            & (errors["seed"] == 2)
            & (errors["serve_name"] == "T-deep")
            & (errors["min_depth_m"] == 3.0)
        )
        self.assertEqual(is_row.sum(), 1)
        actual = errors[is_row].iloc[0][list(expected)].to_dict()
        self.assertEqual(actual, expected)


# #############################################################################
# Test_summarize_error_sweep
# #############################################################################


class Test_summarize_error_sweep(hunitest.TestCase):
    """
    Test `summarize_error_sweep()`.
    """

    def test1(self) -> None:
        """
        Test the summary of 3 maps of one factor, and of 1 map of another.
        """
        # Prepare inputs.
        row = {
            "sport": "Pickleball",
            "factor": 1.0,
            "min_depth_m": 0.0,
            "best_p_winner": 0.9,
            "off_center_m": 1.4,
            "depth_m": 2.3,
            "loss_points": 7.0,
            "gain_points": 0.5,
            "is_middle_best": False,
            "n_region_cells": 2,
        }
        errors = pd.DataFrame(
            [
                row,
                {**row, "loss_points": 9.0},
                {**row, "loss_points": 7.5, "is_middle_best": True},
                {**row, "factor": 3.0, "off_center_m": 0.0},
            ]
        )
        # Run test.
        module = racket_sports_05_variable_sensitivity_utils
        actual = module.summarize_error_sweep(errors)
        # Check outputs.
        columns = ["factor", "n_maps", "n_middle_best", "loss_points_low"]
        columns += ["loss_points_median", "loss_points_high"]
        columns += ["off_center_m_median"]
        expected = [
            [1.0, 3, 1, 7.0, 7.5, 9.0, 1.4],
            [3.0, 1, 0, 7.0, 7.0, 7.0, 0.0],
        ]
        self.assertEqual(actual[columns].to_numpy().tolist(), expected)

    def test2(self) -> None:
        """
        Test that no run is rejected.
        """
        # Run test and check outputs.
        module = racket_sports_05_variable_sensitivity_utils
        with self.assertRaises(AssertionError):
            module.summarize_error_sweep(pd.DataFrame())


# #############################################################################
# Test_get_serves
# #############################################################################


class Test_get_serves(hunitest.TestCase):
    """
    Test `get_serves()`.
    """

    def helper(self, sport_name: str, side: str, expected: str) -> None:
        """
        Check the default serve and the deep serve at the T of a side.

        :param sport_name: "Tennis" or "Pickleball"
        :param side: "deuce" or "ad"
        :param expected: the serves, as `(name, x1, y1)`
        """
        # Prepare inputs.
        serve_names = ("body-mid", "T-deep")
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.get_serves(
            sport_name, side, serve_names
        )
        # Check outputs.
        self.assert_equal(str(actual), expected)

    def test1(self) -> None:
        """
        Test the deuce side in tennis: "body-mid" is the default serve.
        """
        # Prepare inputs.
        sport_name = "Tennis"
        side = "deuce"
        # Prepare outputs.
        expected = "[('body-mid', -2.1, 3.2), ('T-deep', -0.3, 6.1)]"
        # Run test.
        self.helper(sport_name, side, expected)

    def test2(self) -> None:
        """
        Test that the ad side in pickleball mirrors the deuce side.
        """
        # Prepare inputs.
        sport_name = "Pickleball"
        side = "ad"
        # Prepare outputs.
        expected = "[('body-mid', 1.5, 4.4), ('T-deep', 0.3, 6.4)]"
        # Run test.
        self.helper(sport_name, side, expected)

    def test3(self) -> None:
        """
        Test that an unknown side is rejected, and not read as the ad side.
        """
        # Prepare inputs.
        sport_name = "Tennis"
        side = "left"
        serve_names = ("T-deep",)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.get_serves(
                sport_name, side, serve_names
            )


# #############################################################################
# Test_run_corners
# #############################################################################


class Test_run_corners(hunitest.TestCase):
    """
    Test `run_corners()`.
    """

    def test1(self) -> None:
        """
        Test that every serve meets every ball speed and every `v_p`.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.run_corners(config)
        # Check outputs.
        self.assertEqual(len(actual), 2 * 3 * 3)
        self.assertEqual(
            sorted(actual["ball_speed"].unique()), [5.0, 12.0, 24.59]
        )
        self.assertEqual(sorted(actual["v_p"].unique()), [0.0, 3.0, 6.0])
        self.assertIn(
            "corner_pickleball_deuce_T-deep_ballmin_vpmax",
            actual["run_id"].tolist(),
        )

    def test2(self) -> None:
        """
        Test that the ad serves mirror the deuce serves.
        """
        # Prepare inputs.
        config = _get_tiny_config(sides=("deuce", "ad"), serve_names=("T-deep",))
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.run_corners(config)
        # Check outputs.
        by_side = actual.groupby("side")["x1"].unique()
        self.assertEqual(by_side["deuce"].tolist(), [-0.3])
        self.assertEqual(by_side["ad"].tolist(), [0.3])


# #############################################################################
# Test_find_best_serves
# #############################################################################


class Test_find_best_serves(hunitest.TestCase):
    """
    Test `find_best_serves()`.
    """

    def helper(self, p: Dict[str, float], se: float) -> pd.DataFrame:
        """
        Run `find_best_serves()` on one corner.

        :param p: the highest `P(winner)` per serve
        :param se: the standard error of each value
        :return: the output of `find_best_serves()`
        """
        corners = _make_corner_rows(p, se)
        actual = racket_sports_05_variable_sensitivity_utils.find_best_serves(
            corners
        )
        return actual

    def test1(self) -> None:
        """
        Test a clear best serve: the others are more than 2 SE away.
        """
        # Prepare inputs.
        p = {"T-deep": 0.1, "wide-deep": 0.5, "T-short": 0.9}
        # Run test.
        actual = self.helper(p, 0.01)
        # Check outputs.
        row = actual.iloc[0]
        self.assertEqual(row["best_serve"], "T-deep")
        self.assertEqual(row["max_p_winner"], 0.1)
        self.assertEqual(row["highest_over_serves"], 0.9)
        self.assertEqual(row["n_tied"], 1)

    def test2(self) -> None:
        """
        Test that a value within 2 SE of the difference is a tie.
        """
        # Prepare inputs.
        p = {"T-deep": 0.5, "wide-deep": 0.51, "T-short": 0.9}
        # Run test.
        actual = self.helper(p, 0.01)
        # Check outputs.
        self.assertEqual(actual.iloc[0]["n_tied"], 2)

    def test3(self) -> None:
        """
        Test that no run is rejected.
        """
        # Prepare inputs.
        corners = pd.DataFrame()
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.find_best_serves(corners)

    def test4(self) -> None:
        """
        Test that 2 serves with a highest `P(winner)` of 0 are a tie at 0.
        """
        # Prepare inputs.
        p = {"T-deep": 0.0, "wide-deep": 0.0, "T-short": 0.9}
        # Run test.
        actual = self.helper(p, 0.0)
        # Check outputs.
        row = actual.iloc[0]
        self.assertEqual(row["best_serve"], "tie at 0")
        self.assertEqual(row["max_p_winner"], 0.0)
        self.assertEqual(row["n_tied"], 2)

    def test5(self) -> None:
        """
        Test that one serve with a highest `P(winner)` of 0 is the best one.
        """
        # Prepare inputs.
        p = {"T-deep": 0.3, "wide-deep": 0.0, "T-short": 0.9}
        # Run test.
        actual = self.helper(p, 0.0)
        # Check outputs.
        self.assertEqual(actual.iloc[0]["best_serve"], "wide-deep")


# #############################################################################
# Test_run_serve_map
# #############################################################################


class Test_run_serve_map(hunitest.TestCase):
    """
    Test `run_serve_map()`.
    """

    def test1(self) -> None:
        """
        Test that the serves are the thinned grid of legal deuce serves.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.run_serve_map(
            config
        )
        # Check outputs.
        self.assertEqual(actual["x1"].unique().tolist(), [-2.8, -0.8])
        self.assertEqual(actual["y1"].unique().tolist(), [6.4, 4.4, 2.4])
        self.assertEqual(
            actual["group"].unique().tolist(), ["fast_p1_slow_ball"]
        )
        self.assertEqual(actual["v_p"].unique().tolist(), [6.0])

    def test2(self) -> None:
        """
        Test that the deep serve leaves player 2 less than the short one, in
        the corner where the serve matters, if they hit from the serve landing.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        # Run test.
        with _use_model("serve_landing"):
            actual = racket_sports_05_variable_sensitivity_utils.run_serve_map(
                config
            )
        # Check outputs.
        by_depth = actual.groupby("y1")["max_p_winner"].mean()
        self.assertLess(by_depth[6.4], by_depth[2.4])

    def test3(self) -> None:
        """
        Test that in the pong model no return wins in that corner, whatever the
        serve: player 1 has the time to reach every ball.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        # Run test.
        with _use_model("pong"):
            actual = racket_sports_05_variable_sensitivity_utils.run_serve_map(
                config
            )
        # Check outputs.
        self.assertEqual(actual["max_p_winner"].unique().tolist(), [0.0])


# #############################################################################
# Test_check_ratio_invariance
# #############################################################################


class Test_check_ratio_invariance(hunitest.TestCase):
    """
    Test `check_ratio_invariance()`.
    """

    def helper(self, sport_name: str, k: float, **update: Any) -> Dict[str, Any]:
        """
        Run the check where player 1 reaches many landing points, but not all.

        :param sport_name: name of the sport
        :param k: the factor of both speeds
        :param update: settings to change; by default player 2 hits from the
            serve landing, with a fast player 1 and a slow ball
        :return: the output of `check_ratio_invariance()`
        """
        settings = {"v_p": 6.0, "ball_speed": 5.0, "contact_y": None, **update}
        map_config = _get_tiny_map_config(sport_name, **settings)
        actual: Dict[str, Any] = (
            racket_sports_05_variable_sensitivity_utils.check_ratio_invariance(
                map_config, k
            )
        )
        return actual

    def test1(self) -> None:
        """
        Test the exact invariance at `t_r = 0`, cell by cell, in tennis.
        """
        # Run test.
        actual = self.helper("Tennis", 2.0, t_r=0.0)
        # Check outputs.
        self.assertEqual(actual["max_diff"], 0.0)
        # The reach rule is exercised: a difference could show.
        self.assertGreater(actual["mean_p_reached"], 0.01)

    def test2(self) -> None:
        """
        Test the exact invariance at `t_r = 0` in pickleball, for a factor that
        is not a power of 2.
        """
        # Run test.
        actual = self.helper("Pickleball", 3.7, t_r=0.0)
        # Check outputs.
        self.assertEqual(actual["max_diff"], 0.0)
        self.assertGreater(actual["mean_p_reached"], 0.01)

    def test3(self) -> None:
        """
        Test the planted failure: at `t_r > 0` the same scaling changes the map
        cell by cell, since the reaction distance `v_p * t_r` changes.
        """
        # Run test.
        actual = self.helper("Pickleball", 2.0, t_r=0.2)
        # Check outputs.
        self.assertGreater(actual["max_diff"], 0.1)
        self.assertGreater(actual["max_diff_p_winner"], 0.1)

    def test4(self) -> None:
        """
        Test the invariance from the contact point of the pong model, at its
        speeds: exact at `t_r = 0`, and lost at `t_r > 0`.
        """
        for sport_name, contact_y, ball_speed in (
            ("Tennis", 12.9, 25.0),
            ("Pickleball", 7.6, 12.0),
        ):
            with self.subTest(sport=sport_name):
                settings = {
                    "v_p": 3.0,
                    "ball_speed": ball_speed,
                    "contact_y": contact_y,
                }
                # Run test.
                exact = self.helper(sport_name, 3.7, t_r=0.0, **settings)
                lost = self.helper(sport_name, 3.7, t_r=0.2, **settings)
                # Check outputs.
                self.assertEqual(exact["max_diff"], 0.0)
                self.assertGreater(exact["mean_p_reached"], 0.05)
                self.assertLess(exact["mean_p_reached"], 0.95)
                self.assertGreater(lost["max_diff"], 0.1)

    def test5(self) -> None:
        """
        Test the planted failure with the second bounce: the time after the
        bounce does not scale with the speeds, so the map changes even at
        `t_r = 0`.
        """
        # Run test.
        actual = self.helper(
            "Tennis",
            2.0,
            t_r=0.0,
            v_p=3.0,
            ball_speed=25.0,
            contact_y=12.9,
            t_b=0.2,
        )
        # Check outputs.
        self.assertGreater(actual["max_diff"], 0.1)

    def test6(self) -> None:
        """
        Test that a factor that is not positive is rejected.
        """
        # Prepare inputs.
        map_config = _get_tiny_map_config("Tennis", t_r=0.0)
        # Run test and check outputs.
        for k in (0.0, -1.0, float("nan")):
            with self.subTest(k=k), self.assertRaises(AssertionError):
                racket_sports_05_variable_sensitivity_utils.check_ratio_invariance(
                    map_config, k
                )


# #############################################################################
# Test_run_ratio_checks
# #############################################################################


class Test_run_ratio_checks(hunitest.TestCase):
    """
    Test `run_ratio_checks()`.
    """

    def test1(self) -> None:
        """
        Test that the 5 settings give identical maps at `t_r = 0`.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.run_ratio_checks(
            config
        )
        # Check outputs.
        self.assertEqual(
            actual["setting"].tolist(),
            [
                "defaults",
                "v_p_6",
                "slow_ball_fast_p1",
                "T_deep_mid",
                "wide_short_slow",
            ],
        )
        self.assertEqual(actual["max_diff"].max(), 0.0)


# #############################################################################
# Test_run_random_ratio_checks
# #############################################################################


class Test_run_random_ratio_checks(hunitest.TestCase):
    """
    Test `run_random_ratio_checks()`.
    """

    def test1(self) -> None:
        """
        Test that the first draw is the first row of the saved 500 runs of
        #789, so a full run repeats them; in the pong model the same draw also
        has the contact point.
        """
        # Prepare inputs.
        config = _get_tiny_config(n_random=1)
        # Prepare outputs.
        expected = (
            "sport=Pickleball side=deuce x1=-1.7 y1=4.3 std_x2=0.6 std_y2=0.1"
            " ball_speed=6.62 t_r=0.0 v_p=3.7 seed=9 n_x=4 n_y=5"
            " n_samples=2000"
        )
        expected_by_model = {
            "serve_landing": expected,
            "pong": f"{expected} contact_y=7.6 t_b=0.0 c=0.6",
        }
        for model, settings in expected_by_model.items():
            with self.subTest(model=model):
                # Run test.
                with _use_model(model):
                    actual = racket_sports_05_variable_sensitivity_utils.run_random_ratio_checks(
                        config
                    )
                # Check outputs.
                self.assert_equal(actual.iloc[0]["settings"], settings)

    def test2(self) -> None:
        """
        Test that the maps are identical at random settings and factors.
        """
        # Prepare inputs.
        config = _get_tiny_config(n_random=3)
        # Run test.
        actual = (
            racket_sports_05_variable_sensitivity_utils.run_random_ratio_checks(
                config
            )
        )
        # Check outputs.
        self.assertEqual(len(actual), 3)
        self.assertEqual(actual["max_diff"].max(), 0.0)


# #############################################################################
# Test_run_speed_grid
# #############################################################################


class Test_run_speed_grid(hunitest.TestCase):
    """
    Test `run_speed_grid()`.
    """

    def test1(self) -> None:
        """
        Test one row and one map per `r` x `v_p` x `t_r`.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        # Run test.
        grid, p_winner_maps = (
            racket_sports_05_variable_sensitivity_utils.run_speed_grid(config)
        )
        # Check outputs.
        self.assertEqual(len(grid), 2 * 3 * 3)
        self.assertEqual(sorted(p_winner_maps), grid["run_id"].tolist())
        self.assertEqual(len(p_winner_maps[0]), 12)
        np.testing.assert_allclose(grid["v_p"] / grid["ball_speed"], grid["r"])


# #############################################################################
# Test_summarize_ratio_collapse
# #############################################################################


class Test_summarize_ratio_collapse(hunitest.TestCase):
    """
    Test `summarize_ratio_collapse()`.
    """

    def test1(self) -> None:
        """
        Test one curve per ratio at `t_r = 0`, and the planted failure at
        `t_r > 0`.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        module = racket_sports_05_variable_sensitivity_utils
        grid, p_winner_maps = module.run_speed_grid(config)
        # Run test.
        actual = module.summarize_ratio_collapse(grid, p_winner_maps)
        # Check outputs.
        self.assertEqual(actual["t_r"].tolist(), [0.0, 0.2, 0.25])
        at_zero = actual.iloc[0]
        self.assertEqual(at_zero["max_p_winner_spread"], 0.0)
        self.assertEqual(at_zero["mean_p_winner_spread"], 0.0)
        self.assertEqual(at_zero["max_cell_diff"], 0.0)
        self.assertGreater(actual.iloc[1]["max_cell_diff"], 0.05)
        self.assertGreater(actual.iloc[2]["max_cell_diff"], 0.05)


# #############################################################################
# Test_compare_reaction_time
# #############################################################################


class Test_compare_reaction_time(hunitest.TestCase):
    """
    Test `compare_reaction_time()`.
    """

    def test1(self) -> None:
        """
        Test that a reaction time never lowers `P(winner)`: it only shrinks
        player 1's reach.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        module = racket_sports_05_variable_sensitivity_utils
        grid, p_winner_maps = module.run_speed_grid(config)
        # Run test.
        actual = module.compare_reaction_time(grid, p_winner_maps)
        # Check outputs.
        self.assertEqual(len(actual), 2 * 3 * 2)
        self.assertLessEqual(actual["d_best"].max(), 0.0)
        self.assertLess(actual["d_mean"].max(), 0.0)
        self.assertEqual(sorted(actual["t_r"].unique()), [0.2, 0.25])

    def test2(self) -> None:
        """
        Test the ball speeds within the widget's range: 1.5 m/s with `r = 0.3`
        is a 5 m/s ball, and with `r = 0.6` a 2.5 m/s ball.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        module = racket_sports_05_variable_sensitivity_utils
        grid, p_winner_maps = module.run_speed_grid(config)
        # Run test.
        actual = module.compare_reaction_time(grid, p_winner_maps)
        # Check outputs.
        rows = actual[actual["v_p"] == 1.5].set_index("r")
        self.assertTrue(bool(rows.loc[0.3, "in_domain"].all()))
        self.assertFalse(bool(rows.loc[0.6, "in_domain"].any()))

    def test3(self) -> None:
        """
        Test that a grid without `t_r = 0` is rejected.
        """
        # Prepare inputs.
        grid = pd.DataFrame({"t_r": [0.2]})
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.compare_reaction_time(
                grid, {}
            )


# #############################################################################
# Test_summarize_reaction_time
# #############################################################################


class Test_summarize_reaction_time(hunitest.TestCase):
    """
    Test `summarize_reaction_time()`.
    """

    def test1(self) -> None:
        """
        Test the largest change, within the widget's ball speeds only.
        """
        # Prepare inputs.
        comparison = pd.DataFrame(
            {
                "sport": ["Tennis"] * 3,
                "v_p": [1.5] * 3,
                "t_r": [0.2] * 3,
                "d_best": [-0.01, -0.02, -0.5],
                "d_mean": [-0.03, -0.01, -0.5],
                "d_region": [-1, 2, 9],
                "d_centroid_m": [0.1, 0.2, 9.0],
                "max_cell_diff": [0.1, 0.05, 0.9],
                "in_domain": [True, True, False],
            }
        )
        # Run test.
        actual = (
            racket_sports_05_variable_sensitivity_utils.summarize_reaction_time(
                comparison
            )
        )
        # Check outputs.
        self.assertEqual(len(actual), 1)
        row = actual.iloc[0]
        self.assertAlmostEqual(row["best_points"], 2.0)
        self.assertAlmostEqual(row["mean_points"], 3.0)
        self.assertEqual(row["region_cells"], 2)
        self.assertEqual(row["centroid_m"], 0.2)
        self.assertEqual(row["max_cell_diff"], 0.1)


# #############################################################################
# Test_summarize_sensitivity
# #############################################################################


class Test_summarize_sensitivity(hunitest.TestCase):
    """
    Test `summarize_sensitivity()`.
    """

    def test1(self) -> None:
        """
        Test the ranges, with the setting that moves the most first.
        """
        # Prepare inputs.
        sweeps = _make_sweep_rows()
        # Run test.
        actual = (
            racket_sports_05_variable_sensitivity_utils.summarize_sensitivity(
                sweeps
            )
        )
        # Check outputs.
        self.assertEqual(actual["setting"].tolist(), ["v_p", "t_r"])
        np.testing.assert_allclose(actual["best_range_points"], [10.0, 1.0])
        np.testing.assert_allclose(actual["mean_range_points"], [30.0, 10.0])
        self.assertEqual(actual.iloc[0]["best_low"], 0.9)
        self.assertEqual(actual.iloc[0]["best_high"], 1.0)


# #############################################################################
# Test_format_ties_at_0
# #############################################################################


class Test_format_ties_at_0(hunitest.TestCase):
    """
    Test `format_ties_at_0()`.
    """

    def test1(self) -> None:
        """
        Test that only an exact 0 is a tie, and not a small value.
        """
        # Prepare inputs.
        table = pd.DataFrame(
            {"best_low": [0.0, 0.0004, 0.87161], "other": [0.0, 1.23456, 2.0]}
        )
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.format_ties_at_0(
            table, "best_low"
        )
        # Check outputs.
        self.assertEqual(actual["best_low"].tolist(), ["tie at 0", 0.0, 0.872])
        self.assertEqual(actual["other"].tolist(), [0.0, 1.235, 2.0])
        # The input does not change.
        self.assertEqual(table["best_low"].tolist(), [0.0, 0.0004, 0.87161])

    def test2(self) -> None:
        """
        Test that a table with no 0 is only rounded.
        """
        # Prepare inputs.
        table = pd.DataFrame({"best_low": [0.51234, 1.0]})
        # Run test.
        actual = racket_sports_05_variable_sensitivity_utils.format_ties_at_0(
            table, "best_low"
        )
        # Check outputs.
        pd.testing.assert_frame_equal(actual, table.round(3))


# #############################################################################
# Test_get_figure_data_dir
# #############################################################################


class Test_get_figure_data_dir(hunitest.TestCase):
    """
    Test `get_figure_data_dir()`.
    """

    def helper(self, model: str, out_dir: str) -> str:
        """
        Get the directory for a model.

        :param model: name of the model that runs
        :param out_dir: value of `RACKET_OUTPUT_DIR`; empty for none
        :return: the directory
        """
        module = racket_sports_05_variable_sensitivity_utils
        config = dataclasses.replace(
            racket_config.get_racket_config(), model=model
        )
        env = {"RACKET_OUTPUT_DIR": out_dir}
        with (
            umock.patch.object(module, "_CONFIG", config),
            umock.patch.dict(os.environ, env),
        ):
            actual: str = module.get_figure_data_dir()
        return actual

    def test1(self) -> None:
        """
        Test that the model of the paper writes in the directory of the paper,
        whatever `RACKET_OUTPUT_DIR` is.
        """
        # Prepare outputs.
        expected = racket_sports_05_variable_sensitivity_utils.PAPER_FIGURES_DIR
        # Run test and check outputs.
        for out_dir in ("", self.get_scratch_space()):
            with self.subTest(out_dir=out_dir):
                self.assertEqual(self.helper("pong", out_dir), expected)

    def test2(self) -> None:
        """
        Test that another model writes in `RACKET_OUTPUT_DIR`.
        """
        # Prepare inputs.
        out_dir = self.get_scratch_space()
        # Run test and check outputs.
        self.assertEqual(self.helper("serve_landing", out_dir), out_dir)

    def test3(self) -> None:
        """
        Test that another model fails with no directory, with one that does not
        exist, and with the one of the paper.
        """
        # Prepare inputs.
        paper_dir = racket_sports_05_variable_sensitivity_utils.PAPER_FIGURES_DIR
        inputs = [
            ("", "set RACKET_OUTPUT_DIR to save its data"),
            (os.path.join(self.get_scratch_space(), "missing"), "missing"),
            (paper_dir, "Only the model of the paper"),
            (os.path.realpath(paper_dir), "Only the model of the paper"),
        ]
        # Run test and check outputs.
        for out_dir, expected in inputs:
            with self.subTest(out_dir=out_dir):
                with self.assertRaises(AssertionError) as cm:
                    self.helper("serve_landing", out_dir)
                self.assertIn(expected, str(cm.exception))


# #############################################################################
# Test_save_paper_figure_data
# #############################################################################


class Test_save_paper_figure_data(hunitest.TestCase):
    """
    Test `save_paper_figure_data()`.
    """

    def helper(self, out_dir: str) -> Dict[str, str]:
        """
        Save small tables written by hand.

        :param out_dir: where to save the files
        :return: the path of each file, per name
        """
        sweeps = pd.concat(
            [
                _make_sweep_rows(),
                _make_sweep_rows().assign(experiment="sweep_fast_p1"),
            ]
        )
        serve_map = pd.DataFrame(
            {
                "sport": ["Tennis", "Tennis"],
                "group": ["defaults", "fast_p1_slow_ball"],
                "x1": [-0.3, -0.3],
                "y1": [6.1, 6.1],
                "max_p_winner": [1.0, 0.8164],
            }
        )
        # Only the third row is in the main table: most samples, first seed, and
        # the whole half.
        middle_loss = pd.DataFrame(
            {
                "sport": "Tennis",
                "v_p": 3.0,
                "n_samples": [5000, 20000, 20000, 20000],
                "seed": [1, 2, 1, 1],
                "min_depth_m": [0.0, 0.0, 0.0, 3.0],
                "loss_points_low": [1.0, 2.0, 0.010000000000010001, 4.0],
                "loss_points_high": [5.0, 6.0, 7.0, 8.0],
            }
        )
        ranges = {
            f"{column}_{name}": [value]
            for column, value in (
                ("loss_points", 7.5),
                ("gain_points", 1.0),
                ("off_center_m", 1.4),
                ("depth_m", 2.3),
            )
            for name in ("low", "median", "high")
        }
        error_sweep = pd.DataFrame(
            {
                "sport": ["Pickleball"],
                "min_depth_m": [0.0],
                "factor": [1.0],
                **ranges,
            }
        )
        module = racket_sports_05_variable_sensitivity_utils
        paths: Dict[str, str] = module.save_paper_figure_data(
            sweeps, serve_map, middle_loss, error_sweep, out_dir
        )
        return paths

    def test1(self) -> None:
        """
        Test that each file holds only the rows of its figure.
        """
        # Run test.
        paths = self.helper(self.get_scratch_space())
        # Check outputs.
        sweep_df = pd.read_csv(paths["sweeps"])
        self.assertEqual(len(sweep_df), 4)
        self.assertEqual(sweep_df["value"].tolist(), [0.0, 0.5, 0.0, 6.0])
        serve_df = pd.read_csv(paths["serve_depth"])
        self.assertEqual(serve_df["max_p_winner"].tolist(), [0.8164])
        actual = hio.from_file(paths["middle_loss"])
        expected = """
        sport,v_p,loss_points_low,loss_points_high
        Tennis,3.0,0.01,7.0
        """
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)
        error_df = pd.read_csv(paths["error_sweep"])
        self.assertEqual(error_df["loss_points_median"].tolist(), [7.5])
        self.assertNotIn("gain_points_median", error_df.columns)

    def test2(self) -> None:
        """
        Test that a directory that does not exist is rejected.
        """
        # Prepare inputs.
        out_dir = os.path.join(self.get_scratch_space(), "missing")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self.helper(out_dir)

    def test3(self) -> None:
        """
        Test that the serve map of the paper stays as it is.
        """
        # Prepare inputs.
        out_dir = self.get_scratch_space()
        path = os.path.join(out_dir, "variable_sensitivity_serve_depth.csv")
        hio.to_file(path, "old")
        module = racket_sports_05_variable_sensitivity_utils
        # Run test.
        with umock.patch.object(module, "PAPER_FIGURES_DIR", out_dir):
            paths = self.helper(out_dir)
        # Check outputs.
        self.assertEqual(sorted(paths), ["error_sweep", "middle_loss", "sweeps"])
        self.assertEqual(hio.from_file(path), "old")


# #############################################################################
# Test_plot_sweeps
# #############################################################################


class Test_plot_sweeps(hunitest.TestCase):
    """
    Test `plot_sweeps()`.
    """

    def test1(self) -> None:
        """
        Test one row per swept setting, with 3 panels each.
        """
        # Prepare inputs.
        module = racket_sports_05_variable_sensitivity_utils
        map_config = _get_tiny_map_config("Pickleball")
        sweeps = pd.concat(
            [
                module.run_sweep(map_config, "v_p", [0.0, 6.0], "defaults"),
                module.run_sweep(map_config, "t_r", [0.0, 1.0], "defaults"),
            ]
        )
        # Run test.
        fig = module.plot_sweeps(sweeps, "sweep_defaults")
        # Check outputs.
        self.assertEqual(len(fig.axes), 2 * 3)
        line = fig.axes[0].get_lines()[-1]
        self.assertEqual(line.get_xdata().tolist(), [0.0, 6.0])
        plt.close("all")

    def test2(self) -> None:
        """
        Test that an experiment without runs is rejected.
        """
        # Prepare inputs.
        sweeps = _make_sweep_rows()
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.plot_sweeps(
                sweeps, "sweep_fast_p1"
            )


# #############################################################################
# Test_plot_montage
# #############################################################################


class Test_plot_montage(hunitest.TestCase):
    """
    Test `plot_montage()`.
    """

    def test1(self) -> None:
        """
        Test one map and one colorbar per panel, cropped to player 1's half.
        """
        # Prepare inputs.
        map_configs = [
            _get_tiny_map_config("Pickleball", v_p=0.0),
            _get_tiny_map_config("Pickleball", v_p=6.0),
        ]
        # Run test.
        fig = racket_sports_05_variable_sensitivity_utils.plot_montage(
            map_configs, ["v_p = 0", "v_p = 6"], "v_p sweep"
        )
        # Check outputs.
        self.assertEqual(len(fig.axes), 2 + 2)
        self.assertIn("v_p = 6", fig.axes[1].get_title())
        self.assertEqual(fig.axes[0].get_ylim()[1], 1.0)
        plt.close("all")

    def test2(self) -> None:
        """
        Test that a missing title is rejected.
        """
        # Prepare inputs.
        map_configs = [_get_tiny_map_config("Tennis")] * 2
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.plot_montage(
                map_configs, ["one"], "title"
            )

    def test3(self) -> None:
        """
        Test that a map where every target is at 0 has no star and says so.
        """
        # Prepare inputs: at 6 m/s player 1 reaches every ball of 5 m/s.
        map_configs = [
            _get_tiny_map_config("Tennis", v_p=6.0, ball_speed=ball_speed)
            for ball_speed in (5.0, 25.0)
        ]
        # Run test.
        fig = racket_sports_05_variable_sensitivity_utils.plot_montage(
            map_configs, ["slow", "default"], "ball speed sweep"
        )
        # Check outputs.
        n_stars = [
            sum(line.get_marker() == "*" for line in ax.get_lines())
            for ax in fig.axes[:2]
        ]
        self.assertEqual(n_stars, [0, 1])
        self.assertEqual(
            fig.axes[0].get_title(), "slow\ntie at 0, no best target"
        )
        self.assertIn("default\nbest ", fig.axes[1].get_title())
        plt.close("all")


# #############################################################################
# Test_plot_serve_table
# #############################################################################


class Test_plot_serve_table(hunitest.TestCase):
    """
    Test `plot_serve_table()`.
    """

    def helper(self, p: Dict[str, float], se: float) -> plt.Figure:
        """
        Plot one row of the table.

        :param p: the highest `P(winner)` per serve
        :param se: the standard error of each value
        :return: the figure
        """
        corners = _make_corner_rows(p, se)
        fig = racket_sports_05_variable_sensitivity_utils.plot_serve_table(
            corners, "Tennis"
        )
        return fig

    def test1(self) -> None:
        """
        Test that only a serve lower than the highest by more than 2 SE of the
        difference gets a box.
        """
        # Prepare inputs.
        p = {"wide-deep": 0.5, "T-deep": 0.995, "T-short": 1.0}
        # Run test.
        fig = self.helper(p, 0.002)
        # Check outputs.
        boxes = [
            patch
            for patch in fig.axes[0].patches
            if isinstance(patch, mpatches.Rectangle)
        ]
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].get_x(), -0.5)
        plt.close("all")

    def test2(self) -> None:
        """
        Test that a tie within noise has no box, and that each cell shows both
        numbers.
        """
        # Prepare inputs.
        p = {"wide-deep": 0.999, "T-deep": 1.0}
        # Run test.
        fig = self.helper(p, 0.002)
        # Check outputs.
        self.assertEqual(len(fig.axes[0].patches), 0)
        texts = [text.get_text() for text in fig.axes[0].texts]
        self.assertEqual(texts, ["0.999", "mean 0.500", "1.000", "mean 0.500"])
        plt.close("all")

    def test3(self) -> None:
        """
        Test that the table uses the colormap of `plot_winner_heatmap()`.
        """
        # Prepare outputs.
        expected = racket_sports_01_shot_probability_utils.HEATMAP_CMAP
        # Run test.
        fig = self.helper({"wide-deep": 0.5, "T-deep": 1.0}, 0.002)
        # Check outputs.
        self.assert_equal(fig.axes[0].images[0].get_cmap().name, expected)
        plt.close("all")

    def test4(self) -> None:
        """
        Test that a serve with a highest `P(winner)` of 0 says so, with no box.
        """
        # Run test.
        fig = self.helper({"wide-deep": 0.0, "T-deep": 0.0}, 0.0)
        # Check outputs.
        self.assertEqual(len(fig.axes[0].patches), 0)
        texts = [text.get_text() for text in fig.axes[0].texts]
        self.assertEqual(
            texts, ["tie at 0", "mean 0.500", "tie at 0", "mean 0.500"]
        )
        plt.close("all")


# #############################################################################
# Test_plot_serve_maps
# #############################################################################


class Test_plot_serve_maps(hunitest.TestCase):
    """
    Test `plot_serve_maps()`.
    """

    def test1(self) -> None:
        """
        Test one panel with a fixed scale from 0 to 1, and one shared colorbar.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        module = racket_sports_05_variable_sensitivity_utils
        serve_map = module.run_serve_map(config)
        # Run test.
        fig = module.plot_serve_maps(serve_map)
        # Check outputs.
        self.assertEqual(len(fig.axes), 1 + 1)
        mesh = fig.axes[0].collections[0]
        self.assertEqual(mesh.get_clim(), (0.0, 1.0))
        self.assertIn("min", fig.axes[0].get_title())
        plt.close("all")

    def helper(self, values: Tuple[float, ...]) -> plt.Figure:
        """
        Plot the map of 4 serves in 2 groups, the first one all at 0.

        :param values: the highest `P(winner)` of the 4 serves of the second
            group; empty to plot only the first one
        :return: the figure
        """
        groups = {"slow_ball": (0.0,) * 4}
        if values:
            groups["defaults"] = values
        serve_map = pd.DataFrame(
            [
                {
                    "sport": "Pickleball",
                    "group": group,
                    "ball_speed": 5.0,
                    "v_p": 6.0,
                    "x1": x1,
                    "y1": y1,
                    "max_p_winner": value,
                }
                for group, group_values in groups.items()
                for (x1, y1), value in zip(
                    ((-2.0, 3.0), (-1.0, 3.0), (-2.0, 4.0), (-1.0, 4.0)),
                    group_values,
                )
            ]
        )
        module = racket_sports_05_variable_sensitivity_utils
        fig = module.plot_serve_maps(serve_map)
        return fig

    def test2(self) -> None:
        """
        Test that a tie at 0 has no marker, and that the legend is the one of
        the panel with a marker.
        """
        # Run test.
        fig = self.helper((0.9, 0.8, 0.0, 0.7))
        # Check outputs.
        n_markers = [
            sum(line.get_marker() == "v" for line in ax.get_lines())
            for ax in fig.axes[:2]
        ]
        self.assertEqual(n_markers, [0, 1])
        self.assertIn("tie at 0 for 4 of 4 serves", fig.axes[0].get_title())
        self.assertIn("min 0.000 at (-2, 4)", fig.axes[1].get_title())
        labels = [text.get_text() for text in fig.legends[0].get_texts()]
        self.assertEqual(labels, ["best serve for player 1"])
        plt.close("all")

    def test3(self) -> None:
        """
        Test that there is no legend if every panel is a tie at 0.
        """
        # Run test.
        fig = self.helper(())
        # Check outputs.
        self.assertEqual(len(fig.legends), 0)
        plt.close("all")


# #############################################################################
# Test_plot_ratio_collapse
# #############################################################################


class Test_plot_ratio_collapse(hunitest.TestCase):
    """
    Test `plot_ratio_collapse()`.
    """

    def test1(self) -> None:
        """
        Test that the 3 speed pairs draw one curve at `t_r = 0` but not at
        `t_r = 0.2` s.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        module = racket_sports_05_variable_sensitivity_utils
        grid, _ = module.run_speed_grid(config)
        # Run test.
        fig = module.plot_ratio_collapse(grid, "Pickleball")
        # Check outputs.
        self.assertEqual(len(fig.axes), 6)
        # The 3rd panel of each row is the mean `P(winner)`.
        lines_t0 = [line.get_ydata() for line in fig.axes[2].get_lines()]
        lines_t2 = [line.get_ydata() for line in fig.axes[5].get_lines()]
        self.assertEqual(len(lines_t0), 3)
        np.testing.assert_array_equal(lines_t0[0], lines_t0[2])
        self.assertFalse(np.array_equal(lines_t2[0], lines_t2[2]))
        plt.close("all")


# #############################################################################
# Test_plot_reaction_time
# #############################################################################


class Test_plot_reaction_time(hunitest.TestCase):
    """
    Test `plot_reaction_time()`.
    """

    def test1(self) -> None:
        """
        Test 3 panels per sport and one line per reaction time.
        """
        # Prepare inputs.
        config = _get_tiny_config()
        module = racket_sports_05_variable_sensitivity_utils
        grid, _ = module.run_speed_grid(config)
        # Run test.
        fig = module.plot_reaction_time(grid, 1.5)
        # Check outputs.
        self.assertEqual(len(fig.axes), 3)
        self.assertEqual(len(fig.axes[0].get_lines()), 3)
        plt.close("all")

    def test2(self) -> None:
        """
        Test that a `v_p` outside the grid is rejected.
        """
        # Prepare inputs.
        grid = pd.DataFrame({"v_p": [1.5]})
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            racket_sports_05_variable_sensitivity_utils.plot_reaction_time(
                grid, 3.0
            )
