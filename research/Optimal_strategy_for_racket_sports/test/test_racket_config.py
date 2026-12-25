"""
Tests for racket_config module.

Import as:

import research.Optimal_strategy_for_racket_sports.test.test_racket_config as rosfrsttrco
"""

import dataclasses
import logging
import os

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hunit_test as hunitest

from research.Optimal_strategy_for_racket_sports import racket_config

_LOG = logging.getLogger(__name__)


def _load_changed_config(
    scratch_dir: str, old: str, new: str
) -> racket_config.RacketConfig:
    """
    Change `racket_config.yaml` and load the result.

    :param scratch_dir: directory for the changed file
    :param old: text of the file to replace, the first time it appears
    :param new: the new text
    :return: the parameters of the changed file
    """
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = hio.from_file(os.path.join(project_dir, "racket_config.yaml"))
    hdbg.dassert_in(old, text)
    file_name = os.path.join(scratch_dir, "config.yaml")
    hio.to_file(file_name, text.replace(old, new, 1))
    config = racket_config.load_racket_config(file_name=file_name)
    return config


# #############################################################################
# Test_load_racket_config1
# #############################################################################


class Test_load_racket_config1(hunitest.TestCase):
    """
    Test `load_racket_config()` on `racket_config.yaml`.
    """

    def test1(self) -> None:
        """
        Test that the file is correct, and one value of each kind.
        """
        # Run test.
        config = racket_config.load_racket_config()
        # Check outputs.
        self.assertEqual(
            [sport.name for sport in config.sports], ["Tennis", "Pickleball"]
        )
        self.assertEqual(config.sports[0].court.length_m, 23.77)
        self.assertEqual(config.map_defaults.serve_name, "body-mid")
        self.assertEqual(config.notebook_06.policy, "MlpPolicy")

    def test2(self) -> None:
        """
        Test that nothing in the parameters can change.
        """
        # Run test.
        config = racket_config.load_racket_config()
        # Check outputs.
        with self.assertRaises(dataclasses.FrozenInstanceError):
            config.player.move_speed_mps = 2.0
        # Only tuples of values that cannot change have a hash.
        self.assertIsInstance(hash(config), int)

    def test3(self) -> None:
        """
        Test that a reduced run has the values of the full run that it does not
        list, and exactly the variants that it lists.
        """
        # Run test.
        config = racket_config.load_racket_config()
        # Check outputs.
        full = config.notebook_07.full
        reduced = config.notebook_07.reduced
        self.assertEqual(reduced.scaling_a_values, full.scaling_a_values)
        self.assertEqual(reduced.n_samples, 2000)
        self.assertEqual(len(full.variants), 11)
        self.assertEqual(len(reduced.variants), 8)

    def test4(self) -> None:
        """
        Test that a key in `reduced` replaces the whole value of `full`: with
        one variant left in `variants`, only that variant runs.
        """
        # Prepare inputs: keep the base in the reduced run of notebook 07.
        old = """      base:
        a_values: *a_halves
      knee:
        a_values: *a_one
      parabola:
        a_values: *a_one
      one_sided_parabola:
        a_values: *a_one
      a_x_eq_a_y:
        a_values: *a_one
      std0_half:
        a_values: *a_one
      std0_double:
        a_values: *a_one
      v_p_3.0:
        a_values: *a_one
"""
        new = """      base:
        a_values: *a_halves
"""
        # Run test.
        config = _load_changed_config(self.get_scratch_space(), old, new)
        # Check outputs.
        reduced = config.notebook_07.reduced
        self.assertEqual(
            [variant.name for variant in reduced.variants], ["base"]
        )
        self.assertEqual(reduced.variants[0].a_values, (0.0, 0.5, 1.0))
        self.assertEqual(len(config.notebook_07.full.variants), 11)


# #############################################################################
# Test_load_racket_config2
# #############################################################################


class Test_load_racket_config2(hunitest.TestCase):
    """
    Test that `load_racket_config()` rejects values that make no sense.
    """

    def helper(self, old: str, new: str, expected: str) -> None:
        """
        Test helper that changes `racket_config.yaml` and checks the error.

        :param old: text of the file to replace, the first time it appears
        :param new: text with the mistake
        :param expected: part of the error message
        """
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            _load_changed_config(self.get_scratch_space(), old, new)
        # Check outputs.
        self.assertIn(expected, str(cm.exception))

    def test1(self) -> None:
        """
        Test a number out of its range.
        """
        self.helper("23.77", "-23.77", "length_m must be positive")
        self.helper("value: 0.2,", "value: -0.2,", "reaction_time_s must not")

    def test2(self) -> None:
        """
        Test a sweep that goes back.
        """
        self.helper("[0.0, 0.5, 1.0, 1.5,", "[0.0, 1.0, 0.5, 1.5,", "sweep_v_p")

    def test3(self) -> None:
        """
        Test names that no section defines.
        """
        self.helper("[Tennis, Pickleball]", "[Tennis, Padel]", "Unknown sports")
        self.helper("- wide-short", "- wide-shrt", "Unknown serves")
        self.helper("value: body-mid", "value: body-middle", "body-middle")
        self.helper("[fast_p1_slow_ball]", "[fast_p2]", "Unknown serve maps")
        self.helper("[base, knee,", "[base, knees,", "Unknown variants")
        self.helper("value: parabola,", "value: parabol,", "parabol")

    def test4(self) -> None:
        """
        Test a name that a run lists twice.
        """
        self.helper(
            "[Tennis, Pickleball]", "[Tennis, Tennis]", "Repeated sports"
        )

    def test5(self) -> None:
        """
        Test a ball speed sweep that does not go from the lowest to the highest
        ball speed, in each sport.
        """
        self.helper("60.0, 73.14]", "60.0, 73.0]", "The last ball speed")
        self.helper("22.0, 24.59]", "22.0]", "The last ball speed")
        self.helper("[5.0, 10.0, 15.0,", "[6.0, 10.0, 15.0,", "The first ball")
        self.helper("[5.0, 7.0,", "[7.0,", "The first ball speed")

    def test6(self) -> None:
        """
        Test sweeps without the default value of their variable.
        """
        expected = "sweep_ball_speed_mps must have the default value"
        self.helper("20.0, 25.0, 30.0", "20.0, 30.0", expected)
        self.helper("10.0, 12.0, 14.0", "10.0, 14.0", expected)
        expected = "sweep_v_p_mps must have the default value"
        self.helper(
            "[0.0, 0.5, 1.0, 1.5, 2.0,", "[0.0, 0.5, 1.0, 2.0,", expected
        )
        expected = "sweep_t_r_s must have the default value"
        self.helper("[0.0, 0.1, 0.2, 0.3,", "[0.0, 0.1, 0.3,", expected)
        expected = "sweep_std_m must have the default value"
        self.helper("0.3, 0.5, 0.7, 1.0,", "0.3, 0.7, 1.0,", expected)
        self.helper("0.3, 0.5, 0.7, 1.0,", "0.3, 0.5, 0.7,", expected)

    def test7(self) -> None:
        """
        Test a cell size that does not give the grid of the map.
        """
        expected = "`rl_grid_step_m` must give `grid_n_x` by `grid_n_y` cells"
        self.helper(
            "rl_grid_step_m: {value: 0.8,",
            "rl_grid_step_m: {value: 0.9,",
            expected,
        )
        self.helper("grid_n_y: {value: 10,", "grid_n_y: {value: 11,", expected)

    def test8(self) -> None:
        """
        Test that the settings with their own serve cannot change name.
        """
        self.helper("wide_short_slow:", "wide_short:", "wide_short_slow")


# #############################################################################
# Test_get_racket_config
# #############################################################################


class Test_get_racket_config(hunitest.TestCase):
    """
    Test `get_racket_config()`.
    """

    def test1(self) -> None:
        """
        Test that all the code shares the parameters of `racket_config.yaml`.
        """
        # Run test.
        actual = racket_config.get_racket_config()
        # Check outputs.
        self.assertEqual(actual, racket_config.load_racket_config())
        self.assertIs(actual, racket_config.get_racket_config())


# #############################################################################
# TestRacketConfig
# #############################################################################


class TestRacketConfig(hunitest.TestCase):
    """
    Test the lookups of `RacketConfig` and of `ServeConfig`.
    """

    def test1(self) -> None:
        """
        Test the default serve of each sport, and its mirror on the ad side.
        """
        # Prepare inputs.
        config = racket_config.get_racket_config()
        # Run test.
        actual = [
            config.get_sport(sport_name).serve.get_xy("body-mid", side)
            for sport_name in ("Tennis", "Pickleball")
            for side in ("deuce", "ad")
        ]
        # Check outputs.
        expected = [(-2.1, 3.2), (2.1, 3.2), (-1.5, 4.4), (1.5, 4.4)]
        self.assertEqual(actual, expected)

    def test2(self) -> None:
        """
        Test that unknown names are rejected.
        """
        # Prepare inputs.
        config = racket_config.get_racket_config()
        serve = config.get_sport("Tennis").serve
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            config.get_sport("Squash")
        with self.assertRaises(AssertionError):
            serve.get_xy("body-middle", "deuce")
        with self.assertRaises(AssertionError):
            serve.get_xy("body-mid", "left")
