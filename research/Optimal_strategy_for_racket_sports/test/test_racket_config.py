"""
Tests for racket_config module.

Import as:

import research.Optimal_strategy_for_racket_sports.test.test_racket_config as rosfrsttrco
"""

import dataclasses
import logging
import os

import helpers.hio as hio
import helpers.hunit_test as hunitest

from research.Optimal_strategy_for_racket_sports import racket_config

_LOG = logging.getLogger(__name__)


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
        # Prepare inputs.
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        text = hio.from_file(os.path.join(project_dir, "racket_config.yaml"))
        self.assertIn(old, text)
        file_name = os.path.join(self.get_scratch_space(), "config.yaml")
        hio.to_file(file_name, text.replace(old, new, 1))
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            racket_config.load_racket_config(file_name=file_name)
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
