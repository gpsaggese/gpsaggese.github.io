"""
Import as:

import test.test_tailcofool_utils as tttautil
"""

import logging
import os
from typing import Dict
from unittest import mock

import numpy as np
import pandas as pd
import tailcofool.experiments.step2_pairs as tespairs
import tailcofool_utils as utils

import helpers.hprint as hprint
import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


def _get_pairs_tables() -> Dict[str, pd.DataFrame]:
    """
    Build summary tables with 3 pairs whose 2 Gaussian benchmarks differ.

    :return: summary tables with the table `h1_pairs` only
    """
    pairs = pd.DataFrame(
        {
            "file": ["weaver_math500_8b"] * 3,
            "a": ["A", "A", "B"],
            "b": ["B", "C", "C"],
            "kind": ["orm-orm", "orm-orm", "orm-prm"],
            "q": [0.9] * 3,
            "reliable": [True] * 3,
            "rho_z": [0.8, 0.4, 0.1],
            "lift_ind": [6.0, 2.0, 1.0],
            "lam": [0.6, 0.2, 0.1],
            "lam_gauss_matched": [0.9] * 3,
            "excess_matched": [9.0] * 3,
            "excess_matched_lo": [9.0] * 3,
            "excess_matched_hi": [9.0] * 3,
            "lam_gauss_cal": [0.5, 0.25, 0.12],
            "excess_cal": [0.1, -0.05, -0.02],
            "excess_cal_lo": [0.05, -0.08, -0.04],
            "excess_cal_hi": [0.15, -0.02, 0.01],
        }
    )
    tables = {"h1_pairs": pairs}
    return tables


def _get_gpu_results() -> pd.DataFrame:
    """
    Build a small table with the layout of the results of the GPU experiment.

    :return: rows for 2 tail levels and 2 numbers of samples
    """
    columns = [
        "readout",
        "population",
        "control",
        "level",
        "estimate",
        "lo",
        "hi",
        "observed",
        "reference",
    ]
    excess = "calibrated excess"
    bands = "length bands"
    others = "other wrong answers"
    same_band = "other wrong answers of the length band"
    wrong = "wrong answers shuffled"
    correct = "correct answers shuffled"
    cut = "share among the candidates"
    rows = [
        ("lift", "finished", "none", "top 10%", 5.0, 4.5, 5.5, 50.0, 10.0),
        ("lift", "finished", bands, "top 10%", 4.0, 3.5, 4.5, 40.0, 10.0),
        ("lift", "finished", bands, "top 5%", 8.0, 6.0, 10.0, 32.0, 4.0),
        (excess, "finished", "none", "top 10%", 2.0, 1.0, 3.0, 50.0, 48.0),
        (excess, "finished", bands, "top 10%", -1.5, -2.5, -0.5, 40.0, 41.5),
        (excess, "finished", bands, "top 5%", -3.0, -6.0, 0.5, 32.0, 35.0),
        (
            "endorsement",
            "finished",
            others,
            "N=25",
            40.0,
            38.0,
            42.0,
            60.0,
            20.0,
        ),
        (
            "endorsement",
            "finished",
            same_band,
            "N=25",
            35.0,
            33.0,
            37.0,
            60.0,
            25.0,
        ),
        (
            "endorsement",
            "finished",
            others,
            "N=64",
            45.0,
            41.0,
            49.0,
            55.0,
            10.0,
        ),
        (
            "endorsement",
            "finished",
            same_band,
            "N=64",
            41.0,
            37.0,
            45.0,
            55.0,
            14.0,
        ),
        ("shuffle", "all", wrong, "N=25", 9.0, 8.0, 10.0, 66.0, 57.0),
        ("shuffle", "all", correct, "N=25", -6.0, -7.0, 0.5, 51.0, 57.0),
        ("truncated picks", "all", cut, "N=25", -17.5, -19.0, -16.0, 0.5, 18.0),
    ]
    results = pd.DataFrame(rows, columns=columns)
    results["support"] = 500
    # The top 5% inside length bands has too few wrong answers above it.
    results["reliable"] = ~(
        (results["control"] == bands) & (results["level"] == "top 5%")
    )
    return results


def _get_blocked_draws() -> pd.DataFrame:
    """
    Build a small table with the layout of the table of the blocked draws.

    :return: rows of 2 released files and of one run, with 25 samples
    """
    columns = [
        "source",
        "population",
        "panel",
        "panels",
        "n",
        "oracle",
        "blocked",
        "blocked_lo",
        "blocked_hi",
        "blocked_indep",
        "excess",
        "excess_lo",
        "bound_strict",
        "rank_mean",
        "vote",
        "weighted_vote",
        "vote_minus_bound",
        "vote_minus_bound_lo",
        "vote_minus_bound_hi",
    ]
    math = "weaver_math500_8b"
    gpqa = "weaver_gpqa_8b"
    pair = "Skywork + QRM"
    outcome = "all outcome models"
    every = "all verifiers"
    run = "toy_run"
    nan = float("nan")
    rows = [
        (
            math,
            "all",
            "orm-orm pairs",
            45,
            25,
            95.0,
            30.0,
            28.0,
            32.0,
            20.0,
            10.0,
            8.0,
            67.0,
            55.0,
            68.0,
            nan,
            1.0,
            -1.0,
            3.0,
        ),
        (
            gpqa,
            "all",
            "orm-orm pairs",
            45,
            25,
            88.0,
            40.0,
            38.0,
            42.0,
            36.0,
            4.0,
            -1.0,
            50.0,
            33.0,
            33.0,
            nan,
            -17.0,
            -19.0,
            -15.0,
        ),
        (
            math,
            "all",
            "orm-prm pairs",
            30,
            25,
            95.0,
            12.0,
            11.0,
            13.0,
            12.5,
            -0.5,
            -1.0,
            83.0,
            68.0,
            68.0,
            nan,
            -15.0,
            -17.0,
            -13.0,
        ),
        (
            gpqa,
            "all",
            "orm-prm pairs",
            30,
            25,
            88.0,
            20.0,
            19.0,
            21.0,
            19.5,
            0.5,
            0.1,
            68.0,
            36.0,
            33.0,
            nan,
            -35.0,
            -37.0,
            -33.0,
        ),
        (
            math,
            "all",
            "prm-prm pairs",
            3,
            25,
            95.0,
            10.0,
            9.0,
            11.0,
            8.0,
            2.0,
            1.0,
            85.0,
            75.0,
            68.0,
            nan,
            -17.0,
            -19.0,
            -15.0,
        ),
        (
            gpqa,
            "all",
            "prm-prm pairs",
            3,
            25,
            88.0,
            16.0,
            15.0,
            17.0,
            15.0,
            1.0,
            -0.5,
            72.0,
            38.0,
            33.0,
            nan,
            -39.0,
            -41.0,
            -37.0,
        ),
        (
            math,
            "all",
            pair,
            1,
            25,
            95.0,
            37.0,
            34.0,
            40.0,
            22.0,
            15.0,
            13.0,
            60.5,
            53.5,
            68.0,
            68.5,
            7.5,
            5.5,
            9.5,
        ),
        (
            gpqa,
            "all",
            pair,
            1,
            25,
            88.0,
            47.0,
            44.0,
            50.0,
            40.0,
            7.0,
            5.0,
            43.5,
            33.0,
            33.0,
            34.0,
            -10.5,
            -12.0,
            -9.0,
        ),
        (
            math,
            "all",
            outcome,
            1,
            25,
            95.0,
            1.1,
            0.8,
            1.4,
            0.4,
            0.7,
            0.4,
            94.0,
            57.0,
            68.0,
            68.5,
            -26.0,
            -28.0,
            -24.0,
        ),
        (
            gpqa,
            "all",
            outcome,
            1,
            25,
            88.0,
            18.8,
            17.0,
            20.0,
            12.0,
            6.8,
            5.0,
            70.0,
            34.0,
            33.0,
            34.0,
            -37.0,
            -39.0,
            -35.0,
        ),
        (
            math,
            "all",
            every,
            1,
            25,
            95.0,
            0.1,
            0.0,
            0.2,
            0.0,
            0.1,
            0.0,
            95.0,
            66.0,
            68.0,
            69.5,
            -27.0,
            -29.0,
            -25.0,
        ),
        (
            gpqa,
            "all",
            every,
            1,
            25,
            88.0,
            4.3,
            3.5,
            5.0,
            2.0,
            2.3,
            1.5,
            84.0,
            36.0,
            33.0,
            34.5,
            -51.0,
            -53.0,
            -49.0,
        ),
        (
            run,
            "all",
            "reward models",
            1,
            25,
            80.0,
            16.0,
            14.0,
            18.0,
            8.0,
            8.0,
            6.5,
            64.0,
            57.5,
            60.0,
            62.5,
            -4.0,
            -5.0,
            -3.0,
        ),
        (
            run,
            "all",
            "reward models",
            1,
            64,
            86.0,
            19.5,
            17.0,
            22.0,
            10.5,
            9.0,
            7.5,
            67.0,
            59.0,
            62.5,
            65.0,
            -4.5,
            -6.0,
            -3.0,
        ),
        (
            run,
            "all",
            "reward models and judges",
            1,
            25,
            80.0,
            9.0,
            8.0,
            10.0,
            5.0,
            4.0,
            3.0,
            71.5,
            59.0,
            60.0,
            63.0,
            -11.5,
            -13.0,
            -10.0,
        ),
        (
            run,
            "all",
            "reward models and judges",
            1,
            64,
            86.0,
            11.0,
            10.0,
            12.0,
            6.0,
            5.0,
            4.0,
            75.5,
            61.0,
            62.5,
            66.0,
            -13.0,
            -14.0,
            -12.0,
        ),
        (
            run,
            "finished",
            "reward models",
            1,
            25,
            82.0,
            99.0,
            99.0,
            99.0,
            99.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ),
    ]
    blocked = pd.DataFrame(rows, columns=columns)
    return blocked


def _to_text(table: pd.DataFrame) -> str:
    """
    Convert a table with its index into lines of values separated by `|`.

    :param table: table to convert
    :return: one line for the names of the columns and one line per row
    """
    text = table.reset_index().to_csv(sep="|", index=False).strip()
    return text


# #############################################################################
# Test_format_interval
# #############################################################################


class Test_format_interval(hunitest.TestCase):
    """
    Test the formatting of an estimate with its interval.
    """

    def test1(self) -> None:
        """
        Test that the scale applies to the estimate and to both ends.
        """
        # Prepare inputs.
        value, low, high = 0.045, 0.035, 0.054
        # Prepare outputs.
        expected = "+4.5 [+3.5, +5.4]"
        # Run test.
        actual = utils._format_interval(value, low, high, scale=100.0)
        # Check outputs.
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that negative numbers keep their sign.
        """
        # Prepare inputs.
        value, low, high = -8.2, -9.5, -7.0
        # Prepare outputs.
        expected = "-8.2 [-9.5, -7.0]"
        # Run test.
        actual = utils._format_interval(value, low, high)
        # Check outputs.
        self.assert_equal(actual, expected)


# #############################################################################
# Test_api_cell1_1_make_scores
# #############################################################################


class Test_api_cell1_1_make_scores(hunitest.TestCase):
    """
    Test the synthetic scores of the API notebook.
    """

    def test1(self) -> None:
        """
        Test the shapes of the arrays and the names of the verifiers.
        """
        # Prepare outputs.
        expected = (
            "(30, 20, 5) (30, 20) "
            "['base', 'shared_noise', 'independent', 'trap_a', 'trap_b']"
        )
        # Run test.
        scores, correct, names = utils.api_cell1_1_make_scores(
            n_problems=30, n_candidates=20
        )
        # Check outputs.
        actual = f"{scores.shape} {correct.shape} {names}"
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that the same seed gives the same scores.
        """
        # Prepare outputs.
        expected = "True"
        # Run test.
        scores1, _, _ = utils.api_cell1_1_make_scores(
            n_problems=30, n_candidates=20, seed=7
        )
        scores2, _, _ = utils.api_cell1_1_make_scores(
            n_problems=30, n_candidates=20, seed=7
        )
        # Check outputs.
        actual = str(np.array_equal(scores1, scores2))
        self.assert_equal(actual, expected)


# #############################################################################
# Test_api_cell1_3_try_budget
# #############################################################################


class Test_api_cell1_3_try_budget(hunitest.TestCase):
    """
    Test the search budget slider on the synthetic classroom.
    """

    def test1(self) -> None:
        """
        Check the no-choice case and the cost of the planted trap.
        """
        # Prepare inputs.
        scores, correct, _ = utils.api_cell1_1_make_scores()
        # Run test.
        with mock.patch.object(utils, "_classroom_view") as view:
            utils.api_cell1_3_try_budget(scores, correct)
        slider, _, lesson, _ = view.call_args.args
        # Check outputs.
        self.assertEqual((slider.min, slider.value, slider.max), (1, 8, 100))
        self.assertEqual(lesson(1)[0]["Correct"].nunique(), 1)
        self.assertEqual(lesson(8)[0]["Correct"].iloc[2], "58.7%")
        self.assertEqual(lesson(100)[0]["Correct"].iloc[2], "28.5%")


# #############################################################################
# Test_api_cell3_3_shuffle_within_class
# #############################################################################


class Test_api_cell3_3_shuffle_within_class(hunitest.TestCase):
    """
    Test the shuffle of the scores of a verifier inside each class.
    """

    def test1(self) -> None:
        """
        Test that the draw is the one of the pair experiment.
        """
        # Prepare inputs.
        scores, correct, _ = utils.api_cell1_1_make_scores(
            n_problems=20, n_candidates=12
        )
        values = scores[:, :, 0]
        # Prepare outputs.
        perm = tespairs.permutations(correct, np.random.default_rng(3))
        expected = tespairs.modified(values, correct, perm)
        expected = str([np.round(x, 6).tolist() for x in expected])
        # Run test.
        shuffled = utils.api_cell3_3_shuffle_within_class(
            values, correct, np.random.default_rng(3)
        )
        # Check outputs.
        actual = str([np.round(x, 6).tolist() for x in shuffled.values()])
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that the values stay inside their class in every problem.
        """
        # Prepare inputs.
        scores, correct, _ = utils.api_cell1_1_make_scores(
            n_problems=20, n_candidates=12
        )
        values = scores[:, :, 0]
        # Prepare outputs.
        expected = "correct kept=True, wrong moved=True, same wrong values=True"
        # Run test.
        shuffled = utils.api_cell3_3_shuffle_within_class(
            values, correct, np.random.default_rng(3)
        )
        # Check outputs.
        moved = shuffled["wrong only"]
        same_values = all(
            np.array_equal(np.sort(row[~is_ok]), np.sort(new_row[~is_ok]))
            for row, new_row, is_ok in zip(values, moved, correct)
        )
        actual = "correct kept=%s, wrong moved=%s, same wrong values=%s" % (
            np.array_equal(moved[correct], values[correct]),
            not np.array_equal(moved[~correct], values[~correct]),
            same_values,
        )
        self.assert_equal(actual, expected)


# #############################################################################
# Test_api_cell3_4_shuffle_effects
# #############################################################################


class Test_api_cell3_4_shuffle_effects(hunitest.TestCase):
    """
    Test the within-class shuffles on synthetic scores.

    Tests cover:
    - Two copies of the same verifier
    - Two verifiers with independent noise
    """

    def helper(self, verifier_b: str, expected: str) -> None:
        """
        Shuffle `verifier_b` against `base` and compare the signs of the effects.

        :param verifier_b: name of the second verifier of the pair
        :param expected: expected description of the three effects
        """
        # Prepare inputs.
        scores, correct, names = utils.api_cell1_1_make_scores(
            n_problems=120, n_candidates=40
        )
        score_a = scores[:, :, names.index("base")]
        score_b = scores[:, :, names.index(verifier_b)]
        # Run test.
        effects = utils.api_cell3_4_shuffle_effects(
            score_a, score_b, correct, n=16, n_reps=5
        )
        # Check outputs.
        actual = "wrong helps=%s, correct hurts=%s, all below 2 points=%s" % (
            effects["wrong"] > 2.0,
            effects["correct"] < -2.0,
            max(abs(effects[name]) for name in ("wrong", "correct", "both"))
            < 2.0,
        )
        self.assert_equal(actual, expected)

    def test1(self) -> None:
        """
        Test that a copy of the verifier gives the two opposite effects.
        """
        # Prepare outputs.
        expected = (
            "wrong helps=True, correct hurts=True, all below 2 points=False"
        )
        # Run test.
        self.helper("base", expected)

    def test2(self) -> None:
        """
        Test that independent noise leaves nothing to break.
        """
        # Prepare outputs.
        expected = (
            "wrong helps=False, correct hurts=False, all below 2 points=True"
        )
        # Run test.
        self.helper("independent", expected)


# #############################################################################
# Test_ex_cell1_1_pick_partner
# #############################################################################


class Test_ex_cell1_1_pick_partner(hunitest.TestCase):
    """
    Test the five-answer puzzle.
    """

    def test1(self) -> None:
        """
        Check the initial rankings, both totals, and the correct winner.
        """
        # Run test.
        with mock.patch.object(utils, "_classroom_view") as view:
            utils.ex_cell1_1_pick_partner()
        control, _, lesson, _ = view.call_args.args
        # Check outputs.
        self.assertIsNone(lesson(control.value)[1])
        for pair, answer, total in [("A + B", 3, 2), ("A + C", 1, 4)]:
            table, row, _ = lesson(pair)
            self.assertEqual(table.loc[row, "Answer"], answer)
            self.assertEqual(table.loc[row, "Total"], total)
            self.assertEqual(table.attrs["wrong"], answer == 3)


# #############################################################################
# Test_ex_cell1_1_load_summary
# #############################################################################


class Test_ex_cell1_1_load_summary(hunitest.TestCase):
    """
    Test the loading of the summary tables.
    """

    def test1(self) -> None:
        """
        Test that the summary dir of the project has every table.
        """
        # Prepare outputs.
        expected = str(sorted(utils.SUMMARY_TABLES))
        # Run test.
        tables = utils.ex_cell1_1_load_summary()
        # Check outputs.
        actual = str(sorted(tables))
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that a missing dir is reported.
        """
        # Prepare inputs.
        summary_dir = os.path.join(self.get_scratch_space(), "missing")
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            utils.ex_cell1_1_load_summary(summary_dir=summary_dir)
        # Check outputs.
        self.assertIn("The summary dir is missing", str(cm.exception))


# #############################################################################
# Test_ex_cell3_1_swap_notes
# #############################################################################


class Test_ex_cell3_1_swap_notes(hunitest.TestCase):
    """
    Test all four sticky-note arrangements.
    """

    def test1(self) -> None:
        """
        Check that the move preserves the grades within each answer class.
        """
        # Run test.
        with mock.patch.object(utils, "_classroom_view") as view:
            utils.ex_cell3_1_swap_notes()
        control, _, lesson, _ = view.call_args.args
        # Check outputs.
        self.assertEqual(len(control.options), 4)
        for move in control.options:
            table, row, _ = lesson(move)
            for group in (table.iloc[:2], table.iloc[2:]):
                self.assertCountEqual(group["B before"], group["B now"])
            self.assertEqual(table.attrs["wrong"], move != "Wrong only")
            self.assertEqual(row, 0 if move == "Wrong only" else 2)


# #############################################################################
# Test_ex_cell3_3_gaussian_control
# #############################################################################


class Test_ex_cell3_3_gaussian_control(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell3_3_gaussian_control()` function.
    """

    def test1(self) -> None:
        """
        Test that the means by kind of pair use the calibrated benchmark.
        """
        # Prepare inputs.
        tables = _get_pairs_tables()
        # Prepare outputs.
        expected = """
        index|pairs|correlation|lift|lambda|lambda Gaussian|excess|interval above 0 (%)|interval below 0 (%)
        outcome and outcome|2|0.6|4.0|0.4|0.375|0.025|50.0|50.0
        outcome and process|1|0.1|1.0|0.1|0.12|-0.02|0.0|0.0"""
        expected = hprint.dedent(expected)
        # Run test.
        control = utils.ex_cell3_3_gaussian_control(tables)
        # Check outputs.
        actual = _to_text(control)
        self.assert_equal(actual, expected)


# #############################################################################
# Test_ex_cell4_6_try_weights
# #############################################################################


class Test_ex_cell4_6_try_weights(hunitest.TestCase):
    """
    Test the whole range of weights in the blocked draw.
    """

    def test1(self) -> None:
        """
        Check the weighted grade and winner at every slider position.
        """
        # Run test.
        with mock.patch.object(utils, "_classroom_view") as view:
            utils.ex_cell4_6_try_weights()
        slider, _, lesson, _ = view.call_args.args
        # Check outputs.
        for weight in range(slider.min, slider.max + 1):
            table, row, _ = lesson(weight)
            self.assertEqual(table.loc[row, "Answer"], "Wrong 1")
            self.assertAlmostEqual(
                float(table.loc[0, "Grade"]), 8 - weight / 100
            )


# #############################################################################
# Test_ex_cell4_6_load_blocked_draws
# #############################################################################


class Test_ex_cell4_6_load_blocked_draws(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell4_6_load_blocked_draws()` function.
    """

    def test1(self) -> None:
        """
        Test that the table of the blocked draws is read from the summary dir.
        """
        # Prepare inputs.
        summary_dir = self.get_scratch_space()
        blocked = _get_blocked_draws()
        path = os.path.join(summary_dir, utils.BLOCKED_FILE)
        blocked.to_csv(path, index=False)
        # Prepare outputs.
        expected = blocked.to_string()
        # Run test.
        loaded = utils.ex_cell4_6_load_blocked_draws(summary_dir=summary_dir)
        # Check outputs.
        actual = loaded.to_string()
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that a missing table is reported.
        """
        # Prepare inputs.
        summary_dir = self.get_scratch_space()
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            utils.ex_cell4_6_load_blocked_draws(summary_dir=summary_dir)
        # Check outputs.
        self.assertIn(
            "The table of the blocked draws is missing", str(cm.exception)
        )


# #############################################################################
# Test_ex_cell4_6_blocked_by_kind
# #############################################################################


class Test_ex_cell4_6_blocked_by_kind(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell4_6_blocked_by_kind()` function.
    """

    def test1(self) -> None:
        """
        Test that each kind of pair is averaged over the released files.
        """
        # Prepare inputs.
        blocked = _get_blocked_draws()
        # Prepare outputs.
        expected = """
        pair|pairs|blocked (%)|if independent (%)|added (points)|files above 0
        outcome and outcome|90|35.0|28.0|7.0|1 of 2
        outcome and process|60|16.0|16.0|0.0|1 of 2
        process and process|6|13.0|11.5|1.5|1 of 2"""
        expected = hprint.dedent(expected)
        # Run test.
        table = utils.ex_cell4_6_blocked_by_kind(blocked)
        # Check outputs.
        actual = _to_text(table)
        self.assert_equal(actual, expected)


# #############################################################################
# Test_ex_cell5_2_load_gpu_results
# #############################################################################


class Test_ex_cell5_2_load_gpu_results(hunitest.TestCase):
    """
    Test the placeholder of the GPU experiment.

    Tests cover:
    - No results file: the plan with status pending
    - A results file: its content
    """

    def test1(self) -> None:
        """
        Test that the plan is returned when there is no results file.
        """
        # Prepare inputs.
        summary_dir = self.get_scratch_space()
        # Prepare outputs.
        expected = "pending: not run yet"
        # Run test.
        results = utils.ex_cell5_2_load_gpu_results(summary_dir=summary_dir)
        # Check outputs.
        actual = results.loc["status", "deep-tail GPU experiment"]
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that the results file is returned when it exists.
        """
        # Prepare inputs.
        summary_dir = self.get_scratch_space()
        saved = pd.DataFrame({"n": [64, 128], "lift": [2.5, 3.0]})
        path = os.path.join(summary_dir, utils.GPU_RESULTS_FILE)
        saved.to_csv(path, index=False)
        # Prepare outputs.
        expected = saved.to_string()
        # Run test.
        results = utils.ex_cell5_2_load_gpu_results(summary_dir=summary_dir)
        # Check outputs.
        actual = results.to_string()
        self.assert_equal(actual, expected)


# #############################################################################
# Test_ex_cell5_2_describe_gpu_results
# #############################################################################


class Test_ex_cell5_2_describe_gpu_results(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_2_describe_gpu_results()` function.
    """

    def test1(self) -> None:
        """
        Test that the read-outs are listed with their candidates.
        """
        # Prepare inputs.
        results = _get_gpu_results()
        # Prepare outputs.
        expected = """
        read-out|candidates|rows
        lift|finished|3
        calibrated excess|finished|3
        endorsement|finished|4
        shuffle|all|2
        truncated picks|all|1"""
        expected = hprint.dedent(expected)
        # Run test.
        summary = utils.ex_cell5_2_describe_gpu_results(results)
        # Check outputs.
        actual = _to_text(summary)
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that the plan of the experiment is returned as it is.
        """
        # Prepare inputs.
        summary_dir = self.get_scratch_space()
        plan = utils.ex_cell5_2_load_gpu_results(summary_dir=summary_dir)
        # Prepare outputs.
        expected = plan.to_string()
        # Run test.
        summary = utils.ex_cell5_2_describe_gpu_results(plan)
        # Check outputs.
        actual = summary.to_string()
        self.assert_equal(actual, expected)


# #############################################################################
# Test_ex_cell5_3_gpu_audit_table
# #############################################################################


class Test_ex_cell5_3_gpu_audit_table(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_3_gpu_audit_table()` function.
    """

    def test1(self) -> None:
        """
        Test that the grades are counted by group, without their reasons.
        """
        # Prepare inputs.
        summary_dir = self.get_scratch_space()
        grades = pd.DataFrame(
            {
                "item": [1, 2, 3, 4, 5],
                "group": ["top", "other", "top", "other", "other"],
                "correct_by_hand": [
                    "no",
                    "borderline: right value, wrong form",
                    "yes",
                    "no",
                    "no",
                ],
            }
        )
        path = os.path.join(summary_dir, utils.GPU_AUDIT_FILE)
        grades.to_csv(path, index=False)
        # Prepare outputs.
        expected = """
        sampled from|no|borderline|yes|answers
        top 5% of both reward models|1|0|1|2
        other wrong answers|2|1|0|3"""
        expected = hprint.dedent(expected)
        # Run test.
        counts = utils.ex_cell5_3_gpu_audit_table(summary_dir=summary_dir)
        # Check outputs.
        actual = _to_text(counts)
        self.assert_equal(actual, expected)


# #############################################################################
# Test_ex_cell5_4_gpu_tail_table
# #############################################################################


class Test_ex_cell5_4_gpu_tail_table(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_4_gpu_tail_table()` function.
    """

    def test1(self) -> None:
        """
        Test that each tail level has its 2 benchmarks and its intervals.
        """
        # Prepare inputs.
        results = _get_gpu_results()
        # Prepare outputs.
        expected = """
        ranks inside|top share|overlap (%)|independent (%)|lift|lift interval|Gaussian (%)|excess (points)|reliable
        whole problem|10%|50.0|10.0|5.0|4.5 to 5.5|48.0|+2.0 [+1.0, +3.0]|True
        length bands|10%|40.0|10.0|4.0|3.5 to 4.5|41.5|-1.5 [-2.5, -0.5]|True
        length bands|5%|32.0|4.0|8.0|6.0 to 10.0|35.0|-3.0 [-6.0, +0.5]|False"""
        expected = hprint.dedent(expected)
        # Run test.
        table = utils.ex_cell5_4_gpu_tail_table(results)
        # Check outputs.
        actual = _to_text(table)
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that the plan of the experiment is not read as results.
        """
        # Prepare inputs.
        summary_dir = self.get_scratch_space()
        plan = utils.ex_cell5_2_load_gpu_results(summary_dir=summary_dir)
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            utils.ex_cell5_4_gpu_tail_table(plan)
        # Check outputs.
        self.assertIn("The GPU results are not available", str(cm.exception))


# #############################################################################
# Test_ex_cell5_5_gpu_endorsement_table
# #############################################################################


class Test_ex_cell5_5_gpu_endorsement_table(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_5_gpu_endorsement_table()` function.
    """

    def test1(self) -> None:
        """
        Test that each number of samples has the pick, its 2 controls, and the
        gap with the control of the same length.
        """
        # Prepare inputs.
        results = _get_gpu_results()
        # Prepare outputs.
        expected = """
        samples|selected mistake (%)|other wrong answers (%)|same length band (%)|gap (points)
        25|60.0|20.0|25.0|+35.0 [+33.0, +37.0]
        64|55.0|10.0|14.0|+41.0 [+37.0, +45.0]"""
        expected = hprint.dedent(expected)
        # Run test.
        table = utils.ex_cell5_5_gpu_endorsement_table(results)
        # Check outputs.
        actual = _to_text(table)
        self.assert_equal(actual, expected)


# #############################################################################
# Test_ex_cell5_6_gpu_shuffle_table
# #############################################################################


class Test_ex_cell5_6_gpu_shuffle_table(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_6_gpu_shuffle_table()` function.
    """

    def test1(self) -> None:
        """
        Test that the 2 shuffles are next to the accuracy before them.
        """
        # Prepare inputs.
        results = _get_gpu_results()
        # Prepare outputs.
        expected = """
        samples|accuracy (%)|wrong answers shuffled|correct answers shuffled
        25|57.0|+9.0 [+8.0, +10.0]|-6.0 [-7.0, +0.5]"""
        expected = hprint.dedent(expected)
        # Run test.
        table = utils.ex_cell5_6_gpu_shuffle_table(results)
        # Check outputs.
        actual = _to_text(table)
        self.assert_equal(actual, expected)


# #############################################################################
# Test_ex_cell5_8_gpu_expectations_table
# #############################################################################


class Test_ex_cell5_8_gpu_expectations_table(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_8_gpu_expectations_table()` function.
    """

    def test1(self) -> None:
        """
        Test that an expectation holds only with a reliable level and an
        interval on the expected side.
        """
        # Prepare inputs.
        results = _get_gpu_results()
        # Prepare outputs.
        expected = """
        read-out|level|expected|result|holds
        lift|top 10%|above 1|4.0 [3.5, 4.5]|yes
        lift|top 5%|above 1|8.0 [6.0, 10.0]|level not reliable
        calibrated excess|top 10%|above 0|-1.5 [-2.5, -0.5]|no
        endorsement|N=25|above 0|35.0 [33.0, 37.0]|yes
        endorsement|N=64|above 0|41.0 [37.0, 45.0]|yes
        shuffle|N=25|above 0|9.0 [8.0, 10.0]|yes
        shuffle|N=25|below 0|-6.0 [-7.0, 0.5]|no"""
        expected = hprint.dedent(expected)
        # Run test.
        table = utils.ex_cell5_8_gpu_expectations_table(results)
        # Check outputs.
        actual = _to_text(table.drop(columns="on").set_index("read-out"))
        self.assert_equal(actual, expected)


# #############################################################################
# Test_ex_cell5_9_gpu_blocked_table
# #############################################################################


class Test_ex_cell5_9_gpu_blocked_table(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_9_gpu_blocked_table()` function.
    """

    def test1(self) -> None:
        """
        Test that the rows are the ones of the run, for all the candidates.
        """
        # Prepare inputs.
        blocked = _get_blocked_draws()
        # Prepare outputs.
        expected = """
        samples|correct answer present (%)|blocked (%)|interval|if independent (%)|with the judge (%)|rank mean (%)|vote (%)|weighted vote (%)
        25|80.0|16.0|14.0 to 18.0|8.0|9.0|57.5|60.0|62.5
        64|86.0|19.5|17.0 to 22.0|10.5|11.0|59.0|62.5|65.0"""
        expected = hprint.dedent(expected)
        # Run test.
        table = utils.ex_cell5_9_gpu_blocked_table(blocked)
        # Check outputs.
        actual = _to_text(table)
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that a table without a run of the harness is reported.
        """
        # Prepare inputs.
        blocked = _get_blocked_draws()
        blocked = blocked[blocked["source"] != "toy_run"]
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            utils.ex_cell5_9_gpu_blocked_table(blocked)
        # Check outputs.
        self.assertIn("The table has no run of the harness", str(cm.exception))


# #############################################################################
# Test_ex_cell5_10_process_controls
# #############################################################################


class Test_ex_cell5_10_process_controls(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_10_process_controls()` function.
    """

    def test1(self) -> None:
        """
        Test that the random score meets every bound and fails the competence
        condition, on the saved table of the first run.
        """
        # Run test.
        table = utils.ex_cell5_10_process_controls()
        # Check outputs.
        self.assertEqual(table.loc["random", "bounds / 7"], 7)
        self.assertEqual(table.loc["random", "C0"], "fail")
        self.assertEqual(table.loc["process model", "C0"], "pass")
        self.assertEqual(table.loc["process model", "alone at 25 (%)"], 62.9)


# #############################################################################
# Test_ex_cell5_11_try_readings
# #############################################################################


class Test_ex_cell5_11_try_readings(hunitest.TestCase):
    """
    Test two readings of a fixed set of step scores.
    """

    def test1(self) -> None:
        """
        Check that the summary changes the winner without changing the steps.
        """
        # Run test.
        with mock.patch.object(utils, "_classroom_view") as view:
            utils.ex_cell5_11_try_readings()
        _, _, lesson, _ = view.call_args.args
        mean, mean_pick, _ = lesson("Mean")
        last, last_pick, _ = lesson("Last step")
        # Check outputs.
        pd.testing.assert_frame_equal(mean.iloc[:, :-1], last.iloc[:, :-1])
        self.assertEqual((mean_pick, last_pick), (0, 1))
        self.assertEqual(mean["Grade"].tolist(), ["8.25", "5.75"])
        self.assertEqual(last["Grade"].tolist(), ["7.00", "10.00"])


# #############################################################################
# Test_ex_cell5_11_readout_table
# #############################################################################


class Test_ex_cell5_11_readout_table(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_11_readout_table()` function.
    """

    def test1(self) -> None:
        """
        Test the lift of both partners and the gain from the 8B reward model,
        on the saved tables of the replication.
        """
        # Run test.
        readings = utils.ex_cell5_11_readout_table()
        # Check outputs.
        self.assertEqual(readings.index.tolist(), ["mean", "last"])
        np.testing.assert_allclose(
            readings["lift (both partners)"], [1.76, 2.85], atol=0.005
        )
        np.testing.assert_allclose(
            readings["gain (pp)"], [0.653745, -1.6289], atol=0.001
        )


# #############################################################################
# Test_ex_cell5_12_gain_comparison
# #############################################################################


class Test_ex_cell5_12_gain_comparison(hunitest.TestCase):
    """
    Test `tailcofool_utils.ex_cell5_12_gain_comparison()` function.
    """

    def test1(self) -> None:
        """
        Test that each difference comes with its own saved interval.
        """
        # Prepare inputs.
        readings = utils.ex_cell5_11_readout_table()
        # Run test.
        gaps = utils.ex_cell5_12_gain_comparison(readings)
        # Check outputs.
        self.assertEqual(
            gaps.loc["Difference in gains"].item(), "+2.28 [+1.46, +3.14]"
        )
        self.assertEqual(
            gaps.loc["Final accuracy gap"].item(), "+1.73 [+1.02, +2.46]"
        )

    def test2(self) -> None:
        """
        Test that a difference that disagrees with the saved comparison is
        reported.
        """
        # Prepare inputs.
        readings = utils.ex_cell5_11_readout_table()
        readings.loc["mean", "with 8B (%)"] += 1
        # Run test.
        with self.assertRaisesRegex(ValueError, "Final accuracy gap"):
            utils.ex_cell5_12_gain_comparison(readings)
