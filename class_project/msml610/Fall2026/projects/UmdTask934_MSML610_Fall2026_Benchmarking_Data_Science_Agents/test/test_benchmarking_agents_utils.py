"""
Import as:

import test.test_benchmarking_agents_utils as ttbeagut
"""

import contextlib
import io
import logging
import os
import random
import unittest.mock as umock
import urllib.error
import urllib.request
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd

import helpers.hunit_test as hunitest

import benchmarking_agents_utils as bagutil

_LOG = logging.getLogger(__name__)


# #############################################################################
# Helpers
# #############################################################################


def _make_row(**overrides: Any) -> pd.DataFrame:
    """
    Build a one-row scores table with valid defaults.

    :param overrides: column values that replace the defaults
    :return: a one-row dataframe with `SCHEMA_COLUMNS` in order
    """
    row = {
        "benchmark": "swe_bench",
        "split": "verified",
        "agent": "mini-SWE-agent",
        "model_raw": "Claude 3.7 Sonnet",
        "model": "claude-3.7-sonnet",
        "task_type": "coding",
        "metric": "resolved_rate",
        "difficulty": "all",
        "score": 0.5,
        "cost_usd": float("nan"),
        "date": "2025-02-24",
        "source_url": "https://example.com/leaderboards.json",
        "retrieved": "2026-11-16",
    }
    row.update(overrides)
    df = pd.DataFrame([row], columns=bagutil.SCHEMA_COLUMNS)
    return df


# #############################################################################
# Test_normalize_model_name
# #############################################################################


class Test_normalize_model_name(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.normalize_model_name()`.
    """

    def test1(self) -> None:
        """
        Test that a display name becomes lowercase with dashes.
        """
        # Prepare inputs.
        name = "Claude 3.7 Sonnet"
        # Prepare outputs.
        expected = "claude-3.7-sonnet"
        # Run test.
        actual = bagutil.normalize_model_name(name)
        # Check outputs.
        self.assert_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that a blank name becomes "unknown".
        """
        # Prepare inputs.
        name = "  "
        # Prepare outputs.
        expected = "unknown"
        # Run test.
        actual = bagutil.normalize_model_name(name)
        # Check outputs.
        self.assert_equal(actual, expected)


# #############################################################################
# Test_validate_scores
# #############################################################################


class Test_validate_scores(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.validate_scores()`.
    """

    def test1(self) -> None:
        """
        Test that a valid row passes.
        """
        # Prepare inputs.
        df = _make_row(score=0.5)
        # Run test.
        bagutil.validate_scores(df)

    def test2(self) -> None:
        """
        Test that a percent-scale score is rejected.
        """
        # Prepare inputs.
        df = _make_row(score=72.7)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.validate_scores(df)

    def test3(self) -> None:
        """
        Test that an empty `source_url` is rejected.
        """
        # Prepare inputs.
        df = _make_row(source_url="")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.validate_scores(df)


# #############################################################################
# Test_load_swe_bench
# #############################################################################


class Test_load_swe_bench(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.load_swe_bench()`.
    """

    def test1(self) -> None:
        """
        Test that multiple leaderboards load with the unified schema.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "leaderboards.json")
        source_url = "https://example.com/leaderboards.json"
        retrieved = "2026-11-16"
        # Run test.
        df = bagutil.load_swe_bench(
            file_name, source_url=source_url, retrieved=retrieved
        )
        # Check outputs.
        self.assertEqual(list(df.columns), bagutil.SCHEMA_COLUMNS)
        self.assertEqual(len(df), 3)
        self.assertEqual(set(df["split"]), {"verified", "lite"})
        self.assertEqual(set(df["source_url"]), {source_url})
        self.assertEqual(set(df["retrieved"]), {retrieved})
        model_raw = df.loc[df["agent"] == "OpenHands", "model_raw"].iloc[0]
        self.assertEqual(model_raw, "OpenHands model")
        cost = df.loc[df["agent"] == "SWE-agent", "cost_usd"].iloc[0]
        self.assertTrue(pd.isna(cost))

    def test2(self) -> None:
        """
        Test that a SWE-bench percentage becomes a fraction.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "leaderboards.json")
        df = bagutil.load_swe_bench(
            file_name,
            source_url="https://example.com/leaderboards.json",
            retrieved="2026-11-16",
        )
        # Check outputs.
        actual = df.loc[df["agent"] == "mini-SWE-agent", "score"].iloc[0]
        self.assertAlmostEqual(actual, 0.727)

    def test3(self) -> None:
        """
        Test that a missing required field is reported by name.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "leaderboards.json")
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as cm:
            bagutil.load_swe_bench(
                file_name,
                source_url="https://example.com/leaderboards.json",
                retrieved="2026-11-16",
            )
        self.assertIn("resolved", str(cm.exception))


# #############################################################################
# GAIA
# #############################################################################


class Test_load_gaia(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.load_gaia()`.
    """

    def helper(self) -> pd.DataFrame:
        """
        Load the current test's local GAIA fixture.

        :return: scores table from the fixture
        """
        file_name = os.path.join(self.get_input_dir(), "gaia_results.json")
        source_url = (
            "https://huggingface.co/datasets/gaia-benchmark/results_public"
        )
        retrieved = "2026-11-20"
        df = bagutil.load_gaia(
            file_name, source_url=source_url, retrieved=retrieved
        )
        return df

    def test1(self) -> None:
        """
        Test both splits and all four difficulties, including provenance.
        """
        # Prepare outputs: each tuple is a published submission and its scores.
        submissions = [
            (
                "validation", "Example agent A", "Claude 3.7 Sonnet",
                "claude-3.7-sonnet", "2025-02-24", [0.4, 0.6, 0.3, 0.1],
            ),
            (
                "test", "Example agent B", "GPT 4.1",
                "gpt-4.1", "2025-04-14", [0.5, 0.7, 0.4, 0.2],
            ),
        ]
        difficulties = ["all", "level1", "level2", "level3"]
        records = []
        for split, agent, raw, model, date, scores in submissions:
            for difficulty, score in zip(difficulties, scores):
                records.append(
                    [
                        "gaia", split, agent, raw, model, "reasoning",
                        "accuracy", difficulty, score, float("nan"), date,
                        "https://huggingface.co/datasets/"
                        "gaia-benchmark/results_public",
                        "2026-11-20",
                    ]
                )
        expected = pd.DataFrame(records, columns=bagutil.SCHEMA_COLUMNS)
        # Run test.
        actual = self.helper()
        # Check outputs without imposing an ordering on the loader.
        sort_columns = ["agent", "difficulty"]
        actual = actual.sort_values(sort_columns).reset_index(drop=True)
        expected = expected.sort_values(sort_columns).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)

    def test2(self) -> None:
        """
        Test that GAIA scores stay fractions with their original precision.
        """
        # Prepare outputs.
        expected = 0.37575757
        # Run test.
        df = self.helper()
        actual = df.loc[df["difficulty"] == "all", "score"].tolist()
        # Check outputs.
        self.assertEqual(actual, [expected])

    def test3(self) -> None:
        """
        Test that an empty model family keeps all rows as "unknown".
        """
        # Prepare outputs.
        expected = [["", "unknown"]] * 4
        # Run test.
        df = self.helper()
        actual = df[["model_raw", "model"]].values.tolist()
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test4(self) -> None:
        """
        Test that null scores are logged and skipped while zero is retained.
        """
        # Prepare inputs.
        logger = "benchmarking_agents_utils"
        level = "DEBUG"
        # Prepare outputs.
        expected = {"all": 0.4, "level1": 0.0, "level3": 0.2}
        expected_info = "GAIA: loaded 3 score rows; skipped 5 null scores"
        # Run test.
        with self.assertLogs(logger, level=level) as logs:
            df = self.helper()
        actual = df.set_index("difficulty")["score"].to_dict()
        # Check outputs.
        self.assert_equal(str(actual), str(expected))
        messages = [record.getMessage() for record in logs.records]
        skipped = [
            message for message in messages if "Skipping null" in message
        ]
        self.assertEqual(len(skipped), 5)
        self.assert_equal(messages[-1], expected_info)

    def test5(self) -> None:
        """
        Test that empty input returns an empty table with schema columns.
        """
        # Prepare outputs.
        expected = bagutil.SCHEMA_COLUMNS
        # Run test.
        df = self.helper()
        # Check outputs.
        self.assertTrue(df.empty)
        self.assert_equal(str(list(df.columns)), str(expected))

    def test6(self) -> None:
        """
        Test that validation rejects percent-scale GAIA scores.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self.helper()


# #############################################################################
# Test_slim_swe_bench
# #############################################################################


def _make_swe_bench_result(**overrides: Any) -> Dict[str, Any]:
    """
    Build one SWE-bench leaderboard result with every kept field.

    :param overrides: field values that replace the defaults
    :return: one result, as in `data/leaderboards.json`
    """
    result = {
        "name": "Gemini 3 Flash",
        "model_display": "Gemini 3 Flash",
        "agent": "mini-SWE-agent",
        "agent_org": "SWE-bench",
        "model_org": "Google",
        "date": "2026-02-13",
        "resolved": 72.7,
        "cost": 105.55,
        "instance_cost": 0.21,
        "os_model": False,
        "os_system": True,
        "checked": True,
        "folder": "20260213_mini-v2_gemini-3-flash",
    }
    result.update(overrides)
    return result


class Test_slim_swe_bench(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.slim_swe_bench()`.
    """

    def test1(self) -> None:
        """
        Test that only the kept fields of each result stay.
        """
        # Prepare inputs.
        result = _make_swe_bench_result(logs="s3://logs", trajs="s3://trajs")
        data = {
            "leaderboards": [
                {"name": "Verified", "logo": "x.svg", "results": [result]}
            ]
        }
        # Run test.
        slim = bagutil.slim_swe_bench(data)
        # Check outputs.
        leaderboard = slim["leaderboards"][0]
        self.assertEqual(sorted(leaderboard), ["name", "results"])
        self.assertEqual(
            sorted(leaderboard["results"][0]),
            sorted(bagutil.SWE_BENCH_FIELDS),
        )

    def test2(self) -> None:
        """
        Test that a missing field stays missing, so the loader can flag it.
        """
        # Prepare inputs.
        result = _make_swe_bench_result()
        del result["cost"]
        data = {"leaderboards": [{"name": "Lite", "results": [result]}]}
        # Run test.
        slim = bagutil.slim_swe_bench(data)
        # Check outputs.
        self.assertNotIn("cost", slim["leaderboards"][0]["results"][0])


# #############################################################################
# Test_parse_gaia_page
# #############################################################################


def _make_gaia_page(*, partial: bool = False) -> Dict[str, Any]:
    """
    Build one page of the Hugging Face datasets-server `rows` response.

    :param partial: whether the server says the page is incomplete
    :return: a page with 2 GAIA rows
    """
    rows = []
    for idx, model in enumerate(["AgentIM", "Magentic-One"]):
        row = {
            "model": model,
            "model_family": "GPT-4-turbo",
            "system_prompt": "You are a helpful assistant.",
            "url": "",
            "organisation": "",
            "score": 0.37575757575757573,
            "score_level1": 0.5094339622641509,
            "score_level2": 0.36046511627906974,
            "score_level3": 0.15384615384615385,
            "date": "2024-05-26",
        }
        rows.append({"row_idx": idx, "row": row, "truncated_cells": []})
    page = {"rows": rows, "num_rows_total": 2, "partial": partial}
    return page


class Test_parse_gaia_page(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.parse_gaia_page()`.
    """

    def test1(self) -> None:
        """
        Test that rows lose `system_prompt` and gain `split`.
        """
        # Prepare inputs.
        page = _make_gaia_page()
        # Run test.
        rows = bagutil.parse_gaia_page(page, split="validation")
        # Check outputs.
        self.assertEqual(len(rows), 2)
        self.assertNotIn("system_prompt", rows[0])
        self.assertEqual(rows[0]["split"], "validation")
        self.assertEqual(rows[1]["model"], "Magentic-One")
        self.assertAlmostEqual(rows[0]["score"], 0.37575757575757573)

    def test2(self) -> None:
        """
        Test that a page the server marks as partial is rejected.
        """
        # Prepare inputs.
        page = _make_gaia_page(partial=True)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.parse_gaia_page(page, split="test")


# #############################################################################
# Test_make_provenance_entry
# #############################################################################


class Test_make_provenance_entry(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.make_provenance_entry()`.
    """

    def test1(self) -> None:
        """
        Test that the entry has the file's sha256 and echoes the source.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "sample.txt")
        # Prepare outputs.
        expected = {
            "url": "https://example.com/data.json",
            "revision": "abc123",
            "retrieved": "2026-11-20",
            "sha256": (
                "ba7816bf8f01cfea414140de5dae2223"
                "b00361a396177a9cb410ff61f20015ad"
            ),
        }
        # Run test.
        actual = bagutil.make_provenance_entry(
            file_name,
            url="https://example.com/data.json",
            revision="abc123",
            retrieved="2026-11-20",
        )
        # Check outputs.
        self.assertEqual(actual, expected)


# #############################################################################
# Test__download_json
# #############################################################################


def _http_error(code: int) -> urllib.error.HTTPError:
    """
    Build the error `urllib` raises for an HTTP status code.

    :param code: HTTP status code
    :return: the error
    """
    error = urllib.error.HTTPError(
        "https://example.com/data.json", code, "error", {}, None
    )
    return error


class Test__download_json(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils._download_json()`.

    The network is replaced by a fake `urlopen`, so no request is made.
    """

    def test1(self) -> None:
        """
        Test that a temporary server error (502) is retried.
        """
        # Prepare inputs.
        response = io.BytesIO(b'{"rows": []}')
        side_effect = [_http_error(502), response]
        # Run test.
        with umock.patch.object(
            urllib.request, "urlopen", side_effect=side_effect
        ) as urlopen:
            data = bagutil._download_json(
                "https://example.com/data.json", wait_in_secs=0.0
            )
        # Check outputs.
        self.assertEqual(data, {"rows": []})
        self.assertEqual(urlopen.call_count, 2)

    def test2(self) -> None:
        """
        Test that a client error (404) fails at once, without retrying.
        """
        # Prepare inputs.
        side_effect = [_http_error(404)]
        # Run test and check outputs.
        with umock.patch.object(
            urllib.request, "urlopen", side_effect=side_effect
        ) as urlopen:
            with self.assertRaises(urllib.error.HTTPError):
                bagutil._download_json(
                    "https://example.com/data.json", wait_in_secs=0.0
                )
        self.assertEqual(urlopen.call_count, 1)

    def test3(self) -> None:
        """
        Test that the last error is raised once every attempt failed.
        """
        # Prepare inputs.
        side_effect = [_http_error(503)] * 3
        # Run test and check outputs.
        with umock.patch.object(
            urllib.request, "urlopen", side_effect=side_effect
        ) as urlopen:
            with self.assertRaises(urllib.error.HTTPError):
                bagutil._download_json(
                    "https://example.com/data.json",
                    n_attempts=3,
                    wait_in_secs=0.0,
                )
        self.assertEqual(urlopen.call_count, 3)


# #############################################################################
# Test_build_scores_table
# #############################################################################


class Test_build_scores_table(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.build_scores_table()`.

    Each fixture is a mini `raw/` dir with 3 SWE-bench results, GAIA rows and
    `provenance.json`.
    """

    def test1(self) -> None:
        """
        Test that both benchmarks load, with the source of each file.
        """
        # Prepare inputs.
        raw_dir = os.path.join(self.get_input_dir(), "raw")
        # Run test.
        df = bagutil.build_scores_table(raw_dir)
        # Check outputs.
        # 3 SWE-bench rows, plus 4 rows for each of the 2 GAIA submissions.
        self.assertEqual(len(df), 11)
        self.assertEqual(set(df["benchmark"]), {"swe_bench", "gaia"})
        source_urls = df.groupby("benchmark")["source_url"].unique()
        self.assertEqual(
            list(source_urls["swe_bench"]),
            ["https://example.com/swe_bench_leaderboards.json"],
        )
        self.assertEqual(
            list(source_urls["gaia"]),
            ["https://example.com/gaia_results.json.gz"],
        )
        self.assertEqual(list(df.index), list(range(11)))

    def test2(self) -> None:
        """
        Test that an exact duplicate GAIA submission is dropped.
        """
        # Prepare inputs.
        raw_dir = os.path.join(self.get_input_dir(), "raw")
        # Run test.
        df = bagutil.build_scores_table(raw_dir)
        # Check outputs.
        self.assertEqual(len(df), 11)
        self.assertFalse(df.duplicated().any())

    def test3(self) -> None:
        """
        Test that a snapshot whose sha256 doesn't match is rejected.
        """
        # Prepare inputs.
        raw_dir = os.path.join(self.get_input_dir(), "raw")
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as cm:
            bagutil.build_scores_table(raw_dir)
        self.assertIn("sha256", str(cm.exception))
        self.assertIn("gaia_results.json", str(cm.exception))


# #############################################################################
# Test__from_json
# #############################################################################


class Test__from_json(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils._from_json()`.
    """

    def test1(self) -> None:
        """
        Test that a gzipped and a plain JSON file give the same object.
        """
        # Prepare inputs.
        input_dir = self.get_input_dir()
        # Prepare outputs.
        expected = [{"model": "AgentIM", "score": 0.5}]
        # Run test.
        plain = bagutil._from_json(os.path.join(input_dir, "rows.json"))
        gzipped = bagutil._from_json(os.path.join(input_dir, "rows.json.gz"))
        # Check outputs.
        self.assertEqual(plain, expected)
        self.assertEqual(gzipped, expected)


# #############################################################################
# Test__to_json_gz
# #############################################################################


class Test__to_json_gz(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils._to_json_gz()`.
    """

    def test1(self) -> None:
        """
        Test that the same object always gives the same bytes, so its sha256
        in `provenance.json` is stable.
        """
        # Prepare inputs.
        scratch_dir = self.get_scratch_space()
        obj = [{"model": "AgentIM", "score": 0.5}]
        file_name1 = os.path.join(scratch_dir, "rows1.json.gz")
        file_name2 = os.path.join(scratch_dir, "rows2.json.gz")
        # Run test.
        bagutil._to_json_gz(file_name1, obj)
        bagutil._to_json_gz(file_name2, obj)
        # Check outputs.
        with open(file_name1, "rb") as file1, open(file_name2, "rb") as file2:
            self.assertEqual(file1.read(), file2.read())
        self.assertEqual(bagutil._from_json(file_name1), obj)


# #############################################################################
# Plots
# #############################################################################


class Test_plot_audit_comparison(hunitest.TestCase):
    """
    Test that unknown denominators do not acquire invented intervals.
    """

    def test1(self) -> None:
        """
        Test a measured audit interval alongside a point-only published score.
        """
        comparison = pd.DataFrame({
            "label": ["Synthetic audit", "Published aggregate"],
            "accuracy": [0.4, 0.25],
            "ci_low": [0.2, float("nan")],
            "ci_high": [0.6, float("nan")],
        })
        original = comparison.copy(deep=True)
        ax = bagutil.plot_audit_comparison(comparison)
        self.addCleanup(plt.close, ax.figure)
        self.assertEqual(len(ax.containers), 1)
        segment = ax.containers[0].lines[2][0].get_segments()[0]
        self.assertEqual(segment.tolist(), [[0.2, 0.0], [0.6, 0.0]])
        self.assertEqual(ax.get_xlim(), (0.0, 1.0))
        self.assertEqual(
            [label.get_text() for label in ax.get_yticklabels()],
            comparison["label"].tolist(),
        )
        pd.testing.assert_frame_equal(comparison, original)


class Test_plot_best_score_over_time(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.plot_best_score_over_time()`.
    """

    def helper(
        self, df: pd.DataFrame, dates: List[str], scores: List[float]
    ) -> None:
        """
        Check the plotted series and preservation of the input table.

        :param df: unified scores table
        :param dates: expected dates, in ascending order
        :param scores: expected cumulative best scores
        """
        benchmark = "swe_bench"
        split = "verified"
        original = df.copy(deep=True)
        # Run test.
        ax = bagutil.plot_best_score_over_time(
            df, benchmark=benchmark, split=split
        )
        self.addCleanup(plt.close, ax.figure)
        # Check the single line, including chronology and same-date aggregation.
        self.assertEqual(len(ax.lines), 1)
        line = ax.lines[0]
        actual_dates = pd.to_datetime(line.get_xdata()).strftime("%Y-%m-%d")
        self.assert_equal(str(list(actual_dates)), str(dates))
        self.assert_equal(str(line.get_ydata().tolist()), str(scores))
        pd.testing.assert_frame_equal(df, original)

    def test1(self) -> None:
        """
        Test that a later lower score does not decrease the best score.
        """
        # Prepare inputs.
        dates = ["2024-01-01", "2024-06-01", "2025-01-01"]
        scores = [0.2, 0.1, 0.5]
        df = pd.concat(
            [
                _make_row(date=date, score=score)
                for date, score in zip(dates, scores)
            ],
            ignore_index=True,
        )
        # Prepare outputs.
        expected = [0.2, 0.2, 0.5]
        # Run test and check outputs.
        self.helper(df, dates, expected)

    def test2(self) -> None:
        """
        Test date sorting, daily maxima, and benchmark/split/level selection.
        """
        # Prepare inputs.
        df = pd.concat(
            [
                _make_row(date="2025-01-01", score=0.6),
                _make_row(date="2024-01-01", score=0.3),
                _make_row(date="2024-01-01", score=0.4),
                _make_row(benchmark="gaia", score=0.99),
                _make_row(split="lite", score=0.99),
                _make_row(difficulty="level1", score=0.99),
            ],
            ignore_index=True,
        )
        # Prepare outputs.
        dates = ["2024-01-01", "2025-01-01"]
        scores = [0.4, 0.6]
        # Run test and check outputs.
        self.helper(df, dates, scores)

    def test3(self) -> None:
        """
        Test that an absent benchmark/split gives a clear error.
        """
        # Prepare inputs.
        df = _make_row()
        benchmark = "gaia"
        split = "test"
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.plot_best_score_over_time(
                df, benchmark=benchmark, split=split
            )


# #############################################################################
# Reproducibility audit
# #############################################################################


class Test_score_gaia_answer(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.score_gaia_answer()`.
    """

    def helper(self, prediction: str, truth: str, expected: bool) -> None:
        """
        Check official scoring behavior without exposing answer text.

        All examples are synthetic and contain no GAIA dataset answers.

        :param prediction: synthetic model answer
        :param truth: synthetic reference answer
        :param expected: expected correctness
        """
        # Run test and capture any answer-bearing diagnostic output.
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            actual = bagutil.score_gaia_answer(prediction, truth)
        # Check outputs.
        self.assertIs(actual, expected)
        self.assert_equal(output.getvalue(), "")

    def test1(self) -> None:
        """
        Test that numerically equivalent integer and decimal answers match.
        """
        # Prepare inputs.
        prediction = "3"
        truth = "3.0"
        # Prepare outputs.
        expected = True
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test2(self) -> None:
        """
        Test that currency symbols and thousands separators are normalized.
        """
        # Prepare inputs.
        prediction = "$1,000"
        truth = "1000"
        # Prepare outputs.
        expected = True
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test3(self) -> None:
        """
        Test that all whitespace, including internal spaces, is removed.
        """
        # Prepare inputs.
        prediction = "sea gull"
        truth = "seagull"
        # Prepare outputs.
        expected = True
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test4(self) -> None:
        """
        Test case folding and ASCII punctuation removal for plain text.
        """
        # Prepare inputs.
        prediction = "Paris"
        truth = "paris."
        # Prepare outputs.
        expected = True
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test5(self) -> None:
        """
        Test whitespace normalization inside an ordered numeric list.
        """
        # Prepare inputs.
        prediction = "1, 2, 3"
        truth = "1,2,3"
        # Prepare outputs.
        expected = True
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test6(self) -> None:
        """
        Test that lists of different lengths do not match.
        """
        # Prepare inputs.
        prediction = "1,2"
        truth = "1,2,3"
        # Prepare outputs.
        expected = False
        # Run test and check outputs, including the official generic warning.
        with self.assertWarns(UserWarning):
            self.helper(prediction, truth, expected)

    def test7(self) -> None:
        """
        Test that unsupported units are not stripped from a numeric answer.
        """
        # Prepare inputs.
        prediction = "3 km"
        truth = "3"
        # Prepare outputs.
        expected = False
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test8(self) -> None:
        """
        Test that list order matters.
        """
        # Prepare inputs.
        prediction = "3,2,1"
        truth = "1,2,3"
        # Prepare outputs.
        expected = False
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test9(self) -> None:
        """
        Test that punctuation is retained for textual list elements.
        """
        # Prepare inputs.
        prediction = "Paris,London"
        truth = "Paris.,London"
        # Prepare outputs.
        expected = False
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test10(self) -> None:
        """
        Test that semicolons and commas both separate list elements.
        """
        # Prepare inputs.
        prediction = "1; 2; 3"
        truth = "1,2,3"
        # Prepare outputs.
        expected = True
        # Run test and check outputs.
        self.helper(prediction, truth, expected)

    def test11(self) -> None:
        """
        Test that different numeric values do not match.
        """
        # Prepare inputs.
        prediction = "4"
        truth = "5"
        # Prepare outputs.
        expected = False
        # Run test and check outputs.
        self.helper(prediction, truth, expected)


class Test_select_audit_tasks(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.select_audit_tasks()`.
    """

    def helper(self, exclusions: Dict[str, str]) -> pd.DataFrame:
        """
        Select a small synthetic sample without accessing GAIA.

        :param exclusions: synthetic task IDs and exclusion reasons
        :return: sample manifest, including unselected and excluded IDs
        """
        task_ids = ["task-d", "task-b", "task-c", "task-a"]
        n_tasks = 2
        seed = 42
        actual = bagutil.select_audit_tasks(
            task_ids, n_tasks=n_tasks, seed=seed, exclusions=exclusions
        )
        return actual

    def test1(self) -> None:
        """
        Test a fixed sample with every candidate ID recorded.
        """
        # Prepare inputs.
        exclusions: Dict[str, str] = {}
        # Prepare outputs.
        expected = pd.DataFrame(
            {
                "task_id": ["task-a", "task-b", "task-c", "task-d"],
                "selected": [True, False, False, True],
                "exclusion_reason": ["", "", "", ""],
            }
        )
        # Run test.
        actual = self.helper(exclusions)
        # Check outputs.
        pd.testing.assert_frame_equal(actual, expected)

    def test2(self) -> None:
        """
        Test input-order independence and unchanged global random state.
        """
        # Prepare inputs.
        task_ids = ["task-a", "task-c", "task-b", "task-d"]
        original_ids = task_ids.copy()
        n_tasks = 2
        seed = 42
        exclusions: Dict[str, str] = {}
        random_state = random.getstate()
        # Prepare outputs.
        expected = self.helper(exclusions)
        # Run test.
        actual = bagutil.select_audit_tasks(
            task_ids, n_tasks=n_tasks, seed=seed, exclusions=exclusions
        )
        # Check outputs.
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(random.getstate(), random_state)
        self.assertEqual(task_ids, original_ids)

    def test3(self) -> None:
        """
        Test that an excluded task stays in the manifest with its reason.
        """
        # Prepare inputs.
        exclusions = {"task-b": "unsupported_audio"}
        # Prepare outputs.
        expected = pd.DataFrame(
            {
                "task_id": ["task-a", "task-b", "task-c", "task-d"],
                "selected": [True, False, False, True],
                "exclusion_reason": ["", "unsupported_audio", "", ""],
            }
        )
        # Run test.
        actual = self.helper(exclusions)
        # Check outputs.
        pd.testing.assert_frame_equal(actual, expected)

    def test4(self) -> None:
        """
        Test that insufficient eligible questions cannot shrink the sample.
        """
        # Prepare inputs.
        exclusions = {
            "task-a": "unsupported_audio",
            "task-b": "unsupported_image",
            "task-c": "unsupported_video",
        }
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self.helper(exclusions)

    def test5(self) -> None:
        """
        Test that duplicate candidate IDs cannot bias sampling.
        """
        # Prepare inputs.
        task_ids = ["task-a", "task-a", "task-b"]
        n_tasks = 2
        seed = 42
        exclusions: Dict[str, str] = {}
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.select_audit_tasks(
                task_ids, n_tasks=n_tasks, seed=seed, exclusions=exclusions
            )


class Test_wilson_interval(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.wilson_interval()`.
    """

    def helper(
        self, k: int, n: int, expected: Tuple[float, float], *, z: float = 1.96
    ) -> None:
        """
        Compare with reference bounds computed using 50-digit Decimal math.

        :param k: number correct
        :param n: number evaluated
        :param expected: reference lower and upper bounds
        :param z: normal critical value
        """
        # Run test.
        actual = bagutil.wilson_interval(k, n, z=z)
        # Check outputs.
        self.assertAlmostEqual(actual[0], expected[0], places=12)
        self.assertAlmostEqual(actual[1], expected[1], places=12)

    def test1(self) -> None:
        """
        Test zero correct answers out of twenty.
        """
        # Prepare inputs.
        k, n = 0, 20
        # Prepare outputs.
        expected = (0.0, 0.1611301254949332)
        # Run test and check outputs.
        self.helper(k, n, expected)

    def test2(self) -> None:
        """
        Test the published level-1 result of sixteen out of fifty-three.
        """
        # Prepare inputs.
        k, n = 16, 53
        # Prepare outputs.
        expected = (0.1951814028760717, 0.4353708686996756)
        # Run test and check outputs.
        self.helper(k, n, expected)

    def test3(self) -> None:
        """
        Test twenty correct answers out of twenty.
        """
        # Prepare inputs.
        k, n = 20, 20
        # Prepare outputs.
        expected = (0.8388698745050668, 1.0)
        # Run test and check outputs.
        self.helper(k, n, expected)

    def test4(self) -> None:
        """
        Test a non-default critical value.
        """
        # Prepare inputs.
        k, n, z = 1, 2, 1.0
        # Prepare outputs.
        expected = (0.2113248654051871, 0.7886751345948129)
        # Run test and check outputs.
        self.helper(k, n, expected, z=z)

    def test5(self) -> None:
        """
        Test that an interval is not reported for zero evaluated questions.
        """
        # Prepare inputs.
        k, n = 0, 0
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.wilson_interval(k, n)


class Test_summarize_audit_results(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.summarize_audit_results()`.
    """

    def helper(self, expected_rows: List[List[Any]]) -> None:
        """
        Check a synthetic CSV summary, including counts and token totals.

        :param expected_rows: expected rows in the summary column order
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "audit.csv")
        # Prepare outputs.
        columns = [
            "model_id", "framework", "n_questions", "n_correct", "accuracy",
            "ci_low", "ci_high", "total_steps", "total_tokens",
            "first_run_date", "last_run_date",
        ]
        expected = pd.DataFrame(expected_rows, columns=columns)
        # Run test.
        actual = bagutil.summarize_audit_results(file_name)
        # Check outputs.
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)

    def test1(self) -> None:
        """
        Test boolean parsing, accuracy, intervals, totals, and run dates.
        """
        # Prepare outputs.
        expected = [[
            "model-a", "codeagent-1.0", 3, 2, 2 / 3,
            0.2076549551264879, 0.9385096847238395, 6, 100,
            "2026-12-01", "2026-12-02",
        ]]
        # Run test and check outputs.
        self.helper(expected)

    def test2(self) -> None:
        """
        Test that different models are summarized separately.
        """
        # Prepare outputs.
        expected = [
            [
                model, "codeagent-1.0", 3, 2, 2 / 3,
                0.2076549551264879, 0.9385096847238395, 6, 100,
                "2026-12-01", "2026-12-02",
            ]
            for model in ["model-a", "model-b"]
        ]
        # Run test and check outputs.
        self.helper(expected)

    def test3(self) -> None:
        """
        Test a header-only CSV before any questions have been evaluated.
        """
        # Prepare outputs.
        expected: List[List[Any]] = []
        # Run test and check outputs.
        self.helper(expected)

    def test4(self) -> None:
        """
        Test that repeated results for the same task and setup are rejected.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "audit.csv")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.summarize_audit_results(file_name)

    def test5(self) -> None:
        """
        Test that an unrecognized correctness value is not treated as true.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "audit.csv")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.summarize_audit_results(file_name)

    def test6(self) -> None:
        """
        Test that fractional token counts are rejected.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "audit.csv")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.summarize_audit_results(file_name)
