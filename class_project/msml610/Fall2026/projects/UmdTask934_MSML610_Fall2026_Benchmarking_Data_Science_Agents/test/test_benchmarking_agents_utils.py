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

import helpers.hio as hio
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
# Test_load_model_aliases
# #############################################################################


class Test_load_model_aliases(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.load_model_aliases()`.
    """

    def test1(self) -> None:
        """
        Test that aliases load, keyed by benchmark scope and name.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "model_aliases.csv")
        # Run test.
        aliases = bagutil.load_model_aliases(file_name)
        # Check outputs.
        self.assertEqual(aliases[("all", "claude-sonnet-4")], "claude-4-sonnet")
        self.assertEqual(aliases[("dsbench", "claude")], "claude-3.5-sonnet")
        self.assertEqual(len(aliases), 3)

    def test2(self) -> None:
        """
        Test that a duplicate key, an empty name and a chain are rejected.
        """
        for name in ["duplicate.csv", "empty.csv", "chain.csv"]:
            file_name = os.path.join(self.get_input_dir(), name)
            # Run test and check outputs.
            with self.assertRaises(AssertionError, msg=name):
                bagutil.load_model_aliases(file_name)

    def test3(self) -> None:
        """
        Test the committed alias file: normalized keys, no merged releases.
        """
        # Prepare inputs.
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_name = os.path.join(project_dir, "data", bagutil.ALIASES_FILE)
        # Run test.
        aliases = bagutil.load_model_aliases(file_name)
        # Check outputs: keys and names are in `normalize_model_name()` form,
        # so none can silently miss.
        for (_, model), canonical in aliases.items():
            self.assertEqual(model, bagutil.normalize_model_name(model))
            self.assertEqual(canonical, bagutil.normalize_model_name(canonical))
        # The two Claude 3.5 Sonnet releases keep dated names; an undated name
        # stays undated, since it can be either release.
        june = "claude-3.5-sonnet-20240620"
        self.assertEqual(aliases[("all", "claude-3-5-sonnet-20240620")], june)
        self.assertEqual(aliases[("dsbench", "claude")], june)
        self.assertEqual(
            aliases[("all", "claude-3-5-sonnet")], "claude-3.5-sonnet"
        )
        # Different releases are not merged.
        self.assertNotIn(("all", "deepseek-v3-0324"), aliases)
        self.assertNotIn(("all", "devstral-small-2512"), aliases)
        # Spelling variants without a dash map to the canonical name.
        self.assertEqual(aliases[("all", "gpt5")], "gpt-5")
        self.assertEqual(aliases[("all", "gpt4.1")], "gpt-4.1")
        self.assertEqual(aliases[("all", "gemini2.5-flash")], "gemini-2.5-flash")
        self.assertEqual(aliases[("all", "gpt-o3")], "o3")


# #############################################################################
# Test_apply_model_aliases
# #############################################################################


class Test_apply_model_aliases(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.apply_model_aliases()`.
    """

    def test1(self) -> None:
        """
        Test that global and benchmark-scoped aliases are applied.
        """
        # Prepare inputs.
        df = pd.concat(
            [
                _make_row(benchmark="gaia", model_raw="Gemini 3 Pro Preview",
                          model="gemini-3-pro-preview"),
                _make_row(benchmark="dsbench", model_raw="Claude",
                          model="claude"),
                _make_row(benchmark="gaia", model_raw="Claude", model="claude"),
            ],
            ignore_index=True,
        )
        aliases = {
            ("all", "gemini-3-pro-preview"): "gemini-3-pro",
            ("dsbench", "claude"): "claude-3.5-sonnet",
        }
        # Run test.
        actual = bagutil.apply_model_aliases(df, aliases)
        # Check outputs: the GAIA "claude" is ambiguous and stays.
        self.assertEqual(
            actual["model"].tolist(),
            ["gemini-3-pro", "claude-3.5-sonnet", "claude"],
        )
        self.assertEqual(actual["model_raw"].tolist(), df["model_raw"].tolist())
        self.assertEqual(df["model"].iloc[0], "gemini-3-pro-preview")


# #############################################################################
# Test_get_model_coverage
# #############################################################################


class Test_get_model_coverage(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.get_model_coverage()`.
    """

    def test1(self) -> None:
        """
        Test the benchmarks of each model, overall rows only, no unknown.
        """
        # Prepare inputs.
        df = pd.concat(
            [
                _make_row(benchmark="swe_bench", model="gpt-4o"),
                _make_row(benchmark="gaia", model="gpt-4o", split="test"),
                _make_row(benchmark="dsbench", model="gpt-4o"),
                _make_row(benchmark="gaia", model="o3", difficulty="level1"),
                _make_row(benchmark="swe_bench", model="o3"),
                _make_row(benchmark="gaia", model="unknown"),
            ],
            ignore_index=True,
        )
        # Run test.
        cov = bagutil.get_model_coverage(df)
        # Check outputs.
        self.assertEqual(list(cov.index), ["gpt-4o", "o3"])
        self.assertEqual(cov.loc["gpt-4o", "n_benchmarks"], 3)
        self.assertEqual(cov.loc["o3", "n_benchmarks"], 1)
        self.assertTrue(cov.loc["gpt-4o", "dsbench"])
        self.assertFalse(cov.loc["gpt-4o", "mle_bench"])
        self.assertEqual(
            list(cov.columns), bagutil.BENCHMARKS + ["n_benchmarks"]
        )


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
# Test_load_mle_bench
# #############################################################################


class Test_load_mle_bench(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.load_mle_bench()`.
    """

    def helper(self) -> pd.DataFrame:
        """
        Load the README fixture of the current test.
        """
        file_name = os.path.join(self.get_input_dir(), "README.md")
        df = bagutil.load_mle_bench(
            file_name,
            source_url="https://example.com/README.md",
            retrieved="2026-12-01",
        )
        return df

    def test1(self) -> None:
        """
        Test that the main table loads, with marked-up cells cleaned.
        """
        # Run test.
        df = self.helper()
        # Check outputs: 4 agents x 4 difficulties, the extra table ignored.
        self.assertEqual(list(df.columns), bagutil.SCHEMA_COLUMNS)
        self.assertEqual(len(df), 16)
        self.assertEqual(set(df["split"]), {"main"})
        self.assertEqual(
            set(df["difficulty"]), {"low", "medium", "high", "all"}
        )
        row = df[(df["agent"] == "CAIR MARS+") & (df["difficulty"] == "all")]
        self.assertAlmostEqual(row["score"].item(), 0.6267)
        self.assertEqual(row["model"].item(), "gemini-3-pro-preview")
        self.assertEqual(row["date"].item(), "2026-02-17")
        pi_evolve = df[df["agent"] == "PiEvolve (Fractal AI Research)"]
        self.assertEqual(pi_evolve["model_raw"].iloc[0], "Gemini-3-Pro-Preview")
        self.assertNotIn("Disarray", set(df["agent"]))

    def test2(self) -> None:
        """
        Test that score cells with an error bar or a footnote parse.
        """
        # Run test and check outputs.
        self.assertAlmostEqual(
            bagutil._parse_mle_bench_score("80.3 ± 1.52"), 0.803
        )
        self.assertAlmostEqual(
            bagutil._parse_mle_bench_score("40.0 ± 0.00[^3]"), 0.4
        )
        self.assertAlmostEqual(bagutil._parse_mle_bench_score(" 40.0 "), 0.4)

    def test3(self) -> None:
        """
        Test that a renamed column is reported by name.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as cm:
            self.helper()
        self.assertIn("All (%)", str(cm.exception))


# #############################################################################
# Test_load_dsbench
# #############################################################################


class Test_load_dsbench(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.load_dsbench()`.
    """

    def helper(self, file_name: str) -> pd.DataFrame:
        """
        Load a DSBench CSV with fixed provenance.
        """
        df = bagutil.load_dsbench(
            file_name,
            source_url="https://arxiv.org/abs/2409.07703v3",
            date="2025-04-11",
            retrieved="2026-12-01",
        )
        return df

    def test1(self) -> None:
        """
        Test the metric of each split, the scale and an empty cost.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "dsbench.csv")
        # Run test.
        df = self.helper(file_name)
        # Check outputs.
        self.assertEqual(list(df.columns), bagutil.SCHEMA_COLUMNS)
        self.assertEqual(df["metric"].tolist(), ["accuracy", "rpg", "accuracy"])
        self.assertEqual(df["agent"].tolist()[:2], ["Model-only", "AutoGen"])
        self.assertAlmostEqual(df["score"].iloc[0], 0.2811)
        self.assertTrue(pd.isna(df["cost_usd"].iloc[2]))
        self.assertEqual(set(df["benchmark"]), {"dsbench"})

    def test2(self) -> None:
        """
        Test that the committed file matches the paper's Tables 4 and 6.
        """
        # Prepare inputs.
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_name = os.path.join(project_dir, "data", "manual", "dsbench.csv")
        # Run test.
        df = self.helper(file_name)
        # Check outputs: row counts and spot values.
        counts = df.groupby("split").size().to_dict()
        self.assertEqual(counts, {"data_analysis": 19, "data_modeling": 10})
        gpt4o = df[(df["agent"] == "AutoGen") & (df["model_raw"] == "GPT-4o")]
        self.assertEqual(sorted(gpt4o["score"].round(4)), [0.3412, 0.3474])
        gemini = df[df["model_raw"] == "Gemini"]
        self.assertAlmostEqual(gemini["score"].item(), 0.3155)
        self.assertAlmostEqual(gemini["cost_usd"].item(), 18.26)

    def test3(self) -> None:
        """
        Test that a score typed outside 0-100 is rejected.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "dsbench.csv")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self.helper(file_name)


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
# Test_update_provenance
# #############################################################################


def _provenance_entry(name: str) -> Dict[str, str]:
    """
    Build a fake provenance entry.

    :param name: tag that makes the entry distinct
    :return: dict with the provenance fields
    """
    entry = {
        "url": f"https://example.com/{name}",
        "revision": name,
        "retrieved": "2026-12-01",
        "sha256": name * 4,
    }
    return entry


class Test_update_provenance(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.update_provenance()`.
    """

    def helper(self, old: Dict[str, Any], new: Dict[str, Any]) -> Dict:
        """
        Write `old` as `provenance.json`, update it with `new`, read it back.
        """
        file_name = os.path.join(self.get_scratch_space(), "provenance.json")
        hio.to_json(file_name, old)
        bagutil.update_provenance(file_name, new)
        actual = hio.from_json(file_name)
        return actual

    def test1(self) -> None:
        """
        Test that a new entry is added and existing entries are kept.
        """
        # Prepare inputs.
        old = {"swe_bench_leaderboards.json": _provenance_entry("swe")}
        new = {"mle_bench_readme.md": _provenance_entry("mle")}
        # Run test.
        actual = self.helper(old, new)
        # Check outputs.
        self.assertEqual(
            actual["swe_bench_leaderboards.json"], _provenance_entry("swe")
        )
        self.assertEqual(actual["mle_bench_readme.md"], _provenance_entry("mle"))

    def test2(self) -> None:
        """
        Test that refetching one benchmark doesn't touch the other entries.
        """
        # Prepare inputs.
        old = {
            "gaia_results.json.gz": _provenance_entry("gaia"),
            "mle_bench_readme.md": _provenance_entry("mle1"),
        }
        new = {"mle_bench_readme.md": _provenance_entry("mle2")}
        # Run test.
        actual = self.helper(old, new)
        # Check outputs.
        self.assertEqual(
            actual["gaia_results.json.gz"], _provenance_entry("gaia")
        )
        self.assertEqual(
            actual["mle_bench_readme.md"], _provenance_entry("mle2")
        )


# #############################################################################
# Test_build_scores_table
# #############################################################################


class Test_build_scores_table(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.build_scores_table()`.

    Each fixture is a mini `raw/` dir with 3 SWE-bench results, GAIA rows, 4
    MLE-bench agents and `provenance.json`.
    """

    def test1(self) -> None:
        """
        Test that all 3 benchmarks load, with the source of each file.
        """
        # Prepare inputs.
        raw_dir = os.path.join(self.get_input_dir(), "raw")
        # Run test.
        df = bagutil.build_scores_table(raw_dir)
        # Check outputs.
        # 3 SWE-bench rows, 4 rows for each of the 2 GAIA submissions, and 4
        # rows for each of the 4 MLE-bench agents.
        self.assertEqual(len(df), 27)
        self.assertEqual(
            set(df["benchmark"]), {"swe_bench", "gaia", "mle_bench"}
        )
        source_urls = df.groupby("benchmark")["source_url"].unique()
        self.assertEqual(
            list(source_urls["swe_bench"]),
            ["https://example.com/swe_bench_leaderboards.json"],
        )
        self.assertEqual(
            list(source_urls["gaia"]),
            ["https://example.com/gaia_results.json.gz"],
        )
        self.assertEqual(
            list(source_urls["mle_bench"]),
            ["https://example.com/mle_bench_readme.md"],
        )
        self.assertEqual(list(df.index), list(range(27)))

    def test2(self) -> None:
        """
        Test that an exact duplicate GAIA submission is dropped.
        """
        # Prepare inputs.
        raw_dir = os.path.join(self.get_input_dir(), "raw")
        # Run test.
        df = bagutil.build_scores_table(raw_dir)
        # Check outputs.
        self.assertEqual(len(df), 27)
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

    def test4(self) -> None:
        """
        Test that the hand-typed DSBench rows are added from `manual_dir`.
        """
        # Prepare inputs.
        raw_dir = os.path.join(self.get_input_dir(), "raw")
        manual_dir = os.path.join(self.get_input_dir(), "manual")
        # Run test.
        df = bagutil.build_scores_table(raw_dir, manual_dir=manual_dir)
        # Check outputs: the 27 rows of test1 plus 3 DSBench rows.
        self.assertEqual(len(df), 30)
        dsbench = df[df["benchmark"] == "dsbench"]
        self.assertEqual(
            set(dsbench["source_url"]), {"https://arxiv.org/abs/2409.07703v3"}
        )
        self.assertEqual(set(dsbench["date"]), {"2025-04-11"})

    def test5(self) -> None:
        """
        Test that the alias map is applied, keeping the published names.
        """
        # Prepare inputs.
        raw_dir = os.path.join(self.get_input_dir(), "raw")
        manual_dir = os.path.join(self.get_input_dir(), "manual")
        aliases_file = os.path.join(self.get_input_dir(), "model_aliases.csv")
        # Run test.
        df = bagutil.build_scores_table(
            raw_dir, manual_dir=manual_dir, aliases_file=aliases_file
        )
        # Check outputs: the 4 MLE-bench fixture agents use Gemini 3 Pro
        # Preview (3 of them) or GPT-4o.
        mle = df[(df["benchmark"] == "mle_bench") & (df["difficulty"] == "all")]
        self.assertEqual(
            sorted(mle["model"]), ["gemini-3-pro"] * 3 + ["gpt-4o-2024-08-06"]
        )
        self.assertIn("Gemini-3-Pro-Preview", set(mle["model_raw"]))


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
# Test_load_taxonomy
# #############################################################################


class Test_load_taxonomy(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.load_taxonomy()`.
    """

    def test1(self) -> None:
        """
        Test that the committed file covers every loaded benchmark.
        """
        # Prepare inputs.
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_name = os.path.join(project_dir, "data", bagutil.TAXONOMY_FILE)
        # Run test.
        taxonomy = bagutil.load_taxonomy(file_name)
        # Check outputs.
        loaded = taxonomy.loc[taxonomy["in_table"] == "yes", "benchmark"]
        self.assertEqual(set(loaded), set(bagutil.BENCHMARKS))
        self.assertTrue(taxonomy["benchmark"].is_unique)

    def test2(self) -> None:
        """
        Test that a loaded benchmark missing from the file is rejected.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "taxonomy.csv")
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as cm:
            bagutil.load_taxonomy(file_name)
        self.assertIn("dsbench", str(cm.exception))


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


    def test4(self) -> None:
        """
        Test that an MLE-bench selection plots, titled with its name.
        """
        # Prepare inputs.
        df = pd.concat(
            [
                _make_row(benchmark="mle_bench", split="main", score=0.2),
                _make_row(
                    benchmark="mle_bench",
                    split="main",
                    score=0.4,
                    date="2025-06-01",
                ),
            ],
            ignore_index=True,
        )
        # Run test.
        ax = bagutil.plot_best_score_over_time(
            df, benchmark="mle_bench", split="main"
        )
        # Check outputs.
        self.assertIn("MLE-bench", ax.get_title())
        plt.close(ax.figure)


class Test_plot_taxonomy_heatmap(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.plot_taxonomy_heatmap()`.
    """

    def test1(self) -> None:
        """
        Test one row per benchmark and one column per tool.
        """
        # Prepare inputs.
        file_name = os.path.join(self.get_input_dir(), "taxonomy.csv")
        taxonomy = pd.read_csv(file_name, dtype=str, keep_default_na=False)
        # Run test.
        ax = bagutil.plot_taxonomy_heatmap(taxonomy)
        # Check outputs.
        rows = [label.get_text() for label in ax.get_yticklabels()]
        self.assertEqual(rows, ["gaia", "swe_bench"])
        columns = [label.get_text() for label in ax.get_xticklabels()]
        self.assertEqual(
            columns,
            ["python", "bash", "web_browser", "file_io", "sql", "vision"],
        )
        # GAIA needs a web browser; SWE-bench doesn't.
        cells = ax.images[0].get_array()
        self.assertEqual(cells[0][2], 1)
        self.assertEqual(cells[1][2], 0)
        plt.close(ax.figure)


# #############################################################################
# Correlation
# #############################################################################


class Test_get_model_scores(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.get_model_scores()`.
    """

    def test1(self) -> None:
        """
        Test max and median aggregation, split selection, and missing values.
        """
        # Prepare inputs.
        df = pd.concat(
            [
                _make_row(model="gpt-4o", score=0.4, agent="Agent A"),
                _make_row(model="gpt-4o", score=0.8, agent="Agent B"),
                _make_row(
                    benchmark="gaia",
                    split="test",
                    model="gpt-4o",
                    score=0.7,
                ),
                _make_row(
                    benchmark="gaia",
                    split="test",
                    model="gpt-4o",
                    difficulty="level1",
                    score=0.99,
                ),
                _make_row(model="o3", score=0.6),
                _make_row(model="unknown", score=1.0),
            ],
            ignore_index=True,
        )
        splits = {"swe_bench": "verified", "gaia": "test", "mle_bench": "main"}
        # Run tests.
        maximum = bagutil.get_model_scores(df, splits=splits)
        median = bagutil.get_model_scores(df, splits=splits, agg="median")
        # Check outputs.
        self.assertEqual(list(maximum.columns), list(splits))
        self.assertEqual(list(maximum.index), ["gpt-4o", "o3"])
        self.assertAlmostEqual(maximum.loc["gpt-4o", "swe_bench"], 0.8)
        self.assertAlmostEqual(median.loc["gpt-4o", "swe_bench"], 0.6)
        self.assertAlmostEqual(maximum.loc["gpt-4o", "gaia"], 0.7)
        self.assertTrue(pd.isna(maximum.loc["gpt-4o", "mle_bench"]))


class Test_compute_rank_correlations(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.compute_rank_correlations()`.
    """

    def test1(self) -> None:
        """
        Test perfectly matching rankings.
        """
        # Prepare inputs.
        scores = pd.DataFrame(
            {"swe_bench": [0.1, 0.2, 0.3, 0.4, 0.5], "gaia": [1, 2, 3, 4, 5]},
            index=["a", "b", "c", "d", "e"],
        )
        # Run test.
        actual = bagutil.compute_rank_correlations(
            scores, n_boot=50, seed=3
        ).iloc[0]
        # Check outputs.
        self.assertEqual(actual["n"], 5)
        self.assertAlmostEqual(actual["spearman"], 1.0)

    def test2(self) -> None:
        """
        Test perfectly reversed rankings.
        """
        # Prepare inputs.
        scores = pd.DataFrame(
            {"swe_bench": [1, 2, 3, 4, 5], "gaia": [5, 4, 3, 2, 1]}
        )
        # Run test.
        actual = bagutil.compute_rank_correlations(
            scores, n_boot=50, seed=3
        ).iloc[0]
        # Check outputs.
        self.assertAlmostEqual(actual["spearman"], -1.0)

    def test3(self) -> None:
        """
        Test that a pair below the minimum count has no coefficient or CI.
        """
        # Prepare inputs.
        scores = pd.DataFrame(
            {
                "swe_bench": [1, 2, 3, 4],
                "gaia": [4, 3, 2, float("nan")],
            }
        )
        # Run test.
        actual = bagutil.compute_rank_correlations(
            scores, min_n=5, n_boot=20
        ).iloc[0]
        # Check outputs.
        self.assertEqual(actual["n"], 3)
        self.assertTrue(pd.isna(actual["spearman"]))
        self.assertTrue(pd.isna(actual["ci_low"]))
        self.assertTrue(pd.isna(actual["ci_high"]))

    def test4(self) -> None:
        """
        Test that the same seed produces the same confidence interval.
        """
        # Prepare inputs.
        scores = pd.DataFrame(
            {
                "swe_bench": [1, 3, 2, 5, 4, 6],
                "gaia": [2, 1, 4, 3, 6, 5],
            }
        )
        # Run tests.
        actual1 = bagutil.compute_rank_correlations(
            scores, n_boot=100, seed=9
        )
        actual2 = bagutil.compute_rank_correlations(
            scores, n_boot=100, seed=9
        )
        # Check outputs.
        pd.testing.assert_frame_equal(actual1, actual2)


class Test_compute_level_stability(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.compute_level_stability()`.
    """

    def test1(self) -> None:
        """
        Test max-over-agents scores and shared models for each level pair.
        """
        # Prepare inputs.
        df = pd.concat(
            [
                _make_row(
                    benchmark="gaia",
                    split="validation",
                    model="model-a",
                    difficulty="level1",
                    score=0.1,
                    agent="Agent A",
                ),
                _make_row(
                    benchmark="gaia",
                    split="validation",
                    model="model-a",
                    difficulty="level1",
                    score=0.2,
                    agent="Agent B",
                ),
                _make_row(
                    benchmark="gaia",
                    split="validation",
                    model="model-b",
                    difficulty="level1",
                    score=0.5,
                ),
                _make_row(
                    benchmark="gaia",
                    split="validation",
                    model="model-c",
                    difficulty="level1",
                    score=0.8,
                ),
                _make_row(
                    benchmark="gaia",
                    split="validation",
                    model="model-a",
                    difficulty="level2",
                    score=0.3,
                ),
                _make_row(
                    benchmark="gaia",
                    split="validation",
                    model="model-b",
                    difficulty="level2",
                    score=0.4,
                ),
                _make_row(
                    benchmark="gaia",
                    split="validation",
                    model="model-c",
                    difficulty="level2",
                    score=0.7,
                ),
                _make_row(
                    benchmark="gaia",
                    split="validation",
                    model="other-split",
                    difficulty="level1",
                    score=0.9,
                ),
            ],
            ignore_index=True,
        )
        # Run test.
        actual = bagutil.compute_level_stability(
            df, benchmark="gaia", split="validation", levels=["level1", "level2"]
        ).iloc[0]
        # Check outputs.
        self.assertEqual(actual["n"], 3)
        self.assertAlmostEqual(actual["spearman"], 1.0)


class Test_plot_correlation_heatmap(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.plot_correlation_heatmap()`.
    """

    def test1(self) -> None:
        """
        Test the heatmap labels and annotations for skipped pairs.
        """
        # Prepare inputs.
        corr = pd.DataFrame(
            [
                {
                    "benchmark_a": "swe_bench",
                    "benchmark_b": "gaia",
                    "n": 7,
                    "spearman": 0.5,
                    "ci_low": 0.1,
                    "ci_high": 0.9,
                },
                {
                    "benchmark_a": "swe_bench",
                    "benchmark_b": "mle_bench",
                    "n": 3,
                    "spearman": float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                },
            ]
        )
        # Run test.
        ax = bagutil.plot_correlation_heatmap(corr)
        self.addCleanup(plt.close, ax.figure)
        # Check outputs.
        self.assertEqual(
            [label.get_text() for label in ax.get_xticklabels()],
            ["SWE-bench", "GAIA", "MLE-bench", "DSBench"],
        )
        annotations = [text.get_text() for text in ax.texts]
        self.assertIn("rho=0.50\nn=7", annotations)
        self.assertIn("NA\nn=3", annotations)


class Test_plot_capability_scatter(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.plot_capability_scatter()`.
    """

    def test1(self) -> None:
        """
        Test that scatter plots label shared models only.
        """
        # Prepare inputs.
        scores = pd.DataFrame(
            {
                "swe_bench": [0.2, 0.8, 0.4],
                "gaia": [0.3, float("nan"), 0.7],
            },
            index=["model-a", "model-b", "model-c"],
        )
        # Run test.
        ax = bagutil.plot_capability_scatter(
            scores, x="swe_bench", y="gaia"
        )
        self.addCleanup(plt.close, ax.figure)
        # Check outputs.
        self.assertEqual(len(ax.collections[0].get_offsets()), 2)
        self.assertEqual(
            [text.get_text() for text in ax.texts], ["model-a", "model-c"]
        )


class Test_plot_capability_radar(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.plot_capability_radar()`.
    """

    def test1(self) -> None:
        """
        Test radar labels and preservation of missing benchmark scores.
        """
        # Prepare inputs.
        scores = pd.DataFrame(
            {
                "swe_bench": [0.2, 0.8],
                "gaia": [0.5, 0.3],
                "mle_bench": [0.4, float("nan")],
            },
            index=["model-a", "model-b"],
        )
        # Run test.
        ax = bagutil.plot_capability_radar(
            scores, models=["model-a", "model-b"]
        )
        self.addCleanup(plt.close, ax.figure)
        # Check outputs.
        self.assertEqual(
            [label.get_text() for label in ax.get_xticklabels()],
            ["SWE-bench", "GAIA", "MLE-bench"],
        )
        self.assertEqual(len(ax.lines), 2)
        self.assertTrue(pd.isna(ax.lines[1].get_ydata()[2]))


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
