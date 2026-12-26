"""
Test the tasks-per-budget script offline. All the model data is invented.

Import as:

import research.Noesis.scripts.test.test_aa_tasks_per_budget as rnsttatpb
"""

import logging
import os
from typing import Any, Dict, List, Optional

import httpx

import helpers.hio as hio
import helpers.hunit_test as hunitest
import research.Noesis.scripts.aa_tasks_per_budget as rnsatpbu

_LOG = logging.getLogger(__name__)


# #############################################################################
# Helpers
# #############################################################################


def _get_model(
    slug: str,
    index: Optional[float],
    cost: Optional[float],
    *,
    price: Optional[float] = 1.0,
) -> Dict[str, Any]:
    """
    Build one entry of AA's model list, with one price for all tokens.
    """
    model = {
        "slug": slug,
        "evaluations": {"artificial_analysis_intelligence_index": index},
        "artificial_analysis_intelligence_index_cost": {
            "cost_per_task": {"total_cost": cost}
        },
        "pricing": {
            "price_1m_input_tokens": price,
            "price_1m_output_tokens": price,
        },
    }
    return model


def _get_snapshot(models: List[Dict[str, Any]]) -> Dict[str, Any]:
    snapshot = {
        "source": "https://artificialanalysis.ai",
        "fetched_at": "2026-12-26T00:00:00+00:00",
        "intelligence_index_version": 5.1,
        "data": models,
    }
    return snapshot


# #############################################################################
# Test_compute_row
# #############################################################################


class Test_compute_row(hunitest.TestCase):
    def test1(self) -> None:
        """
        Test the measure on round numbers.
        """
        # Prepare inputs.
        model = _get_model("a", 40, 0.5, price=2.0)
        # Run test.
        row = rnsatpbu.compute_row(model)
        # Check outputs.
        self.assertAlmostEqual(row["tasks"], 20.0)
        self.assertAlmostEqual(row["adjusted"], 8.0)
        self.assertAlmostEqual(row["token_cost"], 0.002512)

    def test2(self) -> None:
        """
        Test that a model with missing data or a zero cost has no measure.
        """
        # Prepare inputs.
        null_cost = _get_model("e", 50, 1.0)
        null_cost["artificial_analysis_intelligence_index_cost"] = None
        models = [
            _get_model("a", None, 1.0),
            _get_model("b", 50, None),
            _get_model("c", 50, 0),
            _get_model("d", 50, 1.0, price=None),
            null_cost,
        ]
        # Run test.
        actual = [rnsatpbu.compute_row(model) for model in models]
        # Check outputs.
        self.assertEqual(actual, [None] * 5)


# #############################################################################
# Test_format_report
# #############################################################################


class Test_format_report(hunitest.TestCase):
    def test1(self) -> None:
        """
        Test ranking, minimum index, missing data, and price disagreement.

        `b` has cheaper tokens than `a`, but uses more of them.
        """
        # Prepare inputs.
        models = [
            _get_model("b", 90, 0.015, price=3.0),
            _get_model("a", 80, 0.01, price=10.0),
            _get_model("c", 50, 1.0, price=20.0),
            _get_model("cheap_bad", 9, 0.0001),
            _get_model("llama", None, None),
        ]
        slugs = ["a", "b", "c", "cheap_bad", "llama"]
        # Prepare outputs.
        expected = """
        Source: Artificial Analysis (https://artificialanalysis.ai), 2026-12-26T00:00:00+00:00, Intelligence Index v5.1
        Budget $10, minimum index 40

        | Rank | Model | Index | Cost per task | Tasks | Adjusted tasks | Rank by token price |
        |---|---|---|---|---|---|---|
        | 1 | a | 80.0 | $0.0100 | 1000.00 | 800.00 | 2 |
        | 2 | b | 90.0 | $0.0150 | 666.67 | 600.00 | 1 |
        | 3 | c | 50.0 | $1.0000 | 10.00 | 5.00 | 3 |

        Cheaper tokens are the worse value in 1 of 3 pairs (33%)
        Ranked 3, no data 1, below minimum 1
        No data: llama
        """
        # Run test.
        actual = rnsatpbu.format_report(_get_snapshot(models), slugs=slugs)
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True)

    def test2(self) -> None:
        """
        Test that an unknown model is an error.
        """
        snapshot = _get_snapshot([_get_model("a", 50, 1.0)])
        with self.assertRaises(AssertionError) as cm:
            rnsatpbu.format_report(snapshot, slugs=["typo"])
        self.assertIn("typo", str(cm.exception))


# #############################################################################
# Test_fetch_snapshot
# #############################################################################


class Test_fetch_snapshot(hunitest.TestCase):
    def test1(self) -> None:
        """
        Test that all pages are read and saved without the key, out of git.
        """
        # Prepare inputs.
        transport = httpx.MockTransport(self._handle)
        dir_name = self.get_scratch_space()
        # Run test.
        with httpx.Client(transport=transport) as client:
            snapshot = rnsatpbu.fetch_snapshot(client, "test_key")
        path = rnsatpbu.save_snapshot(snapshot, dir_name)
        # Check outputs.
        actual = [model["slug"] for model in snapshot["data"]]
        self.assertEqual(actual, ["m1", "m2"])
        self.assertNotIn("test_key", hio.from_file(path))
        gitignore = hio.from_file(os.path.join(dir_name, ".gitignore"))
        self.assertEqual(gitignore.strip(), "*")

    def _handle(self, request: httpx.Request) -> httpx.Response:
        """
        Serve two pages with one model each.
        """
        self.assertEqual(request.headers["x-api-key"], "test_key")
        page = int(request.url.params["page"])
        body = {
            "intelligence_index_version": 5.1,
            "pagination": {"page": page, "has_more": page < 2},
            "data": [_get_model(f"m{page}", 50, 1.0)],
        }
        return httpx.Response(200, json=body)
