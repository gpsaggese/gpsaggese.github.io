"""
Test the tasks-per-budget script offline.

All the model data is invented.
Import as:

import research.Noesis.scripts.test.test_aa_tasks_per_budget as rnsttatpb
"""

import logging
from typing import Any, Dict, Optional

import helpers.hunit_test as hunitest

import research.Noesis.scripts.aa_tasks_per_budget as rnsatpbu
import research.Noesis.scripts.download_aa_models as rnsdaamo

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
    Build one row of the table, with one price for all tokens.
    """
    model = {
        "slug": slug,
        "intelligence_index": index,
        "cost_per_task": cost,
        "price_1m_input_tokens": price,
        "price_1m_output_tokens": price,
        "intelligence_index_version": "5.1",
        "fetched_at": "2026-12-26T00:00:00+00:00",
        "source": "https://artificialanalysis.ai",
    }
    return model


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
        models = [
            _get_model("a", None, 1.0),
            _get_model("b", 50, None),
            _get_model("c", 50, 0),
            _get_model("d", 50, 1.0, price=None),
        ]
        # Run test.
        actual = [rnsatpbu.compute_row(model) for model in models]
        # Check outputs.
        self.assertEqual(actual, [None] * 4)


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
        actual = rnsatpbu.format_report(models, slugs=slugs)
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True)

    def test2(self) -> None:
        """
        Test that an unknown model is an error.
        """
        models = [_get_model("a", 50, 1.0)]
        with self.assertRaises(AssertionError) as cm:
            rnsatpbu.format_report(models, slugs=["typo"])
        self.assertIn("typo", str(cm.exception))


# #############################################################################
# Test_load_models
# #############################################################################


class Test_load_models(hunitest.TestCase):
    def test1(self) -> None:
        """
        Test reading a saved table, with empty cells as missing data.
        """
        # Prepare inputs.
        models = [_get_model("a", 40, 0.5), _get_model("llama", None, None)]
        path = rnsdaamo.save_models(models, self.get_scratch_space())
        # Run test.
        actual = rnsatpbu.load_models(path)
        # Check outputs.
        self.assertEqual(actual, models)
